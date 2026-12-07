"""Run CatGT on contiguous Open Ephys recordings and publish verified AP/LF pairs."""

from collections import Counter
from collections.abc import Iterable
import ctypes
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from time import monotonic
from typing import TextIO
from uuid import uuid4

import numpy as np

from src.preprocessing.openephys_catgt_inspection import (
    InspectionOptions,
    build_inspection,
    planned_inspection_artifacts,
)
from src.preprocessing.openephys_catgt_input import (
    CHANNEL_COUNT,
    FRAME_BYTES,
    SHANK_PITCH_UM,
    InputSpec,
    Recording,
    SourceSpan,
    inspect_input,
    stage_input,
    validate_contiguous_span,
)
from src.preprocessing.preprocess_io import get_binary_gain_factors, read_binary


LF_DECIMATION = 12
CATGT_PROFILE = (
    "-g=0", "-t=0", "-prb_fld", "-out_prb_fld", "-prb=0",
    "-ap", "-lf", "-no_auto_sync", "-startsecs=0",
    "-apfilter=butter,12,300,10000", "-lffilter=butter,12,1,500",
    "-loccar_um=40,160", "-gfix=0.4,0.10,0.02", f"-ap2lf_dwnsmp={LF_DECIMATION}",
)
VALIDATION_VERSION = 3
CATGT_LAUNCHER = Path(__file__).resolve().parents[1] / "shell_scripts" / "run_catgt.sh"


def run_batch(
    inputs: Iterable[InputSpec],
    *,
    install_dir: Path,
    native_meta: Path,
    dry_run: bool = False,
    inspection: InspectionOptions | None = None,
) -> dict:
    """Process InputSpecs in order and return per-input status and a failure count.

    Paths identify the CatGT installation directory and NP2014 reference
    metadata. A dry run reads sidecars only, previews any requested
    inspection artifact paths relative to the destination, and creates no
    files. Result paths are strings and row ranges are zero-based and half-open.
    """
    executable = Path(install_dir).expanduser().absolute() / "CatGT"
    native_meta = Path(native_meta).expanduser().absolute()
    prepared = []
    for spec in inputs:
        item = {"source": str(spec.binary), "destination": None, "log_path": None}
        recording = None
        span = None
        try:
            recording = inspect_input(spec, native_meta)
            item["destination"] = str(recording.destination)
            span = validate_contiguous_span(recording)
        except Exception as error:
            item.update(status="failed", error=str(error))
        prepared.append((item, recording, span))

    # Evaluate collisions for the whole batch before touching any destination.
    destination_counts = Counter(recording.destination.resolve()
                                 for _, recording, _ in prepared if recording is not None)
    for item, recording, span in prepared:
        if "error" not in item:
            try:
                if destination_counts[recording.destination.resolve()] > 1:
                    raise ValueError(f"Duplicate CatGT destination in batch: {recording.destination}")
                if os.path.lexists(recording.destination):
                    raise FileExistsError(f"CatGT destination already exists: {recording.destination}")
                _check_runtime_paths(executable)
                item.update(
                    stream=recording.stream_name, rows=recording.rows,
                    warnings=recording.warnings,
                    **_span_mapping(span),
                )
            except Exception as error:
                item.update(status="failed", error=str(error))

        if dry_run:
            if "error" not in item:
                item["status"] = "dry_run"
                if inspection is not None:
                    item["planned_inspection_artifacts"] = planned_inspection_artifacts(inspection)
        elif recording is not None:
            _execute_input(item, recording, span, executable, native_meta, inspection)

    results = [item for item, _, _ in prepared]
    return {"inputs": results, "failed": sum(item["status"] == "failed" for item in results),
            "profile": CATGT_PROFILE}


def _check_runtime_paths(executable: Path) -> None:
    """Check that the Linux CatGT binary Path and repository launcher are readable."""
    for path in (executable, CATGT_LAUNCHER):
        if not path.is_file() or not os.access(path, os.R_OK):
            raise ValueError(f"CatGT runtime file is missing or unreadable: {path}")


def _execute_input(item: dict, recording: Recording, span: SourceSpan | None,
                   executable: Path, native_meta: Path, inspection: InspectionOptions | None) -> None:
    """Update a result dict and write a session-local command and diagnostics log.

    The span holds original row bounds and the acquisition origin, or is None
    after input validation failed. Runtime inputs are absolute Paths. The
    optional inspection settings apply only to successfully processed inputs.
    """
    directory = recording.destination.parent / "logs"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        log = (directory / f"{uuid4().hex}.log").open("x", encoding="utf-8", errors="backslashreplace")
    except OSError as error:
        failure = f"Unable to write a CatGT log in {directory}: {error}"
        previous_error = item.get("error")
        if previous_error:
            failure = f"{previous_error}\n{failure}"
        item.update(status="failed", error=failure)
        return

    item["log_path"] = log.name
    started = monotonic()
    with log:
        log.write(f"{datetime.now(timezone.utc).isoformat()}\nSource: {item['source']}\n"
                  f"Destination: {item['destination']}\n")
        try:
            if "error" not in item:
                _process_input(recording, span, executable, native_meta, log, inspection)
                item["status"] = "success"
        except Exception as error:
            item.update(status="failed", error=str(error))
        if "error" in item:
            log.write(f"Error: {item['error']}\n")
        log.write(f"Status: {item['status']}\nElapsed seconds: {monotonic() - started:.3f}\n")


def _process_input(recording: Recording, span: SourceSpan, executable: Path,
                   native_meta: Path, log: TextIO, inspection: InspectionOptions | None) -> None:
    """Process a contiguous span of source rows and publish the verified AP/LF pairs.

    Binary and reference metadata locations are absolute Paths. Write diagnostics
    to the open text log and verify any requested inspection artifacts before
    publishing the result in recording.destination.
    """
    destination = recording.destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        raise FileExistsError(f"CatGT destination already exists: {destination}")

    validation = {
        "validation_version": VALIDATION_VERSION,
        "source_binary": str(recording.binary),
        "stream_name": recording.stream_name,
        "stream_id": recording.stream_id,
        "probe_serial": recording.metadata["imDatPrb_sn"],
        "sample_numbers": str(recording.sample_numbers_path),
        "native_reference_metadata": str(native_meta),
        "native_gain_uv_per_count": recording.native_gain_uv,
        "source_gains_uv_per_count": recording.source_gains_uv,
        "source_column_per_acquisition_channel": recording.permutation,
        "warnings": recording.warnings,
        "profile": CATGT_PROFILE,
        "catgt_installation": _identify_installation(executable),
        "log_path": log.name,
        **_span_mapping(span),
    }
    log.write(f"Stream: {recording.stream_name}\nProfile: {shlex.join(CATGT_PROFILE)}\n")
    log.write(f"CatGT installation: {json.dumps(validation['catgt_installation'])}\n")
    for warning in recording.warnings:
        log.write(f"Warning: {warning}\n")
    derived = recording.session_root / "ephys" / "derived"
    with tempfile.TemporaryDirectory(prefix=".catgt-", dir=derived) as work:
        work = Path(work)
        assembly = work / "result"
        assembly.mkdir()
        validation.update(_run_catgt(recording, span, work, assembly, log, executable))
        if inspection is not None:
            validation["inspection"] = build_inspection(assembly, recording, span, validation, inspection, log)
            for relative_path in planned_inspection_artifacts(inspection).values():
                if not (assembly / relative_path).is_file():
                    raise FileNotFoundError(f"Missing CatGT inspection artifact: {relative_path}")
        (assembly / "validation.json").write_text(json.dumps(validation, indent=2) + "\n",
                                                  encoding="utf-8")
        _rename_without_replacing(assembly, destination)


def _identify_installation(executable: Path) -> dict[str, dict[str, str]]:
    """Return paths and SHA-256 digests of the launcher and CatGT binary Path."""
    files = {"wrapper": CATGT_LAUNCHER, "executable": executable}
    provenance = {}
    for kind, path in files.items():
        with path.open("rb") as stream:
            provenance[kind] = {"path": str(path), "sha256": file_digest(stream, "sha256").hexdigest()}
    return provenance


def _run_catgt(recording: Recording, span: SourceSpan, work: Path,
               assembly: Path, log: TextIO, executable: Path) -> dict:
    """Stage, run and verify AP/LF; return measurements, frames and channel mappings.

    Work and assembly are session-local temporary directory Paths. The CatGT
    binary is an absolute Path and log is an open text stream. Binaries on disk
    are sample-major int16 counts. Source mapping row indices are zero-based.
    """
    stage_root = work / "stage"
    output = work / "output"
    output.mkdir()
    source_name = re.sub(r"[^A-Za-z0-9_-]", "_", recording.binary.stem)
    run_name = f"{source_name}_g0"
    probe_name = f"{run_name}_imec0"
    staged = stage_root / run_name / probe_name / f"{run_name}_t0.imec0.ap.bin"
    staged.parent.mkdir(parents=True)
    log.write(f"\n{source_name} rows [{span.start}, {span.stop})\n")
    stage = stage_input(recording, span, staged)

    arguments = (f"-dir={stage_root}", f"-dest={output}", f"-run={source_name}", *CATGT_PROFILE)
    command = ["/bin/sh", str(CATGT_LAUNCHER), str(executable), *arguments]
    log.write(f"Command: {shlex.join(command)}\n")
    log.flush()
    catgt_log = work / "CatGT.log"
    try:
        process = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=False)
        log.write(f"Exit status: {process.returncode}\n")
    finally:
        if catgt_log.is_file():
            log.write("CatGT.log:\n")
            with catgt_log.open(encoding="utf-8", errors="replace") as source:
                shutil.copyfileobj(source, log)
            log.write("\n")
    if process.returncode:
        raise RuntimeError(f"CatGT returned exit status {process.returncode}")
    if not catgt_log.is_file() or catgt_log.stat().st_size == 0:
        raise RuntimeError("CatGT did not produce a nonempty CatGT.log")

    folder = output / f"catgt_{run_name}"
    probe_folder = folder / probe_name
    frames = span.stop - span.start
    counters = np.load(recording.sample_numbers_path, mmap_mode="r", allow_pickle=False)
    checks = {}
    gains = {}
    for band, stride in (("ap", 1), ("lf", LF_DECIMATION)):
        binary = probe_folder / f"{run_name}_tcat.imec0.{band}.bin"
        output_frames = 1 + (frames - 1) // stride
        rate_hz = recording.sample_rate_hz // stride
        checks[band], gains[band] = _verify_output(binary, band, recording, output_frames, rate_hz)
        checks[band]["source_row_checks"] = _verify_row_mapping(span, counters, output_frames, stride)
        checks[band]["binary"] = binary.name
        metadata = binary.with_suffix(".meta")
        checks[band]["metadata"] = metadata.name
        _write_published_metadata(metadata, assembly / metadata.name, recording.destination / binary.name)
        binary.rename(assembly / binary.name)
    channels = _verified_channel_rows(recording, gains["ap"], gains["lf"])
    return {"stage": stage, "outputs": checks, "channels": channels, "command": command}


def _verified_channel_rows(recording: Recording, ap_gains: np.ndarray,
                           lf_gains: np.ndarray) -> list[dict]:
    """Return 384 channel records in verified zero-based AP and LF column order.

    Both gain vectors have shape (384,) in binary column order and units of
    microvolts per count. Rows retain the original zero-based OEBIN columns
    and site IDs, with shank-local and probe-wide coordinates in micrometers.
    """
    return [
        {
            "ap_column": column,
            "source_column": channel.source_column,
            "source_channel_id": channel.source_channel_id,
            "acquisition_channel": channel.acquisition_channel,
            "shank": channel.shank,
            "electrode": channel.local_electrode,
            "bank": channel.bank,
            "x_shank_um": channel.x_um,
            "x_probe_um": channel.x_um + SHANK_PITCH_UM * channel.shank,
            "y_um": channel.y_um,
            "source_gain_uv_per_count": channel.gain_uv,
            "ap_gain_uv_per_count": float(ap_gains[column]),
            "lf_gain_uv_per_count": float(lf_gains[column]),
        }
        for column, channel in enumerate(recording.channels)
    ]


def _write_published_metadata(source: Path, assembled: Path, published_binary: Path) -> None:
    """Copy the CatGT .meta Path to assembly with a single final binary Path field."""
    with assembled.open("x", encoding="utf-8") as output:
        for line in source.read_text(encoding="utf-8").splitlines():
            key, _, _ = line.partition("=")
            if key.removeprefix("~") != "fileName":
                output.write(line + "\n")
        output.write(f"fileName={published_binary}\n")


def _span_mapping(span: SourceSpan) -> dict[str, int]:
    """Return original half-open row bounds, acquisition origin, and LF stride."""
    return {
        "source_start_row": span.start,
        "source_stop_row": span.stop,
        "first_acquisition_sample": span.first_sample,
        "lf_decimation": LF_DECIMATION,
    }


def _verify_output(binary: Path, band: str, recording: Recording,
                   frames: int, rate_hz: int) -> tuple[dict, np.ndarray]:
    """Check an AP or LF int16 binary Path with (384, frames) reader axes.

    `band` is "ap" or "lf", and `rate_hz` is the integer sample rate in Hz.
    Return the measured layout and a shape-(384,) gain vector in binary column
    order, in microvolts per count.
    """
    if not binary.is_file() or not binary.with_suffix(".meta").is_file():
        raise FileNotFoundError(f"CatGT output binary or metadata missing for {binary.name}")
    expected_bytes = FRAME_BYTES * frames
    if binary.stat().st_size != expected_bytes:
        raise ValueError(f"{binary.name} must have {frames} frames and {expected_bytes} bytes")
    traces, metadata, rate, shape = read_binary(binary)
    if (int(metadata["fileSizeBytes"]) != expected_bytes or shape != (CHANNEL_COUNT, frames)
            or traces.shape != shape or traces.flags.writeable or traces.dtype != np.dtype("<i2")
            or rate != rate_hz or float(metadata["imSampRate"]) != rate_hz):
        raise ValueError(f"{binary.name} readback disagrees with the expected rate or dimensions")
    # Comparing the full map strings also checks the order of every site and channel.
    same_fields = ("imDatPrb_pn", "imDatPrb_type", "imDatPrb_sn", "imroTbl",
                   "snsGeomMap", "acqApLfSy", "snsSaveChanSubset", "nSavedChans", "typeThis",
                   "imChan0Ref", "firstSample")
    for key in same_fields:
        if metadata.get(key) != recording.metadata[key]:
            raise ValueError(f"{binary.name} changed the expected {key} metadata")

    # NP2 derived LF retains the broadband saved indexes; the LF labels can
    # change while the channel and display indexes must remain identical.
    channel_map = recording.metadata["snsChanMap"]
    allowed_maps = (channel_map,) if band == "ap" else (channel_map, channel_map.replace("(AP", "(LF"))
    allowed_counts = ("384,0,0",) if band == "ap" else ("384,0,0", "0,384,0")
    if metadata["snsChanMap"] not in allowed_maps or metadata["snsApLfSy"] not in allowed_counts:
        raise ValueError(f"{binary.name} changed the saved channel identities")
    gains = get_binary_gain_factors(metadata)
    if not np.allclose(gains, recording.native_gain_uv, rtol=1e-7, atol=0):
        raise ValueError(f"{binary.name} changed the native NP2014 voltage scale")
    return ({"n_channels": shape[0], "n_frames": shape[1], "sample_rate_hz": rate,
             "file_size_bytes": expected_bytes, "first_sample": int(metadata["firstSample"])}, gains)


def _verify_row_mapping(span: SourceSpan, counters: np.ndarray, frames: int,
                        stride: int) -> list[dict[str, int]]:
    """Check zero-based output/source row anchors against the acquisition sidecar."""
    checks = []
    for row in sorted({0, (frames - 1) // 2, frames - 1}):
        offset = row * stride
        source_row = span.start + offset
        sample = int(counters[source_row])
        if source_row >= span.stop or sample != span.first_sample + offset:
            raise ValueError(f"Output row {row} disagrees with acquisition counter at row {source_row}")
        checks.append({"output_row": row, "source_row": source_row, "acquisition_sample": sample})
    return checks


def _rename_without_replacing(source: Path, destination: Path) -> None:
    """Atomically publish the source directory with Linux renameat2 NOREPLACE."""
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        renameat2 = libc.renameat2
    except AttributeError as error:
        raise OSError("Atomic CatGT publication requires Linux renameat2 support") from error
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    renameat2.restype = ctypes.c_int
    at_fdcwd, rename_noreplace = -100, 1
    if renameat2(at_fdcwd, os.fsencode(source), at_fdcwd, os.fsencode(destination), rename_noreplace):
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), destination)
