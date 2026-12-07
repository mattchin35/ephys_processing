"""Verify CT031-style Open Ephys input and stage broadband data for CatGT."""

from dataclasses import dataclass
from pathlib import Path
import json
import re
import warnings
import xml.etree.ElementTree as ET

import numpy as np
from probeinterface import read_openephys

from src.preprocessing.preprocess_io import get_binary_gain_factors, read_binary
from src.preprocessing.preprocess_openephys import make_safe_path_component
from src.SGLXMetaToCoords.SGLXMetaToCoords import getMuxTable, snsGeom
from src.SpikeGLX_Datafile_Tools.Python.DemoReadSGLXData.readSGLX import readMeta


CHANNEL_COUNT = 384
SAMPLE_RATE_HZ = 30_000
ELECTRODES_PER_SHANK = 1280
SHANK_PITCH_UM = 250
DTYPE = np.dtype("<i2")
FRAME_BYTES = CHANNEL_COUNT * DTYPE.itemsize
COUNTER_CHUNK_ROWS = 1_000_000
WAVEFORM_CHUNK_ROWS = 8192


@dataclass(frozen=True)
class InputSpec:
    """A binary Path and optional Path overrides for its root and sidecars.

    rows is an optional zero-based (start, stop) interval in source frames.
    run_label can distinguish repeats. stream_name optionally identifies the
    exact saved stream by folder, short stream name, or SpikeInterface name.
    """

    binary: Path
    session_root: Path | None = None
    settings_xml: Path | None = None
    structure_oebin: Path | None = None
    sample_numbers: Path | None = None
    imro: Path | None = None
    rows: tuple[int, int] | None = None
    run_label: str | None = None
    stream_name: str | None = None


@dataclass(frozen=True)
class Channel:
    """Verified NP2014 channel with zero-based channel, source column and site IDs.

    source_channel_id is the str channel name recorded in structure.oebin.
    x_um is shank-local and y_um starts at the lowest electrode row, both
    in micrometers. gain_uv is the Open Ephys scale in microvolts per count.
    """

    acquisition_channel: int
    source_column: int
    source_channel_id: str
    shank: int
    local_electrode: int
    bank: int
    reference: int
    x_um: float
    y_um: float
    gain_uv: float


@dataclass(frozen=True)
class Recording:
    """Verified paths, rates, calibration, and (frames, channels) source layout.

    rows is the zero-based half-open selection. The 384 entries of channels,
    permutation, and source_gains_uv are in staged acquisition-channel order.
    permutation indexes the native saved columns. Gains are microvolts/count.
    metadata contains the recording-wide SpikeGLX field strings.
    """

    binary: Path
    session_root: Path
    destination: Path
    settings_xml: Path
    structure_oebin: Path
    sample_numbers_path: Path
    stream_name: str
    stream_id: str
    sample_rate_hz: int
    n_rows: int
    rows: tuple[int, int]
    channels: tuple[Channel, ...]
    permutation: tuple[int, ...]
    source_gains_uv: tuple[float, ...]
    native_gain_uv: float
    metadata: dict[str, str]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SourceSpan:
    """Integer bounds in original file rows and first acquisition sample index."""

    start: int
    stop: int
    first_sample: int


def inspect_input(spec: InputSpec, native_meta: Path) -> Recording:
    """Verify one input using sidecars and binary size, without reading waveforms.

    Native metadata is a Path to an NP2014 AP .meta file. Return the recording
    with one Channel per acquisition channel and a destination that is not
    created by inspection. Source on disk is little-endian int16.
    """
    binary = Path(spec.binary).expanduser().absolute()
    session_root, structure, settings, counters = _resolve_paths(spec, binary)
    stream, stream_name = _read_stream(structure, binary, spec.stream_name)
    n_rows, remainder = divmod(binary.stat().st_size, FRAME_BYTES)
    if remainder or n_rows == 0:
        raise ValueError(f"Invalid binary frame byte count for {binary}")
    _read_sample_numbers(counters, n_rows)
    rows = (0, n_rows) if spec.rows is None else tuple(spec.rows)
    if (len(rows) != 2 or any(type(row) is not int for row in rows)
            or not 0 <= rows[0] < rows[1] <= n_rows):
        raise ValueError(f"Expected a nonempty source row interval within [0, {n_rows}], got {rows}")

    probe, channels = _inspect_channels(settings, stream)
    metadata, native_gain_uv, imro_entries = _build_metadata(Path(native_meta), probe, channels)
    imro_warnings = _check_optional_imro(spec.imro, imro_entries)
    stream_id = stream["folder_name"].rstrip("/")
    destination = _destination(session_root, structure, stream_name, spec.run_label)
    return Recording(
        binary=binary, session_root=session_root, destination=destination,
        settings_xml=settings, structure_oebin=structure, sample_numbers_path=counters,
        stream_name=stream_name, stream_id=stream_id, sample_rate_hz=SAMPLE_RATE_HZ,
        n_rows=n_rows, rows=rows, channels=channels,
        permutation=tuple(channel.source_column for channel in channels),
        source_gains_uv=tuple(channel.gain_uv for channel in channels),
        native_gain_uv=native_gain_uv, metadata=metadata, warnings=imro_warnings,
    )


def validate_contiguous_span(recording: Recording) -> SourceSpan:
    """Return the selected half-open rows and first sample as a SourceSpan.

    Sample numbers are a one-dimensional integer array with one acquisition
    counter per binary frame. Raise at the first nonconsecutive counter.
    """
    counters = _read_sample_numbers(recording.sample_numbers_path, recording.n_rows)
    first_row, stop_row = recording.rows
    for start in range(first_row + 1, stop_row, COUNTER_CHUNK_ROWS):
        stop = min(start + COUNTER_CHUNK_ROWS, stop_row)
        previous, current = counters[start - 1:stop - 1], counters[start:stop]
        discontinuities = (current <= previous) | (current - previous != 1)
        if discontinuities.any():
            row = start + int(discontinuities.argmax())
            raise ValueError(
                f"Acquisition sample discontinuity at source row {row}: "
                f"{counters[row - 1]} followed by {counters[row]}"
            )
    return SourceSpan(first_row, stop_row, int(counters[first_row]))


def stage_input(recording: Recording, span: SourceSpan, binary_path: Path) -> dict:
    """Write one (frames, 384) little-endian int16 AP pair in acquisition order.

    The parent of binary_path must exist. Span bounds are zero-based source
    row indices. Return byte/frame counts, native ADC extrema, out-of-range
    count and the maximum quantization and readback errors in microvolts.
    """
    binary_path = Path(binary_path)
    meta_path = binary_path.with_suffix(".meta")
    if binary_path.suffix != ".bin":
        raise ValueError(f"Expected a staged .bin path, got {binary_path}")
    if binary_path.exists() or meta_path.exists():
        raise FileExistsError(f"Staging would overwrite an existing pair at {binary_path}")
    if not recording.rows[0] <= span.start < span.stop <= recording.rows[1]:
        raise ValueError("Span row bounds fall outside the selected recording rows")

    source = np.memmap(recording.binary, dtype=DTYPE, mode="r",
                       shape=(recording.n_rows, CHANNEL_COUNT))
    gains = np.asarray(recording.source_gains_uv)
    permutation = np.asarray(recording.permutation)
    native_gain = recording.native_gain_uv
    adc_limit = int(recording.metadata["imMaxInt"])
    error_uv = 0.0
    overflow = 0
    minimum_count, maximum_count = adc_limit, -adc_limit
    binary_created = False
    meta_created = False
    try:
        with binary_path.open("xb") as output:
            binary_created = True
            for start in range(span.start, span.stop, WAVEFORM_CHUNK_ROWS):
                stop = min(start + WAVEFORM_CHUNK_ROWS, span.stop)
                source_uv = _source_uv(source, start, stop, permutation, gains)
                rounded = np.rint(source_uv / native_gain)
                overflow += int(np.count_nonzero((rounded < -adc_limit) | (rounded >= adc_limit)))
                if overflow:
                    continue
                minimum_count = min(minimum_count, int(rounded.min()))
                maximum_count = max(maximum_count, int(rounded.max()))
                error_uv = max(error_uv, float(np.max(np.abs(rounded * native_gain - source_uv))))
                rounded.astype(DTYPE).tofile(output)
        if overflow:
            raise ValueError(f"Native ADC range overflow in {overflow} samples")
        _verify_voltage_error(error_uv, native_gain)

        n_frames = span.stop - span.start
        metadata = dict(recording.metadata, fileName=str(binary_path),
                        fileSizeBytes=str(n_frames * FRAME_BYTES),
                        fileTimeSecs=str(n_frames / recording.sample_rate_hz))
        map_tags = {"imroTbl", "snsGeomMap", "snsChanMap", "muxTbl"}
        with meta_path.open("x", encoding="utf-8") as output:
            meta_created = True
            for key, value in metadata.items():
                prefix = "~" if key in map_tags else ""
                output.write(f"{prefix}{key}={value}\n")
        readback_error = _verify_staged_pair(binary_path, recording, span, source)
    except BaseException:
        if meta_created:
            meta_path.unlink()
        if binary_created:
            binary_path.unlink()
        raise
    return {
        "n_frames": n_frames,
        "file_size_bytes": n_frames * FRAME_BYTES,
        "out_of_range_count": overflow,
        "minimum_native_count": minimum_count,
        "maximum_native_count": maximum_count,
        "max_quantization_error_uv": error_uv,
        "max_readback_error_uv": readback_error,
    }


def _resolve_paths(spec: InputSpec, binary: Path) -> tuple[Path, Path, Path, Path]:
    """Return session root and exact structure, settings and counter file Paths."""
    if spec.session_root is None:
        session_root = next(
            (parent.parent.parent for parent in binary.parents
             if parent.name == "raw" and parent.parent.name == "ephys"),
            None,
        )
        if session_root is None:
            raise ValueError(f"Set session_root for input outside an ephys/raw directory: {binary}")
    else:
        session_root = Path(spec.session_root).expanduser().resolve(strict=True)
        if not session_root.is_dir():
            raise ValueError(f"Session root is not a directory: {session_root}")

    structure = (Path(spec.structure_oebin).expanduser().absolute()
                 if spec.structure_oebin is not None else binary.parent.parent.parent / "structure.oebin")
    experiment = structure.parent.parent
    settings = spec.settings_xml
    if settings is None:
        match = re.fullmatch(r"experiment([1-9]\d*)", experiment.name)
        if match is None:
            raise ValueError(f"Set settings_xml for the relocated recording at {structure}")
        index = int(match[1])
        settings = experiment.parent / ("settings.xml" if index == 1 else f"settings_{index}.xml")
    counters = spec.sample_numbers if spec.sample_numbers is not None else binary.with_name("sample_numbers.npy")
    paths = (binary, structure, Path(settings).expanduser().absolute(), Path(counters).expanduser().absolute())
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required Open Ephys file not found: {path}")
    return session_root, *paths[1:]


def _read_stream(structure: Path, binary: Path, requested: str | None) -> tuple[dict, str]:
    """Return the unique OEBIN stream matching the binary and its full stream name."""
    streams = json.loads(structure.read_text(encoding="utf-8"))["continuous"]
    candidates = []
    for stream in streams:
        folder = stream["folder_name"].rstrip("/")
        node = f"Record Node {stream['recorded_processor_id']}"
        full_name = f"{node}#{folder}"
        canonical = structure.parent / "continuous" / folder / "continuous.dat"
        same_folder = binary.parent.name == folder
        matches_path = canonical == binary or same_folder
        matches_request = requested in (folder, stream["stream_name"], full_name)
        if ((requested is None and matches_path)
                or (matches_request and (matches_path or not any(
                    binary.parent.name == item["folder_name"].rstrip("/") for item in streams
                )))):
            candidates.append((stream, full_name))
    if len(candidates) != 1:
        raise ValueError(f"Could not uniquely identify the saved stream in {structure} for {binary}"
                         f" (stream_name={requested!r})")
    return candidates[0]


def _read_sample_numbers(path: Path, n_rows: int) -> np.ndarray:
    """Map a read-only integer vector of n_rows acquisition sample counters."""
    counters = np.load(path, mmap_mode="r", allow_pickle=False)
    if counters.shape != (n_rows,) or counters.dtype.kind not in ("i", "u"):
        raise ValueError(f"Expected {n_rows} integer sample counters in {path}")
    return counters


def _inspect_channels(settings: Path, stream: dict) -> tuple[ET.Element, tuple[Channel, ...]]:
    """Return the matched NP2014 XML probe and 384 acquisition-ordered channels.

    The saved OEBIN channel entries define file column order. ProbeInterface
    independently associates XML settings keys with physical sites, including
    configurations with an Open Ephys Channel Map processor.
    """
    if (stream["source_processor_name"] != "Neuropix-PXI"
            or stream["recorded_processor"] != "Record Node"
            or stream["sample_rate"] != SAMPLE_RATE_HZ
            or stream["num_channels"] != CHANNEL_COUNT):
        raise ValueError("Expected a 30 kHz, 384-channel broadband Neuropix-PXI stream")
    processors = ET.parse(settings).findall(".//PROCESSOR")
    by_id = {processor.get("nodeId"): processor for processor in processors}
    source = by_id.get(str(stream["source_processor_id"]))
    record_node = by_id.get(str(stream["recorded_processor_id"]))
    for processor, expected_name in ((source, "Neuropix-PXI"), (record_node, "Record Node")):
        if processor is None or processor.get("name") != expected_name:
            raise ValueError(f"Open Ephys settings do not identify the expected {expected_name} processor")
        matching = [entry for entry in processor.findall("STREAM") if entry.get("name") == stream["stream_name"]]
        if (len(matching) != 1 or float(matching[0].get("sample_rate", 0)) != SAMPLE_RATE_HZ
                or int(matching[0].get("channel_count", 0)) != CHANNEL_COUNT):
            raise ValueError(f"Open Ephys stream settings disagree for {expected_name}")

    probe = read_openephys(settings, stream_name=stream["stream_name"])
    serial = probe.annotations["serial_number"]
    xml_probes = [entry for entry in source.findall(".//NP_PROBE") if entry.get("probe_serial_number") == serial]
    if (len(xml_probes) != 1 or probe.annotations.get("part_number") != "NP2014"
            or not serial.isdecimal() or probe.get_contact_count() != CHANNEL_COUNT):
        raise ValueError("Could not identify a unique, fully saved NP2014 probe in settings.xml")
    xml_probe = xml_probes[0]
    if xml_probe.get("isEnabled") != "1" or xml_probe.get("referenceChannel", "").lower() != "ext":
        raise ValueError("Expected an enabled NP2014 probe with external reference")
    if xml_probe.get("referenceChannelIndex") != "0":
        raise ValueError("External NP2014 reference must have index zero")

    maps = {}
    for tag in ("CHANNELS", "ELECTRODE_INDEX", "ELECTRODE_XPOS", "ELECTRODE_YPOS"):
        entry = xml_probe.find(tag)
        if entry is None:
            raise ValueError(f"Missing NP2014 electrode settings: {tag}")
        maps[tag] = entry.attrib
    settings_keys = probe.contact_annotations["settings_channel_key"]
    contact_ids = dict(zip(settings_keys, probe.contact_ids))
    columns = stream["channels"]
    if len(columns) != CHANNEL_COUNT:
        raise ValueError("Unexpected number of saved OEBIN channel entries")
    channels = []
    for source_column, entry in enumerate(columns):
        history = tuple(part.strip() for part in entry.get("history", "").split("->"))
        if history not in (("Neuropix-PXI", "Record Node"),
                           ("Neuropix-PXI", "Channel Map", "Record Node")):
            raise ValueError(f"Unsupported upstream channel processor history: {history}")
        acquisition_key = (settings_keys[source_column] if "Channel Map" in history
                           else entry["channel_name"])
        channels.append(_read_channel(entry, source_column, acquisition_key, maps, contact_ids))

    channels.sort(key=lambda channel: channel.acquisition_channel)
    if ([channel.acquisition_channel for channel in channels] != list(range(CHANNEL_COUNT))
            or len({(channel.shank, channel.local_electrode) for channel in channels}) != CHANNEL_COUNT):
        raise ValueError("Open Ephys must save each acquisition channel and electrode exactly once")
    return xml_probe, tuple(channels)


def _read_channel(entry: dict, column: int, key: str, maps: dict, contact_ids: dict) -> Channel:
    """Return a Channel after matching a saved OEBIN entry to its XML electrode.

    entry describes zero-based binary column `column`. `key` is the acquisition
    channel's XML name. `maps` and `contact_ids` provide XML settings and the
    ProbeInterface electrode IDs by that name.
    """
    source_channel_id = entry["channel_name"]
    if not isinstance(source_channel_id, str) or not source_channel_id:
        raise ValueError(f"Missing Open Ephys channel name for saved column {column}")
    channel = re.fullmatch(r"CH(\d+)", key)
    if channel is None or key not in contact_ids or any(key not in table for table in maps.values()):
        raise ValueError(f"Cannot associate saved column {column} with electrode channel {key!r}")
    bank, shank = (int(item) for item in maps["CHANNELS"][key].split(":"))
    global_electrode = int(maps["ELECTRODE_INDEX"][key])
    electrode_shank, electrode = divmod(global_electrode, ELECTRODES_PER_SHANK)
    x_um = float(maps["ELECTRODE_XPOS"][key]) - shank * SHANK_PITCH_UM
    y_um = float(maps["ELECTRODE_YPOS"][key])
    sidecar = {field["identifier"]: field["value"] for field in entry["channel_metadata"]}
    if (shank != electrode_shank or not 0 <= shank < 4 or bank != electrode // CHANNEL_COUNT
            or contact_ids[key] != f"s{shank}e{electrode}"
            or x_um != 27 + 32 * (electrode % 2) or y_um != 15 * (electrode // 2)
            or sidecar.get("neuropixels.electrode_index") != [global_electrode]
            or ("channel.ypos" in sidecar and sidecar["channel.ypos"] != [y_um])):
        raise ValueError(f"Inconsistent electrode geometry for saved column {column} ({key})")
    gain = float(entry["bit_volts"])
    if (entry.get("identifier") != "neuropixels.electrode" or entry.get("type") != 0
            or entry.get("units") != "uV" or not np.isfinite(gain) or gain <= 0
            or float(entry.get("offset", 0)) != 0):
        raise ValueError(f"Invalid neural channel calibration for {key}")
    return Channel(
        acquisition_channel=int(channel[1]), source_column=column, source_channel_id=source_channel_id,
        shank=shank, local_electrode=electrode, bank=bank, reference=0, x_um=x_um, y_um=y_um, gain_uv=gain,
    )


def _build_metadata(native_path: Path, probe: ET.Element, channels: tuple[Channel, ...]) -> tuple:
    """Return native-schema metadata, microvolts/count and reconstructed IMRO rows."""
    if native_path.suffix != ".meta" or not native_path.is_file():
        raise FileNotFoundError(f"Expected an NP2014 AP metadata file: {native_path}")
    native = readMeta(native_path)
    if (native.get("typeThis") != "imec" or native.get("imDatPrb_pn") != "NP2014"
            or native.get("imDatPrb_type") != "2013" or native.get("acqApLfSy") != "384,0,1"):
        raise ValueError(f"Expected native full-width NP2014 AP metadata: {native_path}")
    voltage = float(native["imAiRangeMax"])
    adc_limit = int(native["imMaxInt"])
    gain = float(native["imChan0apGain"])
    if (voltage != 0.62 or float(native["imAiRangeMin"]) != -voltage
            or adc_limit != 2048 or gain != 100):
        raise ValueError("Native NP2014 ADC calibration disagrees with the expected model")
    header = re.match(r"\((NP2014|2014|2013),384\)", native["imroTbl"])
    if header is None:
        raise ValueError("Unrecognized native NP2014 IMRO header")

    native_keys = ("typeThis", "imDatPrb_pn", "imDatPrb_type", "imAiRangeMax", "imAiRangeMin",
                   "imMaxInt", "imChan0apGain", "imSvyNShanks", "imColsPerShank", "imX0EvenRow",
                   "imX0OddRow", "imXPitch", "imZPitch", "imRowsPerShank", "imTipLength")
    metadata = {key: native[key] for key in native_keys if key in native}
    metadata.update({
        "imDatPrb_sn": probe.attrib["probe_serial_number"],
        "imChan0Ref": "ext",
        "imAnyChanFullBand": "true",
        "imSampRate": str(SAMPLE_RATE_HZ),
        "acqApLfSy": "384,0,1",
        "snsApLfSy": "384,0,0",
        "snsSaveChanSubset": "0:383",
        "nSavedChans": str(CHANNEL_COUNT),
        "firstSample": "0",
    })
    rows = tuple((c.acquisition_channel, c.shank, c.bank, c.reference, c.local_electrode) for c in channels)
    metadata["imroTbl"] = header[0] + "".join("(" + " ".join(map(str, row)) + ")" for row in rows)
    geometry = np.asarray([(c.shank, c.x_um, c.y_um) for c in channels])
    metadata["snsGeomMap"] = snsGeom(metadata, *geometry.T, np.ones(CHANNEL_COUNT, dtype=int)).strip().split("=", 1)[1]
    metadata["muxTbl"] = getMuxTable(metadata).strip().split("=", 1)[1]
    display_order = sorted(channels, key=lambda c: (c.shank, c.local_electrode))
    display_index = {c.acquisition_channel: idx for idx, c in enumerate(display_order)}
    metadata["snsChanMap"] = "(384,0,1)" + "".join(
        f"(AP{i};{i}:{display_index[i]})" for i in range(CHANNEL_COUNT)
    )
    return metadata, 1e6 * voltage / (adc_limit * gain), rows


def _check_optional_imro(path: Path | None, rows: tuple) -> tuple[str, ...]:
    """Return and emit an optional warning if an IMRO export disagrees with verified rows."""
    if path is None:
        return ()
    try:
        groups = re.findall(r"\(([^()]*)\)", Path(path).expanduser().read_text(encoding="utf-8"))
        exported = tuple(tuple(map(int, row.split())) for row in groups[1:])
        if groups and groups[0] in ("NP2014,384", "2014,384", "2013,384") and exported == rows:
            return ()
        message = f"Optional IMRO disagrees with the verified recording configuration: {path}"
    except (OSError, ValueError) as error:
        message = f"Could not check optional IMRO {path}: {error}"
    warnings.warn(message, UserWarning, stacklevel=3)
    return (message,)


def _destination(session: Path, structure: Path, stream_name: str, label: str | None) -> Path:
    """Return the unwritten session-local output directory for one recording and label."""
    try:
        identity = structure.parent.relative_to(session / "ephys" / "raw")
    except ValueError:
        identity = Path(*structure.parent.parts[1:])
    components = (*identity.parts, label) if label is not None else identity.parts
    run = make_safe_path_component("_".join(components))
    if run in (".", "..", "logs"):
        raise ValueError(f"Invalid recording run directory name: {run}")
    return session / "ephys" / "derived" / make_safe_path_component(stream_name) / "catgt" / run


def _source_uv(source: np.ndarray, start: int, stop: int,
               permutation: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Read (frames, channels) int16 rows into acquisition-ordered float64 microvolts."""
    chunk = source[start:stop]
    if not np.array_equal(permutation, np.arange(CHANNEL_COUNT)):
        chunk = chunk[:, permutation]
    return chunk * gains


def _verify_voltage_error(error: float, native_gain: float) -> None:
    """Check maximum absolute error in microvolts against half a native ADC step."""
    if not np.isfinite(error) or error > native_gain / 2 + 1e-6:
        raise ValueError(f"Staged voltage error {error:g} uV exceeds half a native ADC step")


def _verify_staged_pair(binary: Path, recording: Recording, span: SourceSpan,
                        source: np.ndarray) -> float:
    """Read staged counts independently and return max error in microvolts across sampled rows."""
    staged, metadata, rate, shape = read_binary(binary)
    frames = span.stop - span.start
    if (rate != recording.sample_rate_hz or shape != (CHANNEL_COUNT, frames)
            or binary.stat().st_size != frames * FRAME_BYTES or staged.flags.writeable):
        raise ValueError("Independent staged readback disagrees with the expected binary layout")
    gains = get_binary_gain_factors(metadata)
    if not np.allclose(gains, recording.native_gain_uv, rtol=1e-7, atol=0):
        raise ValueError("Independent staged calibration disagrees with native NP2014 gain")
    permutation = np.asarray(recording.permutation)
    source_gains = np.asarray(recording.source_gains_uv)
    window = min(frames, 1024)
    error = 0.0
    for start in sorted({0, (frames - window) // 2, frames - window}):
        source_uv = _source_uv(source, span.start + start, span.start + start + window,
                               permutation, source_gains)
        staged_uv = staged[:, start:start + window].T.astype(float) * gains
        error = max(error, float(np.max(np.abs(staged_uv - source_uv))))
    _verify_voltage_error(error, recording.native_gain_uv)
    return error
