"""Build CatGT inspection artifacts in verified AP binary column order."""

from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
from functools import partial
import json
from pathlib import Path
import pickle
from typing import TextIO

import numpy as np

from src.preprocessing import preprocess_openephys
from src.preprocessing._channel_quality_report import (
    QUALITY_CSV_FILENAME,
    QUALITY_JSON_FILENAME,
    write_channel_quality_report,
)
from src.preprocessing.openephys_catgt_input import CHANNEL_COUNT, DTYPE, Recording, SourceSpan


INSPECTION_VERSION = 1
RMS_WINDOW_S = 1
RMS_STRIDE_S = 300
LF_WELCH_WINDOW_SAMPLES = 1024
WAVEFORM_ARTIFACTS = {
    "metrics": "inspection/metrics.pkl",
    "ap_rms_plot": "inspection/ap_rms.png",
    "lf_rms_plot": "inspection/lf_rms.png",
    "lf_psd_plot": "inspection/lf_psd.png",
}


@dataclass(frozen=True)
class InspectionOptions:
    """Select inspection artifacts and set the quality sampling parameters.

    The seed and chunk count are integers. Each chunk duration is in seconds.
    Outside location identifies the side of the shank, and direction names
    the depth axis in the probe coordinate system.
    """

    quality: bool = True
    probe_layout: bool = True
    chanmap: bool = True
    waveform: bool = True
    quality_seed: int = 0
    quality_num_random_chunks: int = 20
    quality_chunk_duration_s: float = 0.3
    quality_outside_channels_location: str = "top"
    quality_direction: str = "y"


def build_inspection(
    assembly: Path,
    recording: Recording,
    span: SourceSpan,
    validation: dict,
    options: InspectionOptions,
    log: TextIO,
) -> dict:
    """Write and verify requested artifacts in the temporary assembly directory.

    Recording identifies the original sample-major int16 file and rate in Hz.
    Span is the zero-based, half-open selection of source rows. The validation
    dict supplies AP-ordered channels with source-column indices, gains in
    microvolts per count, and coordinates in micrometers. Write diagnostics to
    the open log and return inspection metadata with paths relative to assembly.
    """
    channels = validation["channels"]
    artifacts = planned_inspection_artifacts(options)
    if options.quality:
        _inspect_quality(assembly, recording, span, channels, options, log)

    if options.probe_layout or options.chanmap:
        locations_um = np.array([[row["x_probe_um"], row["y_um"]] for row in channels])
        shanks = np.array([row["shank"] for row in channels])
        if options.probe_layout:
            path = assembly / artifacts["probe_layout"]
            _write_probe_layout(path, recording.stream_name, locations_um, shanks)
        if options.chanmap:
            path = assembly / artifacts["chanmap"]
            ap = validation["outputs"]["ap"]
            _write_verified_chanmap(path, assembly / ap["binary"], ap["sample_rate_hz"], locations_um, shanks)

    display_rows = sorted(
        channels, key=lambda row: (row["shank"], row["y_um"], row["x_probe_um"], row["ap_column"])
    )
    inspection = {
        "version": INSPECTION_VERSION,
        "settings": asdict(options),
        "artifacts": artifacts,
        "display_row_to_ap_column": [row["ap_column"] for row in display_rows],
        "display_row_origin": "bottom",
    }
    if options.waveform:
        inspection["waveform_settings"] = _inspect_waveforms(assembly, validation, display_rows, log)
    return inspection


def planned_inspection_artifacts(options: InspectionOptions) -> dict[str, str]:
    """Return artifact names mapped to run-relative paths for the enabled options."""
    artifacts = {}
    if options.quality:
        artifacts.update(quality_csv=QUALITY_CSV_FILENAME, quality_json=QUALITY_JSON_FILENAME)
    if options.probe_layout:
        artifacts["probe_layout"] = "probe_layout.png"
    if options.chanmap:
        artifacts["chanmap"] = "chanMap.mat"
    if options.waveform:
        artifacts.update(WAVEFORM_ARTIFACTS)
    return artifacts


def _inspect_waveforms(assembly: Path, validation: dict, display_rows: list[dict], log: TextIO) -> dict[str, int]:
    """Write verified metrics and plots from the AP/LF outputs in the assembly Path.

    Validation supplies band output paths, frame counts, rates (Hz), and
    per-channel gains (uV/count) in AP column order. Plots use display_rows
    in geometry order. Save metrics in AP column order. Log and return the
    effective integer window and stride settings in seconds or samples.
    """
    from src.preprocessing.preprocess_io import read_binary
    from src.preprocessing.psd import get_channelwise_PSD
    from src.preprocessing.rms import calculate_session_rms_preallocated
    from src.preprocessing.subset_helpers import get_np_channel, get_np_window

    channel_ids = np.arange(CHANNEL_COUNT)
    metrics = {
        "generator": f"{__name__}.{_inspect_waveforms.__name__}",
        "version": INSPECTION_VERSION,
        "channel_ids": channel_ids,
    }
    log.write(f"Waveform inspection RMS window {RMS_WINDOW_S} s, stride {RMS_STRIDE_S} s\n")
    for band in ("ap", "lf"):
        output = validation["outputs"][band]
        traces, _, rate_hz, shape = read_binary(assembly / output["binary"], allow_write=False)
        if (shape != (CHANNEL_COUNT, output["n_frames"]) or traces.shape != shape
                or traces.flags.writeable or rate_hz != output["sample_rate_hz"]):
            raise ValueError(f"Waveform inspection could not reopen the verified {band.upper()} binary")
        gains = np.array([row[f"{band}_gain_uv_per_count"] for row in validation["channels"]])
        get_window = partial(get_np_window, traces, sample_rate=rate_hz, window_size=RMS_WINDOW_S)
        values, times = calculate_session_rms_preallocated(
            get_window, shape[1], shape[0], rate_hz, skip_window=RMS_STRIDE_S, channel_scale_factors=gains,
        )
        metrics[f"{band}_rms"] = {
            "band": band, "units": "uV", "values": values, "times_s": times, "sample_rate_hz": rate_hz,
            "window_s": RMS_WINDOW_S, "stride_s": RMS_STRIDE_S,
        }
        if band == "lf":
            nperseg = min(LF_WELCH_WINDOW_SAMPLES, shape[1])
            log.write(f"Waveform inspection LF Welch window {nperseg} samples\n")
            frequencies, count_psd = get_channelwise_PSD(
                partial(get_np_channel, traces), channel_ids, rate_hz, nperseg, show_progress=False,
            )
            metrics["lf_psd"] = {
                "band": band, "units": "uV^2/Hz", "values": count_psd * gains[:, None] ** 2,
                "frequencies_hz": frequencies, "sample_rate_hz": rate_hz, "nperseg": nperseg,
            }

    metrics_path = assembly / WAVEFORM_ARTIFACTS["metrics"]
    metrics_path.parent.mkdir()
    saved = _write_verified_metrics(metrics_path, metrics)
    _write_waveform_plots(assembly, saved, display_rows)
    return {
        "rms_window_s": RMS_WINDOW_S,
        "rms_stride_s": RMS_STRIDE_S,
        "lf_welch_nperseg": saved["lf_psd"]["nperseg"],
    }


def _write_verified_metrics(path: Path, metrics: dict) -> dict:
    """Write and reopen the native metrics pickle at path, returning its contents.

    Verify scalar metadata and exact array values, including zero-based AP
    column IDs, (channel, bin) metrics in uV or uV^2/Hz, and axes in s or Hz.
    """
    with path.open("wb") as stream:
        pickle.dump(metrics, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with path.open("rb") as stream:
        saved = pickle.load(stream)

    for field in ("generator", "version", "channel_ids"):
        if not np.array_equal(saved.get(field), metrics[field]):
            raise ValueError(f"Waveform metrics readback disagrees on {field}")
    for tag, axis_name in (("ap_rms", "times_s"), ("lf_rms", "times_s"), ("lf_psd", "frequencies_hz")):
        metric = saved[tag]
        for field, expected in metrics[tag].items():
            if not np.array_equal(metric.get(field), expected):
                raise ValueError(f"Waveform metrics readback disagrees on {tag}.{field}")
        if (metric["values"].shape != (CHANNEL_COUNT, metric[axis_name].size)
                or not np.isfinite(metric["values"]).all()):
            raise ValueError(f"Waveform metric {tag} has invalid dimensions or values")
    return saved


def _write_waveform_plots(assembly: Path, metrics: dict, display_rows: list[dict]) -> None:
    """Plot saved (channel, bin) metrics by geometry and verify the PNGs.

    Metrics are in AP disk order and carry axes in seconds or Hz. Rows
    supply zero-based AP indices and shank IDs in the order plotted.
    """
    from matplotlib.colors import LogNorm, Normalize
    from PIL import Image
    from src.visualization.viz_preprocessing import plot_heatmap

    display_columns = [row["ap_column"] for row in display_rows]
    shanks = np.array([row["shank"] for row in display_rows])
    for tag, title, axis_name, xlabel in (
        ("ap_rms", "AP RMS", "times_s", "Window start (s)"),
        ("lf_rms", "LF RMS", "times_s", "Window start (s)"),
        ("lf_psd", "LF Welch PSD", "frequencies_hz", "Frequency (Hz)"),
    ):
        metric = metrics[tag]
        axis = metric[axis_name]
        values = metric["values"][display_columns]
        tick_bins = np.linspace(0, axis.size - 1, min(axis.size, 7), dtype=int)
        ticks = {"ticks": tick_bins, "labels": [f"{x:.4g}" for x in axis[tick_bins]]}
        norm = None
        if tag == "lf_psd":
            positive = values[values > 0]
            if positive.size and positive.min() < positive.max():
                norm = LogNorm(vmin=positive.min(), vmax=positive.max())
            else:
                # A constant or silent spectrum has no logarithmic color range.
                norm = Normalize(vmin=0, vmax=positive.max() if positive.size else 1)
        path = assembly / WAVEFORM_ARTIFACTS[f"{tag}_plot"]
        plot_heatmap(
            values, title=title, xlabel=xlabel, xticks=ticks,
            colorbar_label=metric["units"], row_shanks=shanks, norm=norm, output_path=path,
        )
        with Image.open(path, formats=("PNG",)) as image:
            image.verify()


def _write_probe_layout(path: Path, stream_name: str, locations_um: np.ndarray, shanks: np.ndarray) -> None:
    """Render and check the PNG Path using AP-ordered recorded NP2014 sites.

    Positions have shape (channels, 2) in probe-wide (x, y) micrometers.
    Shanks are zero-based integers with shape (channels,). The stream name
    labels the plot. Raise if the PNG cannot be reopened and verified.
    """
    from PIL import Image
    from probeinterface import Probe

    probe = Probe(ndim=2, si_units="um", model_name="NP2014", manufacturer="imec")
    # The NP2014 contact is a 12 um square in the ProbeInterface catalogue.
    probe.set_contacts(locations_um, shapes="square", shape_params={"width": 12}, shank_ids=shanks.astype(str))
    preprocess_openephys._render_probe_channel_map(probe, stream_name, path, show=False)
    with Image.open(path, formats=("PNG",)) as image:
        image.verify()


def _write_verified_chanmap(
    path: Path, ap_binary: Path, sample_rate_hz: int, locations_um: np.ndarray, shanks: np.ndarray,
) -> None:
    """Write and verify a Kilosort MAT Path for the int16 AP binary Path.

    AP traces are stored as (frames, channels) at the verified rate in Hz.
    Positions have shape (channels, 2) in probe-wide (x, y) micrometers and
    shanks are zero-based integers with shape (channels,). Map rows follow AP
    columns, with shank IDs converted to one-based Kilosort groups.
    """
    from scipy.io import loadmat
    from spikeinterface.core import BinaryRecordingExtractor

    ap_column = np.arange(CHANNEL_COUNT, dtype=np.int32)
    recording = BinaryRecordingExtractor(
        file_paths=ap_binary,
        sampling_frequency=sample_rate_hz,
        dtype=DTYPE,
        num_channels=CHANNEL_COUNT,
        time_axis=0,
        channel_ids=ap_column,
    )
    recording.set_channel_locations(locations_um)
    groups = shanks + 1
    preprocess_openephys.write_kilosort_chanmap(recording, path, kcoords=groups)
    try:
        saved = loadmat(path, mat_dtype=True)
    except (ValueError, OSError, IndexError) as error:
        raise ValueError(f"Could not read chanMap.mat: {error}") from error
    expected = {
        "chanMap0ind": ap_column[:, None],
        "chanMap": (ap_column + 1)[:, None],
        "connected": np.ones((CHANNEL_COUNT, 1), dtype=bool),
        "xcoords": locations_um[:, [0]],
        "ycoords": locations_um[:, [1]],
        "kcoords": groups[:, None],
        "fs": np.array([[sample_rate_hz]]),
    }
    for key, values in expected.items():
        if not np.array_equal(saved.get(key), values):
            raise ValueError(f"chanMap.mat {key} does not match the verified AP channel map")


def _inspect_quality(
    assembly: Path,
    recording: Recording,
    span: SourceSpan,
    channels: list[dict],
    options: InspectionOptions,
    log: TextIO,
) -> None:
    """Classify each populated shank, then write and verify the quality reports.

    The assembly Path already exists. Recording, span, and AP-ordered channel
    rows follow build_inspection's contract. Detector input traces are shaped
    (span frames, shank channels) with original counts and per-channel gains
    in microvolts per count. Record detector settings and failures in the log.
    """
    import spikeinterface
    from spikeinterface.core import BinaryRecordingExtractor
    from spikeinterface.preprocessing import detect_bad_channels

    # Populate the extractor's metadata in the original interleaved file order.
    source_order = sorted(channels, key=lambda row: row["source_column"])
    source_ids = [row["source_column"] for row in source_order]
    if source_ids != list(range(CHANNEL_COUNT)):
        raise ValueError("Quality inspection requires exactly one row per source column")
    source = BinaryRecordingExtractor(
        file_paths=recording.binary,
        sampling_frequency=recording.sample_rate_hz,
        dtype=DTYPE,
        num_channels=CHANNEL_COUNT,
        time_axis=0,
        channel_ids=source_ids,
        gain_to_uV=[row["source_gain_uv_per_count"] for row in source_order],
        offset_to_uV=0.0,
    )
    source.set_channel_locations([[row["x_probe_um"], row["y_um"]] for row in source_order])
    excerpt = source.frame_slice(start_frame=span.start, end_frame=span.stop)
    columns_by_shank = defaultdict(list)
    for row in channels:
        columns_by_shank[row["shank"]].append(row["source_column"])

    detector_settings = {
        "method": "coherence+psd",
        "outside_channels_location": options.quality_outside_channels_location,
        "direction": options.quality_direction,
        "seed": options.quality_seed,
        "num_random_chunks": options.quality_num_random_chunks,
        "chunk_duration_s": options.quality_chunk_duration_s,
    }
    log.write(f"Channel quality settings: {json.dumps(detector_settings)}\n")
    labels_by_source_column = {}
    for shank, columns in sorted(columns_by_shank.items()):
        log.write(f"Channel quality shank {shank}: {len(columns)} channels\n")
        try:
            shank_recording = excerpt.select_channels(columns)
            bad_ids, labels = detect_bad_channels(recording=shank_recording, **detector_settings)
            labels_by_source_column.update(
                _validate_shank_quality(columns, shank_recording.channel_ids, bad_ids, labels)
            )
        except Exception as error:
            raise ValueError(f"Channel quality failed for shank {shank}: {error}") from error

    identity_columns = ("ap_column", "source_column", "source_channel_id", "shank")
    report_rows = []
    for row in channels:
        label = labels_by_source_column[row["source_column"]]
        report_rows.append({
            "channel_id": row["source_channel_id"],
            "label": label,
            "inside_brain": label != "out",
            "x_um": row["x_probe_um"],
            "y_um": row["y_um"],
            **{key: row[key] for key in identity_columns},
        })
    report_settings = {
        **detector_settings,
        "inspection_version": INSPECTION_VERSION,
        "spikeinterface_version": spikeinterface.__version__,
        "source_binary": str(recording.binary),
        "source_start_row": span.start,
        "source_stop_row": span.stop,
    }
    report = write_channel_quality_report(
        assembly, report_rows,
        [row["channel_id"] for row in report_rows if row["label"] != "good"],
        report_settings,
        identity_columns=identity_columns,
    )
    _verify_quality_report(report)


def _validate_shank_quality(
    expected_ids: list[int],
    selected_ids: np.ndarray,
    bad_ids: np.ndarray,
    labels: np.ndarray,
) -> dict[int, str]:
    """Check unique saved-column IDs and one supported string label per selected channel.

    The three arrays are one-dimensional. Labels follow selected_ids order;
    bad_ids contains exactly the non-good subset of selected_ids. Return a
    mapping from zero-based source column to its categorical label.
    """
    if selected_ids.shape != (len(expected_ids),) or set(selected_ids) != set(expected_ids):
        raise ValueError("Selected channel identities differ from the expected source columns")
    labels = np.asarray(labels)
    if labels.shape != selected_ids.shape or not np.isin(labels, ("good", "dead", "noise", "out")).all():
        raise ValueError("Expected one good, dead, noise, or out label per selected channel")
    bad_ids = np.asarray(bad_ids)
    if bad_ids.ndim != 1 or (bad_ids.size and not np.issubdtype(bad_ids.dtype, np.integer)):
        raise ValueError("Bad channel identities must be a one-dimensional array of source columns")
    bad_columns = set(bad_ids)
    if len(bad_columns) != bad_ids.size or bad_columns != set(selected_ids[labels != "good"]):
        raise ValueError("Bad channel identities must match the non-good labels without duplicates")
    return dict(zip(selected_ids.tolist(), labels.tolist()))


def _verify_quality_report(report: dict) -> None:
    """Validate both written reports against the AP-ordered rows and settings.

    The writer result has absolute Paths and a list of channel rows with
    zero-based column indices and micrometer coordinates. Raise if the saved
    CSV or JSON differs from the expected records.
    """
    metadata = dict(report)
    json_path = metadata.pop("channel_quality_path")
    csv_path = metadata.pop("channel_quality_csv_path")
    if json.loads(json_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError("Channel quality JSON does not match the expected settings and channel rows")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = [
        {**{key: str(value) for key, value in row.items()}, "is_good": str(row["label"] == "good")}
        for row in metadata["channels"]
    ]
    if rows != expected:
        raise ValueError("Channel quality CSV does not match the expected channel rows")
