"""Contract tests for CT031-style Open Ephys input, inspection, and publication."""

import csv
import importlib
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest


CHANNEL_COUNT = 384
OE_GAIN = 0.195  # uV per Open Ephys count
NATIVE_GAIN = 3.02734375  # uV per SpikeGLX count
SAMPLE_RATE = 30000
STREAM_FOLDER = "Neuropix-PXI-106.ProbeB"


@pytest.fixture
def input_api():
    """Return the CatGT input module."""
    return importlib.import_module("src.preprocessing.openephys_catgt_input")


@pytest.fixture
def run_batch():
    """Return the CatGT batch entry point."""
    return importlib.import_module("src.preprocessing.openephys_catgt").run_batch


def probe_sites():
    """Return 384 (shank, local electrode, local x, local y) tuples in channel order.

    Indices are zero-based and coordinates are in um relative to each shank tip.
    """
    block_shanks = (3, 2, 3, 2, 1, 0, 1, 0)
    block_starts = (192, 192, 240, 240, 192, 192, 240, 240)
    sites = []
    for shank, start in zip(block_shanks, block_starts):
        for electrode in range(start, start + 48):
            sites.append((shank, electrode, 27 + 32 * (electrode % 2), 15 * (electrode // 2)))
    return sites


@pytest.fixture
def native_meta(tmp_path):
    """Return a Path to synthetic NP2014 SpikeGLX reference metadata."""
    path = tmp_path / "native.ap.meta"
    imro = "(NP2014,384)" + "".join(
        f"({channel} {shank} 0 0 {electrode})"
        for channel, (shank, electrode, _, _) in enumerate(probe_sites())
    )
    geometry = "(NP2014,4,250,70)" + "".join(
        f"({shank}:{x}:{y}:1)" for shank, _, x, y in probe_sites()
    )
    channel_map = "(384,0,1)" + "".join(
        f"(AP{channel};{channel}:{channel})" for channel in range(CHANNEL_COUNT)
    ) + "(SY0;384:384)"
    path.write_text(
        "typeThis=imec\nimDatPrb_pn=NP2014\nimDatPrb_type=2013\nimDatPrb_sn=999999\n"
        "imAiRangeMax=0.62\nimAiRangeMin=-0.62\nimMaxInt=2048\nimChan0apGain=100\n"
        "imChan0Ref=ext\nimSampRate=30000\nimSvyNShanks=4\nimColsPerShank=2\n"
        "imX0EvenRow=27\nimX0OddRow=27\nimXPitch=32\nimZPitch=15\n"
        "imRowsPerShank=640\nacqApLfSy=384,0,1\nsnsApLfSy=384,0,1\n"
        "snsSaveChanSubset=0:384\nnSavedChans=385\nfirstSample=0\n"
        f"~imroTbl={imro}\n~snsGeomMap={geometry}\n~snsChanMap={channel_map}\n",
        encoding="ascii",
    )
    return path


@pytest.fixture
def make_source(tmp_path):
    """Return a factory for synthetic Open Ephys binaries, sidecars, and counts."""
    def create(
        session_name,
        *,
        counters=None,
        source_order=None,
        gain=OE_GAIN,
        codes=None,
        sites=None,
        mismatch=False,
        malformed=False,
    ):
        """Return binary Path and int16 counts shaped (source rows, acquisition channels).

        session_name is a str. counters is a 1-D int64 acquisition-sample array.
        source_order permutes the 384 zero-based acquisition columns in the file.
        gain is uV per source count, scalar or a length-384 vector in acquisition order.
        codes optionally supplies counts in acquisition order. sites optionally supplies
        384 (zero-based shank, electrode, x in um, y in um) tuples in acquisition order.
        mismatch changes a sidecar site ID. malformed adds one partial-frame byte.
        """
        if counters is None:
            counters = np.arange(1000, 1037, dtype=np.int64)
        if source_order is None:
            source_order = np.arange(CHANNEL_COUNT)
        if sites is None:
            sites = probe_sites()
        gains = np.broadcast_to(gain, (CHANNEL_COUNT,)).tolist()
        if codes is None:
            codes = (np.arange(counters.size)[:, None] * 31 + np.arange(CHANNEL_COUNT))
            codes = (codes % 1001 - 500).astype("<i2")
        node = tmp_path / session_name / "ephys/raw/OpenEphys/acquisition/Record Node 108"
        recording = node / "experiment1/recording1"
        binary = recording / "continuous" / STREAM_FOLDER / "continuous.dat"
        binary.parent.mkdir(parents=True)
        codes[:, source_order].tofile(binary)
        if malformed:
            with binary.open("ab") as stream:
                stream.write(b"\x00")
        np.save(binary.with_name("sample_numbers.npy"), counters)
        np.save(binary.with_name("timestamps.npy"), np.arange(counters.size) / SAMPLE_RATE)

        xml = ET.Element("SETTINGS")
        ET.SubElement(ET.SubElement(xml, "INFO"), "VERSION").text = "1.0.2"
        chain = ET.SubElement(xml, "SIGNALCHAIN")
        source = ET.SubElement(
            chain, "PROCESSOR", name="Neuropix-PXI", pluginName="Neuropix-PXI",
            nodeId="106", libraryVersion="2.1.1",
        )
        ET.SubElement(source, "STREAM", name="ProbeB", sample_rate=str(SAMPLE_RATE), channel_count="384")
        record_node = ET.SubElement(chain, "PROCESSOR", name="Record Node", nodeId="108")
        ET.SubElement(record_node, "STREAM", name="ProbeB", sample_rate=str(SAMPLE_RATE), channel_count="384")
        editor = ET.SubElement(source, "EDITOR")
        custom = ET.SubElement(editor, "CUSTOM_PARAMETERS")
        probe = ET.SubElement(
            custom, "NP_PROBE", probe_part_number="NP2014", probe_serial_number="123456",
            referenceChannel="Ext", referenceChannelIndex="0", isEnabled="1", port="1", dock="1",
            probe_name="Neuropixels 2.0 - Multishank", custom_probe_name="123456", slot="2",
        )
        maps = {
            name: ET.SubElement(probe, name)
            for name in ("CHANNELS", "ELECTRODE_INDEX", "ELECTRODE_XPOS", "ELECTRODE_YPOS")
        }
        channels = {}
        for channel, (shank, electrode, x, y) in enumerate(sites):
            name = f"CH{channel}"
            global_electrode = shank * 1280 + electrode
            bank = electrode // CHANNEL_COUNT
            for tag, value in zip(maps, (f"{bank}:{shank}", global_electrode, x + shank * 250, y)):
                maps[tag].set(name, str(value))
            channels[channel] = {
                "channel_name": name,
                "description": "Neuropixels electrode",
                "identifier": "neuropixels.electrode",
                "history": "Neuropix-PXI -> Record Node",
                "bit_volts": gains[channel],
                "units": "uV",
                "type": 0,
                "channel_metadata": [{
                    "name": "electrode_index", "identifier": "neuropixels.electrode_index",
                    "description": "Electrode index for this channel",
                    "type": "uint16", "length": 1,
                    "value": [global_electrode + int(mismatch and channel == 383)],
                }],
            }
        ET.ElementTree(xml).write(node / "settings.xml", encoding="ascii")
        stream = {
            "folder_name": STREAM_FOLDER + "/",
            "sample_rate": SAMPLE_RATE,
            "source_processor_name": "Neuropix-PXI",
            "source_processor_id": 106,
            "stream_name": "ProbeB",
            "recorded_processor": "Record Node",
            "recorded_processor_id": 108,
            "num_channels": CHANNEL_COUNT,
            "channels": [channels[channel] for channel in source_order],
        }
        (recording / "structure.oebin").write_text(
            json.dumps({"GUI version": "1.0.2", "continuous": [stream], "events": [], "spikes": []}),
            encoding="ascii",
        )
        return binary, codes

    return create


def test_reordered_four_shank_staging(input_api, make_source, native_meta, tmp_path):
    """Verify all reconstructed sites and calibrated first/last column readback."""
    from src.preprocessing.preprocess_io import get_binary_gain_factors, read_binary

    binary, codes = make_source("subject", source_order=np.arange(CHANNEL_COUNT)[::-1])
    recording = input_api.inspect_input(input_api.InputSpec(binary, rows=(1, 37)), native_meta)
    assert recording.session_root == tmp_path / "subject"
    output = tmp_path / "excerpt.ap.bin"
    span = input_api.validate_contiguous_span(recording)
    input_api.stage_input(recording, span, output)

    traces, meta, rate, shape = read_binary(output)
    assert rate == SAMPLE_RATE
    assert shape == (CHANNEL_COUNT, 36)  # Existing SpikeGLX reader is channel-major.
    assert not traces.flags.writeable
    assert meta["imDatPrb_sn"] == "123456"
    assert meta["firstSample"] == "0"
    assert meta["acqApLfSy"] == "384,0,1"
    assert meta["snsApLfSy"] == "384,0,0"
    assert meta["snsSaveChanSubset"] == "0:383"
    expected_imro = [
        f"{channel} {shank} 0 0 {electrode}"
        for channel, (shank, electrode, _, _) in enumerate(probe_sites())
    ]
    assert re.findall(r"\(([^()]*)\)", meta["imroTbl"]) == ["NP2014,384", *expected_imro]
    assert re.findall(r"\(([^()]*)\)", meta["snsGeomMap"])[1:] == [
        f"{shank}:{x}:{y}:1" for shank, _, x, y in probe_sites()
    ]

    selected = [0, 383]
    gains = get_binary_gain_factors(meta, selected)
    np.testing.assert_allclose(gains, NATIVE_GAIN)
    source_uv = codes[1:37, selected].T * OE_GAIN
    np.testing.assert_array_equal(traces[selected], np.rint(source_uv / NATIVE_GAIN))
    assert np.max(np.abs(traces[selected] * gains[:, None] - source_uv)) <= NATIVE_GAIN / 2 + 1e-6


def test_mismatched_optional_imro_warns(input_api, make_source, native_meta, tmp_path):
    """Report a mismatched optional IMRO while keeping the verified recording."""
    binary, _ = make_source("subject")
    imro = tmp_path / "optional.imro"
    imro.write_text(
        "(NP2014,384)" + "".join(
            f"({channel} {shank} 0 0 {electrode + int(channel == 383)})"
            for channel, (shank, electrode, _, _) in enumerate(probe_sites())
        ),
        encoding="ascii",
    )
    with pytest.warns(UserWarning, match=r"(?i)imro"):
        recording = input_api.inspect_input(input_api.InputSpec(binary, imro=imro), native_meta)
    assert len(recording.channels) == CHANNEL_COUNT


@pytest.mark.parametrize(
    ("fixture_options", "message"),
    [({"mismatch": True}, "electrode|geometry"), ({"malformed": True}, "frame|byte")],
)
def test_rejects_invalid_input(input_api, make_source, native_meta, fixture_options, message):
    """Reject inconsistent electrode metadata and binaries with a partial frame."""
    binary, _ = make_source("subject", **fixture_options)
    with pytest.raises(ValueError, match=message):
        input_api.inspect_input(input_api.InputSpec(binary), native_meta)


def test_reports_contiguous_excerpt_in_original_rows(input_api, make_source, native_meta):
    """Report original zero-based row bounds and the first acquisition sample."""
    counters = np.r_[np.arange(100, 113), np.arange(200, 215), np.arange(10, 19)]
    binary, _ = make_source("subject", counters=counters)
    recording = input_api.inspect_input(input_api.InputSpec(binary, rows=(15, 28)), native_meta)
    span = input_api.validate_contiguous_span(recording)
    assert (span.start, span.stop, span.first_sample) == (15, 28, 202)


@pytest.mark.parametrize("start, row, previous, current", [(2, 13, 112, 200), (15, 28, 214, 10)])
def test_reports_first_discontinuity_in_original_rows(
    input_api, make_source, native_meta, start, row, previous, current,
):
    """Reject a gap or reset and identify its zero-based row and adjacent counters."""
    counters = np.r_[np.arange(100, 113), np.arange(200, 215), np.arange(10, 19)]
    binary, _ = make_source("subject", counters=counters)
    recording = input_api.inspect_input(input_api.InputSpec(binary, rows=(start, 34)), native_meta)
    with pytest.raises(ValueError) as error:
        input_api.validate_contiguous_span(recording)
    message = str(error.value)
    assert re.search(rf"\brow\D*{row}\b", message)
    assert re.search(rf"\b{previous}\b.*\b{current}\b", message)


def test_rejects_native_adc_overflow(input_api, make_source, native_meta, tmp_path):
    """Reject values that fit int16 but exceed the native NP2014 ADC interval."""
    codes = np.zeros((37, CHANNEL_COUNT), dtype="<i2")
    codes[5, 383] = 2048
    binary, _ = make_source("subject", codes=codes, gain=NATIVE_GAIN)
    recording = input_api.inspect_input(input_api.InputSpec(binary), native_meta)
    span = input_api.validate_contiguous_span(recording)
    output = tmp_path / "overflow.ap.bin"
    with pytest.raises(ValueError, match=r"(?i)ADC|overflow|range"):
        input_api.stage_input(recording, span, output)


@pytest.fixture
def install_dir(tmp_path):
    """Return the installation directory Path for an executable CatGT fixture."""
    directory = tmp_path / "CatGT installation"
    directory.mkdir()
    path = directory / "CatGT"
    path.write_text(
        "#!/bin/sh\n"
        f'exec "{sys.executable}" "{Path(__file__).with_name("catgt_fixture_wrapper.py")}" "$@"\n',
        encoding="ascii",
    )
    path.chmod(0o755)
    return directory


def test_dry_run_does_not_map_waveforms_or_create_outputs(
    input_api, run_batch, make_source, install_dir, native_meta, tmp_path, monkeypatch,
):
    """Plan the excerpt without mapping the counts file or writing outputs."""
    binary, _ = make_source("subject")
    original_memmap = np.memmap

    def guarded_memmap(filename, *args, **kwargs):
        """Accept NumPy memmap parameters and allow mapping only sidecar files."""
        if isinstance(filename, (str, bytes, Path)):
            assert Path(os.fsdecode(filename)) != binary, "dry run mapped the waveform file"
        return original_memmap(filename, *args, **kwargs)

    monkeypatch.setattr(np, "memmap", guarded_memmap)
    result = run_batch(
        [input_api.InputSpec(binary, rows=(2, 29))],
        install_dir=install_dir, native_meta=native_meta, dry_run=True,
    )
    assert result["failed"] == 0
    assert result["inputs"][0]["status"] == "dry_run"
    assert not (tmp_path / "subject/ephys/derived").exists()


def test_batch_publishes_flat_pairs_and_cleans_failed_and_successful_runs(
    input_api, run_batch, make_source, install_dir, native_meta, tmp_path,
):
    """Publish one AP pair and one LF pair, and clean session-local work paths."""
    broken, _ = make_source("broken session")
    good, _ = make_source("good session")
    broken_codes = np.fromfile(broken, dtype="<i2").reshape(-1, CHANNEL_COUNT)
    broken_codes[17, 0] = 12345  # CatGT fixture fails when this converted value is present.
    broken_codes.tofile(broken)
    good_spec = input_api.InputSpec(good, rows=(3, 35))
    bad_spec = input_api.InputSpec(broken)
    good_destination = input_api.inspect_input(good_spec, native_meta).destination
    bad_destination = input_api.inspect_input(bad_spec, native_meta).destination
    result = run_batch(
        [bad_spec, good_spec], install_dir=install_dir, native_meta=native_meta,
    )

    assert result["failed"] == 1
    assert [item["status"] for item in result["inputs"]] == ["failed", "success"]
    assert not bad_destination.exists()
    assert "exit status 9" in result["inputs"][0]["error"]
    for source, spec, item in zip((broken, good), (bad_spec, good_spec), result["inputs"]):
        derived = input_api.inspect_input(spec, native_meta).session_root / "ephys/derived"
        log = Path(item["log_path"]).read_text(encoding="utf-8")
        staged, = re.findall(r"^Fixture staged input: (.+)$", log, re.MULTILINE)
        output, = re.findall(r"^Fixture output directory: (.+)$", log, re.MULTILINE)
        staged_path, output_dir = Path(staged), Path(output)
        assert staged_path.name == f"{source.stem}_g0_t0.imec0.ap.bin"
        for path in (staged_path, output_dir):
            assert path.is_relative_to(derived)
            assert not (derived / path.relative_to(derived).parts[0]).exists()

    validation = json.loads((good_destination / "validation.json").read_text(encoding="utf-8"))
    keys = ("source_start_row", "source_stop_row", "first_acquisition_sample", "lf_decimation")
    assert tuple(validation[key] for key in keys) == (3, 35, 1003, 12)
    assert "segments" not in validation
    assert validation["stage"]
    assert set(validation["outputs"]) == {"ap", "lf"}
    prefix = f"{good.stem}_g0_tcat.imec0"
    assert {path.name for path in good_destination.iterdir()} == {
        "validation.json", *(f"{prefix}.{band}.{suffix}"
                             for band in ("ap", "lf") for suffix in ("bin", "meta")),
    }
    assert (good_destination / f"{prefix}.ap.bin").stat().st_size == 32 * CHANNEL_COUNT * 2
    assert (good_destination / f"{prefix}.lf.bin").stat().st_size == 3 * CHANNEL_COUNT * 2

    marker = good_destination / "existing.txt"
    marker.write_text("keep", encoding="ascii")
    rerun = run_batch(
        [good_spec], install_dir=install_dir, native_meta=native_meta,
    )
    assert rerun["failed"] == 1
    assert marker.read_text(encoding="ascii") == "keep"


def test_batch_publishes_with_one_directory_rename(
    input_api, run_batch, make_source, install_dir, native_meta, monkeypatch,
):
    """Observe one ordinary directory rename into the canonical output path."""
    binary, _ = make_source("subject")
    spec = input_api.InputSpec(binary)
    destination = input_api.inspect_input(spec, native_meta).destination
    renamed_directories = []
    original_rename = os.rename

    def record_rename(source, target, **directory_fds):
        """Record the source directory Path for a rename to the final path."""
        if Path(target) == destination:
            source_directory = Path(source)
            assert source_directory.is_dir()
            assert (source_directory / "validation.json").is_file()
            renamed_directories.append(source_directory)
        original_rename(source, target, **directory_fds)

    monkeypatch.setattr(os, "rename", record_rename)
    result = run_batch([spec], install_dir=install_dir, native_meta=native_meta)

    assert result["failed"] == 0, result["inputs"]
    assert len(renamed_directories) == 1
    assert destination.is_dir()
    assert not destination.is_symlink()
    assert not renamed_directories[0].exists()


@pytest.mark.parametrize("collision", ["empty_directory", "dangling_symlink"])
def test_batch_preserves_destination_created_during_processing(
    input_api, run_batch, make_source, install_dir, native_meta, monkeypatch, collision,
):
    """Preserve a late destination collision and clean the unpublished work."""
    binary, _ = make_source("subject")
    spec = input_api.InputSpec(binary)
    recording = input_api.inspect_input(spec, native_meta)
    destination = recording.destination
    missing_target = Path("missing-output")
    catgt = importlib.import_module("src.preprocessing.openephys_catgt")
    original_run_catgt = catgt._run_catgt

    def run_catgt_with_collision(recording, span, work, assembly, log, executable):
        """Assemble verified output, add a collision, and return validation metadata.

        Accept the same recording and sample span, Paths, and open log as
        _run_catgt. Return its validation dict with waveform shapes and units unchanged.
        """
        validation = original_run_catgt(recording, span, work, assembly, log, executable)
        assert not os.path.lexists(destination)
        if collision == "empty_directory":
            destination.mkdir()
        else:
            destination.symlink_to(missing_target, target_is_directory=True)
        return validation

    monkeypatch.setattr(catgt, "_run_catgt", run_catgt_with_collision)
    result = run_batch([spec], install_dir=install_dir, native_meta=native_meta)

    assert result["failed"] == 1
    item, = result["inputs"]
    assert item["status"] == "failed"
    assert "exists" in item["error"]
    assert str(destination) in item["error"]
    if collision == "empty_directory":
        assert destination.is_dir()
        assert not list(destination.iterdir())
    else:
        assert destination.readlink() == missing_target
        assert not destination.exists()
    assert not list((recording.session_root / "ephys" / "derived").glob(".catgt-*"))


@pytest.mark.parametrize("dry_run", [True, False])
def test_batch_rejects_discontinuity_before_catgt(
    input_api, run_batch, make_source, install_dir, native_meta, dry_run,
):
    """Reject nonconsecutive source samples before any CatGT execution or publication."""
    counters = np.r_[np.arange(1000, 1017), np.arange(2000, 2020)]
    binary, _ = make_source("discontinuity", counters=counters)
    spec = input_api.InputSpec(binary, rows=(3, 35))
    recording = input_api.inspect_input(spec, native_meta)

    result = run_batch([spec], install_dir=install_dir, native_meta=native_meta, dry_run=dry_run)

    assert result["failed"] == 1
    item, = result["inputs"]
    assert re.search(r"\brow\D*17\b.*\b1016\b.*\b2000\b", item["error"])
    assert not recording.destination.exists()
    if item.get("log_path"):
        assert "Fixture staged input:" not in Path(item["log_path"]).read_text(encoding="utf-8")


def test_cli_dry_run_default_and_partial_failure_exit(make_source, install_dir, native_meta, tmp_path):
    """Exercise the executable launcher and verify its batch exit status."""
    bad, _ = make_source("bad", malformed=True)
    good, _ = make_source("good")
    launcher = Path(__file__).resolve().parents[1] / "run_openephys_preprocessing.py"
    command = [
        sys.executable, str(launcher),
        "--catgt-input", str(good), "--catgt-install-dir", str(install_dir),
        "--catgt-native-meta", str(native_meta),
    ]
    dry = subprocess.run(command, capture_output=True, text=True, check=False)
    assert dry.returncode == 0, dry.stderr
    assert "dry" in dry.stdout.lower()
    assert not (tmp_path / "good/ephys/derived").exists()
    actual = subprocess.run(
        [*command, "--catgt-input", str(bad), "--catgt-run"],
        capture_output=True, text=True, check=False,
    )
    assert actual.returncode == 1, actual.stderr
    assert len(list((tmp_path / "good/ephys/derived").rglob("*_tcat.imec0.ap.bin"))) == 1
    assert not list((tmp_path / "bad/ephys/derived").rglob("*_tcat.imec0.ap.bin"))


@pytest.fixture
def configured_launcher(monkeypatch, install_dir, native_meta):
    """Return the launcher module with CatGT settings pointing only to fixture paths."""
    launcher = importlib.import_module("run_openephys_preprocessing")
    for setting, value in {
        "USE_CATGT": True,
        "DRY_RUN": True,
        "CATGT_INPUTS": [],
        "CATGT_INSTALL_DIR": install_dir,
        "CATGT_CLUSTER_INSTALL_DIR": install_dir,
        "CATGT_NATIVE_META": native_meta,
        "RUN_ON_CLUSTER": False,
    }.items():
        monkeypatch.setattr(launcher, setting, value, raising=False)

    def unexpected_legacy_workflow(stage):
        """Raise for any str workflow stage if CatGT settings were ignored."""
        pytest.fail(f"CatGT settings unexpectedly selected the legacy {stage} stage")

    monkeypatch.setattr(launcher, "validate_workflow_configuration", unexpected_legacy_workflow)
    monkeypatch.setattr(launcher, "run_hpc_workflow", unexpected_legacy_workflow)
    return launcher


@pytest.mark.parametrize("dry_run, expected_status", [(True, "dry_run"), (False, "success")])
def test_no_argument_settings_dispatch_catgt(
    configured_launcher, make_source, tmp_path, monkeypatch, dry_run, expected_status,
):
    """Check CatGT dispatch for a bool dry-run flag and a zero-based row excerpt."""
    good, _ = make_source("good")
    bad, _ = make_source("bad", malformed=True)
    monkeypatch.setattr(configured_launcher, "DRY_RUN", dry_run)
    for setting in ("CATGT_WRITE_CHANNEL_QUALITY", "CATGT_SAVE_PROBE_LAYOUT",
                    "CATGT_WRITE_CHANMAP", "CATGT_RUN_INSPECTION"):
        monkeypatch.setattr(configured_launcher, setting, False, raising=False)
    monkeypatch.setattr(configured_launcher, "CATGT_INPUTS", [
        {"binary": str(bad)},
        {
            "binary": good,
            "rows": [2, 29] if dry_run else (2, 29),
            "run_label": "configured",
            "sample_numbers": good.with_name("sample_numbers.npy"),
        },
    ])

    result = configured_launcher.main([])

    assert result["dry_run"] is dry_run
    assert result["failed"] == 1
    bad_result, good_result = result["inputs"]
    assert bad_result["status"] == "failed"
    assert bad_result["error"]
    assert good_result["status"] == expected_status
    assert good_result["rows"] == (2, 29)
    derived = tmp_path / "good/ephys/derived"
    if dry_run:
        assert not derived.exists()
        assert not (tmp_path / "bad/ephys/derived").exists()
    else:
        ap_path, = derived.rglob("*_tcat.imec0.ap.bin")
        destination = Path(good_result["destination"])
        assert destination.name.endswith("_configured")
        assert ap_path == destination / f"{good.stem}_g0_tcat.imec0.ap.bin"
        assert ap_path.stat().st_size == (29 - 2) * CHANNEL_COUNT * 2
        assert not list((tmp_path / "bad/ephys/derived").rglob("*_tcat.imec0.ap.bin"))


def test_no_argument_settings_reject_invalid_rows(configured_launcher, make_source, monkeypatch, capsys):
    """Check that a string row bound in editable settings has an actionable error."""
    binary, _ = make_source("invalid-rows")
    monkeypatch.setattr(configured_launcher, "CATGT_INPUTS", [{"binary": binary, "rows": (0, "2")}])

    with pytest.raises(SystemExit) as error:
        configured_launcher.main([])

    assert error.value.code == 2
    assert "rows" in capsys.readouterr().err


def test_explicit_cli_ignores_editable_catgt_settings(
    configured_launcher, make_source, install_dir, native_meta, tmp_path, monkeypatch,
):
    """Use fixture CLI paths while all editable settings contain unusable values."""
    binary, _ = make_source("explicit-cli")
    for setting in ("CATGT_INSTALL_DIR", "CATGT_NATIVE_META"):
        monkeypatch.setattr(configured_launcher, setting, tmp_path / "unused")
    monkeypatch.setattr(configured_launcher, "DRY_RUN", False)

    summary = configured_launcher.main([
        "--catgt-input", str(binary), "--catgt-install-dir", str(install_dir),
        "--catgt-native-meta", str(native_meta),
    ])

    assert summary["dry_run"] is True
    assert summary["failed"] == 0
    assert summary["inputs"][0]["source"] == str(binary)
    assert not (tmp_path / "explicit-cli/ephys/derived").exists()


@pytest.mark.parametrize("run_on_cluster", [False, True])
def test_no_argument_dry_run_reports_selected_catgt_install_dir(
    configured_launcher, make_source, install_dir, tmp_path,
    monkeypatch, capsys, run_on_cluster,
):
    """Report the editable workstation or cluster CatGT path in dry-run JSON."""
    binary, _ = make_source(f"cluster-selection-{run_on_cluster}")
    cluster_install_dir = tmp_path / "cluster-catgt"
    cluster_install_dir.symlink_to(install_dir, target_is_directory=True)
    workstation_install_dir = install_dir if not run_on_cluster else tmp_path / "unused-workstation-catgt"
    editable_cluster_install_dir = cluster_install_dir if run_on_cluster else tmp_path / "unused-cluster-catgt"
    monkeypatch.setattr(configured_launcher, "CATGT_INPUTS", [{"binary": binary}])
    monkeypatch.setattr(configured_launcher, "CATGT_INSTALL_DIR", workstation_install_dir)
    monkeypatch.setattr(
        configured_launcher, "CATGT_CLUSTER_INSTALL_DIR", editable_cluster_install_dir, raising=False
    )
    monkeypatch.setattr(configured_launcher, "RUN_ON_CLUSTER", run_on_cluster, raising=False)

    summary = configured_launcher.main([])

    expected_install_dir = cluster_install_dir if run_on_cluster else install_dir
    assert summary["catgt_install_dir"] == str(expected_install_dir)
    assert summary["failed"] == 0
    assert summary["inputs"][0]["status"] == "dry_run"
    printed_summary = json.loads(capsys.readouterr().out)
    assert printed_summary["catgt_install_dir"] == str(expected_install_dir)
    assert summary["dry_run"] is True


def test_explicit_cli_install_dir_wins_when_cluster_flag_is_true(
    configured_launcher, make_source, install_dir, native_meta, tmp_path, monkeypatch,
):
    """Keep the explicit CLI CatGT path when the editable cluster flag is enabled."""
    binary, _ = make_source("explicit-cli-cluster")
    cluster_install_dir = tmp_path / "cluster-catgt"
    monkeypatch.setattr(configured_launcher, "RUN_ON_CLUSTER", True, raising=False)
    monkeypatch.setattr(configured_launcher, "CATGT_CLUSTER_INSTALL_DIR", cluster_install_dir, raising=False)

    summary = configured_launcher.main([
        "--catgt-input", str(binary), "--catgt-install-dir", str(install_dir),
        "--catgt-native-meta", str(native_meta),
    ])

    assert summary["catgt_install_dir"] == str(install_dir)
    assert summary["failed"] == 0
    assert summary["dry_run"] is True


@pytest.fixture
def lab_install_dir():
    """Return the absolute CatGT installation Path if real integration is enabled."""
    configured_path = os.environ.get("EPHYS_TEST_CATGT_INSTALL_DIR")
    if not configured_path:
        pytest.skip("Set EPHYS_TEST_CATGT_INSTALL_DIR to the lab CatGT installation directory")
    path = Path(configured_path).resolve()
    assert (path / "CatGT").is_file()
    return path


def test_lab_catgt_no_sy_pass_through_and_profile(
    lab_install_dir, input_api, run_batch, make_source, native_meta, tmp_path,
):
    """Verify native count parity, the configured bands, and repeat-run bytes."""
    from src.preprocessing.preprocess_io import read_binary

    # Use exact native ADC units so the independently generated counts
    # can serve as the waveform reference for both staged and pass-through data.
    counters = np.arange(1000, 46000, dtype=np.int64)
    time_s = np.arange(counters.size) / SAMPLE_RATE
    codes = np.zeros((counters.size, CHANNEL_COUNT), dtype="<i2")
    codes[:, 0] = np.rint(40 * np.sin(2 * np.pi * 10 * time_s)).astype("<i2")
    codes[:, 383] = np.rint(40 * np.sin(2 * np.pi * 1000 * time_s)).astype("<i2")
    # This permutation puts the known tones far from their final AP/LF columns.
    source_order = np.random.default_rng(45).permutation(CHANNEL_COUNT)
    binary, _ = make_source(
        "tones", counters=counters, gain=NATIVE_GAIN, codes=codes, source_order=source_order,
    )
    spec = input_api.InputSpec(binary, rows=(1, counters.size))
    recording = input_api.inspect_input(spec, native_meta)
    span = input_api.validate_contiguous_span(recording)
    stage = tmp_path / "stage"
    staged = stage / "native_g0/native_g0_imec0/native_g0_t0.imec0.ap.bin"
    staged.parent.mkdir(parents=True)
    input_api.stage_input(recording, span, staged)
    assert staged.read_bytes() == codes[1:].tobytes()
    output = tmp_path / "pass_through"
    output.mkdir()
    launcher = Path(__file__).resolve().parents[1] / "src/shell_scripts/run_catgt.sh"
    result = subprocess.run(
        [
            "/bin/sh", str(launcher), str(lab_install_dir / "CatGT"),
            f"-dir={stage}", f"-dest={output}", "-run=native", "-g=0", "-t=0", "-prb=0",
            "-prb_fld", "-out_prb_fld", "-ap", "-no_auto_sync", "-no_tshift", "-startsecs=0",
        ],
        cwd=tmp_path, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    passed, = output.rglob("*_tcat.imec0.ap.bin")
    assert passed.read_bytes() == staged.read_bytes()

    def process(specs):
        """Return successful runner results for a list of CatGT InputSpec items."""
        batch = run_batch(
            specs, install_dir=lab_install_dir, native_meta=native_meta,
        )
        assert batch["failed"] == 0, batch
        return batch

    process([spec])
    ap_path, = recording.destination.rglob("*_tcat.imec0.ap.bin")
    lf_path, = recording.destination.rglob("*_tcat.imec0.lf.bin")
    ap, ap_meta, ap_rate, ap_shape = read_binary(ap_path)
    lf, lf_meta, lf_rate, lf_shape = read_binary(lf_path)
    assert ap_rate == 30000 and ap_shape == (384, len(counters) - 1)
    assert lf_rate == 2500 and lf_shape == (384, 1 + (len(counters) - 2) // 12)
    assert ap_meta["firstSample"] == lf_meta["firstSample"] == "0"
    # Compare interior samples, away from filter transients at both ends.
    assert np.std(ap[383, 9000:-9000]) > 5 * np.std(ap[0, 9000:-9000])
    assert np.std(lf[0, 750:-750]) > 5 * np.std(lf[383, 750:-750])
    assert np.std(ap[383, 9000:-9000]) > 1
    assert np.std(lf[0, 750:-750]) > 1

    # A second pair verifies the passbands and column identity independently of metadata.
    for data, rate, column, frequency, margin in (
        (ap, ap_rate, 383, 1000, 9000), (lf, lf_rate, 0, 10, 750),
    ):
        inside = data[column, margin:-margin].astype(float)
        frequencies = np.fft.rfftfreq(inside.size, 1 / rate)
        peak_hz = frequencies[1 + np.argmax(np.abs(np.fft.rfft(inside))[1:])]
        assert abs(peak_hz - frequency) <= rate / inside.size

    other, _ = make_source("other", counters=counters, gain=NATIVE_GAIN, codes=codes)
    repeat = input_api.InputSpec(binary, rows=spec.rows, run_label="repeat")
    process([repeat, input_api.InputSpec(other)])
    destination = input_api.inspect_input(repeat, native_meta).destination
    repeat_ap, = destination.rglob("*_tcat.imec0.ap.bin")
    repeat_lf, = destination.rglob("*_tcat.imec0.lf.bin")
    assert repeat_ap.read_bytes() == ap_path.read_bytes()
    assert repeat_lf.read_bytes() == lf_path.read_bytes()

    validation = read_validation(recording.destination)
    for ap_column in (0, 383):
        channel = validation["channels"][ap_column]
        assert channel["ap_column"] == ap_column
        assert channel["source_column"] == int(np.argsort(source_order)[ap_column])
        assert channel["source_channel_id"] == f"CH{ap_column}"


def inspection_options(**kwargs):
    """Return CatGT InspectionOptions from bool toggles and optional numeric QC settings."""
    module = importlib.import_module("src.preprocessing.openephys_catgt_inspection")
    return module.InspectionOptions(**kwargs)


def read_validation(destination):
    """Return the decoded manifest dict from a CatGT run directory Path."""
    return json.loads((destination / "validation.json").read_text(encoding="utf-8"))


def test_published_channel_rows_and_binary_metadata(
    input_api, run_batch, make_source, install_dir, native_meta,
):
    """Verify the baseline manifest, source identities, gains, and both final metadata paths."""
    from src.preprocessing.preprocess_io import read_binary

    saved_order = np.random.default_rng(51).permutation(CHANNEL_COUNT)
    gains = OE_GAIN + np.arange(CHANNEL_COUNT) / 10000
    binary, codes = make_source("mapping", source_order=saved_order, gain=gains)
    spec = input_api.InputSpec(binary, rows=(3, 35))
    result = run_batch([spec], install_dir=install_dir, native_meta=native_meta)
    assert result["failed"] == 0, result
    destination = Path(result["inputs"][0]["destination"])
    validation = read_validation(destination)
    assert validation["validation_version"] == 3

    source_columns = np.argsort(saved_order)
    channels = validation["channels"]
    assert len(channels) == CHANNEL_COUNT
    for ap_column, (shank, electrode, x, y) in enumerate(probe_sites()):
        row = channels[ap_column]
        expected = {
            "ap_column": ap_column, "source_column": source_columns[ap_column],
            "source_channel_id": f"CH{ap_column}", "acquisition_channel": ap_column,
            "shank": shank, "electrode": electrode, "bank": 0, "x_shank_um": x,
            "x_probe_um": x + 250 * shank, "y_um": y,
        }
        assert {key: row[key] for key in expected} == expected
        assert row["source_gain_uv_per_count"] == pytest.approx(gains[ap_column])
        for band in ("ap", "lf"):
            assert row[f"{band}_gain_uv_per_count"] == pytest.approx(NATIVE_GAIN)

    expected_counts = np.rint(codes[3:35] * gains / NATIVE_GAIN).T
    for band, stride in (("ap", 1), ("lf", 12)):
        pair = validation["outputs"][band]
        output_path = destination / pair["binary"]
        assert destination / pair["metadata"] == output_path.with_suffix(".meta")
        traces, metadata, rate, _ = read_binary(output_path)
        assert Path(metadata["fileName"]) == output_path
        assert rate == SAMPLE_RATE // stride
        np.testing.assert_array_equal(traces, expected_counts[:, ::stride])
        assert re.findall(r"\(([^()]*)\)", metadata["snsGeomMap"])[1:] == [
            f"{shank}:{x}:{y}:1" for shank, _, x, y in probe_sites()
        ]


def test_quality_detector_runs_per_populated_shank(
    input_api, run_batch, make_source, install_dir, native_meta, monkeypatch,
):
    """Check source excerpts, distinct gains and labels, and merge by saved-column identity."""
    import spikeinterface.preprocessing as spre

    sites = [
        (shank, electrode, 27 + 32 * (electrode % 2), 15 * (electrode // 2))
        for electrode in range(CHANNEL_COUNT // 2)
        for shank in (3, 1)
    ]
    source_order = np.random.default_rng(52).permutation(CHANNEL_COUNT)
    gains = OE_GAIN + np.arange(CHANNEL_COUNT) / 10000
    counters = np.arange(1350, dtype=np.int64)
    binary, codes = make_source(
        "quality", source_order=source_order, gain=gains, sites=sites, counters=counters,
    )
    spec = input_api.InputSpec(binary, rows=(15, 1260))
    calls = []
    expected_labels = {1: "dead", 3: "out"}

    def detect(recording, **kwargs):
        """Inspect a shank BaseRecording and return its saved-column IDs and 1-D labels."""
        ids = np.asarray(recording.channel_ids)
        assert np.issubdtype(ids.dtype, np.integer)
        assert len(set(ids)) == len(ids) == CHANNEL_COUNT // 2
        acquisition = source_order[ids]
        shank, = {sites[column][0] for column in acquisition}
        calls.append(shank)
        assert recording.get_sampling_frequency() == SAMPLE_RATE
        assert recording.get_num_frames() == 1245
        assert kwargs["method"] == "coherence+psd"
        assert kwargs["seed"] == 117
        assert kwargs["num_random_chunks"] == 3
        assert kwargs["chunk_duration_s"] == 0.02
        np.testing.assert_allclose(recording.get_channel_gains(), gains[acquisition])
        np.testing.assert_array_equal(recording.get_traces(), codes[15:1260, acquisition])
        return ids, np.full(ids.shape, expected_labels[shank])

    monkeypatch.setattr(spre, "detect_bad_channels", detect)
    options = inspection_options(
        probe_layout=False, chanmap=False, waveform=False, quality_seed=117,
        quality_num_random_chunks=3, quality_chunk_duration_s=0.02,
    )
    result = run_batch([spec], install_dir=install_dir, native_meta=native_meta, inspection=options)
    assert result["failed"] == 0, result
    assert sorted(calls) == [1, 3]
    destination = Path(result["inputs"][0]["destination"])
    artifacts = read_validation(destination)["inspection"]["artifacts"]
    assert artifacts == {"quality_csv": "channel_quality.csv", "quality_json": "channel_quality.json"}
    quality = json.loads((destination / artifacts["quality_json"]).read_text(encoding="utf-8"))
    with (destination / artifacts["quality_csv"]).open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert quality["seed"] == 117
    assert quality["num_random_chunks"] == 3
    assert quality["chunk_duration_s"] == 0.02
    assert quality["counts"] == {"dead": 192, "out": 192}
    assert len(quality["channels"]) == len(csv_rows) == CHANNEL_COUNT
    for column, (row, csv_row) in enumerate(zip(quality["channels"], csv_rows)):
        shank, _, x, y = sites[column]
        assert row["ap_column"] == column
        assert row["source_column"] == int(np.flatnonzero(source_order == column)[0])
        assert row["source_channel_id"] == f"CH{column}"
        assert row["shank"] == shank
        assert row["label"] == expected_labels[shank]
        assert row["inside_brain"] is (shank != 3)
        assert row["x_um"] == x + shank * 250
        assert row["y_um"] == y
        for key in ("ap_column", "source_column", "source_channel_id", "channel_id",
                    "shank", "label", "inside_brain", "x_um", "y_um"):
            assert csv_row[key] == str(row[key])
        assert csv_row["is_good"] == "False"


def test_quality_labels_are_independent_of_other_shank_waveforms(
    input_api, run_batch, make_source, install_dir, native_meta,
):
    """Run SpikeInterface and compare an unchanged shank after changing another shank's traces."""
    shanks = np.array([site[0] for site in probe_sites()])
    generator = np.random.default_rng(2026)
    counters = np.arange(8100, dtype=np.int64)
    correlated = generator.normal(0, 60, size=(counters.size, 4))[:, shanks]
    noise = generator.normal(0, 30, size=(counters.size, CHANNEL_COUNT))
    codes = np.rint(correlated + noise).astype("<i2")
    codes[:, 383] = 0
    changed = codes.copy()
    changed[:, shanks == 2] = np.rint(noise[:, shanks == 2] * 3).astype("<i2")
    source_order = generator.permutation(CHANNEL_COUNT)
    baseline, _ = make_source("unchanged", counters=counters, codes=codes, source_order=source_order)
    modified, _ = make_source("changed", counters=counters, codes=changed, source_order=source_order)
    specs = [input_api.InputSpec(path, rows=(25, 8020)) for path in (baseline, modified)]
    result = run_batch(
        specs, install_dir=install_dir, native_meta=native_meta,
        inspection=inspection_options(probe_layout=False, chanmap=False, waveform=False,
                                      quality_seed=123, quality_num_random_chunks=2,
                                      quality_chunk_duration_s=0.1),
    )
    assert result["failed"] == 0, result
    labels = []
    for item in result["inputs"]:
        report = Path(item["destination"]) / "channel_quality.json"
        channels = json.loads(report.read_text(encoding="utf-8"))["channels"]
        labels.append({row["ap_column"]: row["label"] for row in channels if row["shank"] == 0})
    assert len(labels[0]) == 96
    assert labels[0][383] == "dead"
    assert labels[1] == labels[0]


def test_inspection_bundle_readback_and_binary_parity(
    input_api, run_batch, make_source, install_dir, native_meta,
):
    """Reopen Kilosort, plots, and calibrated metrics and compare AP/LF pairs across options."""
    from matplotlib.image import imread
    from scipy.io import loadmat
    from scipy.signal import welch
    from src.preprocessing.preprocess_io import read_binary

    counters = np.arange(31000, dtype=np.int64)
    saved_order = np.random.default_rng(179).permutation(CHANNEL_COUNT)
    binary, codes = make_source("bundle", counters=counters, source_order=saved_order)
    start, stop = 11, counters.size - 2
    plain = input_api.InputSpec(binary, rows=(start, stop), run_label="plain")
    inspected = input_api.InputSpec(binary, rows=(start, stop), run_label="inspected")
    both = []
    for spec, inspection in ((plain, None), (inspected, inspection_options(quality=False))):
        result = run_batch(
            [spec], install_dir=install_dir, native_meta=native_meta, inspection=inspection,
        )
        assert result["failed"] == 0, result
        both.append(Path(result["inputs"][0]["destination"]))
    plain_destination, destination = both
    plain_validation, validation = [read_validation(directory) for directory in both]
    assert plain_validation["channels"] == validation["channels"]
    pairs = {}
    for band in ("ap", "lf"):
        plain_path = plain_destination / plain_validation["outputs"][band]["binary"]
        path = destination / validation["outputs"][band]["binary"]
        assert path.read_bytes() == plain_path.read_bytes()
        traces, metadata, rate, shape = read_binary(path)
        _, plain_metadata, plain_rate, plain_shape = read_binary(plain_path)
        for fields, binary_path in ((metadata, path), (plain_metadata, plain_path)):
            assert Path(fields["fileName"]) == binary_path
        run_specific = {"fileName", "fileCreateTime", "fileCreateTime_original"}
        assert {key: value for key, value in metadata.items() if key not in run_specific} == {
            key: value for key, value in plain_metadata.items() if key not in run_specific
        }
        assert (rate, shape) == (plain_rate, plain_shape)
        pairs[band] = (traces, rate)

    inspection = validation["inspection"]
    artifacts = inspection["artifacts"]
    assert {key: artifacts[key] for key in ("chanmap", "probe_layout")} == {
        "chanmap": "chanMap.mat", "probe_layout": "probe_layout.png",
    }
    assert not (destination / "channel_quality.csv").exists()
    assert not (destination / "channel_quality.json").exists()
    assert "quality_csv" not in artifacts and "quality_json" not in artifacts
    sites = probe_sites()
    display_order = sorted(range(CHANNEL_COUNT), key=lambda col: (sites[col][0], sites[col][3], sites[col][2], col))
    assert inspection["display_row_to_ap_column"] == display_order
    channel_map = loadmat(destination / artifacts["chanmap"], squeeze_me=True)
    np.testing.assert_array_equal(channel_map["chanMap0ind"], np.arange(CHANNEL_COUNT))
    np.testing.assert_array_equal(channel_map["chanMap"], np.arange(1, CHANNEL_COUNT + 1))
    np.testing.assert_array_equal(channel_map["connected"], np.ones(CHANNEL_COUNT))
    np.testing.assert_array_equal(channel_map["xcoords"], [x + 250 * shank for shank, _, x, _ in sites])
    np.testing.assert_array_equal(channel_map["ycoords"], [y for _, _, _, y in sites])
    np.testing.assert_array_equal(channel_map["kcoords"], [shank + 1 for shank, _, _, _ in sites])
    assert channel_map["fs"] == SAMPLE_RATE
    for name in ("probe_layout", "ap_rms_plot", "lf_rms_plot", "lf_psd_plot"):
        image = imread(destination / artifacts[name])
        assert image.ndim == 3
        assert np.ptp(image) > 0

    metrics_path = Path(artifacts["metrics"])
    assert metrics_path.parent == Path("inspection")
    with (destination / metrics_path).open("rb") as stream:
        metrics = pickle.load(stream)
    np.testing.assert_array_equal(metrics["channel_ids"], np.arange(CHANNEL_COUNT))
    for band in ("ap", "lf"):
        data, rate = pairs[band]
        rms = metrics[f"{band}_rms"]
        assert rms["band"] == band and rms["units"] == "uV"
        assert rms["values"].shape == (CHANNEL_COUNT, 1)
        np.testing.assert_array_equal(rms["times_s"], [0])
        stride = 1 if band == "ap" else 12
        native_counts = np.rint(codes[start:stop:stride][:rate] * OE_GAIN / NATIVE_GAIN)
        np.testing.assert_array_equal(data[:, :rate], native_counts.T)
        expected = NATIVE_GAIN * np.sqrt(np.mean(native_counts**2, axis=0))
        np.testing.assert_allclose(rms["values"][:, 0], expected, rtol=1e-6)
    psd = metrics["lf_psd"]
    assert psd["band"] == "lf" and psd["units"] == "uV^2/Hz"
    assert psd["values"].shape == (CHANNEL_COUNT, 513)
    lf, rate = pairs["lf"]
    selected = [0, 53, 383]
    frequency, expected = welch(lf[selected].astype(float) * NATIVE_GAIN, fs=rate, nperseg=1024, axis=1)
    np.testing.assert_array_equal(psd["frequencies_hz"], frequency)
    np.testing.assert_allclose(psd["values"][selected], expected, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("defect", ["unsupported", "missing", "duplicate", "extra"])
def test_bad_quality_result_fails_with_shank_and_continues_batch(
    input_api, run_batch, make_source, install_dir, native_meta, monkeypatch, defect,
):
    """Reject unsupported detector data or invalid returned identity and publish the next input."""
    import spikeinterface.preprocessing as spre

    counters = np.arange(1350, dtype=np.int64)
    broken, _ = make_source("invalid-quality", counters=counters)
    good, _ = make_source("valid-quality", counters=counters)
    sites = probe_sites()
    first_input = True

    def detect(recording, **kwargs):
        """Return (non-good integer IDs, one label per channel) or a selected fault."""
        nonlocal first_input
        ids = np.asarray(recording.channel_ids)
        good_labels = np.full(ids.shape, "good")
        shank, = {sites[column][0] for column in ids}
        if shank != 2 or not first_input:
            return ids[:0], good_labels
        first_input = False
        if defect == "unsupported":
            raise ValueError("unsupported synthetic detector input")
        labels = np.full(ids.shape, "dead")
        if defect == "missing":
            return ids[:-1], labels[:-1]
        if defect == "duplicate":
            return np.r_[ids[:-1], ids[0]], labels
        return np.r_[ids, 500], labels

    monkeypatch.setattr(spre, "detect_bad_channels", detect)
    options = inspection_options(probe_layout=False, chanmap=False, waveform=False,
                                 quality_chunk_duration_s=0.02)
    result = run_batch([input_api.InputSpec(path) for path in (broken, good)],
                       install_dir=install_dir, native_meta=native_meta, inspection=options)
    failed, published = assert_failed_input_did_not_publish(result)
    assert re.search(r"(?i)shank\D*2\b", failed["error"])
    assert re.search(r"(?i)unsupported|channel|label|identit", failed["error"])
    assert (published / "channel_quality.json").is_file()


@pytest.mark.parametrize(("band", "field", "error_term"), [
    ("ap", "~snsGeomMap", "snsGeomMap|geometry|site"),
    ("lf", "~snsChanMap", "snsChanMap|channel|identit"),
])
def test_rejects_swapped_output_channel_metadata(
    input_api, run_batch, make_source, install_dir, native_meta, monkeypatch, band, field, error_term,
):
    """Swap two SpikeGLX metadata rows and verify failure, logging, and batch continuation."""
    broken, _ = make_source("bad-pair")
    good, _ = make_source("good-pair")
    original_run = subprocess.run

    def run_and_swap(command, *args, **kwargs):
        """Return the original subprocess result after corrupting the first run's metadata."""
        process = original_run(command, *args, **kwargs)
        work = kwargs.get("cwd")
        if not work or "bad-pair" not in Path(work).parts or process.returncode:
            return process
        output, = (Path(work) / "output").rglob(f"*.{band}.meta")
        text = output.read_text(encoding="ascii")
        line, = [line for line in text.splitlines() if line.startswith(field + "=")]
        entries = re.findall(r"\([^()]*\)", line)
        entries[1], entries[2] = entries[2], entries[1]
        output.write_text(text.replace(line, f"{field}={''.join(entries)}"), encoding="ascii")
        return process

    monkeypatch.setattr(subprocess, "run", run_and_swap)
    result = run_batch([input_api.InputSpec(path) for path in (broken, good)],
                       install_dir=install_dir, native_meta=native_meta)
    failed, published = assert_failed_input_did_not_publish(result)
    assert re.search(error_term, failed["error"], flags=re.IGNORECASE)
    assert (published / "validation.json").is_file()


@pytest.mark.parametrize("defect", ["write_failure", "invalid_indices"])
def test_invalid_chanmap_prevents_atomic_publication(
    input_api, run_batch, make_source, install_dir, native_meta, monkeypatch, defect,
):
    """Exercise a report writer exception and a written map with swapped AP indices."""
    from scipy.io import loadmat, savemat
    from src.preprocessing import preprocess_openephys as legacy

    broken, _ = make_source("bad-report")
    good, _ = make_source("good-report")
    original_writer = legacy.write_kilosort_chanmap
    module = importlib.import_module("src.preprocessing.openephys_catgt_inspection")
    options = module.InspectionOptions(quality=False, probe_layout=False, waveform=False)

    def damaged_writer(recording, output_file, **kwargs):
        """Return the map Path, corrupting its zero-based channel vector for the first input."""
        if defect == "write_failure" and "bad-report" in Path(output_file).parts:
            raise OSError("chanMap synthetic write failure")
        path = original_writer(recording, output_file, **kwargs)
        if "bad-report" in path.parts:
            variables = {key: value for key, value in loadmat(path).items() if not key.startswith("_")}
            variables["chanMap0ind"][[0, 383]] = variables["chanMap0ind"][[383, 0]]
            savemat(path, variables)
        return path

    monkeypatch.setattr(legacy, "write_kilosort_chanmap", damaged_writer)
    if getattr(module, "write_kilosort_chanmap", None) is original_writer:
        monkeypatch.setattr(module, "write_kilosort_chanmap", damaged_writer)
    result = run_batch([input_api.InputSpec(path) for path in (broken, good)],
                       install_dir=install_dir, native_meta=native_meta, inspection=options)
    failed, published = assert_failed_input_did_not_publish(result)
    assert re.search(r"(?i)chanmap|kilosort", failed["error"])
    assert (published / "chanMap.mat").is_file()


def assert_failed_input_did_not_publish(result):
    """Check a two-input batch dict and return the failure dict and successful run Path."""
    assert result["failed"] == 1, result
    failed, succeeded = result["inputs"]
    assert [failed["status"], succeeded["status"]] == ["failed", "success"], result
    destination = Path(failed["destination"])
    published = Path(succeeded["destination"])
    assert not destination.exists()
    assert failed["error"] in Path(failed["log_path"]).read_text(encoding="utf-8")
    for path in (destination, published):
        assert not list(path.parents[2].glob(".catgt-*"))
    return failed, published


def test_editable_defaults_preview_and_publish_inspection(
    configured_launcher, make_source, monkeypatch, capsys,
):
    """Verify editable inspection defaults, dry-run side effects, publishing, and collisions."""
    import spikeinterface.preprocessing as spre

    counts = np.arange(13000, dtype=np.int64)
    binary, _ = make_source("editable-inspection", counters=counts)
    monkeypatch.setattr(configured_launcher, "CATGT_INPUTS", [{"binary": binary, "rows": (5, 12995)}])
    original_memmap = np.memmap

    def reject_source_read(filename, *args, **kwargs):
        """Accept memmap arguments but disallow mapping the source continuous file."""
        if isinstance(filename, (str, bytes, Path)):
            assert Path(os.fsdecode(filename)) != binary, "dry run mapped the waveform file"
        return original_memmap(filename, *args, **kwargs)

    with monkeypatch.context() as preview:
        preview.setattr(np, "memmap", reject_source_read)
        result = configured_launcher.main([])
    assert result["failed"] == 0, result
    destination = Path(result["inputs"][0]["destination"])
    assert not destination.parents[2].exists()
    preview_text = capsys.readouterr().out
    expected = ("chanMap.mat", "probe_layout.png", "channel_quality.csv", "channel_quality.json")
    assert all(name in preview_text for name in expected)
    assert "rms" in preview_text.lower() and "psd" in preview_text.lower()

    def detect_clean(recording, **kwargs):
        """Return no bad IDs and a per-channel good label for a SpikeInterface recording."""
        ids = np.asarray(recording.channel_ids)
        return ids[:0], np.full(ids.shape, "good")

    monkeypatch.setattr(spre, "detect_bad_channels", detect_clean)
    monkeypatch.setattr(configured_launcher, "DRY_RUN", False)
    result = configured_launcher.main([])
    assert result["failed"] == 0, result
    assert all((destination / name).is_file() for name in expected)
    assert set(read_validation(destination)["inspection"]["artifacts"]) >= {
        "ap_rms_plot", "lf_rms_plot", "lf_psd_plot", "metrics",
    }

    marker = destination / "existing.txt"
    marker.write_text("keep", encoding="ascii")
    original_manifest = (destination / "validation.json").read_bytes()
    result = configured_launcher.main([])
    assert result["failed"] == 1
    assert marker.read_text(encoding="ascii") == "keep"
    assert (destination / "validation.json").read_bytes() == original_manifest
