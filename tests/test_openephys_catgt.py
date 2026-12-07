"""Contract tests for CT031-style Open Ephys input and CatGT publication."""

import importlib
import json
import os
from pathlib import Path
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
        mismatch=False,
        malformed=False,
    ):
        """Return binary Path and int16 counts shaped (source rows, acquisition channels).

        session_name is a str. counters is a 1-D int64 acquisition-sample array.
        source_order permutes the 384 zero-based acquisition columns in the file.
        gain is uV per source count. codes optionally supplies counts in acquisition order.
        mismatch changes a sidecar site ID. malformed adds one partial-frame byte.
        """
        if counters is None:
            counters = np.arange(1000, 1037, dtype=np.int64)
        if source_order is None:
            source_order = np.arange(CHANNEL_COUNT)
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
        for channel, (shank, electrode, x, y) in enumerate(probe_sites()):
            name = f"CH{channel}"
            global_electrode = shank * 1280 + electrode
            for tag, value in zip(maps, (f"0:{shank}", global_electrode, x + shank * 250, y)):
                maps[tag].set(name, str(value))
            channels[channel] = {
                "channel_name": name,
                "description": "Neuropixels electrode",
                "identifier": "neuropixels.electrode",
                "history": "Neuropix-PXI -> Record Node",
                "bit_volts": gain,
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
        "CATGT_NATIVE_META": native_meta,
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
    binary, _ = make_source("tones", counters=counters, gain=NATIVE_GAIN, codes=codes)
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

    other, _ = make_source("other", counters=counters, gain=NATIVE_GAIN, codes=codes)
    repeat = input_api.InputSpec(binary, rows=spec.rows, run_label="repeat")
    process([repeat, input_api.InputSpec(other)])
    destination = input_api.inspect_input(repeat, native_meta).destination
    repeat_ap, = destination.rglob("*_tcat.imec0.ap.bin")
    repeat_lf, = destination.rglob("*_tcat.imec0.lf.bin")
    assert repeat_ap.read_bytes() == ap_path.read_bytes()
    assert repeat_lf.read_bytes() == lf_path.read_bytes()
