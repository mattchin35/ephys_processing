# Open Ephys NP2014 recordings through CatGT

## Goal and handoff

Produce CatGT-preprocessed AP and LF binary/metadata pairs from raw Open Ephys (OE) recordings. The supported scope is 30 kHz broadband NP2014 streams with 384 saved neural channels, no saved SY column, and an external probe reference. Each input represents one contiguous run. The adapter publishes results only after independent AP/LF readback and source-row checks pass.

## Workflow in ephys_processing

Use `ephys_processing` for configuration, inspection, staging, shell invocation, and output verification. The editable configuration selects CatGT by default and supplies the input paths, `CATGT_INSTALL_DIR` (workstation directory containing Linux `CatGT`), `CATGT_CLUSTER_INSTALL_DIR` (cluster installation directory), and native NP2014 metadata. `RUN_ON_CLUSTER` defaults to false and selects the editable CatGT installation path. Explicit `--catgt-install-dir` remains authoritative. Editable inspection switches control per-shank quality reports, probe layout, Kilosort map, and AP/LF metrics and plots. See the [README's CatGT instructions](../README.md#catgt-broadband-preprocessing). The CLI supports source inputs through `--catgt-input` or `--catgt-manifest`, plus `--catgt-install-dir` and `--catgt-native-meta`. It defaults to metadata-only dry run and requires `--catgt-run` to process. Use the same entry point on the workstation and on Slurm. [Open Ephys entry point](../run_openephys_preprocessing.py) · [Launch conventions](../README.md#open-ephys-preprocessing)

1. **Check inputs and destinations.** Resolve each source stream and sidecar, verify its session root, and check destination collisions. The metadata-only dry run reports selected streams, profile, and planned destinations.
2. **Inspect and stage.** Check channel order, geometry, sample rate, scaling, frame count, and acquisition counters. A gap or reset fails the input at its first discontinuity; the workflow does not split one input into multiple runs. Stage its full-bandwidth data as a broadband SpikeGLX pair in a temporary directory inside that session's `ephys/derived`.
3. **Run CatGT.** `src/shell_scripts/run_catgt.sh` receives the CatGT binary path and each CatGT argument separately. It invokes an executable binary directly and falls back to `/lib64/ld-linux-x86-64.so.2` for a readable, non-executable lab binary. Capture the command, exit status, and CatGT log.
4. **Verify, inspect, and publish.** Independently read the AP and LF pairs, verify dimensions, calibration, metadata, and source-row correspondence. When editable inspection switches enable reports, generate and verify the per-shank quality reports, probe layout, Kilosort map, and AP/LF metrics and plots against the same verified channel records. Then publish the pairs, `validation.json`, and enabled inspection artifacts together. Explicit source CLI runs publish only the AP/LF pairs and `validation.json`. Temporary staging and unverified outputs are removed on completion. Record a per-input log under the shared `catgt/logs/` directory.

## Input contract

Accept one OE broadband binary path or a list of one or more paths. Each path selects exactly one stream from one recording and must contain a single uninterrupted sample-counter sequence. For recordings under a session's `ephys/raw`, use that session root. Supply the session root explicitly for relocated binaries, along with matching `settings.xml`, `structure.oebin`, and `sample_numbers.npy` paths when they cannot be resolved from the recording tree.

For a list, apply the single-file operation independently to every supplied item. Files may come from different sessions, devices, or streams. Keep each source read-only. Output paths are keyed by source recording identity and optional `run_label`, including when several files share the basename `continuous.dat`. Check all destinations before processing. Publication checks whether the destination exists immediately before renaming the completed output directory. A destination present at that check is reported as a collision and preserved. A concurrent empty directory created after the check can be replaced by the rename. Use a fresh label for a repeat run. A sample-counter gap or reset fails that input with the first source row and adjacent values. Continue with other inputs in a batch and return per-input status and paths, including the log path when available.

## Session output layout

Use the existing sanitized stream directory under `<session>/ephys/derived`. Put CatGT products in that stream's `catgt` subdirectory. Within it, key each destination by the recording identity, including the acquisition folder, experiment, and recording; append an optional run label. Source-stem-based CatGT filenames preserve identity for the output pairs.

```text
<session>/ephys/derived/<sanitized-stream>/catgt/
  <recording-run>/
    <source-stem>_g0_tcat.imec0.ap.bin
    <source-stem>_g0_tcat.imec0.ap.meta
    <source-stem>_g0_tcat.imec0.lf.bin
    <source-stem>_g0_tcat.imec0.lf.meta
    validation.json
  logs/
    <run logs>
```

Check collisions at the per-input destination, `<recording-run>`. The stream and `catgt` directories are shared parents; logs are in the sibling `catgt/logs/` directory. Staging and unverified outputs are held in an automatically cleaned temporary directory inside the session's `ephys/derived`. Final paths belong to their respective sessions even when inputs from several sessions are submitted together.

## CT031 pilot data and reference files

The pilot data are under `/home/matt/Documents/EXPERIMENTS/contextProjectData/CT031/CT031_20261206_test/ephys/raw/`, in `OpenEphys` and `SpikeGLX`.

| Example | Files or information | Use in the pilot |
|---|---|---|
| Open Ephys ProbeA and ProbeB | Record Node 108, `experiment1/recording1`, with the matching settings and continuous-data sidecars | Both streams are NP2014 with 384 neural columns and 18,920,680 contiguous rows starting at acquisition sample 171,780. ProbeB exercises geometry across four shanks. |
| Native NP2014 SpikeGLX data | `SpikeGLX/myRun_g0` with the `imec0` and `imec1` AP pairs | `imec0` matches ProbeA's serial and all 384 sites. Use it as the native metadata reference and the source of a controlled parity excerpt. `imec1` matches ProbeB's serial and has a different site selection. |
| Optional OE IMRO exports | The CT031 PFC and HPC IMRO files in `OpenEphys` | Cross-check the probe configuration reconstructed from the recording. The reconstruction matched all 384 IMRO channel entries on each probe. |

Use a short contiguous excerpt to check conversion. Keep the first original row, corresponding acquisition sample number, and exact slice bounds. Use a complete stream to verify the output dimensions and source-row mapping.

## 1. Inspect and stage the broadband input

1. Identify the raw NP2014 broadband stream. Verify the sample rate, nominally 30 kHz, the 384 saved neural columns, and the upstream processor chain. The LF output requires the original low-frequency content.
2. Read `continuous.dat` as little-endian signed 16-bit integers in sample-major order. Check that file size equals `2 × 384 × number_of_rows`. Verify that the per-row sample-number array has that length and advances by one throughout the selected rows. A gap, duplicate, or reset fails the input at the first discontinuity with its source row and adjacent counter values; segment splitting is not implemented.
3. Resolve the relationship between saved columns, acquisition channels, and sites from the recording metadata, including any OE Channel Map processor. If the saved columns were reordered, stage them in acquisition order and record the permutation.
4. Stage the selected contiguous span as a SpikeGLX-style pair inside the temporary workspace under the source session's `ephys/derived`. The staged `.ap` pair contains the full bandwidth and is removed with the workspace after processing.

SpikeInterface is useful for opening and selecting the OE stream, inspecting probe properties, and independently reading back the staged pair. Its generic binary writer supplies samples. The adapter must also supply CatGT-compatible metadata. Chunked reads/writes or a memory map keep full sessions practical.

### Numeric conversion

Let `g_OE` be µV per stored OE count for a neural channel, from the actual recording. Let `g_GLX` be µV per native SpikeGLX ADC count for that exact probe. The imec AP metadata give the following conversion.

```text
g_GLX = 1,000,000 × imAiRangeMax / (imMaxInt × AP_gain)
source_µV = OE_count × g_OE
GLX_count = round_to_nearest(source_µV / g_GLX)
reconstructed_µV = GLX_count × g_GLX
```

Use the verified model-appropriate gain and zero source offset for this formula. Check whether the reader returns raw counts or scaled µV. Apply the OE gain exactly once. Calculate in floating point, round once, and range-check against the probe's valid native ADC interval before casting to signed int16. Count and report any out-of-range samples and fail segment validation if any are found. CatGT uses the probe model internally for amplitude-sensitive operations, including `-gfix`.

For CT031 the metadata give approximately 0.195 µV/OE count and 3.02734375 µV/GLX count. For example, 100 OE counts represent about 19.5 µV, round to 6 GLX counts, and read back as about 18.164 µV. The error is about 1.336 µV, within half a native count (about 1.514 µV). Use the scales verified for each input.

When dtype, byte order, column order, offset and scale already match, the staged binary can be a read-only link to the OE data. Otherwise write converted chunks. Use the same physical-voltage validation for either path.

### Metadata contract

Use the matching OE recording metadata as the authority for probe identity, saved column order, and electrode selection. Use `structure.oebin` for the saved stream and column order. Use `settings.xml` for the probe part and serial, channel-to-bank and shank assignments, electrode IDs and positions, and reference setting. Cross-check electrode IDs and other shared fields against the saved stream. Fail validation if the recording metadata cannot establish the mapping unambiguously.

Reconstruct the IMRO entries and the saved channel and geometry maps from this verified configuration. Use the model's coordinate convention and an IMRO header accepted by the lab's CatGT build. When an OE session IMRO is available, compare its channel entries with the reconstructed entries. Report disagreements as warnings and retain the geometry established by the recording.

Use native NP2014 SpikeGLX metadata as a reference for the schema and ADC calibration. Write a fresh `.ap.meta` with the verified probe part, type, serial, IMRO, geometry and saved channel maps, and enabled-site flags. Set the sample rate, voltage calibration, staged filename, byte size, duration, and first sample for the segment. Recompute any emitted checksum. Include only run and processing fields that apply to the staged input.

NP2014 has 384 acquired neural channels and an available hardware SY word. The staged files save only the 384 neural channels, with these layout fields.

```ini
acqApLfSy=384,0,1
snsApLfSy=384,0,0
nSavedChans=384
snsSaveChanSubset=0:383
```

Use a **run-local `firstSample` of 0** and record the original OE first row and acquisition sample number in `validation.json`.

## 2. Run CatGT for both outputs

Use the installed lab CatGT build. The configured profile is based on [sglx_multi_run_pipeline.py](/home/matt/Documents/ecephys_spike_sorting/ecephys_spike_sorting/scripts/sglx_multi_run_pipeline.py). Enable both AP and LF. The profile applies an order-12 Butterworth bandpass at 300–10,000 Hz to AP and at 1–500 Hz to LF, with AP local CAR at 40–160 µm and `-gfix=0.4,0.10,0.02`. Use decimation by 12 to derive LF at 2.5 kHz from a 30 kHz input.

Leave the lab profile's default multiplexing time-shift correction enabled. Set `-startsecs=0` for an untrimmed start and `-no_auto_sync` to disable CatGT's automatic sync-edge extraction. The repo launcher passes each option as a separate argument. It accepts the CatGT executable path (under `CATGT_INSTALL_DIR`), not a `runit.sh` path. The implementation uses a session-local temporary workspace, so no separate scratch setting is needed.

```bash
/bin/sh src/shell_scripts/run_catgt.sh /path/to/CatGT-linux/CatGT -dir=/path/to/session/ephys/derived/.catgt-XXXX/stage -dest=/path/to/session/ephys/derived/.catgt-XXXX/output -run=continuous -g=0 -t=0 -prb_fld -out_prb_fld -prb=0 -ap -lf -no_auto_sync -startsecs=0 -apfilter=butter,12,300,10000 -lffilter=butter,12,1,500 -loccar_um=40,160 -gfix=0.4,0.10,0.02 -ap2lf_dwnsmp=12
```

Expect `<source-stem>_g0_tcat.imec0.ap.bin` and matching `.ap.meta`, `.lf.bin`, and `.lf.meta` pairs in the temporary CatGT output tree. After verification, these four files are published flat in the recording destination along with `validation.json`. Use a successful shell exit, nonempty CatGT log, and independent readback to verify the run. Retain the effective command, CatGT installation fingerprint, source recording, probe serial, stream ID, scale factors, channel permutation, source row range, and decimation factor with the result.

## 3. Map AP and LF to the source rows

For one contiguous selected run, let `s` be the first original OE row included and `D` the LF downsampling factor. Indices below are zero-based.

| Output row | Original OE broadband row |
|---|---|
| AP row `k` | `s + k` |
| LF row `j` | `s + D × j` |

Record the run's original row range as zero-based start-inclusive and stop-exclusive indices. Include the acquisition sample number stored at row `s`. Within the run, original row `s + i` has acquisition sample number `sample_numbers[s] + i`.

## Acceptance checks

| Check | Passing result |
|---|---|
| **Staged reader and channel identity** | An independent reader opens the staged pair. Probe model, serial, shank/site and acquisition channel agree column-by-column with OE. Compare several channel traces, including channels 0 and 383 and different shanks when applicable. |
| **Physical amplitude before CatGT** | Across quiet and high-amplitude windows near the start, middle and end, compare corresponding OE and staged samples in µV. For rounded values, maximum absolute error is at most half the native ADC step plus floating-point tolerance. For the link path, counts are identical. Check sign, offset, peak-to-peak size, and zero out-of-range samples. |
| **Binary pass-through** | Run one segment with `-ap -no_auto_sync -no_tshift -startsecs=0` and no filter, reference, or artifact editing. The AP output must be byte-identical to the staged AP input, including its last column. This checks the wrapper and frame layout separately from voltage calibration. |
| **Independent output readback and dimensions** | An independent reader opens both CatGT `.bin`/`.meta` pairs. Verify 384 neural columns, including channel 383, with the expected channel order, geometry, calibrated scale, sample rates, and zero local origins. For N input frames, AP has N frames and LF has `1 + floor((N−1)/D)` frames for N > 0. Each binary has `2 × 384 × output_frames` bytes. |
| **Source-row correspondence** | For each segment, verify AP and LF row mappings against the source row range and acquisition sample-number sidecar, including a nonzero original start. With 30,001 AP frames and D=12, the 2,501st LF frame has zero-based row 2,500 and maps to OE row `s + 30,000`. Verify the mappings near the start, middle, and end of a complete CT031 stream. |
| **Signal processing** | Use a synthetic broadband fixture with known low- and high-frequency tones, such as 10 Hz and 1 kHz. Compare interior samples away from filter boundaries. With the lab profile, 10 Hz should dominate LF and 1 kHz AP. Verify attenuation of a shared AP-band tone on nearby channels within the local CAR neighborhood. Check `gfix` edits against a known artifact and a clean interval. |
| **Native SpikeGLX parity** | Use a short native NP2014 excerpt and make a controlled OE-style copy of its neural columns and sidecars. Run the native excerpt and the adapted copy through CatGT with the same settings, segment boundaries, and segment-local origin. If the native counts round-trip exactly, compare the 384 neural columns of the AP and LF outputs. If quantization prevents exact recovery, measure it separately. Use this controlled copy for waveform comparisons. |
| **Session placement** | Each successful input appears under its session's `ephys/derived/<sanitized-stream>/catgt/<recording-run>/`, with flat AP/LF pairs and `validation.json`; logs are under the sibling `catgt/logs/`. |
| **Batch and failures** | Inputs with the same basename receive distinct destinations. An existing destination or counter discontinuity reports a per-input error, preserves existing output, and does not prevent other valid inputs from finishing. |

**Validation status.** Local CT031 ProbeB validation and cluster qualification are complete. Slurm job `742028` passed the metadata-only dry run. Excerpt job `742038` produced 45,001 AP frames and 3,751 LF frames, matching the workstation result. Full job `742040` produced 18,920,680 AP frames and 1,576,724 LF frames, with 384 ordered channels matching the workstation and all eight inspection artifacts. The detailed record is in the [cluster ProbeB validation addendum](openephys_catgt_implementation_plan.md#cluster-probeb-validation-addendum).

## Pilot deliverables

For each successful input, deliver the four CatGT files and `validation.json` with measured voltage errors, output dimensions, source-row checks, any geometry warnings, and effective parameters. Keep per-input logs and report successes and failures in the batch summary.

When inspection is enabled in editable settings, the verified inspection artifacts are published with the CatGT pairs. See the [README instructions](../README.md#catgt-broadband-preprocessing) and the [local ProbeB validation addendum](openephys_catgt_implementation_plan.md#local-probeb-validation-addendum).

## References

- [Open Ephys Binary layout, units and sample indices](https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Binary-format.html)
- [Open Ephys Neuropixels PXI streams and IMRO export](https://open-ephys.github.io/gui-docs/User-Manual/Plugins/Neuropixels-PXI.html)
- [SpikeGLX metadata definitions and imec voltage conversion](https://billkarsh.github.io/SpikeGLX/Sgl_help/Metadata_Help.html)
- [CatGT manual, AP-to-LF conversion, filters and sync behavior](https://billkarsh.github.io/SpikeGLX/More_help/CatGT_ReadMe.html)
- [CatGT source for probe-specific AP scaling](https://github.com/billkarsh/CatGT/blob/main/Build/Pass1AP.cpp)
- [SpikeInterface recording extractors](https://spikeinterface.readthedocs.io/en/stable/modules/extractors.html)
