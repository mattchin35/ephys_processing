# Open Ephys NP2014 recordings through CatGT

## Goal and handoff

The Open Ephys (OE) adapter in `ephys_processing` produces CatGT AP and LF binary/metadata pairs and, when enabled, inspection reports. It accepts enabled NP2014 broadband recordings at exactly 30 kHz with 384 saved neural channels, zero voltage offset, and external reference index 0. The binary contains only neural columns. Each input selects one contiguous span from one recording and one probe stream.

## Workflow in ephys_processing

`run_openephys_preprocessing.py` is the entry point on the workstation and Slurm. Its editable settings select the CatGT route and the four inspection options by default. `RUN_ON_CLUSTER` selects the CatGT installation directory. Configure the recording and native reference separately. Set `DRY_RUN = True` to preview the editable configuration. Explicit CatGT CLI inputs preview by default, process with `--catgt-run`, and produce the AP/LF pairs and `validation.json`. The README gives workstation and tested Slurm commands. [Entry point](../run_openephys_preprocessing.py) and [launch instructions](../README.md#catgt-broadband-preprocessing)

1. **Resolve inputs.** Read recording metadata and sample counters, check binary size, and detect destination collisions before processing the batch. A dry run checks those inputs and reports the installation, row bounds, profile, and planned outputs. It reads sidecars and binary size without reading waveform samples or writing files.
2. **Stage.** Use the verified channel map to write a broadband SpikeGLX pair in a temporary workspace inside the session's `ephys/derived`.
3. **Process.** Invoke the lab CatGT build through the project shell wrapper and capture the command, exit status, and CatGT log.
4. **Verify and publish.** Independently open both output pairs, check their channel order, calibration, dimensions, and source-row correspondence, then generate and verify any enabled inspection outputs. Publish the resulting bundle together and keep a per-input log when the recording destination can be resolved.

## Input contract

Each input is a path to `continuous.dat` or an equivalent broadband binary. The runner detects the session root from `ephys/raw` and locates `structure.oebin`, `settings.xml`, and `sample_numbers.npy` in the recording tree. Supply `session_root` and matching sidecar paths when needed for relocated inputs. An optional `stream_name` identifies the saved stream. An optional `imro` path supplies an export to cross-check against the recording.

The optional `rows` selection is a nonempty, zero-based half-open range `[start, stop)` within the file. The default covers the full file. `sample_numbers.npy` must be a one-dimensional integer array with one counter per binary frame. Counters must advance by one throughout the selected span. A gap, duplicate, or reset fails the input at the first discontinuity and reports the source row and adjacent counter values.

Inputs in a batch may come from different sessions, devices, or streams. The runner uses read-only access to the original recordings, reports failures per input, and continues processing other valid inputs. Use a fresh `run_label` for repeats or multiple excerpts of the same recording.

## Session output layout

Each destination is keyed by the sanitized stream name, recording identity, and optional `run_label`. The recording identity includes the acquisition folder, experiment, and recording. Output filenames use the source stem with characters other than ASCII letters, digits, hyphens, and underscores replaced by underscores.

```text
<session>/ephys/derived/<sanitized-stream>/catgt/
  <recording-run>/
    <source-stem>_g0_tcat.imec0.ap.bin
    <source-stem>_g0_tcat.imec0.ap.meta
    <source-stem>_g0_tcat.imec0.lf.bin
    <source-stem>_g0_tcat.imec0.lf.meta
    validation.json
    channel_quality.csv      # Optional per-shank quality results in AP column order
    channel_quality.json     # Optional quality results and detector settings
    probe_layout.png         # Optional plot of verified probe-wide coordinates
    chanMap.mat              # Optional Kilosort map for the verified AP columns
    inspection/              # Optional waveform metrics and plots
      metrics.pkl
      ap_rms.png
      lf_rms.png
      lf_psd.png
  logs/
    <run logs>
```

`RUN_ON_CLUSTER` changes the binary installation path. Outputs always follow each input's session. The first processing run creates `ephys/derived` as needed. The `.catgt-*` workspace under it holds staging, CatGT output, and the assembled bundle. The runner cleans temporary work on completion or a handled failure.

The runner checks for duplicate or existing destinations before processing. Immediately before publication it checks the final path again, including for dangling symlinks, then renames the assembled directory into place on the same filesystem. A path present at the check is preserved. A concurrent empty directory created between the check and rename can be replaced. This ordinary directory rename was qualified on the cluster's NFS mount.

## CT031 pilot data and reference files

The workstation pilot data are under `/home/matt/Documents/EXPERIMENTS/contextProjectData/CT031/CT031_20261206_test/ephys/raw/`, in `OpenEphys` and `SpikeGLX`. The equivalent cluster raw root is `/gs/gsfs0/users/mchin1/contextProjectData/CT031/CT031_20261206_test/ephys/raw/`.

| Example | Files or information | Use in the pilot |
|---|---|---|
| Open Ephys ProbeA and ProbeB | Record Node 108, `experiment1/recording1`, with the matching settings and continuous-data sidecars | Both streams are NP2014 with 384 neural columns and 18,920,680 contiguous rows starting at acquisition sample 171,780. ProbeB exercises geometry across four shanks. |
| Native NP2014 SpikeGLX data | `SpikeGLX/myRun_g0` with the `imec0` and `imec1` AP pairs | The ProbeB pilot used the `imec0` AP `.meta` for the NP2014 schema and ADC calibration. The staged and published pairs carry the Open Ephys ProbeB serial and site map. ProbeA's native serial and site map belong to its own recording. |
| Optional OE IMRO exports | The CT031 PFC and HPC IMRO files in `OpenEphys` | Cross-check the probe configuration reconstructed from the recording. The reconstruction matched all 384 IMRO channel entries on each probe. |

## 1. Inspect and stage the broadband input

### Resolve channel identities

Use `structure.oebin` to identify the saved stream and its on-disk column order. Use `settings.xml` and ProbeInterface to identify the NP2014 probe, serial, acquisition channels, banks, shanks, electrode IDs, positions, and reference. The supported upstream histories are `Neuropix-PXI -> Record Node` and `Neuropix-PXI -> Channel Map -> Record Node`. Without an OE Channel Map, the saved channel name identifies the XML acquisition key. With a Channel Map, the ProbeInterface `settings_channel_key` annotation associates each saved column with its XML acquisition key. In either case, the saved OE channel name is retained as `source_channel_id`.

Require all acquisition channels 0 through 383 exactly once and a unique `(shank, electrode)` for each. Cross-check the recording's `neuropixels.electrode_index` against the XML electrode ID and the ProbeInterface site. Check the bank and positions against the NP2014 layout and compare `channel.ypos` when present. Reject an ambiguous mapping or inconsistent recording metadata. If a supplied IMRO export disagrees or cannot be read, emit a warning and retain the mapping established by the recording. [Input mapping](../src/preprocessing/openephys_catgt_input.py)

Sort by zero-based acquisition channel before staging. The permutation stored as `source_column_per_acquisition_channel` maps a staged column `k` back to its original saved OE column. Staged column `k` uses the samples in `OE[:, source_column_per_acquisition_channel[k]]` and the gain for that saved column.

### Numeric conversion

On disk, OE and staged SpikeGLX binaries are frame-major with interleaved, little-endian signed 16-bit counts and 384 channels per frame. A complete frame is 768 bytes. The runner reads the raw input through a read-only memory map and always writes a fresh full-bandwidth `.ap.bin` and `.ap.meta` pair. It converts and writes chunks of up to 8,192 frames. The project's independent SpikeGLX reader exposes the staged binary as `(channels, frames)`.

`g_OE` is the saved channel's `bit_volts` value in `structure.oebin`, expressed in µV per OE count for these streams. The native reference must be an NP2014 imec AP `.meta` with type code `2013`, `acqApLfSy=384,0,1`, and the expected ADC calibration of ±0.62 V, `imMaxInt=2048`, and `imChan0apGain=100`. Derive `g_GLX` in µV per native ADC count from the calibration fields.

```text
g_GLX = 1,000,000 × imAiRangeMax / (imMaxInt × imChan0apGain)
source_µV = OE_count × g_OE
GLX_count = round_to_nearest(source_µV / g_GLX)
reconstructed_µV = GLX_count × g_GLX
```

Apply the mapped OE gain once to the raw counts. Compute in floating point, round with `numpy.rint`, and require `-2048 <= GLX_count < 2048` before casting to int16. Any out-of-range count fails the input. The full-write quantization check requires an absolute error no larger than half a native ADC step plus `1e-6` µV.

For CT031 the metadata give approximately 0.195 µV/OE count and 3.02734375 µV/GLX count. For example, 100 OE counts represent about 19.5 µV, round to 6 GLX counts, and read back as about 18.164 µV. The error is about 1.336 µV, within half a native count (about 1.514 µV). Use the scales verified for each input.

Reopen the staged binary and check its dimensions, rate, byte size, and ADC gain. For all 384 channels, compare scaled readback against the corresponding permuted OE voltages in windows of up to 1,024 frames near the beginning, middle, and end of the selected span. Apply the same half-step tolerance. Record the maximum full-write quantization error and sampled readback error in `validation.json` under `stage`. [Staging and readback](../src/preprocessing/openephys_catgt_input.py)

### Metadata contract

Write a fresh `.ap.meta` using the native reference for the NP2014 schema and calibration and the verified OE recording for the probe serial and site map. Rebuild these ordered entries from the same channel records used to write the samples.

| Field | Staged contents |
|---|---|
| `~imroTbl` | One entry per acquisition channel with its shank, bank, reference, and shank-local electrode ID |
| `~snsGeomMap` | One enabled site per saved column with shank and shank-local `(x, y)` in µm |
| `~snsChanMap` | One `APk;k:display_index` entry for each saved column `k`, with display numbering derived from shank and electrode order |
| `~muxTbl` | The model's multiplexing map for CatGT |

Set the sample rate, ADC calibration, temporary binary path, byte size, duration, and run-local first sample. The staged `.meta` omits a data checksum. The run manifest records SHA-256 hashes of the CatGT executable and the project wrapper as software provenance.

NP2014 has 384 acquired neural channels and an available hardware SY word. The staged files save only the 384 neural channels, with these layout fields.

```ini
acqApLfSy=384,0,1
snsApLfSy=384,0,0
nSavedChans=384
snsSaveChanSubset=0:383
```

Use `firstSample=0` for the staged pair. Record the original OE first row and acquisition sample number separately in `validation.json`. SpikeGLX display indices in `~snsChanMap` order graphs. File columns are in acquisition order. [SpikeGLX metadata reference](https://billkarsh.github.io/SpikeGLX/Sgl_help/Metadata_Help.html)

## 2. Run CatGT for both outputs

The runner uses the installed lab CatGT build. Its profile enables AP and LF, applies an order-12 Butterworth bandpass at 300–10,000 Hz to AP and at 1–500 Hz to LF, and uses AP local CAR at 40–160 µm with `-gfix=0.4,0.10,0.02`. Decimation by 12 derives LF at 2.5 kHz from a 30 kHz input. [Configured profile](../src/preprocessing/openephys_catgt.py)

The profile leaves multiplexing time-shift correction enabled, uses `-startsecs=0` for an untrimmed start, and disables CatGT's automatic sync-edge extraction with `-no_auto_sync`. The project wrapper takes the selected `CatGT` executable path and each CatGT option separately. It uses `/lib64/ld-linux-x86-64.so.2` when the executable is readable and lacks execute permission. [Project wrapper](../src/shell_scripts/run_catgt.sh)

```bash
/bin/sh src/shell_scripts/run_catgt.sh /path/to/CatGT-linux/CatGT -dir=/path/to/session/ephys/derived/.catgt-XXXX/stage -dest=/path/to/session/ephys/derived/.catgt-XXXX/output -run=continuous -g=0 -t=0 -prb_fld -out_prb_fld -prb=0 -ap -lf -no_auto_sync -startsecs=0 -apfilter=butter,12,300,10000 -lffilter=butter,12,1,500 -loccar_um=40,160 -gfix=0.4,0.10,0.02 -ap2lf_dwnsmp=12
```

Before reading the output pairs, require a successful process exit and a nonempty `CatGT.log`. Open each `.bin`/`.meta` pair read-only. Check the int16 layout, byte and frame counts, sample rate, and gain. Compare the complete ordered `~imroTbl` and `~snsGeomMap` entries with the expected OE-derived map. Check `~snsChanMap`, saved channel subset and counts, probe identity, reference, and `firstSample` against the expected layout.

AP and LF retain the same 384 saved column identities. The LF metadata may use `LF` in place of the `AP` channel labels in `~snsChanMap`, with the same channel and display indices. The LF check accepts `snsApLfSy=384,0,0` or `snsApLfSy=0,384,0`. The output `.meta` files retain the CatGT fields apart from `fileName`, which is set to the published binary path. [Output verification](../src/preprocessing/openephys_catgt.py)

## 3. Map AP and LF to the source rows

For one contiguous selected run, let `s` be the first original OE row included and `D` the LF downsampling factor. Indices below are zero-based.

| Output row | Original OE broadband row |
|---|---|
| AP frame `i` | `s + i` |
| LF frame `j` | `s + D × j` |

For `N = stop - start` input frames, AP has `N` frames at 30 kHz and LF has `1 + floor((N - 1) / 12)` frames at 2.5 kHz. Both use a run-local `firstSample` of zero. Each output binary has `2 × 384 × output_frames` bytes. The runner records the expected source row and checks the acquisition counter for the first, middle, and last output frames in each band. Within the selected span, original row `s + i` has acquisition sample number `sample_numbers[s] + i`.

## Check channel order in a published run

1. **Start at the output column.** In `validation.json`, `channels[k]` describes zero-based AP and LF column `k`. In this workflow `ap_column` and `acquisition_channel` both equal `k`. Check that `source_column` equals `source_column_per_acquisition_channel[k]` and that those values form a permutation of 0 through 383.
2. **Trace back to OE.** Use `source_column` to look up the saved channel entry for the manifest's `stream_id` in `structure.oebin`. Its name should match `source_channel_id` and its `neuropixels.electrode_index` should equal `1280 * shank + electrode`. The manifest stores shank-local electrode IDs.
3. **Compare both SpikeGLX maps.** In each `.meta`, skip the map header and inspect entry `k` in `~imroTbl` and `~snsGeomMap`. The acquisition channel, bank, reference, shank, electrode ID, and geometry must match the same verified site. Compare `~snsChanMap` channel identities and indices in that order. Check file rate and frame count separately from channel order. The runtime check establishes ordered metadata and binary layout. The controlled waveform tests below exercise actual signal placement.
4. **Trace the same column through inspection.** Check the report's `ap_column`, `source_column`, and `shank` against the manifest. At zero-based row `k` of `chanMap.mat`, `chanMap0ind` is `k`, `chanMap` is `k + 1`, and `kcoords` is `shank + 1`. Use `inspection.display_row_to_ap_column` for heatmap rows. Its first entry is the bottom row of the plot.

In the verified full CT031 ProbeB run, saved OE column 383 (`CH383`) is AP and LF column 383 and belongs to shank 0, electrode 287. Kilosort uses index 384 for that column. The bottom heatmap row maps to AP column 240. This recording's saved columns were already in acquisition order. The permuted-source tests exercise the reordering step.

### Inspection artifact order

| Artifact | Source and ordering |
|---|---|
| `channel_quality.csv`, `channel_quality.json` | Run SpikeInterface `coherence+psd` on the selected raw OE rows independently per populated shank. Merge the labels by original saved column and write the results in AP column order, with source-column identity retained. |
| `probe_layout.png` | Draw the verified sites in probe-wide coordinates. `x_probe_um = x_shank_um + 250 * shank`, and `y_um` is measured from the shank's lowest electrode row. |
| `chanMap.mat` | Use AP column order and AP sample rate, with probe-wide coordinates and one-based shank groups. Each verified channel is marked connected. |
| `inspection/metrics.pkl` | Store metrics in AP column order. Compute AP and LF RMS in µV using 1-second windows spaced 300 seconds apart. Compute LF Welch PSD in µV²/Hz using windows of up to 1,024 LF samples. |
| AP RMS, LF RMS, and LF PSD plots | Sort display rows by shank, depth, lateral position, then AP column. Use the recorded display permutation to go from the plot back to the binary column. |

The runner reopens enabled reports, channel map, metrics, and plots before publication. [Inspection implementation](../src/preprocessing/openephys_catgt_inspection.py)

### Manifest reference

| `validation.json` group | Contents |
|---|---|
| Input and channel identity | Manifest version 3, source binary and counter paths, stream and serial, native reference, warnings, `source_column_per_acquisition_channel`, source gains in acquisition-channel order, and per-column `channels` rows with physical site identity, coordinates, and source, AP, and LF gains |
| Time and binary layout | Source row bounds, first acquisition sample, LF decimation, stage voltage errors, and AP/LF output filenames, byte size, sample rate, frame counts, and source-row checks |
| Provenance and inspection | CatGT profile and effective command, binary and wrapper fingerprints, per-input log path, and optional inspection settings, artifact paths, and display permutation |

## Acceptance checks and pilot evidence

| Evidence | Verified behavior |
|---|---|
| Reordered four-shank fixture | Staging reconstructs ordered IMRO and geometry rows and reads back the expected quantized counts for the first and last columns. Fixtures with mismatched site metadata, invalid file size, counter discontinuities, or ADC overflow fail. |
| Deliberately swapped output maps | The runtime rejects swapped AP geometry rows or LF saved-channel map rows. Other valid inputs in the batch can finish. |
| Live lab CatGT synthetic fixture | Permute source columns and put a 10 Hz tone on acquisition channel 0 and a 1 kHz tone on channel 383. With exact native counts, compare the entire staged binary and unfiltered AP pass-through byte for byte. Under the lab profile, find the LF tone on output column 0 and the AP tone on output column 383. Check frame counts, local origins, and repeat-run AP/LF bytes. |
| Inspection fixtures | Check that source shank labels land on the correct AP columns and that Kilosort indices, geometry, metric axes, and display order match the verified channel map. A corrupted channel map or report failure prevents publication. |
| CT031 ProbeB pilots | The workstation and Slurm runs verified the real recording layout and source-row mappings. The Slurm dry run (`742028`) previewed the excerpt. Excerpt job `742038` produced 45,001 AP frames and 3,751 LF frames for rows `[120000, 165001)`. Full job `742040` produced 18,920,680 AP frames and 1,576,724 LF frames. All 384 ordered channel records matched the workstation, and all eight inspection artifacts passed readback. |

The saved-column permutation fixtures use a direct `Neuropix-PXI -> Record Node` chain. A dedicated OE Channel Map processor fixture, independent native-recording parity, and isolated CAR and `gfix` response tests are follow-up validation. [Automated tests](../tests/test_openephys_catgt.py), [local pilot](openephys_catgt_implementation_plan.md#local-probeb-validation-addendum), and [cluster qualification](openephys_catgt_implementation_plan.md#cluster-probeb-validation-addendum)

## References

- [Open Ephys Binary layout, units and sample indices](https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Binary-format.html)
- [Open Ephys Neuropixels PXI streams and IMRO export](https://open-ephys.github.io/gui-docs/User-Manual/Plugins/Neuropixels-PXI.html)
- [SpikeGLX metadata definitions and imec voltage conversion](https://billkarsh.github.io/SpikeGLX/Sgl_help/Metadata_Help.html)
- [CatGT manual, AP-to-LF conversion, filters and sync behavior](https://billkarsh.github.io/SpikeGLX/More_help/CatGT_ReadMe.html)
- [CatGT source for probe-specific AP scaling](https://github.com/billkarsh/CatGT/blob/main/Build/Pass1AP.cpp)
- [SpikeInterface recording extractors](https://spikeinterface.readthedocs.io/en/stable/modules/extractors.html)
