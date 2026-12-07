# Open Ephys NP2014 recordings through CatGT

## Goal and handoff

Produce CatGT-preprocessed AP and LF binary/metadata pairs from raw Open Ephys (OE) recordings. The initial scope is broadband NP2014 streams with 384 saved neural channels and the CT031 no-SY input layout. The adapter ends when an independent reader has opened both pairs and their correspondence to the original OE sample rows has been verified.

## Workflow in ephys_processing

Use `ephys_processing` for configuration, inspection, staging, shell invocation, and output verification. Select CatGT explicitly in the project configuration and supply the input paths and the path to the installed Linux CatGT wrapper. Use the same entry point on the workstation and on Slurm. [Open Ephys entry point](../run_openephys_preprocessing.py) · [Launch conventions](../README.md#open-ephys-preprocessing)

1. **Check the inputs and destinations.** Resolve each source stream and its sidecars, verify its session root, and check destination collisions. The project's metadata-only dry run reports the selected streams, CatGT settings, and planned destinations.
2. **Inspect and stage the broadband data.** Use the existing SpikeInterface-based Open Ephys reader and probe inspection to check channel order, geometry, sample rate, and scaling. Check the frame counts and acquisition sample numbers, then stage and validate a broadband SpikeGLX pair for each segment as described below. The staged data still contain the full bandwidth. CatGT handles phase correction, filtering, referencing, artifact edits, and LF decimation.
3. **Run the CatGT shell wrapper.** Invoke the configured `runit.sh` from an isolated working directory for the segment. Supply the staged input, fresh temporary output location, and lab profile as explicit arguments. Capture the exit status, effective command, and CatGT log.
4. **Verify and publish.** Independently read the CatGT AP and LF pairs, check the original OE row mapping, and publish the verified outputs to the source session's `ephys/derived` directory. Record the log path and outcome for each input.

## Input contract

Accept one OE broadband binary path or a list of one or more paths. Each path selects exactly one stream from one recording. For recordings under a session's `ephys/raw`, use that session root. Supply the session root explicitly for relocated binaries, along with the paths to the matching `settings.xml`, `structure.oebin`, and `sample_numbers.npy` when they cannot be resolved from the recording tree. A single input is sufficient.

For a list, apply the single-file operation independently to every supplied item. Files may come from different sessions, devices, or streams. Keep each source read-only. Give each input its own staging, output, and log paths keyed by recording and stream identity, including when several files share the basename `continuous.dat`. Check output identifiers and destinations before writing. A duplicate identifier or an existing destination is a collision. Report it for the affected input and preserve existing files. Use a fresh destination for a repeat run.

Process each uninterrupted segment independently and preserve its own source offsets and sample counts. If any segment fails validation, fail the input with an error that identifies the source, segment row range, and reason. Publish an input's AP/LF pairs only after all its segments pass. Continue with the other inputs in a batch and return per-input status and paths, including the log path for failures. Report partial failure in the batch summary.

## Session output layout

Use the existing sanitized stream directory under `<session>/ephys/derived`. Put CatGT products in that stream's `catgt` subdirectory so they can coexist with the existing SpikeInterface-derived outputs. Within it, key each destination by the recording identity, including the acquisition folder, experiment, and recording. Use a fresh run label for a repeat. Preserve CatGT's run folder, probe folder, and `tcat.imecN` binary and metadata names inside the destination. Use a distinct CatGT run name for each segment.

```text
<session>/ephys/derived/<sanitized-stream>/catgt/
  <recording-run>/
    <validation record with source-row mappings>
    catgt_segment000_g0/
      segment000_g0_imec0/
        segment000_g0_tcat.imec0.ap.bin
        segment000_g0_tcat.imec0.ap.meta
        segment000_g0_tcat.imec0.lf.bin
        segment000_g0_tcat.imec0.lf.meta
  logs/
    <run logs>
```

Check collisions at the per-input destination, `<recording-run>`. The stream and `catgt` directories are shared parents. Keep per-run and per-segment logs under `logs/` so they are available when verification fails. Temporary staged inputs and unverified CatGT outputs live in the working area. The final output paths belong to their respective sessions even when inputs from several sessions are submitted together.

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
2. Read `continuous.dat` as little-endian signed 16-bit integers in sample-major order. Check that file size equals `2 × 384 × number_of_rows`. Verify that the per-row sample-number array has that length and advances by one within each segment. Inspect available acquisition warnings for dropped packets. Report gaps, resets, recording epochs, and any changes in probe configuration. Process contiguous segments independently with explicit source offsets when both their boundaries and their geometry can be verified.
3. Resolve the relationship between saved columns, acquisition channels, and sites from the recording metadata, including any OE Channel Map processor. If the saved columns were reordered, stage them in acquisition order and record the permutation.
4. Stage each segment as a SpikeGLX-style pair. For the example below, the paths are `/data/catgt-work/stage/segment000_g0/segment000_g0_imec0/segment000_g0_t0.imec0.ap.bin` and the matching `.ap.meta`. The staged `.ap` pair contains the full bandwidth. Make the pair available to CatGT only after both staged files are ready.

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

Use a **segment-local `firstSample` of 0** and record the original OE first row and acquisition sample number alongside each segment.

## 2. Run CatGT for both outputs

Use the installed lab CatGT build. Set the profile in `ephys_processing` using [sglx_multi_run_pipeline.py](/home/matt/Documents/ecephys_spike_sorting/ecephys_spike_sorting/scripts/sglx_multi_run_pipeline.py) as the reference. Enable both AP and LF. The profile applies an order-12 Butterworth bandpass at 300–10,000 Hz to AP and at 1–500 Hz to LF, with AP local CAR at 40–160 µm and `-gfix=0.4,0.10,0.02`. Use decimation by 12 to derive LF at 2.5 kHz from a 30 kHz input.

Leave the lab profile's default multiplexing time-shift correction enabled. Set `-startsecs=0` for an untrimmed start and `-no_auto_sync` to disable CatGT's automatic sync-edge extraction. Use paths without spaces for the wrapper and its working area. In this example the workflow runs from `/data/catgt-work` and creates the temporary `output` directory there before calling the wrapper.

```bash
/opt/CatGT-linux/runit.sh '-dir=/data/catgt-work/stage -run=segment000 -g=0 -t=0 -prb_fld -out_prb_fld -prb=0 -ap -lf -no_auto_sync -startsecs=0 -apfilter=butter,12,300,10000 -lffilter=butter,12,1,500 -loccar_um=40,160 -gfix=0.4,0.10,0.02 -ap2lf_dwnsmp=12 -dest=/data/catgt-work/output'
```

Expect `segment000_g0_tcat.imec0.ap.bin` and the matching `.ap.meta`, `.lf.bin`, and `.lf.meta` under `/data/catgt-work/output/catgt_segment000_g0/segment000_g0_imec0/`. Use a successful shell exit, the CatGT log, and independent readback to verify the run before publishing. Retain the effective command and CatGT version, source recording, probe serial, stream ID, scale factors, channel permutation, source row range, and decimation factor with the result.

## 3. Map AP and LF to the source rows

For an uninterrupted segment, let `s` be the first original OE row included and `D` the LF downsampling factor. Indices below are zero-based.

| Output row | Original OE broadband row |
|---|---|
| AP row `k` | `s + k` |
| LF row `j` | `s + D × j` |

Record each segment's original row range as zero-based start-inclusive and stop-exclusive indices. Include the acquisition sample number stored at row `s`. Within that segment, original row `s + i` has acquisition sample number `sample_numbers[s] + i`. Keep these mappings separate for each stream and segment.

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
| **Session placement** | Each successful input appears under its own session's `ephys/derived/<sanitized-stream>/catgt/<recording-run>/`, with native CatGT folders and filenames. Verify that SpikeInterface and CatGT products can coexist in the same stream directory. |
| **Batch and failures** | A single valid input succeeds independently. In a fresh destination, repeat it in a batch with another `continuous.dat` from a distinct recording or stream and verify distinct paths, per-input metadata, and identical AP/LF bytes for the repeated input. An invalid segment or an existing destination produces an explicit error for that input. Other valid inputs remain available and pre-existing outputs are preserved. |

**Validation status.** Earlier tests used a synthetic NP2000 stream with 30,000 frames and 384 neural channels. The AP pass-through was byte-identical. With the earlier test profile, CatGT produced 23,040,000 AP bytes and 1,920,000 LF bytes, both 384 channels. For that test binary and version, omitting `-startsecs=0` yielded LF metadata `firstSample=-2500` despite a zero input origin. Explicit zero yielded correct zero origins and identical processed signal bytes. CT031's saved channel metadata and sample-number sidecars have been checked. End-to-end conversion, physical voltage readback, and CatGT output validation with the lab profile are pending.

## Pilot deliverables

For each successful input, deliver the four CatGT files per uninterrupted segment and a short validation record with the measured voltage errors, output dimensions, source-row checks, any geometry warnings, and effective parameters. Keep per-input logs and report successes and failures in the batch summary.

## References

- [Open Ephys Binary layout, units and sample indices](https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Binary-format.html)
- [Open Ephys Neuropixels PXI streams and IMRO export](https://open-ephys.github.io/gui-docs/User-Manual/Plugins/Neuropixels-PXI.html)
- [SpikeGLX metadata definitions and imec voltage conversion](https://billkarsh.github.io/SpikeGLX/Sgl_help/Metadata_Help.html)
- [CatGT manual, AP-to-LF conversion, filters and sync behavior](https://billkarsh.github.io/SpikeGLX/More_help/CatGT_ReadMe.html)
- [CatGT source for probe-specific AP scaling](https://github.com/billkarsh/CatGT/blob/main/Build/Pass1AP.cpp)
- [SpikeInterface recording extractors](https://spikeinterface.readthedocs.io/en/stable/modules/extractors.html)
