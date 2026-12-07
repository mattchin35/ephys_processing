# Open Ephys NP2 recordings through CatGT

## Goal and handoff

Given one Open Ephys (OE) recording from a Neuropixels 2.0 probe, produce CatGT-preprocessed AP and LF binary/metadata pairs. Kilosort consumes AP. The existing LFP pipeline consumes LF. The existing per-probe OE TTL/IRIG-H workflow maps sample positions to behavior time and UTC. The adapter ends when both filesets and their correspondence to OE sample rows have been verified.

## Input contract

Accept one OE broadband binary path or a list of one or more paths. Each path selects exactly one stream from one recording. Resolve its acquisition metadata and sample-number sidecars from the OE recording tree, or accept explicit sidecar paths for a relocated binary. A single input needs no companion neural recording. TTL files are only needed for downstream clock alignment and its validation.

For a list, apply the single-file operation independently to every supplied item. Files may come from different sessions, devices, or streams. Keep each source read-only. Give each input its own staging, output, and log paths keyed by recording and stream identity, including when several files share the basename `continuous.dat`. Check output identifiers for collisions before writing. Return per-input paths and success or failure, continue with other valid inputs after an item fails, and expose partial failure in the batch summary. Preserve separate time origins and sample counts. Within each input, process each uninterrupted segment independently as described below.

## Example files to collect before coding

| Example | Files or information | What Codex should establish |
|---|---|---|
| One representative raw OE stream | Record Node’s matching `settings.xml`, each recording’s `structure.oebin`, and each probe stream’s `continuous.dat`, `sample_numbers.npy`, and available `timestamps.npy` | Exact NP part and serial, stream identity, file column → acquisition channel → electrode site, saved gains and units, frame count and rate, and whether an upstream processor filtered or reordered the saved data. |
| Timing from that same session | Corresponding probe TTL folders, including `states.npy` and `sample_numbers.npy` in modern OE Binary, plus the existing code that decodes and aligns these events and maps neural rows to UTC | Which clock the TTLs belong to, how the code handles a nonzero starting sample, and how to evaluate the existing time mapping at any original neural row. Older GUI versions use different filenames. |
| A known-good SpikeGLX recording and CatGT run | A native `*.imecN.ap.meta` for the exact NP part; ideally the same site selection, reference, and bank. Obtain the run’s CatGT command/profile, version, log, and output AP/LF metadata. A short native binary excerpt is useful for a parity test. | Native ADC scale, metadata schema, geometry and actual AP/LF settings already used by the lab. A different recording supplies a format reference; its waveforms, IDs, timestamps, and run lengths are session-specific. |
| Probe configuration and downstream entry points | Session-matched IMRO file if available, plus the existing Kilosort loader/channel map and LF reader | How the lab encodes bank/shank/site selection, supplies the sorter’s binary width, scales LF to µV, and avoids applying the same preprocessing twice. |

Start with a short contiguous excerpt to test the conversion. Keep the first original row, corresponding acquisition sample number, and exact slice bounds. Use the full time sidecars or a complete real session for the start-to-end TTL check.

## 1. Inspect and stage the broadband input

1. Identify the intended raw NP2 broadband stream. Its nominal sample rate is 30 kHz. Verify the actual rate and channel list from the session. A recording already high-pass filtered for spikes cannot supply the requested low-frequency signal.
2. For the standard 384-neural-channel, no-SY case, read `continuous.dat` as little-endian signed 16-bit integers in sample-major order. Check that file size equals `2 × 384 × number_of_rows`. Verify that the per-row sample-number array has that length and advances by one within the segment. Inspect available acquisition warnings for dropped packets. For gaps, resets, multiple recording epochs or changed probe maps, report the boundaries and process contiguous segments independently with explicit source offsets. Silent concatenation breaks the timing contract.
3. Verify the saved channel mapping, including any OE Channel Map processor. If the file columns were reordered, put them in the target acquisition order and record the permutation. If fewer than 384 channels were recorded, require an explicit saved subset and matching maps before extending this workflow. A subset interpreted with a 384-column stride corrupts every subsequent frame.
4. Stage each input as a SpikeGLX-style pair. For the example command below, the paths are `/data/stage/pilot_g0/pilot_g0_imec0/pilot_g0_t0.imec0.ap.bin` and the matching `.ap.meta`. Here the input suffix `.ap` identifies the NP2 stream that still contains the full bandwidth. Stage both outputs of a conversion in a temporary location before making the pair available to CatGT.

SpikeInterface is useful for opening and selecting the OE stream, inspecting probe properties, and independently reading back the staged pair. Its generic binary writer supplies samples. The adapter must also supply CatGT-compatible metadata. Chunked reads/writes or a memory map keep full sessions practical.

### Numeric conversion

Let `g_OE` be µV per stored OE count for a neural channel, from the actual recording. Let `g_GLX` be µV per native SpikeGLX ADC count for that exact probe. For the relevant imec AP metadata convention:

```text
g_GLX = 1,000,000 × imAiRangeMax / (imMaxInt × AP_gain)
source_µV = OE_count × g_OE
GLX_count = round_to_nearest(source_µV / g_GLX)
reconstructed_µV = GLX_count × g_GLX
```

Use the model-appropriate gain (e.g. verified `imChan0apGain` or the documented part-specific gain), and verify the source offset is zero for this formula. Check whether the reader returns raw counts or already-scaled µV. Apply the OE gain exactly once. Calculate in floating point, round once, and range-check against the probe’s valid native ADC interval before casting to signed int16. Count and report any out-of-range samples; investigate their origin before accepting the conversion. CatGT uses the probe model internally for amplitude-sensitive operations, including `-gfix`.

**Worked arithmetic only.** If a channel’s verified scales were 0.195 µV/OE count and 0.625 µV/GLX count, 100 OE counts would represent 19.5 µV, round to 31 GLX counts, and read back as 19.375 µV. The error is 0.125 µV, within half a target count (0.3125 µV). These numbers are illustrative. Avoid a universal “divide NP2 by three” rule.

When dtype, byte order, column order, offset and scale already match, the staged binary can be a read-only link to the OE data. Otherwise write converted chunks. Use the same physical-voltage validation for either path.

### Metadata contract

Use a matching native example as a template and build a fresh metadata file. Verify `imDatPrb_pn`, probe type and serial, IMRO, geometry/shank map, and saved channel map against the OE session. Check channel names, acquisition indices and enabled-site flags after dropping SY. Refresh the sample rate, voltage calibration, filename, byte size, duration, and first sample. Recompute any emitted checksum. Exclude stale template run details, processing history, and sync claims.

For a standard NP2 device with 384 acquired neural channels and an available hardware SY word, saving all neural channels alone gives these layout fields:

```ini
acqApLfSy=384,0,1
snsApLfSy=384,0,0
nSavedChans=384
snsSaveChanSubset=0:383
```

These four lines describe the layout only. The model and geometry fields above are needed for correct processing. For an independent segment, use a **segment-local firstSample of 0** and persist its original OE first row and acquisition sample number alongside it. The OE mapping supplies the external clock.

## 2. Run CatGT for both outputs

Use the lab’s established CatGT version and AP/LF profile for comparisons across acquisition systems. Explicitly request AP, LF, a low-pass corner in the LF filter, and the AP-to-LF downsampling factor. CatGT derives LF from the broadband input. None of these steps requires an embedded SY word. Set `-no_auto_sync` so CatGT will not interpret the last neural column as digital data. Leave default multiplexing time-shift correction enabled if that matches the reference pipeline. Use `-startsecs=0` for an explicit untrimmed start.

**Runnable example after staging.** Create the destination directory first and use paths without spaces with the Linux wrapper. The example uses an AP Butterworth bandpass at 300–9,000 Hz with global median referencing, an LF Butterworth low-pass at 300 Hz, and decimation by 12. These values were used for validation; production filter, reference, and artifact-editing settings should come from the lab’s profile. Record which operations apply to each band (e.g. CatGT global CAR is AP-only).

```bash
./runit.sh '-dir=/data/stage -run=pilot -g=0 -t=0 -prb_fld -prb=0 -ap -lf -no_auto_sync -startsecs=0 -apfilter=butter,2,300,9000 -gblcar -lffilter=butter,4,0,300 -ap2lf_dwnsmp=12 -dest=/data/output'
```

Expect `pilot_g0_tcat.imec0.ap.bin`, `.ap.meta`, `.lf.bin`, and `.lf.meta` in the CatGT output run folder. Read the log and verify the four files, their metadata, and their lengths before reporting success. Retain the effective command and version, source recording, probe serial, stream ID, scale factors, channel permutation, source row range, and decimation factor with the result. A partial output from a failed run should never be picked up for sorting.

## 3. Hand off AP, LF and timing

For an uninterrupted segment, let `s` be the first original OE row included and `D` the LF downsampling factor. Indices below are zero-based.

| Downstream value | Where it goes |
|---|---|
| Sorter spike at AP file row `k` | Look up OE broadband row `s + k` with the existing per-probe time mapping. Set the sorter’s binary width to the actual 384 saved channels and verify the channel map. |
| LF file row `j` | Look up OE broadband row `s + D × j` with the same mapping. Read LF with its output sample rate and calibrated voltage scale. |
| Recorded TTL at acquisition sample `q` | Locate `q` in the corresponding OE sample-number array. On a contiguous segment, its AP row is `q − sample_numbers[s]`. Use that AP position for timing; an edge between LF samples retains its full AP timing precision. |

This handoff keeps the original TTLs and IRIG-H decoder as the authority for mapping each supplied recording to behavior time. The adapter does not need to append a sync channel or call TPrime. Keep the per-probe mappings even when multiple inputs report the same nominal sample rate.

## Acceptance checks

| Check | Passing result |
|---|---|
| **Reader and channel identity** | An independent reader opens the staged pair. Probe model, serial, shank/site and acquisition channel agree column-by-column with OE. Compare several channel traces, including channels 0 and 383 and different shanks when applicable. A plausible-looking average trace cannot detect a permutation. |
| **Physical amplitude before CatGT** | Across quiet and high-amplitude windows near the start, middle and end, compare corresponding OE and staged samples in µV. Maximum absolute error ≤ half the native ADC step plus floating-point tolerance for rounded values; identical counts for the link path. Check sign, offset and peak-to-peak size. Zero unexplained clipping. |
| **Binary pass-through** | Run one segment with `-ap -no_auto_sync -no_tshift -startsecs=0` and no filter, reference, or artifact editing. The AP output must be byte-identical to the staged AP input, including its last column. This checks the wrapper and frame layout separately from voltage calibration. |
| **Output dimensions and clock** | For N input frames the untrimmed AP has N frames. For N > 0 the LF has `1 + floor((N−1)/D)` frames. Each binary has `2 × channel_count × output_frames` bytes. Verify both metadata rates, counts, and local origins. Example: 30,001 AP frames at 30 kHz with D=12 yield 2,501 LF frames at 2.5 kHz; LF row 2,500 maps to AP row 30,000. |
| **Signal processing** | Use a synthetic broadband fixture with known low- and high-frequency tones, e.g. 10 Hz and 1 kHz injected into one channel. Compare interior samples away from filter boundaries. With the example profile, 10 Hz should dominate LF and 1 kHz AP. If using global CAR, give multiple channels a separate shared AP-band tone and verify its attenuation. If using gfix for lick artifacts, review detected edits against one known artifact and a clean interval. |
| **Native SpikeGLX parity** | Strongest end-to-end test: start from a short native NP2 binary with genuine metadata, make a controlled OE-style copy of its neural columns and sidecars, and run it back through the adapter. If the native counts round-trip exactly, compare the 384 neural columns of both CatGT runs for AP and LF with identical settings and segment boundaries. Check quantization separately if exact recovery is impossible. Independently acquired OE and SpikeGLX sessions can validate settings and units but have different biological signals. |
| **Real timing and downstream smoke test** | On each probe, check known TTLs near the start, middle and end with the existing synchronizer. AP sample rows should match exactly. LF row j should have the same mapped time as original row s + D×j. If snapping an event to the nearest available interior LF sample, allow half an LF period (0.2 ms at 2.5 kHz). Look for a constant offset or progressive drift. Load the pair through the normal sorter and LF reader and check channel 383 remains neural. |

**Validation status.** Earlier tests used a synthetic NP2000 stream with 30,000 frames × 384 neural channels and no SY. The AP pass-through was byte-identical. With the example filters, CatGT produced 23,040,000 AP bytes and 1,920,000 LF bytes, both 384 channels. For that test binary/version, omitting `-startsecs=0` yielded LF metadata `firstSample=-2500` despite a zero input origin. Explicit zero yielded correct zero origins and identical processed signal bytes. Real-session scale, geometry, production settings and TTL alignment still need the pilot above.

## Implementation order for Codex

Locate the existing OE reader, probe-map handling, native SpikeGLX CatGT invocation, sorter/LF loaders, and TTL mapping first. Reuse their interfaces. Implement the per-stream conversion and validation on a short excerpt, then the dual-output CatGT call, then the row mapping at the downstream handoff. Validate one complete input on its own. Repeat it in a batch alongside another file with the same basename from a different recording. Verify identical AP/LF signal bytes for the repeated input, distinct output paths, and correct per-input metadata. Include a batch with one invalid input and verify that valid results remain available and the failed item is identified. The deliverable for the pilot is the four output files per uninterrupted input segment plus a short validation record with measured errors, dimensions, timing comparisons and effective parameters.

## References

- [Open Ephys Binary layout, units and sample indices](https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Binary-format.html)
- [Open Ephys Neuropixels PXI streams and IMRO export](https://open-ephys.github.io/gui-docs/User-Manual/Plugins/Neuropixels-PXI.html)
- [SpikeGLX metadata definitions and imec voltage conversion](https://billkarsh.github.io/SpikeGLX/Sgl_help/Metadata_Help.html)
- [CatGT manual, AP-to-LF conversion, filters and sync behavior](https://billkarsh.github.io/SpikeGLX/More_help/CatGT_ReadMe.html)
- [CatGT source for probe-specific AP scaling](https://github.com/billkarsh/CatGT/blob/main/Build/Pass1AP.cpp)
- [SpikeInterface recording extractors](https://spikeinterface.readthedocs.io/en/stable/modules/extractors.html)
