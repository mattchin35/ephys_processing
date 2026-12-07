# Open Ephys CatGT implementation plan

Implement CatGT preprocessing for full-width, 384-channel NP2014 Open Ephys streams in the CT031 no-SY layout. The local CatGT route and full ProbeB inspection bundle have been verified and are ready for user review. Slurm qualification follows acceptance of the bundle. [Workflow specification](openephys_catgt_workflow_spec.md) and [software design guidelines](SoftwareDesign.md)

## Architecture and dependencies

- **Workflow entry point.** The existing launcher supports editable defaults and CLI inputs (`--catgt-input` or `--catgt-manifest`), takes `CATGT_INSTALL_DIR`/`--catgt-install-dir` as the CatGT installation directory, and takes native metadata as a separate setting. Set `DRY_RUN = True` in editable mode to preview. Explicit CLI inputs preview by default, and `--catgt-run` enables processing. Row selections use zero-based half-open source bounds. [Open Ephys launcher](../run_openephys_preprocessing.py)
- **Input inspection and staging.** `src.preprocessing.openephys_catgt_input` resolves the recording and sidecars, verifies geometry, channel order and calibration, and stages one selected contiguous span. A gap or reset fails at the first discontinuity instead of splitting the file. Cross-check `settings.xml` and `structure.oebin`, reconstruct NP2014 IMRO and geometry maps, and warn if an optional session IMRO disagrees. [Existing Open Ephys helpers](../src/preprocessing/preprocess_openephys.py)
- **CatGT execution and publication.** `src.preprocessing.openephys_catgt` invokes `src/shell_scripts/run_catgt.sh` with the executable path and separately passed arguments. It uses the configured AP/LF/`gfix` profile and decimation by 12, verifies both output pairs and source-row mapping, then publishes flat pairs and `validation.json` to `<session>/ephys/derived/<sanitized-stream>/catgt/<recording-run>/`. Temporary staging and output are inside that session's `ephys/derived` and are cleaned up. Logs live under the shared `catgt/logs/`; the launcher continues through the batch and returns nonzero if any input fails.

Use the project's locked Python environment, NumPy, SpikeInterface, ProbeInterface, the existing SpikeGLX readers, and the standard library for XML, JSON, and subprocess execution. The installed CatGT build is configured per machine. The lab profile from `ecephys_spike_sorting` is recorded in the `ephys_processing` configuration. [Environment configuration](../pyproject.toml) and [dependency lockfile](../uv.lock)

Document array shapes and units at each interface. Stage little-endian signed 16-bit counts with shape `(frames, channels)` on disk. Use zero-based source row bounds, a run-local `firstSample` of zero, and explicit rates in Hz and gains in microvolts per count. Use the project's read-only SpikeGLX reader and `get_binary_gain_factors` for calibrated readback. A metadata check with the pinned Neo 0.14.5 applied 100 times the expected gain to channel 383 of a no-SY NP2014 stream. [SpikeGLX I/O and gain handling](../src/preprocessing/preprocess_io.py)

## Tests to write before implementation

| Test | Passing behavior |
|---|---|
| Launcher and dry run | Select the exact recording and optional excerpt from its path and sidecars. Report planned destinations and collisions without reading waveform samples or creating outputs. |
| Geometry and channel order | Reconstruct all 384 channel entries for a four-shank NP2014 layout without an IMRO export. Verify a reordered fixture, warn when an optional IMRO disagrees, and fail on inconsistent recording metadata. |
| Contiguity and calibration | Reject invalid frame sizes, ADC overflow, and the first sample-counter gap or reset. Check quantization against half a native ADC step and verify calibrated readback on channels 0 and 383. |
| Shell and publication | Verify separate CatGT arguments, read-only lab binary loader fallback, AP/LF readback, temporary-workspace cleanup, and collision preservation. |
| Batch and exit status | Verify distinct destinations and source mappings for inputs with the same basename. When one input fails, verify that other valid results are published and that the launcher exits nonzero. |
| CatGT integration | With the lab build, check byte-identical AP pass-through, AP/LF dimensions and LF row alignment, filter response, local CAR, and `gfix`. Verify native NP2014 parity. Compare AP/LF bytes from a standalone run and a repeat in a batch with another input of the same basename. |

Implementation status: 41 targeted tests pass, including actual lab CatGT executable checks. A CT031 ProbeB excerpt from rows `[120000, 165001)` produced 45,001 AP and 3,751 LF frames; the four expected binaries/metadata files were published flat in the original session destination, and temporary work was removed. The requested source-level RED/GREEN workflow was completed during implementation. Cluster qualification remains pending.

## Milestone 1 Local implementation and CT031 validation

1. **Complete:** the local CatGT executable and loader path were verified; the current workflow records a SHA-256 fingerprint for the CatGT executable and wrapper.
2. **Complete:** targeted tests and an actual CT031 ProbeB excerpt verified four-shank data, AP/LF dimensions, source-row checks, output placement, and cleanup.
3. **Complete locally:** the full CT031 ProbeB run with inspection enabled produced 18,920,680 AP frames and 1,576,724 LF frames. See the local validation addendum below.

Use memory maps and bounded chunks for waveform data and sample counters. Temporary staging and CatGT output are placed under the session's `ephys/derived`; confirm available destination space before a full-stream run. Process one complete probe at a time during the pilot to limit disk I/O.

## Milestone 2 Cluster execution

Begin cluster work after local implementation and CT031 validation. Use the same Python launcher and the existing Slurm wrapper. Keep environment and filesystem settings in the cluster configuration and use the verified lab profile from the local milestone. [Cluster launch conventions](../README.md#open-ephys-preprocessing) and [Slurm wrapper](../src/shell_scripts/hpc_openephys_preprocessing.sh)

1. Prepare the cluster checkout at the location expected by the wrapper. Build the locked Python environment there with `uv sync --locked` before submission. Confirm `uv` and the CatGT wrapper are usable from an allocated compute node.
2. Configure session paths and scheduler log directory. Confirm the session's `ephys/derived` is writable and has enough space; the CatGT temporary workspace is created there, so there is no separate scratch setting. Check scheduler resources before submission. [Slurm resource options](https://slurm.schedmd.com/sbatch.html)
3. Set `DRY_RUN = True` in the cluster checkout and submit through `sbatch src/shell_scripts/hpc_openephys_preprocessing.sh`. Review the resolved source, per-session derived destination, and CatGT profile reported by the job. Set `DRY_RUN = False` for the processing trials.
4. Submit the same original CT031 recording and excerpt bounds used locally, with a fresh destination. Confirm successful completion, check the effective profile and CatGT version in the log, and compare AP/LF readback, dimensions, and source-row mappings with the local result.
5. Complete the milestone with a successful Slurm run of one full CT031 probe. Verify both pairs and source-row correspondence at the expected `ephys/derived` destination. Record the launch command, CatGT installation, runtime, and storage use in the cluster validation record.

## README deliverable

**Complete:** the [project README](../README.md) documents editable inspection outputs, CLI alternatives, dry run, output and log locations, and the separate-argument CatGT launcher. The full local bundle is ready for user review. Cluster qualification follows acceptance of that bundle.

## Orchestrator and worker assignments

Sol (`gpt-6.2-sol`) is the orchestrator for the entire implementation. The orchestrator assigns one task at a time, reviews the result, and closes that worker before starting the next. At most one worker may be active at any time, including during tests, pilot runs, and cluster qualification. Workers report their changes and evidence to the orchestrator.

| Task | Sol orchestrator | Worker |
|---|---|---|
| Tests and RED phase | Set the test boundaries, confirm the failures exercise the intended behavior, and commit the tests before production changes. | **Sol** writes the fixture and opt-in tests and runs the fixture suite. |
| Open Ephys input and staging | Review the geometry, calibration, and source-row contracts. | **Sol** implemented input resolution, continuity validation, and calibrated staging. |
| CatGT execution and publication | Review failure handling, readback, and collision-safe publication. | **Sol** implemented shell execution, verification, and per-input publication. |
| Launcher integration | Verify the route matches the plan and check the existing launcher behavior. | **Sol** implemented configuration, dry run, and batch exit status. |
| GREEN and REFACTOR | Review the integrated diff and resolve any change in scope. | **Sol** ran the new and existing targeted tests and resolved implementation issues. |
| Local CatGT preflight | Select the build for the pilot based on the reported evidence. | **Luna** checked the CatGT runtime and version. |
| Local integration and short CT031 excerpts | Review native parity, repeat-run equality, and both probe layouts. | **Sol** runs the opt-in checks and verifies CT031 excerpts. |
| Complete local CT031 trial | Review the full-stream validation record before starting cluster qualification. | **Sol** runs one complete probe and checks the AP/LF outputs and source-row mapping. |
| Cluster environment and Slurm configuration | Review the allocation, installation, and storage settings against the local results. | **Sol** prepares the cluster checkout and configuration and updates the scheduler directives. |
| Cluster dry run | Check the reported source, destination, and CatGT profile before a real submission. | **Luna** submits the configured dry run and reports its log. |
| Cluster excerpt and full recording | Review the excerpt against the local run before authorizing the full run. Review the full-run record to close the cluster milestone. | **Sol** runs and verifies the excerpt and then the complete probe. |
| Project README | Verify the documented commands against the workstation and cluster runs. | **Luna** writes the workstation example after local validation and adds the Slurm invocation after cluster qualification. |

Sol workers use `gpt-6.2-sol`. Luna workers use `gpt-6-luna` for bounded checks and documentation.

## Addendum CatGT inspection and channel-order consistency

Produce the same inspection and Kilosort artifacts as the SpikeInterface route for each full-width NP2014 CatGT run. Editable artifact switches control quality reports, probe layout, `chanMap.mat`, and waveform inspection. The README documents paths and preview/run commands. Use the verified zero-based AP binary column as the common index across AP, LF, and every saved channel-indexed artifact.

### Channel identity and workflow

1. **Resolve source identity.** Extend the channel records in `openephys_catgt_input.py` to carry the Open Ephys saved column and channel ID, acquisition channel, shank, electrode, bank, coordinates, and source gain. Use `structure.oebin` for saved-column order and the recorded settings for electrode identity. Keep an optional IMRO disagreement as a warning. Require all 384 acquisition channels and sites to map one-to-one. Staging puts the acquisition channels in order.
2. **Verify both output pairs.** Use the project reader in `openephys_catgt.py` to compare AP and LF metadata row by row against the expected acquisition channel, shank, electrode, geometry, and gain. AP frame `i` maps to source row `start + i`, and LF frame `j` maps to `start + 12*j`. Record source bounds, frame counts, rates, and the verified `channels` rows in a new version of `validation.json`. Include the AP column and per-band gains in microvolts per count. Use `x_probe_um = x_shank_um + 250 * shank` and measure `y_um` from the lowest electrode row. Retain shank-local coordinates in the SpikeGLX metadata. [SpikeGLX geometry conventions](https://billkarsh.github.io/SpikeGLX/Sgl_help/Metadata_Help.html)
3. **Generate reports.** Add `openephys_catgt_inspection.py` to run quality detection and write artifacts from the verified channel rows. Reuse the existing probe renderer, Kilosort writer, quality-report formatting, and binary inspection helpers with explicit output paths. Use the locked dependencies. Enable reports and saved plots by default through editable settings in `run_openephys_preprocessing.py`. Run headless on Slurm. Dry run previews the requested artifacts without reading waveforms or writing outputs.
4. **Cross-check and publish.** In the existing session-local assembly directory, reopen the map, reports, and inspection arrays and check their channel identities, geometry, shapes, and declared units. Set each `.meta` `fileName` to its published binary path because CatGT records the temporary path. Use `validation.json` to index relative artifact paths, effective settings, versions, and plot rows. Publish atomically under `<session>/ephys/derived/<stream>/catgt/<run>/`. Log and fail inputs with invalid or incomplete artifacts, preserve existing destinations, and continue with other inputs.

| Artifact | Order and source |
|---|---|
| `channel_quality.csv` and `channel_quality.json` | Use SpikeInterface to slice the original Open Ephys columns to the selected source span. Run `coherence+psd` independently on each populated shank with the source calibration and configured seed and chunks. Pair labels with that shank's input channel IDs. Merge by verified source identity and write rows in AP column order. Preserve the existing label fields and add AP column, source column, and shank. Reject missing, duplicate, or extra channel identities. If detection fails, log the shank and reason and fail the input. |
| `chanMap.mat` | Use the existing writer with final AP column order, verified AP sample rate, probe-wide coordinates, and one-based shank groups. For AP column `k`, write `chanMap0ind = k` and `chanMap = k + 1`. All 384 channels remain connected so the quality reports can guide manual review. |
| `probe_layout.png` | Render the same probe-wide sites and shank geometry as `chanMap.mat`. Use the existing layout renderer with an explicit run-local output path. |
| AP/LF RMS, LF PSD, and inspection pickles | Use read-only `(channels, frames)` views. Start with the legacy Open Ephys settings of 1-second RMS windows every 300 seconds and a 1,024-sample LF Welch window. Save channel-first arrays under `inspection/` with channel IDs, band, units, and time or frequency axes. Apply the verified gain for RMS in microvolts and its square for PSD in microvolts squared per Hz. Plot by shank, depth, and lateral position, breaking ties by AP column. Record the displayed-row mapping and show shank boundaries. |

Use memory maps and bounded waveform windows, sample quality chunks one shank at a time, and compute PSD one channel at a time. Keep the workflow inside `ephys_processing`.

### Tests to write first

| Test | Passing behavior |
|---|---|
| Reordered source and signal identity | Scramble saved columns in a four-shank fixture with tied depths. Use the lab CatGT integration to verify identifiable AP and LF tones on known columns, including column 383. This checks waveform order independently of the metadata. |
| Per-shank quality | Assert that each detector call receives only that shank's channels and the selected source rows, with the recorded gains and seed. Return distinctive labels from shanks whose channels interleave in AP order. Check the merged CSV/JSON rows and verify that changing another shank's traces does not change labels for the shank under test. Cover a populated subset of shanks and invalid label identities. |
| Artifact and plot readback | Reopen both `.meta` files, the `.mat`, CSV/JSON, and inspection pickles. Verify binary paths, coordinates, AP/LF order, Kilosort indices and groups, metric units and values, and the plotted row mapping. Across equivalent runs with inspection enabled and disabled, require identical AP/LF binary bytes and equivalent recording metadata, allowing run-specific paths and creation times. |
| Failure and launcher regression | Inject a swapped site or LF order, an unsupported QC input, and a report failure. Verify input failure, useful logs, cleanup, and batch continuation. Check collision preservation, artifact options and dry run, and rerun legacy route tests. Use fixture paths so changing the editable ProbeB example has no effect on the tests. |

### Orchestrator and worker assignments

Sol (`gpt-6.2-sol`) orchestrates the addendum. After plan approval, Sol starts one worker for the next task in the table, reviews the result, and closes that worker before starting another. At most one worker is active at any time. Use Sol workers (`gpt-6.2-sol`) for implementation and integrations that require scientific or engineering judgment. Use Luna workers (`gpt-6-luna`) for bounded checks and documentation.

| Task | Sol orchestrator | Worker |
|---|---|---|
| Tests and RED | Confirm the tests fail for the expected reasons and commit the tests before production changes. | **Sol** writes and runs the fixture, readback, and real CatGT tests. |
| Channel mapping and AP/LF readback | Review source identities, geometry, gains, and frame mappings. | **Sol** implements the channel records and verifies each output pair against them. |
| Per-shank quality detection | Verify each shank is evaluated independently and labels land on the correct AP columns. | **Sol** implements source slicing, detection, and CSV/JSON output. |
| Probe layout and Kilosort map | Check that both outputs use the same verified geometry and that Kilosort indices match the AP binary. | **Sol** adapts the existing renderer and map writer. |
| AP/LF inspection | Check units, array axes, and the figure row mapping. | **Sol** integrates RMS, PSD, plots, and inspection pickles. |
| Launcher and publication | Review editable defaults, dry run, artifact readback, and collision handling. | **Sol** connects the launcher and publishes the verified bundle atomically. |
| GREEN and REFACTOR | Confirm integration results, legacy regressions, and AP/LF byte parity. | **Sol** runs the tests with `uv run`, including the installed lab CatGT integration, and refactors with tests passing. |
| Local ProbeB pilot | Review the excerpt before the full run and obtain the user's review of the full bundle before cluster qualification. | **Sol** runs a fresh excerpt and then a full local ProbeB run. |
| Slurm setup | Review the cluster installation, paths, and resource settings. | **Sol** prepares the cluster configuration. |
| Slurm dry run | Confirm the preview matches the intended recording, profile, destination, and artifacts. | **Luna** submits the dry run and reports the log. |
| Slurm qualification | Review the excerpt comparison before the full run and review the final validation record. | **Sol** runs the matching excerpt and full probe with headless inspection. Compare artifact inventory, channel map, source spans, and quality labels for the excerpts. Record runtime and storage. |
| README | Check the instructions against the verified runs. | **Luna** documents the editable ProbeB settings, per-shank QC, artifact locations, channel ordering, and tested Slurm invocation. |

## Local ProbeB validation addendum

The full CT031 ProbeB run used the fresh `inspection-addendum-full` label and completed in 277.448 seconds, using 15,744,265,049 bytes. It produced 18,920,680 AP frames and 1,576,724 LF frames, 384 consistent channel rows, and all eight inspection artifacts. The `[120000, 165001)` excerpt produced 45,001 AP and 3,751 LF frames in 5.110 seconds. The full local bundle is ready for user review. Slurm qualification follows acceptance of that bundle, and no Slurm execution is recorded here.
