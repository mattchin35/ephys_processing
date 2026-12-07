# Open Ephys CatGT implementation plan

Implement CatGT preprocessing for full-width, 384-channel NP2014 Open Ephys streams in the CT031 no-SY layout. Local implementation and an actual ProbeB excerpt are validated; full-stream and Slurm qualification remain pending. [Workflow specification](openephys_catgt_workflow_spec.md) and [software design guidelines](SoftwareDesign.md)

## Architecture and dependencies

- **Workflow entry point.** The existing launcher supports editable defaults and CLI inputs (`--catgt-input` or `--catgt-manifest`), takes `CATGT_INSTALL_DIR`/`--catgt-install-dir` as the CatGT installation directory, and takes native metadata as a separate setting. Dry run is the default; `--catgt-run` processes. Row selections use zero-based half-open source bounds. [Open Ephys launcher](../run_openephys_preprocessing.py)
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
3. **Pending:** process one complete CT031 probe and review the independent AP/LF readback, sample-row mapping, logs, and output placement before cluster qualification.

Use memory maps and bounded chunks for waveform data and sample counters. Temporary staging and CatGT output are placed under the session's `ephys/derived`; confirm available destination space before a full-stream run. Process one complete probe at a time during the pilot to limit disk I/O.

## Milestone 2 Cluster execution

Begin cluster work after local implementation and CT031 validation. Use the same Python launcher and the existing Slurm wrapper. Keep environment and filesystem settings in the cluster configuration and use the verified lab profile from the local milestone. [Cluster launch conventions](../README.md#open-ephys-preprocessing) and [Slurm wrapper](../src/shell_scripts/hpc_openephys_preprocessing.sh)

1. Prepare the cluster checkout at the location expected by the wrapper. Build the locked Python environment there with `uv sync --locked` before submission. Confirm `uv` and the CatGT wrapper are usable from an allocated compute node.
2. Configure session paths and scheduler log directory. Confirm the session's `ephys/derived` is writable and has enough space; the CatGT temporary workspace is created there, so there is no separate scratch setting. Check scheduler resources before submission. [Slurm resource options](https://slurm.schedmd.com/sbatch.html)
3. Submit a dry run through `sbatch src/shell_scripts/hpc_openephys_preprocessing.sh`. Review the resolved source, per-session derived destination, and CatGT profile reported by the job.
4. Submit the same original CT031 recording and excerpt bounds used locally, with a fresh destination. Confirm successful completion, check the effective profile and CatGT version in the log, and compare AP/LF readback, dimensions, and source-row mappings with the local result.
5. Complete the milestone with a successful Slurm run of one full CT031 probe. Verify both pairs and source-row correspondence at the expected `ephys/derived` destination. Record the launch command, CatGT installation, runtime, and storage use in the cluster validation record.

## README deliverable

**Complete:** the [project README](../README.md) documents the editable workstation configuration, CLI alternatives, dry run, output and log locations, and the separate-argument CatGT launcher. Add a tested Slurm invocation only after cluster qualification.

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
