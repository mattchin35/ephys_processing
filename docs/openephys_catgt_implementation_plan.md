# Open Ephys CatGT implementation plan

Add CatGT preprocessing to `ephys_processing` for full-width, 384-channel NP2014 Open Ephys streams in the CT031 no-SY layout. Validate the CT031 pilot locally before qualifying the same launcher on Slurm. [Workflow specification](openephys_catgt_workflow_spec.md) and [software design guidelines](SoftwareDesign.md)

## Architecture and dependencies

- **Workflow entry point.** Add a CatGT route to the existing Open Ephys launcher. It accepts one or more binaries, the installed `runit.sh` path, and session or sidecar overrides for relocated recordings. Select pilot excerpts with an optional zero-based `[start, stop)` row interval on the original binary. Report the source, interval, profile, destination, and any collision in dry run. Record the source recording identity, interval, and first acquisition sample with each excerpt so the same selection can run on both machines. [Open Ephys launcher](../run_openephys_preprocessing.py)
- **Input inspection and staging.** In `src.preprocessing.openephys_catgt_input`, use focused functions to resolve the exact recording, verify its geometry and channel order, find contiguous segments, and stage each segment. Reuse SpikeInterface for source inspection. Cross-check `settings.xml` and `structure.oebin`, reconstruct the NP2014 IMRO and geometry maps, and warn if an optional session IMRO disagrees. Keep the source row bounds and first acquisition sample in a small segment record. [Existing Open Ephys helpers](../src/preprocessing/preprocess_openephys.py)
- **CatGT execution and publication.** In `src.preprocessing.openephys_catgt`, run each segment in a separate working directory through the installed shell wrapper. Use the lab profile with AP, LF, and `gfix` enabled and LF decimation by 12. Check the exit status and log, independently read both pairs, and verify the source-row mapping. After all segments pass, assemble the outputs in a temporary directory beside `<session>/ephys/derived/<sanitized-stream>/catgt/<recording-run>/`. Copy from scratch if it is on a separate filesystem. Preserve CatGT's folder and file names and publish the directory as a unit with a rename that fails if the destination exists. Report failures and keep logs per input. The launcher exits nonzero after processing the other inputs if any input failed.

Use the project's locked Python environment, NumPy, SpikeInterface, ProbeInterface, the existing SpikeGLX readers, and the standard library for XML, JSON, and subprocess execution. The installed CatGT build is configured per machine. The lab profile from `ecephys_spike_sorting` is recorded in the `ephys_processing` configuration. [Environment configuration](../pyproject.toml) and [dependency lockfile](../uv.lock)

Document array shapes and units at each interface. Stage little-endian signed 16-bit counts with shape `(frames, channels)` on disk. Use zero-based source row bounds, a segment-local `firstSample` of zero, and explicit rates in Hz and gains in microvolts per count. Use the project's read-only SpikeGLX reader and `get_binary_gain_factors` for calibrated readback. A metadata check with the pinned Neo 0.14.5 applied 100 times the expected gain to channel 383 of a no-SY NP2014 stream. [SpikeGLX I/O and gain handling](../src/preprocessing/preprocess_io.py)

## Tests to write before implementation

| Test | Passing behavior |
|---|---|
| Launcher and dry run | Select the exact recording and optional excerpt from its path and sidecars. Report planned destinations and collisions without reading waveform samples or creating outputs. |
| Geometry and channel order | Reconstruct all 384 channel entries for a four-shank NP2014 layout without an IMRO export. Verify a reordered fixture, warn when an optional IMRO disagrees, and fail on inconsistent recording metadata. |
| Segmentation and calibration | Reject invalid frame sizes and ADC overflow. Split at sample-counter gaps or resets and preserve the source offset for each segment. Check quantization against half a native ADC step and verify calibrated readback on channels 0 and 383. |
| Shell and publication | Use a fixture wrapper to verify the lab arguments, separate logs, and AP/LF readback. A failed segment or interrupted copy leaves the final directory absent. A collision at launch or publication preserves the existing destination. |
| Batch and exit status | Verify distinct destinations and source mappings for inputs with the same basename. When one input fails, verify that other valid results are published and that the launcher exits nonzero. |
| CatGT integration | With the lab build, check byte-identical AP pass-through, AP/LF dimensions and LF row alignment, filter response, local CAR, and `gfix`. Verify native NP2014 parity. Compare AP/LF bytes from a standalone run and a repeat in a batch with another input of the same basename. |

After plan approval, write the tests, confirm the intended RED failures with the fixture-based `uv run --locked pytest` suite, and commit the tests before writing production code. Run the real CatGT checks separately with a verified lab build. Implement staging first, then the runner and launcher integration. Run the new and existing Open Ephys tests during GREEN and REFACTOR.

## Milestone 1 Local implementation and CT031 validation

1. Verify a runnable local CatGT installation before end-to-end testing. The workstation wrapper points to a `links/` runtime directory, which is absent in the copy at `/home/matt/Documents/spikeglx_tools/CatGT-linux`. Use a working lab installation and record its version in the run log.
2. Pass the opt-in CatGT checks. Verify recorded geometry and voltage readback on short CT031 ProbeA and ProbeB excerpts, including ProbeB's four-shank layout. Save the excerpt selections for cluster qualification.
3. Process one complete CT031 ProbeA stream and review the independent AP/LF readback, sample-row mapping, logs, and output placement before starting cluster qualification.

Use memory maps and bounded chunks for both waveform data and sample counters. Run one complete probe at a time during the pilot to limit disk I/O and scratch use. One CT031 probe needs about 30.3 GB for the converted broadband copy and temporary AP/LF outputs. Budget about 15.7 GB on the destination filesystem if publication copies the outputs from separate scratch storage.

## Milestone 2 Cluster execution

Begin cluster work after local implementation and CT031 validation. Use the same Python launcher and the existing Slurm wrapper. Keep environment and filesystem settings in the cluster configuration and use the verified lab profile from the local milestone. [Cluster launch conventions](../README.md#open-ephys-preprocessing) and [Slurm wrapper](../src/shell_scripts/hpc_openephys_preprocessing.sh)

1. Prepare the cluster checkout at the location expected by the wrapper. Build the locked Python environment there with `uv sync --locked` before submission. Confirm `uv` and the CatGT wrapper are usable from an allocated compute node.
2. Configure session paths, writable scratch paths without spaces, and the scheduler log directory. Replace the conflicting `-n 16` and `--ntasks=1` directives with one task and an explicit `--cpus-per-task` allocation sized for the pilot. Check the storage estimate before submission. [Slurm resource options](https://slurm.schedmd.com/sbatch.html)
3. Submit a dry run through `sbatch src/shell_scripts/hpc_openephys_preprocessing.sh`. Review the resolved source, per-session derived destination, and CatGT profile reported by the job.
4. Submit the same original CT031 recording and excerpt bounds used locally, with a fresh destination. Confirm successful completion, check the effective profile and CatGT version in the log, and compare AP/LF readback, dimensions, and source-row mappings with the local result.
5. Complete the milestone with a successful Slurm run of one full CT031 probe. Verify both pairs and source-row correspondence at the expected `ephys/derived` destination. Record the launch command, CatGT installation, scratch location, runtime, and storage use in the cluster validation record.

## README deliverable

Add a concise CatGT usage section to the [project README](../README.md). Include one tested workstation example that shows how to select CatGT, specify the Open Ephys input and `runit.sh` path, dry-run the workflow, and run preprocessing. Show where to find the AP and LF pairs, validation record, and logs under the session's `ephys/derived` directory. Add the tested Slurm invocation after cluster qualification. Link to the workflow spec for the processing and metadata details.

## Orchestrator and worker assignments

Sol (`gpt-6.2-sol`) is the orchestrator for the entire implementation. The orchestrator assigns one task at a time, reviews the result, and closes that worker before starting the next. At most one worker may be active at any time, including during tests, pilot runs, and cluster qualification. Workers report their changes and evidence to the orchestrator.

| Task | Sol orchestrator | Worker |
|---|---|---|
| Tests and RED phase | Set the test boundaries, confirm the failures exercise the intended behavior, and commit the tests before production changes. | **Sol** writes the fixture and opt-in tests and runs the fixture suite. |
| Open Ephys input and staging | Review the geometry, calibration, and source-row contracts. | **Sol** implements input resolution, segmentation, and calibrated staging. |
| CatGT execution and publication | Review failure handling, readback, and collision-safe publication. | **Sol** implements shell execution, verification, and per-input publication. |
| Launcher integration | Verify the route matches the plan and check the existing launcher behavior. | **Sol** implements configuration, dry run, and batch exit status. |
| GREEN and REFACTOR | Review the integrated diff and resolve any change in scope. | **Sol** runs the new and existing tests and makes any needed fixes. |
| Local CatGT preflight | Select the build for the pilot based on the reported evidence. | **Luna** checks the wrapper, runtime, version, and scratch space. |
| Local integration and short CT031 excerpts | Review native parity, repeat-run equality, and both probe layouts. | **Sol** runs the opt-in checks and verifies CT031 excerpts. |
| Complete local CT031 trial | Review the full-stream validation record before starting cluster qualification. | **Sol** runs one complete probe and checks the AP/LF outputs and source-row mapping. |
| Cluster environment and Slurm configuration | Review the allocation, installation, and storage settings against the local results. | **Sol** prepares the cluster checkout and configuration and updates the scheduler directives. |
| Cluster dry run | Check the reported source, destination, and CatGT profile before a real submission. | **Luna** submits the configured dry run and reports its log. |
| Cluster excerpt and full recording | Review the excerpt against the local run before authorizing the full run. Review the full-run record to close the cluster milestone. | **Sol** runs and verifies the excerpt and then the complete probe. |
| Project README | Verify the documented commands against the workstation and cluster runs. | **Luna** writes the workstation example after local validation and adds the Slurm invocation after cluster qualification. |

Sol workers use `gpt-6.2-sol`. Luna workers use `gpt-6-luna` for bounded checks and documentation.
