Ephys Processing
==============================

Analysis pipeline for ephys data. Supports SGLX; now implementing OpenEphys support based in spikeinterface.

Open Ephys preprocessing
------------

This section describes the legacy SpikeInterface preprocessing route. Set
`USE_CATGT = False` in `run_openephys_preprocessing.py` before following these
steps. The CatGT route is documented below.

Use **`run_openephys_preprocessing.py`** in the project root on both the
workstation and the cluster. It replaces `preprocess_oe_hpc.py`; the old
`main_oe_hpc.py` launcher reference was stale.

1. Edit the session configuration at the top of the Python file: `SESSION_NAME`,
   `SUBJECT_ID`, `SESSION_ROOT`, `EXPERIMENT_NAME`, and `STREAM_NAME`.
   Set `SESSION_ROOT` to the session's actual path on the machine running it.
   All processing settings also live in that file; the Slurm wrapper contains
   no session or processing configuration.
2. With uv installed, run these commands from the project root on each machine
   to prepare its own Python 3.12 environment and check imports without processing data:

   ```bash
   uv sync --locked
   uv run --locked run_openephys_preprocessing.py --help
   ```

   Keep `pyproject.toml`, `uv.lock`, and `.python-version` with the checkout.
   Create the cluster environment there rather than copying the workstation's
   `.venv`. Prepare it before submitting jobs, especially if compute nodes
   cannot download packages. uv must be available on the batch job's PATH;
   conda activation is no longer used by this launcher.
3. On the workstation, execute the Python entry point directly:

   ```bash
   uv run --locked run_openephys_preprocessing.py
   ```

   You can also run that file in the IDE using the project's `.venv` interpreter.
4. On the cluster, the wrapper assumes the checkout is `~/ephys_processing`.
   From that checkout, submit:

   ```bash
   sbatch src/shell_scripts/hpc_openephys_preprocessing.sh
   ```

   Review its scheduler resources, email, and log path for your cluster account;
   the log directory must already exist. Its only executable command invokes
   the same Python entry point through uv.

The editable launcher setting `DRY_RUN` defaults to `False`. Set it to `True`
to validate the selected inputs and print a plan without processing signal
samples or writing outputs. The preview does not test filtering, signal quality,
available disk space, or guarantee future write access. `--help` only checks
imports and argument parsing; run without it for validation.

In this legacy SpikeInterface workflow, both commands default to `--stage all`:
preprocessing followed by binary inspection. To run either stage separately,
append `--stage preprocess` or `--stage inspect` to the workstation or `sbatch`
command. Inspection requires the existing AP and LFP outputs. A dry run of
`all` treats enabled preprocessing products as future inspection inputs;
disabled products must already exist. The `--stage` options apply to this
legacy workflow; CatGT supports preprocessing only.

Raw data are read from `SESSION_ROOT/ephys/raw`. Outputs are saved under
`SESSION_ROOT/ephys/derived/<sanitized-stream-name>/`: probe layout,
`chanMap.mat`, LFP binary and metadata, AP binary and metadata, and channel
quality JSON/CSV. Inspection writes to `SESSION_ROOT/figures` and
`SESSION_ROOT/processed`. Preprocessing does not skip existing results based
on parameters; check the output location before rerunning.

The files in `src/preprocessing` are implementation modules:
`preprocess_openephys.py` orchestrates the shared processing and
`ap_preprocessing_openephys.py` supplies AP preprocessing. Their `main()`
functions are standalone examples with separate hardcoded sessions; use the
root entry point above for routine runs. This workflow prepares data and
inspection outputs; it does not run spike sorting.

### CatGT broadband preprocessing

The entry point ships with `USE_CATGT = True` and a full CT031 ProbeB source
configured in editable constants at the top of `run_openephys_preprocessing.py`.
Its default `run_label` is `inspection`. From the project root, run the
no-argument command to process the configured recording:

```bash
uv run --locked run_openephys_preprocessing.py
```

Set `DRY_RUN = True` before running the same command to preview and validate
the configured inputs without processing signal samples or writing outputs.
The editable configuration uses `CATGT_INSTALL_DIR` (default
`~/Documents/spikeglx_tools/CatGT-linux`) on the workstation and
`CATGT_CLUSTER_INSTALL_DIR` (default
`/gs/gsfs0/users/mchin1/spikeglx_tools/CatGT-linux`) on the cluster.
`RUN_ON_CLUSTER` defaults to `False`. Set it to `True` for no-argument editable
CatGT runs on the cluster. The flag selects the installation path while the
configured recordings, metadata, and `DRY_RUN` setting continue to apply.
Explicit `--catgt-install-dir` CLI values take precedence. The native NP2014 AP
metadata path is `CATGT_NATIVE_META`. The repo's
`src/shell_scripts/run_catgt.sh` receives the executable path and each CatGT
argument separately. It runs executable binaries directly and uses the system
Linux loader for a readable lab binary that lacks execute permission.

The editable artifact switches are `CATGT_WRITE_CHANNEL_QUALITY`,
`CATGT_SAVE_PROBE_LAYOUT`, `CATGT_WRITE_CHANMAP`, and `CATGT_RUN_INSPECTION`.
Channel quality uses the shared raw detector settings
`CHANNEL_QUALITY_SEED`, `CHANNEL_QUALITY_NUM_RANDOM_CHUNKS`,
`CHANNEL_QUALITY_CHUNK_DURATION_S`, `CHANNEL_QUALITY_OUTSIDE_LOCATION`, and
`CHANNEL_QUALITY_DIRECTION`. Quality detection runs independently on each
populated shank. Its CSV and JSON labels are aligned to the verified AP
columns. AP and LF use one shared verified binary column order. The
`validation.json` manifest records the source-to-acquisition permutation and
the physical display-row-to-AP-column permutation used by inspection plots.

Each input publishes to
`<session>/ephys/derived/<sanitized-stream>/catgt/<recording-run>/`. The
directory contains flat AP/LF binary and metadata pairs, `validation.json`,
`channel_quality.csv` and `channel_quality.json`, `probe_layout.png`, and
`chanMap.mat` when those artifact switches are enabled. With waveform
inspection enabled, `inspection/metrics.pkl` and
`inspection/ap_rms.png`, `inspection/lf_rms.png`, and
`inspection/lf_psd.png` are also written. The metrics pickle contains AP/LF RMS
in microvolts and LF PSD in microvolts squared per Hz. The plots arrange
channels by physical probe position while preserving the AP-column mapping in
the manifest.

Edit `CATGT_INPUTS` for the recordings to process. Add one dictionary per
probe/input, with `binary` set to that probe's full `continuous.dat` path.
Optional `session_root`, `settings_xml`, `structure_oebin`, `sample_numbers`,
`imro`, and `stream_name` values override auto-detected locations or stream
selection when needed. `rows` optionally selects a zero-based half-open source
frame interval `(start, stop)`; omit it to process the full file. Each input
must be one contiguous run: a sample-counter gap or reset fails that input and
reports the first discontinuity row and adjacent counter values. Set an
optional `run_label` to distinguish runs or excerpts; use a fresh label for
every repeat. Publication checks for an existing destination immediately
before renaming the completed output directory into place. A destination found
at that check is reported as a collision and preserved. A concurrent empty
directory created after the check can be replaced by the rename.

Alternatively, provide only the source and reference pair through repeatable
`--catgt-input` or `--catgt-manifest`, together with `--catgt-install-dir DIR`
and `--catgt-native-meta FILE`. Explicit source CLI runs publish only the AP/LF
pairs and `validation.json`. To generate inspection artifacts, use the editable
entry point settings above. CLI inputs default to metadata-only preview, and
`--catgt-run` starts processing. The manifest supports row selections and path
overrides. CatGT is an external dependency installed separately.

The CT031 ProbeB local and Slurm pilots completed. Slurm job 742028 passed the
metadata-only dry run. Excerpt job 742038 produced the same 45,001 AP and 3,751
LF frames as the workstation run. Full job 742040 completed with all eight
inspection artifacts and 384 ordered channels matching the workstation. The
cluster settings used `RUN_ON_CLUSTER = True` and the configured CT031 raw path.
See the [CatGT implementation plan](docs/openephys_catgt_implementation_plan.md#cluster-probeb-validation-addendum)
for labels, job logs, resource use, and output details.

Submit from `~/ephys_processing` with the verified command below.

```bash
LD_LIBRARY_PATH="/gs/gsfs0/hpc01/rhel8/apps/conda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  sbatch --export=ALL --ntasks=1 --cpus-per-task=1 --mem=16G --time=02:00:00 \
  src/shell_scripts/hpc_openephys_preprocessing.sh
```

The resource options above override the existing wrapper's scheduler defaults
for the full pilot.

The supported scope is 30 kHz NP2014 broadband data with 384 saved neural
channels, no SY column, and an external probe reference. See the
[CatGT workflow specification](docs/openephys_catgt_workflow_spec.md) for
processing and metadata details. Successful outputs go under
`<session>/ephys/derived/<sanitized-stream>/catgt/<recording-run>/`, with a
`validation.json`; the AP and LF `.bin`/`.meta` pairs are flat in that
directory. Logs are in the sibling `catgt/logs/` directory. Staging and
temporary CatGT output use a temporary directory inside that session's
`ephys/derived` and are cleaned up afterward. Existing destinations are
collisions. A batch continues after an input fails and returns a nonzero exit
status if any input failed.

To use the legacy SpikeInterface workflow instead, set `USE_CATGT = False` at
the top of the Python file, then follow the legacy steps above.

Project Organization
------------

    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── preprocessing           <- All the important code is in here right now.
    │   │   └── binary_inspection.py - Inspect binary recordings with simple visualizations.
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │   └── build_features.py
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── predict_model.py
    │   │   └── train_model.py
    │   │
    │   └── visualization  <- Scripts to create exploratory and results oriented visualizations
    │       └── visualize.py

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
