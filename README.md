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

For this legacy SpikeInterface workflow, `DRY_RUN = True` validates the
selected session and prints a plan without creating processing outputs or
reading signal samples. Set `DRY_RUN = False` to run processing. Validation
checks input/probe metadata, planned output locations, existing output files,
and required inspection inputs. It does not test filtering, signal quality,
sampled AP ranges, available disk space, or guarantee future write access.
`--help` only checks imports/argument parsing; run without it for validation.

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

The entry point ships with `USE_CATGT = True`, `DRY_RUN = True`, and the full
CT031 ProbeB source configured in editable constants at the top of
`run_openephys_preprocessing.py`. The default `run_label` is `source-names` so
this example has a destination distinct from the earlier ProbeB output. From
the project root, run the no-argument command to inspect the plan:

```bash
uv run --locked run_openephys_preprocessing.py
```

The default run validates the configured input and prints the plan without
running CatGT. Inspect the paths and validation report, then set `DRY_RUN = False`
in the Python file and rerun the identical command to process data. The
editable configuration uses `CATGT_INSTALL_DIR`, the directory containing the
lab `CatGT` executable, and `CATGT_NATIVE_META`, the native NP2014 AP metadata
file. The repo's `src/shell_scripts/run_catgt.sh` receives the executable path
and each CatGT argument as a separate argument. It runs executable binaries
directly and uses the system Linux loader for a readable lab binary that lacks
execute permission.

Edit `CATGT_INPUTS` for the recordings to process. Add one dictionary per
probe/input, with `binary` set to that probe's full `continuous.dat` path.
Optional `session_root`, `settings_xml`, `structure_oebin`, `sample_numbers`,
`imro`, and `stream_name` values override auto-detected locations or stream
selection when needed. `rows` optionally selects a zero-based half-open source
frame interval `(start, stop)`; omit it to process the full file. Each input
must be one contiguous run: a sample-counter gap or reset fails that input and
reports the first discontinuity row and adjacent counter values. Set an
optional `run_label` to distinguish runs or excerpts; use a fresh label when
repeating a run so output destinations do not collide.

Alternatively, the CLI accepts repeatable `--catgt-input` or
`--catgt-manifest`, plus `--catgt-install-dir DIR` and
`--catgt-native-meta FILE`. These options select a metadata-only dry run;
`--catgt-run` starts processing. The manifest supports row selections and
path overrides. CatGT is an external dependency installed separately.
Cluster use is pending qualification.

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

To return to the legacy SpikeInterface workflow, set `USE_CATGT = False` at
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
