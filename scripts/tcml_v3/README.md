# TCML Clean-Slate v3.0 Run Bundle

Standalone SLURM pipeline for a fresh TabBench-Bio v3.0 run on TCML with zero v2.0 carryover.

## Clean-Slate Guarantees

- Requires a brand-new, non-existent run directory (`RUN_ROOT`, atomically claimed at submit time) containing fresh `.venvs/`, `.cache/`, `control/jobs.json`, `results/split_manifest.json`, and `results/results.sqlite`.
- Builds every environment fresh via `uv` from v3.0 `environments/*.txt` (zero AutoGluon in peer venvs; `AUTOGLUON` stays isolated in `environments/autogluon.txt`).
- Freezes `split_manifest.json` from `cap_25000` (a full-sample capped cell covering every enabled dataset, including `gp-maize-FT` and `gp-switchgrass-HT`), then pre-populates `DUMMY` across all 28 cells.
- Uses the full 28-cell grid (`configs/grid_sweep_all.json`) plus all tuned grids (`configs/models/*_tuned.json`) with a uniform 3600 s (1 h) per-split time limit across all models, including `AUTOGLUON`.
- Schedules each fold separately for `AUTOGLUON`, `ILTM-TUNED` and all models at `n_train >= 500` or full training size. The full roster uses four dataset shards per fold. Explicit dataset lists use up to 18 datasets per shard. Other small-sample cells run in a single task per `(cell, model)`. SLURM array chunks of at most 1000 indices chain via `afterany` to respect the CPU and GPU concurrency limits.
- Never reads, copies, or merges any v2.0 database, legacy cache, or archived venv.

## SLURM Topology

- Resource allocation: `--nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G`
- CPU partition: `--partition=day`
- GPU partition: `--partition=L40Sday --account=l40s --gres=gpu:L40S:1`
- Dependency chain: `tbb-v3-env -> tbb-v3-prep -> tbb-v3-smoke -> (tbb-v3-cpu & tbb-v3-gpu) -> tbb-v3-finalize` (all dependent jobs use `--kill-on-invalid-dep=yes`)

## Slurm memory failures

Each eligible dataset, model, grid cell and fold gets its own attempt. A memory failure on one fold never excludes another. Full-sample LATTICE jobs use a fresh process for each dataset to release host memory.

Before fitting, each array worker saves the current split and its Slurm IDs in `control/active/`. It removes that file after committing the outcome. A worker writes its completion marker only when every assigned split has a result or an explicit skip.

The finalizer runs after the arrays end, even if a worker failed. It checks the interrupted split against the job plan, DUMMY dimensions and `sacct`. If both the matching allocation and its batch step report `OUT_OF_MEMORY`, the split receives a terminal `fail` with reason `slurm_oom`. A result already committed before the kill takes precedence.

The finalizer resubmits the affected workers with the same resource limits and schedules a new finalizer. Restarted workers skip recorded outcomes. A second OOM on a different split follows the same rule. Missing evidence, timeouts, cancellations and unrelated crashes block publication until resolved. A process kill alone is insufficient evidence of an OOM.

## Usage

Dry-run first from the repository root on the TCML login node:

```bash
bash scripts/tcml_v3/submit.sh --run-root /scratch/$USER/tabbench-bio-v3 --dry-run
```

To run only the six corrected TDC tasks, ICC and AML, use a fresh run directory and pass the grid filename.

```bash
bash scripts/tcml_v3/submit.sh --grid grid_tdc_icc_aml.json --run-root /scratch/$USER/tabbench-bio-tdc-icc-aml
```

For the full benchmark, omit `--grid`.

```bash
bash scripts/tcml_v3/submit.sh --run-root /scratch/$USER/tabbench-bio-v3
```

For other interruptions, check the finalizer log, resolve the cause and resume once the previous jobs have stopped. The launcher skips workers with `control/done/*.done` markers.

```bash
bash scripts/tcml_v3/submit.sh --run-root /scratch/$USER/tabbench-bio-v3 --resume
```
