# Running on a Slurm cluster

## 1. Prepare a fixed checkout

Run all commands from the repository root. Review and commit the intended code and configurations on the development machine before transferring a checkout. Preserve that revision throughout a batch: an array expands its YAML when each task starts, so editing it while jobs are queued can change the task mapping.

Record the revision in your run notes:

```bash
git rev-parse HEAD
git status --short
```

Keep separate results locations for different code revisions. Transfer local-only files and back them up separately from Git.

## 2. Configure the environment and storage

Copy `.env.example` to `.env` and fill in the account, QOS, GPU request, modules,
virtual environment and storage paths. `.env` is ignored by Git, so these values never
reach the repository. Every job script reads it through `slurm/env.sh`.

Use cluster-approved software modules and storage paths. Keep account details and machine-specific paths in `.env`. Cluster policy determines which node may prepare data and environments; use a GPU allocation for training.

After filling in `.env`, load the environment and prepare downloadable datasets on a node where this is permitted:

```bash
source slurm/env.sh
python scripts/verify_environment.py
python scripts/download_data.py fashion_mnist cifar10
```

Jobs never download data. FEMNIST requires separate LEAF preparation; see `src/temporal_fl/data/leaf.py`. Prefer absolute paths for `DATA_DIR`, `RESULTS_DIR` and `VENV_DIR` in the cluster's `.env`.

## 3. Submit a smoke test

```bash
bash slurm/submit.sh slurm/smoke_test.sh
```

It checks the environment on a GPU node and runs both `e0_smoke` synthetic cases. Its log in `logs/` ends with `SMOKE TEST PASSED` on success. The smoke script overrides `RESULTS_DIR` and writes under `results/smoke-<job-id>/` in the checkout. Preserve that folder and log if investigating a setup problem.

## 4. Preview the grid and time one run

```bash
source slurm/env.sh
python scripts/generate_grid.py --config configs/experiments/e3_heterogeneity.yaml
bash slurm/submit.sh --time=4:0:0 slurm/run_single.sh configs/experiments/e3_heterogeneity.yaml 62581 0
```

The listing columns are array task, variant, seed, attack and defence. Inspect the YAML for complete settings. The example time limit is a starting request, not a measured runtime; use the pilot's elapsed time and peak memory to size subsequent jobs. Cost can vary substantially across defences and attacks.

Check that the pilot has all four run artifacts listed in [Reproducibility](REPRODUCIBILITY.md), then inspect its accuracy curve and log.

Before submitting the full CIFAR-10 scale grid, run the six-round GPU memory preflight for residual CUSUM and the protected temporal detector. This reaches the residual CUSUM calibration SVD at the full model and client count.

```bash
bash slurm/submit_grid.sh configs/preflight/e9_gpu_memory.yaml 1
```

## 5. Submit a job array

```bash
bash slurm/submit_grid.sh configs/experiments/<file>.yaml 8
```

This submits one array task per variant and seed of the experiment file, with at most
8 running at once. Options after the number go to `sbatch`, for example `--time=2:0:0`.
`python scripts/generate_grid.py --config <file>` lists the tasks without submitting.

A compatible finished run is skipped, so the same command can resubmit a stopped grid. Unfinished runs restart from round 1; this is not checkpoint recovery. Before resubmitting, confirm the original tasks have stopped, since concurrent writers to the same run folder are not protected by a lock.

To submit one missing or unfinished task, use:

```bash
bash slurm/submit.sh slurm/run_single.sh configs/experiments/<file>.yaml <seed> <variant>
```

A completed run is not forced to rerun by this command. Use a separate `RESULTS_DIR` in `.env` for a deliberate repeat, after earlier jobs have finished. See the provenance limitations in [Reproducibility](REPRODUCIBILITY.md).

### Calibrate thresholds before comparing detectors

The full Fashion-MNIST calibration uses 45 clean runs. Submit them after the real-data smoke test succeeds.

```bash
bash slurm/submit_grid.sh configs/preflight/threshold_calibration.yaml 4
```

Once all calibration runs finish, select the threshold closest to a 5% honest-submission flag rate for each detector from round 6 onward. Generate and preview the held-out grid with disjoint seeds before submitting it.

```bash
source slurm/env.sh
python scripts/analysis/calibrate_thresholds.py --config configs/preflight/threshold_calibration.yaml \
  --target 0.05 --from-round 6 --count-study "$RESULTS_DIR/calibrated_count.yaml" \
  --held-out-seeds 2401 2402 2403
python scripts/generate_grid.py --config "$RESULTS_DIR/calibrated_count.yaml"
bash slurm/submit_grid.sh "$RESULTS_DIR/calibrated_count.yaml" 4
```

Keep `calibration.json` and the generated YAML with the batch. Use the clean runs in the held-out grid to report the observed flag rates alongside detection. Calibrate again before applying the same comparison to a different dataset or training schedule.

## 6. Audit, export and retrieve

On a login node, after `source slurm/env.sh`:

```bash
python scripts/analysis/audit_results.py --config configs/experiments/<file>.yaml
python scripts/analysis/make_tables.py <experiment>
python scripts/analysis/make_figures.py <experiment>
python scripts/analysis/collect_results.py <experiment>
```

Use the `name` field in the YAML for `<experiment>`. For the current study the result folder names end in `_randomized`.

Copy the experiment's results folder back with `rsync` or `scp`. Results are never
committed.

Retain raw run folders even if report generation fails or needs later corrections. Save the job IDs, expanded grid listing, revision and logs with the batch notes. The audit treats a folder without `summary.json` as unfinished, including a task that is still running; interpret it alongside the scheduler status.

## If a job fails

| Symptom | First check |
| --- | --- |
| Submission fails | Account, QOS and GPU request in `.env`; scheduler message |
| Python cannot import the package | `source slurm/env.sh` and its module/virtual-environment settings |
| Dataset is missing | `DATA_DIR` and the separate preparation step |
| GPU is unavailable | Allocated GPU and the GPU smoke-test log |
| Job reaches its time or memory limit | Pilot measurements and the requested scheduler resources |
| Finished-run conflict | Saved provenance, current revision and results location |
| Audit reports missing runs | Array task mapping, scheduler status and task logs |
