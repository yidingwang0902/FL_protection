# FL Protection

FL Protection is a research prototype for studying model poisoning in cross-silo federated learning. Its temporal detector tracks how each client’s updates change across training rounds. Repeated deviations build evidence, and that evidence reduces the client’s weight when the server combines updates.

The experiments measure model accuracy, attacker detection, false flags on honest clients, recovery after an attack pauses, and computational cost. Baselines include equal-weight FedAvg, robust aggregators, a per-round robust z-score detector, and residual CUSUM.

**To replicate the study**, start with the synthetic check below, then choose a comparison in the [replication guide](docs/REPLICATION.md). It gives the exact settings, seeds, cluster commands and reference observations for Fashion-MNIST and CIFAR-10.

## Run a local smoke test

Copy the HTTPS URL from GitHub's **Code** menu and substitute it for `<repository-url>` below. Then create and activate a virtual environment using the [setup guide](docs/SETUP.md). Python 3.11 matches the cluster's Python series.

```bash
git clone <repository-url> FL_protection
cd FL_protection
git rev-parse HEAD
```

From this directory, install the package, run both synthetic cases and audit their outputs.

```bash
python -m pip install -e .
python scripts/verify_environment.py
python scripts/run_experiment.py --config configs/experiments/e0_smoke.yaml --all
python scripts/analysis/audit_results.py --config configs/experiments/e0_smoke.yaml
```

This runs two three-round synthetic cases with the same seed, one clean and one attacked. It requires no dataset download. The runner uses CUDA when available and otherwise uses CPU. Add `--require-gpu` to the environment check to confirm CUDA access.

## Choose an experiment

The [experiment catalogue](docs/EXPERIMENTS.md) lists each research question, dataset and run count. The full grids cover Fashion-MNIST, CIFAR-10 and FEMNIST. Run the grid preview before starting a batch to see the exact variant and seed for each task.

```bash
python scripts/generate_grid.py --config configs/experiments/e3_heterogeneity.yaml
```

The recorded scenarios share attack settings across methods, and each attack has a same-seed clean counterpart. For a first cluster batch, follow the [Slurm runbook](docs/CLUSTER.md) for the GPU smoke test, timed real-data runs, threshold calibration and the E9 memory check.

The Fashion-MNIST calibration used 75 clean runs. A focused confirmation compares FedAvg with the original and calibrated temporal thresholds on five reserved seeds. The broader study design also includes changes in honest client data and recovery after an attack pauses. [Replication guide](docs/REPLICATION.md) · [Experiment design](docs/EXPERIMENTS.md)

## Review saved results

Each run saves its resolved configuration, revision and environment, per-round metrics, and final summary to `results/` by default. Use a separate `RESULTS_DIR` when switching revisions or repeating a batch. [Reproducibility guide](docs/REPRODUCIBILITY.md)

```bash
python scripts/analysis/audit_results.py --config configs/experiments/e0_smoke.yaml
python scripts/analysis/make_tables.py e0_smoke_randomized
```

The [command index](docs/README.md#commands-by-stage) also lists the tools for exporting CSVs, plotting runs and selecting thresholds on clean calibration seeds.

## Repository layout

| Path | Contents |
| --- | --- |
| [`configs/`](configs/) | Shared defaults, datasets, experiments, scenarios and preflight grids |
| [`configs/replication/`](configs/replication/) | Exact grids for the follow-up comparisons, grouped by dataset |
| [`src/temporal_fl/`](src/temporal_fl/) | Client training, server aggregation, detector, baselines and metrics |
| [`scripts/`](scripts/) | Environment checks, data preparation, grid previews and experiment runner |
| [`scripts/analysis/`](scripts/analysis/) | Result audit, threshold calibration, exports, tables and figures |
| [`slurm/`](slurm/) | Cluster environment and job submission scripts |
| [`tests/`](tests/) | CPU and CUDA regression tests |
| [`docs/`](docs/) | Setup, experiments, cluster and reproducibility guides |

Machine settings in `.env`, downloaded datasets, logs, run outputs and private research notes are kept outside Git.

## Run the tests

Install the development dependencies after the editable install above, then run the test suite from the repository root.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
