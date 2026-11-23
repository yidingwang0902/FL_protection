# FL Protection

FL Protection is a research prototype for detecting persistent model poisoning in cross-silo federated learning. The server tracks each client's updates across rounds, measures persistent deviations from its reference baseline and uses accumulated evidence to weight updates during aggregation.

The repository includes a configurable training harness, robust aggregation and detection baselines, simulated poisoning benchmarks, and scripts for analysing results. Calibration and cluster validation are pending.

## Quick start

Follow the [setup guide](docs/SETUP.md) to create a Python environment on Windows or Linux and install the project. From the repository root, check the environment and run both three-round synthetic cases.

```bash
python scripts/verify_environment.py
python scripts/run_experiment.py --config configs/experiments/e0_smoke.yaml --all
```

The smoke test requires no dataset download. The default device selection uses CUDA when available. Add `--require-gpu` to the environment check to verify GPU access explicitly.

## Run experiments

| Task | Guide |
| --- | --- |
| Install dependencies and prepare datasets | [Setup](docs/SETUP.md) |
| Choose a benchmark and preview its variants | [Experiment catalogue](docs/EXPERIMENTS.md) |
| Submit a pilot or experiment grid with Slurm | [Cluster runbook](docs/CLUSTER.md) |
| Audit, compare and archive results | [Reproducibility](docs/REPRODUCIBILITY.md) |

YAML files in `configs/experiments/` inherit shared defaults from `configs/base.yaml` and can include dataset and scenario settings. Every recorded attack draw has a clean twin. Each variant and seed defines a run. The runner records the resolved configuration, software and hardware provenance, per-round metrics and final summary under `results/` by default.

## Project layout

```text
configs/          Dataset, model and experiment settings
src/temporal_fl/  Training, detector, baselines, benchmarks and metrics
scripts/          Experiment, audit and analysis commands
slurm/            Cluster submission scripts
tests/            Automated tests
docs/             Setup, experiments and reproducibility guides
```

See the [documentation index](docs/README.md) for the full list of entry points. Git tracks the source, configurations, tests and documentation. Datasets, outputs, logs and machine-specific settings are stored locally.
