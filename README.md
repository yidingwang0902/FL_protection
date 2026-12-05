# FL Protection

A research implementation of temporal defences for cross-silo federated learning. It asks how well the shared model learns and how long an honest client can lose its influence after a false alarm. The temporal detector compares each client's update with its recent history and uses the accumulated evidence to weight that client's contribution.

## Run a local smoke test

The smoke test runs two three-round simulations on synthetic data. It works on a CPU and uses CUDA when available. Clone this repository using the URL under GitHub’s **Code** button. Open a terminal in the cloned folder and create a virtual environment. Python 3.11 matches the study environment.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -e .
python scripts/verify_environment.py
python scripts/run_experiment.py --config configs/experiments/e0_smoke.yaml --all
python scripts/analysis/audit_results.py --config configs/experiments/e0_smoke.yaml
```

On a clean checkout, the audit should report `e0_smoke_randomized: 2 expected, 2 finished`. Each run writes its resolved configuration, source revision, round log and summary under `results/`. [Setup and GPU dependencies](docs/SETUP.md) · [Output files and provenance](docs/REPRODUCIBILITY.md)

## Reproduce an experiment

| Research question | Where to start |
| --- | --- |
| How do FedAvg and the temporal detector behave when all clients are honest? | [First Fashion-MNIST comparison](docs/REPLICATION.md#first-real-data-comparison) |
| How do alarm thresholds affect honest participation and detection timing on new seeds? | [Clean calibration and the 40-run held-out comparison](docs/REPLICATION.md#fashion-mnist-threshold-study) |
| Does pausing the detector's reference prolong honest-client exclusion? | [Matched Fashion-MNIST and CIFAR-10 pause comparisons](docs/REPLICATION.md#reference-pause-comparisons) |
| How do 18 server configurations compare on the same clients and seeds? | [Fashion-MNIST benchmark inputs and report](docs/PAPER_RESULTS.md#choose-a-comparison) |

For cluster runs, configure your account, data directory and software modules using the [Slurm runbook](docs/CLUSTER.md). Preview a grid before allocating GPUs.

```bash
python scripts/generate_grid.py --config configs/replication/cifar10/reference_pause_off.yaml
```

## Rebuild the paper tables and figure

After training, run the matching report from the same checkout. For example, these commands read the two-run Fashion-MNIST pilot and the 40-run held-out threshold study, respectively. Each can run independently on a CPU.

```bash
python scripts/analysis/paper_results.py pilot
python scripts/analysis/paper_results.py heldout
```

Open `results/paper_reports/<study>/summary.csv` for the comparison and `runs.csv` for the individual seeds. The pilot also produces a client-weight figure in PDF and PNG. If you copied the runs from a cluster, pass their parent directory with `--results`. The [paper report guide](docs/PAPER_RESULTS.md) lists all six comparisons, their inputs and how to read the measurements.

## Repository layout

| Directory | Purpose |
| --- | --- |
| [src/temporal_fl/](src/temporal_fl/) | Client training, aggregation methods, temporal detector and metrics |
| [configs/](configs/) | Dataset settings, experiment definitions, scenarios and preflight checks |
| [configs/replication/](configs/replication/) | Study configurations grouped by dataset |
| [scripts/](scripts/) and [scripts/analysis/](scripts/analysis/) | Prepare data, run experiments, audit outcomes and generate tables or plots |
| [slurm/](slurm/) | Submit individual cases and job arrays |
| [tests/](tests/) | Unit tests and behavioural checks for CPU and CUDA |
| [docs/](docs/) | Setup, experiment design, replication instructions and command index |

## Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The setup guide documents the known detector test failures and the behaviours they check. [Test interpretation](docs/SETUP.md#known-detector-checks)
