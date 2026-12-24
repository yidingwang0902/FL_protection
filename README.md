# FL Protection

**Temporal defences for cross-silo federated learning**

[Quick start](#quick-start) · [How the detector works](docs/METHOD.md) · [Experiments](#reproduce-a-comparison) · [Report guide](docs/PAPER_RESULTS.md) · [Citation](#citation)

How long can an honest client keep training without contributing directly to the shared model? This repository pairs model accuracy with round-by-round client histories. It includes a PyTorch simulator, configurable aggregation methods and scripts to reproduce comparisons on Fashion-MNIST and CIFAR-10.

## What final accuracy misses

In a clean Fashion-MNIST pilot, FedAvg reached **89.70%** test accuracy and the protected temporal detector reached **89.73%**. All 20 clients submitted updates for 100 rounds. Under the detector, three clients lost all direct aggregation weight and never regained it during the run.

![Client 16 first received zero weight in round 6, client 4 in round 19 and client 14 in round 39. All three stayed at zero through round 100.](docs/figures/e3_fashion_mnist_clean_client_weights.png)

*One matched seed (62581), with no attackers.* The three clients accounted for 95 + 82 + 62 = **239 zero-weight updates** out of 1,900 opportunities after warm-up. The pilot illustrates the measurement problem. The original exports lack a recorded Git revision. [Training commands and run IDs](docs/REPLICATION.md#first-real-data-comparison) · [Accuracy curves](docs/figures/e3_fashion_mnist_clean_accuracy.png)

## Quick start

Start in the root of a clean Git clone. Use Python 3.11 for the reference environment. The example and smoke test run on a CPU without image datasets.

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -e .
python scripts/verify_environment.py
python examples/participation.py
```

The example reads four hand-written client histories. Client 0 first loses weight in round 6, returns in round 7 and loses weight again in round 8. [Check the example by hand](docs/METHOD.md#read-a-client-history).

### Run a local smoke test

```bash
python scripts/run_experiment.py --config configs/experiments/e0_smoke.yaml --all
python scripts/analysis/audit_results.py --config configs/experiments/e0_smoke.yaml
```

Expect `e0_smoke_randomized: 2 expected, 2 finished`. The clean and disturbed simulations each run for three rounds. They check the training and logging paths. The audit also checks for uncommitted code and mismatched revisions. Use a fresh `RESULTS_DIR` for a new replication.

[Setup and GPU packages](docs/SETUP.md) · [Run files, provenance and dataset fingerprints](docs/REPRODUCIBILITY.md)

## Reproduce a comparison

Each report reads saved runs. The number of cases below describes the report, which may use a subset of a training grid.

| Question | Dataset | Cases | Report |
| --- | --- | ---: | --- |
| Can accuracy mask exclusion? | [Fashion-MNIST pilot](docs/REPLICATION.md#first-real-data-comparison) | 2 | `pilot` |
| Does pausing a reference matter with randomly mixed data? | [Fashion-MNIST IID](docs/REPLICATION.md#reference-pause-comparisons) | 6 | `iid-pause` |
| What changes with uneven client data? | [Fashion-MNIST ablation](configs/experiments/e4_ablation.yaml) | 12 | `uneven-pause` |
| Does that comparison extend to another dataset? | [CIFAR-10](docs/REPLICATION.md#reference-pause-comparisons) | 12 | `cifar-pause` |
| How do thresholds affect exclusion and detection timing? | [Fashion-MNIST held-out seeds](docs/REPLICATION.md#fashion-mnist-threshold-study) | 40 | `heldout` |
| How do 18 server configurations compare? | [Fashion-MNIST benchmark](docs/PAPER_RESULTS.md#choose-a-comparison) | 216 | `benchmark` |

**Rebuild the pilot figure.** Prepare Fashion-MNIST once, then train the two variants on a GPU. Run the final command on a CPU or GPU with both completed run folders available.

```bash
python scripts/download_data.py fashion_mnist
python scripts/run_experiment.py --require-gpu --config configs/experiments/e3_heterogeneity.yaml --seed 62581 --variant 0
python scripts/run_experiment.py --require-gpu --config configs/experiments/e3_heterogeneity.yaml --seed 62581 --variant 12
python scripts/analysis/paper_results.py pilot
```

Open `results/paper_reports/pilot/`. Start with `summary.csv` for group comparisons, `runs.csv` for individual runs and `clients.csv` for first exclusion, return and relapse. The script also writes `client_weights.png` and `client_weights.pdf`. Use `--results` to read a different results root and `--output` to choose a separate report parent.

**Scope.** The pause comparisons switch reference protection from the start of training. They do not replay a change at a selected client's first alarm. The six reports above describe the studies supported by this checkout. Raw training logs, datasets and model checkpoints are not bundled. [Interpretation and limitations](docs/METHOD.md#what-the-experiments-can-establish)

## Repository guide

| Task | Start here |
| --- | --- |
| Trace scoring and direct aggregation | [Detector](src/temporal_fl/detector/temporal_detector.py) · [Trust-weighted mean](src/temporal_fl/defences/temporal.py) |
| Choose a workload | [Experiment catalogue](docs/EXPERIMENTS.md) · [Replication grids](configs/replication/) |
| Run a grid on a cluster | [Slurm runbook](docs/CLUSTER.md) · [Launch scripts](slurm/) |
| Check a completed experiment | [Grid audit](scripts/analysis/audit_results.py) · [Analysis scripts](scripts/analysis/) |
| Find more commands | [Documentation index](docs/README.md) |

Preview the six CIFAR-10 pause-off runs without training or allocating a GPU.

```bash
python scripts/generate_grid.py --config configs/replication/cifar10/reference_pause_off.yaml
```

## Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The [CPU workflow](.github/workflows/reproduction.yml) covers the synthetic smoke test, audit and reporting tests. The full suite also checks scientific behaviour. Three [known detector checks](docs/SETUP.md#known-detector-checks) expose limitations of the default configuration. Their assertions remain in place.

## Citation

Use the [software citation](CITATION.cff) and include the commit from `git rev-parse HEAD`. For a replication, also record the YAML path, variant, seed and environment from the run folder. This is research software for a manuscript in preparation.
