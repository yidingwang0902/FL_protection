# FL Protection

**Temporal defences for cross-silo federated learning**

[Quick start](#quick-start) · [Method](docs/METHOD.md) · [Experiments](#reproduce-a-comparison) · [Known limitations](#known-detector-limitations) · [Citation](#citation)

**How long can an honest client keep training while receiving zero aggregation weight?** FL Protection is a PyTorch simulator for studying client participation on Fashion-MNIST and CIFAR-10. Its reports pair model accuracy with individual client histories to show when exclusion begins, how long it lasts and whether it recurs.

> **Research status** · Manuscript in preparation. The default detector can exclude honest clients and miss persistent changes. [Three behavioural tests](#known-detector-limitations) document these limitations.

## What final accuracy misses

In a clean Fashion-MNIST pilot, all 20 clients submitted updates for 100 rounds. The two methods finished just **0.03 percentage points** apart in test accuracy.

| Method | Final test accuracy | Clients given zero weight | Zero-weight updates in rounds 6–100 |
| --- | ---: | ---: | ---: |
| [FedAvg, equal client weights](src/temporal_fl/defences/fedavg.py) | 89.70% | 0 of 20 | 0 of 1,900 |
| [Protected temporal detector](src/temporal_fl/defences/temporal.py) | 89.73% | 3 of 20 | 239 of 1,900 |

![Under the temporal detector, clients 16, 4 and 14 first received zero weight in rounds 6, 19 and 39 respectively. All three remained at zero through round 100.](docs/figures/e3_fashion_mnist_clean_client_weights.png)

The three clients shown above never regained positive weight during the run. Together they accounted for 95 + 82 + 62 = **239** zero-weight updates across 20 clients × 95 rounds after warm-up. FedAvg gives every client an equal share by design.

This illustration uses **one matched pair** (seed `62581`, no attackers). The original exports lack a recorded Git revision. [Run IDs and settings](docs/REPLICATION.md#first-real-data-comparison) · [Accuracy curves](docs/figures/e3_fashion_mnist_clean_accuracy.png)

## How the detector works

The server compares each client's update with its history and with peer updates. The [pilot configuration](configs/experiments/e3_heterogeneity.yaml) uses two thresholds.

- **Reference learning.** A suspicion score above 2 pauses updates to the client's reference. Scores can build and references can pause during the first five rounds, while all clients still receive full trust.
- **Aggregation.** From round 6, trust falls as suspicion rises. A score of 12 or more gives the client zero direct weight. The server normalises positive trust values to obtain aggregation shares.

An update with zero direct weight can still influence the peer statistics. The detector requires access to individual updates and stable client identities across rounds. It provides no formal privacy guarantee. [Follow one round step by step](docs/METHOD.md#follow-one-round)

## Quick start

Clone the repository and run the commands from its root. Use Python 3.11 for the reference environment. The example and smoke test work on a CPU without downloading datasets.

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -e .
python scripts/verify_environment.py
python examples/participation.py
```

The example prints four hand-written histories. Client 0 receives zero weight in round 6, returns in round 7 and loses weight again in round 8. A first return can be temporary. [Check the example by hand](docs/METHOD.md#read-a-client-history)

### Run a local smoke test

Use a clean Git checkout. For a repeat or a different revision, set `RESULTS_DIR` to a fresh directory. The audit checks the recorded revision and whether the checkout was clean.

```bash
python scripts/run_experiment.py --config configs/experiments/e0_smoke.yaml --all
python scripts/analysis/audit_results.py --config configs/experiments/e0_smoke.yaml
```

Expect `e0_smoke_randomized: 2 expected, 2 finished`. Both simulations run FedAvg with four clients for three rounds, once with honest updates and once with a sign flip. [Setup and GPU packages](docs/SETUP.md) · [Run files and dataset fingerprints](docs/REPRODUCIBILITY.md)

## Reproduce a comparison

### Rebuild the pilot figure

Download Fashion-MNIST once and train both variants on a GPU. The reporting command runs on a CPU with both completed run folders available.

```bash
python scripts/download_data.py fashion_mnist
python scripts/run_experiment.py --require-gpu --config configs/experiments/e3_heterogeneity.yaml --seed 62581 --variant 0
python scripts/run_experiment.py --require-gpu --config configs/experiments/e3_heterogeneity.yaml --seed 62581 --variant 12
python scripts/analysis/paper_results.py pilot
```

Open `results/paper_reports/pilot/` under the default settings. Compare `summary.csv` with `runs.csv` and use `clients.csv` to trace exclusion, return and relapse. The figure is available as `client_weights.png` and `client_weights.pdf`. Use `--results` to read a different results root and `--output` to choose a separate report parent.

### Choose a report

Replace `pilot` in the last command with a report name below once its training runs are complete. Counts refer to the cases each report reads. Some training grids contain additional cases.

| Report | Dataset and settings | Cases | Question |
| --- | --- | ---: | --- |
| `pilot` | [Fashion-MNIST](docs/REPLICATION.md#first-real-data-comparison) | 2 | Can similar final accuracies hide exclusion? |
| `iid-pause` | [Fashion-MNIST, randomly mixed](docs/REPLICATION.md#reference-pause-comparisons) | 6 | How does pausing reference learning affect participation? |
| `uneven-pause` | [Fashion-MNIST, uneven client data](configs/experiments/e4_ablation.yaml) | 12 | What changes under clean and disturbed conditions? |
| `cifar-pause` | [CIFAR-10, two client splits](docs/REPLICATION.md#reference-pause-comparisons) | 12 | Does the pause comparison extend to a second dataset? |
| `heldout` | [Fashion-MNIST, held-out seeds](docs/REPLICATION.md#fashion-mnist-threshold-study) | 40 | How do thresholds affect exclusion and detection timing? |
| `benchmark` | [Fashion-MNIST, 18 server configurations](docs/PAPER_RESULTS.md#choose-a-comparison) | 216 | How does accuracy vary across methods and conditions? |

The pause comparisons set the reference rule at the start of training. They do not test an intervention triggered by one client's first alarm. Datasets, raw logs and checkpoints are stored separately. [Report inputs and output columns](docs/PAPER_RESULTS.md) · [Interpretation limits](docs/METHOD.md#what-the-experiments-can-establish)

## Run the tests

Install the development dependencies and run the full suite from the activated environment.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The [CPU workflow](.github/workflows/reproduction.yml) runs the smoke test, audits its outputs and checks the example and reporting code. The detector tests run separately as part of the full suite.

### Known detector limitations

Three [behavioural tests](tests/test_detector.py) fail on fixed synthetic inputs. Expect **three failures on CPU** and **three more when CUDA is available**. The CUDA cases are skipped on CPU-only systems.

| Synthetic input | Observed behaviour |
| --- | --- |
| All clients honest | Client 16's reference pauses in round 2. Its direct weight stays at zero from round 6 through round 30. |
| Client 0 changes from round 7 onwards | The detector misses the sustained change and excludes honest client 16. |
| Client 0 changes only in rounds 7–10 | Client 16 still has zero weight in round 20. The assertion checks the honest peers only. |

All three tests reuse the same noise sequence. Client 16 loses weight before either simulated change begins. These cases cannot establish how often either error occurs. [Test details](docs/SETUP.md#known-detector-checks)

```bash
python -m pytest -q --tb=short tests/test_detector.py
```

## Repository guide

| Task | Start here |
| --- | --- |
| Trace a detector decision | [Scoring](src/temporal_fl/detector/temporal_detector.py) · [Reference updates](src/temporal_fl/detector/protected_baseline.py) · [Aggregation](src/temporal_fl/defences/temporal.py) |
| Choose a workload | [Experiment catalogue](docs/EXPERIMENTS.md) · [Replication grids](configs/replication/) |
| Run a grid on a cluster | [Slurm runbook](docs/CLUSTER.md) · [Launch scripts](slurm/) |
| Check a completed experiment | [Grid audit](scripts/analysis/audit_results.py) · [Analysis scripts](scripts/analysis/) |
| Find more commands | [Documentation index](docs/README.md) |

Preview the six CIFAR-10 runs with reference pausing disabled, without training or allocating a GPU.

```bash
python scripts/generate_grid.py --config configs/replication/cifar10/reference_pause_off.yaml
```

## Citation

Cite the software using [CITATION.cff](CITATION.cff). Include the exact revision from `git rev-parse HEAD`. For each experiment, record the YAML path, variant and seed, and retain `config.yaml`, `provenance.json`, `metrics.jsonl` and `summary.json` with the results.
