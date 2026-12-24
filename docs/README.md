# Documentation index

## Reading order

| Guide | Use it for |
| --- | --- |
| [Detector and participation](METHOD.md) | Follow one round, work through a client history and interpret a return |
| [Setup](SETUP.md) | Python environments, package installation and local checks |
| [Replication guide](REPLICATION.md) | Reproducing the Fashion-MNIST and CIFAR-10 comparisons from a fresh clone |
| [Paper tables and figure](PAPER_RESULTS.md) | Turning saved runs into paired comparisons, client histories and the pilot figure |
| [Cluster runbook](CLUSTER.md) | Preparing a checkout, smoke testing, submitting and retrieving runs |
| [Experiment catalogue](EXPERIMENTS.md) | Experiment purpose, grid sizes and suggested execution order |
| [Reproducibility](REPRODUCIBILITY.md) | Saved artifacts, restart behaviour, review and archiving |

## Where files belong

| Location | Contents | Handling |
| --- | --- | --- |
| `configs/base.yaml` | Shared experiment defaults | Version with code |
| `configs/datasets/` | Dataset and model settings | Version with code |
| `configs/experiments/` | Named experiments and grids | Version with code |
| `configs/replication/` | Exact study settings grouped by dataset | Version with code |
| `configs/scenarios/`, `configs/preflight/` | Recorded draws and cluster validation grids | Version with code |
| `src/temporal_fl/` | Research implementation | Version with code |
| `tests/` | Automated checks | Version with code |
| `scripts/` | Environment checks, dataset preparation and experiment commands | Version with code |
| `scripts/analysis/` | Audit, calibration, export and reporting commands | Version with code |
| `slurm/` | Environment loading and scheduler wrappers | Version with code |
| `.env` | Local paths and cluster settings | Local only; start from `.env.example` |
| `data/`, `results/`, `logs/` | Datasets, outputs and job logs | Separate storage and backups |
| `private/` | Research status, run records and manuscript drafts | Local only; separate backup |

Use one experiment definition for its variants rather than copying YAML files for each run. Preserve finished run folders and their full metadata. Put interpretation and working notes outside raw run folders.

## Commands by stage

| Task | Entry point |
| --- | --- |
| Inspect a hand-written client history | [participation.py](../examples/participation.py) |
| Check installed software | [verify_environment.py](../scripts/verify_environment.py) |
| Prepare downloadable datasets | [download_data.py](../scripts/download_data.py) |
| List variants and seeds | [generate_grid.py](../scripts/generate_grid.py) |
| Execute one run | [run_experiment.py](../scripts/run_experiment.py) |
| Submit a smoke test or single job | [submit.sh](../slurm/submit.sh) |
| Submit a complete experiment grid | [submit_grid.sh](../slurm/submit_grid.sh) |
| Check grid completeness | [audit_results.py](../scripts/analysis/audit_results.py) |
| Check or score paired clean CIFAR-10 runs | [cifar_reference_pairs.py](../scripts/analysis/cifar_reference_pairs.py) |
| Select thresholds and prepare held-out runs | [calibrate_thresholds.py](../scripts/analysis/calibrate_thresholds.py) |
| Export complete settings and summaries | [collect_results.py](../scripts/analysis/collect_results.py) |
| Generate tables and figures | [make_tables.py](../scripts/analysis/make_tables.py), [make_figures.py](../scripts/analysis/make_figures.py) |
| Rebuild matched paper comparisons | [paper_results.py](../scripts/analysis/paper_results.py) |

Generated tables and figures supplement the raw artifacts; review their grouping before drawing conclusions. See [Reproducibility](REPRODUCIBILITY.md).
