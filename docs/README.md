# Documentation index

## Reading order

| Guide | Use it for |
| --- | --- |
| [Setup](SETUP.md) | Python environments, package installation and local checks |
| [Cluster runbook](CLUSTER.md) | Preparing a checkout, smoke testing, submitting and retrieving runs |
| [Experiment catalogue](EXPERIMENTS.md) | Experiment purpose, grid sizes and suggested execution order |
| [Reproducibility](REPRODUCIBILITY.md) | Saved artifacts, restart behaviour, review and archiving |

## Where files belong

| Location | Contents | Handling |
| --- | --- | --- |
| `configs/base.yaml` | Shared experiment defaults | Version with code |
| `configs/datasets/` | Dataset and model settings | Version with code |
| `configs/experiments/` | Named experiments and grids | Version with code |
| `src/temporal_fl/` | Research implementation | Version with code |
| `tests/` | Automated checks | Version with code |
| `scripts/` | Python command-line entry points | Version with code |
| `slurm/` | Environment loading and scheduler wrappers | Version with code |
| `.env` | Local paths and cluster settings | Local only; start from `.env.example` |
| `data/`, `results/`, `logs/` | Datasets, outputs and job logs | Separate storage and backups |
| `private/` | Research status, run records and manuscript drafts | Local only; separate backup |

Use one experiment definition for its variants rather than copying YAML files for each run. Preserve finished run folders and their full metadata. Put interpretation and working notes outside raw run folders.

## Entry points

| Task | Entry point |
| --- | --- |
| Check installed software | `scripts/verify_environment.py` |
| Prepare downloadable datasets | `scripts/download_data.py` |
| List variants and seeds | `scripts/generate_grid.py` |
| Execute one run | `scripts/run_experiment.py` |
| Submit a smoke test or single job | `slurm/submit.sh` |
| Submit a complete experiment grid | `slurm/submit_grid.sh` |
| Check grid completeness | `scripts/audit_results.py` |
| Export complete settings and summaries | `scripts/collect_results.py` |
| Generate presentation outputs | `scripts/make_tables.py`, `scripts/make_figures.py` |

Generated tables and figures supplement the raw artifacts; review their grouping before drawing conclusions. See [Reproducibility](REPRODUCIBILITY.md).
