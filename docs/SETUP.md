# Setup

## Local development environment

Python 3.10 or newer. From the repository root:

On Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

Install the PyTorch build that matches your GPU from pytorch.org first if the default
wheel does not. `requirements.txt` gives the supported version ranges.

Copy `.env.example` to `.env`. Leave `DATA_DIR` and `RESULTS_DIR` as they are, or point
them outside the repository. Then download the datasets:

```bash
python scripts/download_data.py fashion_mnist cifar10
```

FEMNIST cannot be downloaded this way; `src/temporal_fl/data/leaf.py` explains how to
prepare it with LEAF.

## Cluster environment

Load the cluster's PyTorch module and, if it lacks a package from `requirements.txt`,
create a virtual environment on top of it with `--system-site-packages`. Put the module
list and the environment's path in `.env` as `CLUSTER_MODULES` and `VENV_DIR`;
`slurm/env.sh` loads both in every job. FLAME needs scikit-learn 1.3 or newer.

## Verifying the environment

```bash
python scripts/verify_environment.py               # add --require-gpu on a GPU node
python -m pytest
```

The editable install makes `temporal_fl` importable from this checkout. If tests fail before collection with `ModuleNotFoundError: temporal_fl`, check that you activated the intended environment and completed `python -m pip install -e .`.

Keep environment checks, automated test outcomes and research validation distinct: a successful import or smoke test verifies execution, while detector behaviour and calibration need separate review. Continue with the [cluster runbook](CLUSTER.md).

## Known detector checks

Three behavioural checks for the default detector failed on both CPU and CUDA in the 4 December 2026 validation. On the fixed sequence of honest updates, one client's reference paused in round 2 and the client received zero weight from round 6 onward. In the persistent-change fixture, the detector also missed the changed client. The brief-change fixture checks whether the honest peers regain full trust by round 20. The same honest client still had zero trust. The test assertions are preserved so changes to this behaviour remain visible. [Detector tests](../tests/test_detector.py)
