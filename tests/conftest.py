"""Shared test fixtures."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import pytest
import torch
import yaml

import temporal_fl.config  # noqa: F401  (imports populate the registries)

# Deterministic runs need this before cuBLAS starts. A run sets it itself, but here an
# earlier test may already have used the GPU, so it is set for the whole session.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SMALL_RUN = {
    "name": "test_run",
    "include": ["datasets/synthetic.yaml"],
    "seeds": [0, 1],
    "federation": {"num_clients": 4, "rounds": 3},
    "training": {"batch_size": 16},
    "runtime": {"device": "cpu"},
}


@pytest.fixture(params=["cpu", "cuda"])
def device(request: pytest.FixtureRequest) -> torch.device:
    """Run a test on CPU and GPU. The GPU case skips only where no GPU exists."""
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    return torch.device(request.param)


@pytest.fixture
def write_config(tmp_path: Path) -> Callable[..., Path]:
    """Write a small experiment file with top-level sections replaced or added."""

    def write(**changes: Any) -> Path:
        path = tmp_path / f"config_{len(list(tmp_path.glob('config_*')))}.yaml"
        path.write_text(yaml.safe_dump({**SMALL_RUN, **changes}), encoding="utf-8")
        return path

    return write


@pytest.fixture
def results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send run folders to a temporary location."""
    folder = tmp_path / "results"
    monkeypatch.setenv("RESULTS_DIR", str(folder))
    return folder
