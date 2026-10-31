"""Resolve data, results and log locations from the environment; no hard-coded paths."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def data_dir() -> Path:
    return _location("DATA_DIR", "data")


def results_dir() -> Path:
    return _location("RESULTS_DIR", "results")


def _location(key: str, default: str) -> Path:
    """Environment variable, then .env, then a folder inside the repository."""
    path = Path(os.environ.get(key) or _read_env_file().get(key) or default).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _read_env_file() -> dict[str, str]:
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return {}
    values = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    return values
