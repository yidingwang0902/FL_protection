"""Every run records its full configuration and code version."""

from __future__ import annotations

import getpass
import json
import platform
import socket
from pathlib import Path

import torch
import yaml

from temporal_fl.config import load_config, run_settings
from temporal_fl.paths import REPO_ROOT
from temporal_fl.provenance import collect_provenance, git_state
from temporal_fl.runner import run_experiment


def test_provenance_records_code_software_and_hardware():
    provenance = collect_provenance(torch.device("cpu"))
    assert provenance["python"] == platform.python_version()
    assert provenance["packages"]["torch"] is not None
    assert provenance["hardware"]["device"] == "cpu"
    assert provenance["git"] == git_state()
    assert set(provenance["git"]) == {"commit", "dirty"}


def test_provenance_records_the_gpu(device):
    hardware = collect_provenance(device)["hardware"]
    assert hardware["device"] == str(device)
    assert ("gpu" in hardware) == (device.type == "cuda")


def test_provenance_leaves_out_identifying_details():
    text = json.dumps(collect_provenance(torch.device("cpu"))).lower()
    assert socket.gethostname().lower() not in text
    assert getpass.getuser().lower() not in text
    assert str(Path.home()).lower().replace("\\", "\\\\") not in text
    assert str(REPO_ROOT).lower().replace("\\", "\\\\") not in text


def test_saved_config_is_the_complete_settings_of_the_run(write_config, results):
    path = write_config()
    run_dir = run_experiment(path, 1)
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved == run_settings(load_config(path), 1)
    assert saved["seed"] == 1


def test_run_folder_holds_every_record(write_config, results):
    run_dir = run_experiment(write_config(), 0)
    names = {path.name for path in run_dir.iterdir()}
    assert names == {"config.yaml", "provenance.json", "metrics.jsonl", "summary.json"}
