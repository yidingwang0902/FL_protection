"""Statistics, labels and the result scripts, end to end on tiny saved runs."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import yaml

from temporal_fl.analysis.collect import load_runs, tidy_row
from temporal_fl.analysis.statistics import format_interval, mean_interval, paired_comparison
from temporal_fl.analysis.tables import defence_label
from temporal_fl.paths import REPO_ROOT
from temporal_fl.runner import run_experiment


def test_mean_interval_by_hand():
    interval = mean_interval([1.0, 2.0, 3.0], confidence=0.95)
    # mean 2, sd 1, t(0.975, 2) = 4.303, so the half width is 4.303 / sqrt(3).
    assert interval.mean == 2.0
    assert interval.high - 2.0 == pytest.approx(4.303 / 3**0.5, rel=1e-3)
    assert format_interval(interval, 2) == "2.00 ± 2.48"
    assert format_interval(mean_interval([5.0], 0.95), 1) == "5.0"


def test_paired_comparison_uses_only_shared_seeds():
    result = paired_comparison({0: 0.9, 1: 0.85, 2: 0.72, 3: 0.5}, {0: 0.8, 1: 0.7, 2: 0.6})
    assert result["pairs"] == 3
    assert result["mean_difference"] == pytest.approx((0.1 + 0.15 + 0.12) / 3)
    assert 0 < result["t_p_value"] < 1
    single = paired_comparison({0: 1.0}, {0: 0.5})
    assert single["t_p_value"] != single["t_p_value"]  # NaN with one pair


def _temporal(**changes):
    params = {
        "alpha": 0.3, "beta": 0.3, "slack": 3.0, "threshold": 12.0, "freeze_level": 2.0,
        "warmup": 1, "use_common_motion": True, "use_baseline": True, "protect_baseline": True,
        "seed_from_peers": False, "use_persistence": True, "use_peer_calibration": True,
        "use_cusum": True, "graduated_response": True,
    }
    return {"name": "temporal", "params": {**params, **changes}}


def test_every_ablation_and_composition_gets_its_own_label():
    variants = [
        _temporal(),
        _temporal(protect_baseline=False),
        _temporal(seed_from_peers=True),
        _temporal(use_cusum=False),
        _temporal(use_common_motion=False),
        _temporal(graduated_response=False),
        {
            "name": "composed",
            "params": {"detector": _temporal(), "aggregator": {"name": "median", "params": {}}},
        },
        {"name": "trimmed_mean", "params": {"trim_fraction": 0.2}},
        {"name": "trimmed_mean", "params": {"trim_fraction": 0.1}},
    ]
    labels = [defence_label({"defence": variant}) for variant in variants]
    assert len(set(labels)) == len(labels)
    assert labels[6] == "temporal(alpha=0.3, freeze) + median"


def _script(name, *arguments, env_results):
    environment = {"RESULTS_DIR": str(env_results), "PYTHONPATH": str(REPO_ROOT / "src")}
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / name), *arguments],
        capture_output=True,
        text=True,
        env={**os.environ, **environment},
        check=False,
    )


def test_result_scripts_run_on_saved_runs(write_config, results, tmp_path):
    grid = {
        "attack": [
            {"name": "none", "num_malicious": 0, "start_round": 1, "params": {}},
            {"name": "linear_ramp", "num_malicious": 1, "start_round": 2,
             "params": {"ramp": 0.1, "honest_weight": 1.0}},
        ],
        "defence": [{"name": "fedavg", "params": {}}, _temporal()],
    }
    path = write_config(grid=grid, federation={"num_clients": 4, "rounds": 3})
    with open(path, encoding="utf-8") as handle:
        name = yaml.safe_load(handle)["name"]
    for variant in range(4):
        run_experiment(path, 0, variant)

    runs = load_runs(results / name)
    assert len(runs) == 4
    row = tidy_row(runs[0])
    assert "defence.name" in row and "summary.final_test_accuracy" in row

    audit = _script("audit_results.py", "--config", str(path), env_results=results)
    assert "4 finished" in audit.stdout
    assert "missing" in audit.stdout  # seed 1 of each variant was not run

    for script in ("make_tables.py", "make_figures.py", "collect_results.py"):
        completed = _script(script, name, env_results=results)
        assert completed.returncode == 0, completed.stderr
    assert (results / name / "tables.md").is_file()
    assert (results / name / "runs.csv").is_file()
    assert list((results / name / "figures").rglob("*.png"))
    assert list((results / name / "figures").rglob("phase_diagram.png"))
