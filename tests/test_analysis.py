"""Statistics, labels and the result scripts, end to end on tiny saved runs."""

from __future__ import annotations

import os
import json
import runpy
import subprocess
import sys

import pytest
import yaml

from temporal_fl.analysis.collect import load_run, load_runs, tidy_row, validate_run
from temporal_fl.analysis.frontier import frontier_points
from temporal_fl.analysis.statistics import format_interval, mean_interval, paired_comparison
from temporal_fl.analysis.tables import defence_label, fedavg_comparison_table, paired_accuracy_table
from temporal_fl.config import load_variants, run_identity, run_settings
from temporal_fl.paths import CONFIG_DIR, REPO_ROOT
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
    assert labels[6] == "temporal(alpha=0.3, freeze, warmup=1) + median"


def test_sensitivity_labels_keep_all_detector_settings_separate():
    variants = load_variants(CONFIG_DIR / "experiments/e8_sensitivity.yaml")
    labels = {defence_label({"defence": {"name": v.defence.name, "params": v.defence.params}}) for v in variants}
    assert len(labels) == 16


def test_reports_use_the_exact_clean_twin_and_keep_adaptive_directions_separate():
    base = {"seed": 8, "defence": _temporal(), "training": {"lr": 0.05}}
    clean_settings = {**base, "attack": {"name": "none"}}
    clean = {"config": clean_settings, "summary": {"final_test_accuracy": 0.8, "detection": None}}
    mismatched = {
        "config": {**clean_settings, "training": {"lr": 0.01}},
        "summary": {"final_test_accuracy": 0.99, "detection": None},
    }
    attacked = []
    for direction, accuracy in (("fixed", 0.7), ("negative_mean", 0.75)):
        config = {**base, "attack": {
            "name": "white_box_adaptive", "num_malicious": 2, "start_round": 7,
            "params": {"direction": direction, "strength": 0.5},
        }}
        attacked.append({"config": config, "summary": {"final_test_accuracy": accuracy, "detection": {"tpr": 0.5}}})
    runs = [clean, mismatched, *attacked]
    table = paired_accuracy_table(runs)
    assert "80.00% | 70.00% | -10.00" in table
    assert "Awaiting clean twin" in paired_accuracy_table([mismatched, *attacked])
    points = frontier_points(runs)
    label = defence_label(base)
    assert points[f"{label} / fixed"][0] == pytest.approx((0.5, 0.1, 0.5))
    assert points[f"{label} / negative_mean"][0] == pytest.approx((0.5, 0.05, 0.5))


def _script(name, *arguments, env_results):
    environment = {"RESULTS_DIR": str(env_results), "PYTHONPATH": str(REPO_ROOT / "src")}
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "analysis" / name), *arguments],
        capture_output=True,
        text=True,
        env={**os.environ, **environment},
        check=False,
    )


def test_fedavg_interval_uses_complete_matched_seeds_and_counts_divergence():
    runs = []
    for seed, candidate, reference in [(1, 0.75, 0.70), (2, 0.50, 0.55), (3, None, 0.60)]:
        for method, accuracy in [("median", candidate), ("fedavg", reference)]:
            runs.append({"config": {"seed": seed, "training": {"lr": 0.1}, "defence": {"name": method, "params": {}},
                                    "attack": {"name": "none", "params": {}, "num_malicious": 0}},
                         "summary": {"final_test_accuracy": accuracy}})
    runs.append({"config": {**runs[0]["config"], "seed": 4}, "summary": {"final_test_accuracy": 0.6}})
    table = fedavg_comparison_table(runs)
    assert "| median | 2 | 1 | 1 | +0.00 | [-63.53, +63.53]" in table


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
    after_plot = _script("audit_results.py", "--config", str(path), env_results=results)
    assert "failed (" not in after_plot.stdout
    (runs[0]["path"] / "metrics.jsonl").unlink()
    damaged = _script("audit_results.py", "--config", str(path), env_results=results)
    assert damaged.returncode == 1
    assert "mismatched (1)" in damaged.stdout and "metrics.jsonl" in damaged.stdout


def test_terminal_divergence_is_valid_but_config_and_log_corruption_are_rejected(write_config, results):
    folder = run_experiment(write_config(), 0)
    run = load_run(folder)
    summary = run["summary"]
    summary.update(status="diverged", rounds_completed=1, final_test_accuracy=None, final_test_loss=None)
    log = folder / "metrics.jsonl"
    log.write_text(json.dumps({"round": 1, "diverged": True}) + "\n")
    validate_run(run)
    log.write_text(json.dumps({"round": 2, "diverged": True}) + "\n")
    with pytest.raises(ValueError, match="sequence"):
        validate_run(run)
    run["config"]["seed"] += 1
    with pytest.raises(ValueError, match="identity"):
        validate_run(run)


def test_full_confirmation_generates_paired_conditions_and_rejects_unbracketed_sweep(tmp_path):
    generate = runpy.run_path(str(REPO_ROOT / "scripts/analysis/calibrate_thresholds.py"))["write_confirmation_studies"]
    configs = load_variants(CONFIG_DIR / "preflight/threshold_calibration.yaml")
    settings = run_settings(configs[0], configs[0].seeds[0])
    settings.pop("seed")
    settings.pop("defence")
    choices = {c.defence.name: {"name": c.defence.name, "params": c.defence.params} for c in configs}
    report = {"experiment": "fixture", "selected_defences": list(choices.values()), "settings": settings,
              "clean_seeds": configs[0].seeds, "brackets_target": dict.fromkeys(choices, True)}
    seeds = [36101, 36102, 36103, 36104, 36105]
    root = tmp_path / "confirmation"
    with pytest.raises(ValueError, match="disjoint"):
        generate(root, report, configs[0].seeds)
    report["brackets_target"]["per_client_cusum"] = False
    with pytest.raises(ValueError, match="extend"):
        generate(root, report, seeds)
    assert not root.exists()
    report["brackets_target"]["per_client_cusum"] = True
    generate(root, report, seeds)
    for label, count in [("primary", 150), ("honest_shift", 30), ("recovery", 30)]:
        variants = load_variants(root / f"{label}.yaml")
        cases = [run_settings(c, s) for c in variants for s in c.seeds]
        assert len(cases) == count and set(c["seed"] for c in cases) == set(seeds)
        if label != "primary":
            intervention = "attack_pause" if label == "recovery" else "benign_shift"
            changed = [dict(c) for c in cases if intervention in c]
            assert len(changed) == count // 2
            for case in changed:
                del case[intervention]
                assert case in cases
        else:
            clean = [c for c in cases if c["attack"]["num_malicious"] == 0]
            assert len(clean) == 25
            for case in cases:
                assert any({**case, "attack": c["attack"]} == c for c in clean)


def test_calibration_equidistant_rates_prefer_below_target_then_higher_threshold(write_config, results):
    path = write_config(seeds=[0], federation={"num_clients": 4, "rounds": 25}, grid={"defence": [
        {"name": "per_round_robust_z", "params": {"threshold": t}} for t in (3, 4, 5)
    ]})
    for config, positives in zip(load_variants(path), (6, 4, 4)):
        settings = run_settings(config, 0)
        identity = run_identity(settings)
        folder = results / config.name / f"seed0-{identity}"
        folder.mkdir(parents=True)
        records = [{"round": i, "flagged": [i <= positives, False, False, False]} for i in range(1, 26)]
        records[-1].update(test_accuracy=0.5, test_loss=1)
        (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, records)))
        (folder / "config.yaml").write_text(yaml.safe_dump(settings))
        (folder / "provenance.json").write_text(json.dumps({"git": {"commit": "fixture", "dirty": False}}))
        (folder / "summary.json").write_text(json.dumps({
            "run_id": identity, "status": "completed", "rounds_completed": 25,
            "final_test_accuracy": 0.5, "final_test_loss": 1,
        }))
    calibrate = runpy.run_path(str(REPO_ROOT / "scripts/analysis/calibrate_thresholds.py"))["calibration_report"]
    report = calibrate(path, 0.05, 1)
    assert report["brackets_target"]["per_round_robust_z"]
    assert report["selected"]["per_round_robust_z"]["threshold"] == 5
