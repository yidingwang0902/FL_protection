"""Generate result tables from collected runs."""

from __future__ import annotations

import json
from collections import defaultdict
from statistics import mean, stdev
from typing import Any

from temporal_fl.analysis.collect import load_records
from temporal_fl.analysis.statistics import mean_interval


def attack_label(config: dict[str, Any]) -> str:
    attack = config["attack"]
    settings = ", ".join(f"{key}={value}" for key, value in sorted(attack["params"].items()))
    label = f"{attack['name']}({settings})" if settings else attack["name"]
    count = attack["num_malicious"]
    if count:
        participants = "attacker" if count == 1 else "attackers"
        label = f"{label}, {count} {participants} from round {attack['start_round']}"
    pause = config.get("attack_pause")
    if pause:
        label += f", paused in rounds {pause['start_round']}–{pause['end_round'] - 1}"
    if shift := config.get("benign_shift"):
        label += f", honest shift at round {shift['round']} on clients {shift['clients']} ({shift['fraction']:.0%})"
    return label


def defence_label(config: dict[str, Any]) -> str:
    """A label that differs whenever two defences in one experiment differ."""
    return _component_label(config["defence"])


def _component_label(defence: dict[str, Any]) -> str:
    params = defence["params"]
    if defence["name"] == "composed":
        return f"{_component_label(params['detector'])} + {_component_label(params['aggregator'])}"
    if defence["name"] == "temporal":
        reference = {"beta": 0.3, "slack": 3.0, "threshold": 12.0, "freeze_level": 2.0, "warmup": 5}
        changed = [
            "freeze" if params["protect_baseline"] else "no freeze",
            *(["peer-seeded"] if params.get("seed_from_peers") else []),
            *(f"{key} off" for key in sorted(params) if key.startswith("use_") and not params[key]),
            *([] if params.get("graduated_response", True) else ["hard response"]),
            *(f"{key}={params[key]}" for key, value in reference.items() if params.get(key, value) != value),
        ]
        return f"temporal(alpha={params['alpha']}, " + ", ".join(changed) + ")"
    settings = ", ".join(f"{key}={value}" for key, value in sorted(params.items()))
    return f"{defence['name']}({settings})" if settings else defence["name"]


def partition_label(config: dict[str, Any]) -> str:
    partition = config["federation"]["partition"]
    settings = ", ".join(
        f"{key}={value}"
        for key, value in sorted(partition["params"].items())
        if key != "min_samples"
    )
    return f"{partition['name']}({settings})" if settings else partition["name"]


def by_partition(runs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split runs by data partition, so tables never average across partitions."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[partition_label(run["config"])].append(run)
    return dict(sorted(groups.items()))


def clean_twin_key(config: dict[str, Any]) -> str:
    """Match the entire saved run configuration except its attack."""
    return json.dumps({key: value for key, value in config.items() if key not in ("attack", "attack_pause")}, sort_keys=True)


def paired_accuracy_table(runs: list[dict[str, Any]]) -> str:
    """Show each attacked run alongside its clean twin."""
    clean = {clean_twin_key(run["config"]): run for run in runs if run["config"]["attack"]["name"] == "none"}
    attacked = [run for run in runs if run["config"]["attack"]["name"] != "none"]
    if not attacked:
        return "No attacked runs."
    lines = [
        "| Seed | Attack | Defence | Clean accuracy | Attacked accuracy | Change (points) | Clean honest flags from round 6 |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run in sorted(attacked, key=lambda run: run["config"]["seed"]):
        config, result = run["config"], run["summary"]
        control = clean.get(clean_twin_key(config))
        after = result["final_test_accuracy"]
        after_text = f"{after:.2%}" if after is not None else result["status"]
        before_text, delta, false_flags = "Awaiting clean twin", "—", "—"
        if control is not None:
            control_result = control["summary"]
            before = control_result["final_test_accuracy"]
            before_text = f"{before:.2%}" if before is not None else control_result["status"]
            if before is not None and after is not None:
                delta = f"{100 * (after - before):+.2f}"
            rate = (control_result["detection"] or {}).get("honest_flag_rate_from_round_6")
            if rate is not None:
                false_flags = f"{rate:.1%}"
        lines.append(
            f"| {config['seed']} | {attack_label(config)} | {defence_label(config)} | "
            f"{before_text} | {after_text} | {delta} | {false_flags} |"
        )
    return "\n".join(lines)


def fedavg_comparison_table(runs: list[dict[str, Any]]) -> str:
    """Pair final accuracy with FedAvg on the same seed and all other settings."""
    def key(config, omit):
        return json.dumps({k: v for k, v in config.items() if k != omit}, sort_keys=True)

    references = {key(r["config"], "defence"): r["summary"] for r in runs
                  if r["config"]["defence"]["name"] == "fedavg"}
    if not references:
        return ""
    groups = defaultdict(list)
    for run in runs:
        if run["config"]["defence"]["name"] != "fedavg":
            groups[key(run["config"], "seed")].append(run)
    lines = [
        "| Condition | Defence | Complete pairs | Missing FedAvg | Diverged pairs | Accuracy change vs FedAvg (points) | 95% interval |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, group in sorted(groups.items()):
        config = group[0]["config"]
        differences = []
        missing = diverged = 0
        for run in group:
            control = references.get(key(run["config"], "defence"))
            if control is None:
                missing += 1
                continue
            accuracy, baseline = run["summary"]["final_test_accuracy"], control["final_test_accuracy"]
            if accuracy is None or baseline is None:
                diverged += 1
                continue
            differences.append(100 * (accuracy - baseline))
        delta = interval_text = "—"
        if differences:
            interval = mean_interval(differences, 0.95)
            delta = f"{interval.mean:+.2f}"
            if interval.count >= 2:
                interval_text = f"[{interval.low:+.2f}, {interval.high:+.2f}]"
        lines.append(f"| {attack_label(config)} | {defence_label(config)} | {len(differences)} | {missing} "
                     f"| {diverged} | {delta} | {interval_text} |")
    return "\n".join(lines) if groups else ""


def stealth_table(runs: list[dict[str, Any]]) -> str:
    """Share of attacker-rounds inside the honest range, one row per attack.

    Uses FedAvg runs only, where nothing filters the attack while it is measured.
    """
    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for run in runs:
        if run["summary"]["stealth"] and run["config"]["defence"]["name"] == "fedavg":
            rows[attack_label(run["config"])].append(run["summary"]["stealth"])
    lines = [
        "| Attack | Norm | Cosine | Krum | All three |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, audits in sorted(rows.items()):
        cells = [
            f"{mean(audit[key] for audit in audits):.2f}"
            for key in ("norm_inside", "cosine_inside", "krum_inside", "all_inside")
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def accuracy_table(runs: list[dict[str, Any]]) -> str:
    """Final test accuracy, mean and standard deviation across seeds."""
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for run in runs:
        key = (attack_label(run["config"]), defence_label(run["config"]))
        cells[key].append(run["summary"]["final_test_accuracy"])
    attacks = sorted({attack for attack, _ in cells})
    defences = sorted({defence for _, defence in cells})
    lines = [
        "| Attack | " + " | ".join(defences) + " |",
        "| --- | " + " | ".join("---" for _ in defences) + " |",
    ]
    for attack in attacks:
        row = [_format_accuracy(cells.get((attack, defence))) for defence in defences]
        lines.append(f"| {attack} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def detection_table(runs: list[dict[str, Any]]) -> str:
    """Client-level detection, for defences that make detection decisions."""
    rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        if run["summary"]["detection"]:
            key = (attack_label(run["config"]), defence_label(run["config"]))
            rows[key].append(run["summary"]["detection"])
    lines = [
        "| Attack | Defence | TPR | FPR | Delay | ROC-AUC | Attacker flag rate "
        "| Honest flag rate (all rounds) | TPR by 20 active rounds | Honest flag rate from round 6 "
        "| Mean longest honest flag streak from round 6 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    keys = ("tpr", "fpr", "mean_delay", "roc_auc", "attacker_flag_rate", "honest_flag_rate",
            "tpr_first_20_active_rounds", "honest_flag_rate_from_round_6", "longest_honest_flag_streak_from_round_6")
    for (attack, defence), results in sorted(rows.items()):
        cells = [_mean_of(results, key) for key in keys]
        lines.append(f"| {attack} | {defence} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_accuracy(values: list[float] | None) -> str:
    if not values:
        return "-"
    known = [value for value in values if value is not None]
    if len(known) != len(values):
        return "diverged"
    if len(known) == 1:
        return f"{known[0]:.3f}"
    return f"{mean(known):.3f} ± {stdev(known):.3f}"


def _mean_of(results: list[dict[str, Any]], key: str) -> str:
    known = [result.get(key) for result in results if result.get(key) is not None]
    return f"{mean(known):.2f}" if known else "-"


def intervention_table(runs: list[dict[str, Any]]) -> str:
    """Pair each intervention with its exact unchanged or continuous control."""
    by_settings = {json.dumps(r["config"], sort_keys=True): r for r in runs}
    lines = [
        "| Seed | Defence | Intervention | Flag rate in window | Matched control | Regained 90% trust / flagged entering pause | Flags after restart |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]

    def rate(row, ids, start, end):
        window = [r for r in load_records(row) if start <= r["round"] <= end and "flagged" in r]
        if len(window) != end - start + 1:
            return f"Incomplete ({len(window)}/{end - start + 1} rounds)"
        flags = [r["flagged"][i] for r in window for i in ids]
        return f"{mean(flags):.2%}" if flags else "—"

    for run in runs:
        cfg = run["config"]
        shift, pause = cfg.get("benign_shift"), cfg.get("attack_pause")
        if not (shift or pause):
            continue
        control_cfg = dict(cfg)
        control_cfg.pop("benign_shift" if shift else "attack_pause")
        control = by_settings.get(json.dumps(control_cfg, sort_keys=True))
        recovered = restart = "—"
        if shift:
            label, ids = "Honest data exchange", shift["clients"]
            start, end = shift["round"], cfg["federation"]["rounds"]
        else:
            label, ids = "Attack pause", run["summary"]["malicious_clients"]
            start, end = pause["start_round"], pause["end_round"] - 1
            detail = (run["summary"]["detection"] or {}).get("pause", {})
            if detail.get("flagged_entering") and detail["regained_90pct_trust"] is not None:
                recovered = f"{detail['regained_90pct_trust']}/{detail['flagged_entering']}"
            restart = rate(run, ids, end + 1, cfg["federation"]["rounds"])
        comparison = rate(control, ids, start, end) if control else "Missing control"
        lines.append(f"| {cfg['seed']} | {defence_label(cfg)} | {label} | {rate(run, ids, start, end)} "
                     f"| {comparison} | {recovered} | {restart} |")
    return "\n".join(lines) if len(lines) > 2 else ""
