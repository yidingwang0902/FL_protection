"""Generate result tables from collected runs."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean, stdev
from typing import Any


def attack_label(config: dict[str, Any]) -> str:
    attack = config["attack"]
    settings = ", ".join(f"{key}={value}" for key, value in sorted(attack["params"].items()))
    label = f"{attack['name']}({settings})" if settings else attack["name"]
    return f"{label} from round {attack['start_round']}" if attack["num_malicious"] else label


def defence_label(config: dict[str, Any]) -> str:
    """A label that differs whenever two defences in one experiment differ."""
    return _component_label(config["defence"])


def _component_label(defence: dict[str, Any]) -> str:
    params = defence["params"]
    if defence["name"] == "composed":
        return f"{_component_label(params['detector'])} + {_component_label(params['aggregator'])}"
    if defence["name"] == "temporal":
        changed = [
            "freeze" if params["protect_baseline"] else "no freeze",
            *(["peer-seeded"] if params.get("seed_from_peers") else []),
            *(f"{key} off" for key in sorted(params) if key.startswith("use_") and not params[key]),
            *([] if params.get("graduated_response", True) else ["hard response"]),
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
        "| Honest flag rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    keys = ("tpr", "fpr", "mean_delay", "roc_auc", "attacker_flag_rate", "honest_flag_rate")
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
