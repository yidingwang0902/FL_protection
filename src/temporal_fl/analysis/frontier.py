"""Damage-versus-detection frontier for the adaptive attacker.

For each defence, direction and attacker strength, damage is the clean accuracy minus the
attacked accuracy, and detection is the client-level TPR, both averaged over seeds.
Clean accuracy comes from the clean run with the same defence and seed, so each point
compares like with like. A defence is better when its frontier lies lower: an
attacker who stays hidden does little damage.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

import matplotlib.pyplot as plt

from temporal_fl.analysis.tables import clean_twin_key, defence_label


def frontier_points(runs: list[dict[str, Any]]) -> dict[str, list[tuple[float, float, float]]]:
    """Per defence and direction, sorted (strength, mean damage, mean TPR)."""
    clean = {
        clean_twin_key(run["config"]): run["summary"]["final_test_accuracy"]
        for run in runs
        if run["config"]["attack"]["name"] == "none"
    }
    points: dict[tuple[str, float], list[tuple[float, float]]] = defaultdict(list)
    for run in runs:
        attack = run["config"]["attack"]
        if attack["name"] != "white_box_adaptive":
            continue
        defence = defence_label(run["config"])
        reference = clean.get(clean_twin_key(run["config"]))
        accuracy = run["summary"]["final_test_accuracy"]
        detection = run["summary"]["detection"]
        if reference is None or accuracy is None or detection is None:
            continue
        series = f"{defence} / {attack['params']['direction']}"
        points[(series, attack["params"]["strength"])].append(
            (reference - accuracy, detection["tpr"])
        )
    frontier: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for (series, strength), values in sorted(points.items()):
        frontier[series].append(
            (strength, mean(v[0] for v in values), mean(v[1] for v in values))
        )
    return dict(frontier)


def frontier_figure(runs: list[dict[str, Any]]) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(5, 4))
    for series, points in sorted(frontier_points(runs).items()):
        axis.plot([p[2] for p in points], [p[1] for p in points], marker="o", label=series)
        for strength, damage, tpr in points:
            axis.annotate(f"{strength:g}", (tpr, damage), fontsize=6)
    axis.set(xlabel="Attacker TPR", ylabel="Accuracy lost", title="Adaptive attacker frontier")
    axis.legend(fontsize=6)
    return figure
