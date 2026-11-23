"""Generate result figures from collected runs.

Every figure is drawn from saved runs and written as PDF and PNG. Labels come from
`tables.attack_label` and `tables.defence_label`, so figures and tables agree.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from temporal_fl.analysis.collect import load_records  # noqa: E402
from temporal_fl.analysis.tables import attack_label, defence_label  # noqa: E402


def save(figure: plt.Figure, folder: Path, name: str) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}.{suffix}" for suffix in ("pdf", "png")]
    for path in paths:
        figure.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(figure)
    return paths


def accuracy_curves(runs: list[dict[str, Any]], attack: str) -> plt.Figure:
    """Test accuracy by round for every defence against one attack, averaged over seeds."""
    curves: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        if attack_label(run["config"]) != attack:
            continue
        by_round = curves[defence_label(run["config"])]
        for record in load_records(run):
            if "test_accuracy" in record:
                by_round[record["round"]].append(record["test_accuracy"])
    figure, axis = plt.subplots(figsize=(6, 4))
    for defence, by_round in sorted(curves.items()):
        rounds = sorted(by_round)
        axis.plot(rounds, [mean(by_round[r]) for r in rounds], label=defence)
    axis.set(xlabel="Round", ylabel="Test accuracy", title=attack)
    axis.legend(fontsize=6)
    return figure


def score_traces(run: dict[str, Any]) -> plt.Figure:
    """Each client's detector score by round, attackers in red, for one run."""
    malicious = set(run["summary"]["malicious_clients"])
    records = [record for record in load_records(run) if "scores" in record]
    figure, axis = plt.subplots(figsize=(6, 4))
    if records:
        rounds = [record["round"] for record in records]
        for client in range(len(records[0]["scores"])):
            colour = "tab:red" if client in malicious else "tab:grey"
            values = [record["scores"][client] for record in records]
            axis.plot(rounds, values, color=colour, linewidth=0.8, alpha=0.8)
    onset = run["summary"]["attack_onset"]
    if onset is not None:
        axis.axvline(onset, color="black", linestyle="--", linewidth=0.8)
    axis.set(xlabel="Round", ylabel="Score", title=defence_label(run["config"]))
    axis.set_yscale("symlog")
    return figure
