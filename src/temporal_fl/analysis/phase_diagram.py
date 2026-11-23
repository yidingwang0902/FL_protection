"""Ramp rate against baseline rate: where baseline protection is needed.

For each `linear_ramp` rate and each temporal `alpha`, the cell is the client-level
TPR averaged over seeds, drawn once with the baseline freeze and once without. Where
the unprotected TPR falls and the protected one does not, the baseline is absorbing
the attacker and protection is what catches it.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def phase_cells(
    runs: list[dict[str, Any]], protected: bool
) -> tuple[list[float], list[float], np.ndarray]:
    """Sorted ramp rates, sorted alphas, and the mean TPR grid (rates by alphas)."""
    cells: dict[tuple[float, float], list[float]] = defaultdict(list)
    for run in runs:
        attack, defence = run["config"]["attack"], run["config"]["defence"]
        detection = run["summary"]["detection"]
        if attack["name"] != "linear_ramp" or defence["name"] != "temporal" or detection is None:
            continue
        if defence["params"]["protect_baseline"] != protected:
            continue
        cells[(attack["params"]["ramp"], defence["params"]["alpha"])].append(detection["tpr"])
    rates = sorted({rate for rate, _ in cells})
    alphas = sorted({alpha for _, alpha in cells})
    grid = np.full((len(rates), len(alphas)), np.nan)
    for (rate, alpha), values in cells.items():
        grid[rates.index(rate), alphas.index(alpha)] = mean(values)
    return rates, alphas, grid


def phase_figure(runs: list[dict[str, Any]]) -> plt.Figure:
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for axis, protected in zip(axes, (False, True)):
        rates, alphas, grid = phase_cells(runs, protected)
        image = axis.imshow(grid, origin="lower", vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        axis.set_yticks(range(len(rates)), [f"{r:g}" for r in rates])
        axis.set(xlabel="Baseline alpha", title="freeze" if protected else "no freeze")
    axes[0].set_ylabel("Ramp rate")
    figure.colorbar(image, ax=axes, label="TPR")
    return figure
