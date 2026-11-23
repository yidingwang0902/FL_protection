"""Regenerate every figure from the collected results.

Writes into `<results>/<experiment>/figures`: accuracy curves for each attack, score
traces for the first available seed of each attack and defence, and when there are runs
for them, the phase diagram (linear ramp against temporal alpha) and the adaptive
attacker frontier.
"""

from __future__ import annotations

import argparse

from temporal_fl.analysis.collect import load_runs
from temporal_fl.analysis.figures import accuracy_curves, save, score_traces
from temporal_fl.analysis.frontier import frontier_figure
from temporal_fl.analysis.phase_diagram import phase_figure
from temporal_fl.analysis.tables import attack_label, by_partition, defence_label
from temporal_fl.paths import results_dir


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")[:80]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="experiment name, a folder inside the results folder")
    args = parser.parse_args()

    experiment_dir = results_dir() / args.experiment
    runs = load_runs(experiment_dir)
    if not runs:
        raise SystemExit(f"no finished runs in {experiment_dir}")

    written = []
    for partition, group in by_partition(runs).items():
        folder = experiment_dir / "figures" / _slug(partition)
        for attack in sorted({attack_label(run["config"]) for run in group}):
            written += save(accuracy_curves(group, attack), folder, f"accuracy_{_slug(attack)}")
        seen = set()
        for run in sorted(group, key=lambda run: run["config"]["seed"]):
            attack, defence = attack_label(run["config"]), defence_label(run["config"])
            key = (attack, defence)
            if not run["summary"]["detection"] or key in seen:
                continue
            seen.add(key)
            name = f"scores_{_slug(attack)}_{_slug(defence)}_{run['summary']['run_id']}"
            written += save(score_traces(run), folder / "scores", name)
        attacks = {run["config"]["attack"]["name"] for run in group}
        defences = {run["config"]["defence"]["name"] for run in group}
        if "linear_ramp" in attacks and "temporal" in defences:
            written += save(phase_figure(group), folder, "phase_diagram")
        if "white_box_adaptive" in attacks:
            written += save(frontier_figure(group), folder, "adaptive_frontier")
    print(f"{len(written)} files written under {experiment_dir / 'figures'}")


if __name__ == "__main__":
    main()
