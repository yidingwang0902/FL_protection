"""Regenerate every table from the collected results, one set per data partition."""

from __future__ import annotations

import argparse

from temporal_fl.analysis.collect import load_records, load_runs, provenance_problems
from temporal_fl.analysis.tables import (
    accuracy_table,
    by_partition,
    detection_table,
    fedavg_comparison_table,
    intervention_table,
    paired_accuracy_table,
    stealth_table,
)
from temporal_fl.paths import results_dir
from temporal_fl.metrics.detection import detection_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="experiment name, a folder inside the results folder")
    args = parser.parse_args()

    experiment_dir = results_dir() / args.experiment
    runs = load_runs(experiment_dir)
    if not runs:
        raise SystemExit(f"no finished runs in {experiment_dir}")

    report = [f"# {args.experiment}", "", f"{len(runs)} runs.", ""]
    for run in runs:
        summary = run["summary"]
        if summary["detection"] and "longest_honest_flag_streak_from_round_6" not in summary["detection"]:
            summary["detection"] = detection_summary(load_records(run), summary["malicious_clients"], summary["attack_onset"])
    for problem in provenance_problems(runs):
        report += [f"**Not final:** {problem}.", ""]
    for partition, group in by_partition(runs).items():
        sections = [
            ("Final test accuracy", accuracy_table(group)),
            ("Attacked run versus its matched clean run", paired_accuracy_table(group)),
            ("Attacker-rounds inside the honest range", stealth_table(group)),
            ("Client-level detection", detection_table(group)),
        ]
        report += [f"## Partition: {partition}", ""]
        if fedavg := fedavg_comparison_table(group):
            sections.append(("Paired final accuracy relative to FedAvg", fedavg))
        if interventions := intervention_table(group):
            sections.append(("Paired intervention outcomes", interventions))
        for title, table in sections:
            report += [f"### {title}", "", table, ""]

    text = "\n".join(report)
    (experiment_dir / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
