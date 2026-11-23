"""Build the tidy results table from all saved runs.

Writes `<results>/<experiment>/runs.csv`, one row per finished run, with every setting
and every summary number as a column. Lists are stored as JSON text.
"""

from __future__ import annotations

import argparse

import pandas as pd

from temporal_fl.analysis.collect import load_runs, tidy_row
from temporal_fl.paths import results_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="experiment name, a folder inside the results folder")
    args = parser.parse_args()

    experiment_dir = results_dir() / args.experiment
    runs = load_runs(experiment_dir)
    if not runs:
        raise SystemExit(f"no finished runs in {experiment_dir}")
    table = pd.DataFrame([tidy_row(run) for run in runs])
    table.to_csv(experiment_dir / "runs.csv", index=False)
    print(f"{len(table)} runs, {len(table.columns)} columns: {experiment_dir / 'runs.csv'}")


if __name__ == "__main__":
    main()
