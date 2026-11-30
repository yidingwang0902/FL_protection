"""Find missing, failed, duplicate or inconsistent runs.

Compares an experiment file with its results folder:
- missing: a variant and seed in the file with no finished run;
- failed: a run folder with no summary.json (stopped, crashed or still running);
- diverged: a finished run whose model diverged;
- unexpected: a finished run whose settings are not in the file any more;
- mismatched: a run whose saved config does not hash to its folder name;
- inconsistent: runs from more than one commit, or from uncommitted code.
Exits with status 1 if anything other than divergence is found.
"""

from __future__ import annotations

import argparse
import sys

import yaml

from temporal_fl.analysis.collect import load_run, provenance_problems, validate_run
from temporal_fl.config import load_variants, run_identity, run_settings
from temporal_fl.paths import results_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file in configs/experiments/")
    args = parser.parse_args()

    variants = load_variants(args.config)
    name = variants[0].name
    experiment_dir = results_dir() / name
    expected = {}
    for index, config in enumerate(variants):
        for seed in config.seeds:
            expected[f"seed{seed}-{run_identity(run_settings(config, seed))}"] = (index, seed)

    folders = []
    if experiment_dir.is_dir():
        folders = sorted(p for p in experiment_dir.iterdir() if p.is_dir()
                         and (p.name.startswith("seed") or (p / "summary.json").is_file()))
    finished = {p.name for p in folders if (p / "summary.json").is_file()}
    failed = [p.name for p in folders if not (p / "summary.json").is_file()]
    missing = [f"variant {v} seed {s}" for key, (v, s) in expected.items() if key not in finished]
    unexpected = sorted(finished - set(expected))

    mismatched = []
    runs = []
    for folder in folders:
        if folder.name in finished:
            try:
                run = load_run(folder)
                validate_run(run)
                runs.append(run)
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
                mismatched.append(f"{folder.name}: {error}")
    diverged = [run["path"].name for run in runs if run["summary"]["status"] == "diverged"]
    problems = provenance_problems(runs)

    print(f"{name}: {len(expected)} expected, {len(runs)} finished")
    for title, items in (
        ("missing", missing),
        ("failed", failed),
        ("diverged", diverged),
        ("unexpected", unexpected),
        ("mismatched", mismatched),
        ("inconsistent", problems),
    ):
        if items:
            print(f"{title} ({len(items)}):")
            for item in items:
                print(f"  {item}")
    if missing or failed or unexpected or mismatched or problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
