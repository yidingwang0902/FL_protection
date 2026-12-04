"""Validate the six clean CIFAR-10 reference-pause pairs, list missing cases or export."""

import argparse
import csv
import math
import sys
import tarfile
from copy import deepcopy
from pathlib import Path

from temporal_fl.analysis.collect import load_records, load_run, provenance_problems, validate_run
from temporal_fl.config import load_variants, run_identity, run_settings
from temporal_fl.paths import results_dir


def read_case(root, config):
    path = root / config["name"] / f"seed{config['seed']}-{run_identity(config)}"
    if not (path / "summary.json").is_file():
        return None
    run = load_run(path)
    validate_run(run)
    if run["config"] != config or run["summary"]["malicious_clients"] != []:
        raise ValueError(f"Unexpected settings or client labels in {path}")
    return run


def clean_rows(run):
    rows = {}
    for record in load_records(run):
        if record.get("diverged"):
            break
        if record["round"] > 5:
            weights = record["trust"]
            if len(weights) != 20 or not all(0 <= w <= 1 for w in weights):
                raise ValueError(f"Invalid trust weights in {run['path']} at round {record['round']}")
            rows[record["round"]] = weights
    return rows


def pair_row(alpha, seed, control, partner):
    on, off = (clean_rows(run) for run in (control, partner))
    common = sorted(on.keys() & off.keys())
    evaluations = [{r["round"]: r["test_accuracy"] for r in load_records(run)
                    if not r.get("diverged") and r.get("test_accuracy") is not None
                    and math.isfinite(r["test_accuracy"])}
                   for run in (control, partner)]
    last = max(evaluations[0].keys() & evaluations[1].keys(), default=None)
    row = {"alpha": alpha, "seed": seed, "last_shared_evaluation": last,
           "shared_honest_updates": 20 * len(common)}
    for label, run, weights, accuracy in zip(("on", "off"), (control, partner), (on, off), evaluations):
        row[f"{label}_id"] = run["summary"]["run_id"]
        row[f"{label}_status"] = run["summary"]["status"]
        row[f"{label}_rounds"] = run["summary"]["rounds_completed"]
        row[f"{label}_accuracy_at_shared_evaluation"] = accuracy.get(last)
        row[f"{label}_excluded_on_shared_rounds"] = sum(weights[t].count(0) for t in common)
        longest = 0
        for client in range(20):
            streak = 0
            for t in common:
                streak = streak + 1 if weights[t][client] == 0 else 0
                longest = max(longest, streak)
        row[f"{label}_longest_zero_streak_on_shared_rounds"] = longest
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("missing", "status", "score", "export"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=results_dir())
    parser.add_argument("--output", type=Path, help="new tar.gz file for export")
    args = parser.parse_args()
    if args.action == "export" and not args.output:
        parser.error("export requires --output")
    missing, runs, paired, expected = [], [], [], []
    for variant in load_variants(args.config):
        for seed in variant.seeds:
            config = run_settings(variant, seed)
            defence = config["defence"]
            if defence["name"] != "temporal" or defence["params"].get("protect_baseline") is not False:
                parser.error("use the clean CIFAR-10 reference_pause_off grid")
            alpha = config["federation"]["partition"]["params"]["alpha"]
            protected = deepcopy(config)
            protected["name"] = {0.5: "cifar10_clean_lr001", 0.1: "cifar10_clean_lr001_uneven"}[alpha]
            protected["defence"]["params"]["protect_baseline"] = True
            control = read_case(args.results, protected)
            if not control or control["summary"]["status"] != "completed":
                raise ValueError(f"Completed pause-on control missing for alpha={alpha}, seed={seed}")
            expected.append((alpha, seed))
            runs.append(control)
            partner = read_case(args.results, config)
            if partner:
                runs.append(partner)
                if args.action == "score":
                    paired.append(pair_row(alpha, seed, control, partner))
            else:
                missing.append(len(expected) - 1)
            if args.action == "status":
                outcome = partner["summary"]["status"] if partner else "no saved outcome"
                print(f"alpha={alpha} seed={seed}: {protected['name']}/{control['path'].name} | pause off: {outcome}")
    design = {(alpha, seed) for alpha in (0.5, 0.1) for seed in (47734, 49568, 62581)}
    if len(expected) != 6 or set(expected) != design:
        raise ValueError("Expected three paired seeds in each of two partitions")
    issues = provenance_problems(runs)
    if any(not r["provenance"].get("dataset") for r in runs):
        issues.append("missing CIFAR-10 fingerprint")
    if issues:
        raise ValueError(", ".join(issues))
    if args.action == "missing":
        print(",".join(map(str, missing)))
    elif args.action in ("score", "export") and missing:
        parser.exit(1, f"Still waiting for {len(missing)} pause-off outcomes.\n")
    elif args.action == "score":
        writer = csv.DictWriter(sys.stdout, fieldnames=paired[0])
        writer.writeheader()
        writer.writerows(paired)
    elif args.action == "export":
        with tarfile.open(args.output, "x:gz") as archive:
            for run in runs:
                for file in ("summary.json", "metrics.jsonl", "config.yaml", "provenance.json"):
                    path = run["path"] / file
                    archive.add(path, arcname=path.relative_to(args.results))
        print(args.output)


if __name__ == "__main__":
    main()
