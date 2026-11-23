"""Select detector thresholds from completed clean calibration runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import yaml

from temporal_fl.analysis.collect import load_records, load_runs, provenance_problems
from temporal_fl.config import load_variants, run_identity, run_settings
from temporal_fl.paths import results_dir


def calibration_report(path: Path, target: float, first_round: int) -> dict:
    variants = load_variants(path)
    if not variants:
        raise ValueError("calibration needs at least one configured detector")
    if not 0 <= target <= 1 or not 1 <= first_round <= variants[0].federation.rounds:
        raise ValueError("select a target in [0, 1] and a scored round within the run")
    expected = {}
    method_params = {}
    context = None
    seeds = set(variants[0].seeds)
    for config in variants:
        if config.attack.num_malicious or config.benign_shift or config.attack_pause:
            raise ValueError("calibration uses ordinary training without attacks or interventions")
        if set(config.seeds) != seeds:
            raise ValueError("every threshold must use the same calibration seeds")
        params = {key: value for key, value in config.defence.params.items() if key != "threshold"}
        name = config.defence.name
        if "threshold" not in config.defence.params or method_params.setdefault(name, params) != params:
            raise ValueError(f"{name} must have a threshold and vary only that parameter")
        for seed in config.seeds:
            settings = run_settings(config, seed)
            comparable = {key: value for key, value in settings.items() if key not in ("seed", "defence")}
            if context is None:
                context = comparable
            if comparable != context:
                raise ValueError("every calibration case must share data, training and evaluation settings")
            run_id = run_identity(settings)
            if run_id in expected:
                raise ValueError(f"duplicate calibration case for seed {seed}, {name}")
            expected[run_id] = settings

    folder = results_dir() / variants[0].name
    runs = load_runs(folder)
    saved = {}
    for run in runs:
        key = run["summary"]["run_id"]
        if key not in expected:
            continue
        if key in saved or run["config"] != expected[key]:
            raise ValueError(f"duplicate or mismatched calibration result in {run['path']}")
        saved[key] = run
    if missing := expected.keys() - saved.keys():
        raise ValueError(f"{len(missing)} calibration cases missing in {folder}")

    rates = defaultdict(dict)
    for run in saved.values():
        summary = run["summary"]
        if summary["status"] != "completed" or summary["rounds_completed"] != variants[0].federation.rounds:
            raise ValueError(f"incomplete calibration result in {run['path']}")
        config = run["config"]
        scored = [record for record in load_records(run) if record["round"] >= first_round]
        if [record["round"] for record in scored] != list(range(first_round, summary["rounds_completed"] + 1)):
            raise ValueError(f"calibration log is incomplete in {run['path']}")
        clients = config["federation"]["num_clients"]
        if any(len(record.get("flagged", [])) != clients for record in scored):
            raise ValueError(f"missing client flags in {run['path']}")
        defence = config["defence"]
        key = defence["name"], defence["params"]["threshold"]
        rates[key][config["seed"]] = sum(sum(record["flagged"]) for record in scored) / (clients * len(scored))

    choices = defaultdict(list)
    for (method, threshold), by_seed in sorted(rates.items()):
        choices[method].append({"threshold": threshold, "by_seed": by_seed, "mean_rate": mean(by_seed.values())})
    selected = {
        name: min(group, key=lambda row: (abs(row["mean_rate"]-target), row["mean_rate"] > target, -row["threshold"]))
        for name, group in choices.items()
    }
    defences = [
        {"name": name, "params": {**method_params[name], "threshold": row["threshold"]}}
        for name, row in selected.items()
    ]
    return {
        "experiment": variants[0].name, "clean_seeds": sorted(seeds), "from_round": first_round,
        "target_rate": target, "settings": context, "candidates": dict(choices), "selected": selected,
        "selected_defences": defences,
        "provenance_warnings": provenance_problems(list(saved.values())),
    }


def held_out_count_config(report: dict, seeds: list[int]) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) & set(report["clean_seeds"]):
        raise ValueError("the count study needs distinct seeds disjoint from calibration")
    settings = report["settings"]
    federation = settings["federation"]
    if federation["num_clients"] <= 6 or federation["rounds"] < 26:
        raise ValueError("the count study needs more than six clients and at least 26 rounds")
    attacks = [settings["attack"]] + [
        {"name": "ipm", "num_malicious": count, "start_round": 7, "params": {"epsilon": 0.26}}
        for count in (1, 2, 6)
    ]
    return {
        **settings, "name": f"{report['experiment']}_held_out_count", "seeds": seeds,
        "grid": {"attack": attacks, "defence": [{"name": "fedavg", "params": {}}, *report["selected_defences"]]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--target", type=float, default=0.05)
    parser.add_argument("--from-round", type=int, default=6)
    parser.add_argument("--count-study", type=Path, help="write an optional held-out IPM count configuration")
    parser.add_argument("--held-out-seeds", type=int, nargs="+", help="seeds for --count-study")
    args = parser.parse_args()
    if bool(args.count_study) != bool(args.held_out_seeds):
        parser.error("give --count-study and --held-out-seeds together")
    try:
        report = calibration_report(args.config, args.target, args.from_round)
        if args.count_study:
            config = held_out_count_config(report, args.held_out_seeds)
            with args.count_study.open("x", encoding="utf-8") as handle:
                yaml.safe_dump(config, handle, sort_keys=False)
    except ValueError as error:
        parser.error(str(error))
    except OSError as error:
        parser.error(str(error))
    destination = results_dir() / report["experiment"] / "calibration.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    for warning in report["provenance_warnings"]:
        print(f"Diagnostic calibration: {warning}")
    for method, row in report["selected"].items():
        print(f"{method}: threshold {row['threshold']:g}, clean false flags {row['mean_rate']:.2%}")
    print(destination)


if __name__ == "__main__":
    main()
