"""Select detector thresholds from completed clean calibration runs."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

import yaml

from temporal_fl.analysis.collect import load_records, load_runs, provenance_problems, validate_run
from temporal_fl.config import load_variants, run_identity, run_settings
from temporal_fl.paths import CONFIG_DIR, results_dir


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
        validate_run(run)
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
        flags = sum(sum(record["flagged"]) for record in scored)
        rates[key][config["seed"]] = Fraction(flags, clients * len(scored))

    choices = defaultdict(list)
    exact_means = {}
    for (method, threshold), by_seed in sorted(rates.items()):
        rate = mean(by_seed.values())
        exact_means[method, threshold] = rate
        choices[method].append({"threshold": threshold, "by_seed": {s: float(v) for s, v in by_seed.items()},
                                "mean_rate": float(rate)})
    target_fraction = Fraction(str(target))

    def preference(method, row):
        rate = exact_means[method, row["threshold"]]
        return abs(rate - target_fraction), rate > target_fraction, -row["threshold"]

    selected = {
        name: min(group, key=lambda row: preference(name, row))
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
        "calibration_runs": {
            key: {"folder": run["path"].name, "git": run["provenance"]["git"],
                  "dataset": run["provenance"].get("dataset")}
            for key, run in sorted(saved.items())
        },
        "brackets_target": {
            method: min(r["mean_rate"] for r in group) <= target <= max(r["mean_rate"] for r in group)
            for method, group in choices.items()
        },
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


def write_confirmation_studies(directory: Path, report: dict, seeds: list[int]) -> None:
    """Publish a matched primary study and two independently runnable temporal ablations."""
    count = held_out_count_config(report, seeds)
    missed = [name for name, bracket in report["brackets_target"].items() if not bracket]
    if missed:
        raise ValueError(f"extend the clean threshold sweep before confirmation for {', '.join(missed)}")
    settings = {**report["settings"], "seeds": seeds}
    bank = yaml.safe_load((CONFIG_DIR / "scenarios/recorded_attacks.yaml").read_text(encoding="utf-8"))
    if settings["federation"]["num_clients"] != bank["reference_clients"]:
        raise ValueError("the recorded confirmation scenarios require their reference client count")
    protected = next((d for d in report["selected_defences"] if d["name"] == "temporal"), None)
    if protected is None or not protected["params"].get("protect_baseline") or protected["params"].get("seed_from_peers"):
        raise ValueError("confirmation requires a calibrated protected temporal reference")
    pause_off = {"name": "temporal", "params": {**protected["params"], "protect_baseline": False}}
    peer = {"name": "temporal", "params": {**protected["params"], "seed_from_peers": True}}
    rules = [protected, pause_off, peer]
    attacks = count["grid"]["attack"]
    for draw in bank["scenarios"]:
        if draw["attack"] not in attacks:
            attacks.append(draw["attack"])
    count["grid"]["defence"].append(peer)
    configs = {
        "primary": count,
        "honest_shift": {**settings, "grid": {"defence": rules, "benign_shift": [
            None, {"round": 12, "clients": [0, 1], "fraction": 0.5}]}},
        "recovery": {**settings, "attack": {"name": "linear_ramp", "num_malicious": 4,
            "start_round": 6, "params": {"ramp": 0.5, "honest_weight": 0.5}},
            "grid": {"defence": rules, "attack_pause": [None, {"start_round": 13, "end_round": 23}]}},
    }
    if directory.exists():
        raise FileExistsError(f"choose a fresh confirmation directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp) / "studies"
        staged.mkdir()
        for label, config in configs.items():
            config["name"] = f"{report['experiment']}_confirm_{label}"
            path = staged / f"{label}.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            load_variants(path)
        (staged / "calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--target", type=float, default=0.05)
    parser.add_argument("--from-round", type=int, default=6)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--count-study", type=Path, help="write an optional held-out IPM count configuration")
    output.add_argument("--study-dir", type=Path, help="generate matched replication, honest shift and recovery grids")
    parser.add_argument("--held-out-seeds", type=int, nargs="+", help="evaluation seeds disjoint from calibration")
    args = parser.parse_args()
    if bool(args.count_study or args.study_dir) != bool(args.held_out_seeds):
        parser.error("provide an output and --held-out-seeds together")
    try:
        report = calibration_report(args.config, args.target, args.from_round)
        destination = results_dir() / report["experiment"] / "calibration.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
        if args.study_dir:
            write_confirmation_studies(args.study_dir, report, args.held_out_seeds)
        if args.count_study:
            config = held_out_count_config(report, args.held_out_seeds)
            with args.count_study.open("x", encoding="utf-8") as handle:
                yaml.safe_dump(config, handle, sort_keys=False)
    except ValueError as error:
        parser.error(str(error))
    except OSError as error:
        parser.error(str(error))
    for warning in report["provenance_warnings"]:
        print(f"Diagnostic calibration: {warning}")
    for method, row in report["selected"].items():
        print(f"{method}: threshold {row['threshold']:g}, clean false flags {row['mean_rate']:.2%}")
    print(destination)


if __name__ == "__main__":
    main()
