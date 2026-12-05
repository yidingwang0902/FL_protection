"""Reproduce paper measurements from the standard four files saved by each run."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from temporal_fl.analysis.collect import load_records, load_run, provenance_problems, validate_run
from temporal_fl.analysis.figures import save
from temporal_fl.analysis.participation import client_histories
from temporal_fl.config import load_variants, run_identity, run_settings
from temporal_fl.paths import CONFIG_DIR, results_dir


FASHION = CONFIG_DIR / "replication/fashion_mnist"
CIFAR = CONFIG_DIR / "replication/cifar10"
STUDIES = ("pilot", "iid-pause", "uneven-pause", "cifar-pause", "heldout", "benchmark")


def cases(study):
    if study == "pilot":
        grid = load_variants(CONFIG_DIR / "experiments/e3_heterogeneity.yaml")
        return [run_settings(grid[i], 62581) for i in (0, 12)]
    if study in ("iid-pause", "cifar-pause"):
        path = FASHION / "iid_reference_pause_off.yaml" if study == "iid-pause" else CIFAR / "reference_pause_off.yaml"
        pairs = []
        for variant in load_variants(path):
            for seed in variant.seeds:
                off = run_settings(variant, seed)
                on = deepcopy(off)
                on["defence"]["params"]["protect_baseline"] = True
                on["name"] = "e3_iid_control" if study == "iid-pause" else {
                    0.5: "cifar10_clean_lr001", 0.1: "cifar10_clean_lr001_uneven"
                }[on["federation"]["partition"]["params"]["alpha"]]
                pairs.extend((on, off))
        return pairs
    if study == "uneven-pause":
        grid = load_variants(CONFIG_DIR / "experiments/e4_ablation.yaml")
        protected = grid[0].defence.params
        adapting = {**protected, "protect_baseline": False}
        variants = [v for v in grid if v.defence.params in (protected, adapting)]
    else:
        stems = ("heldout_primary", "heldout_threshold12", "heldout_norm") if study == "heldout" else (
            "sign_flip_repeat", "core", "extended")
        variants = [v for stem in stems for v in load_variants(FASHION / f"{stem}.yaml")]
    return [run_settings(v, seed) for v in variants for seed in v.seeds]


def method_label(study, defence):
    name, params = defence["name"], defence["params"]
    if name == "temporal":
        if study.endswith("-pause"):
            return "pause_on" if params["protect_baseline"] else "pause_off"
        if study == "benchmark":
            return "temporal_protected" if params["protect_baseline"] else "temporal_alternate"
        return f"temporal_{params['threshold']:g}"
    if name == "per_client_cusum":
        return f"{params['statistic']}_cusum_{params['threshold']:g}"
    return name


def row_for_run(study, run, histories):
    cfg, s = run["config"], run["summary"]
    clients = cfg["federation"]["num_clients"]
    affected = set(s["malicious_clients"])
    onset = s["attack_onset"]
    expected_onset = cfg["attack"]["start_round"] if affected else None
    if (len(affected) != len(s["malicious_clients"]) or len(affected) != cfg["attack"]["num_malicious"]
            or not affected <= set(range(clients)) or onset != expected_onset):
        raise ValueError(f"Invalid client labels or onset in {run['path']}")
    partition = cfg["federation"]["partition"]
    alpha = partition["params"].get("alpha")
    row = dict(seed=cfg["seed"], partition=partition["name"], alpha=alpha,
               condition=cfg["attack"]["name"], method=method_label(study, cfg["defence"]),
               run_id=s["run_id"], status=s["status"], rounds=s["rounds_completed"],
               final_accuracy=s["final_test_accuracy"], revision=run["provenance"]["git"]["commit"])
    records = [r for r in load_records(run) if not r.get("diverged")]
    evaluations = {r["round"]: r["test_accuracy"] for r in records if r.get("test_accuracy") is not None}
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in evaluations.values()):
        raise ValueError(f"Invalid test accuracy in {run['path']}")
    if study != "benchmark" and cfg["defence"]["name"] != "fedavg":
        clients_data = list(client_histories(records, clients))
        for h in clients_data:
            histories.append({**{k: row[k] for k in ("seed", "partition", "alpha", "condition", "method", "run_id")},
                              "affected": h["client"] in affected, **h})
        honest = [h for h in clients_data if h["client"] not in affected]
        row.update(honest_updates=sum(h["scored_rounds"] for h in honest),
                   honest_zero_updates=sum(h["zero_rounds"] for h in honest),
                   honest_ever_excluded=sum(h["zero_rounds"] > 0 for h in honest),
                   honest_continuously_excluded_to_end=sum(h["zero_from_first_to_end"] for h in honest),
                   longest_honest_zero_streak=max((h["longest_zero_streak"] for h in honest), default=0))
        if onset is not None:
            early = [r for r in records if onset <= r["round"] < onset + 20]
            first = [h["first_flag"] for h in clients_data if h["client"] in affected and h["first_flag"] is not None]
            row.update(affected_histories=len(affected), affected_first_before_onset=sum(t < onset for t in first),
                       affected_first_early=sum(onset <= t < onset + 20 for t in first),
                       affected_first_during_attack=sum(t >= onset for t in first),
                       early_honest_updates=len(honest) * len(early),
                       early_honest_flags=sum(r["flagged"][h["client"]] for r in early for h in honest))
    return row, evaluations


def paired_inputs(run):
    settings = {k: v for k, v in run["config"].items() if k not in ("name", "defence")}
    return settings, set(run["summary"]["malicious_clients"])


def by_group(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def summary_rows(rows):
    keys = ("partition", "alpha", "condition", "method")
    for key, group in by_group(rows, keys).items():
        complete = [r for r in group if r["status"] == "completed"]
        endpoint = [r["final_accuracy"] for r in complete]
        out = dict(zip(keys, key))
        shared = [r["shared_accuracy"] for r in group]
        out.update(planned=len(group), completed=len(complete), diverged=len(group)-len(complete),
                   mean_final_accuracy_pct=100 * mean(endpoint) if endpoint else None,
                   mean_shared_accuracy_pct=100 * mean(shared) if None not in shared else None)
        # Endpoint detection totals are comparable only when every planned seed reached the end.
        if len(complete) == len(group) and "honest_updates" in group[0]:
            for field in ("honest_updates", "honest_zero_updates", "honest_ever_excluded",
                          "honest_continuously_excluded_to_end", "affected_histories", "affected_first_early",
                          "affected_first_before_onset", "affected_first_during_attack", "early_honest_flags",
                          "early_honest_updates"):
                if field in group[0]:
                    out[field] = sum(r[field] for r in group)
            out["honest_zero_pct"] = 100 * out["honest_zero_updates"] / out["honest_updates"]
        yield out


def pilot_figure(run):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    records = [r for r in load_records(run) if not r.get("diverged")]
    clients = [i for i in range(run["config"]["federation"]["num_clients"])
               if any(r["trust"][i] == 0 for r in records)]
    clients.sort(key=lambda i: next(r["round"] for r in records if r["trust"][i] == 0))
    figure, ax = plt.subplots(figsize=(7, max(2.1, 1.2 + .23 * len(clients))), layout="constrained")
    if clients:
        bands = [[0 if r["trust"][i] == 1 else 2 if r["trust"][i] == 0 else 1 for r in records] for i in clients]
        colors = ["#dce7eb", "#187283", "#913f3c"]
        ax.imshow(bands, aspect="auto", interpolation="nearest", cmap=ListedColormap(colors),
                  norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3), extent=(.5, len(records)+.5, len(clients)-.5, -.5))
        ax.set_yticks(range(len(clients)), labels=[f"Client {c}" for c in clients])
        ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, ("Full", "Partial", "Zero"))],
                  loc="upper center", bbox_to_anchor=(.5, -.32), ncol=3, frameon=False)
    else:
        message = "No observed zero-weight updates" if records else "No finite rounds recorded"
        ax.text(.5, .5, message, ha="center", transform=ax.transAxes)
        ax.set_yticks([])
        ax.set_xlim(.5, max(1, len(records)) + .5)
    ax.set_xlabel("Training round")
    return figure


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def report(study, root, output):
    runs, rows, clients, comparisons = [], [], [], defaultdict(list)
    for cfg in cases(study):
        path = root / cfg["name"] / f"seed{cfg['seed']}-{run_identity(cfg)}"
        run = load_run(path)
        validate_run(run)
        if run["config"] != cfg or not run["provenance"].get("dataset"):
            raise ValueError(f"Settings mismatch or missing dataset fingerprint in {path}")
        row, evaluations = row_for_run(study, run, clients)
        key = (row["seed"], row["partition"], row["alpha"], row["condition"])
        comparisons[key].append((run, row, evaluations))
        runs.append(run)
        rows.append(row)
    issues = provenance_problems(runs)
    # The original two pilot exports have data fingerprints but no saved Git revision.
    if study == "pilot" and all(r["provenance"]["git"] == {"commit": None, "dirty": None} for r in runs):
        print("Pilot source revision unrecorded; treat this pair as illustrative.", file=sys.stderr)
        issues = [s for s in issues if s != "one or more runs have unknown Git provenance"]
    if issues:
        raise ValueError(", ".join(issues))
    for group in comparisons.values():
        reference = group[0][0]
        if any(paired_inputs(run) != paired_inputs(reference) for run, _, _ in group):
            raise ValueError(f"Unmatched settings or client identities at {reference['path']}")
        if len({r["method"] for _, r, _ in group}) != len(group):
            raise ValueError("Multiple cases with the same method label in one comparison")
        shared = set.intersection(*(set(ev) for _, _, ev in group))
        last = max(shared, default=None)
        for _, row, ev in group:
            row.update(shared_evaluation_round=last, shared_accuracy=ev.get(last))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        csv_file(stage / "runs.csv", rows)
        csv_file(stage / "summary.csv", list(summary_rows(rows)))
        if clients:
            csv_file(stage / "clients.csv", clients)
        if study == "pilot":
            detector = next(r for r in runs if r["config"]["defence"]["name"] == "temporal")
            save(pilot_figure(detector), stage, "client_weights")
        for file in stage.iterdir():
            file.replace(output / file.name)
    print(f"{study}: {len(rows)} terminal runs, {sum(r['status'] == 'completed' for r in rows)} completed. {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--results", type=Path, default=results_dir(), help="root containing the experiment directories")
    parser.add_argument("--output", type=Path, help="report parent directory (default: RESULTS_DIR/paper_reports)")
    args = parser.parse_args()
    try:
        report(args.study, args.results, (args.output or args.results / "paper_reports") / args.study)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{args.study}: {error}\n")
