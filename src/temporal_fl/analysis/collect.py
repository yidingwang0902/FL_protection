"""Load saved runs into one tidy table, checking provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from temporal_fl.config import run_identity


def load_run(run_dir: Path) -> dict[str, Any]:
    return {
        "path": run_dir,
        "config": yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")),
        "summary": json.loads((run_dir / "summary.json").read_text(encoding="utf-8")),
        "provenance": json.loads((run_dir / "provenance.json").read_text(encoding="utf-8")),
    }


def validate_run(run: dict[str, Any]) -> None:
    """Check identity and the terminal observation against the complete round log."""
    config, summary = run["config"], run["summary"]
    if not all(isinstance(run[key], dict) for key in ("config", "summary", "provenance")):
        raise ValueError("config, summary and provenance must contain objects")
    if not isinstance(config.get("dataset"), dict) or not config["dataset"].get("name"):
        raise ValueError("saved config is missing the dataset name")
    identity = run_identity(config)
    if run["path"].name != f"seed{config['seed']}-{identity}" or summary["run_id"] != identity:
        raise ValueError("folder, config and summary disagree on run identity")
    git = run["provenance"]["git"]
    if not isinstance(git, dict) or "commit" not in git or "dirty" not in git:
        raise ValueError("incomplete Git provenance")
    records = load_records(run)
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("each metrics line must contain a round object")
    rounds = len(records)
    if not 0 < rounds <= config["federation"]["rounds"] or rounds != summary["rounds_completed"]:
        raise ValueError("round count disagrees with config or summary")
    if any(r["round"] != i or r.get("diverged") and i < rounds for i, r in enumerate(records, 1)):
        raise ValueError("invalid round sequence or premature divergence marker")
    last = records[-1]
    status = "diverged" if last.get("diverged") else "completed"
    if summary["status"] != status or status == "completed" and rounds != config["federation"]["rounds"]:
        raise ValueError("terminal round or status disagrees with summary")
    for field in ("accuracy", "loss"):
        value = None if status == "diverged" else last[f"test_{field}"]
        if summary[f"final_test_{field}"] != value:
            raise ValueError(f"final {field} disagrees with summary")


def load_runs(experiment_dir: Path) -> list[dict[str, Any]]:
    """Read every finished run in an experiment folder. Unfinished runs are ignored."""
    return [load_run(path.parent) for path in sorted(experiment_dir.glob("seed*/summary.json"))]


def load_records(run: dict[str, Any]) -> list[dict[str, Any]]:
    """The per-round records of one run, from its metrics.jsonl."""
    lines = (run["path"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def tidy_row(run: dict[str, Any]) -> dict[str, Any]:
    """One flat row per run: every setting and every summary number, with dotted names."""
    row: dict[str, Any] = {}
    _flatten(run["config"], "", row)
    _flatten(run["summary"], "summary.", row)
    row["git.commit"] = run["provenance"]["git"]["commit"]
    row["git.dirty"] = run["provenance"]["git"]["dirty"]
    return row


def _flatten(data: Any, prefix: str, row: dict[str, Any]) -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            _flatten(value, f"{prefix}{key}.", row)
    else:
        row[prefix.rstrip(".")] = json.dumps(data) if isinstance(data, list) else data


def provenance_problems(runs: list[dict[str, Any]]) -> list[str]:
    """Reasons these runs are not yet fit to report as final results."""
    problems = []
    if any(not r["provenance"]["git"]["commit"] or r["provenance"]["git"]["dirty"] is None for r in runs):
        problems.append("one or more runs have unknown Git provenance")
    commits = {run["provenance"]["git"]["commit"] for run in runs}
    if len(commits) > 1:
        problems.append(f"runs come from {len(commits)} different commits")
    dirty = sum(1 for run in runs if run["provenance"]["git"]["dirty"])
    if dirty:
        problems.append(f"{dirty} of {len(runs)} runs came from uncommitted code")
    fingerprints: dict[str, set[str]] = {}
    for run in runs:
        metadata = run["provenance"].get("dataset")
        name = run["config"]["dataset"]["name"]
        fingerprints.setdefault(name, set()).add(json.dumps(metadata, sort_keys=True))
    for name, values in fingerprints.items():
        if len(values) > 1:
            problems.append(f"{name} has inconsistent dataset fingerprints or preprocessing")
    return problems
