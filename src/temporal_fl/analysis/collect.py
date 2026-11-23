"""Load saved runs into one tidy table, checking provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_runs(experiment_dir: Path) -> list[dict[str, Any]]:
    """Read every finished run in an experiment folder. Unfinished runs are ignored."""
    runs = []
    for summary_path in sorted(experiment_dir.glob("*/summary.json")):
        run_dir = summary_path.parent
        runs.append(
            {
                "path": run_dir,
                "config": yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")),
                "summary": json.loads(summary_path.read_text(encoding="utf-8")),
                "provenance": json.loads(
                    (run_dir / "provenance.json").read_text(encoding="utf-8")
                ),
            }
        )
    return runs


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
    commits = {run["provenance"]["git"]["commit"] for run in runs}
    if len(commits) > 1:
        problems.append(f"runs come from {len(commits)} different commits")
    dirty = sum(1 for run in runs if run["provenance"]["git"]["dirty"])
    if dirty:
        problems.append(f"{dirty} of {len(runs)} runs came from uncommitted code")
    return problems
