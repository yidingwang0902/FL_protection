"""Execute one run from a config and seed, saving everything needed to trace its results.

A run folder holds config.yaml, provenance.json, metrics.jsonl (one line per round)
and summary.json. The summary is written last, so its presence marks a finished run.
An unfinished folder is restarted. A finished one is never overwritten.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from temporal_fl.analysis.collect import load_run, validate_run
from temporal_fl.config import load_variants, run_identity, run_settings
from temporal_fl.federation.server import run_rounds
from temporal_fl.federation.updates import flatten_parameters, require_parameters_only
from temporal_fl.metrics.cost import cost_summary
from temporal_fl.metrics.detection import detection_summary
from temporal_fl.metrics.stealth import stealth_summary
from temporal_fl.paths import data_dir, results_dir
from temporal_fl.provenance import collect_provenance, git_state
from temporal_fl.registry import ATTACKS, DATASETS, DEFENCES, MODELS, PARTITIONS
from temporal_fl.seeding import derive_seed, seed_everything


class FinishedRunError(RuntimeError):
    """A finished run exists for these settings but cannot be shown to match this code."""


def run_experiment(config_path: str | Path, seed: int, variant: int = 0) -> Path:
    """Run one variant of a config with one seed, and return the run folder."""
    config = load_variants(config_path)[variant]
    settings = run_settings(config, seed)
    run_id = run_identity(settings)
    run_dir = results_dir() / config.name / f"seed{seed}-{run_id}"
    if _already_finished(run_dir):
        print(f"Already finished, skipping: {run_dir}")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(seed, config.runtime.deterministic)
    device = resolve_device(config.runtime.device)
    provenance = collect_provenance(device)
    _write_json(run_dir / "provenance.json", provenance)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(settings, handle, sort_keys=False)

    started = time.perf_counter()
    data = DATASETS.build(config.dataset.name, config.dataset.params, data_dir()).to(device)
    if data.metadata:
        provenance["dataset"] = data.metadata
        _write_json(run_dir / "provenance.json", provenance)

    federation = config.federation
    partition_rng = np.random.default_rng(derive_seed(seed, "partition"))
    groups = data.train_groups.cpu().numpy() if data.train_groups is not None else None
    shards = PARTITIONS.build(
        federation.partition.name,
        federation.partition.params,
        data.train_y.cpu().numpy(),
        federation.num_clients,
        partition_rng,
        groups,
    )
    shards = [torch.as_tensor(shard, device=device) for shard in shards]

    torch.manual_seed(derive_seed(seed, "model"))
    model = MODELS.build(
        config.model.name, config.model.params, data.input_shape, data.num_classes
    ).to(device)
    require_parameters_only(model)

    malicious_rng = np.random.default_rng(derive_seed(seed, "malicious"))
    malicious = sorted(
        int(client)
        for client in malicious_rng.permutation(federation.num_clients)[
            : config.attack.num_malicious
        ]
    )

    attack = ATTACKS.build(config.attack.name, config.attack.params)
    defence = DEFENCES.build(config.defence.name, config.defence.params)

    records: list[dict[str, Any]] = []
    evaluated: dict[str, Any] = {}
    with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as metrics:
        rounds = run_rounds(config, seed, data, shards, model, attack, defence, malicious)
        for record in rounds:
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            records.append(record)
            if "test_accuracy" in record:
                evaluated = record

    onset = config.attack.start_round if malicious else None
    diverged = records[-1].get("diverged", False)
    _write_json(
        run_dir / "summary.json",
        {
            "run_id": run_id,
            "status": "diverged" if diverged else "completed",
            "rounds_completed": records[-1]["round"],
            "final_test_accuracy": None if diverged else evaluated.get("test_accuracy"),
            "final_test_loss": None if diverged else evaluated.get("test_loss"),
            "last_test_accuracy": evaluated.get("test_accuracy"),
            "malicious_clients": malicious,
            "attack_onset": onset,
            "detection": detection_summary(records, malicious, onset),
            "stealth": stealth_summary(records),
            "cost": cost_summary(records),
            "num_parameters": flatten_parameters(model).numel(),
            "wall_seconds": time.perf_counter() - started,
        },
    )
    return run_dir


def resolve_device(name: str) -> torch.device:
    """Fail rather than fall back to CPU when a GPU was requested but is missing."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"config requests {name}, but CUDA is not available")
    return device


def _already_finished(run_dir: Path) -> bool:
    """True if a finished run can be reused, because it came from this exact clean commit."""
    if not (run_dir / "summary.json").is_file():
        return False
    try:
        run = load_run(run_dir)
        validate_run(run)
        previous = run["provenance"]["git"]
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        raise FinishedRunError(f"Cannot reuse damaged run {run_dir}: {error}") from error
    current = git_state()
    if (
        previous.get("commit") is not None and previous["commit"] == current["commit"]
        and previous.get("dirty") is False and current["dirty"] is False
    ):
        return True
    raise FinishedRunError(
        f"{run_dir} is finished, but its saved Git state is {previous} and this code is "
        f"{current}. Use a new RESULTS_DIR rather than mixing code versions."
    )


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write through a temporary file, so a killed job cannot leave a partial file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
