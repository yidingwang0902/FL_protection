"""Typed experiment configuration: load YAML, merge onto base.yaml, reject unknown keys.

Merge order is base.yaml, then each file in the experiment's `include` list, then
the experiment file. A `params` block replaces the earlier one instead of merging
with it, so switching component never inherits the previous component's settings.

An experiment file may hold a `grid`, mapping a section to a list of overrides for it.
Every combination is one variant, numbered from 0, and is validated like a full config.

The dataclasses have no defaults: a setting absent from every YAML file is an error.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml

import temporal_fl.attacks  # noqa: F401  (imports populate the registries)
import temporal_fl.data  # noqa: F401
import temporal_fl.defences  # noqa: F401
import temporal_fl.models  # noqa: F401
from temporal_fl.attacks.base import NO_ATTACK
from temporal_fl.paths import CONFIG_DIR
from temporal_fl.registry import ATTACKS, DATASETS, DEFENCES, MODELS, PARTITIONS, ConfigError

_NAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
_DEVICE_PATTERN = re.compile(r"auto|cpu|cuda(:\d+)?")


@dataclass(frozen=True)
class ComponentConfig:
    name: str
    params: dict[str, Any]


@dataclass(frozen=True)
class AttackConfig:
    name: str
    num_malicious: int
    start_round: int
    params: dict[str, Any]


@dataclass(frozen=True)
class FederationConfig:
    num_clients: int
    rounds: int
    server_lr: float
    partition: ComponentConfig


@dataclass(frozen=True)
class TrainingConfig:
    local_epochs: int
    batch_size: int
    lr: float
    momentum: float
    weight_decay: float


@dataclass(frozen=True)
class EvaluationConfig:
    every_rounds: int
    batch_size: int
    stealth_audit: bool


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    deterministic: bool


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seeds: list[int]
    dataset: ComponentConfig
    model: ComponentConfig
    federation: FederationConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    attack: AttackConfig
    defence: ComponentConfig
    runtime: RuntimeConfig


def load_variants(path: str | Path) -> list[ExperimentConfig]:
    """Every variant of an experiment file; a file without a grid has exactly one."""
    experiment = _read_yaml(Path(path))
    grid = experiment.pop("grid", {})
    merged = _read_yaml(CONFIG_DIR / "base.yaml")
    for include in experiment.pop("include", []):
        merged = _merge(merged, _read_yaml(CONFIG_DIR / include))
    merged = _merge(merged, experiment)

    axes = [[(section, entry) for entry in entries] for section, entries in grid.items()]
    variants = []
    for choices in itertools.product(*axes):
        settings = merged
        for section, entry in choices:
            settings = _merge(settings, {section: entry})
        config = _build(ExperimentConfig, settings, f"variant {len(variants)}")
        _validate(config)
        variants.append(config)
    return variants


def load_config(path: str | Path) -> ExperimentConfig:
    variants = load_variants(path)
    if len(variants) != 1:
        raise ConfigError(f"{Path(path).name} defines {len(variants)} variants, so choose one")
    return variants[0]


def run_settings(config: ExperimentConfig, seed: int) -> dict[str, Any]:
    """The complete settings of one run: the config with `seeds` narrowed to `seed`."""
    if seed not in config.seeds:
        raise ConfigError(f"seed {seed} is not in {config.name}'s seeds {config.seeds}")
    settings = dataclasses.asdict(config)
    del settings["seeds"]
    return {"seed": seed, **settings}


def run_identity(settings: dict[str, Any]) -> str:
    """Hash every setting, so runs that differ in any setting never share a folder."""
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} has no settings")
    return data


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key != "params" and isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {data!r}")
    expected = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(data) - expected)
    missing = sorted(expected - set(data))
    if unknown or missing:
        raise ConfigError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    hints = get_type_hints(cls)
    return cls(**{key: _convert(hints[key], data[key], f"{where}.{key}") for key in expected})


def _convert(expected: Any, value: Any, where: str) -> Any:
    if dataclasses.is_dataclass(expected):
        return _build(expected, value, where)
    origin = get_origin(expected)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        item = get_args(expected)[0]
        return [_convert(item, entry, f"{where}[{i}]") for i, entry in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return value
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if expected is int and isinstance(value, bool):
        raise ConfigError(f"{where}: expected int, got {value!r}")
    if not isinstance(value, expected):
        raise ConfigError(f"{where}: expected {expected.__name__}, got {value!r}")
    return value


def _validate(config: ExperimentConfig) -> None:
    federation, attack = config.federation, config.attack
    if not _NAME_PATTERN.fullmatch(config.name):
        raise ConfigError(f"name {config.name!r} is not safe to use as a folder name")
    if not config.seeds or len(set(config.seeds)) != len(config.seeds):
        raise ConfigError(f"seeds must be non-empty and unique, got {config.seeds}")
    if not _DEVICE_PATTERN.fullmatch(config.runtime.device):
        raise ConfigError(f"runtime.device: unsupported device {config.runtime.device!r}")

    for where, value in (
        ("federation.num_clients", federation.num_clients),
        ("federation.rounds", federation.rounds),
        ("federation.server_lr", federation.server_lr),
        ("training.local_epochs", config.training.local_epochs),
        ("training.batch_size", config.training.batch_size),
        ("training.lr", config.training.lr),
        ("evaluation.every_rounds", config.evaluation.every_rounds),
        ("evaluation.batch_size", config.evaluation.batch_size),
    ):
        if value <= 0:
            raise ConfigError(f"{where} must be positive, got {value}")

    if not 0 <= attack.num_malicious < federation.num_clients:
        raise ConfigError(
            f"attack.num_malicious must leave at least one honest client, "
            f"got {attack.num_malicious} of {federation.num_clients}"
        )
    if (attack.name == NO_ATTACK) != (attack.num_malicious == 0):
        raise ConfigError(
            f"attack {attack.name!r} does not fit num_malicious={attack.num_malicious}: "
            f"a clean run has none, and an attack needs at least one"
        )
    if not 1 <= attack.start_round <= federation.rounds:
        raise ConfigError(
            f"attack.start_round must be within 1..{federation.rounds}, got {attack.start_round}"
        )

    # Attacks and defences validate their settings on construction.
    built_attack = ATTACKS.build(attack.name, attack.params)
    built_attack.check_config(attack.num_malicious, attack.start_round, federation.rounds)
    DEFENCES.build(config.defence.name, config.defence.params)
    DATASETS.check(config.dataset.name, config.dataset.params)
    MODELS.check(config.model.name, config.model.params)
    PARTITIONS.check(federation.partition.name, federation.partition.params)
