"""Each attack matches its specification and its stealth claim."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from temporal_fl.attacks.base import Attack, Knowledge, make_context
from temporal_fl.registry import ATTACKS
from temporal_fl.runner import run_experiment


@pytest.fixture
def replace_attack():
    """A test attack that submits a constant, and records the rounds it was called in."""

    class ReplaceAttack(Attack):
        calls: list[int] = []

        def __init__(self, *, value: float) -> None:
            self.value = value

        def craft(self, context):
            type(self).calls.append(context.round_index)
            return torch.full_like(context.own_updates, self.value)

    ATTACKS.register("test_replace")(ReplaceAttack)
    yield ReplaceAttack
    ATTACKS.unregister("test_replace")


def _attack_section(start_round: int = 1, value: float = 0.0, num_malicious: int = 1) -> dict:
    return {
        "name": "test_replace",
        "num_malicious": num_malicious,
        "start_round": start_round,
        "params": {"value": value},
    }


def _records(run_dir: Path) -> list[dict]:
    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("knowledge", "sees_all", "sees_defence"),
    [
        (Knowledge.OWN_UPDATES, False, False),
        (Knowledge.ALL_UPDATES, True, False),
        (Knowledge.WHITE_BOX, True, True),
    ],
)
def test_context_reveals_only_what_the_knowledge_level_allows(
    device, knowledge, sees_all, sees_defence
):
    attack = Attack()
    attack.knowledge = knowledge
    updates = torch.arange(12.0, device=device).view(4, 3)
    context = make_context(attack, 1, torch.zeros(3, device=device), updates, [1, 3], object())
    assert torch.equal(context.own_updates, updates[[1, 3]])
    assert (context.all_updates is not None) == sees_all
    assert (context.defence is not None) == sees_defence


def test_malicious_clients_are_honest_before_onset(write_config, results, replace_attack):
    replace_attack.calls = []
    run_dir = run_experiment(write_config(attack=_attack_section(start_round=2)), 0)
    assert replace_attack.calls == [2, 3]
    assert _summary(run_dir)["attack_onset"] == 2


def test_rounds_before_onset_match_the_clean_run(write_config, results, replace_attack):
    clean = _records(run_experiment(write_config(), 0))
    attacked = _records(run_experiment(write_config(attack=_attack_section(start_round=3)), 0))
    assert attacked[:2] == clean[:2]
    assert attacked[2] != clean[2]


def test_malicious_clients_are_reproducible_and_seed_dependent(
    write_config, results, replace_attack
):
    federation = {"num_clients": 10, "rounds": 1}
    attack = _attack_section(num_malicious=3)
    chosen = [
        _summary(run_experiment(write_config(federation=federation, attack=attack), seed))[
            "malicious_clients"
        ]
        for seed in (0, 1)
    ]
    assert all(len(set(clients)) == 3 for clients in chosen)
    assert chosen[0] != chosen[1]


def test_clean_run_lists_no_malicious_clients(write_config, results):
    summary = _summary(run_experiment(write_config(), 0))
    assert summary["malicious_clients"] == []
    assert summary["attack_onset"] is None


def test_non_finite_update_ends_the_run_as_diverged(write_config, results, replace_attack):
    run_dir = run_experiment(write_config(attack=_attack_section(value=float("inf"))), 0)
    summary = _summary(run_dir)
    assert summary["status"] == "diverged"
    assert summary["rounds_completed"] == 1
    assert _records(run_dir)[-1]["diverged"] is True


def test_attack_with_wrong_shape_is_refused(write_config, results):
    class BadShape(Attack):
        def craft(self, context):
            return torch.zeros(1, device=context.global_params.device)

    ATTACKS.register("test_bad_shape")(BadShape)
    try:
        attack = {"name": "test_bad_shape", "num_malicious": 1, "start_round": 1, "params": {}}
        with pytest.raises(ValueError, match="shape"):
            run_experiment(write_config(attack=attack), 0)
    finally:
        ATTACKS.unregister("test_bad_shape")
