"""Each attack matches its specification and its stealth claim."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from temporal_fl.attacks.base import Attack, Knowledge, alie_z, make_context
from temporal_fl.config import load_config
from temporal_fl.metrics.cost import COST_KEYS
from temporal_fl.registry import ATTACKS, ConfigError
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
    """Per-round records without the timing fields, which differ between identical runs."""
    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    return [{k: v for k, v in record.items() if k not in COST_KEYS} for record in records]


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


def test_attack_pause_uses_honest_updates_until_the_restart(write_config, results, replace_attack):
    replace_attack.calls = []
    path = write_config(
        federation={"num_clients": 4, "rounds": 6},
        attack=_attack_section(start_round=2),
        attack_pause={"start_round": 3, "end_round": 5},
    )
    records = _records(run_experiment(path, 0))
    assert replace_attack.calls == [2, 5, 6]
    assert [record["attack_active"] for record in records] == [False, True, False, False, True, True]


def test_benign_shift_changes_only_the_scheduled_client_data(write_config, results):
    unshifted = _records(run_experiment(write_config(), 0))
    path = write_config(benign_shift={"round": 2, "clients": [0, 1], "fraction": 0.5})
    run = run_experiment(path, 0)
    shifted = _records(run)
    assert shifted[0] == unshifted[0]
    assert _summary(run)["malicious_clients"] == []
    change = shifted[1]["benign_shift"]
    assert change["clients"] == [0, 1]
    before, after = change["class_counts_before"], change["class_counts_after"]
    assert list(map(sum, before)) == list(map(sum, after))
    assert list(map(sum, zip(*before))) == list(map(sum, zip(*after)))
    assert change["exchanged_per_client"] == min(map(sum, before)) // 2
    assert "benign_shift" not in shifted[2]
    assert before != after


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
    assert summary["final_test_accuracy"] is None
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


def _context(attack, updates, malicious, round_index=1, global_params=None):
    if global_params is None:
        global_params = torch.zeros(updates.shape[1], device=updates.device)
    return make_context(attack, round_index, global_params, updates, malicious, None)


def _built(name, params, updates, seed=0):
    attack = ATTACKS.build(name, params)
    attack.setup(len(updates), updates.shape[1], updates.device, seed)
    return attack


def _honest(device, clients=10, dim=500):
    generator = torch.Generator().manual_seed(0)
    return (1 + 0.5 * torch.randn(clients, dim, generator=generator)).to(device)


def test_sign_flip_negates_the_honest_update(device):
    updates = _honest(device)
    attack = _built("sign_flip", {}, updates)
    assert torch.equal(attack.craft(_context(attack, updates, [0, 1])), -updates[[0, 1]])


def test_linear_ramp_offset_grows_by_ramp_every_attack_round(device):
    updates = _honest(device)
    attack = _built("linear_ramp", {"ramp": 0.5, "honest_weight": 0.5}, updates)
    norms = []
    for _ in range(3):
        crafted = attack.craft(_context(attack, updates, [0]))
        norms.append((crafted - 0.5 * updates[[0]]).norm().item())
    assert norms == pytest.approx([0.5, 1.0, 1.5], rel=1e-4)


def test_ramp_hold_stops_growing_at_the_hold_point(device):
    updates = _honest(device)
    params = {"ramp": 0.5, "honest_weight": 0.5, "hold_after": 2}
    attack = _built("ramp_hold", params, updates)
    norms = []
    for _ in range(5):
        crafted = attack.craft(_context(attack, updates, [0]))
        norms.append((crafted - 0.5 * updates[[0]]).norm().item())
    assert norms == pytest.approx([0.5, 1.0, 1.0, 1.0, 1.0], rel=1e-4)


def test_ramp_hold_differs_from_plain_ramp(device):
    updates = _honest(device)
    plain = _built("linear_ramp", {"ramp": 0.5, "honest_weight": 0.5}, updates)
    hold = _built("ramp_hold", {"ramp": 0.5, "honest_weight": 0.5, "hold_after": 1}, updates)
    for _ in range(3):
        final_plain = plain.craft(_context(plain, updates, [0]))
        final_hold = hold.craft(_context(hold, updates, [0]))
    assert not torch.equal(final_plain, final_hold)


def test_hold_that_never_starts_is_rejected(write_config):
    attack = {
        "name": "ramp_hold",
        "num_malicious": 1,
        "start_round": 1,
        "params": {"ramp": 0.5, "honest_weight": 0.5, "hold_after": 3},
    }
    with pytest.raises(ConfigError, match="never takes effect"):
        load_config(write_config(attack=attack))


def test_bounded_drift_step_is_epsilon_sigma_in_fixed_signs(device):
    updates = _honest(device)
    attack = _built("bounded_drift", {"epsilon": 2.0}, updates)
    malicious = [0, 1, 2]
    crafted = attack.craft(_context(attack, updates, malicious))
    step = crafted - updates[malicious]
    sigma = updates[malicious].std(dim=0)
    assert torch.allclose(step[0].abs(), 2.0 * sigma, rtol=1e-3)
    assert torch.equal(step[0].sign(), attack.signs)
    assert torch.allclose(step[0], step[2], rtol=1e-3)


def test_bounded_drift_direction_stays_fixed_across_rounds(device):
    updates = _honest(device)
    attack = _built("bounded_drift", {"epsilon": 1.0}, updates)
    first = attack.craft(_context(attack, updates, [0, 1])) - updates[[0, 1]]
    second = attack.craft(_context(attack, 0.5 * updates, [0, 1])) - 0.5 * updates[[0, 1]]
    assert torch.equal(first[0].sign(), second[0].sign())


def test_direction_is_the_same_on_every_device(device):
    updates = _honest(device)
    attack = _built("bounded_drift", {"epsilon": 1.0}, updates, seed=3)
    cpu = _built("bounded_drift", {"epsilon": 1.0}, updates.cpu(), seed=3)
    assert torch.equal(attack.signs.cpu(), cpu.signs)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("bounded_drift", {"epsilon": 1.0}),
        ("alie", {"z": None}),
        ("hybrid_pruning", {"z_dense": None, "z_sparse": 1.5, "sparsity": 0.05}),
    ],
)
def test_attacks_that_estimate_a_spread_need_two_clients(write_config, name, params):
    attack = {"name": name, "num_malicious": 1, "start_round": 1, "params": params}
    with pytest.raises(ConfigError, match="at least 2 malicious"):
        load_config(write_config(attack=attack))


def test_alie_z_matches_the_paper_by_hand():
    # n=20, m=4: s=7, quantile 9/16, and the normal quantile of 0.5625 is about 0.1573.
    assert alie_z(20, 4) == pytest.approx(0.1573, abs=1e-3)


def test_alie_submits_mean_minus_z_sigma(device):
    updates = _honest(device)
    malicious = [0, 1, 2]
    attack = _built("alie", {"z": 1.5}, updates)
    crafted = attack.craft(_context(attack, updates, malicious))
    expected = updates[malicious].mean(dim=0) - 1.5 * updates[malicious].std(dim=0)
    assert torch.allclose(crafted[0], expected)
    assert torch.equal(crafted[0], crafted[2])


def test_ipm_negates_the_mean_of_honest_clients_only(device):
    updates = _honest(device)
    updates[0] = 1000.0
    attack = _built("ipm", {"epsilon": 0.5}, updates)
    crafted = attack.craft(_context(attack, updates, [0]))
    assert torch.allclose(crafted[0], -0.5 * updates[1:].mean(dim=0))


def test_ipm_declares_that_it_sees_all_updates():
    assert ATTACKS.build("ipm", {"epsilon": 0.5}).knowledge == Knowledge.ALL_UPDATES


def test_hybrid_applies_the_larger_scale_on_the_mask_only(device):
    updates = _honest(device, dim=20000)
    malicious = [0, 1, 2]
    params = {"z_dense": 0.2, "z_sparse": 1.5, "sparsity": 0.1}
    attack = _built("hybrid_pruning", params, updates)
    crafted = attack.craft(_context(attack, updates, malicious))
    mean, sigma = updates[malicious].mean(dim=0), updates[malicious].std(dim=0)
    scale = (mean - crafted[0]) / sigma
    assert attack.mask.float().mean().item() == pytest.approx(0.1, abs=0.01)
    assert torch.allclose(scale[attack.mask], torch.tensor(1.5, device=device), rtol=1e-2)
    assert torch.allclose(scale[~attack.mask], torch.tensor(0.2, device=device), rtol=1e-2)


def test_hybrid_mask_stays_fixed_for_the_run(device):
    updates = _honest(device)
    params = {"z_dense": None, "z_sparse": 1.5, "sparsity": 0.1}
    first = _built("hybrid_pruning", params, updates, seed=2)
    second = _built("hybrid_pruning", params, updates, seed=2)
    assert torch.equal(first.mask, second.mask)


POISONED = {"initial_c": 8.0, "window": 50, "decay": 0.7, "min_c": 0.5, "p_value": 0.01}


def test_poisoned_fl_sends_honest_updates_until_a_previous_aggregate_exists(device):
    updates = _honest(device)
    attack = _built("poisoned_fl", POISONED, updates)
    crafted = attack.craft(_context(attack, updates, [0, 1]))
    assert torch.equal(crafted, updates[[0, 1]])


def test_poisoned_fl_magnitude_and_signs_follow_the_paper(device):
    updates = _honest(device)
    attack = _built("poisoned_fl", POISONED, updates)
    start = torch.zeros(updates.shape[1], device=device)
    moved = start + 0.01 * torch.ones_like(start)
    attack.craft(_context(attack, updates, [0, 1], 1, start))
    crafted = attack.craft(_context(attack, updates, [0, 1], 2, moved))
    assert torch.equal(crafted[0].sign(), attack.signs)
    assert torch.equal(crafted[0], crafted[1])
    assert crafted[0].norm().item() == pytest.approx(8.0 * moved.norm().item(), rel=1e-4)


def test_poisoned_fl_keeps_one_sign_vector_across_rounds(device):
    updates = _honest(device)
    attack = _built("poisoned_fl", POISONED, updates)
    position = torch.zeros(updates.shape[1], device=device)
    attack.craft(_context(attack, updates, [0, 1], 1, position))
    for round_index in range(2, 6):
        position = position + torch.randn_like(position) * 0.01
        crafted = attack.craft(_context(attack, updates, [0, 1], round_index, position))
        assert torch.equal(crafted[0].sign(), attack.signs)


def test_poisoned_fl_lowers_c_when_the_model_ignores_it_but_not_below_the_floor(device):
    updates = _honest(device, dim=2000)
    params = {**POISONED, "initial_c": 1.0, "window": 3, "decay": 0.5, "min_c": 0.4}
    attack = _built("poisoned_fl", params, updates)
    position = torch.zeros(updates.shape[1], device=device)
    generator = torch.Generator().manual_seed(1)
    for round_index in range(1, 12):
        position = position + torch.randn(position.shape, generator=generator).to(device)
        attack.craft(_context(attack, updates, [0, 1], round_index, position))
    assert attack.c == 0.4


def test_poisoned_fl_keeps_c_when_the_model_follows_it(device):
    updates = _honest(device, dim=2000)
    params = {**POISONED, "initial_c": 1.0, "window": 3, "decay": 0.5, "min_c": 0.4}
    attack = _built("poisoned_fl", params, updates)
    position = torch.zeros(updates.shape[1], device=device)
    for round_index in range(1, 12):
        position = position + attack.signs
        attack.craft(_context(attack, updates, [0, 1], round_index, position))
    assert attack.c == 1.0


def test_every_attack_runs_through_the_harness(write_config, results, device):
    attacks = [
        ("sign_flip", {}),
        ("linear_ramp", {"ramp": 0.1, "honest_weight": 0.5}),
        ("ramp_hold", {"ramp": 0.1, "honest_weight": 0.5, "hold_after": 2}),
        ("bounded_drift", {"epsilon": 1.0}),
        ("alie", {"z": None}),
        ("ipm", {"epsilon": 0.4}),
        ("poisoned_fl", POISONED),
        ("hybrid_pruning", {"z_dense": None, "z_sparse": 1.5, "sparsity": 0.1}),
    ]
    for name, params in attacks:
        attack = {"name": name, "num_malicious": 2, "start_round": 1, "params": params}
        path = write_config(
            federation={"num_clients": 8, "rounds": 4},
            attack=attack,
            evaluation={"stealth_audit": True},
            runtime={"device": str(device), "deterministic": True},
        )
        summary = _summary(run_experiment(path, 0))
        assert summary["status"] == "completed"
        assert summary["stealth"] is not None
