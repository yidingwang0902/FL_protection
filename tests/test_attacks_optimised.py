"""Optimised, aggregator-specific, backdoor and adaptive attacks match their specifications."""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from temporal_fl.attacks.base import make_context
from temporal_fl.attacks.fang import krum_scores
from temporal_fl.attacks.min_max import largest_gamma
from temporal_fl.federation.updates import pairwise_squared_distances
from temporal_fl.registry import ATTACKS, DEFENCES
from temporal_fl.runner import run_experiment

OPTIMISED = {"perturbation": "unit", "gamma_init": 10.0, "tolerance": 1e-5}
TEMPORAL = {
    "alpha": 0.3,
    "beta": 0.3,
    "slack": 3.0,
    "threshold": 12.0,
    "freeze_level": 2.0,
    "warmup": 0,
    "use_common_motion": True,
    "use_baseline": True,
    "protect_baseline": True,
    "seed_from_peers": False,
    "use_persistence": True,
    "use_peer_calibration": True,
    "use_cusum": True,
    "graduated_response": True,
}


def _honest(device, clients=10, dim=500):
    generator = torch.Generator().manual_seed(0)
    return (1 + 0.5 * torch.randn(clients, dim, generator=generator)).to(device)


def _built(name, params, updates, seed=0):
    attack = ATTACKS.build(name, params)
    attack.setup(len(updates), updates.shape[1], updates.device, seed)
    return attack


def _context(attack, updates, malicious, defence=None, own_data=None, train=None):
    global_params = torch.zeros(updates.shape[1], device=updates.device)
    return make_context(attack, 1, global_params, updates, malicious, defence, own_data, train)


def test_halving_search_finds_the_largest_accepted_gamma():
    assert largest_gamma(lambda g: g <= 3.7, 10.0, 1e-6) == pytest.approx(3.7, abs=1e-5)
    assert largest_gamma(lambda g: False, 10.0, 1e-6) == 0.0


def test_min_max_sits_on_the_largest_honest_distance(device):
    updates = _honest(device)
    malicious = [0, 1]
    attack = _built("min_max", OPTIMISED, updates)
    crafted = attack.craft(_context(attack, updates, malicious))
    benign = updates[2:]
    limit = pairwise_squared_distances(benign).max().sqrt()
    furthest = (benign - crafted[0]).norm(dim=1).max()
    assert furthest <= limit
    assert furthest >= 0.999 * limit
    assert torch.equal(crafted[0], crafted[1])


def test_min_sum_sits_on_the_largest_honest_sum(device):
    updates = _honest(device)
    attack = _built("min_sum", OPTIMISED, updates)
    crafted = attack.craft(_context(attack, updates, [0, 1]))
    benign = updates[2:]
    limit = pairwise_squared_distances(benign).sum(dim=1).max()
    total = (benign - crafted[0]).square().sum()
    assert total <= limit
    assert total >= 0.999 * limit


@pytest.mark.parametrize("kind", ["unit", "std", "sign"])
def test_optimised_attacks_move_along_the_chosen_perturbation(device, kind):
    updates = _honest(device)
    attack = _built("min_max", {**OPTIMISED, "perturbation": kind}, updates)
    crafted = attack.craft(_context(attack, updates, [0, 1]))
    benign = updates[2:]
    expected = {
        "unit": -benign.mean(dim=0),
        "std": -benign.std(dim=0),
        "sign": -benign.mean(dim=0).sign(),
    }[kind]
    step = crafted[0] - benign.mean(dim=0)
    cosine = torch.nn.functional.cosine_similarity(step, expected, dim=0)
    assert cosine > 0.999


def test_fang_trim_attack_lies_beyond_the_honest_range_against_the_mean(device):
    updates = _honest(device)
    params = {"target": "trimmed_mean", "b": 2.0, "num_byzantine": 2, "tolerance": 1e-5}
    attack = _built("fang", params, updates)
    crafted = attack.craft(_context(attack, updates, [0, 1]))
    benign = updates[2:]
    positive = benign.mean(dim=0) > 0
    low, high = benign.min(dim=0).values, benign.max(dim=0).values
    assert (crafted[:, positive] <= low[positive]).all()
    assert (crafted[:, ~positive] >= high[~positive]).all()
    bound = torch.where(low > 0, low / 2, low * 2)
    assert (crafted[:, positive] >= bound[positive] - 1e-6).all()


def test_fang_trim_attack_pulls_the_trimmed_mean_back(device):
    updates = _honest(device)
    params = {"target": "trimmed_mean", "b": 2.0, "num_byzantine": 2, "tolerance": 1e-5}
    attack = _built("fang", params, updates)
    attacked = updates.clone()
    attacked[[0, 1]] = attack.craft(_context(attack, updates, [0, 1]))
    trimmed = DEFENCES.build("trimmed_mean", {"trim_fraction": 0.2})
    honest_result = trimmed.aggregate(updates, 1).update
    attacked_result = trimmed.aggregate(attacked, 1).update
    assert attacked_result.mean() < honest_result.mean()


def test_fang_krum_attack_is_selected_by_krum(device):
    # The attack sits near a zero update, so it wins only when honest updates spread
    # more widely than their common mean is long, as noisy non-IID updates do.
    generator = torch.Generator().manual_seed(0)
    updates = (0.1 + torch.randn(10, 500, generator=generator)).to(device)
    params = {"target": "krum", "b": 2.0, "num_byzantine": 2, "tolerance": 1e-5}
    attack = _built("fang", params, updates)
    crafted = attack.craft(_context(attack, updates, [0, 1]))
    everyone = torch.cat([crafted, updates[2:]])
    assert krum_scores(everyone, 2).argmin().item() < 2
    signs = updates[2:].mean(dim=0).sign()
    assert torch.equal(crafted[0].sign(), -signs)


def test_backdoor_poisons_its_data_and_boosts_the_update(device):
    x = torch.zeros(40, 1, 8, 8, device=device)
    x[:, :, 0, 0] = 1.0  # sets the largest value, which the trigger copies
    y = torch.ones(40, dtype=torch.long, device=device)
    seen = {}

    def train(data_x, data_y):
        seen["relabelled"] = (data_y == 0).float().mean().item()
        seen["stamped"] = (data_x[:, :, -2:, -2:] == 1.0).all(dim=(1, 2, 3)).float().mean().item()
        seen["matching"] = bool(((data_y == 0) == (data_x[:, 0, -1, -1] == 1.0)).all())
        return torch.ones(5, device=device)

    params = {"target_label": 0, "poison_fraction": 0.25, "trigger_size": 2, "boost": 3.0}
    updates = torch.zeros(4, 5, device=device)
    attack = _built("backdoor", params, updates)
    crafted = attack.craft(_context(attack, updates, [0], own_data=[(x, y)], train=train))
    assert seen["relabelled"] == 0.25
    assert seen["stamped"] == 0.25
    assert seen["matching"]
    assert torch.equal(crafted, torch.full((1, 5), 3.0, device=device))
    assert (x[:, :, -2:, -2:] == 0).all()  # the client's own data is left untouched


class _CornerModel(nn.Module):
    """Predicts class 0 when the bottom-right pixel is high, otherwise class 1."""

    def forward(self, x):
        high = (x[:, 0, -1, -1] > 0.5).float()
        return torch.stack([high, 1 - high], dim=1)


def test_backdoor_accuracy_counts_triggered_non_target_images(device):
    class Data:
        test_x = torch.zeros(10, 1, 8, 8, device=device)
        test_y = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1, 1], device=device)

    Data.test_x[:, :, 0, 0] = 1.0
    params = {"target_label": 0, "poison_fraction": 0.1, "trigger_size": 2, "boost": 1.0}
    attack = ATTACKS.build("backdoor", params)
    assert attack.evaluate(_CornerModel(), Data, 4) == {"backdoor_accuracy": 1.0}


def _round(device, seed, clients=10, dim=200):
    """Fresh honest noise each round. Repeating a round exactly makes every honest
    residual zero, so the peer MAD is zero and any difference looks infinite."""
    generator = torch.Generator().manual_seed(seed)
    return (1 + 0.5 * torch.randn(clients, dim, generator=generator)).to(device)


def test_adaptive_attacker_stays_hidden_and_leaves_the_defence_untouched(device):
    defence = DEFENCES.build("temporal", TEMPORAL)
    defence.setup(10, 200, device)
    defence.aggregate(_round(device, 1), 1)
    updates = _round(device, 2)
    before = defence.detector.cusum.scores.clone()
    params = {
        "strength": 0.5, "direction": "fixed", "max_gamma": 10.0, "search_steps": 10, "lookahead": 2
    }
    attack = _built("white_box_adaptive", params, updates)
    context = make_context(attack, 2, torch.zeros(200, device=device), updates, [0, 1], defence)
    crafted = attack.craft(context)
    assert torch.equal(defence.detector.cusum.scores, before)
    attacked = updates.clone()
    attacked[[0, 1]] = crafted
    output = defence.aggregate(attacked, 2)
    assert (output.scores[[0, 1]] <= 0.5 * 12.0 + 1e-4).all()
    assert not output.flagged[[0, 1]].any()


def test_a_stronger_adaptive_attacker_takes_a_larger_step(device):
    updates = _round(device, 2)
    steps = []
    for strength in (0.1, 0.9):
        defence = DEFENCES.build("temporal", TEMPORAL)
        defence.setup(10, 200, device)
        defence.aggregate(_round(device, 1), 1)
        params = {
            "strength": strength,
            "direction": "fixed",
            "max_gamma": 10.0,
            "search_steps": 12,
            "lookahead": 2,
        }
        attack = _built("white_box_adaptive", params, updates)
        context = make_context(attack, 2, torch.zeros(200, device=device), updates, [0, 1], defence)
        steps.append((attack.craft(context)[0] - updates[0]).norm().item())
    assert steps[1] >= steps[0]
    assert steps[1] > 0


def test_every_new_attack_runs_through_the_harness(write_config, results, device):
    attacks = [
        ("min_max", OPTIMISED, {"name": "fedavg", "params": {}}),
        ("min_sum", OPTIMISED, {"name": "fedavg", "params": {}}),
        ("fang", {"target": "trimmed_mean", "b": 2.0, "num_byzantine": 2, "tolerance": 1e-5},
         {"name": "trimmed_mean", "params": {"trim_fraction": 0.25}}),
        ("fang", {"target": "krum", "b": 2.0, "num_byzantine": 2, "tolerance": 1e-5},
         {"name": "multi_krum", "params": {"num_byzantine": 2, "num_selected": 1}}),
        ("backdoor", {"target_label": 0, "poison_fraction": 0.3, "trigger_size": 2, "boost": 4.0},
         {"name": "fedavg", "params": {}}),
        ("white_box_adaptive",
         {"strength": 0.5, "direction": "negative_mean", "max_gamma": 5.0, "search_steps": 4,
          "lookahead": 2},
         {"name": "temporal", "params": TEMPORAL}),
    ]
    for name, params, defence in attacks:
        attack = {"name": name, "num_malicious": 2, "start_round": 2, "params": params}
        path = write_config(
            federation={"num_clients": 8, "rounds": 4},
            attack=attack,
            defence=defence,
            evaluation={"stealth_audit": True},
            runtime={"device": str(device), "deterministic": True},
        )
        run_dir = run_experiment(path, 0)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "completed", name
        if name == "backdoor":
            last = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1]
            assert "backdoor_accuracy" in json.loads(last)
