"""Each defence on small synthetic updates, including CPU and GPU devices."""

from __future__ import annotations

import pytest
import torch

from temporal_fl.defences.temporal import trust_weighted_mean
from temporal_fl.federation.updates import coordinate_median
from temporal_fl.registry import DEFENCES, ConfigError


def _build(name: str, params: dict, updates: torch.Tensor):
    defence = DEFENCES.build(name, params)
    defence.setup(len(updates), updates.shape[1], updates.device)
    return defence


def test_fedavg_is_the_unweighted_mean(device):
    updates = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]], device=device)
    output = _build("fedavg", {}, updates).aggregate(updates, round_index=1)
    assert torch.equal(output.update, torch.tensor([3.0, 5.0], device=device))
    assert output.update.device.type == device.type


def test_aggregator_reports_no_detection_output(device):
    updates = torch.zeros(2, 1, device=device)
    output = _build("fedavg", {}, updates).aggregate(updates, round_index=1)
    assert output.trust is None
    assert output.scores is None
    assert output.flagged is None


def test_median_of_an_odd_count(device):
    updates = torch.tensor([[1.0], [9.0], [2.0]], device=device)
    output = _build("median", {}, updates).aggregate(updates, 1)
    assert output.update.tolist() == [2.0]


def test_median_of_an_even_count_averages_the_middle_pair(device):
    updates = torch.tensor([[1.0], [2.0], [4.0], [100.0]], device=device)
    assert coordinate_median(updates).tolist() == [3.0]


def test_trimmed_mean_by_hand(device):
    updates = torch.tensor([[-100.0], [1.0], [2.0], [3.0], [100.0]], device=device)
    output = _build("trimmed_mean", {"trim_fraction": 0.2}, updates).aggregate(updates, 1)
    assert output.update.tolist() == [2.0]


def test_trimmed_mean_with_no_trimming_is_the_mean(device):
    updates = torch.tensor([[1.0], [2.0], [6.0]], device=device)
    output = _build("trimmed_mean", {"trim_fraction": 0.0}, updates).aggregate(updates, 1)
    assert output.update.tolist() == [3.0]


def test_trim_fraction_is_validated():
    with pytest.raises(ConfigError, match="trim_fraction"):
        DEFENCES.build("trimmed_mean", {"trim_fraction": 0.5})


def test_krum_keeps_the_cluster_and_drops_outliers(device):
    updates = torch.tensor(
        [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1], [0.05, 0.05], [50.0, 50.0], [60.0, 60.0]],
        device=device,
    )
    params = {"num_byzantine": 2, "num_selected": 3}
    output = _build("multi_krum", params, updates).aggregate(updates, 1)
    assert output.update.abs().max() < 0.2


def test_krum_with_one_selected_returns_a_real_update(device):
    updates = torch.tensor(
        [[0.0], [0.1], [0.2], [0.3], [50.0]],
        device=device,
    )
    params = {"num_byzantine": 1, "num_selected": 1}
    output = _build("multi_krum", params, updates).aggregate(updates, 1)
    assert any(torch.equal(output.update, row) for row in updates)


def test_krum_requires_enough_clients(device):
    updates = torch.zeros(4, 1, device=device)
    with pytest.raises(ConfigError, match="2f"):
        _build("multi_krum", {"num_byzantine": 1, "num_selected": 1}, updates)


def test_geometric_median_resists_an_outlier_that_moves_the_mean(device):
    updates = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1000.0, 1000.0]],
                           device=device)
    params = {"iterations": 50, "smoothing": 1e-6}
    output = _build("geometric_median", params, updates).aggregate(updates, 1)
    assert (output.update - 0.5).abs().max() < 0.6


def test_centred_clipping_limits_one_client_and_keeps_its_state(device):
    updates = torch.tensor([[0.0], [0.0], [0.0], [100.0]], device=device)
    defence = _build("centred_clipping", {"tau": 4.0, "iterations": 1}, updates)
    first = defence.aggregate(updates, 1)
    assert first.update.tolist() == [1.0]  # (0 + 0 + 0 + 4) / 4
    assert defence.centre.device.type == device.type
    second = defence.aggregate(updates, 2)
    assert second.update.item() == pytest.approx(1.0 + (-1 - 1 - 1 + 4) / 4)


def test_trust_weighted_mean_by_hand(device):
    updates = torch.tensor([[2.0], [4.0], [100.0]], device=device)
    trust = torch.tensor([1.0, 1.0, 0.0], device=device)
    assert trust_weighted_mean(updates, trust).tolist() == [3.0]


def test_no_trust_skips_the_round(device):
    updates = torch.tensor([[2.0], [4.0]], device=device)
    assert trust_weighted_mean(updates, torch.zeros(2, device=device)).tolist() == [0.0]


def test_temporal_defence_reports_trust_scores_and_flags(device):
    params = {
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
    updates = torch.randn(6, 10, device=device)
    output = _build("temporal", params, updates).aggregate(updates, 1)
    for tensor in (output.update, output.trust, output.scores, output.flagged):
        assert tensor.device.type == device.type
    assert output.trust.shape == (6,)
