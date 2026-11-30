"""Comparison defences and detection baselines, each against its published rule."""

from __future__ import annotations

import json

import pytest
import torch

from temporal_fl.defences.fldetector import gap_statistic_clusters, kmeans_1d, lbfgs_hessian_product
from temporal_fl.detector.protected_baseline import ProtectedBaseline
from temporal_fl.registry import DEFENCES, ConfigError
from temporal_fl.runner import run_experiment


def _build(name, params, num_clients, dim, device):
    defence = DEFENCES.build(name, params)
    defence.setup(num_clients, dim, device)
    return defence


def _noise(device, seed, clients=10, dim=50, mean=1.0, scale=0.3):
    generator = torch.Generator().manual_seed(seed)
    return (mean + scale * torch.randn(clients, dim, generator=generator)).to(device)


def _same_device(output, device):
    for tensor in (output.update, output.trust, output.scores, output.flagged):
        if tensor is not None:
            assert tensor.device.type == device.type


def _spread_norms(device, clients=10, dim=50):
    """Updates whose norms are spread evenly from 0.8 to 1.2, so the MAD is not tiny.

    With very uniform updates the MAD across clients is tiny and honest clients reach
    z > 3 by chance: these memoryless tests must be calibrated before comparison.
    """
    directions = _noise(device, 0, clients, dim)
    directions = directions / directions.norm(dim=1, keepdim=True)
    return directions * torch.linspace(0.8, 1.2, clients, device=device).unsqueeze(1)


def test_norm_test_flags_a_large_update_and_averages_the_rest(device):
    updates = _spread_norms(device)
    updates[3] *= 20
    defence = _build("norm_test", {"threshold": 3.0, "two_sided": False}, 10, 50, device)
    output = defence.aggregate(updates, 1)
    assert output.flagged.nonzero().squeeze(1).tolist() == [3]
    kept = torch.ones(10, dtype=torch.bool, device=device)
    kept[3] = False
    assert torch.allclose(output.update, updates[kept].mean(dim=0))
    _same_device(output, device)


def test_norm_test_two_sided_also_flags_a_tiny_update(device):
    updates = _spread_norms(device)
    updates[5] *= 0.01
    one_sided = _build("norm_test", {"threshold": 3.0, "two_sided": False}, 10, 50, device)
    two_sided = _build("norm_test", {"threshold": 3.0, "two_sided": True}, 10, 50, device)
    assert not one_sided.aggregate(updates, 1).flagged[5]
    assert two_sided.aggregate(updates, 1).flagged[5]


def test_per_round_robust_z_flags_a_reversed_update(device):
    # Honest updates fan out evenly in angle and norm, so every statistic is evenly
    # spread. With 10 random updates the MAD can be small enough to flag honest ones.
    angles = torch.linspace(-0.5, 0.5, 9)
    norms = torch.linspace(0.8, 1.2, 9)
    honest = torch.stack([norms * torch.cos(angles), norms * torch.sin(angles)], dim=1)
    updates = torch.cat([honest, torch.tensor([[-1.0, 0.0]])]).to(device)
    defence = _build("per_round_robust_z", {"threshold": 3.0}, 10, 2, device)
    output = defence.aggregate(updates, 1)
    assert output.flagged.nonzero().squeeze(1).tolist() == [9]
    _same_device(output, device)


FEDRR = {
    "calibration_rounds": 3,
    "variance_share": 0.99,
    "reference": 0.5,
    "threshold": 3.0,
    "statistic": "residual",
}


def _subspace_updates(device, seed, clients=10, dim=40, rank=3):
    """Updates in a fixed low-rank subspace plus a little noise."""
    basis = torch.linalg.qr(torch.randn(dim, rank, generator=torch.Generator().manual_seed(99)))[0]
    generator = torch.Generator().manual_seed(seed)
    weights = torch.randn(clients, rank, generator=generator)
    noise = 0.01 * torch.randn(clients, dim, generator=generator)
    return (weights @ basis.T + noise).to(device), basis.to(device)


def test_fedrr_trusts_everyone_while_calibrating(device):
    defence = _build("per_client_cusum", FEDRR, 10, 40, device)
    for round_index in range(1, 4):
        updates, _ = _subspace_updates(device, round_index)
        output = defence.aggregate(updates, round_index)
        assert output.trust.eq(1).all()
        assert torch.allclose(output.update, updates.mean(dim=0))


def test_fedrr_learns_the_subspace_and_flags_a_client_outside_it(device):
    defence = _build("per_client_cusum", FEDRR, 10, 40, device)
    for round_index in range(1, 4):
        defence.aggregate(_subspace_updates(device, round_index)[0], round_index)
    _, basis = _subspace_updates(device, 0)
    assert defence.basis.shape[1] <= 6
    inside = basis[:, 0]
    assert (inside - defence.basis @ (defence.basis.T @ inside)).norm() < 0.05

    for round_index in range(4, 20):
        updates, _ = _subspace_updates(device, round_index)
        updates[7] += 0.5 * torch.ones(40, device=device)  # leaves the subspace
        output = defence.aggregate(updates, round_index)
    assert output.flagged[7]
    assert output.trust[7] == 0
    _same_device(output, device)


def test_fedrr_norm_benchmark_needs_no_subspace(device):
    defence = _build("per_client_cusum", {**FEDRR, "statistic": "norm"}, 10, 40, device)
    for round_index in range(1, 12):
        updates, _ = _subspace_updates(device, round_index)
        updates[4] *= 5
        output = defence.aggregate(updates, round_index)
    assert defence.basis is None
    assert output.flagged[4]


@pytest.mark.parametrize("statistic", ["residual", "norm"])
def test_fedrr_tied_clients_receive_equal_scores(device, statistic):
    defence = _build("per_client_cusum", {**FEDRR, "statistic": statistic}, 20, 64, device)
    updates = torch.ones(20, 64, device=device)
    for index in range(1, 31):
        output = defence.aggregate(updates, index)
        assert not output.flagged.any()
    updates[[0, 19]] *= 2
    for index in range(31, 40):
        output = defence.aggregate(updates, index)
        assert output.scores[0] == output.scores[19]
    assert output.flagged[0] and not output.flagged[1:19].any()


def test_blocked_fedrr_residuals_match_dense_reference(device, monkeypatch):
    monkeypatch.setattr("temporal_fl.defences.per_client_cusum._BLOCK_BYTES", 1024)
    defence = _build("per_client_cusum", FEDRR, 10, 40, device)
    observations = [_subspace_updates(device, i)[0] for i in range(1, 4)]
    for index, batch in enumerate(observations, 1):
        defence.aggregate(batch, index)
    matrix = torch.cat(observations).cpu().double()
    _, values, directions = torch.linalg.svd(matrix - matrix.mean(0), full_matrices=False)
    energy = values.square().cumsum(0)
    q = int(torch.searchsorted(energy, 0.99 * energy[-1])) + 1
    probe = _noise(device, 111, clients=10, dim=40)
    reference = probe.cpu().double()
    residuals = reference - (reference @ directions[:q].T) @ directions[:q]
    assert defence.basis.shape == (40, q)
    torch.testing.assert_close(defence._statistic(probe).cpu().double(), residuals.norm(dim=1),
                               atol=1e-5, rtol=1e-5)


def test_foolsgold_zeroes_identical_sybils_and_keeps_diverse_clients(device):
    defence = _build("foolsgold", {"kappa": 1.0}, 8, 50, device)
    for round_index in range(1, 4):
        updates = _noise(device, round_index, clients=8, mean=0.0, scale=1.0)
        updates[[0, 1, 2]] = updates[0].expand(3, -1).clone()  # three identical sybils
        output = defence.aggregate(updates, round_index)
    assert output.trust[[0, 1, 2]].eq(0).all()
    assert output.trust[3:].gt(0).all()
    _same_device(output, device)


def test_fltrust_ignores_updates_opposed_to_the_root_and_rescales_the_rest(device):
    root = torch.ones(4, device=device)
    updates = torch.tensor(
        [[2.0, 2.0, 2.0, 2.0], [10.0, 10.0, 10.0, 10.0], [-1.0, -1.0, -1.0, -1.0]],
        device=device,
    )
    defence = _build("fltrust", {"root_size": 10}, 3, 4, device)
    defence.begin_round(1, torch.zeros(4, device=device), root)
    output = defence.aggregate(updates, 1)
    assert output.trust.tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert torch.allclose(output.update, root)  # both kept updates rescale to the root
    assert defence.root_size == 10


def test_flame_removes_a_cluster_minority_and_clips_to_the_median_norm(device):
    pytest.importorskip("sklearn")
    updates = _noise(device, 0, clients=10, mean=1.0, scale=0.1)
    updates[[8, 9]] = -updates[[8, 9]]
    updates[0] *= 4  # same direction, too long: kept but clipped
    defence = _build("flame", {"noise_level": 0.0}, 10, 50, device)
    output = defence.aggregate(updates, 1)
    # HDBSCAN may also leave a few honest clients out as noise, as FLAME itself does.
    assert output.flagged[[8, 9]].all()
    assert output.trust.sum() >= 6
    bound = updates.norm(dim=1).median()
    assert output.update.norm() <= bound + 1e-4
    _same_device(output, device)


def test_dnc_removes_the_outlier_along_the_top_direction(device):
    updates = _noise(device, 0, clients=10, dim=200, scale=0.1)
    updates[[1, 6]] += 3.0
    params = {"num_byzantine": 2, "filter_fraction": 1.0, "iterations": 3, "subsample_dims": 100}
    defence = _build("dnc", params, 10, 200, device)
    output = defence.aggregate(updates, 1)
    assert output.flagged.nonzero().squeeze(1).tolist() == [1, 6]
    _same_device(output, device)


def test_dnc_rejects_removing_everyone():
    with pytest.raises(ConfigError, match="remove"):
        DEFENCES.build(
            "dnc",
            {"num_byzantine": 4, "filter_fraction": 1.0, "iterations": 1, "subsample_dims": 10},
        ).setup(4, 10, torch.device("cpu"))


def test_lbfgs_product_satisfies_the_latest_secant_condition(device):
    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(6, 6, generator=generator)
    hessian = (matrix @ matrix.T + 6 * torch.eye(6)).to(device)
    steps = [torch.randn(6, generator=generator).to(device) for _ in range(3)]
    changes = [hessian @ step for step in steps]
    product = lbfgs_hessian_product(steps, changes, steps[-1])
    assert torch.allclose(product, changes[-1], rtol=1e-3, atol=1e-3)


def test_kmeans_and_gap_statistic_find_two_separate_groups():
    values = torch.tensor([0.10, 0.11, 0.09, 0.10, 0.12, 0.90, 0.92, 0.91])
    labels = kmeans_1d(values, 2)
    assert labels[:5].unique().numel() == 1 and labels[5:].unique().numel() == 1
    assert labels[0] != labels[-1]
    generator = torch.Generator().manual_seed(0)
    assert gap_statistic_clusters(values, 4, 20, generator) >= 2
    flat = torch.linspace(0.1, 0.2, 8)
    assert gap_statistic_clusters(flat, 4, 20, torch.Generator().manual_seed(0)) == 1


def test_fldetector_removes_a_client_that_breaks_its_own_trajectory(device):
    params = {"window": 4, "max_clusters": 4, "gap_references": 10}
    defence = _build("fldetector", params, 10, 30, device)
    global_params = torch.zeros(30, device=device)
    drift = torch.linspace(1.0, 0.5, 30, device=device)
    generator = torch.Generator().manual_seed(1)
    for round_index in range(1, 16):
        defence.begin_round(round_index, global_params, None)
        noise = 0.01 * torch.randn(10, 30, generator=generator).to(device)
        updates = drift * (1 - 0.02 * round_index) + noise
        updates[3] = 3 * torch.randn(30, generator=generator).to(device)  # inconsistent
        output = defence.aggregate(updates, round_index)
        global_params = global_params + output.update
    assert output.flagged[3]
    assert not output.flagged[[0, 1, 2, 4, 5, 6, 7, 8, 9]].any()
    _same_device(output, device)


def test_custodian_fl_removes_norm_outliers_in_round_one(device):
    updates = _noise(device, 0)
    updates[4] *= 10
    defence = _build("custodian_fl", {"gamma": 0.5, "lam": 0.5}, 10, 50, device)
    defence.begin_round(1, torch.zeros(50, device=device), None)
    output = defence.aggregate(updates, 1)
    assert output.flagged[4]
    _same_device(output, device)


def test_custodian_fl_skips_the_cross_client_check_when_rounds_look_consistent(device):
    global_params = 10 * torch.ones(50, device=device)
    defence = _build("custodian_fl", {"gamma": 0.5, "lam": 0.5}, 10, 50, device)
    defence.begin_round(1, global_params, None)
    defence.aggregate(_noise(device, 0), 1)
    updates = _noise(device, 1)
    updates[4] *= 10  # long, but the models still point the same way
    defence.begin_round(2, global_params, None)
    assert not defence.aggregate(updates, 2).flagged.any()


def test_custodian_fl_checks_clients_after_a_model_turns_around(device):
    global_params = torch.ones(50, device=device)
    defence = _build("custodian_fl", {"gamma": 0.5, "lam": 0.5}, 10, 50, device)
    defence.begin_round(1, global_params, None)
    defence.aggregate(_noise(device, 0, scale=0.05), 1)
    updates = _noise(device, 1, scale=0.05)
    updates[4] = -20 * torch.ones(50, device=device)  # its model now points the other way
    defence.begin_round(2, global_params, None)
    assert defence.aggregate(updates, 2).flagged.nonzero().squeeze(1).tolist() == [4]


def test_composed_drops_flagged_clients_before_the_aggregator(device):
    updates = _spread_norms(device)
    updates[3] *= 20
    params = {
        "detector": {"name": "norm_test", "params": {"threshold": 3.0, "two_sided": False}},
        "aggregator": {"name": "median", "params": {}},
    }
    defence = _build("composed", params, 10, 50, device)
    output = defence.aggregate(updates, 1)
    kept = torch.ones(10, dtype=torch.bool, device=device)
    kept[3] = False
    median = DEFENCES.build("median", {}).aggregate(updates[kept], 1).update
    assert torch.equal(output.update, median)
    assert output.flagged[3]


def test_composed_needs_a_detector_and_refuses_nesting():
    aggregator = {"name": "median", "params": {}}
    with pytest.raises(ConfigError, match="detection decisions"):
        DEFENCES.build("composed", {"detector": aggregator, "aggregator": aggregator}).aggregate(
            torch.ones(3, 2), 1
        )
    nested = {"name": "composed", "params": {"detector": aggregator, "aggregator": aggregator}}
    with pytest.raises(ConfigError, match="nested"):
        DEFENCES.build("composed", {"detector": nested, "aggregator": aggregator})


def test_peer_seeded_baseline_starts_at_the_peer_median(device):
    corrected = torch.tensor([[1.0], [2.0], [9.0]], device=device)
    baseline = ProtectedBaseline(alpha=0.5, freeze_level=2.0, protect=True, from_peers=True)
    baseline.initialise(corrected)
    assert baseline.values.squeeze(1).tolist() == [2.0, 2.0, 2.0]


def test_peer_seeded_baseline_resets_a_client_when_it_freezes(device):
    baseline = ProtectedBaseline(alpha=0.5, freeze_level=2.0, protect=True, from_peers=True)
    baseline.initialise(torch.zeros(3, 1, device=device))
    baseline.values = torch.tensor([[1.0], [3.0], [50.0]], device=device)
    corrected = torch.tensor([[1.0], [3.0], [50.0]], device=device)
    baseline.update(corrected, torch.tensor([0.0, 0.0, 5.0], device=device))
    assert baseline.values.squeeze(1).tolist() == [1.0, 3.0, 2.0]  # median of 1 and 3
    baseline.values[2] = 7.0
    baseline.update(corrected, torch.tensor([0.0, 0.0, 5.0], device=device))
    assert baseline.values[2].item() == 7.0  # reset once, on freezing, not every round


def test_every_new_defence_runs_through_the_harness(write_config, results, device):
    pytest.importorskip("sklearn")
    temporal = {
        "alpha": 0.3, "beta": 0.3, "slack": 3.0, "threshold": 12.0, "freeze_level": 2.0,
        "warmup": 1, "use_common_motion": True, "use_baseline": True, "protect_baseline": True,
        "seed_from_peers": True, "use_persistence": True, "use_peer_calibration": True,
        "use_cusum": True, "graduated_response": True,
    }
    defences = [
        ("dnc",
         {"num_byzantine": 2, "filter_fraction": 1.0, "iterations": 2, "subsample_dims": 50}),
        ("flame", {"noise_level": 0.001}),
        ("foolsgold", {"kappa": 1.0}),
        ("fltrust", {"root_size": 20}),
        ("fldetector", {"window": 2, "max_clusters": 3, "gap_references": 5}),
        ("custodian_fl", {"gamma": 0.5, "lam": 0.5}),
        ("norm_test", {"threshold": 3.0, "two_sided": True}),
        ("per_round_robust_z", {"threshold": 3.0}),
        ("per_client_cusum", {**FEDRR, "calibration_rounds": 2}),
        ("per_client_cusum", {**FEDRR, "calibration_rounds": 2, "statistic": "norm"}),
        ("temporal", temporal),
        ("composed", {
            "detector": {"name": "temporal", "params": temporal},
            "aggregator": {"name": "trimmed_mean", "params": {"trim_fraction": 0.25}},
        }),
    ]
    for name, params in defences:
        path = write_config(
            federation={"num_clients": 8, "rounds": 5},
            attack={"name": "sign_flip", "num_malicious": 2, "start_round": 2, "params": {}},
            defence={"name": name, "params": params},
            runtime={"device": str(device), "deterministic": True},
        )
        summary = json.loads((run_experiment(path, 0) / "summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "completed", name
        assert summary["cost"]["mean_defence_seconds"] >= 0, name
