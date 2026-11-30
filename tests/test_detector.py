"""Each detector stage, and that each ablation switch changes behaviour."""

from __future__ import annotations

import pytest
import torch

from temporal_fl.detector.common_motion import remove_common_motion
from temporal_fl.detector.cusum import Cusum
from temporal_fl.detector.peer_calibration import robust_z
from temporal_fl.detector.persistence import Persistence
from temporal_fl.detector.protected_baseline import ProtectedBaseline
from temporal_fl.detector.response import trust_from_scores
from temporal_fl.detector.temporal_detector import TemporalDetector
from temporal_fl.registry import ConfigError

SETTINGS = {
    "alpha": 0.3,
    "beta": 0.3,
    "slack": 3.0,
    "threshold": 12.0,
    "freeze_level": 2.0,
    "warmup": 5,
    "use_common_motion": True,
    "use_baseline": True,
    "protect_baseline": True,
    "seed_from_peers": False,
    "use_persistence": True,
    "use_peer_calibration": True,
    "use_cusum": True,
    "graduated_response": True,
}
NUM_CLIENTS, DIM, ROUNDS = 20, 2000, 30
ATTACKER = 0


def _updates(round_index: int, device: torch.device, drift: float = 0.0) -> torch.Tensor:
    """Honest noise around a shared direction, plus a fixed drift for client 0."""
    generator = torch.Generator().manual_seed(round_index)
    noise = torch.randn(NUM_CLIENTS, DIM, generator=generator).to(device)
    updates = 1.0 + noise
    updates[ATTACKER] += drift
    return updates


def _run(device: torch.device, drift: float, start: int = 7, **changes):
    detector = TemporalDetector(**{**SETTINGS, **changes})
    detector.setup(NUM_CLIENTS, DIM, device)
    results = []
    for round_index in range(1, ROUNDS + 1):
        active = drift if round_index >= start else 0.0
        results.append(detector.step(_updates(round_index, device, active), round_index))
    return results


def test_common_motion_removes_the_shared_step(device):
    updates = torch.tensor([[1.0, 5.0], [2.0, 5.0], [9.0, 5.0]], device=device)
    expected = torch.tensor([[-1.0, 0.0], [0.0, 0.0], [7.0, 0.0]], device=device)
    assert torch.equal(remove_common_motion(updates), expected)


def test_baseline_tracks_clients_until_they_are_frozen(device):
    baseline = ProtectedBaseline(alpha=0.5, freeze_level=2.0, protect=True, from_peers=False)
    baseline.initialise(torch.zeros(2, 1, device=device))
    baseline.update(torch.ones(2, 1, device=device), torch.tensor([1.0, 3.0], device=device))
    assert baseline.values.squeeze(1).tolist() == [0.5, 0.0]


def test_unprotected_baseline_follows_a_suspicious_client(device):
    baseline = ProtectedBaseline(alpha=0.5, freeze_level=2.0, protect=False, from_peers=False)
    baseline.initialise(torch.zeros(2, 1, device=device))
    baseline.update(torch.ones(2, 1, device=device), torch.tensor([1.0, 3.0], device=device))
    assert baseline.values.squeeze(1).tolist() == [0.5, 0.5]


def test_persistence_keeps_repeats_and_cancels_alternation(device):
    start = torch.ones(2, 1, device=device) * 2  # scale 2
    repeated = Persistence(beta=0.5, enabled=True)
    repeated.initialise(start)
    alternating = Persistence(beta=0.5, enabled=True)
    alternating.initialise(start)
    step = torch.ones(2, 1, device=device)
    for index in range(10):
        steady = repeated.step(step)
        wobbling = alternating.step(step * (-1) ** index)
    assert steady[0] > 2 * wobbling[0]


def test_persistence_scale_stays_fixed_after_round_one(device):
    persistence = Persistence(beta=0.5, enabled=True)
    persistence.initialise(torch.ones(3, 1, device=device))
    persistence.step(100 * torch.ones(3, 1, device=device))
    assert persistence.scale.item() == 1.0


def test_robust_z_by_hand(device):
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 100.0], device=device)
    # median 3, MAD 1
    assert robust_z(values)[4].item() == pytest.approx(97 / 1.4826, rel=1e-5)


def test_robust_z_ignores_identical_peers(device):
    assert torch.equal(robust_z(torch.zeros(4, device=device)), torch.zeros(4, device=device))


def test_cusum_accumulates_above_slack_and_forgives_below(device):
    cusum = Cusum(slack=3.0, enabled=True)
    cusum.initialise(torch.zeros(1, device=device))
    trace = [cusum.step(torch.tensor([z], device=device)).item() for z in (5.0, 5.0, 0.0, 0.0, 0.0)]
    assert trace == [2.0, 4.0, 1.0, 0.0, 0.0]


def test_memoryless_switch_keeps_only_this_round(device):
    cusum = Cusum(slack=3.0, enabled=False)
    cusum.initialise(torch.zeros(1, device=device))
    assert [cusum.step(torch.tensor([5.0], device=device)).item() for _ in range(3)] == [2.0] * 3


def test_response_by_hand(device):
    scores = torch.tensor([0.0, 6.0, 12.0, 24.0], device=device)
    graduated = trust_from_scores(scores, threshold=12.0, graduated=True)
    hard = trust_from_scores(scores, threshold=12.0, graduated=False)
    assert graduated.tolist() == [1.0, 0.5, 0.0, 0.0]
    assert hard.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_catches_persistent_drift_and_spares_honest_clients(device):
    results = _run(device, drift=0.3)
    assert results[-1].flagged[ATTACKER]
    assert results[-1].trust[ATTACKER] == 0
    assert not results[-1].flagged[1:].any()


def test_quiet_run_flags_nobody(device):
    assert not any(result.flagged.any() for result in _run(device, drift=0.0))


def test_warm_up_trusts_everyone_while_scores_build(device):
    results = _run(device, drift=0.5, start=2, warmup=10)
    assert all(result.trust.eq(1).all() for result in results[:10])
    assert not any(result.flagged.any() for result in results[:10])
    assert results[9].scores[ATTACKER] > 0


def test_evidence_clears_after_the_attacker_stops(device):
    detector = TemporalDetector(**SETTINGS)
    detector.setup(NUM_CLIENTS, DIM, device)
    for round_index in range(1, 21):
        drift = 0.3 if 7 <= round_index <= 10 else 0.0
        result = detector.step(_updates(round_index, device, drift), round_index)
    assert result.trust[1:].eq(1).all()


def test_peer_seeded_candidate_on_the_three_reference_fixtures(device):
    quiet = _run(device, drift=0.0, seed_from_peers=True)
    assert not any(result.flagged.any() for result in quiet)
    persistent = _run(device, drift=0.3, seed_from_peers=True)[-1]
    assert persistent.flagged[ATTACKER] and persistent.trust[ATTACKER] == 0
    assert not persistent.flagged[1:].any()
    detector = TemporalDetector(**{**SETTINGS, "seed_from_peers": True})
    detector.setup(NUM_CLIENTS, DIM, device)
    for round_index in range(1, 21):
        drift = 0.3 if 7 <= round_index <= 10 else 0.0
        result = detector.step(_updates(round_index, device, drift), round_index)
    assert result.trust[1:].eq(1).all()


@pytest.mark.parametrize(
    "switch",
    [
        "use_common_motion",
        "use_baseline",
        "protect_baseline",
        "use_persistence",
        "use_peer_calibration",
        "use_cusum",
    ],
)
def test_each_stage_switch_changes_the_scores(device, switch):
    full = _run(device, drift=0.3)[-1].scores
    without = _run(device, drift=0.3, **{switch: False})[-1].scores
    assert not torch.equal(full, without)


def test_response_switch_changes_trust(device):
    # A threshold this high keeps scores in the range where the two responses differ.
    graduated = _run(device, drift=3.0, threshold=1e5, graduated_response=True)[-1]
    hard = _run(device, drift=3.0, threshold=1e5, graduated_response=False)[-1]
    assert graduated.trust[ATTACKER] < 1
    assert hard.trust[ATTACKER] == 1


def test_inconsistent_settings_are_rejected():
    with pytest.raises(ConfigError, match="freeze_level"):
        TemporalDetector(**{**SETTINGS, "freeze_level": 20.0})
    with pytest.raises(ConfigError, match="alpha"):
        TemporalDetector(**{**SETTINGS, "alpha": 0.0})
