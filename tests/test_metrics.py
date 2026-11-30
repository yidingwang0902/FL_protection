"""Metric definitions on hand-worked examples."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from temporal_fl.analysis.tables import by_partition, defence_label, stealth_table
from temporal_fl.metrics.detection import detection_summary, roc_auc
from temporal_fl.metrics.stealth import audit_round, stealth_summary
from temporal_fl.metrics.utility import evaluate


class FixedLogits(nn.Module):
    """Returns the input as logits."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_accuracy_and_loss_by_hand(device):
    logits = torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 10.0]], device=device)
    labels = torch.tensor([0, 0, 0, 0], device=device)
    result = evaluate(FixedLogits(), logits, labels, batch_size=3)
    # Tied logits count as class 0, so three of the four are correct.
    assert result["test_accuracy"] == 0.75
    expected_loss = (math.log(2) + 2 * math.log(1 + math.exp(-10)) + math.log(1 + math.exp(10))) / 4
    assert math.isclose(result["test_loss"], expected_loss, rel_tol=1e-4)


def test_batch_size_does_not_change_the_result(device):
    logits = torch.randn(20, 3, device=device)
    labels = torch.randint(3, (20,), device=device)
    one = evaluate(FixedLogits(), logits, labels, batch_size=1)
    many = evaluate(FixedLogits(), logits, labels, batch_size=7)
    assert one["test_accuracy"] == many["test_accuracy"]
    assert math.isclose(one["test_loss"], many["test_loss"], rel_tol=1e-5)


def _round(number: int, flagged: list[int], scores: list[float]) -> dict:
    return {
        "round": number,
        "flagged": [client in flagged for client in range(len(scores))],
        "scores": scores,
    }


def test_detection_by_hand():
    records = [
        _round(1, [], [0.0, 0.0, 0.0, 0.0]),
        _round(2, [], [5.0, 1.0, 0.0, 0.0]),
        _round(3, [0], [12.0, 2.0, 0.0, 0.0]),
        _round(4, [0, 2], [13.0, 3.0, 12.0, 0.0]),
    ]
    summary = detection_summary(records, malicious=[0, 1], onset=2)
    assert summary["tpr"] == 0.5
    assert summary["fpr"] == 0.5
    assert summary["mean_delay"] == 1
    assert summary["first_false_alarm"] == 4
    # Peaks: attackers 13 and 3, honest 12 and 0. Three of four pairs are ordered correctly.
    assert summary["roc_auc"] == 0.75
    # From onset (rounds 2 to 4) attackers are flagged 2 of 6 times; honest 1 of 8 in all.
    assert summary["attacker_flag_rate"] == pytest.approx(2 / 6)
    assert summary["honest_flag_rate"] == pytest.approx(1 / 8)


def test_attacker_flagged_before_onset_is_not_a_detection():
    records = [_round(1, [0], [20.0, 0.0, 0.0]), _round(2, [], [0.0, 0.0, 0.0])]
    assert detection_summary(records, malicious=[0], onset=2)["tpr"] == 0.0


def test_clean_run_computes_fpr_over_all_clients():
    records = [_round(1, [3], [0.0, 0.0, 0.0, 15.0])]
    summary = detection_summary(records, malicious=[], onset=None)
    assert summary["fpr"] == 0.25
    assert summary["tpr"] is None
    assert summary["roc_auc"] is None


def test_early_divergence_preserves_observed_honest_flags():
    records = [{**_round(1, [1], [1.0, 2.0]), "diverged": True}]
    summary = detection_summary(records, malicious=[0], onset=7)
    assert summary["honest_flag_rate"] == 1
    assert all(summary[key] is None for key in ("tpr", "roc_auc", "mean_delay", "attacker_flag_rate",
                                               "tpr_first_20_active_rounds", "honest_flag_rate_from_round_6"))


def test_pause_is_scored_separately_from_active_exposure():
    records = [
        {**_round(i, [0] if i in (5, 6) else [], [0.0, 1.0]), "attack_active": i not in (5, 6)}
        for i in range(1, 24)
    ]
    summary = detection_summary(records, malicious=[0], onset=2)
    assert summary["tpr"] == summary["tpr_first_20_active_rounds"] == summary["attacker_flag_rate"] == 0
    assert summary["pause"]["flag_rate"] == 1
    assert summary["pause"]["flagged_entering"] == 0
    assert summary["pause"]["restart_flag_rate"] == 0


def test_honest_flag_streak_requires_consecutive_scored_rounds():
    records = [_round(i, [0], [1.0, 0.0]) for i in (4, 5, 6, 7, 9)]
    summary = detection_summary(records, [], None)
    assert summary["honest_flag_rate_from_round_6"] == 0.5
    assert summary["longest_honest_flag_streak_from_round_6"] == 2


def test_aggregator_gives_no_detection_summary():
    assert detection_summary([{"round": 1}], malicious=[0], onset=1) is None


def test_roc_auc_counts_ties_as_half():
    assert roc_auc([1.0], [1.0]) == 0.5
    assert roc_auc([2.0], [1.0]) == 1.0
    assert roc_auc([], [1.0]) is None


def test_stealth_percentiles_for_an_obvious_outlier(device):
    generator = torch.Generator().manual_seed(0)
    updates = (1 + 0.1 * torch.randn(10, 50, generator=generator)).to(device)
    updates[0] = -20.0
    audit = audit_round(updates, [0])
    assert audit["norm"] == [100.0]
    assert audit["cosine"] == [0.0]
    assert audit["krum"] == [100.0]


def test_stealth_treats_a_copy_of_an_honest_client_as_ordinary(device):
    generator = torch.Generator().manual_seed(1)
    updates = (1 + 0.5 * torch.randn(12, 200, generator=generator)).to(device)
    audit = audit_round(updates, [0])
    assert 0 < audit["norm"][0] < 100


def test_stealth_summary_by_hand():
    first = {"norm": [50.0, 100.0], "cosine": [50.0, 50.0], "krum": [0.0, 50.0]}
    second = {"norm": [50.0, 50.0], "cosine": [0.0, 50.0], "krum": [100.0, 50.0]}
    records = [{"round": 1, "stealth": first}, {"round": 2, "stealth": second}, {"round": 3}]
    summary = stealth_summary(records)
    assert summary["norm_inside"] == 0.75
    assert summary["cosine_inside"] == 0.75
    assert summary["krum_inside"] == 0.75
    assert summary["all_inside"] == 0.5


def test_no_audit_gives_no_stealth_summary():
    assert stealth_summary([{"round": 1}]) is None


def test_temporal_variants_get_separate_table_labels():
    frozen = {"defence": {"name": "temporal", "params": {"alpha": 0.3, "protect_baseline": True}}}
    slow = {"defence": {"name": "temporal", "params": {"alpha": 0.02, "protect_baseline": False}}}
    assert defence_label(frozen) != defence_label(slow)
    assert defence_label({"defence": {"name": "median", "params": {}}}) == "median"


def _run_on(partition: dict, defence: str = "fedavg", inside: float = 0.5) -> dict:
    keys = ("norm_inside", "cosine_inside", "krum_inside", "all_inside")
    return {
        "config": {
            "federation": {"partition": partition},
            "attack": {"name": "ipm", "num_malicious": 4, "start_round": 6, "params": {}},
            "defence": {"name": defence, "params": {}},
        },
        "summary": {"stealth": dict.fromkeys(keys, inside)},
    }


def test_partitions_are_never_pooled_in_tables():
    mild = {"name": "dirichlet", "params": {"alpha": 0.5, "min_samples": 256}}
    strong = {"name": "dirichlet", "params": {"alpha": 0.1, "min_samples": 256}}
    iid = {"name": "iid", "params": {"min_samples": 1}}
    groups = by_partition([_run_on(mild), _run_on(strong), _run_on(iid), _run_on(mild)])
    assert {label: len(runs) for label, runs in groups.items()} == {
        "dirichlet(alpha=0.1)": 1,
        "dirichlet(alpha=0.5)": 2,
        "iid": 1,
    }


def test_stealth_table_reads_only_unfiltered_runs():
    iid = {"name": "iid", "params": {"min_samples": 1}}
    table = stealth_table([_run_on(iid, "fedavg", 0.25), _run_on(iid, "median", 0.75)])
    assert "0.25" in table
    assert "0.50" not in table
    assert "0.75" not in table
