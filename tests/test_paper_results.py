"""Checks for the denominators and observation windows used in the paper reports."""

import runpy

import pytest

from temporal_fl.analysis.participation import client_histories
from temporal_fl.paths import REPO_ROOT


report = runpy.run_path(str(REPO_ROOT / "scripts/analysis/paper_results.py"))


def test_first_flag_and_post_warmup_streak_use_different_windows():
    weights = [[0, 1], [1, 1], [0, 1], [.25, 0], [0, 0]]
    records = [{"round": t, "trust": w, "flagged": [v == 0 for v in w]}
               for t, w in enumerate(weights, 4)]
    recovered, persistent = client_histories(records, 2)
    assert recovered == {"client": 0, "scored_rounds": 3, "first_flag": 4,
                         "first_zero_after_warmup": 6, "zero_rounds": 2,
                         "longest_zero_streak": 1, "zero_from_first_to_end": False}
    assert persistent["longest_zero_streak"] == 2
    assert persistent["zero_from_first_to_end"]
    records[-1]["flagged"][0] = False
    with pytest.raises(ValueError, match="Inconsistent trust"):
        list(client_histories(records, 2))


def test_pooled_exclusions_and_diverged_endpoint():
    base = dict(partition="iid", alpha=None, condition="none", method="temporal",
                status="completed", final_accuracy=.8, shared_accuracy=.7, honest_updates=40,
                honest_zero_updates=4, honest_ever_excluded=2, honest_continuously_excluded_to_end=1)
    other = {**base, "honest_zero_updates": 8}
    summary, = report["summary_rows"]([base, other])
    assert summary["honest_zero_pct"] == 15
    assert summary["honest_ever_excluded"] == 4
    summary, = report["summary_rows"]([base, {**other, "status": "diverged", "final_accuracy": None}])
    assert (summary["planned"], summary["completed"], summary["diverged"]) == (2, 1, 1)
    assert summary["mean_final_accuracy_pct"] == 80
    assert summary["mean_shared_accuracy_pct"] == 70
    assert "honest_zero_pct" not in summary
