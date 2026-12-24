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
                         "longest_zero_streak": 1, "zero_from_first_to_end": False,
                         "first_return_round": 7, "rounds_to_return": 1,
                         "first_relapse_round": 8, "final_positive_streak": 0}
    assert persistent["longest_zero_streak"] == 2
    assert persistent["zero_from_first_to_end"]
    records[-1]["flagged"][0] = False
    with pytest.raises(ValueError, match="Inconsistent trust"):
        list(client_histories(records, 2))


@pytest.mark.parametrize(
    "trust, expected",
    [
        ([], (None, None, None, None, 0)),
        ([1, .4, 1], (None, None, None, None, 3)),
        ([1, 0], (7, None, None, None, 0)),
        ([0, 0, 0], (6, None, None, None, 0)),
        ([0, 0, .1], (6, 8, 2, None, 1)),
        ([0, .5, 0, 1, 1], (6, 7, 1, 8, 2)),
        ([0, 1, 0, 1, 0], (6, 7, 1, 8, 0)),
    ],
)
def test_recovery_is_relative_to_first_scored_zero(trust, expected):
    records = [{"round": t, "trust": [x], "flagged": [x == 0]}
               for t, x in enumerate([0, *trust], start=5)]
    history, = client_histories(records, 1)
    assert history["first_flag"] == 5
    keys = ("first_zero_after_warmup", "first_return_round", "rounds_to_return",
            "first_relapse_round", "final_positive_streak")
    assert tuple(history[k] for k in keys) == expected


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
