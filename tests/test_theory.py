"""Analytical results agree with simulation and with published values."""

from __future__ import annotations

import math

import pytest

from temporal_fl.theory.bounded_influence import evidence_budget, max_undetected_shift
from temporal_fl.theory.detection_delay import constant_shift_delay, ramp_delay
from temporal_fl.theory.false_alarm import (
    fedrr_threshold,
    siegmund_arl,
    simulate_arl,
    system_arl,
)


def test_siegmund_arl_matches_the_simulated_cusum():
    approximate = siegmund_arl(0.0, slack=0.5, threshold=4.0)
    simulated = simulate_arl(0.5, 4.0, num_clients=1, runs=300, max_rounds=20000, seed=0)
    assert simulated == pytest.approx(approximate, rel=0.15)


def test_siegmund_arl_with_no_drift_is_b_squared():
    assert siegmund_arl(0.5, 0.5, 4.0) == pytest.approx((4.0 + 1.166) ** 2)


def test_more_clients_mean_an_earlier_first_false_alarm():
    assert system_arl(3.0, 12.0, 20) == pytest.approx(siegmund_arl(0.0, 3.0, 12.0) / 20)


def test_fedrr_threshold_reproduces_the_paper_for_five_clients():
    # Paper: d 0.5 gives H 3.28 for ARL 30 with 5 clients. A short simulation, so loose.
    found = fedrr_threshold(0.5, 30, 5, runs=300, max_rounds=2000, seed=0, tolerance=0.05)
    assert found == pytest.approx(3.28, abs=0.3)


def test_ramp_delay_by_hand():
    # rate 1, slack 3: excesses 0, 0, 0, 1, 2, 3, 4, 5 give totals 0, 0, 0, 1, 3, 6, 10, 15.
    assert ramp_delay(1.0, slack=3.0, threshold=12.0) == 8
    assert ramp_delay(0.0, slack=3.0, threshold=12.0) is None


def test_constant_shift_below_the_slack_is_never_detected_on_average():
    assert constant_shift_delay(2.0, slack=3.0, threshold=12.0) == math.inf
    fast = constant_shift_delay(10.0, slack=3.0, threshold=12.0)
    slow = constant_shift_delay(4.0, slack=3.0, threshold=12.0)
    assert fast < slow


def test_evidence_budget_and_working_bound():
    assert evidence_budget(3.0, 12.0, 10) == 42.0
    assert max_undetected_shift(20, 4, 3.0, 12.0, 10, evidence_per_norm=2.0) == pytest.approx(4.2)
    with pytest.raises(ValueError):
        max_undetected_shift(20, 4, 3.0, 12.0, 10, evidence_per_norm=0.0)
