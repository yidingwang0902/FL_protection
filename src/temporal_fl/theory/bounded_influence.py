"""Largest model shift an undetected attacker can cause.

Exact part, about the CUSUM stage alone: a client is never flagged in rounds 1..T if
and only if its score stays below the threshold. Because `S_t >= sum over the last k
rounds of (z - slack)` for every window of k rounds, an unflagged client satisfies
`sum over any window of (z - slack) < threshold`. Its total evidence over T rounds is
therefore below `slack * T + threshold` (`evidence_budget`). The budget per round
tends to the slack: a patient attacker is limited to evidence just under the slack.

Working bound, under stated assumptions: suppose an attacker's evidence is `z = c *
||offset||`, where the offset is its deviation from an honest update along a fixed
direction and `c` is the conversion from update norm to evidence, measured on clean
runs. With m of n clients attacking at full trust in a mean aggregate, the global
model moves by at most `(m / n) * evidence_budget / c` over T rounds
(`max_undetected_shift`). This is a sketch for the theory step, not a result: it
ignores the persistence EMA, the peer calibration and graduated trust.
"""

from __future__ import annotations


def evidence_budget(slack: float, threshold: float, rounds: int) -> float:
    """Largest total evidence an unflagged client can submit over `rounds` rounds."""
    return slack * rounds + threshold


def max_undetected_shift(
    num_clients: int,
    num_malicious: int,
    slack: float,
    threshold: float,
    rounds: int,
    evidence_per_norm: float,
) -> float:
    """Working bound on the global model shift, under the assumptions in the docstring."""
    if evidence_per_norm <= 0:
        raise ValueError(f"evidence_per_norm must be positive, got {evidence_per_norm}")
    total_offset = evidence_budget(slack, threshold, rounds) / evidence_per_norm
    return num_malicious / num_clients * total_offset
