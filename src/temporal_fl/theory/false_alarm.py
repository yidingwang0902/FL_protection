"""Average run length to a false alarm as a function of slack and threshold.

For one client whose evidence is independent N(mu, 1) each round, the one-sided CUSUM
`S = max(0, S + z - slack)` alarms at `S >= threshold`. Siegmund's approximation of
its average run length (ARL) is

    ARL = (exp(-2 * delta * b) + 2 * delta * b - 1) / (2 * delta^2),  delta = mu - slack,

with `b = threshold + 1.166` and `ARL = b^2` when `delta = 0`. With no attack `mu = 0`,
which gives the in-control ARL. With n clients monitored at once, the first false
alarm on any of them comes after about ARL / n rounds, if the clients are independent.

The detector's evidence is a robust z across clients of a persistence statistic, so it
is neither exactly normal nor independent across rounds. `simulate_arl` checks the
approximation on the real `Cusum` stage with Gaussian evidence; the real evidence must
be checked on clean runs.

`fedrr_threshold` reproduces FedRR's Algorithm 3 (arXiv 2310.01537): the threshold for
a target ARL found by bisection, simulating within-round rank statistics. With the
reference d subtracted in full it matches the paper's thresholds for 5 clients
(3.84, 3.28 and 2.77 for d 0.4, 0.5 and 0.6) to within 0.06.
"""

from __future__ import annotations

import math

import torch

from temporal_fl.detector.cusum import Cusum

_SIEGMUND_CORRECTION = 1.166


def siegmund_arl(mean: float, slack: float, threshold: float) -> float:
    delta = mean - slack
    b = threshold + _SIEGMUND_CORRECTION
    if abs(delta) < 1e-12:
        return b * b
    return (math.exp(-2 * delta * b) + 2 * delta * b - 1) / (2 * delta * delta)


def system_arl(slack: float, threshold: float, num_clients: int) -> float:
    """Rounds to the first false alarm on any of `num_clients` independent clients."""
    return siegmund_arl(0.0, slack, threshold) / num_clients


def simulate_arl(
    slack: float, threshold: float, num_clients: int, runs: int, max_rounds: int, seed: int
) -> float:
    """Mean rounds to the first alarm on any client, with N(0, 1) evidence.

    Runs that reach `max_rounds` without an alarm count as `max_rounds`, so the result
    is a lower bound when the ARL is close to `max_rounds`.
    """
    generator = torch.Generator().manual_seed(seed)
    lengths = []
    for _ in range(runs):
        cusum = Cusum(slack, enabled=True)
        cusum.initialise(torch.zeros(num_clients))
        length = max_rounds
        for round_index in range(1, max_rounds + 1):
            if (cusum.step(torch.randn(num_clients, generator=generator)) >= threshold).any():
                length = round_index
                break
        lengths.append(length)
    return sum(lengths) / runs


def fedrr_threshold(
    reference: float,
    target_arl: float,
    num_clients: int,
    runs: int,
    max_rounds: int,
    seed: int,
    tolerance: float = 0.01,
) -> float:
    """FedRR's control limit: bisection on H until the simulated ARL meets the target."""
    normal = torch.distributions.Normal(0.0, 1.0)

    def run_length(limit: float) -> float:
        generator = torch.Generator().manual_seed(seed)
        lengths = []
        for _ in range(runs):
            scores = torch.zeros(num_clients)
            length = max_rounds
            for round_index in range(1, max_rounds + 1):
                ranks = torch.randperm(num_clients, generator=generator).float() + 1
                uniform = torch.rand(num_clients, generator=generator)
                z = normal.icdf(((ranks - uniform) / num_clients).clamp(1e-6, 1 - 1e-6))
                scores = (scores + z - reference).clamp(min=0.0)
                if scores.max() > limit:
                    length = round_index
                    break
            lengths.append(length)
        return sum(lengths) / runs

    low, high = 0.0, 1.0
    while run_length(high) < target_arl:
        high *= 2
    while high - low > tolerance:
        middle = (low + high) / 2
        low, high = (middle, high) if run_length(middle) < target_arl else (low, middle)
    return high
