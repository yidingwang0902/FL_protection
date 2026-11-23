"""Expected rounds to detection as a function of attack rate and detector parameters.

Two attack shapes, both stated in units of the detector's evidence `z`:

- Constant shift: z is N(mu, 1) every round from onset. With `mu > slack`, the delay
  is Siegmund's ARL with `delta = mu - slack` (see `false_alarm.siegmund_arl`), about
  `(threshold + 1.166) / (mu - slack)` for a large threshold.
- Ramp: z grows by `rate` per round, `z_t = rate * t`, with no noise. The delay is the
  first T with `sum over t <= T of max(0, rate * t - slack) >= threshold`, which
  `ramp_delay` computes exactly.

Warm-up is not included: add `max(0, warmup - onset + 1)` rounds where it applies.
How update-space offsets map to z depends on the statistic and must be measured.
"""

from __future__ import annotations

import math

from temporal_fl.theory.false_alarm import siegmund_arl


def constant_shift_delay(mean: float, slack: float, threshold: float) -> float:
    if mean <= slack:
        return math.inf
    return siegmund_arl(mean, slack, threshold)


def ramp_delay(
    rate: float, slack: float, threshold: float, max_rounds: int = 100_000
) -> int | None:
    """First round at which a noiseless ramp's CUSUM reaches the threshold, or None."""
    if rate <= 0:
        return None
    total = 0.0
    for round_index in range(1, max_rounds + 1):
        total = max(0.0, total + rate * round_index - slack)
        if total >= threshold:
            return round_index
    return None
