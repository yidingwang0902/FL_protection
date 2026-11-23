"""Ramp then hold: ramp to a set round, then stop moving.

The offset grows for `hold_after` attack rounds and then stays constant. A hold that
would never begin within the run is rejected, because the attack would silently
become a plain linear ramp.
"""

from __future__ import annotations

from temporal_fl.attacks.linear_ramp import LinearRamp
from temporal_fl.registry import ATTACKS, ConfigError


@ATTACKS.register("ramp_hold")
class RampHold(LinearRamp):
    def __init__(self, *, ramp: float, honest_weight: float, hold_after: int) -> None:
        super().__init__(ramp=ramp, honest_weight=honest_weight)
        if hold_after < 1:
            raise ConfigError(f"hold_after must be at least 1, got {hold_after}")
        self.hold_after = hold_after

    def check_config(self, num_malicious: int, start_round: int, rounds: int) -> None:
        attack_rounds = rounds - start_round + 1
        if self.hold_after >= attack_rounds:
            raise ConfigError(
                f"hold_after={self.hold_after} never takes effect in {attack_rounds} attack rounds"
            )

    def offset_steps(self) -> int:
        return min(self.steps_taken, self.hold_after)
