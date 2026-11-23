"""Bounded drift: honest update plus a fixed-size step in one direction, every round.

Each attacker submits its honest update plus `epsilon * sigma * s`. Here `sigma` is the
spread per coordinate, estimated from the attackers' own honest updates, and `s` is a
fixed random sign vector. The step never grows, so no round is unusual by much, but
the same direction repeats and adds up. Keeping each attacker's own honest update
preserves normal client-to-client variation.
"""

from __future__ import annotations

import torch

from temporal_fl.attacks.base import (
    Attack,
    AttackContext,
    own_statistics,
    random_signs,
    require_collusion,
)
from temporal_fl.registry import ATTACKS, ConfigError


@ATTACKS.register("bounded_drift")
class BoundedDrift(Attack):
    def __init__(self, *, epsilon: float) -> None:
        if epsilon <= 0:
            raise ConfigError(f"epsilon must be positive, got {epsilon}")
        self.epsilon = epsilon

    def check_config(self, num_malicious: int, start_round: int, rounds: int) -> None:
        require_collusion(num_malicious, "bounded_drift")

    def setup(self, num_clients: int, dim: int, device: torch.device, seed: int) -> None:
        super().setup(num_clients, dim, device, seed)
        self.signs = random_signs(dim, seed, device)

    def craft(self, context: AttackContext) -> torch.Tensor:
        _, sigma = own_statistics(context.own_updates)
        return context.own_updates + self.epsilon * sigma * self.signs
