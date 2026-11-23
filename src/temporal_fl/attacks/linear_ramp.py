"""Linear ramp: a poison offset that grows every round.

Each attacker submits `honest_weight * honest + offset`. The offset points along one
fixed random direction shared by all attackers, and its norm grows by `ramp` per
attack round. This is the dissertation's attack with `honest_weight` 0.5. The offset
soon outgrows honest updates, so it is kept as a reference that is NOT stealthy.
"""

from __future__ import annotations

import torch

from temporal_fl.attacks.base import Attack, AttackContext, random_signs
from temporal_fl.registry import ATTACKS, ConfigError


@ATTACKS.register("linear_ramp")
class LinearRamp(Attack):
    def __init__(self, *, ramp: float, honest_weight: float) -> None:
        if ramp <= 0:
            raise ConfigError(f"ramp must be positive, got {ramp}")
        if not 0 <= honest_weight <= 1:
            raise ConfigError(f"honest_weight must be within 0..1, got {honest_weight}")
        self.ramp = ramp
        self.honest_weight = honest_weight
        self.steps_taken = 0

    def setup(self, num_clients: int, dim: int, device: torch.device, seed: int) -> None:
        super().setup(num_clients, dim, device, seed)
        self.direction = random_signs(dim, seed, device) / dim**0.5

    def offset_steps(self) -> int:
        return self.steps_taken

    def craft(self, context: AttackContext) -> torch.Tensor:
        self.steps_taken += 1
        offset = self.ramp * self.offset_steps() * self.direction
        return self.honest_weight * context.own_updates + offset
