"""Stage 3: directional persistence (EMA of the residual) on a common frozen scale.

A direction that repeats survives the average, while honest noise cancels. The scale
is shared by all clients and fixed at round 1, so no client can inflate its own. With
this stage switched off, the statistic is the size of this round's residual alone.
"""

from __future__ import annotations

import torch

_MINIMUM_SCALE = 1e-3


class Persistence:
    def __init__(self, beta: float, enabled: bool) -> None:
        self.beta = beta
        self.enabled = enabled

    def initialise(self, corrected: torch.Tensor) -> None:
        self.drift = torch.zeros_like(corrected)
        self.scale = corrected.norm(dim=1).median().clamp(min=_MINIMUM_SCALE)

    def step(self, residual: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return residual.norm(dim=1) / self.scale
        self.drift = (1 - self.beta) * self.drift + self.beta * residual
        return self.drift.norm(dim=1) / self.scale
