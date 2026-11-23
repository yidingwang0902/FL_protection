"""Centred clipping. Source: arXiv 2012.10333.

Each update's difference from a centre is clipped to norm `tau` and the clipped
differences are averaged, starting from the previous round's aggregate.

Deviation: the paper relies on momentum kept by each worker. Clients here send
multi-step updates and keep no momentum. `tau` must suit the size of those updates.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("centred_clipping")
class CentredClipping(Defence):
    def __init__(self, *, tau: float, iterations: int) -> None:
        if tau <= 0 or iterations < 1:
            raise ConfigError(f"need tau > 0 and iterations >= 1, got {tau} and {iterations}")
        self.tau = tau
        self.iterations = iterations

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.centre = torch.zeros(dim, device=device)

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        centre = self.centre
        for _ in range(self.iterations):
            differences = updates - centre
            norms = differences.norm(dim=1, keepdim=True).clamp(min=1e-12)
            centre = centre + (differences * (self.tau / norms).clamp(max=1.0)).mean(dim=0)
        self.centre = centre
        return DefenceOutput(update=centre)
