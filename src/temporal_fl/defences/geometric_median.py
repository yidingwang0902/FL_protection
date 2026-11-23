"""RFA geometric median. Source: arXiv 1912.13445.

Smoothed Weiszfeld iterations, starting from the mean.

Deviations: clients are weighted equally, for the reason given in fedavg.py, and the
paper's secure aggregation protocol is not simulated, because it does not change the
result.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("geometric_median")
class GeometricMedian(Defence):
    def __init__(self, *, iterations: int, smoothing: float) -> None:
        if iterations < 1 or smoothing <= 0:
            raise ConfigError(
                f"need iterations >= 1 and smoothing > 0, got {iterations} and {smoothing}"
            )
        self.iterations = iterations
        self.smoothing = smoothing

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        estimate = updates.mean(dim=0)
        for _ in range(self.iterations):
            weights = 1 / (updates - estimate).norm(dim=1).clamp(min=self.smoothing)
            estimate = (weights.unsqueeze(1) * updates).sum(dim=0) / weights.sum()
        return DefenceOutput(update=estimate)
