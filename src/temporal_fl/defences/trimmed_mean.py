"""Coordinate-wise trimmed mean. Source: arXiv 1803.01498.

For each coordinate, the largest and smallest `trim_fraction` of values are removed
and the rest are averaged.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("trimmed_mean")
class TrimmedMean(Defence):
    def __init__(self, *, trim_fraction: float) -> None:
        if not 0 <= trim_fraction < 0.5:
            raise ConfigError(f"trim_fraction must be within 0..0.5, got {trim_fraction}")
        self.trim_fraction = trim_fraction

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        count = len(updates)
        trim = int(self.trim_fraction * count)
        ordered = updates.sort(dim=0).values
        return DefenceOutput(update=ordered[trim : count - trim].mean(dim=0))
