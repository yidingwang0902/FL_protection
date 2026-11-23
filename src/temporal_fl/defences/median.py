"""Coordinate-wise median. Source: arXiv 1803.01498."""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.federation.updates import coordinate_median
from temporal_fl.registry import DEFENCES


@DEFENCES.register("median")
class Median(Defence):
    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        return DefenceOutput(update=coordinate_median(updates))
