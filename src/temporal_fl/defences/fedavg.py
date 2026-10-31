"""FedAvg, the undefended reference.

Deviation from McMahan et al. (2017): clients are weighted equally rather than by
sample count. Sample counts are self-reported, so a malicious client could inflate
its own weight, and equal weights match the robust aggregators we compare against.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.registry import DEFENCES


@DEFENCES.register("fedavg")
class FedAvg(Defence):
    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        return DefenceOutput(update=updates.mean(dim=0))
