"""Memoryless per-round norm outlier test.

Each round, a client is flagged if the robust z-score (median and MAD across clients)
of its update norm exceeds `threshold`, or with `two_sided` if its absolute value
does. The aggregate is the mean of the unflagged updates. Nothing is remembered
between rounds, so this is the "no temporal evidence" reference.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput, mean_of_kept
from temporal_fl.detector.peer_calibration import robust_z
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("norm_test")
class NormTest(Defence):
    def __init__(self, *, threshold: float, two_sided: bool) -> None:
        if threshold <= 0:
            raise ConfigError(f"threshold must be positive, got {threshold}")
        self.threshold = threshold
        self.two_sided = two_sided

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        z = robust_z(updates.norm(dim=1))
        scores = z.abs() if self.two_sided else z
        flagged = scores > self.threshold
        return DefenceOutput(
            update=mean_of_kept(updates, ~flagged),
            trust=(~flagged).float(),
            scores=scores,
            flagged=flagged,
        )
