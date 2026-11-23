"""Memoryless per-round robust z-test on update statistics.

Each round, three statistics are computed per client: the update norm, the cosine to
the coordinate-wise median update, and the distance to that median. Each is turned
into a robust z-score across clients, and a client is flagged if the largest absolute
z exceeds `threshold`. The aggregate is the mean of the unflagged updates.

This is the proposed detector's peer calibration with no memory: it shows how much
the temporal stages add over a single-round test of the same kind.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput, mean_of_kept
from temporal_fl.detector.peer_calibration import robust_z
from temporal_fl.federation.updates import coordinate_median
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("per_round_robust_z")
class PerRoundRobustZ(Defence):
    def __init__(self, *, threshold: float) -> None:
        if threshold <= 0:
            raise ConfigError(f"threshold must be positive, got {threshold}")
        self.threshold = threshold

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        centre = coordinate_median(updates)
        statistics = torch.stack(
            [
                updates.norm(dim=1),
                torch.nn.functional.cosine_similarity(updates, centre.unsqueeze(0), dim=1),
                (updates - centre).norm(dim=1),
            ]
        )
        scores = torch.stack([robust_z(row).abs() for row in statistics]).max(dim=0).values
        flagged = scores > self.threshold
        return DefenceOutput(
            update=mean_of_kept(updates, ~flagged),
            trust=(~flagged).float(),
            scores=scores,
            flagged=flagged,
        )
