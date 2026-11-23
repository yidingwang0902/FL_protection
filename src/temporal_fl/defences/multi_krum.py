"""Krum and Multi-Krum. Source: arXiv 1703.02757.

A client's score is the sum of squared distances to its `n - f - 2` nearest clients.
The `num_selected` lowest-scoring updates are averaged, so `num_selected: 1` is Krum.

Selection is not reported as detection: it answers "which updates are usable this
round", and Krum's guarantee does not say the others are malicious.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.federation.updates import pairwise_squared_distances
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("multi_krum")
class MultiKrum(Defence):
    def __init__(self, *, num_byzantine: int, num_selected: int) -> None:
        if num_byzantine < 0 or num_selected < 1:
            raise ConfigError(
                f"need num_byzantine >= 0 and num_selected >= 1, "
                f"got {num_byzantine} and {num_selected}"
            )
        self.num_byzantine = num_byzantine
        self.num_selected = num_selected

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        if num_clients < 2 * self.num_byzantine + 3:
            raise ConfigError(f"Krum needs n >= 2f + 3, got n={num_clients}")
        if self.num_selected > num_clients - self.num_byzantine:
            raise ConfigError(f"num_selected must be at most n - f, got {self.num_selected}")

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        neighbours = len(updates) - self.num_byzantine - 2
        distances = pairwise_squared_distances(updates)
        distances.fill_diagonal_(float("inf"))
        scores = distances.sort(dim=1).values[:, :neighbours].sum(dim=1)
        selected = scores.topk(self.num_selected, largest=False).indices
        return DefenceOutput(update=updates[selected].mean(dim=0))
