"""Divide-and-Conquer. Source: Shejwalkar and Houmansadr, NDSS 2021.

Algorithm 2 of the paper. In each of `iterations` passes, a random subset of
`subsample_dims` coordinates is taken, the updates are centred on their mean, and each
client's outlier score is its squared projection on the top singular vector. The
`n - filter_fraction * num_byzantine` lowest-scoring clients pass. Clients that pass
every time are kept and averaged. The paper uses filter_fraction 1, 1 to 5 iterations
and 10,000 coordinates.

Removed clients are reported as flagged, because DnC's purpose is to remove the
malicious updates. Each round is decided on its own.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput, mean_of_kept
from temporal_fl.registry import DEFENCES, ConfigError
from temporal_fl.seeding import derive_seed


@DEFENCES.register("dnc")
class DnC(Defence):
    def __init__(
        self, *, num_byzantine: int, filter_fraction: float, iterations: int, subsample_dims: int
    ) -> None:
        if num_byzantine < 0 or filter_fraction <= 0 or iterations < 1 or subsample_dims < 1:
            raise ConfigError(
                "need num_byzantine >= 0, filter_fraction > 0, iterations >= 1 and "
                f"subsample_dims >= 1, got {num_byzantine}, {filter_fraction}, "
                f"{iterations} and {subsample_dims}"
            )
        self.num_byzantine = num_byzantine
        self.filter_fraction = filter_fraction
        self.iterations = iterations
        self.subsample_dims = subsample_dims

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.removed = int(self.filter_fraction * self.num_byzantine)
        if self.removed >= num_clients:
            raise ConfigError(f"DnC would remove {self.removed} of {num_clients} clients")

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        count, dim = updates.shape
        generator = torch.Generator().manual_seed(derive_seed(0, "dnc", round_index))
        kept = torch.ones(count, dtype=torch.bool, device=updates.device)
        scores = torch.zeros(count, device=updates.device)
        for _ in range(self.iterations):
            chosen = torch.randperm(dim, generator=generator)[: self.subsample_dims]
            sample = updates[:, chosen.to(updates.device)]
            centred = sample - sample.mean(dim=0)
            top = torch.linalg.svd(centred, full_matrices=False).Vh[0]
            outlier = (centred @ top).square()
            scores = torch.maximum(scores, outlier)
            passed = torch.zeros_like(kept)
            passed[outlier.argsort()[: count - self.removed]] = True
            kept &= passed
        return DefenceOutput(
            update=mean_of_kept(updates, kept), trust=kept.float(), scores=scores, flagged=~kept
        )
