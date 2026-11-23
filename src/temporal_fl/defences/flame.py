"""FLAME clustering and clipping. Source: arXiv 2101.02281.

Algorithm 1 of the paper, in three steps:
1. HDBSCAN on pairwise cosine distances, with a minimum cluster size of `n // 2 + 1`.
   Clients outside the largest cluster are removed.
2. With `S` the median update norm over all clients, each kept update is scaled by
   `min(1, S / norm)`, and the clipped updates are averaged.
3. Gaussian noise with standard deviation `noise_level * S` is added to the aggregate.
   The paper uses 0.001 for image classification.

Deviations: the paper clusters local models; here it clusters updates, because local
models share the global model and their cosines are all close to 1. HDBSCAN comes from
scikit-learn, which must be at least version 1.3.
"""

from __future__ import annotations

import numpy as np
import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.registry import DEFENCES, ConfigError
from temporal_fl.seeding import derive_seed


@DEFENCES.register("flame")
class Flame(Defence):
    def __init__(self, *, noise_level: float) -> None:
        if noise_level < 0:
            raise ConfigError(f"noise_level must not be negative, got {noise_level}")
        self.noise_level = noise_level

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        from sklearn.cluster import HDBSCAN  # imported here so other defences need no sklearn

        # allow_single_cluster, as in the FLAME authors' code: the honest majority is
        # usually one cluster, which HDBSCAN otherwise refuses and labels as noise.
        self.clusterer = HDBSCAN(
            min_cluster_size=num_clients // 2 + 1,
            min_samples=1,
            metric="precomputed",
            allow_single_cluster=True,
        )

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        unit = updates / updates.norm(dim=1, keepdim=True).clamp(min=1e-12)
        distances = (1 - unit @ unit.T).clamp(min=0.0).double().cpu().numpy()
        distances = (distances + distances.T) / 2  # float32 rounding is not quite symmetric
        np.fill_diagonal(distances, 0.0)
        labels = self.clusterer.fit_predict(distances)
        kept = torch.zeros(len(updates), dtype=torch.bool, device=updates.device)
        if (labels >= 0).any():
            largest = np.bincount(labels[labels >= 0]).argmax()
            kept[torch.as_tensor(labels == largest, device=updates.device)] = True
        else:
            kept[:] = True

        norms = updates.norm(dim=1)
        bound = norms.median()
        clipped = updates * (bound / norms.clamp(min=1e-12)).clamp(max=1.0).unsqueeze(1)
        update = clipped[kept].mean(dim=0)
        generator = torch.Generator().manual_seed(derive_seed(0, "flame", round_index))
        noise = torch.randn(update.shape, generator=generator).to(update.device)
        return DefenceOutput(
            update=update + self.noise_level * bound * noise,
            trust=kept.float(),
            scores=(~kept).float(),
            flagged=~kept,
        )
