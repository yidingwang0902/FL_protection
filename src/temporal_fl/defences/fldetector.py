"""FLDetector cross-round consistency. Source: arXiv 2207.09209.

The server predicts each client's update from its previous one with an L-BFGS
estimate of the Hessian-vector product, built from the last `window` pairs of global
model differences and global gradient differences (Algorithms 1 and 2 of the paper).
A client's suspicious score is the mean, over the last `window` rounds, of its
prediction error divided by the sum of all clients' errors in that round. Once
`window` rounds of errors exist, the gap statistic decides each round whether the
scores form more than one cluster. The first time they do, 1-D k-means with k = 2
splits them, the cluster with the larger mean is removed for the rest of training,
and detection stops, as in the paper's Algorithm 3. Detecting again among the
remaining honest clients would split near-identical scores. The paper uses window 10.

Gradients are taken as negative updates, so a client's gradient is `-update` and the
global gradient is `-aggregate`.

Deviations:
- The paper restarts training from an earlier checkpoint after removing clients. Here
  training continues, so the removed clients' earlier updates stay in the model.
- The aggregate is the mean of the remaining updates (FedAvg).
- The gap statistic uses `gap_references` uniform reference sets from a fixed seed and
  considers 1 to `max_clusters` clusters.
"""

from __future__ import annotations

import math
from collections import deque

import torch

from temporal_fl.defences.base import Defence, DefenceOutput, mean_of_kept
from temporal_fl.registry import DEFENCES, ConfigError
from temporal_fl.seeding import derive_seed


def lbfgs_hessian_product(
    model_steps: list[torch.Tensor], gradient_steps: list[torch.Tensor], vector: torch.Tensor
) -> torch.Tensor:
    """Compact L-BFGS approximation of `H @ vector` (Byrd, Nocedal and Schnabel, 1994)."""
    s = torch.stack(model_steps, dim=1)  # (dim, m)
    y = torch.stack(gradient_steps, dim=1)
    sy = s.T @ y
    sigma = (y[:, -1] @ s[:, -1]) / (s[:, -1] @ s[:, -1]).clamp(min=1e-12)
    lower = torch.tril(sy, diagonal=-1)
    diagonal = torch.diag(torch.diag(sy))
    middle = torch.cat(
        [torch.cat([sigma * s.T @ s, lower], dim=1), torch.cat([lower.T, -diagonal], dim=1)]
    )
    stacked = torch.cat([sigma * s, y], dim=1)  # (dim, 2m)
    solved = torch.linalg.lstsq(middle, (stacked.T @ vector).unsqueeze(1)).solution
    return sigma * vector - (stacked @ solved).squeeze(1)


def kmeans_1d(values: torch.Tensor, clusters: int, iterations: int = 50) -> torch.Tensor:
    """Lloyd's algorithm in one dimension, starting from evenly spaced quantiles."""
    quantiles = torch.linspace(0, 1, clusters + 2, dtype=values.dtype)[1:-1]
    centres = values.quantile(quantiles.to(values.device))
    for _ in range(iterations):
        labels = (values.unsqueeze(1) - centres).abs().argmin(dim=1)
        for k in range(clusters):
            if (labels == k).any():
                centres[k] = values[labels == k].mean()
    return (values.unsqueeze(1) - centres).abs().argmin(dim=1)


def log_dispersion(values: torch.Tensor, clusters: int) -> float:
    labels = kmeans_1d(values, clusters)
    total = sum(
        (values[labels == k] - values[labels == k].mean()).square().sum().item()
        for k in range(clusters)
        if (labels == k).any()
    )
    return math.log(max(total, 1e-12))


def gap_statistic_clusters(
    values: torch.Tensor, max_clusters: int, references: int, generator: torch.Generator
) -> int:
    """The smallest k with gap(k) >= gap(k + 1) - s(k + 1) (Tibshirani et al., 2001)."""
    values = values.cpu()
    low, high = values.min().item(), values.max().item()
    gaps, spreads = [], []
    for k in range(1, max_clusters + 1):
        reference = torch.tensor(
            [
                log_dispersion(low + (high - low) * torch.rand(len(values), generator=generator), k)
                for _ in range(references)
            ]
        )
        gaps.append(reference.mean().item() - log_dispersion(values, k))
        spreads.append(reference.std().item() * math.sqrt(1 + 1 / references))
    for k in range(1, max_clusters):
        if gaps[k - 1] >= gaps[k] - spreads[k]:
            return k
    return max_clusters


@DEFENCES.register("fldetector")
class FLDetector(Defence):
    def __init__(self, *, window: int, max_clusters: int, gap_references: int) -> None:
        if window < 1 or max_clusters < 2 or gap_references < 2:
            raise ConfigError(
                "need window >= 1, max_clusters >= 2 and gap_references >= 2, "
                f"got {window}, {max_clusters} and {gap_references}"
            )
        self.window = window
        self.max_clusters = max_clusters
        self.gap_references = gap_references

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.removed = torch.zeros(num_clients, dtype=torch.bool, device=device)
        self.scores = torch.zeros(num_clients, device=device)
        self.model_steps: deque[torch.Tensor] = deque(maxlen=self.window)
        self.gradient_steps: deque[torch.Tensor] = deque(maxlen=self.window)
        self.errors: deque[torch.Tensor] = deque(maxlen=self.window)
        self.previous_global: torch.Tensor | None = None
        self.previous_gradient: torch.Tensor | None = None
        self.previous_updates: torch.Tensor | None = None
        self.generator = torch.Generator().manual_seed(derive_seed(0, "fldetector"))

    def begin_round(
        self, round_index: int, global_params: torch.Tensor, root_update: torch.Tensor | None
    ) -> None:
        self.current_global = global_params.clone()

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        if self.previous_updates is not None and self.model_steps:
            step = self.current_global - self.previous_global
            change = lbfgs_hessian_product(list(self.model_steps), list(self.gradient_steps), step)
            predicted = -self.previous_updates + change
            error = (predicted + updates).norm(dim=1)
            self.errors.append(error / error.sum().clamp(min=1e-12))

        if len(self.errors) == self.window:
            self.scores = torch.stack(list(self.errors)).mean(dim=0)
            if not self.removed.any():
                self._remove_outlying_cluster()

        kept = ~self.removed
        update = mean_of_kept(updates, kept)
        gradient = -update
        if self.previous_gradient is not None:
            self.model_steps.append(self.current_global - self.previous_global)
            self.gradient_steps.append(gradient - self.previous_gradient)
        self.previous_global = self.current_global
        self.previous_gradient = gradient
        self.previous_updates = updates.clone()
        return DefenceOutput(
            update=update,
            trust=kept.float(),
            scores=self.scores.clone(),
            flagged=self.removed.clone(),
        )

    def _remove_outlying_cluster(self) -> None:
        remaining = (~self.removed).nonzero().squeeze(1)
        if len(remaining) < 3:
            return
        values = self.scores[remaining].cpu()
        found = gap_statistic_clusters(
            values, self.max_clusters, self.gap_references, self.generator
        )
        if found <= 1:
            return
        labels = kmeans_1d(values, 2)
        if not ((labels == 0).any() and (labels == 1).any()):
            return
        worse = int(values[labels == 1].mean() > values[labels == 0].mean())
        self.removed[remaining[(labels == worse).to(remaining.device)]] = True
