"""FoolsGold historical similarity. Source: arXiv 1808.04866.

Algorithm 1 of the paper: each client's updates are summed into a history, and `cs`
is the pairwise cosine similarity of the histories. With `v_i` the largest similarity
of client i, pardoning scales `cs_ij` by `v_i / v_j` when `v_j > v_i`. Then
`alpha_i = 1 - max_j cs_ij`, clipped to 0..1 and divided by its maximum, and the
logit `kappa * (ln(alpha / (1 - alpha)) + 0.5)`, clipped to 0..1, gives the weights.
The paper uses kappa = 1. The aggregate is the weighted mean of this round's updates.

Deviations: the paper's feature-importance weighting of the output layer is not used,
because flat updates carry no layer structure. The paper scales each client's
learning rate by its weight; here the weights are normalised to sum to 1.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.defences.temporal import trust_weighted_mean
from temporal_fl.registry import DEFENCES, ConfigError

_EPSILON = 1e-5


@DEFENCES.register("foolsgold")
class FoolsGold(Defence):
    def __init__(self, *, kappa: float) -> None:
        if kappa <= 0:
            raise ConfigError(f"kappa must be positive, got {kappa}")
        self.kappa = kappa

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.history = torch.zeros(num_clients, dim, device=device)

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        self.history += updates
        unit = self.history / self.history.norm(dim=1, keepdim=True).clamp(min=1e-12)
        similarity = unit @ unit.T
        similarity.fill_diagonal_(-float("inf"))
        largest = similarity.max(dim=1).values
        pardon = (largest.unsqueeze(1) / largest.unsqueeze(0).clamp(min=1e-12)).clamp(max=1.0)
        stronger = largest.unsqueeze(0) > largest.unsqueeze(1)  # [i, j]: v_j > v_i
        pardoned = torch.where(stronger, similarity * pardon, similarity)
        pardoned.fill_diagonal_(-float("inf"))
        alpha = (1 - pardoned.max(dim=1).values).clamp(0.0, 1.0)
        alpha = alpha / alpha.max().clamp(min=1e-12)
        alpha = alpha.clamp(_EPSILON, 1 - _EPSILON)
        weights = (self.kappa * (torch.log(alpha / (1 - alpha)) + 0.5)).clamp(0.0, 1.0)
        return DefenceOutput(
            update=trust_weighted_mean(updates, weights),
            trust=weights,
            scores=1 - weights,
            flagged=weights == 0,
        )
