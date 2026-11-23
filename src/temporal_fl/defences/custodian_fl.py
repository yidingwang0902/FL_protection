"""CustodianFL cross-round detection, reproduced faithfully. Source: arXiv 2310.04055.

Each round has two phases, run on local models `w_i = global + update_i`:

1. Cross-round check (skipped in round 1): the round is suspicious if any client's
   cosine similarity with the previous global model, or with its own model from the
   previous round, is below `gamma`.
2. Cross-client check (round 1, and any suspicious round): each client's score is the
   L2 distance of its model from the previous global model, which is its update norm.
   With `mu` and `sigma` the mean and sample standard deviation of the scores, clients
   above `mu + lam * sigma` are removed.

The aggregate is the mean of the kept updates (FedAvg). Detection is decided each round
on its own; nothing is remembered except each client's previous model. The paper's
default is lam 0.5 (2 for label flipping), and it tests gamma from 0.5 to 0.9.

This replaces the dissertation's simplified version, which set trust to `(cos + 1) / 2`
with half of it measured against the client's own previous update. That rewarded
consistent attackers, which the published method does not do.

Deviations:
- The paper checks only the second-to-last layer (its importance layer). Flat updates
  carry no layer structure, so the whole model is used, as in the paper's adaptive
  variant. Cosines between whole models sit close to 1.
- The paper's round-0 reference from m-Krum is not used; round 1 compares with the
  previous global model like every other round.
- The zero-knowledge proofs are not simulated, because they do not change the result.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput, mean_of_kept
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("custodian_fl")
class CustodianFL(Defence):
    def __init__(self, *, gamma: float, lam: float) -> None:
        if not -1 < gamma < 1 or lam <= 0:
            raise ConfigError(f"need -1 < gamma < 1 and lam > 0, got {gamma} and {lam}")
        self.gamma = gamma
        self.lam = lam

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.previous_models: torch.Tensor | None = None

    def begin_round(
        self, round_index: int, global_params: torch.Tensor, root_update: torch.Tensor | None
    ) -> None:
        self.global_params = global_params.clone()

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        models = self.global_params + updates
        suspicious = self.previous_models is None
        if not suspicious:
            cosine = torch.nn.functional.cosine_similarity
            to_global = cosine(models, self.global_params.unsqueeze(0), dim=1)
            to_own = cosine(models, self.previous_models, dim=1)
            suspicious = bool((to_global < self.gamma).any() or (to_own < self.gamma).any())
        self.previous_models = models

        scores = updates.norm(dim=1)
        if suspicious:
            removed = scores > scores.mean() + self.lam * scores.std()
        else:
            removed = torch.zeros_like(scores, dtype=torch.bool)
        return DefenceOutput(
            update=mean_of_kept(updates, ~removed),
            trust=(~removed).float(),
            scores=scores,
            flagged=removed,
        )
