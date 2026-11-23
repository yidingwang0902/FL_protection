"""FLTrust root-dataset trust scoring. Source: arXiv 2012.13995.

The server trains on a small clean root dataset of `root_size` samples each round, with
the clients' learning rate and as many SGD steps as a median client (see
`federation.server`), to get a server update `g0`. A client's trust is
`ReLU(cos(g_i, g0))`, each update is rescaled to the norm of `g0`, and the aggregate
is the trust-weighted mean of the rescaled updates (equation 5). The paper uses a root
dataset of 100 samples.

Trust is reported, but FLTrust makes no detection decision, so nothing is flagged.

Deviation: the root dataset is drawn from the training set, with the same distribution
as the clients' data, rather than collected separately.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.defences.temporal import trust_weighted_mean
from temporal_fl.registry import DEFENCES, ConfigError


@DEFENCES.register("fltrust")
class FLTrust(Defence):
    def __init__(self, *, root_size: int) -> None:
        if root_size < 1:
            raise ConfigError(f"root_size must be at least 1, got {root_size}")
        self.root_size = root_size

    def begin_round(
        self, round_index: int, global_params: torch.Tensor, root_update: torch.Tensor | None
    ) -> None:
        self.server_update = root_update

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        server = self.server_update
        cosines = torch.nn.functional.cosine_similarity(updates, server.unsqueeze(0), dim=1)
        trust = cosines.clamp(min=0.0)
        rescaled = updates * (server.norm() / updates.norm(dim=1, keepdim=True).clamp(min=1e-12))
        return DefenceOutput(
            update=trust_weighted_mean(rescaled, trust), trust=trust, scores=1 - trust
        )
