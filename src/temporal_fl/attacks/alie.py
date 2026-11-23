"""ALIE, A Little Is Enough. Source: arXiv 1902.06156.

Every attacker submits `mean - z * std`, computed per coordinate from the attackers'
own honest updates, which is the paper's setting without access to other clients.
With `z: null`, z is the paper's z_max for this number of clients. A fixed z can be
set instead, as later papers often do.

Deviation: the paper perturbs gradients. Here it perturbs multi-step client updates.
"""

from __future__ import annotations

import torch

from temporal_fl.attacks.base import (
    Attack,
    AttackContext,
    alie_z,
    own_statistics,
    require_collusion,
)
from temporal_fl.registry import ATTACKS


@ATTACKS.register("alie")
class ALIE(Attack):
    def __init__(self, *, z: float | None) -> None:
        self.z = z

    def check_config(self, num_malicious: int, start_round: int, rounds: int) -> None:
        require_collusion(num_malicious, "alie")

    def craft(self, context: AttackContext) -> torch.Tensor:
        count = len(context.malicious)
        z = self.z if self.z is not None else alie_z(self.num_clients, count)
        mean, sigma = own_statistics(context.own_updates)
        return (mean - z * sigma).expand(count, -1).clone()
