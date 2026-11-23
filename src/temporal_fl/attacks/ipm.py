"""Inner-product manipulation. Source: arXiv 1903.03936.

Every attacker submits `-epsilon` times the mean honest update, so this attack needs
to see all honest updates.

Deviation: the paper perturbs gradients. Here it perturbs multi-step client updates.
"""

from __future__ import annotations

import torch

from temporal_fl.attacks.base import Attack, AttackContext, Knowledge
from temporal_fl.registry import ATTACKS, ConfigError


@ATTACKS.register("ipm")
class IPM(Attack):
    knowledge = Knowledge.ALL_UPDATES

    def __init__(self, *, epsilon: float) -> None:
        if epsilon <= 0:
            raise ConfigError(f"epsilon must be positive, got {epsilon}")
        self.epsilon = epsilon

    def craft(self, context: AttackContext) -> torch.Tensor:
        honest = torch.ones(self.num_clients, dtype=torch.bool, device=self.device)
        honest[context.malicious] = False
        mean = context.all_updates[honest].mean(dim=0)
        return (-self.epsilon * mean).expand(len(context.malicious), -1).clone()
