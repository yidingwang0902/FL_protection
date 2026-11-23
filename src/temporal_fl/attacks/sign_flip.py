"""Sign-flip: a crude from-round-one sanity attack."""

from __future__ import annotations

import torch

from temporal_fl.attacks.base import Attack, AttackContext
from temporal_fl.registry import ATTACKS


@ATTACKS.register("sign_flip")
class SignFlip(Attack):
    def craft(self, context: AttackContext) -> torch.Tensor:
        return -context.own_updates
