"""Targeted backdoor attack. Source: arXiv 1807.00459.

Each attacker trains on its own data, with a `poison_fraction` of its samples stamped
with a square trigger of side `trigger_size` in the bottom-right corner and relabelled
`target_label`. It then scales its update by `boost`, the paper's model replacement:
with `boost` equal to the number of clients divided by the server learning rate, the
attack replaces the global model.

The attack reports `backdoor_accuracy`: the share of triggered test images, excluding
the target class, that the global model labels `target_label`.

Deviations: the paper's pixel pattern is replaced by a solid square at the largest
input value, and the paper's extra loss term and learning-rate schedule are not used.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from temporal_fl.attacks.base import Attack, AttackContext
from temporal_fl.registry import ATTACKS, ConfigError


def add_trigger(x: torch.Tensor, size: int, value: float) -> torch.Tensor:
    stamped = x.clone()
    stamped[..., -size:, -size:] = value
    return stamped


@ATTACKS.register("backdoor")
class Backdoor(Attack):
    def __init__(
        self, *, target_label: int, poison_fraction: float, trigger_size: int, boost: float
    ) -> None:
        if not 0 < poison_fraction <= 1:
            raise ConfigError(f"poison_fraction must be within 0..1, got {poison_fraction}")
        if trigger_size < 1 or boost <= 0 or target_label < 0:
            raise ConfigError(
                f"need trigger_size >= 1, boost > 0 and target_label >= 0, "
                f"got {trigger_size}, {boost} and {target_label}"
            )
        self.target_label = target_label
        self.poison_fraction = poison_fraction
        self.trigger_size = trigger_size
        self.boost = boost

    def craft(self, context: AttackContext) -> torch.Tensor:
        crafted = []
        for x, y in context.own_data:
            count = max(1, int(self.poison_fraction * len(y)))
            chosen = torch.randperm(len(y))[:count].to(x.device)
            x, y = x.clone(), y.clone()
            x[chosen] = add_trigger(x[chosen], self.trigger_size, x.amax().item())
            y[chosen] = self.target_label
            crafted.append(self.boost * context.train(x, y))
        return torch.stack(crafted)

    @torch.no_grad()
    def evaluate(self, model: nn.Module, data: Any, batch_size: int) -> dict[str, float]:
        model.eval()
        keep = data.test_y != self.target_label
        x = add_trigger(data.test_x[keep], self.trigger_size, data.test_x.amax().item())
        hits = sum(
            (model(batch).argmax(dim=1) == self.target_label).sum().item()
            for batch in x.split(batch_size)
        )
        return {"backdoor_accuracy": hits / max(len(x), 1)}
