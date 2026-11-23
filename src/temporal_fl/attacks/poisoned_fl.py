"""PoisonedFL multi-round consistency attack. Source: arXiv 2404.15611.

Every attacker submits `lambda_t * v_t * s`, with the same random sign vector `s`
in every round (equation 4). `v_t` is the unit magnitude estimated from the previous
aggregate (equation 6), and `lambda_t = c_t * ||w_(t-1) - w_(t-2)||` (equation 7).
`c_t` is multiplied by `decay` whenever the last `window` rounds of global movement do
not match `s` significantly, and it never falls below `min_c`. The paper's values are
initial_c 8, window 50, decay 0.7, min_c 0.5 and p_value 0.01.

Deviations:
- The paper's fake clients have no honest update. Here compromised clients send their
  honest update in the first attack round, when no previous aggregate exists.
- In the second attack round there is no previous poison to subtract in equation 6,
  so `v_t` comes directly from the previous aggregate.
- The binomial test uses its normal approximation, because `d` is very large.
- All clients take part in every round, whereas the paper samples 10% of them.
"""

from __future__ import annotations

from collections import deque

import torch

from temporal_fl.attacks.base import Attack, AttackContext, random_signs
from temporal_fl.registry import ATTACKS, ConfigError

_EPSILON = 1e-12


@ATTACKS.register("poisoned_fl")
class PoisonedFL(Attack):
    def __init__(
        self, *, initial_c: float, window: int, decay: float, min_c: float, p_value: float
    ) -> None:
        if not 0 < min_c <= initial_c:
            raise ConfigError(f"need 0 < min_c <= initial_c, got {min_c} and {initial_c}")
        if window < 2:
            raise ConfigError(f"window must be at least 2, got {window}")
        if not 0 < decay < 1:
            raise ConfigError(f"decay must be within 0..1, got {decay}")
        if not 0 < p_value < 1:
            raise ConfigError(f"p_value must be within 0..1, got {p_value}")
        self.c = initial_c
        self.window = window
        self.decay = decay
        self.min_c = min_c
        self.p_value = p_value

    def setup(self, num_clients: int, dim: int, device: torch.device, seed: int) -> None:
        super().setup(num_clients, dim, device, seed)
        self.signs = random_signs(dim, seed, device)
        self.history: deque[torch.Tensor] = deque(maxlen=self.window)
        self.previous_poison: torch.Tensor | None = None

    def craft(self, context: AttackContext) -> torch.Tensor:
        self.history.append(context.global_params.clone())
        if len(self.history) < 2:
            return context.own_updates.clone()

        aggregate = self.history[-1] - self.history[-2]
        self._adjust_scale()
        poison = self.c * aggregate.norm() * self._unit_magnitude(aggregate) * self.signs
        self.previous_poison = poison
        return poison.expand(len(context.malicious), -1).clone()

    def _unit_magnitude(self, aggregate: torch.Tensor) -> torch.Tensor:
        estimate = aggregate
        if self.previous_poison is not None:
            rescale = aggregate.norm() / self.previous_poison.norm().clamp(min=_EPSILON)
            estimate = aggregate - rescale * self.previous_poison
        return estimate.abs() / estimate.norm().clamp(min=_EPSILON)

    def _adjust_scale(self) -> None:
        if len(self.history) < self.window:
            return
        movement = self.history[-1] - self.history[0]
        matches = (movement.sign() == self.signs).sum().item()
        z = (matches - self.dim / 2) / (self.dim**0.5 / 2)
        p = 1 - torch.distributions.Normal(0.0, 1.0).cdf(torch.tensor(z)).item()
        if p > self.p_value:
            self.c = max(self.min_c, self.c * self.decay)
