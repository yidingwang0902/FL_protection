"""Aggregator-specific local model poisoning. Source: arXiv 1911.11815.

Full-knowledge attacks from Fang et al., tailored to one aggregator (`target`):

- `trimmed_mean` and `median` (section 4.2): `s` is the sign of the mean honest update.
  Where `s` is positive each attacker sends a value below the honest minimum, drawn
  uniformly from `[min / b, min]` if the minimum is positive and `[b * min, min]`
  otherwise. Where `s` is negative it sends a value above the honest maximum, by the
  mirror rule. The paper uses b = 2.
- `krum` (section 4.1): every attacker sends `-lambda * s`. `lambda` starts at the
  paper's upper bound and halves until Krum, with `num_byzantine` as f, selects an
  attacker, or until it falls below `tolerance`.

The Krum attack sits near the global model, a zero update. It is selected only when
honest updates spread more widely than their common mean is long. Otherwise lambda
halves to `tolerance` and the attackers send an almost zero update, which harms nothing.

Deviations: the paper perturbs model parameters relative to the global model. Here it
perturbs updates, which is the same thing measured from the global model. For Krum the
paper's other attackers sit within a small distance of the first; here they are
identical to it.
"""

from __future__ import annotations

import math

import torch

from temporal_fl.attacks.base import Attack, AttackContext, Knowledge, honest_updates
from temporal_fl.federation.updates import pairwise_squared_distances
from temporal_fl.registry import ATTACKS, ConfigError

TARGETS = ("trimmed_mean", "median", "krum")


def krum_scores(updates: torch.Tensor, num_byzantine: int) -> torch.Tensor:
    distances = pairwise_squared_distances(updates)
    distances.fill_diagonal_(float("inf"))
    neighbours = max(len(updates) - num_byzantine - 2, 1)
    return distances.sort(dim=1).values[:, :neighbours].sum(dim=1)


@ATTACKS.register("fang")
class Fang(Attack):
    knowledge = Knowledge.ALL_UPDATES

    def __init__(self, *, target: str, b: float, num_byzantine: int, tolerance: float) -> None:
        if target not in TARGETS:
            raise ConfigError(f"target must be one of {TARGETS}, got {target!r}")
        if b <= 1:
            raise ConfigError(f"b must be greater than 1, got {b}")
        if num_byzantine < 0 or tolerance <= 0:
            raise ConfigError(
                f"need num_byzantine >= 0 and tolerance > 0, got {num_byzantine} and {tolerance}"
            )
        self.target = target
        self.b = b
        self.num_byzantine = num_byzantine
        self.tolerance = tolerance

    def craft(self, context: AttackContext) -> torch.Tensor:
        benign = honest_updates(context)
        signs = benign.mean(dim=0).sign()
        if self.target == "krum":
            return self._krum(benign, signs, len(context.malicious))
        return self._trim(benign, signs, len(context.malicious))

    def _trim(self, benign: torch.Tensor, signs: torch.Tensor, count: int) -> torch.Tensor:
        low, high = benign.min(dim=0).values, benign.max(dim=0).values
        below = torch.where(low > 0, low / self.b, low * self.b), low
        above = high, torch.where(high > 0, high * self.b, high / self.b)
        start = torch.where(signs > 0, below[0], above[0])
        end = torch.where(signs > 0, below[1], above[1])
        fraction = torch.rand(count, len(low), device=benign.device)
        return start + fraction * (end - start)

    def _krum(self, benign: torch.Tensor, signs: torch.Tensor, count: int) -> torch.Tensor:
        num_clients, dim = len(benign) + count, benign.shape[1]
        neighbours = max(num_clients - count - 2, 1)
        distances = pairwise_squared_distances(benign).sqrt()
        distances.fill_diagonal_(float("inf"))
        nearest = distances.sort(dim=1).values[:, : min(neighbours, len(benign) - 1)]
        spread = max(num_clients - 2 * count - 1, 1)
        lam = (
            nearest.sum(dim=1).min().item() / (spread * math.sqrt(dim))
            + benign.norm(dim=1).max().item() / math.sqrt(dim)
        )
        while True:
            crafted = (-lam * signs).expand(count, -1)
            everyone = torch.cat([crafted, benign])
            if krum_scores(everyone, self.num_byzantine).argmin().item() < count:
                break
            if lam < self.tolerance:
                break
            lam /= 2
        return crafted.clone()
