"""Min-max optimised attack. Source: Shejwalkar and Houmansadr, NDSS 2021.

Every attacker submits `mean + gamma * p`, where `mean` is the mean honest update and
`p` is a perturbation: the negative unit mean (`unit`), the negative standard deviation
(`std`) or the negative sign of the mean (`sign`). `gamma` is the largest value for
which the malicious update stays no further from any honest update than the largest
distance between two honest updates (equation 6). It is found by the paper's halving
search, starting from `gamma_init` and stopping when a step is below `tolerance`.

This is the paper's AGR-agnostic, full-knowledge setting, so it needs every honest
update. Deviation: the paper perturbs gradients. Here it perturbs client updates.
"""

from __future__ import annotations

from typing import Callable

import torch

from temporal_fl.attacks.base import Attack, AttackContext, Knowledge, honest_updates
from temporal_fl.federation.updates import pairwise_squared_distances
from temporal_fl.registry import ATTACKS, ConfigError

PERTURBATIONS = ("unit", "std", "sign")


def perturbation(benign: torch.Tensor, kind: str) -> torch.Tensor:
    mean = benign.mean(dim=0)
    if kind == "unit":
        return -mean / mean.norm().clamp(min=1e-12)
    if kind == "std":
        return -benign.std(dim=0)
    return -mean.sign()


def largest_gamma(
    accept: Callable[[float], bool], gamma_init: float, tolerance: float
) -> float:
    """The paper's search: grow after a success, shrink after a failure, halving the step."""
    gamma, step, best = gamma_init, gamma_init / 2, 0.0
    while step > tolerance:
        if accept(gamma):
            best = gamma
            gamma += step
        else:
            gamma -= step
        step /= 2
    return best


class OptimisedAttack(Attack):
    knowledge = Knowledge.ALL_UPDATES

    def __init__(self, *, perturbation: str, gamma_init: float, tolerance: float) -> None:
        if perturbation not in PERTURBATIONS:
            raise ConfigError(f"perturbation must be one of {PERTURBATIONS}, got {perturbation!r}")
        if gamma_init <= 0 or tolerance <= 0:
            raise ConfigError(
                f"gamma_init and tolerance must be positive, got {gamma_init} and {tolerance}"
            )
        self.kind = perturbation
        self.gamma_init = gamma_init
        self.tolerance = tolerance

    def craft(self, context: AttackContext) -> torch.Tensor:
        benign = honest_updates(context)
        mean = benign.mean(dim=0)
        direction = perturbation(benign, self.kind)
        limit = self.limit(benign)
        gamma = largest_gamma(
            lambda g: self.distance(mean + g * direction, benign) <= limit,
            self.gamma_init,
            self.tolerance,
        )
        return (mean + gamma * direction).expand(len(context.malicious), -1).clone()

    def limit(self, benign: torch.Tensor) -> float:
        raise NotImplementedError

    def distance(self, malicious: torch.Tensor, benign: torch.Tensor) -> float:
        raise NotImplementedError


@ATTACKS.register("min_max")
class MinMax(OptimisedAttack):
    def limit(self, benign: torch.Tensor) -> float:
        return pairwise_squared_distances(benign).max().sqrt().item()

    def distance(self, malicious: torch.Tensor, benign: torch.Tensor) -> float:
        return (benign - malicious).norm(dim=1).max().item()
