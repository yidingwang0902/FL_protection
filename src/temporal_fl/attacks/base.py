"""Attack interface, including the adversary's knowledge level.

An attack only receives what its knowledge level allows. Reaching for anything
else finds None and fails, so a weaker threat model cannot quietly use more
information than it claims.

Clients are numbered from 0 and rounds from 1. Before `attack.start_round` the
malicious clients behave honestly, and `craft` is not called.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn

from temporal_fl.registry import ATTACKS, ConfigError
from temporal_fl.seeding import derive_seed

NO_ATTACK = "none"


class Knowledge(enum.IntEnum):
    OWN_UPDATES = 1
    ALL_UPDATES = 2
    WHITE_BOX = 3


@dataclass(frozen=True)
class AttackContext:
    """What the adversary sees this round. Attacks must not modify these tensors."""

    round_index: int
    global_params: torch.Tensor
    malicious: list[int]
    own_updates: torch.Tensor  # honest updates of the malicious clients, shape (m, dim)
    all_updates: torch.Tensor | None  # honest updates of every client, shape (n, dim)
    defence: Any | None  # the defence object, including its internal state
    # Every client holds its own data and can train, so these need no knowledge level.
    own_data: list[tuple[torch.Tensor, torch.Tensor]] | None = None  # (x, y) per attacker
    train: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None  # data -> update


class Attack:
    """Replaces the malicious clients' updates."""

    knowledge = Knowledge.OWN_UPDATES

    def check_config(self, num_malicious: int, start_round: int, rounds: int) -> None:
        """Raise ConfigError if this attack cannot behave as specified in such a run."""

    def setup(self, num_clients: int, dim: int, device: torch.device, seed: int) -> None:
        """Create any attack state on `device`."""
        self.num_clients = num_clients
        self.dim = dim
        self.device = device
        self.seed = seed

    def craft(self, context: AttackContext) -> torch.Tensor:
        """Return the submitted updates, shape (m, dim), in the order of `context.malicious`."""
        raise NotImplementedError

    def evaluate(self, model: nn.Module, data: Any, batch_size: int) -> dict[str, float]:
        """Attack-specific metrics of the loaded global model, such as backdoor success."""
        return {}


def random_signs(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """A fixed random +1/-1 direction, drawn on CPU so that it is the same on every device."""
    generator = torch.Generator().manual_seed(derive_seed(seed, "attack_direction"))
    return (torch.randint(0, 2, (dim,), generator=generator) * 2 - 1).float().to(device)


def own_statistics(updates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard deviation per coordinate, as estimated by the malicious clients."""
    return updates.mean(dim=0), updates.std(dim=0)


def require_collusion(num_malicious: int, name: str) -> None:
    if num_malicious < 2:
        raise ConfigError(f"{name} estimates a spread, so it needs at least 2 malicious clients")


def alie_z(num_clients: int, num_malicious: int) -> float:
    """z_max from Baruch et al. (2019)."""
    supporters = math.floor(num_clients / 2 + 1) - num_malicious
    honest = num_clients - num_malicious
    quantile = (honest - supporters) / honest
    return torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(quantile)).item()


def make_context(
    attack: Attack,
    round_index: int,
    global_params: torch.Tensor,
    updates: torch.Tensor,
    malicious: list[int],
    defence: Any,
    own_data: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    train: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> AttackContext:
    return AttackContext(
        round_index=round_index,
        global_params=global_params,
        malicious=malicious,
        own_updates=updates[malicious],
        all_updates=updates if attack.knowledge >= Knowledge.ALL_UPDATES else None,
        defence=defence if attack.knowledge >= Knowledge.WHITE_BOX else None,
        own_data=own_data,
        train=train,
    )


def honest_updates(context: AttackContext) -> torch.Tensor:
    """The honest clients' updates, for attacks that know every update."""
    updates = context.all_updates
    honest = torch.ones(len(updates), dtype=torch.bool, device=updates.device)
    honest[context.malicious] = False
    return updates[honest]


@ATTACKS.register(NO_ATTACK)
class NoAttack(Attack):
    """A clean run: no client is malicious, so this is never asked to craft an update."""
