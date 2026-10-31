"""Attack interface, including the adversary's knowledge level.

An attack only receives what its knowledge level allows. Reaching for anything
else finds None and fails, so a weaker threat model cannot quietly use more
information than it claims.

Clients are numbered from 0 and rounds from 1. Before `attack.start_round` the
malicious clients behave honestly, and `craft` is not called.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

import torch

from temporal_fl.registry import ATTACKS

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


class Attack:
    """Replaces the malicious clients' updates."""

    knowledge = Knowledge.OWN_UPDATES

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        """Create any attack state on `device`."""

    def craft(self, context: AttackContext) -> torch.Tensor:
        """Return the submitted updates, shape (m, dim), in the order of `context.malicious`."""
        raise NotImplementedError


def make_context(
    attack: Attack,
    round_index: int,
    global_params: torch.Tensor,
    updates: torch.Tensor,
    malicious: list[int],
    defence: Any,
) -> AttackContext:
    return AttackContext(
        round_index=round_index,
        global_params=global_params,
        malicious=malicious,
        own_updates=updates[malicious],
        all_updates=updates if attack.knowledge >= Knowledge.ALL_UPDATES else None,
        defence=defence if attack.knowledge >= Knowledge.WHITE_BOX else None,
    )


@ATTACKS.register(NO_ATTACK)
class NoAttack(Attack):
    """A clean run: no client is malicious, so this is never asked to craft an update."""
