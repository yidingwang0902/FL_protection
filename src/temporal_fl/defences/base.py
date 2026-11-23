"""Defence interface; aggregators and detectors report separately.

An aggregator leaves `trust` and `scores` as None: it says nothing about clients,
which is different from flagging none of them. Detection metrics must treat None
as "not applicable", never as a recall of zero.

A defence that needs a clean root dataset on the server, as FLTrust does, sets
`root_size`. The server then trains on that many training samples every round and
passes the resulting update to `begin_round`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DefenceOutput:
    update: torch.Tensor  # aggregated update, shape (dim,)
    trust: torch.Tensor | None = None  # per-client trust in [0, 1], shape (n,)
    scores: torch.Tensor | None = None  # per-client suspicion scores, shape (n,)
    flagged: torch.Tensor | None = None  # per-client detection decision, shape (n,)


class Defence:
    """Turns the round's submitted updates into one update. May keep state across rounds."""

    root_size = 0

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        """Create all defence state on `device`, so it works on both CPU and GPU."""

    def begin_round(
        self, round_index: int, global_params: torch.Tensor, root_update: torch.Tensor | None
    ) -> None:
        """Called before the round's updates arrive, with the current global model."""

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        """`updates` has shape (n, dim) and `round_index` starts at 1."""
        raise NotImplementedError


def mean_of_kept(updates: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """Mean of the kept updates. With none kept the round is skipped, not averaged."""
    if not kept.any():
        return torch.zeros_like(updates[0])
    return updates[kept].mean(dim=0)
