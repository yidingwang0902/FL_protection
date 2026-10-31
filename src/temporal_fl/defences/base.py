"""Defence interface; aggregators and detectors report separately.

An aggregator leaves `trust` and `scores` as None: it says nothing about clients,
which is different from flagging none of them. Detection metrics must treat None
as "not applicable", never as a recall of zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DefenceOutput:
    update: torch.Tensor  # aggregated update, shape (dim,)
    trust: torch.Tensor | None = None  # per-client trust in [0, 1], shape (n,)
    scores: torch.Tensor | None = None  # per-client suspicion scores, shape (n,)


class Defence:
    """Turns the round's submitted updates into one update. May keep state across rounds."""

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        """Create all defence state on `device`, so it works on both CPU and GPU."""

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        """`updates` has shape (n, dim) and `round_index` starts at 1."""
        raise NotImplementedError
