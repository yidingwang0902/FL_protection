"""Detector composed with a robust aggregator.

The `detector` defence runs first, on every update, and keeps its state as usual.
Clients it flags are dropped, and the `aggregator` defence combines the rest. Both
are given as `{name, params}`, exactly as a defence is in a config file.

The detector's trust, scores and flags are reported, so detection metrics still apply.
Graduated trust below 1 does not down-weight a kept client, because most robust
aggregators take no weights. If every client is flagged the round is skipped.

The aggregator sees fewer clients after a flag, so it must accept any number of
clients: `median`, `trimmed_mean` and `geometric_median` do, but `multi_krum` needs
at least `num_selected + num_byzantine` kept clients.
"""

from __future__ import annotations

from typing import Any

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.registry import DEFENCES, ConfigError


def _build(role: str, spec: dict[str, Any]) -> Defence:
    if not isinstance(spec, dict) or set(spec) != {"name", "params"}:
        raise ConfigError(f"composed {role} must be {{name, params}}, got {spec!r}")
    if spec["name"] == "composed":
        raise ConfigError("composed defences cannot be nested")
    return DEFENCES.build(spec["name"], spec["params"])


@DEFENCES.register("composed")
class Composed(Defence):
    def __init__(self, *, detector: dict[str, Any], aggregator: dict[str, Any]) -> None:
        self.monitor = _build("detector", detector)
        self.aggregator = _build("aggregator", aggregator)
        self.root_size = max(self.monitor.root_size, self.aggregator.root_size)
        # Exposes the inner detector to white-box attackers, as `temporal` does.
        self.detector = getattr(self.monitor, "detector", None)

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.monitor.setup(num_clients, dim, device)
        self.aggregator.setup(num_clients, dim, device)

    def begin_round(
        self, round_index: int, global_params: torch.Tensor, root_update: torch.Tensor | None
    ) -> None:
        self.monitor.begin_round(round_index, global_params, root_update)
        self.aggregator.begin_round(round_index, global_params, root_update)

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        monitored = self.monitor.aggregate(updates, round_index)
        if monitored.flagged is None:
            raise ConfigError("the composed detector must make detection decisions")
        kept = ~monitored.flagged
        if kept.any():
            update = self.aggregator.aggregate(updates[kept], round_index).update
        else:
            update = torch.zeros_like(updates[0])
        return DefenceOutput(
            update=update,
            trust=monitored.trust,
            scores=monitored.scores,
            flagged=monitored.flagged,
        )
