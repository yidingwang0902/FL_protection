"""Run rounds: collect updates, apply attacks, aggregate, evaluate, log."""

from __future__ import annotations

from typing import Any, Iterator

import torch
from torch import nn

from temporal_fl.attacks.base import Attack, make_context
from temporal_fl.config import ExperimentConfig
from temporal_fl.data.datasets import DatasetBundle
from temporal_fl.defences.base import Defence
from temporal_fl.federation.client import local_update
from temporal_fl.federation.updates import flatten_parameters, load_parameters
from temporal_fl.metrics.utility import evaluate
from temporal_fl.seeding import derive_seed


def run_rounds(
    config: ExperimentConfig,
    seed: int,
    data: DatasetBundle,
    shards: list[torch.Tensor],
    model: nn.Module,
    attack: Attack,
    defence: Defence,
    malicious: list[int],
) -> Iterator[dict[str, Any]]:
    """Yield one record per round. Stops early if the aggregated update is not finite."""
    federation = config.federation
    device = data.train_x.device
    global_params = flatten_parameters(model).clone()
    num_clients, dim = federation.num_clients, global_params.numel()
    attack.setup(num_clients, dim, device)
    defence.setup(num_clients, dim, device)
    updates = torch.empty(num_clients, dim, device=device)

    for round_index in range(1, federation.rounds + 1):
        train_loss = 0.0
        for client, shard in enumerate(shards):
            torch.manual_seed(derive_seed(seed, "client", client, round_index))
            updates[client], loss = local_update(
                model, global_params, data.train_x[shard], data.train_y[shard], config.training
            )
            train_loss += loss / num_clients

        if malicious and round_index >= config.attack.start_round:
            context = make_context(attack, round_index, global_params, updates, malicious, defence)
            crafted = attack.craft(context)
            if crafted.shape != (len(malicious), dim):
                raise ValueError(f"attack returned shape {tuple(crafted.shape)}")
            updates[malicious] = crafted

        output = defence.aggregate(updates, round_index)
        record: dict[str, Any] = {"round": round_index, "train_loss": train_loss}
        if output.trust is not None:
            record["trust"] = output.trust.tolist()
        if output.scores is not None:
            record["scores"] = output.scores.tolist()

        if not torch.isfinite(output.update).all():
            yield {**record, "diverged": True}
            return

        global_params += federation.server_lr * output.update
        if round_index % config.evaluation.every_rounds == 0 or round_index == federation.rounds:
            record.update(_evaluate(model, global_params, data, config.evaluation.batch_size))
        yield record


def _evaluate(
    model: nn.Module, global_params: torch.Tensor, data: DatasetBundle, batch_size: int
) -> dict[str, float]:
    load_parameters(model, global_params)
    return evaluate(model, data.test_x, data.test_y, batch_size)
