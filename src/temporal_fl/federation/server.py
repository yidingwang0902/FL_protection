"""Run rounds: collect updates, apply attacks, aggregate, evaluate, log."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Iterator

import torch
from torch import nn

from temporal_fl.attacks.base import Attack, make_context
from temporal_fl.config import BenignShift, ExperimentConfig, TrainingConfig
from temporal_fl.data.datasets import DatasetBundle
from temporal_fl.defences.base import Defence
from temporal_fl.federation.client import local_update
from temporal_fl.federation.updates import flatten_parameters, load_parameters
from temporal_fl.metrics.cost import peak_memory_mb, timed
from temporal_fl.metrics.stealth import audit_round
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
    attack.setup(num_clients, dim, device, seed)
    defence.setup(num_clients, dim, device)
    updates = torch.empty(num_clients, dim, device=device)
    audit = config.evaluation.stealth_audit and num_clients - len(malicious) >= 2
    root = _root_indices(defence.root_size, len(data.train_y), seed, device)
    own_data = [(data.train_x[shards[c]], data.train_y[shards[c]]) for c in malicious]

    def train(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return local_update(model, global_params, x, y, config.training)[0]

    root_training = _matched_training(config, shards, defence.root_size)
    pause, shift = config.attack_pause, config.benign_shift

    for round_index in range(1, federation.rounds + 1):
        record: dict[str, Any] = {"round": round_index}
        if shift and round_index == shift.round:
            shards, record["benign_shift"] = _exchange_examples(shards, shift, seed, data)
        train_loss = 0.0
        with timed(record, "train_seconds", device):
            for client, shard in enumerate(shards):
                torch.manual_seed(derive_seed(seed, "client", client, round_index))
                updates[client], loss = local_update(
                    model, global_params, data.train_x[shard], data.train_y[shard], config.training
                )
                train_loss += loss / num_clients
        record["train_loss"] = train_loss

        with timed(record, "defence_setup_seconds", device):
            root_update = None
            if root is not None:
                torch.manual_seed(derive_seed(seed, "root", round_index))
                root_update = local_update(
                    model, global_params, data.train_x[root], data.train_y[root], root_training
                )[0]
            defence.begin_round(round_index, global_params, root_update)

        attack_active = bool(malicious) and round_index >= config.attack.start_round
        if pause:
            attack_active = attack_active and not pause.start_round <= round_index < pause.end_round
            record["attack_active"] = attack_active
        if attack_active:
            torch.manual_seed(derive_seed(seed, "attack", round_index))
            context = make_context(
                attack, round_index, global_params, updates, malicious, defence, own_data, train
            )
            crafted = attack.craft(context)
            if crafted.shape != (len(malicious), dim):
                raise ValueError(f"attack returned shape {tuple(crafted.shape)}")
            updates[malicious] = crafted
            if audit:
                record["stealth"] = audit_round(updates, malicious)

        with timed(record, "defence_seconds", device):
            output = defence.aggregate(updates, round_index)
        if output.trust is not None:
            record["trust"] = output.trust.tolist()
        if output.scores is not None:
            record["scores"] = output.scores.tolist()
        if output.flagged is not None:
            record["flagged"] = output.flagged.tolist()
        if not torch.isfinite(output.update).all():
            record["peak_memory_mb"] = peak_memory_mb(device)
            yield {**record, "diverged": True}
            return

        global_params += federation.server_lr * output.update
        if round_index % config.evaluation.every_rounds == 0 or round_index == federation.rounds:
            record.update(_evaluate(model, global_params, data, config.evaluation.batch_size))
            record.update(attack.evaluate(model, data, config.evaluation.batch_size))
        record["peak_memory_mb"] = peak_memory_mb(device)
        yield record


def _exchange_examples(
    shards: list[torch.Tensor], shift: BenignShift, seed: int, data: DatasetBundle
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Swap equal-sized random subsets while preserving the federation's data."""
    first, second = shift.clients
    left, right = shards[first].clone(), shards[second].clone()
    count = max(1, int(min(len(left), len(right)) * shift.fraction))
    generator = torch.Generator().manual_seed(derive_seed(seed, "benign_shift"))
    left_idx = torch.randperm(len(left), generator=generator)[:count].to(left.device)
    right_idx = torch.randperm(len(right), generator=generator)[:count].to(right.device)
    left[left_idx], right[right_idx] = right[right_idx], left[left_idx]
    exchanged = shards.copy()
    exchanged[first], exchanged[second] = left, right

    def class_counts(shard):
        return torch.bincount(data.train_y[shard].cpu(), minlength=data.num_classes).tolist()

    return exchanged, {
        "clients": shift.clients,
        "exchanged_per_client": count,
        "class_counts_before": [class_counts(shards[client]) for client in shift.clients],
        "class_counts_after": [class_counts(exchanged[client]) for client in shift.clients],
    }


def _matched_training(
    config: ExperimentConfig, shards: list[torch.Tensor], root_size: int
) -> TrainingConfig:
    """Training settings that give the root dataset as many SGD steps as a median client.

    FLTrust trains the server with the clients' learning rate and number of local
    iterations. A small root dataset gives far fewer batches per epoch, so the server
    trains for more epochs instead. Otherwise its short update, to which FLTrust
    rescales every client, would slow training down.
    """
    if root_size <= 0:
        return config.training
    batch = config.training.batch_size
    client_batches = sorted(math.ceil(len(shard) / batch) for shard in shards)
    median_batches = client_batches[len(client_batches) // 2]
    root_batches = math.ceil(root_size / batch)
    epochs = config.training.local_epochs * math.ceil(median_batches / root_batches)
    return dataclasses.replace(config.training, local_epochs=epochs)


def _root_indices(
    size: int, num_samples: int, seed: int, device: torch.device
) -> torch.Tensor | None:
    """A fixed random root dataset drawn from the training set, for defences that need one.

    The root samples may also belong to a client, as when a server collects a small
    clean set of its own from the same distribution.
    """
    if size <= 0:
        return None
    generator = torch.Generator().manual_seed(derive_seed(seed, "root_dataset"))
    return torch.randperm(num_samples, generator=generator)[:size].to(device)


def _evaluate(
    model: nn.Module, global_params: torch.Tensor, data: DatasetBundle, batch_size: int
) -> dict[str, float]:
    load_parameters(model, global_params)
    return evaluate(model, data.test_x, data.test_y, batch_size)
