"""Honest local training; returns the update (local minus global weights)."""

from __future__ import annotations

import torch
from torch import nn

from temporal_fl.config import TrainingConfig
from temporal_fl.federation.updates import flatten_parameters, load_parameters


def local_update(
    model: nn.Module,
    global_params: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    training: TrainingConfig,
) -> tuple[torch.Tensor, float]:
    """Train from the global weights; return the update and the mean training loss.

    One model object is shared by all clients, to save memory. Batch order comes from
    the CPU random stream, so it is the same on CPU and GPU.
    """
    load_parameters(model, global_params)
    model.train()
    optimiser = torch.optim.SGD(
        model.parameters(),
        lr=training.lr,
        momentum=training.momentum,
        weight_decay=training.weight_decay,
    )
    total_loss = 0.0
    for _ in range(training.local_epochs):
        order = torch.randperm(len(y)).to(x.device)
        for batch in order.split(training.batch_size):
            optimiser.zero_grad()
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(batch)
    return flatten_parameters(model) - global_params, total_loss / (training.local_epochs * len(y))
