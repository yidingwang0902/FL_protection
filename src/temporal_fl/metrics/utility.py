"""Test accuracy and loss of the global model."""

from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def evaluate(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int
) -> dict[str, float]:
    model.eval()
    correct = 0
    total_loss = 0.0
    for batch_x, batch_y in zip(x.split(batch_size), y.split(batch_size)):
        logits = model(batch_x)
        total_loss += nn.functional.cross_entropy(logits, batch_y, reduction="sum").item()
        correct += (logits.argmax(dim=1) == batch_y).sum().item()
    return {"test_accuracy": correct / len(y), "test_loss": total_loss / len(y)}
