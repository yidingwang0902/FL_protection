"""Metric definitions on hand-worked examples."""

from __future__ import annotations

import math

import torch
from torch import nn

from temporal_fl.metrics.utility import evaluate


class FixedLogits(nn.Module):
    """Returns the input as logits."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_accuracy_and_loss_by_hand(device):
    logits = torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 10.0]], device=device)
    labels = torch.tensor([0, 0, 0, 0], device=device)
    result = evaluate(FixedLogits(), logits, labels, batch_size=3)
    # Tied logits count as class 0, so three of the four are correct.
    assert result["test_accuracy"] == 0.75
    expected_loss = (math.log(2) + 2 * math.log(1 + math.exp(-10)) + math.log(1 + math.exp(10))) / 4
    assert math.isclose(result["test_loss"], expected_loss, rel_tol=1e-4)


def test_batch_size_does_not_change_the_result(device):
    logits = torch.randn(20, 3, device=device)
    labels = torch.randint(3, (20,), device=device)
    one = evaluate(FixedLogits(), logits, labels, batch_size=1)
    many = evaluate(FixedLogits(), logits, labels, batch_size=7)
    assert one["test_accuracy"] == many["test_accuracy"]
    assert math.isclose(one["test_loss"], many["test_loss"], rel_tol=1e-5)
