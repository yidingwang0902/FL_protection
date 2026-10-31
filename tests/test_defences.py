"""Each defence on small synthetic updates, including CPU and GPU devices."""

from __future__ import annotations

import torch

from temporal_fl.registry import DEFENCES


def test_fedavg_is_the_unweighted_mean(device):
    defence = DEFENCES.build("fedavg", {})
    defence.setup(num_clients=3, dim=2, device=device)
    updates = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]], device=device)
    output = defence.aggregate(updates, round_index=1)
    assert torch.equal(output.update, torch.tensor([3.0, 5.0], device=device))
    assert output.update.device.type == device.type


def test_aggregator_reports_no_detection_output(device):
    defence = DEFENCES.build("fedavg", {})
    defence.setup(num_clients=2, dim=1, device=device)
    output = defence.aggregate(torch.zeros(2, 1, device=device), round_index=1)
    assert output.trust is None
    assert output.scores is None
