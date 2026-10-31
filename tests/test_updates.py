"""Flatten and unflatten are inverses."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from temporal_fl.federation.updates import (
    flatten_parameters,
    load_parameters,
    require_parameters_only,
)
from temporal_fl.registry import ConfigError


def test_flatten_and_load_are_inverses(device):
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).to(device)
    vector = torch.arange(flatten_parameters(model).numel(), dtype=torch.float32, device=device)
    load_parameters(model, vector)
    assert torch.equal(flatten_parameters(model), vector)


def test_wrong_vector_length_is_rejected(device):
    model = nn.Linear(2, 2).to(device)
    with pytest.raises(ValueError, match="parameters"):
        load_parameters(model, torch.zeros(100, device=device))


def test_batch_norm_statistics_are_rejected():
    with pytest.raises(ConfigError, match="buffers"):
        require_parameters_only(nn.BatchNorm2d(4))


def test_models_without_float_buffers_are_accepted():
    require_parameters_only(nn.Linear(2, 2))
