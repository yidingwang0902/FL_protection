"""Flatten and unflatten model parameters; updates are flat vectors."""

from __future__ import annotations

import torch
from torch import nn

from temporal_fl.registry import ConfigError


def require_parameters_only(model: nn.Module) -> None:
    """Reject floating-point buffers, such as BatchNorm statistics.

    Flat updates carry parameters only, so such buffers would never be aggregated
    and every client would silently share the last trained client's values.
    """
    buffers = [name for name, buffer in model.named_buffers() if buffer.is_floating_point()]
    if buffers:
        raise ConfigError(f"model has floating-point buffers, which are not aggregated: {buffers}")


def flatten_parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])


@torch.no_grad()
def load_parameters(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for parameter in model.parameters():
        size = parameter.numel()
        parameter.copy_(flat[offset : offset + size].view_as(parameter))
        offset += size
    if offset != flat.numel():
        raise ValueError(f"model has {offset} parameters, vector has {flat.numel()}")
