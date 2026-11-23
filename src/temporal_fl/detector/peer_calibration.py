"""Stage 4a: peer-relative robust z-score (median and MAD)."""

from __future__ import annotations

import torch

_MAD_TO_STD = 1.4826


def robust_z(values: torch.Tensor) -> torch.Tensor:
    median = values.median()
    mad = (values - median).abs().median()
    return (values - median) / (_MAD_TO_STD * mad).clamp(min=1e-8)
