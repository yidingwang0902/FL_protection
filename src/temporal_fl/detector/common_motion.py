"""Stage 1: remove the motion shared by the majority (coordinate-wise median)."""

from __future__ import annotations

import torch

from temporal_fl.federation.updates import coordinate_median


def remove_common_motion(updates: torch.Tensor) -> torch.Tensor:
    return updates - coordinate_median(updates)
