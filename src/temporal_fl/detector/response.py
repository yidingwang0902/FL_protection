"""Stage 5: graduated, reversible mapping from evidence to trust weights.

Trust falls linearly from 1 to 0 as the score reaches the threshold. With this stage
switched off, trust is a hard decision: 1 below the threshold and 0 at or above it.
"""

from __future__ import annotations

import torch


def trust_from_scores(scores: torch.Tensor, threshold: float, graduated: bool) -> torch.Tensor:
    if graduated:
        return (1 - scores / threshold).clamp(min=0.0, max=1.0)
    return (scores < threshold).to(scores.dtype)
