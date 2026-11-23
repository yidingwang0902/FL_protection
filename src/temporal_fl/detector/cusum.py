"""Stage 4b: one-sided CUSUM evidence accumulation with slack.

With this stage switched off, the score is this round's excess over the slack alone.
"""

from __future__ import annotations

import torch


class Cusum:
    def __init__(self, slack: float, enabled: bool) -> None:
        self.slack = slack
        self.enabled = enabled

    def initialise(self, like: torch.Tensor) -> None:
        self.scores = torch.zeros_like(like)

    def step(self, evidence: torch.Tensor) -> torch.Tensor:
        previous = self.scores if self.enabled else torch.zeros_like(self.scores)
        self.scores = (previous + evidence - self.slack).clamp(min=0.0)
        return self.scores
