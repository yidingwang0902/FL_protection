"""Stage 2: per-client baseline, frozen once a client becomes suspicious.

By default the baseline starts from each client's first update. A client that attacks
from round 1 therefore defines its own normal, a known weakness of this version.

With `from_peers`, the baseline starts from the peers' median instead, and a client's
baseline is reset to the median of the unfrozen clients' baselines when it freezes.
A frozen baseline then holds no noise of that client's own, which is what lets the
freeze create a fake persistent direction. This option is a design candidate.
"""

from __future__ import annotations

import torch

from temporal_fl.federation.updates import coordinate_median


class ProtectedBaseline:
    def __init__(self, alpha: float, freeze_level: float, protect: bool, from_peers: bool) -> None:
        self.alpha = alpha
        self.freeze_level = freeze_level
        self.protect = protect
        self.from_peers = from_peers

    def initialise(self, corrected: torch.Tensor) -> None:
        if self.from_peers:
            self.values = coordinate_median(corrected).expand_as(corrected).clone()
        else:
            self.values = corrected.clone()
        self.frozen = torch.zeros(len(corrected), dtype=torch.bool, device=corrected.device)

    def update(self, corrected: torch.Tensor, scores: torch.Tensor) -> None:
        """Move each baseline towards its client, unless that client is frozen."""
        active = scores <= self.freeze_level if self.protect else torch.ones_like(scores).bool()
        self.values[active] += self.alpha * (corrected[active] - self.values[active])
        newly_frozen = ~active & ~self.frozen
        if self.from_peers and newly_frozen.any() and active.any():
            # torch.where, because a broadcast masked assignment fails on deterministic CUDA.
            peers = coordinate_median(self.values[active]).unsqueeze(0)
            self.values = torch.where(newly_frozen.unsqueeze(1), peers, self.values)
        self.frozen = ~active
