"""The proposed detector exposed as a defence.

The aggregate is the trust-weighted mean of the updates. If every client has zero
trust the round is skipped, because falling back to a plain mean would readmit the
clients the detector has just removed.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput
from temporal_fl.detector.temporal_detector import TemporalDetector
from temporal_fl.registry import DEFENCES


def trust_weighted_mean(updates: torch.Tensor, trust: torch.Tensor) -> torch.Tensor:
    total = trust.sum()
    if total <= 0:
        return torch.zeros_like(updates[0])
    return (trust.unsqueeze(1) * updates).sum(dim=0) / total


@DEFENCES.register("temporal")
class Temporal(Defence):
    def __init__(
        self,
        *,
        alpha: float,
        beta: float,
        slack: float,
        threshold: float,
        freeze_level: float,
        warmup: int,
        use_common_motion: bool,
        use_baseline: bool,
        protect_baseline: bool,
        seed_from_peers: bool,
        use_persistence: bool,
        use_peer_calibration: bool,
        use_cusum: bool,
        graduated_response: bool,
    ) -> None:
        self.detector = TemporalDetector(
            alpha=alpha,
            beta=beta,
            slack=slack,
            threshold=threshold,
            freeze_level=freeze_level,
            warmup=warmup,
            use_common_motion=use_common_motion,
            use_baseline=use_baseline,
            protect_baseline=protect_baseline,
            seed_from_peers=seed_from_peers,
            use_persistence=use_persistence,
            use_peer_calibration=use_peer_calibration,
            use_cusum=use_cusum,
            graduated_response=graduated_response,
        )

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.detector.setup(num_clients, dim, device)

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        result = self.detector.step(updates, round_index)
        return DefenceOutput(
            update=trust_weighted_mean(updates, result.trust),
            trust=result.trust,
            scores=result.scores,
            flagged=result.flagged,
        )
