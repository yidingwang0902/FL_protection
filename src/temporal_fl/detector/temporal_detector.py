"""Compose the stages into the per-round detector.

Each stage has its own switch, for the ablation. During warm-up the detector learns and
scores, but trusts everyone and flags no one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from temporal_fl.detector.common_motion import remove_common_motion
from temporal_fl.detector.cusum import Cusum
from temporal_fl.detector.peer_calibration import robust_z
from temporal_fl.detector.persistence import Persistence
from temporal_fl.detector.protected_baseline import ProtectedBaseline
from temporal_fl.detector.response import trust_from_scores
from temporal_fl.registry import ConfigError


@dataclass(frozen=True)
class DetectorResult:
    trust: torch.Tensor
    scores: torch.Tensor
    flagged: torch.Tensor


class TemporalDetector:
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
        if not (0 < alpha <= 1 and 0 < beta <= 1):
            raise ConfigError(f"alpha and beta must be within 0..1, got {alpha} and {beta}")
        if not 0 <= freeze_level < threshold:
            raise ConfigError(
                f"need 0 <= freeze_level < threshold, got {freeze_level} and {threshold}"
            )
        if slack < 0 or warmup < 0:
            raise ConfigError(f"slack and warmup must not be negative, got {slack} and {warmup}")
        self.threshold = threshold
        self.warmup = warmup
        self.use_common_motion = use_common_motion
        self.use_baseline = use_baseline
        self.use_peer_calibration = use_peer_calibration
        self.graduated_response = graduated_response
        self.baseline = ProtectedBaseline(alpha, freeze_level, protect_baseline, seed_from_peers)
        self.persistence = Persistence(beta, use_persistence)
        self.cusum = Cusum(slack, use_cusum)

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.cusum.initialise(torch.zeros(num_clients, device=device))

    @torch.no_grad()
    def step(self, updates: torch.Tensor, round_index: int) -> DetectorResult:
        corrected = remove_common_motion(updates) if self.use_common_motion else updates
        if round_index == 1:
            self.baseline.initialise(corrected)
            self.persistence.initialise(corrected)

        residual = corrected - self.baseline.values if self.use_baseline else corrected
        statistic = self.persistence.step(residual)
        evidence = robust_z(statistic) if self.use_peer_calibration else statistic
        scores = self.cusum.step(evidence)

        if round_index > 1:
            self.baseline.update(corrected, scores)

        if round_index <= self.warmup:
            trust = torch.ones_like(scores)
            flagged = torch.zeros_like(scores).bool()
        else:
            trust = trust_from_scores(scores, self.threshold, self.graduated_response)
            flagged = scores >= self.threshold
        return DetectorResult(trust, scores.clone(), flagged)
