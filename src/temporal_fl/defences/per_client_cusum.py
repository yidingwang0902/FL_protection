"""Plain per-client CUSUM monitoring (FedRR). Source: arXiv 2310.01537.

Phase I, rounds 1 to `calibration_rounds`: every update is kept, and PCA of all of
them gives the `q` principal directions that explain `variance_share` of the variance.
Phase II: each client's statistic is the norm of its update outside that subspace.
The statistics are ranked within the round, turned into normal scores
`Z = Phi^-1((rank - U) / n)` with `U` uniform, and accumulated per client as
`S = max(0, S + Z - reference)`. The paper calls `reference` d and suggests about half
the expected shift in Z. A client is flagged once `S` exceeds `threshold`, which the
paper sets for a target in-control run length (see
`temporal_fl.theory.false_alarm.fedrr_threshold`). The paper's values for 5 clients
are d 0.4, 0.5 or 0.6 with threshold 3.84, 3.28 or 2.77, for a run length of 30.
`fedrr_threshold` reproduces these when d is subtracted in full, so that is how d is
used here.

With `statistic: norm` the residual is replaced by the update norm and Phase I has no
subspace, which is the paper's own benchmark.

Deviations:
- The paper raises one alarm, for the client with the largest `S`. Here every client
  above the threshold is flagged, because there can be several attackers.
- The paper's Algorithm 2 still averages every client after an alarm, while its
  introduction says detected clients are excluded. Here flagged clients are excluded
  from the aggregate from the round they are flagged, and stay excluded.
- Phase I updates are kept on the device, so memory grows with model size.
- Exact ties receive the midpoint of their shared rank interval. Untied observations
  retain the randomized within-rank normal score.
"""

from __future__ import annotations

import torch

from temporal_fl.defences.base import Defence, DefenceOutput, mean_of_kept
from temporal_fl.registry import DEFENCES, ConfigError
from temporal_fl.seeding import derive_seed

STATISTICS = ("residual", "norm")
# Bound each double-precision sample-by-feature block to 32 MiB.
_BLOCK_BYTES = 32 * 1024**2


@DEFENCES.register("per_client_cusum")
class PerClientCusum(Defence):
    def __init__(
        self,
        *,
        calibration_rounds: int,
        variance_share: float,
        reference: float,
        threshold: float,
        statistic: str,
    ) -> None:
        if calibration_rounds < 1:
            raise ConfigError(f"calibration_rounds must be at least 1, got {calibration_rounds}")
        if not 0 < variance_share <= 1:
            raise ConfigError(f"variance_share must be within 0..1, got {variance_share}")
        if reference <= 0 or threshold <= 0:
            raise ConfigError(
                f"reference and threshold must be positive, got {reference} and {threshold}"
            )
        if statistic not in STATISTICS:
            raise ConfigError(f"statistic must be one of {STATISTICS}, got {statistic!r}")
        self.calibration_rounds = calibration_rounds
        self.variance_share = variance_share
        self.reference = reference
        self.threshold = threshold
        self.statistic = statistic

    def setup(self, num_clients: int, dim: int, device: torch.device) -> None:
        self.scores = torch.zeros(num_clients, device=device)
        self.flagged = torch.zeros(num_clients, dtype=torch.bool, device=device)
        self.calibration: list[torch.Tensor] = []
        self.basis: torch.Tensor | None = None
        self.generator = torch.Generator().manual_seed(derive_seed(0, "fedrr"))
        self.normal = torch.distributions.Normal(0.0, 1.0)

    def aggregate(self, updates: torch.Tensor, round_index: int) -> DefenceOutput:
        if round_index <= self.calibration_rounds:
            if self.statistic == "residual":
                self.calibration.append(updates.clone())
            if round_index == self.calibration_rounds and self.statistic == "residual":
                self.basis = self._principal_basis()
                self.calibration = []
            return DefenceOutput(
                update=updates.mean(dim=0),
                trust=torch.ones_like(self.scores),
                scores=self.scores.clone(),
                flagged=self.flagged.clone(),
            )

        statistic = self._statistic(updates)
        count = len(statistic)
        ordered = statistic.sort().values
        low = torch.searchsorted(ordered, statistic)
        high = torch.searchsorted(ordered, statistic, right=True)
        uniform = torch.rand(count, generator=self.generator).to(updates.device)
        position = torch.where(high - low > 1, (low + high) * 0.5, high - uniform)
        z = self.normal.icdf((position / count).clamp(1e-6, 1 - 1e-6))
        self.scores = (self.scores + z - self.reference).clamp(min=0.0)
        self.flagged |= self.scores > self.threshold
        return DefenceOutput(
            update=mean_of_kept(updates, ~self.flagged),
            trust=(~self.flagged).float(),
            scores=self.scores.clone(),
            flagged=self.flagged.clone(),
        )

    def _principal_basis(self) -> torch.Tensor:
        """Recover feature-space PCA from a sample Gram matrix for wide models."""
        first = self.calibration[0]
        clients, dim = first.shape
        samples = clients * len(self.calibration)
        if dim < samples:
            centred = torch.cat(self.calibration)
            centred.sub_(centred.mean(dim=0))
            _, values, directions = torch.linalg.svd(centred, full_matrices=False)
            q = self._components(values.double().square().cpu())
            return directions[:q].T.contiguous()

        width = max(1, _BLOCK_BYTES // (8 * samples))

        def blocks():
            for start in range(0, dim, width):
                columns = slice(start, start + width)
                block = torch.cat([part[:, columns] for part in self.calibration]).double()
                block.sub_(block.mean(dim=0))
                yield columns, block

        gram = torch.zeros((samples, samples), dtype=torch.float64, device=first.device)
        for _, block in blocks():
            gram.addmm_(block, block.T)
        values, vectors = torch.linalg.eigh(gram.cpu())
        energy = values.flip(0).clamp_min(0)
        # Roundoff in the Gram matrix can create spurious null-space eigenvalues.
        energy[energy <= energy[0] * samples * torch.finfo(energy.dtype).eps] = 0
        q = self._components(energy)
        basis = first.new_empty((dim, q))
        if q:
            scaled = (vectors[:, -q:].flip(1) / energy[:q].sqrt()).to(first.device)
            for columns, block in blocks():
                basis[columns] = block.T @ scaled
        return basis

    def _components(self, energy: torch.Tensor) -> int:
        cumulative = energy.cumsum(dim=0)
        if cumulative[-1] == 0:
            return 0
        return int(torch.searchsorted(cumulative, cumulative[-1] * self.variance_share)) + 1

    def _statistic(self, updates: torch.Tensor) -> torch.Tensor:
        if self.statistic == "norm":
            return updates.norm(dim=1)
        coordinates = updates @ self.basis
        width = max(1, _BLOCK_BYTES // (updates.element_size() * len(updates)))
        squared_norm = updates.new_zeros(len(updates))
        for start in range(0, updates.shape[1], width):
            columns = slice(start, start + width)
            residual = updates[:, columns] - coordinates @ self.basis[columns].T
            squared_norm += residual.square().sum(dim=1)
        return squared_norm.sqrt()
