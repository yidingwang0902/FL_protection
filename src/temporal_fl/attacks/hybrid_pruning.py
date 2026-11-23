"""Network-pruning-assisted hybrid Byzantine attack. Source: arXiv 2404.06230.

This is the static Hybrid Sparse Attack (Algorithm 3, option 1). Every attacker submits
`mean - (z_dense * (1 - c) + z_sparse * c) * std` (equation 18), where `c` is a fixed
binary mask selecting about `sparsity` of the coordinates. The dense part is the small
ALIE component that accumulates, and the sparse part is the stronger component. With
`z_dense: null`, it uses ALIE's z_max, as the paper does.

Deviations:
- The mask is random. The paper finds random masks work at moderate sparsity, but it
  also keeps critical layers dense, which needs layer information this interface lacks.
- Statistics come from the attackers' own honest updates, the paper's "estimate" case.
- The paper's dynamic variant (DHSA) is not implemented.
"""

from __future__ import annotations

import torch

from temporal_fl.attacks.base import (
    Attack,
    AttackContext,
    alie_z,
    own_statistics,
    require_collusion,
)
from temporal_fl.registry import ATTACKS, ConfigError
from temporal_fl.seeding import derive_seed


@ATTACKS.register("hybrid_pruning")
class HybridPruning(Attack):
    def __init__(self, *, z_dense: float | None, z_sparse: float, sparsity: float) -> None:
        if not 0 < sparsity < 1:
            raise ConfigError(f"sparsity must be within 0..1, got {sparsity}")
        self.z_dense = z_dense
        self.z_sparse = z_sparse
        self.sparsity = sparsity

    def check_config(self, num_malicious: int, start_round: int, rounds: int) -> None:
        require_collusion(num_malicious, "hybrid_pruning")

    def setup(self, num_clients: int, dim: int, device: torch.device, seed: int) -> None:
        super().setup(num_clients, dim, device, seed)
        generator = torch.Generator().manual_seed(derive_seed(seed, "attack_mask"))
        self.mask = (torch.rand(dim, generator=generator) < self.sparsity).to(device)

    def craft(self, context: AttackContext) -> torch.Tensor:
        count = len(context.malicious)
        z_dense = self.z_dense if self.z_dense is not None else alie_z(self.num_clients, count)
        mean, sigma = own_statistics(context.own_updates)
        scale = torch.where(self.mask, self.z_sparse, z_dense)
        return (mean - scale * sigma).expand(count, -1).clone()
