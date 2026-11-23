"""Min-sum optimised attack. Source: Shejwalkar and Houmansadr, NDSS 2021.

As min-max, but `gamma` is the largest value for which the malicious update's sum of
squared distances to the honest updates is at most the largest such sum of any honest
update (equation 7). Settings and deviations are those of min_max.py.
"""

from __future__ import annotations

import torch

from temporal_fl.attacks.min_max import OptimisedAttack
from temporal_fl.federation.updates import pairwise_squared_distances
from temporal_fl.registry import ATTACKS


@ATTACKS.register("min_sum")
class MinSum(OptimisedAttack):
    def limit(self, benign: torch.Tensor) -> float:
        return pairwise_squared_distances(benign).sum(dim=1).max().item()

    def distance(self, malicious: torch.Tensor, benign: torch.Tensor) -> float:
        return (benign - malicious).square().sum().item()
