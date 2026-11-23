"""Per-round percentile of each attacker's norm, cosine and Krum score among honest clients.

A percentile of 0 means below every honest client, and 100 means above every honest
client. The audit asks whether an attacker can be told apart in one round, so it
compares what attackers submit against what honest clients submit in the same round.

An honest client's cosine is measured against the mean of the other honest clients,
so that it is not compared with an average that contains itself.

Norm and cosine are two-sided, because being unusually small or unusually similar to
the mean is also detectable. Krum is one-sided: a low score is what Krum rewards.
"""

from __future__ import annotations

from typing import Any

import torch

from temporal_fl.federation.updates import pairwise_squared_distances

STATISTICS = ("norm", "cosine", "krum")


def audit_round(updates: torch.Tensor, malicious: list[int]) -> dict[str, list[float]]:
    """Return each attacker's percentile for each statistic."""
    count = len(updates)
    attackers = torch.zeros(count, dtype=torch.bool, device=updates.device)
    attackers[malicious] = True
    honest = ~attackers
    num_honest = int(honest.sum())

    honest_total = updates[honest].sum(dim=0)
    references = (honest_total / num_honest).expand(count, -1).clone()
    references[honest] = (honest_total - updates[honest]) / (num_honest - 1)
    cosines = torch.nn.functional.cosine_similarity(updates, references, dim=1)

    distances = pairwise_squared_distances(updates)
    distances.fill_diagonal_(float("inf"))
    neighbours = max(count - len(malicious) - 2, 1)
    krum = distances.sort(dim=1).values[:, :neighbours].sum(dim=1)

    values = {"norm": updates.norm(dim=1), "cosine": cosines, "krum": krum}
    return {
        name: [
            100 * (statistic[honest] < statistic[client]).float().mean().item()
            for client in malicious
        ]
        for name, statistic in values.items()
    }


def stealth_summary(records: list[dict[str, Any]]) -> dict[str, float] | None:
    """Fraction of attacker-rounds inside the honest range, per statistic and in all three."""
    audited = [record["stealth"] for record in records if "stealth" in record]
    if not audited:
        return None

    def inside(name: str) -> torch.Tensor:
        percentiles = torch.tensor([round_audit[name] for round_audit in audited])
        if name == "krum":
            return percentiles < 100
        return (percentiles > 0) & (percentiles < 100)

    results = {name: inside(name) for name in STATISTICS}
    together = results["norm"] & results["cosine"] & results["krum"]
    summary = {f"{name}_inside": mask.float().mean().item() for name, mask in results.items()}
    summary["all_inside"] = together.float().mean().item()
    return summary
