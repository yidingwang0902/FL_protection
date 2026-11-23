"""Client-level TPR/FPR, ROC-AUC, delay from attack onset, time to first false alarm.

Every rate is per client, not per round. A client counts as detected if it is flagged
at any point. A malicious client is only judged from the attack onset, because it
behaves honestly before that. With no attack, FPR is computed over all clients.

An attacker flagged in the onset round has a delay of 0.

"Flagged at any point" suits detectors that accumulate evidence, but a per-round filter
such as DnC removes some clients every round, so over a long run every honest client
is flagged once. The flag rates, the share of monitored rounds in which a client is
flagged, averaged over attackers or over honest clients, compare both kinds fairly.
"""

from __future__ import annotations

from typing import Any


def detection_summary(
    records: list[dict[str, Any]], malicious: list[int], onset: int | None
) -> dict[str, Any] | None:
    """Return None for a defence that makes no detection decisions."""
    monitored = [record for record in records if "flagged" in record]
    if not monitored:
        return None

    num_clients = len(monitored[0]["flagged"])
    attackers = set(malicious)
    honest = [client for client in range(num_clients) if client not in attackers]
    start = onset if onset is not None else 1

    def first_flag(client: int, earliest: int) -> int | None:
        for record in monitored:
            if record["round"] >= earliest and record["flagged"][client]:
                return record["round"]
        return None

    attacker_flags = [first_flag(client, start) for client in malicious]
    honest_flags = [first_flag(client, 1) for client in honest]
    detected = [round_index for round_index in attacker_flags if round_index is not None]
    false_alarms = [round_index for round_index in honest_flags if round_index is not None]

    def flag_rate(clients: list[int], earliest: int) -> float | None:
        rounds = [record for record in monitored if record["round"] >= earliest]
        if not clients or not rounds:
            return None
        flags = sum(record["flagged"][client] for record in rounds for client in clients)
        return flags / (len(clients) * len(rounds))

    peak_scores = [
        max(record["scores"][client] for record in monitored if record["round"] >= start)
        for client in range(num_clients)
    ]
    return {
        "tpr": len(detected) / len(malicious) if malicious else None,
        "fpr": len(false_alarms) / len(honest),
        "mean_delay": sum(r - start for r in detected) / len(detected) if detected else None,
        "first_false_alarm": min(false_alarms) if false_alarms else None,
        "attacker_flag_rate": flag_rate(list(malicious), start),
        "honest_flag_rate": flag_rate(honest, 1),
        "roc_auc": roc_auc(
            [peak_scores[client] for client in malicious],
            [peak_scores[client] for client in honest],
        ),
    }


def roc_auc(positive: list[float], negative: list[float]) -> float | None:
    """Probability that a positive outscores a negative, counting ties as a half."""
    if not positive or not negative:
        return None
    wins = sum(
        1.0 if high > low else 0.5 if high == low else 0.0 for high in positive for low in negative
    )
    return wins / (len(positive) * len(negative))
