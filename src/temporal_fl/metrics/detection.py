"""Client-level TPR/FPR, ROC-AUC, delay from attack onset, time to first false alarm.

TPR and FPR count distinct clients. Submission flag rates count client-rounds.
An attacker counts as detected if flagged during observed active rounds. Pause
and restart have additional window-specific measures. Clean FPR uses all clients.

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

    active = [r for r in monitored if r["round"] >= start and r.get("attack_active", True)]

    def first_flag(client: int, window: list[dict]) -> int | None:
        for record in window:
            if record["flagged"][client]:
                return record["round"]
        return None

    attacker_flags = [first_flag(client, active) for client in malicious]
    honest_flags = [first_flag(client, monitored) for client in honest]
    detected = [round_index for round_index in attacker_flags if round_index is not None]
    false_alarms = [round_index for round_index in honest_flags if round_index is not None]

    def flag_rate(clients: list[int], rounds: list[dict]) -> float | None:
        if not clients or not rounds:
            return None
        flags = sum(record["flagged"][client] for record in rounds for client in clients)
        return flags / (len(clients) * len(rounds))

    peak_scores = [max(r["scores"][c] for r in active) for c in range(num_clients)] if active and malicious else []
    scored_honest = [r for r in monitored if r["round"] >= 6]
    streaks = dict.fromkeys(honest, 0)
    longest = 0
    previous_round = None
    for record in scored_honest:
        consecutive = previous_round == record["round"] - 1
        for client in honest:
            previous = streaks[client] if consecutive else 0
            streaks[client] = previous + 1 if record["flagged"][client] else 0
            longest = max(longest, streaks[client])
        previous_round = record["round"]
    result = {
        "tpr": len(detected) / len(malicious) if malicious and active else None,
        "fpr": len(false_alarms) / len(honest),
        "mean_delay": sum(r - start for r in detected) / len(detected) if detected else None,
        "first_false_alarm": min(false_alarms) if false_alarms else None,
        "attacker_flag_rate": flag_rate(malicious, active),
        "honest_flag_rate": flag_rate(honest, monitored),
        "honest_flag_rate_from_round_6": flag_rate(honest, scored_honest),
        "longest_honest_flag_streak_from_round_6": longest if honest and scored_honest else None,
        "tpr_first_20_active_rounds": (
            sum(first_flag(c, active[:20]) is not None for c in malicious) / len(malicious)
            if malicious and len(active) >= 20 else None
        ),
        "roc_auc": roc_auc(
            [peak_scores[client] for client in malicious],
            [peak_scores[client] for client in honest],
        ) if peak_scores else None,
    }
    paused = [r for r in monitored if r["round"] >= start and r.get("attack_active") is False]
    if paused and malicious:
        before = [r for r in active if r["round"] < paused[0]["round"]]
        resumed = [r for r in active if r["round"] > paused[-1]["round"]]
        entering = [c for c in malicious if before and before[-1]["flagged"][c]]
        result["pause"] = {
            "rounds_observed": len(paused),
            "flagged_entering": len(entering),
            "regained_90pct_trust": (
                sum(any(r["trust"][c] >= 0.9 for r in paused) for c in entering)
                if all("trust" in r for r in paused) else None
            ),
            "flag_rate": flag_rate(malicious, paused),
            "restart_flag_rate": flag_rate(malicious, resumed),
        }
    return result


def roc_auc(positive: list[float], negative: list[float]) -> float | None:
    """Probability that a positive outscores a negative, counting ties as a half."""
    if not positive or not negative:
        return None
    wins = sum(
        1.0 if high > low else 0.5 if high == low else 0.0 for high in positive for low in negative
    )
    return wins / (len(positive) * len(negative))
