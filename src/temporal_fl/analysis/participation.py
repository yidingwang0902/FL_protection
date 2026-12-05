"""Measure each client's contribution from the round logs of trust-weighted detectors."""

from itertools import groupby


def client_histories(records, num_clients, *, start_round=6):
    """Summarise consecutive, finite round records; the caller validates run ordering."""
    for record in records:
        weights, flags = record.get("trust", []), record.get("flagged", [])
        if len(weights) != num_clients or len(flags) != num_clients:
            raise ValueError(f"Missing client weights or flags in round {record['round']}")
        for weight, flag in zip(weights, flags):
            if not 0 <= weight <= 1 or type(flag) is not bool or flag != (weight == 0):
                raise ValueError(f"Inconsistent trust and flags in round {record['round']}")

    scored = [r for r in records if r["round"] >= start_round]
    for client in range(num_clients):
        first_flag = next((r["round"] for r in records if r["flagged"][client]), None)
        zero_rounds = [r["round"] for r in scored if r["trust"][client] == 0]
        streaks = groupby(enumerate(zero_rounds), key=lambda pair: pair[1] - pair[0])
        longest = max((sum(1 for _ in streak) for _, streak in streaks), default=0)
        yield {
            "client": client, "scored_rounds": len(scored), "first_flag": first_flag,
            "first_zero_after_warmup": zero_rounds[0] if zero_rounds else None,
            "zero_rounds": len(zero_rounds), "longest_zero_streak": longest,
            "zero_from_first_to_end": bool(zero_rounds) and len(zero_rounds) == scored[-1]["round"] - zero_rounds[0] + 1,
        }
