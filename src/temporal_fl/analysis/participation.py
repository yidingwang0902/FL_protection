"""Measure each client's contribution from the round logs of trust-weighted detectors."""

from itertools import groupby


def client_histories(records, num_clients, *, start_round=6):
    """Summarise consecutive, finite round records in the observed window.

    The caller validates run ordering. Return and relapse follow the first
    scored zero. A blank return after exclusion means the wait is censored.
    """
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
        first_zero = zero_rounds[0] if zero_rounds else None
        first_return = first_relapse = None
        if first_zero is not None:
            first_return = next((r["round"] for r in scored
                                 if r["round"] > first_zero and r["trust"][client] > 0), None)
            if first_return is not None:
                first_relapse = next((t for t in zero_rounds if t > first_return), None)
        streaks = groupby(enumerate(zero_rounds), key=lambda pair: pair[1] - pair[0])
        longest = max((sum(1 for _ in streak) for _, streak in streaks), default=0)
        yield {
            "client": client, "scored_rounds": len(scored), "first_flag": first_flag,
            "first_zero_after_warmup": first_zero,
            "zero_rounds": len(zero_rounds), "longest_zero_streak": longest,
            "zero_from_first_to_end": first_zero is not None and first_return is None,
            "first_return_round": first_return,
            "rounds_to_return": first_return - first_zero if first_return is not None else None,
            "first_relapse_round": first_relapse,
            "final_positive_streak": scored[-1]["round"] - zero_rounds[-1] if zero_rounds else len(scored),
        }
