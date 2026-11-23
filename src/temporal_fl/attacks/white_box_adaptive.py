"""White-box adaptive attacker that knows the detector and its parameters.

Each attacker submits `own + gamma * r * d`, where `own` is its own honest update, `r`
the median honest norm and `d` a unit direction shared by all attackers: a fixed random
direction kept for the whole attack (`fixed`), or the negative mean honest update
(`negative_mean`). Starting from its own update makes `gamma = 0` exactly honest
behaviour, so the attacker can always stay hidden. Sending the honest mean instead is
itself abnormal for a client, and the detector catches it.

Each round the attacker copies the defence, state included, and tries a value of
`gamma` on the copy. It keeps the largest `gamma`, up to `max_gamma`, for which every
attacker's score stays at most `strength` times the detector threshold and no attacker
is flagged, both this round and for `lookahead` further rounds in which it behaves
honestly. `strength` below 1 trades damage for staying hidden, and the frontier
experiment sweeps it. The search halves the interval `search_steps` times.

The lookahead matters because the detector's memory carries a step forward: an
attacker that checks only the current round can be flagged next round however small
its next step. Future honest updates are unknown, so the lookahead reuses this
round's honest updates, an approximation.

This needs a defence with a `detector` attribute that has a `threshold`, such as
`temporal` or `composed`.
"""

from __future__ import annotations

import copy

import torch

from temporal_fl.attacks.base import (
    Attack,
    AttackContext,
    Knowledge,
    honest_updates,
    random_signs,
)
from temporal_fl.registry import ATTACKS, ConfigError

DIRECTIONS = ("fixed", "negative_mean")


@ATTACKS.register("white_box_adaptive")
class WhiteBoxAdaptive(Attack):
    knowledge = Knowledge.WHITE_BOX

    def __init__(
        self,
        *,
        strength: float,
        direction: str,
        max_gamma: float,
        search_steps: int,
        lookahead: int,
    ) -> None:
        if strength <= 0 or max_gamma <= 0 or search_steps < 1 or lookahead < 0:
            raise ConfigError(
                f"need strength > 0, max_gamma > 0, search_steps >= 1 and lookahead >= 0, "
                f"got {strength}, {max_gamma}, {search_steps} and {lookahead}"
            )
        self.lookahead = lookahead
        if direction not in DIRECTIONS:
            raise ConfigError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
        self.strength = strength
        self.direction_kind = direction
        self.max_gamma = max_gamma
        self.search_steps = search_steps

    def setup(self, num_clients: int, dim: int, device: torch.device, seed: int) -> None:
        super().setup(num_clients, dim, device, seed)
        self.fixed = random_signs(dim, seed, device) / dim**0.5

    def craft(self, context: AttackContext) -> torch.Tensor:
        detector = getattr(context.defence, "detector", None)
        if detector is None or not hasattr(detector, "threshold"):
            raise ConfigError("white_box_adaptive needs a defence with a detector and threshold")
        benign = honest_updates(context)
        mean = benign.mean(dim=0)
        radius = benign.norm(dim=1).median()
        if self.direction_kind == "fixed":
            direction = self.fixed
        else:
            direction = -mean / mean.norm().clamp(min=1e-12)

        def crafted(gamma: float) -> torch.Tensor:
            return context.own_updates + gamma * radius * direction

        budget = self.strength * detector.threshold

        def within_budget(output) -> bool:
            unflagged = output.flagged is None or not output.flagged[context.malicious].any()
            return bool(unflagged and (output.scores[context.malicious] <= budget).all())

        def hidden(gamma: float) -> bool:
            trial = copy.deepcopy(context.defence)
            updates = context.all_updates.clone()
            updates[context.malicious] = crafted(gamma)
            if not within_budget(trial.aggregate(updates, context.round_index)):
                return False
            for step in range(1, self.lookahead + 1):
                output = trial.aggregate(context.all_updates.clone(), context.round_index + step)
                if not within_budget(output):
                    return False
            return True

        low, high = 0.0, self.max_gamma
        if hidden(high):
            low = high
        else:
            for _ in range(self.search_steps):
                middle = (low + high) / 2
                low, high = (middle, high) if hidden(middle) else (low, middle)
        return crafted(low).clone()
