"""Seed every random source from one run seed.

`derive_seed` gives each purpose its own stream. A client's training in a given
round therefore does not depend on which attack or defence ran before it, so
honest clients stay comparable across runs with the same seed.
"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch


def derive_seed(seed: int, *labels: object) -> int:
    text = ":".join(str(part) for part in (seed, *labels))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") >> 1


def seed_everything(seed: int, deterministic: bool) -> None:
    if deterministic:
        # Must be set before CUDA is first used.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    random.seed(seed)
    np.random.seed(derive_seed(seed, "numpy") % 2**32)
    torch.manual_seed(seed)
