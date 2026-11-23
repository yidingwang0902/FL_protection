"""IID, Dirichlet(alpha) and natural (one writer per client) partitions.

Every partition receives the training labels and, for datasets that have them, the
writer of each sample (`groups`). Only the natural partition uses `groups`.
"""

from __future__ import annotations

import numpy as np

from temporal_fl.registry import PARTITIONS, ConfigError

_MAX_ATTEMPTS = 100


@PARTITIONS.register("iid")
def iid_partition(
    labels: np.ndarray,
    num_clients: int,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
    *,
    min_samples: int,
) -> list[np.ndarray]:
    shards = np.array_split(rng.permutation(len(labels)), num_clients)
    if min(len(shard) for shard in shards) < min_samples:
        raise ConfigError(
            f"{len(labels)} samples cannot give {num_clients} clients {min_samples} samples each"
        )
    return [np.sort(shard) for shard in shards]


@PARTITIONS.register("dirichlet")
def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
    *,
    alpha: float,
    min_samples: int,
) -> list[np.ndarray]:
    """Split each class across clients; resample until every shard is large enough."""
    if alpha <= 0:
        raise ConfigError(f"Dirichlet alpha must be positive, got {alpha}")
    for _ in range(_MAX_ATTEMPTS):
        pieces: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
        for label in np.unique(labels):
            members = rng.permutation(np.flatnonzero(labels == label))
            shares = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(shares)[:-1] * len(members)).astype(int)
            for client, piece in enumerate(np.split(members, cuts)):
                pieces[client].append(piece)
        shards = [np.sort(np.concatenate(client_pieces)) for client_pieces in pieces]
        if min(len(shard) for shard in shards) >= min_samples:
            return shards
    raise ConfigError(
        f"no Dirichlet(alpha={alpha}) partition gave {num_clients} clients "
        f"{min_samples} samples each in {_MAX_ATTEMPTS} attempts"
    )


@PARTITIONS.register("natural")
def natural_partition(
    labels: np.ndarray,
    num_clients: int,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
    *,
    min_samples: int,
) -> list[np.ndarray]:
    """Each client is one randomly chosen writer with at least `min_samples` samples."""
    if groups is None:
        raise ConfigError("the natural partition needs a dataset that records each writer")
    writers, counts = np.unique(groups, return_counts=True)
    eligible = writers[counts >= min_samples]
    if len(eligible) < num_clients:
        raise ConfigError(
            f"only {len(eligible)} writers have {min_samples} samples, need {num_clients}"
        )
    chosen = rng.choice(eligible, size=num_clients, replace=False)
    return [np.flatnonzero(groups == writer) for writer in chosen]
