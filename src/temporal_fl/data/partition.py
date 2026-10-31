"""IID and Dirichlet(alpha) label partitions with a minimum-shard guard."""

from __future__ import annotations

import numpy as np

from temporal_fl.registry import PARTITIONS, ConfigError

_MAX_ATTEMPTS = 100


@PARTITIONS.register("iid")
def iid_partition(
    labels: np.ndarray, num_clients: int, rng: np.random.Generator, *, min_samples: int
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
