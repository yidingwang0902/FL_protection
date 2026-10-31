"""Partitions cover all samples, respect alpha and are reproducible."""

from __future__ import annotations

import numpy as np
import pytest

from temporal_fl.data.partition import dirichlet_partition, iid_partition
from temporal_fl.registry import ConfigError

LABELS = np.repeat(np.arange(10), 100)


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _largest_class_share(labels: np.ndarray, shards: list[np.ndarray]) -> float:
    shares = [np.bincount(labels[shard]).max() / len(shard) for shard in shards]
    return float(np.mean(shares))


@pytest.mark.parametrize(
    "partition",
    [
        lambda rng: iid_partition(LABELS, 7, rng, min_samples=1),
        lambda rng: dirichlet_partition(LABELS, 7, rng, alpha=0.5, min_samples=1),
    ],
    ids=["iid", "dirichlet"],
)
def test_partition_covers_every_sample_exactly_once_and_repeats(partition):
    shards = partition(_rng())
    assert np.array_equal(np.sort(np.concatenate(shards)), np.arange(len(LABELS)))
    for first, second in zip(shards, partition(_rng())):
        assert np.array_equal(first, second)


def test_different_randomness_gives_different_shards():
    first = iid_partition(LABELS, 7, _rng(0), min_samples=1)
    second = iid_partition(LABELS, 7, _rng(1), min_samples=1)
    assert not np.array_equal(first[0], second[0])


def test_small_alpha_gives_more_skew_than_large_alpha():
    skewed = dirichlet_partition(LABELS, 5, _rng(), alpha=0.1, min_samples=1)
    balanced = dirichlet_partition(LABELS, 5, _rng(), alpha=100.0, min_samples=1)
    assert _largest_class_share(LABELS, skewed) > 2 * _largest_class_share(LABELS, balanced)


def test_minimum_shard_guard_holds():
    shards = dirichlet_partition(LABELS, 10, _rng(), alpha=0.3, min_samples=20)
    assert min(len(shard) for shard in shards) >= 20


def test_impossible_minimum_is_rejected():
    with pytest.raises(ConfigError, match="samples"):
        iid_partition(LABELS, 10, _rng(), min_samples=500)
    with pytest.raises(ConfigError, match="attempts"):
        dirichlet_partition(LABELS, 10, _rng(), alpha=0.3, min_samples=500)
