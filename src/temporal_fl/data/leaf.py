"""Naturally non-IID datasets from LEAF (FEMNIST, Shakespeare). Source: arXiv 1812.01097.

FEMNIST is read from LEAF's JSON output, which `scripts/download_data.py` cannot
produce: run LEAF's own preprocessing (for example `./preprocess.sh -s niid --sf 0.05
-k 0 -t sample` in `data/femnist` of the LEAF repository) and copy its `data/train`
and `data/test` folders to `<DATA_DIR>/femnist/train` and `<DATA_DIR>/femnist/test`.

Each training sample keeps its writer in `train_groups`, so the `natural` partition
can give each client one writer. The test set is every writer's test data.

Shakespeare is not implemented, because no experiment uses it yet.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from temporal_fl.data.datasets import DatasetBundle
from temporal_fl.registry import DATASETS, ConfigError

_SIDE = 28
_CLASSES = 62


@DATASETS.register("femnist")
def load_femnist(root: Path, *, mean: list[float] | str, std: list[float] | str) -> DatasetBundle:
    train_x, train_y, writers, train_files = _read_split(root / "femnist" / "train")
    test_x, test_y, test_writers, test_files = _read_split(root / "femnist" / "test")
    if mean == "train" and std == "train":
        deviation, average = torch.std_mean(train_x, unbiased=False)
        mean, std = [average.item()], [deviation.item()]
    if not (isinstance(mean, list) and isinstance(std, list) and len(mean) == len(std) == 1
            and math.isfinite(mean[0]) and math.isfinite(std[0]) and std[0] > 0):
        raise ConfigError("FEMNIST needs a finite training mean and positive standard deviation")
    names = sorted(set(writers))
    index = {name: number for number, name in enumerate(names)}
    groups = torch.tensor([index[name] for name in writers], dtype=torch.long)
    return DatasetBundle(
        _normalise(train_x, mean, std),
        train_y,
        _normalise(test_x, mean, std),
        test_y,
        _CLASSES,
        groups,
        {"mean": mean, "std": std,
         "train": {"examples": len(train_y), "writers": len(names), "files_sha256": train_files},
         "test": {"examples": len(test_y), "writers": len(set(test_writers)), "files_sha256": test_files}},
    )


def _read_split(folder: Path) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ConfigError(f"no LEAF JSON files in {folder}; see temporal_fl/data/leaf.py")
    images, labels, writers, digests = [], [], [], []
    for path in files:
        raw = path.read_bytes()
        digests.append(hashlib.sha256(raw).hexdigest())
        content = json.loads(raw)
        del raw
        users = content["users"]
        counts = content.get("num_samples")
        if (len(set(users)) != len(users) or set(users) != set(content["user_data"])
                or counts is not None and len(counts) != len(users)):
            raise ConfigError(f"inconsistent FEMNIST writer inventory in {path.name}")
        for index, user in enumerate(users):
            samples = content["user_data"][user]
            x = torch.as_tensor(samples["x"], dtype=torch.float32)
            y = torch.as_tensor(samples["y"])
            if (y.ndim != 1 or x.ndim == 0 or len(x) != len(y)
                    or counts is not None and counts[index] != len(y)):
                raise ConfigError(f"invalid FEMNIST samples or writer counts in {path.name}")
            if not len(y):
                continue
            if (y.dtype != torch.int64
                    or x.shape[1:] not in ((_SIDE * _SIDE,), (_SIDE, _SIDE))
                    or not (0 <= x.min() and x.max() <= 1)
                    or y.min() < 0 or y.max() >= _CLASSES):
                raise ConfigError(f"invalid FEMNIST pixels, labels or writer counts in {path.name}")
            images.append(x.reshape(-1, 1, _SIDE, _SIDE))
            labels.append(y)
            writers.extend([user] * len(y))
    if not images:
        raise ConfigError(f"no FEMNIST examples in {folder}")
    return torch.cat(images), torch.cat(labels), writers, digests


def _normalise(x: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    shape = (1, -1, 1, 1)
    return (x - torch.tensor(mean).view(shape)) / torch.tensor(std).view(shape)
