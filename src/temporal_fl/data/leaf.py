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

import json
from pathlib import Path

import torch

from temporal_fl.data.datasets import DatasetBundle
from temporal_fl.registry import DATASETS, ConfigError

_SIDE = 28
_CLASSES = 62


@DATASETS.register("femnist")
def load_femnist(root: Path, *, mean: list[float], std: list[float]) -> DatasetBundle:
    train_x, train_y, writers = _read_split(root / "femnist" / "train")
    test_x, test_y, _ = _read_split(root / "femnist" / "test")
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
    )


def _read_split(folder: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ConfigError(f"no LEAF JSON files in {folder}; see temporal_fl/data/leaf.py")
    images, labels, writers = [], [], []
    for path in files:
        content = json.loads(path.read_text(encoding="utf-8"))
        for user in content["users"]:
            samples = content["user_data"][user]
            images += samples["x"]
            labels += samples["y"]
            writers += [user] * len(samples["y"])
    x = torch.tensor(images, dtype=torch.float32).view(-1, 1, _SIDE, _SIDE)
    return x, torch.tensor(labels, dtype=torch.long), writers


def _normalise(x: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    shape = (1, -1, 1, 1)
    return (x - torch.tensor(mean).view(shape)) / torch.tensor(std).view(shape)
