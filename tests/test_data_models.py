"""The natural partition, the FEMNIST loader and ResNet-18."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from temporal_fl.data.leaf import load_femnist
from temporal_fl.data.partition import natural_partition
from temporal_fl.federation.updates import require_parameters_only
from temporal_fl.registry import ConfigError, MODELS


def test_natural_partition_gives_each_client_one_whole_writer():
    groups = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 3])
    shards = natural_partition(np.zeros(10), 2, np.random.default_rng(0), groups, min_samples=3)
    assert len(shards) == 2
    for shard in shards:
        assert len(np.unique(groups[shard])) == 1
        assert len(shard) == (groups == groups[shard[0]]).sum()
        assert len(shard) >= 3


def test_natural_partition_needs_writers_and_enough_of_them():
    with pytest.raises(ConfigError, match="records each writer"):
        natural_partition(np.zeros(4), 2, np.random.default_rng(0), None, min_samples=1)
    with pytest.raises(ConfigError, match="writers"):
        groups = np.array([0, 0, 1, 1])
        natural_partition(np.zeros(4), 3, np.random.default_rng(0), groups, min_samples=1)


def _write_leaf(folder, users):
    folder.mkdir(parents=True)
    content = {
        "users": list(users),
        "num_samples": [len(samples) for samples in users.values()],
        "user_data": {
            user: {"x": [[label / 10] * 784 for label in labels], "y": labels}
            for user, labels in users.items()
        },
    }
    (folder / "part.json").write_text(json.dumps(content), encoding="utf-8")


def test_femnist_loader_reads_leaf_json_and_keeps_writers(tmp_path):
    _write_leaf(tmp_path / "femnist" / "train", {"w1": [1, 2, 3], "w2": [4, 5]})
    _write_leaf(tmp_path / "femnist" / "test", {"w1": [6], "w2": [7]})
    data = load_femnist(tmp_path, mean=[0.0], std=[1.0])
    assert data.train_x.shape == (5, 1, 28, 28)
    assert data.test_x.shape == (2, 1, 28, 28)
    assert data.num_classes == 62
    assert data.train_y.tolist() == [1, 2, 3, 4, 5]
    assert data.train_groups.tolist() == [0, 0, 0, 1, 1]
    assert data.train_x[1].mean().item() == pytest.approx(0.2)


def test_femnist_loader_explains_missing_data(tmp_path):
    with pytest.raises(ConfigError, match="LEAF"):
        load_femnist(tmp_path, mean=[0.0], std=[1.0])


def test_femnist_fits_training_only_and_checks_manifest(tmp_path):
    train = tmp_path / "femnist" / "train"
    _write_leaf(train, {"a": [0, 10]})
    _write_leaf(tmp_path / "femnist" / "test", {"b": [0, 0]})
    data = load_femnist(tmp_path, mean="train", std="train")
    assert data.metadata["mean"] == data.metadata["std"] == [0.5]
    assert torch.all(data.test_x == -1)
    assert data.metadata["train"]["files_sha256"] != data.metadata["test"]["files_sha256"]
    path = train / "part.json"
    manifest = json.loads(path.read_text())
    manifest["num_samples"] = [1]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ConfigError, match="counts"):
        load_femnist(tmp_path, mean="train", std="train")


def test_resnet18_has_no_buffers_and_classifies(device):
    model = MODELS.build("resnet18", {"norm_groups": 32}, (3, 32, 32), 10).to(device)
    require_parameters_only(model)
    assert model(torch.randn(2, 3, 32, 32, device=device)).shape == (2, 10)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert 11_000_000 < parameters < 11_400_000  # ResNet-18 for CIFAR has about 11.2 million
