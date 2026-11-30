"""Load Fashion-MNIST and CIFAR-10 with per-dataset normalisation.

Also provides a small synthetic dataset, so that the environment can be checked
without downloading anything. Loaders never download: use scripts/download_data.py.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision

from temporal_fl.registry import DATASETS


@dataclass(frozen=True)
class DatasetBundle:
    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    num_classes: int
    train_groups: torch.Tensor | None = None  # writer of each training sample, if known
    metadata: dict | None = None

    @property
    def input_shape(self) -> tuple[int, ...]:
        return tuple(self.train_x.shape[1:])

    def to(self, device: torch.device) -> DatasetBundle:
        return DatasetBundle(
            self.train_x.to(device),
            self.train_y.to(device),
            self.test_x.to(device),
            self.test_y.to(device),
            self.num_classes,
            self.train_groups,
            self.metadata,
        )


@DATASETS.register("fashion_mnist")
def load_fashion_mnist(root: Path, *, mean: list[float], std: list[float]) -> DatasetBundle:
    return _load_torchvision(torchvision.datasets.FashionMNIST, root, mean, std)


@DATASETS.register("cifar10")
def load_cifar10(root: Path, *, mean: list[float], std: list[float]) -> DatasetBundle:
    return _load_torchvision(torchvision.datasets.CIFAR10, root, mean, std)


@DATASETS.register("synthetic")
def load_synthetic(
    root: Path,
    *,
    data_seed: int,
    num_train: int,
    num_test: int,
    num_classes: int,
    input_shape: list[int],
    noise: float,
) -> DatasetBundle:
    """Gaussian clusters around one random prototype per class. `root` is not used."""
    generator = torch.Generator().manual_seed(data_seed)
    prototypes = torch.randn(num_classes, *input_shape, generator=generator)

    def sample(count: int) -> tuple[torch.Tensor, torch.Tensor]:
        labels = torch.randint(num_classes, (count,), generator=generator)
        shape = (count, *input_shape)
        return prototypes[labels] + noise * torch.randn(shape, generator=generator), labels

    train_x, train_y = sample(num_train)
    test_x, test_y = sample(num_test)
    return DatasetBundle(train_x, train_y, test_x, test_y, num_classes)


def _load_torchvision(
    dataset_class: type, root: Path, mean: list[float], std: list[float]
) -> DatasetBundle:
    train = dataset_class(str(root), train=True, download=False)
    test = dataset_class(str(root), train=False, download=False)
    metadata = {}
    for name, split in (("train", train), ("test", test)):
        digest = hashlib.sha256(np.ascontiguousarray(split.data))
        digest.update(np.asarray(split.targets, dtype="<i8"))
        metadata[name] = {"examples": len(split.targets), "sha256": digest.hexdigest()}
    return DatasetBundle(
        _images(train.data, mean, std),
        torch.as_tensor(train.targets, dtype=torch.long),
        _images(test.data, mean, std),
        torch.as_tensor(test.targets, dtype=torch.long),
        len(train.classes),
        metadata=metadata,
    )


def _images(raw: torch.Tensor | np.ndarray, mean: list[float], std: list[float]) -> torch.Tensor:
    """Convert uint8 (N, H, W) or (N, H, W, C) images to normalised float (N, C, H, W)."""
    images = torch.as_tensor(raw, dtype=torch.float32) / 255.0
    images = images.unsqueeze(1) if images.dim() == 3 else images.permute(0, 3, 1, 2)
    shape = (1, -1, 1, 1)
    return (images - torch.tensor(mean).view(shape)) / torch.tensor(std).view(shape)
