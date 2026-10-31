"""Compact CNN for CIFAR-10."""

from __future__ import annotations

import torch
from torch import nn

from temporal_fl.registry import MODELS


@MODELS.register("cifar_cnn")
class CifarCNN(nn.Module):
    """Two convolutions and one 2x pooling per entry in `channels`, then two linear layers.

    It has no batch normalisation, because updates carry parameters only.
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        num_classes: int,
        *,
        channels: list[int],
        hidden: int,
    ) -> None:
        super().__init__()
        in_channels, height, width = input_shape
        layers: list[nn.Module] = []
        for out_channels in channels:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            in_channels = out_channels
        scale = 2 ** len(channels)
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(in_channels * (height // scale) * (width // scale), hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(start_dim=1))
