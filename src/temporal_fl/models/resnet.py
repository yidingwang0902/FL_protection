"""ResNet-18 for the larger-model scale experiments.

The CIFAR form of ResNet-18 (He et al., 2016): a 3x3 first convolution with no initial
pooling, then four stages of two basic blocks with 64, 128, 256 and 512 channels.

Deviation: GroupNorm with `norm_groups` groups replaces BatchNorm. BatchNorm keeps
running statistics as buffers, which flat updates do not carry, and GroupNorm is the
usual substitute in federated learning (Hsieh et al., 2020).
"""

from __future__ import annotations

import torch
from torch import nn

from temporal_fl.registry import MODELS


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, groups: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.shortcut(x))


@MODELS.register("resnet18")
class ResNet18(nn.Module):
    def __init__(self, input_shape: tuple[int, ...], num_classes: int, *, norm_groups: int) -> None:
        super().__init__()
        in_channels = input_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.GroupNorm(norm_groups, 64),
            nn.ReLU(),
        )
        blocks: list[nn.Module] = []
        channels = 64
        for out_channels, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            blocks += [
                BasicBlock(channels, out_channels, stride, norm_groups),
                BasicBlock(out_channels, out_channels, 1, norm_groups),
            ]
            channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.blocks(self.stem(x))
        return self.head(features.mean(dim=(2, 3)))
