"""Download datasets into the configured data directory.

FEMNIST is not available here: it needs LEAF's preprocessing (see temporal_fl/data/leaf.py).
"""

from __future__ import annotations

import argparse

import torchvision

from temporal_fl.paths import data_dir

DOWNLOADERS = {
    "fashion_mnist": torchvision.datasets.FashionMNIST,
    "cifar10": torchvision.datasets.CIFAR10,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=sorted(DOWNLOADERS))
    args = parser.parse_args()

    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        for train in (True, False):
            DOWNLOADERS[name](str(root), train=train, download=True)
        print(f"{name}: ready in {root}")


if __name__ == "__main__":
    main()
