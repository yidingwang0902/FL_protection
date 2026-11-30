"""Check Python, PyTorch, GPU visibility and dataset availability."""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys

REQUIRED = ("torch", "torchvision", "numpy", "scipy", "pandas", "yaml", "matplotlib")
DATASET_FOLDERS = {"fashion_mnist": "FashionMNIST", "cifar10": "cifar-10-batches-py"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-gpu", action="store_true", help="fail if no GPU is usable")
    parser.add_argument("--dataset", choices=("fashion_mnist", "cifar10", "femnist"),
                        help="load both full splits and print their fingerprints; check E9 writer eligibility for FEMNIST")
    parser.add_argument("--require-flame", action="store_true", help="check the HDBSCAN implementation used by FLAME")
    args = parser.parse_args()

    print(f"Python {platform.python_version()}")
    problems = []
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            print(f"{name}: {getattr(module, '__version__', 'unknown')}")
        except ImportError as error:
            problems.append(f"cannot import {name}: {error}")
    if problems:
        return _finish(problems)
    if args.require_flame:
        try:
            from sklearn.cluster import HDBSCAN
        except ImportError as error:
            problems.append(f"FLAME requires sklearn.cluster.HDBSCAN: {error}")

    import torch

    print(f"CUDA available: {torch.cuda.is_available()} (built for {torch.version.cuda})")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        product = torch.ones(64, 64, device=device) @ torch.ones(64, 64, device=device)
        print(f"GPU: {torch.cuda.get_device_name(device)}, test result {product[0, 0].item():.0f}")
    elif args.require_gpu:
        problems.append("no usable GPU")

    try:
        from temporal_fl.paths import data_dir
        from temporal_fl.registry import ATTACKS, DATASETS, DEFENCES, MODELS
        import temporal_fl.config  # noqa: F401  (imports populate the registries)
    except ImportError as error:
        problems.append(f"cannot import temporal_fl: {error}")
        return _finish(problems)

    print(f"Attacks: {ATTACKS.names()}")
    print(f"Defences: {DEFENCES.names()}")
    print(f"Models: {MODELS.names()}")
    for dataset, folder in DATASET_FOLDERS.items():
        found = "found" if (data_dir() / folder).is_dir() else "not downloaded"
        print(f"Dataset {dataset}: {found}")
    if args.dataset:
        from temporal_fl.paths import CONFIG_DIR
        import yaml

        spec = yaml.safe_load((CONFIG_DIR / "datasets" / f"{args.dataset}.yaml").read_text(encoding="utf-8"))
        try:
            bundle = DATASETS.build(args.dataset, spec["dataset"]["params"], data_dir())
            print(json.dumps(bundle.metadata, indent=2))
            if args.dataset == "femnist":
                eligible = int((bundle.train_groups.bincount() >= 64).sum())
                print(f"Training writers with at least 64 samples: {eligible}")
                if eligible < 100:
                    problems.append("E9 requires at least 100 eligible writers")
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            problems.append(f"cannot prepare {args.dataset}: {error}")
    return _finish(problems)


def _finish(problems: list[str]) -> int:
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    print("Environment OK" if not problems else "Environment check FAILED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
