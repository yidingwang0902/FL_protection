"""Expand an experiment file into the list of runs for a job array."""

from __future__ import annotations

import argparse

from temporal_fl.config import load_variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file in configs/experiments/")
    args = parser.parse_args()

    runs = 0
    for variant, config in enumerate(load_variants(args.config)):
        for seed in config.seeds:
            print(f"{runs}\t{variant}\t{seed}\t{config.attack.name}\t{config.defence.name}")
            runs += 1
    print(f"# {runs} runs")


if __name__ == "__main__":
    main()
