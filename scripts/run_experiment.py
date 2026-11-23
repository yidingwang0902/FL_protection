"""Run one experiment configuration and one seed, or every variant and seed with --all."""

from __future__ import annotations

import argparse
import json

from temporal_fl.config import load_variants
from temporal_fl.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file in configs/experiments/")
    parser.add_argument("--seed", type=int, help="one of the config's seeds")
    parser.add_argument("--variant", type=int, default=0, help="grid variant, from 0")
    parser.add_argument("--all", action="store_true", help="run every variant and seed in turn")
    args = parser.parse_args()

    if args.all:
        variants = load_variants(args.config)
        for variant, config in enumerate(variants):
            for seed in config.seeds:
                run_dir = run_experiment(args.config, seed, variant)
                print(f"[{variant + 1}/{len(variants)}] seed {seed}: {_brief(run_dir)}", flush=True)
        return

    if args.seed is None:
        parser.error("give --seed, or use --all")
    run_dir = run_experiment(args.config, args.seed, args.variant)
    print(f"Run folder: {run_dir}")
    print(json.dumps(json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), indent=2))


def _brief(run_dir) -> str:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return f"{run_dir.name} {summary['status']} accuracy {summary['final_test_accuracy']}"


if __name__ == "__main__":
    main()
