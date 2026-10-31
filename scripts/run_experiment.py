"""Run one experiment configuration and one seed."""

from __future__ import annotations

import argparse
import json

from temporal_fl.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file in configs/experiments/")
    parser.add_argument("--seed", required=True, type=int, help="one of the config's seeds")
    args = parser.parse_args()

    run_dir = run_experiment(args.config, args.seed)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"Run folder: {run_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
