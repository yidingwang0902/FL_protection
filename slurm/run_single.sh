#!/bin/bash
# Run one experiment configuration and seed.
# Usage: bash slurm/submit.sh --time=4:0:0 slurm/run_single.sh configs/experiments/<file>.yaml <seed> [variant]
#SBATCH --job-name=fl-run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:0:0
set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

python scripts/run_experiment.py --require-gpu --config "$1" --seed "$2" --variant "${3:-0}"
