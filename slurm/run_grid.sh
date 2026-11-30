#!/bin/bash
# Run one entry of an experiment's grid, chosen by the array task number.
# Usage: bash slurm/submit_grid.sh configs/experiments/<file>.yaml
#SBATCH --job-name=fl-grid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=6:0:0
set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

entry=$(python scripts/generate_grid.py --config "$1" | awk -F'\t' -v task="$SLURM_ARRAY_TASK_ID" '$1 == task')
if [ -z "$entry" ]; then
    echo "No grid entry $SLURM_ARRAY_TASK_ID in $1" >&2
    exit 1
fi
IFS=$'\t' read -r _ variant seed _ <<< "$entry"

python scripts/run_experiment.py --require-gpu --config "$1" --seed "$seed" --variant "$variant"
