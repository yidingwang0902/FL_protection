#!/bin/bash
# Submit every variant and seed of an experiment file as one job array.
# Usage: bash slurm/submit_grid.sh configs/experiments/<file>.yaml [max running] [sbatch options]
# Finished runs from the same clean commit are skipped, so this also resumes a stopped grid.
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
config="${1:?give an experiment file}"
max_running="${2:-8}"

source slurm/env.sh
runs=$(python scripts/generate_grid.py --config "$config" | grep -vc '^#')

bash slurm/submit.sh \
    --job-name="fl-$(basename "$config" .yaml)" \
    --array="0-$((runs - 1))%$max_running" \
    "${@:3}" \
    slurm/run_grid.sh "$config"
