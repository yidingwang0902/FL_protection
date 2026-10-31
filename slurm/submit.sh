#!/bin/bash
# Read cluster settings from .env and call sbatch, so none are committed.
# Usage: bash slurm/submit.sh slurm/smoke_test.sh [script arguments]
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ ! -f .env ]; then
    echo "Missing .env: copy .env.example to .env and fill it in." >&2
    exit 1
fi
set -a
source .env
set +a

mkdir -p logs
sbatch \
    --account="$CLUSTER_ACCOUNT" \
    --qos="$CLUSTER_QOS" \
    --gres="$CLUSTER_GRES" \
    --output="logs/%x-%j.out" \
    "$@"
