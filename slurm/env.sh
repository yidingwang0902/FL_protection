#!/bin/bash
# Load the software environment for cluster jobs. Use with: source slurm/env.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f "$REPO_ROOT/.env" ]; then
    echo "Missing .env: copy .env.example to .env and fill it in." >&2
    return 1
fi
set -a
source "$REPO_ROOT/.env"
set +a

module purge
for software in ${CLUSTER_MODULES:-}; do
    module load "$software"
done

if [ -n "${VENV_DIR:-}" ]; then
    source "$VENV_DIR/bin/activate"
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
