#!/bin/bash
# Short GPU job: verify the environment and run a tiny experiment.
# Usage: bash slurm/submit.sh slurm/smoke_test.sh
#SBATCH --job-name=fl-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:15:0
set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

python scripts/verify_environment.py --require-gpu

# A separate folder per job, so repeated smoke tests stay independent.
export RESULTS_DIR="results/smoke-$SLURM_JOB_ID"
python scripts/run_experiment.py --require-gpu --config configs/experiments/e0_smoke.yaml --all

echo "SMOKE TEST PASSED"
