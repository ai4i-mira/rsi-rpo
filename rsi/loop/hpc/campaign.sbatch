#!/bin/bash
#SBATCH -p gpuq
#SBATCH -c 32
#SBATCH --mem=48G
#SBATCH -t 4-00:00:00
set -euo pipefail
export PATH="$HOME/node-v22.12.0-linux-x64/bin:$PATH"
source "$HOME/work/venv/bin/activate"
export RPOD_CONCURRENCY="${RPOD_CONCURRENCY:-20}"
# Keep the executor's existing cluster isolation boundaries unchanged.
export RPOD_EXTRA_DENY="$HOME/work/runs:$HOME/work/shared:$HOME/work/smoke:$HOME/repos:$HOME/rpod-wt:$HOME/rpod-si"
echo "node $(hostname) | start $(date -Iseconds) | commit $(git rev-parse --short HEAD) | stage $*"
# exec propagates failures to Slurm; afterok dependents cannot run on a failed stage.
exec python -u rsi/loop/hpc/campaign.py worker "$@"
