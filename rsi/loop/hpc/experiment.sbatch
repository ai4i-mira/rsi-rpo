#!/bin/bash
#SBATCH -p gpuq
#SBATCH -c 32
#SBATCH --mem=48G
#SBATCH -t 4-00:00:00
# One seed of one self-improvement experiment, submitted by hpc.sh from the experiment's own clone. No GPU: the
# models run at OpenAI or Anthropic, and the solver and the judge need only CPUs (about 1 GB and 2 CPUs per run).
export PATH="$HOME/node-v22.12.0-linux-x64/bin:$PATH"
source "$HOME/work/venv/bin/activate"
export RPOD_CONCURRENCY="${RPOD_CONCURRENCY:-20}"
# Agents and the improver may not read other experiments' clones, the shared results (the judge's verdicts), the git
# store, the smoke tests, or other runs' and improvers' folders (scripts/isolation_settings.py).
export RPOD_EXTRA_DENY="$HOME/work/runs:$HOME/work/shared:$HOME/work/smoke:$HOME/repos:$HOME/rpod-wt:$HOME/rpod-si"
echo "node $(hostname) | start $(date '+%F %T') | commit $(git rev-parse --short HEAD) | concurrency $RPOD_CONCURRENCY"
python -u rsi/loop/run_experiment.py "$@"
rc=$?
echo "end $(date '+%F %T') (exit $rc)"
# The exit code reaches Slurm, so a job submitted with --after starts only if this one really succeeded.
exit $rc
