#!/usr/bin/env bash
# Run self-improvement experiments on the Foundry cluster from this machine. See README.md in this folder.
#
#   hpc.sh submit <results folder> <seed> [--after JOBID] [--concurrency N] [--quota-retry] [run_experiment.py options]
#   hpc.sh status
#   hpc.sh log <results folder> <seed> [lines]
#   hpc.sh fetch <results folder> <seed>
#
# <results folder> is relative to the repo root, for example
# rsi/results/gpt-6-luna/self_improvement/full_skill/train_split_v1. The code that runs is the branch in the
# cluster's git store, so push it there first (git push hpc).
set -euo pipefail
HOST="${HPC_HOST:-cluster}"
BRANCH="${HPC_BRANCH:-rsi/skill-self-improvement}"
STORE='~/repos/Rpod_Skill_Clean.git'
RUNS='~/work/runs'
SHARED='~/work/shared/test-results'

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
# One clone per experiment and seed, named after the results folder: gpt-6-luna_full_skill_train_split_v1-s1.
name() { echo "$(echo "${1%/}" | sed 's|^rsi/results/||; s|/self_improvement/|_|; s|/|_|g')-s$2"; }
remote() { ssh -o BatchMode=yes "$HOST" "bash -l -s" <<< "module load slurm/slurm/25.05 > /dev/null 2>&1; set -e; $1"; }

cmd="${1:-}"; [ -n "$cmd" ] || usage; shift
case "$cmd" in
  submit)
    [ $# -ge 2 ] || usage
    folder="${1%/}"; seed="$2"; shift 2
    dep=""; conc=20; quota_retry=0; extra=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --after) dep="--dependency=afterok:$2"; shift 2 ;;
        --concurrency) conc="$2"; shift 2 ;;
        --quota-retry) quota_retry=1; shift ;;
        *) extra+=("$1"); shift ;;
      esac
    done
    n="$(name "$folder" "$seed")"
    user="$(git config user.name)"; email="$(git config user.email)"
    # The clone shares test-results/ with every other clone: experiments reuse each other's starting-skill batches
    # (start_from). The loop's skill versions (branches si/...) come from the store and stay in the clone.
    remote "
      d=$RUNS/$n
      if [ ! -d \$d ]; then
        git clone -q -b $BRANCH $STORE \$d
        ln -s $SHARED \$d/test-results
        git -C \$d config user.name '$user'; git -C \$d config user.email '$email'
      else
        git -C \$d pull -q --ff-only
      fi
      git -C \$d fetch -q origin 'refs/heads/si/*:refs/heads/si/*' 'refs/tags/*:refs/tags/*' 2> /dev/null || true
      job=\$(sbatch --parsable $dep -J $n -o $RUNS/$n.%j.out -D \$d --export=ALL,RPOD_CONCURRENCY=$conc,RPOD_QUOTA_RETRY=$quota_retry \
        \$d/rsi/loop/hpc/experiment.sbatch $folder --seed $seed ${extra[*]:-})
      echo \"submitted \$job: $n (commit \$(git -C \$d rev-parse --short HEAD), concurrency $conc)\""
    ;;
  status)
    remote "squeue -u \$USER -o '%.8i %.55j %.2t %.12M %R'"
    ;;
  log)
    [ $# -ge 2 ] || usage
    n="$(name "$1" "$2")"
    remote "tail -n ${3:-30} \$(ls -t $RUNS/$n.*.out | head -1)"
    ;;
  fetch)
    [ $# -eq 2 ] || usage
    folder="${1%/}"; n="$(name "$folder" "$2")"
    root="$(git rev-parse --show-toplevel)"
    ssh -o BatchMode=yes "$HOST" "tar -C $RUNS/$n -cf - $folder" | tar -C "$root" -xf -
    echo "copied $folder from $n"
    ;;
  *) usage ;;
esac
