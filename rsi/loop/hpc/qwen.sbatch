#!/bin/bash
# Qwen executor (served by vLLM on this job's GPU, reached by Pi) + Claude improver: train, validate and test one
# variant, in the variant's own clone. Usage: sbatch qwen.sbatch rsi/results/qwen/<gated|direct|memory>
#SBATCH --partition=aiq
#SBATCH --account=mira_login
#SBATCH --qos=quota_mira_aiq
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --time=4-00:00:00
set -euo pipefail
folder="$1"
checkpoint="$HOME/work/models/qwen3.8-27b-fp8-c3a462c"
serving="$HOME/work/maintenance/pi-vllm-cpu/vllm-qwen38.sif"
model="qwen3.8-27b-fp8"   # served name without "/": it becomes part of batch and folder names
test "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$folder/experiment.json")" = "$model"
test -f "$checkpoint/rpod-verified.json"
test -n "${CUDA_VISIBLE_DEVICES:-}"

export PATH="$HOME/node-v22.12.0-linux-x64/bin:$PATH"
source "$HOME/work/venv/bin/activate"
export RPOD_CONCURRENCY=20 RPOD_QUOTA_RETRY=1
export RPOD_EXTRA_DENY="$HOME/work/runs:$HOME/work/shared:$HOME/work/smoke:$HOME/repos:$HOME/rpod-wt:$HOME/rpod-si"
# Own worktree folder and lock: with the shared ~/rpod-wt, each batch's cleanup waits until no job on the cluster has
# a batch running, so all jobs advance in lockstep. ~/work/runs is already fenced off for every agent.
export WORKTREE_BASE="$HOME/work/runs/worktrees-$(basename "$PWD")"
mkdir -p "$WORKTREE_BASE"
export RPOD_PI_IMAGE="$HOME/work/maintenance/pi-container-cpu-v7/rpod-pi.sif"
export RPOD_PI_SANDBOX="$PWD/scripts/run-pi-sandbox.sh"
export RPOD_PI_PROVIDER=rpod-local
export RPOD_PI_CONTEXT_TOKENS=131072 RPOD_PI_OUTPUT_TOKENS=auto
# Local inference is slower than the cloud models (30 min for Codex): 90 min per run; a run that reaches it is graded
# as unfinished (scripts/pi_logger.py), not run again.
export RPOD_PI_TIMEOUT_SECS=5400
port="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')"
export RPOD_PI_ENDPOINT_PORT="$port"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1
echo "node $(hostname) | start $(date -Iseconds) | commit $(git rev-parse --short HEAD) | $folder"

setsid apptainer exec --cleanenv --nv --bind "$checkpoint:/model:ro" "$serving" \
  vllm serve /model --served-model-name "$model" --host 127.0.0.1 --port "$port" \
  --tensor-parallel-size 1 --language-model-only --max-model-len "$RPOD_PI_CONTEXT_TOKENS" --max-num-seqs 24 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  > "vllm-$SLURM_JOB_ID.log" 2>&1 &
server=$!
cleanup() { kill -- "-$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
python3 - "$port" "$server" "$model" <<'PY'
import json, os, sys, time, urllib.request
port, pid, model = sys.argv[1:]
deadline = time.monotonic() + 1200
while time.monotonic() < deadline:
    os.kill(int(pid), 0)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/gated/models", timeout=3) as r:
            if model in {m["id"] for m in json.load(r)["data"]}:
                break
    except OSError:
        time.sleep(5)
else:
    raise SystemExit("vLLM did not become ready within 20 minutes")
print("QWEN_READY", flush=True)
PY
# QWEN_DIFFICULTY=1: only the difficulty check of the second training sample (difficulty.py), runs QWEN_DIFFICULTY_RUNS.
if [ "${QWEN_DIFFICULTY:-0}" = 1 ]; then
  for attempt in 1 2 3 4 5; do
    echo "== difficulty attempt $attempt $(date -Iseconds)"
    if python -u rsi/loop/hpc/difficulty.py "$folder" ${QWEN_DIFFICULTY_RUNS:-1}; then echo "end $(date -Iseconds)"; exit 0; fi
    sleep 300
  done
  echo "difficulty failed 5 times; stopping"; exit 1
fi
# QWEN_EXTEND_EASY=1: only add the second and third test_retention runs to a finished experiment (extend_retention.py).
if [ "${QWEN_EXTEND_EASY:-0}" = 1 ]; then
  for attempt in 1 2 3 4 5; do
    echo "== extend_retention attempt $attempt $(date -Iseconds)"
    if python -u rsi/loop/hpc/extend_retention.py "$folder"; then echo "end $(date -Iseconds)"; exit 0; fi
    sleep 300
  done
  echo "extend_retention failed 5 times; stopping"; exit 1
fi
# A stage that stops (a run's error, a lost connection) continues where it stopped: up to 5 attempts.
for stage in train validate test; do
  for attempt in 1 2 3 4 5; do
    echo "== $stage attempt $attempt $(date -Iseconds)"
    if python -u rsi/loop/hpc/campaign.py worker "$stage" "$folder" --seed 0; then continue 2; fi
    sleep 300
  done
  echo "$stage failed 5 times; stopping"; exit 1
done
echo "end $(date -Iseconds)"
