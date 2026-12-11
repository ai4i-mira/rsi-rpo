#!/usr/bin/env bash
set -uo pipefail

# Config (override via env, e.g. `CONCURRENCY=2 MODEL=opus ./scripts/run-rpod-batch.sh`)
MODEL="${MODEL:-}"
# EXECUTOR=codex runs each prompt with `codex exec` and an OpenAI model (MODEL=gpt-...) instead of `claude -p`.
EXECUTOR="${EXECUTOR:-claude}"
# Pi requires an explicit sandbox launcher: launcher <host worktree> <pi arguments>.
if [ "$EXECUTOR" = pi ]; then
  if [[ "${RPOD_PI_SANDBOX:-}" != /* || ! -f "$RPOD_PI_SANDBOX" || ! -x "$RPOD_PI_SANDBOX" ]]; then
    echo "Pi requires RPOD_PI_SANDBOX to point to an absolute sandbox launcher executable." >&2
    exit 2
  fi
  if [ -z "${RPOD_PI_PROVIDER:-}" ] || [ -z "$MODEL" ]; then
    echo "Pi requires an explicit RPOD_PI_PROVIDER and MODEL." >&2
    exit 2
  fi
fi
MODEL="${MODEL:-sonnet}"
# Evaluation ablation: retain the solver/API/templates, but expose no SKILL.md.
RPOD_SKILL_MODE="${RPOD_SKILL_MODE:-full}"
case "$RPOD_SKILL_MODE" in full|none) ;; *) echo "Invalid RPOD_SKILL_MODE" >&2; exit 2;; esac
MAX_BUDGET_USD="${MAX_BUDGET_USD:-10}"
CONCURRENCY="${CONCURRENCY:-5}"
BATCH_ID="${BATCH_ID:-$(date +%Y%m%d-%H%M%S)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# Test the committed state of the branch this script is run from (uncommitted edits are not included).
BASE_BRANCH="${BASE_BRANCH:-$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)}"
# Short root outside OneDrive to stay under Windows MAX_PATH (260) in deep result/dashboard trees.
WORKTREE_BASE="${WORKTREE_BASE:-$HOME/rpod-wt}"
PROMPTS_FILE="${PROMPTS_FILE:-$REPO_ROOT/rsi/requests/prompts.json}"
RESULTS_DIR="$REPO_ROOT/test-results/rpod-batch/${BATCH_ID}"
# How often (seconds) the overview pages are regenerated while the batch runs.
OVERVIEW_REFRESH_SECS="${OVERVIEW_REFRESH_SECS:-10}"

FALLBACK_CLAUSE=$'\n\nThis is an unattended batch test run with no human available to answer questions. If you would normally stop and ask the user a clarifying question, do not - instead choose the most reasonable default, clearly state the assumption/decision you made and why in your final summary, and proceed.'
LONG_COMMAND_CLAUSE=$'\n\nScenario runs and SCP solves can take several minutes. Run them in the foreground and wait for them to finish (commands may run up to 30 minutes; pass a larger timeout if needed). Do not move them to the background, poll, or use placeholder commands to wait: this is a one-shot run and nothing will resume you later.'
ISOLATION_CLAUSE=$'\n\nWork only from the files in the current repository folder. Do not read, search, or list anything outside it (for example other worktrees, other projects, ~/.claude, memory folders, or earlier test results), and do not rely on remembered notes from other sessions. Access outside this folder is blocked; if a tool reports a blocked path, continue using only what is in this repository.'
GIT_CLAUSE=$'\n\nGit is blocked in this run: any shell command that contains git is denied, in both Bash and PowerShell. Every other shell command works, including python. Do not use git, not even for a status check. If a shell command is denied, run it again without git; a denial does not mean the shell is unavailable, so do not stop because of it.'
# Codex: it does not load .claude/skills by itself, and git fails instead of being denied.
CODEX_SKILL_CLAUSE=$'\n\nThe skill for this task is in .claude/skills/rpod-constraint-integration/. Read its SKILL.md before you start and follow it.'
CODEX_GIT_CLAUSE=$'\n\nGit is not available in this run: git commands fail with "not a git repository". Every other shell command works, including python. Do not use git; if a command fails because of git, continue without it.'
NO_SKILL_CLAUSE=$'\n\nThe RPOD solver, API reference and file templates are available in .claude/skills/rpod-constraint-integration/. The API reference is references/SCENARIO_API.md. No SKILL.md is provided in this condition.'

mkdir -p "$RESULTS_DIR" "$WORKTREE_BASE"

# Cleanup in loop.py takes the exclusive side of this same lock. Keep every
# sandbox's deny paths present until all agents in this batch have exited.
# Both providers can hold shared locks and run concurrently. Fail closed if
# flock is unavailable; do not silently run without this protection on Linux.
if [[ "$OSTYPE" == linux* ]]; then
  lock_base="$(cd "$WORKTREE_BASE" && pwd -P)"
  exec 9>>"${lock_base}.lifecycle.lock" || exit 1
  flock -s 9 || exit 1
fi

# Repos the batch is launched from are also fenced off (they hold dev history and past results).
MAIN_REPO_ROOT="$(cd "$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"

prepare_one() {
  local run_id="$1"
  local branch="test/rpod-${BATCH_ID}-${run_id}"
  local wt_dir="$WORKTREE_BASE/${BATCH_ID}-${run_id}"
  local out_dir="$RESULTS_DIR/${run_id}"
  mkdir -p "$out_dir"

  local prompt_body
  if ! prompt_body="$(python "$SCRIPT_DIR/get_prompt.py" "$PROMPTS_FILE" "$run_id")"; then
    echo "FAIL: could not read prompt for ${run_id}" > "$out_dir/status.txt"
    return 1
  fi
  printf '%s' "$prompt_body" > "$out_dir/prompt.txt"

  echo "[${run_id}] creating worktree at ${wt_dir}..."
  # Sparse checkout leaves the test harness (scripts/) and all test material (rsi/: prompts,
  # expected formulations, feasibility references, results) out of the run's worktree, so the agent
  # neither reads it nor learns it is being tested. test-results/ is untracked and never reaches the
  # worktree. MSYS_NO_PATHCONV stops Git Bash rewriting the '!/...' patterns into Windows paths.
  if ! { git -C "$REPO_ROOT" worktree add --no-checkout -b "$branch" "$wt_dir" "$BASE_BRANCH" \
         && MSYS_NO_PATHCONV=1 git -C "$(command -v cygpath > /dev/null && cygpath -m "$wt_dir" || echo "$wt_dir")" sparse-checkout set --no-cone '/*' '!/scripts/' '!/rsi/' \
         && git -C "$wt_dir" checkout -q; } >"$out_dir/worktree.log" 2>&1; then
    echo "FAIL: worktree create failed (see worktree.log)" > "$out_dir/status.txt"
    return 1
  fi
  if [ "$RPOD_SKILL_MODE" = none ]; then
    # Only this newly created run worktree is changed, never the source checkout.
    python -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1])/".claude/skills/rpod-constraint-integration/SKILL.md"; p.unlink()' "$wt_dir" || return 1
  fi
}

run_one() {
  local run_id="$1"
  local wt_dir="$WORKTREE_BASE/${BATCH_ID}-${run_id}"
  local out_dir="$RESULTS_DIR/${run_id}"
  [ -f "$out_dir/status.txt" ] && return 1  # prepare_one failed

  local prompt_text
  prompt_text="$(cat "$out_dir/prompt.txt")${FALLBACK_CLAUSE}${LONG_COMMAND_CLAUSE}${ISOLATION_CLAUSE}${GIT_CLAUSE}"
  local codex_skill_clause="$CODEX_SKILL_CLAUSE"
  if [ "$RPOD_SKILL_MODE" = none ]; then
    prompt_text+="$NO_SKILL_CLAUSE"
    codex_skill_clause="$NO_SKILL_CLAUSE"
  fi
  if [ "$EXECUTOR" = pi ]; then
    local pi_exit=0
    run_one_pi "$wt_dir" "$out_dir" "$(cat "$out_dir/prompt.txt")${FALLBACK_CLAUSE}${LONG_COMMAND_CLAUSE}${ISOLATION_CLAUSE}${codex_skill_clause}" || pi_exit=$?
    finish_one "$run_id" "$wt_dir" "$out_dir" "$pi_exit"
    return
  fi
  if [ "$EXECUTOR" = codex ]; then
    run_one_codex "$run_id" "$wt_dir" "$out_dir" "$(cat "$out_dir/prompt.txt")${FALLBACK_CLAUSE}${LONG_COMMAND_CLAUSE}${ISOLATION_CLAUSE}${codex_skill_clause}${CODEX_GIT_CLAUSE}"
    finish_one "$run_id" "$wt_dir" "$out_dir" "$?"
    return
  fi
  # All worktrees exist by now (prepare phase), so sibling runs are included in the fence.
  local isolation_settings
  isolation_settings="$(python "$SCRIPT_DIR/isolation_settings.py" "$wt_dir" "$WORKTREE_BASE" "$REPO_ROOT" "$MAIN_REPO_ROOT")"
  printf '%s\n' "$isolation_settings" > "$out_dir/isolation_settings.json"
  # Pass the file, not the JSON: one deny rule per sibling worktree grows with every batch kept
  # in $WORKTREE_BASE and passed the Windows 32 KB command-line limit ("Argument list too long").
  local settings_path="$out_dir/isolation_settings.json"
  command -v cygpath > /dev/null && settings_path="$(cygpath -m "$settings_path")"

  echo "[${run_id}] running claude (model=${MODEL})..."
  # stream-json emits every event as it happens; stream_logger.py writes events.jsonl,
  # a time-stamped actions.log, and result.json (the final result event).
  #
  # Isolation: each run sees only its own worktree.
  #  - --setting-sources project,local skips user settings (e.g. the extra memory
  #    directory in ~/.claude/settings.json); auto-memory is off; no MCP servers load.
  #  - isolation_settings.py denies file access to other worktrees, ~/.claude, OneDrive
  #    and the launching repo (deny rules hold under --dangerously-skip-permissions).
  #  - git is disallowed in both shells so dev history and other branches stay hidden.
  # Admin-managed policy settings and the CLI's built-in skills still apply.
  #
  # Long solves: the default shell timeout (2 min) made agents push notebook runs to the
  # background and wait with ScheduleWakeup/no-op commands, which does nothing in a one-shot
  # -p run. Raise the timeout (applies to Bash and PowerShell) and remove ScheduleWakeup.
  (
    cd "$wt_dir" || exit 1
    export OLDPWD="$PWD"  # else the agent's `cd "$OLDPWD"` lands in the launching repo, outside its worktree
    unset ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY
    export PATH="$HOME/.local/node:$PATH"
    export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
    export BASH_DEFAULT_TIMEOUT_MS="${COMMAND_TIMEOUT_MS:-900000}"
    export BASH_MAX_TIMEOUT_MS="${COMMAND_MAX_TIMEOUT_MS:-1800000}"
    claude -p "$prompt_text" \
      --model "$MODEL" \
      --dangerously-skip-permissions \
      --disallowedTools "Bash(git*)" "PowerShell(git*)" "ScheduleWakeup" \
      --setting-sources project,local \
      --settings "$settings_path" \
      --strict-mcp-config \
      --output-format stream-json \
      --verbose \
      --max-budget-usd "$MAX_BUDGET_USD" \
      < /dev/null 2> "$out_dir/stderr.log" \
      | python "$SCRIPT_DIR/stream_logger.py" "$out_dir"
    exit "${PIPESTATUS[0]}"
  )
  finish_one "$run_id" "$wt_dir" "$out_dir" "$?"
}

run_one_codex() {
  local run_id="$1" wt_dir="$2" out_dir="$3" prompt_text="$4"
  echo "[${run_id}] running codex (model=${MODEL})..."
  # MXC enforces the shared path exclusions without elevated's cross-run ACL interference.
  #  - python: inside the sandbox `python` resolves to the Windows Store alias, which the sandbox cannot open, so the
  #    folder of the python running this script goes first in PATH.
  #  - git: GIT_DIR points to a folder that does not exist, so every git command fails, even inside the worktree.
  #  - --ignore-user-config skips ~/.codex/config.toml (default model, memories); --ephemeral keeps no session;
  #    approval_policy=never runs commands without asking (a non-interactive run would reject them), still sandboxed;
  #    per-run overrides select MXC and disable personal memories and external tools.
  #  These variables reach the agent's shell only through shell_environment_policy.set, not from this environment.
  # `command -v python` can itself be the Store alias, so ask python where the real interpreter is.
  local py_dir wt_native="$wt_dir" last_native="$out_dir/last_message.txt" path_native="$PATH"
  py_dir="$(python -c 'import os, sys; print(os.path.dirname(sys.executable))' | tr -d '\r')"
  if command -v cygpath > /dev/null; then
    wt_native="$(cygpath -w "$wt_dir")"; last_native="$(cygpath -w "$out_dir/last_message.txt")"
    path_native="$(cygpath -wp "$PATH")"
  fi
  local sep=":"; command -v cygpath > /dev/null && sep=";"
  # The sandbox user cannot write the usual temp folder, so temp files go inside the worktree.
  mkdir -p "$wt_dir/.tmp" "$wt_dir/.matplotlib"
  (
    cd "$wt_dir" || exit 1
    export OLDPWD="$PWD"  # else the agent's `cd "$OLDPWD"` lands in the launching repo, outside its worktree
    local override
    local -a permission_args=()
    python "$SCRIPT_DIR/isolation_settings.py" --codex-args "$wt_native" "$WORKTREE_BASE" "$REPO_ROOT" "$MAIN_REPO_ROOT" \
      > "$out_dir/codex_permissions.txt" || exit 1
    while IFS= read -r override; do permission_args+=(-c "${override%$'\r'}"); done < "$out_dir/codex_permissions.txt"
    # Codex sometimes stays alive after its turn has completed, until the timeout. The logger marks the completed
    # turn; if Codex is still running CODEX_EXIT_GRACE_SECS later, the watcher stops it and the run counts as finished.
    local done_mark="$out_dir/.codex_turn_completed" pid_file="$out_dir/.codex_pid" watcher
    rm -f "$done_mark" "$pid_file"
    (
      until [ -s "$pid_file" ]; do sleep 1; done
      local codex_pid; codex_pid="$(cat "$pid_file")"
      until [ -f "$done_mark" ]; do kill -0 "$codex_pid" 2>/dev/null || exit 0; sleep 2; done
      sleep "${CODEX_EXIT_GRACE_SECS:-10}"
      kill -TERM "$codex_pid" 2>/dev/null || true
    ) &
    watcher=$!
    # Pass the multiline prompt through stdin; keep it off the Windows command line.
    printf '%s' "$prompt_text" | ( echo "$BASHPID" > "$pid_file"; exec timeout --signal=TERM --kill-after=15s "${CODEX_TIMEOUT_SECS:-1800}s" codex exec --json -m "$MODEL" --skip-git-repo-check --ephemeral --ignore-user-config --ignore-rules --strict-config "${permission_args[@]}" \
      -c "shell_environment_policy.set.PATH='${py_dir}${sep}${py_dir}/Scripts${sep}${path_native}'" \
      -c "shell_environment_policy.set.GIT_DIR='${wt_native}/.git-disabled-for-this-run'" \
      -c "shell_environment_policy.set.MPLCONFIGDIR='${wt_native}/.matplotlib'" \
      -c "shell_environment_policy.set.TEMP='${wt_native}/.tmp'" -c "shell_environment_policy.set.TMP='${wt_native}/.tmp'" \
      -C "$wt_native" -o "$last_native" - \
      2> "$out_dir/stderr.log" ) \
      | python "$SCRIPT_DIR/codex_logger.py" "$out_dir" "$out_dir/last_message.txt"
    local rc="${PIPESTATUS[1]}"
    kill "$watcher" 2>/dev/null; wait "$watcher" 2>/dev/null
    # A completed turn is a finished run, even if Codex had to be stopped afterwards.
    if [ -f "$done_mark" ] && [ "$rc" != 0 ]; then
      echo "codex: turn completed, process stopped afterwards (exit $rc)" >> "$out_dir/stderr.log"; rc=0
    fi
    rm -f "$done_mark" "$pid_file"
    exit "$rc"
  )
}

run_one_pi() {
  local wt_dir="$1" out_dir="$2" prompt_text="$3" cli_exit=0
  prompt_text="${prompt_text//$'\r\n'/$'\n'}"
  # The launcher owns the sandbox, clean home and provider setup. No host fallback.
  # Keep the raw events outside the workspace and do not inherit interactive stdin.
  MSYS2_ARG_CONV_EXCL='*' timeout --signal=TERM --kill-after=15s "${RPOD_PI_TIMEOUT_SECS:-1800}s" \
    "$RPOD_PI_SANDBOX" "$wt_dir" --mode json --no-session \
    --no-extensions --no-mcp --no-skills --no-prompt-templates --no-context-files --no-approve \
    --tools read,bash,edit,write --provider "$RPOD_PI_PROVIDER" --model "$MODEL" -- $'Task:\n'"$prompt_text" \
    < /dev/null > "$out_dir/events.jsonl" 2> "$out_dir/stderr.log" || cli_exit=$?
  python "$SCRIPT_DIR/pi_logger.py" "$out_dir" "$cli_exit" "$MODEL"
}

finish_one() {
  local run_id="$1" wt_dir="$2" out_dir="$3" exit_code="$4"

  echo "[${run_id}] capturing diff, agent outputs and status..."
  git -C "$wt_dir" diff "$BASE_BRANCH" > "$out_dir/diff.patch" 2>/dev/null
  # git diff only covers tracked files; everything the agent created (OCP Gen Results/ etc.) is untracked,
  # so copy it out of the worktree into the results (agent_outputs/ + MANIFEST.json).
  WORKTREE_BASE="$WORKTREE_BASE" python "$SCRIPT_DIR/harvest_agent_outputs.py" --run "$BATCH_ID" "$run_id" \
    > "$out_dir/harvest.log" 2>&1 || echo "[${run_id}] WARNING: harvest failed (see harvest.log)"

  python "$SCRIPT_DIR/extract_status.py" "$out_dir" "$exit_code"

  echo "[${run_id}] done (exit_code=${exit_code})."
}

if [ ! -f "$PROMPTS_FILE" ]; then
  echo "Prompts file not found: $PROMPTS_FILE" >&2
  exit 1
fi

mapfile -t run_ids < <(python "$SCRIPT_DIR/list_prompt_ids.py" "$PROMPTS_FILE" | tr -d "\r")

if [ "${#run_ids[@]}" -eq 0 ]; then
  echo "No prompts found in $PROMPTS_FILE" >&2
  exit 1
fi

echo "Batch ID: ${BATCH_ID}"
echo "Running ${#run_ids[@]} prompt(s) at concurrency ${CONCURRENCY}, model=${MODEL}."

cat > "$RESULTS_DIR/batch.json" <<EOF
{"batch_id": "${BATCH_ID}", "started": "$(date -Iseconds)", "model": "${MODEL}", "skill_mode": "${RPOD_SKILL_MODE}", "base_branch": "${BASE_BRANCH}", "base_commit": "$(git -C "$REPO_ROOT" rev-parse --short "$BASE_BRANCH")", "concurrency": ${CONCURRENCY}, "runs": $(printf '%s\n' "${run_ids[@]}" | python -c "import json,sys; print(json.dumps(sys.stdin.read().split()))")}
EOF

refresh_overview() { python "$SCRIPT_DIR/generate_batch_overview.py" --only "$BATCH_ID" > /dev/null 2>&1 || true; }
( while :; do refresh_overview; sleep "$OVERVIEW_REFRESH_SECS"; done ) &
refresher_pid=$!

# Idle sleep paused earlier batches for hours mid-solve. keep_awake.ps1 holds a
# "system required" request until this script's process exits (even if it crashes).
keep_awake_pid=""
if [ -r "/proc/$$/winpid" ] && command -v powershell.exe > /dev/null; then
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$SCRIPT_DIR/keep_awake.ps1")" \
    -WatchPid "$(cat /proc/$$/winpid)" > /dev/null 2>&1 &
  keep_awake_pid=$!
  echo "Keeping the machine awake until the batch finishes."
fi
trap 'kill "$refresher_pid" $keep_awake_pid 2>/dev/null' EXIT
echo "Live overview: $REPO_ROOT/test-results/rpod-batch/overview.html"

# Create every worktree before any agent starts, so each run's isolation fence covers all siblings.
for run_id in "${run_ids[@]}"; do
  prepare_one "$run_id"
done

run_pids=()
declare -A run_id_by_pid=()
quota_stopped=0
for run_id in "${run_ids[@]}"; do
  if (( ${#run_pids[@]} >= CONCURRENCY )); then
    completed_pid=""
    wait -n -p completed_pid "${run_pids[@]}" || true
    if [ -z "$completed_pid" ]; then
      echo "Could not identify the completed run; stopping this batch." >&2
      quota_stopped=1
      break
    fi
    completed_run="${run_id_by_pid[$completed_pid]}"
    active_pids=()
    for pid in "${run_pids[@]}"; do
      [ "$pid" = "$completed_pid" ] || active_pids+=("$pid")
    done
    run_pids=("${active_pids[@]}")
    unset 'run_id_by_pid[$completed_pid]'
    if [ -f "$RESULTS_DIR/$completed_run/events.jsonl" ] && \
       grep -qi 'hit your usage limit' "$RESULTS_DIR/$completed_run/events.jsonl"; then
      echo "Codex usage limit reached in $completed_run; not starting more runs." >&2
      quota_stopped=1
      break
    fi
  fi
  run_one "$run_id" &
  pid="$!"
  run_pids+=("$pid")
  run_id_by_pid["$pid"]="$run_id"
done

for pid in "${run_pids[@]}"; do wait "$pid" || true; done
kill "$refresher_pid" $keep_awake_pid 2>/dev/null
refresh_overview
if (( quota_stopped )); then exit 1; fi
echo "All runs complete. Batch ${BATCH_ID} results in $RESULTS_DIR"
echo "Run 'python scripts/summarize_batch.py' from $REPO_ROOT to build the summary table (covers all batches)."
