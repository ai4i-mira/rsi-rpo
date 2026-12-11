"""Tokens used by the improver, per training step, from its logs (<arm>-step-<n>.out.txt).

  python rsi/loop/improver_tokens.py [log folder ...]

Default log folders: ~/rpod-si (where run_improver.py writes them) and test-results/hpc/improver-logs (copies of the
cluster's ~/rpod-si). Writes improver_tokens.json into each results folder of ARMS. What each log records:
  Codex (Sol)  "tokens used <n>": Codex's total for the call (input, cached input and output together)
  Pi (Qwen)    the JSON event stream: input (with cache reads) and output tokens per turn
  Claude       "--- usage: {...}" since 19 Nov 2026; for older calls, the session transcript that Claude Code keeps in
               ~/.claude/projects/<folder>/<session>.jsonl (copies from the cluster: test-results/hpc/improver-transcripts)
Only the step's final call is counted (quota-retry attempts are kept apart as *.quota-*.out.txt and skipped).
"""
import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from pi_logger import read_result  # noqa: E402

RESULTS = REPO / "rsi" / "results"
# Arm (the prefix of the log names) -> results folder.
ARMS = {
    "gpt-6-luna-full_skill-train_split_v1-s0": "luna/gated",
    "gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0": "luna/direct",
    "gpt-6-luna-full_skill-memory-20261118-s0": "luna/memory",
    "claude-haiku-5-5-full_skill-train_split_v1-s0": "haiku/gated",
    "claude-haiku-5-5-full_skill-train_split_v1_no_gate_one_rule-s0": "haiku/direct",
    "claude-haiku-5-5-full_skill-train_split_v1_no_gate_memory-s0": "haiku/memory",
    "qwen3.8-27b-fp8-full_skill-gated-20261118-s0": "qwen/gated",
    "qwen3.8-27b-fp8-full_skill-direct-20261118-s0": "qwen/direct",
    "qwen3.8-27b-fp8-full_skill-memory-20261118-s0": "qwen/memory",
    "qwen3.8-27b-fp8-full_skill-direct_qwen_improver-20261118-s0": "qwen/direct_qwen_improver",
}
STEPS = 12
TRANSCRIPTS = [Path.home() / ".claude" / "projects", REPO / "test-results" / "hpc" / "improver-transcripts"]


def transcript_tokens(arm, step):
    """Claude's usage summed over the assistant messages of the step's last improver session (each message once)."""
    suffix = "rpod-si-" + re.sub(r"[^A-Za-z0-9]", "-", f"{arm}-step-{step}")
    sessions = [f for root in TRANSCRIPTS if root.is_dir() for d in root.iterdir()
                if d.is_dir() and d.name.endswith(suffix) for f in d.glob("*.jsonl")]
    if not sessions:
        return None
    seen, parts = set(), dict.fromkeys(("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                                        "output_tokens"), 0)
    for line in max(sessions, key=lambda f: f.stat().st_mtime).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            message = json.loads(line).get("message") or {}
        except ValueError:
            continue
        if message.get("role") != "assistant" or not message.get("usage") or message.get("id") in seen:
            continue
        seen.add(message.get("id"))
        for k in parts:
            parts[k] += int(message["usage"].get(k) or 0)
    return {"total": sum(parts.values()), **parts, "kind": "claude_transcript"} if seen else None


def tokens(text, model):
    """{'total': n, ...} from one log, or None when the log records no count."""
    codex = re.findall(r"^tokens used\s*\n\s*([\d.,]+)\s*$", text, re.M)
    if codex:
        return {"total": int(re.sub(r"[.,]", "", codex[-1])), "kind": "codex_total"}
    claude = re.findall(r"^--- usage: (\{.*\})\s*$", text, re.M)
    if claude:
        data = json.loads(claude[-1])
        usage = data.get("usage") or {}
        parts = {k: int(usage.get(k) or 0) for k in
                 ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
        return {"total": sum(parts.values()), **parts, "cost_usd": data.get("total_cost_usd"), "kind": "claude_usage"}
    if '"type":"agent_start"' in text or '"type": "agent_start"' in text:
        result = read_result(io.StringIO(text.split("\n--- stderr")[0]), 0, model)
        return {"total": sum(result["usage"].values()), **result["usage"], "kind": "pi_usage"}
    return None


def main(folders):
    found = {}
    for folder in folders:
        for log in sorted(Path(folder).glob("*-step-*.out.txt")):
            m = re.fullmatch(r"(.+)-step-(\d+)\.out\.txt", log.name)
            if m and m.group(1) in ARMS:
                found.setdefault(m.group(1), {}).setdefault(int(m.group(2)), log)  # first folder wins
    for arm, target in ARMS.items():
        out = RESULTS / target
        if not (out / "experiment.json").exists():
            continue
        exp = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
        train = out / "seed-0" / "train.json"
        # A step whose batch had no failure never calls the improver: it has no tokens, not a missing record.
        skipped = {s["step"]: s["skipped"] for s in json.loads(train.read_text(encoding="utf-8"))["steps"]
                   if s.get("skipped")} if train.exists() else {}
        steps = {}
        for n in range(1, STEPS + 1):
            if n in skipped:
                steps[n] = {"skipped": skipped[n]}
                continue
            log = found.get(arm, {}).get(n)
            steps[n] = None if log is None else tokens(log.read_text(encoding="utf-8", errors="replace"),
                                                         exp.get("improver", ""))
            if steps[n] is None and str(exp.get("improver", "")).startswith("claude-"):
                steps[n] = transcript_tokens(arm, n)
        measured = [s["total"] for s in steps.values() if s and "total" in s]
        calls = STEPS - len(skipped)
        summary = {"improver": exp.get("improver"), "arm": arm, "steps": steps,
                   "logs_found": sum(arm in found and n in found[arm] for n in range(1, STEPS + 1)),
                   "cost_usd_measured": round(sum(s.get("cost_usd") or 0 for s in steps.values() if s), 4) or None,
                   "improver_calls": calls, "steps_measured": len(measured), "total_measured": sum(measured),
                   "mean_per_step": round(sum(measured) / len(measured)) if measured else None,
                   "note": "null = no log and no transcript for that step; skipped = no failure in the batch, no improver call. Claude totals include cache reads. "
                           "Codex counts are its own total per call; see improver_tokens.py."}
        (out / "improver_tokens.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"{target:24} logs {summary['logs_found']:2}/12, improver calls {calls:2}, measured {len(measured):2}, "
              f"mean/step {summary['mean_per_step']}")


if __name__ == "__main__":
    main(sys.argv[1:] or [Path.home() / "rpod-si", REPO / "test-results" / "hpc" / "improver-logs"])
