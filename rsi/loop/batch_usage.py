"""Print the token usage of every run in a folder of batches, one JSON line per run (read-only; standard library only).

  python rsi/loop/batch_usage.py <rpod-batch folder> [batch-name prefix ...] > usage.jsonl

Runs on the laptop or on the cluster (ssh <cluster> 'python3 - <folder>' < batch_usage.py), so that the token counts
can be fetched without copying the raw batches. Per run it keeps:
  claude  result.json usage (input, cache creation, cache read, output), total_cost_usd, and modelUsage per model
          (tokens and costUSD for each model, e.g. the executor and Claude Code's helper model)
  codex   the turn.completed usage summed over events.jsonl (input including cached input, cached input, output,
          reasoning output); result.json alone reports cache reads as 0
  pi      result.json usage (Qwen)
"""
import json
import sys
from pathlib import Path


def codex_usage(events):
    total, turns = {}, 0
    with open(events, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"turn.completed"' not in line:
                continue
            try:
                usage = json.loads(line).get("usage") or {}
            except ValueError:
                continue
            turns += 1
            for k, v in usage.items():
                if isinstance(v, (int, float)):
                    total[k] = total.get(k, 0) + v
    return (total, turns) if turns else (None, 0)


def run_usage(run):
    try:
        data = json.loads((run / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"error": "no readable result.json"}
    out = {"usage": {k: v for k, v in (data.get("usage") or {}).items() if isinstance(v, (int, float))},
           "cost_usd": data.get("total_cost_usd")}
    models = data.get("modelUsage")
    if models:
        out["kind"] = "claude"
        out["models"] = {m: {k: u.get(k) for k in ("inputTokens", "cacheCreationInputTokens", "cacheReadInputTokens",
                                                   "outputTokens", "thinkingTokens", "costUSD")}
                         for m, u in models.items()}
    elif (run / "events.jsonl").exists():
        out["kind"] = "codex"
        out["codex_usage"], out["codex_turns"] = codex_usage(run / "events.jsonl")
    else:
        out["kind"] = "pi" if "pi" in str(data.get("type", "")).lower() or data.get("model") else "unknown"
        out["model"] = data.get("model")
    return out


def main(root, prefixes):
    for batch in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        if prefixes and not any(batch.name.startswith(p) for p in prefixes):
            continue
        for result in sorted(batch.glob("*/result.json")):
            print(json.dumps({"batch": batch.name, "run": result.parent.name, **run_usage(result.parent)}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
