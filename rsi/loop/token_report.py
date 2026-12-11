"""Sum the executor's tokens (and, for Claude, the cost) of a results folder, per part of the procedure.

  python rsi/loop/token_report.py <results folder> [...]

Writes <results folder>/tokens.json (in git), so the numbers survive when the raw batches are deleted. Parts:
  test                 test_improvement and test_retention, per evaluated version (start and best; or the condition's name)
  validation           split_v2 validation, per distinct checkpoint (start, epoch 1-3; a checkpoint evaluated under
                       two names counts once). The start skill's validation is the same batches for every condition
                       of an executor (shared: true).
  train_steps          the 12 training batches (steps 1-12)
  train_gate           gated only: the gate's re-runs of the current skill and of each candidate
  train_initial        the start skill on all training prompts, when this arm ran it itself
  train_loop_validation  the in-loop validation on split_v1 (older arms)
Per run it reads the dumps in test-results/batch-usage/*.jsonl (made by batch_usage.py, e.g. from the cluster)
and, for a batch no dump holds, the raw batch in test-results/rpod-batch. When several sources hold a batch, the one
with the most runs counts. Every -addN batch (a prompt run again after an error) counts: it is real spending.

Token fields, the same for every executor:
  input        all input tokens, cached input included (Claude: input + cache creation + cache read)
  cached_input cache reads (Claude cache_read_input_tokens, Codex cached_input_tokens); null for Pi (not reported)
  output       output tokens, reasoning included; reasoning = the reasoning/thinking part of output
  total        input + output (includes cached input; the unit of improver_tokens.json for Claude improvers)
  total_without_cached  total - cached_input (the unit of Codex's "tokens used" footer, very likely)
  cost_usd     Claude's list price; null when a run did not report it (Codex, Pi)
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from batch_usage import run_usage  # noqa: E402
from improver_tokens import ARMS  # noqa: E402

BATCHES = REPO / "test-results" / "rpod-batch"
DUMPS = REPO / "test-results" / "batch-usage"
FOLDER_ARM = {folder: arm for arm, folder in ARMS.items()}
FOLLOWUP_TAG = {"initial_skill": "initial-skill", "without_skill": "transfer-gated-none",
                "transferred_skill": "transfer-gated-full"}
# Evaluation batch prefix when it is not plain "ev" (hpc/followup_worker.py).
EVAL_TAG = {"luna/memory": "luna-memory-full-memory"}
STEPS = 12
TEST_SETS = ("test_improvement", "test_retention")


class Runs:
    """Per-run usage records by batch, from the dumps first and then from raw batches."""

    def __init__(self):
        self.by_batch = {}
        for dump in sorted(DUMPS.glob("*.jsonl")) if DUMPS.is_dir() else []:
            seen = {}
            for line in dump.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                seen.setdefault(record["batch"], {})[record["run"]] = record
            for batch, runs in seen.items():
                if len(runs) > len(self.by_batch.get(batch, {}).get("runs", {})):
                    self.by_batch[batch] = {"source": dump.name, "runs": runs}
        self.raw = {p.name for p in BATCHES.iterdir() if p.is_dir()} if BATCHES.is_dir() else set()

    def names(self):
        return set(self.by_batch) | self.raw

    def get(self, batch):
        if batch not in self.by_batch and batch in self.raw:
            runs = {r.parent.name: {"batch": batch, "run": r.parent.name, **run_usage(r.parent)}
                    for r in sorted((BATCHES / batch).glob("*/result.json"))}
            self.by_batch[batch] = {"source": "test-results/rpod-batch", "runs": runs}
        return self.by_batch.get(batch)


def normalize(record):
    """One run -> the common token fields, plus per model for Claude."""
    kind = record.get("kind")
    if kind == "claude":
        models = {}
        for name, u in record["models"].items():
            cached = int(u.get("cacheReadInputTokens") or 0)
            inp = int(u.get("inputTokens") or 0) + int(u.get("cacheCreationInputTokens") or 0) + cached
            models[name] = {"input": inp, "cached_input": cached, "output": int(u.get("outputTokens") or 0),
                            "reasoning": int(u.get("thinkingTokens") or 0), "cost_usd": u.get("costUSD")}
        run = {f: sum(m[f] for m in models.values()) for f in ("input", "cached_input", "output", "reasoning")}
        run["cost_usd"] = record.get("cost_usd")
        run["models"] = models
        return run
    if kind == "codex" and record.get("codex_usage"):
        u = record["codex_usage"]
        return {"input": int(u.get("input_tokens") or 0), "cached_input": int(u.get("cached_input_tokens") or 0),
                "output": int(u.get("output_tokens") or 0), "reasoning": int(u.get("reasoning_output_tokens") or 0),
                "cost_usd": None}
    u = record.get("usage") or {}
    if not u:
        return None
    if kind == "codex" and not any(u.values()):  # ended before Codex completed a turn: no tokens spent
        return {"input": 0, "cached_input": 0, "output": 0, "reasoning": 0, "cost_usd": None}
    return {"input": int(u.get("input_tokens") or 0), "cached_input": None, "output": int(u.get("output_tokens") or 0),
            "reasoning": None, "cost_usd": record.get("cost_usd")}


def add(total, run):
    for f in ("input", "output"):
        total[f] += run[f]
    for f in ("cached_input", "reasoning", "cost_usd"):
        total[f] = None if total[f] is None or run.get(f) is None else total[f] + run[f]


def stats(runs_db, batches, **extra):
    """Sum over the batches that exist; list the expected ones that do not."""
    total = {"input": 0, "cached_input": 0, "output": 0, "reasoning": 0, "cost_usd": 0.0}
    models, found, missing, runs, no_usage, sources = {}, [], [], 0, 0, set()
    for batch in batches:
        entry = runs_db.get(batch)
        if not entry:
            missing.append(batch)
            continue
        found.append(batch)
        sources.add(entry["source"])
        for record in entry["runs"].values():
            run = normalize(record)
            if run is None:
                no_usage += 1
                continue
            runs += 1
            add(total, run)
            for name, m in (run.get("models") or {}).items():
                into = models.setdefault(name, {"runs": 0, "input": 0, "cached_input": 0, "output": 0,
                                                "reasoning": 0, "cost_usd": 0.0})
                into["runs"] += 1
                add(into, m)
    if not runs:
        return {"runs": 0, "batches": found, "missing_batches": missing, **extra}
    out = {"runs": runs, "runs_without_usage": no_usage, **finish(total, runs)}
    if models:
        out["models"] = {name: {"runs": m.pop("runs"), **finish(m, runs)} for name, m in models.items()}
    return {**out, "batches": found, "missing_batches": missing, "sources": sorted(sources), **extra}


def finish(t, runs):
    """Totals, the derived totals, per-run means and the cached share of input."""
    out = dict(t)
    out["total"] = t["input"] + t["output"]
    out["total_without_cached"] = None if t["cached_input"] is None else out["total"] - t["cached_input"]
    out["cached_share"] = None if t["cached_input"] is None or not t["input"] else round(t["cached_input"] / t["input"], 4)
    if out["cost_usd"] is not None:
        out["cost_usd"] = round(out["cost_usd"], 4)
    out["per_run"] = {f: (None if out[f] is None else round(out[f] / runs, 4 if f == "cost_usd" else 0))
                      for f in ("input", "cached_input", "output", "reasoning", "total", "total_without_cached",
                                "cost_usd")}
    return out


def eval_batches(names, prefix, model, commit, set_name, runs):
    out = []
    for k in range(1, runs + 1):
        base = f"{prefix}-{model}-{commit[:7]}-split_v2-{set_name}-r{k}"
        out += sorted((n for n in names if n == base or re.fullmatch(re.escape(base) + r"-add\d+", n)),
                      key=lambda n: (len(n), n))
    return out


def report(folder, runs_db):
    rel = folder.resolve().relative_to(REPO / "rsi" / "results").as_posix()
    exp = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    model, names = exp["model"], runs_db.names()
    summary_path = folder / "evaluation" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    if exp.get("condition") in FOLLOWUP_TAG:
        prefix = f"ev-{FOLLOWUP_TAG[exp['condition']]}"
        versions = {exp["condition"]: exp["skill"]["commit"]}
    else:
        prefix = f"ev-{EVAL_TAG[rel]}" if rel in EVAL_TAG else "ev"
        versions = summary["versions"] if summary else {}
    runs_per_set = (summary or {}).get("runs_per_set") or {"validation": 3, "test_improvement": 3, "test_retention": 3}
    parts = {"test": {}}
    tested = [v for v in versions if not summary or any(v in summary["sets"].get(s, {}) for s in TEST_SETS)]
    for version in tested:
        per_set = {s: eval_batches(names, prefix, model, versions[version], s, runs_per_set[s]) for s in TEST_SETS}
        shared = version == "start"  # the start skill's test batches are the same for every condition of an executor
        parts["test"][version] = {"all": stats(runs_db, per_set["test_improvement"] + per_set["test_retention"], shared=shared),
                                  **{s: stats(runs_db, b, shared=shared) for s, b in per_set.items()}}
    if summary and "validation" in summary["sets"]:
        parts["validation"], seen, everything = {}, {}, []
        for version in summary["sets"]["validation"]:
            commit = versions[version]
            if commit in seen:
                parts["validation"][version] = {"same_batches_as": seen[commit]}
                continue
            seen[commit] = version
            batches = eval_batches(names, prefix, model, commit, "validation", runs_per_set["validation"])
            everything += batches
            parts["validation"][version] = stats(runs_db, batches, shared=version == "start")
        parts["validation"]["all"] = stats(runs_db, everything)
    arm = FOLDER_ARM.get(rel)
    if arm:
        ordered = lambda pattern: sorted((n for n in names if re.fullmatch(pattern, n)),
                                         key=lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n)])
        a = re.escape(f"si-{arm}")
        parts["train_steps"] = stats(runs_db, [f"si-{arm}-{n}-batch" for n in range(1, STEPS + 1)])
        parts["train_gate"] = stats(runs_db, ordered(a + r"-\d+-(cand-\d+|current)"))
        parts["train_initial"] = stats(runs_db, ordered(a + r"-initial"))
        parts["train_loop_validation"] = stats(runs_db, ordered(a + r"-val-.+"))
    out = {"model": model, "generated": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
           "parts": parts, "fields": __doc__.split("Token fields, the same for every executor:\n")[1].strip()}
    found = [p for p in walk(parts) if p.get("runs")]
    if not found:
        raise SystemExit(f"{rel}: no batch found; nothing written")
    (folder / "tokens.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{rel}: " + ", ".join(f"{k} {v['runs']} runs" if "runs" in v else k for k, v in flat(parts)))


def walk(node):
    if isinstance(node, dict):
        if "runs" in node:
            yield node
        else:
            for v in node.values():
                yield from walk(v)


def flat(parts, prefix=""):
    for k, v in parts.items():
        if isinstance(v, dict) and "runs" not in v and "same_batches_as" not in v:
            yield from flat(v, f"{prefix}{k}/")
        elif isinstance(v, dict):
            yield f"{prefix}{k}", v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    runs_db = Runs()
    for folder in ap.parse_args().folders:
        report(folder, runs_db)


if __name__ == "__main__":
    main()
