"""Copy the current results into the paper folder, as tables and LaTeX macros, so the paper never has hand-typed numbers.

  python rsi/loop/paper_sync.py <paper results folder>

Reads every rsi/results/<executor>/<condition>/ (experiment.json, evaluation/summary.json and
selection-seed-0.json, tokens.json) and writes, in the output folder:
  results.md   one table per set; experiments without results yet are listed as pending
  numbers.tex  \\res{<executor>-<condition>-<set>-<version>-<field>}, field = mean, runs ("24/24/27"), of, total
  results.json everything collected, with the source file of each number
Only the repository's local copy is read: cluster results count once they are fetched into it.
"""
import datetime
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "rsi" / "results"
SETS = ("validation", "test_improvement", "test_retention")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect():
    rows, pending = [], []
    for config in sorted(RESULTS.glob("*/*/experiment.json")):
        folder = config.parent
        executor, condition = folder.parent.name, folder.name
        exp = load(config)
        summary_path = folder / "evaluation" / "summary.json"
        if not summary_path.exists():
            pending.append({"executor": executor, "condition": condition, "model": exp["model"],
                            "improver": exp.get("improver"), "folder": folder.relative_to(REPO).as_posix()})
            continue
        summary = load(summary_path)
        selection = folder / "evaluation" / "selection-seed-0.json"
        selected = load(selection).get("selected_version") if selection.exists() else None
        for name in SETS:
            for version, row in summary["sets"].get(name, {}).items():
                runs = row["passes_per_run"]
                rows.append({"executor": executor, "condition": condition, "model": exp["model"],
                             "improver": exp.get("improver"), "set": name, "version": version,
                             "runs": runs, "of": row["of"], "total": sum(runs),
                             "mean": round(sum(runs) / len(runs), 1), "selected": version == selected,
                             "source": summary_path.relative_to(REPO).as_posix()})
    tokens = {f.parent.relative_to(RESULTS).as_posix(): token_parts(f) for f in sorted(RESULTS.glob("*/*/tokens.json"))}
    improver = {}
    for f in sorted(RESULTS.glob("*/*/improver_tokens.json")):
        data = load(f)
        improver[f.parent.relative_to(RESULTS).as_posix()] = {k: data[k] for k in (
            "improver", "steps_measured", "total_measured", "mean_per_step")} | {"improver_calls": data.get("improver_calls", 12)}
    return rows, pending, tokens, improver


TOKEN_DEFINITIONS = [
    "`tokens` = input + output; input includes cached input (Claude: input + cache creation + cache read; "
    "Codex: input_tokens, which contains cached_input_tokens). Same unit as the Claude improvers' totals.",
    "`tokens-nocache` = tokens minus cached input (cache reads). Does not include cached input; very likely the unit of "
    "the Codex improver's `tokens used` footer (not confirmed).",
    "`cached-share` = cached input / input, in percent. `reasoning` = the reasoning/thinking part of output (included "
    "in output, so in both totals).",
    "`usd` = Claude's list price as Claude Code reports it, helper model included; absent for Codex (Luna, Sol) and Pi.",
    "`per-run-*` = the same quantity divided by the number of runs. Improver totals (`-improver-*`): Claude improvers "
    "include cached input; the Codex (Sol) improver very likely does not, so do not compare it with executor tokens.",
]
TOKEN_PART_KEYS = {"train_steps": "train-steps", "train_gate": "train-gate", "train_initial": "train-initial",
                   "train_loop_validation": "train-loop-validation"}


def token_parts(path):
    """tokens.json -> {"test": {version: {"all"|set: stats}}, ...}; also reads the older format (totals per batch)."""
    data = load(path)
    if "parts" in data:
        return data["parts"]
    version = path.parent.name  # older format: a follow-up folder, one version (the condition), no per-model split
    sets = {}
    for batch, b in data["batches"].items():
        name = next((s for s in ("test_improvement", "test_retention") if f"-{s}-r" in batch), None)
        if name is None:
            continue
        run = {"input": b["input_tokens"] + b["cache_creation_input_tokens"] + b["cache_read_input_tokens"],
               "cached_input": b["cache_read_input_tokens"], "output": b["output_tokens"], "reasoning": None,
               "cost_usd": b["cost_usd"], "runs": b["runs"]}
        for into in (sets.setdefault(name, {}), sets.setdefault("all", {})):
            for k, v in run.items():
                into[k] = None if v is None or (k in into and into[k] is None) else into.get(k, 0) + v
    for s in sets.values():
        s["total"] = s["input"] + s["output"]
        s["total_without_cached"] = s["total"] - s["cached_input"]
        s["cached_share"] = round(s["cached_input"] / s["input"], 4) if s["input"] else None
        s["per_run"] = {f: None if s[f] is None else s[f] / s["runs"] for f in ("total", "total_without_cached", "cost_usd")}
    return {"test": {version: sets}}


def token_macros(name, s):
    """(macro name, value) for one stats block of tokens.json; a value that is unknown gets no macro."""
    if not s or not s.get("runs"):
        return []
    per_run = s.get("per_run") or {}
    values = [("token-runs", s["runs"]),
              ("tokens-M", s["total"] / 1e6, 2), ("tokens-nocache-M", s.get("total_without_cached"), 2, 1e6),
              ("cached-share", s.get("cached_share"), 0, 0.01), ("reasoning-M", s.get("reasoning"), 2, 1e6),
              ("usd", s.get("cost_usd"), 2), ("per-run-tokens-k", per_run.get("total"), 0, 1e3),
              ("per-run-tokens-nocache-k", per_run.get("total_without_cached"), 0, 1e3),
              ("per-run-usd", per_run.get("cost_usd"), 3)]
    out = []
    for field, value, *fmt in values:
        if value is None:
            continue
        if fmt:
            digits, unit = fmt[0], (fmt[1] if len(fmt) > 1 else 1)
            value = f"{value / unit:.{digits}f}"
        out.append((f"{name}-{field}", value))
    models = s.get("models") or {}
    if len(models) > 1:  # e.g. the executor and Claude Code's helper model
        for model, m in models.items():
            out += token_macros(f"{name}-model-{model}", m)
    return out


def token_rows(tokens):
    """(macro prefix, label, stats) for every part of every folder."""
    alias = {"s0-validation-best": "best"}
    for folder, parts in tokens.items():
        base = folder.replace("/", "-")
        for version, sets in parts.get("test", {}).items():
            v = alias.get(version, version)
            note = " (shared by every condition of this executor)" if (sets.get("all") or {}).get("shared") else ""
            yield f"{base}-test-{v}", f"test (both sets), {v}{note}", sets.get("all")
            for name in ("test_improvement", "test_retention"):
                yield f"{base}-{name}-{v}", f"{name}, {v}{note}", sets.get(name)
        for version, s in parts.get("validation", {}).items():
            if "same_batches_as" not in s:
                v = alias.get(version, version)
                label = "validation, all distinct checkpoints" if v == "all" else f"validation, {v}"
                yield f"{base}-validation-{v}", label + (" (shared by every condition of this executor)"
                                                         if s.get("shared") else ""), s
        for part, k in TOKEN_PART_KEYS.items():
            if part in parts:
                yield f"{base}-{k}", k.replace("-", " "), parts[part]


def key(r):
    version = {"s0-validation-best": "best"}.get(r["version"], r["version"])
    return f"{r['executor']}-{r['condition']}-{r['set']}-{version}"


def write(out):
    rows, pending, tokens, improver = collect()
    now = datetime.datetime.now().astimezone().isoformat(timespec="minutes")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"generated": now, "rows": rows, "pending": pending,
                                                  "tokens": tokens, "improver_tokens": improver}, indent=1) + "\n", encoding="utf-8")
    tex = [f"% Generated by rsi/loop/paper_sync.py on {now}. Do not edit by hand.",
           r"\providecommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\textbf{??#1}\fi}"]
    for r in rows:
        for field, value in (("mean", r["mean"]), ("runs", "/".join(map(str, r["runs"]))),
                             ("of", r["of"]), ("total", r["total"])):
            tex.append(rf"\expandafter\def\csname res@{key(r)}-{field}\endcsname{{{value}}}")
    for folder, v in improver.items():
        name = folder.replace("/", "-")
        for field in ("steps_measured", "total_measured", "mean_per_step"):
            tex.append(rf"\expandafter\def\csname res@{name}-improver-{field.replace('_', '-')}\endcsname{{{v[field]}}}")
        tex.append(rf"\expandafter\def\csname res@{name}-improver-total-measured-M\endcsname{{{v['total_measured'] / 1e6:.2f}}}")
    token_list = list(token_rows(tokens))
    for prefix, _, s in token_list:
        for macro, value in token_macros(prefix, s):
            tex.append(rf"\expandafter\def\csname res@{macro}\endcsname{{{value}}}")
    (out / "numbers.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    md = [f"# Results (generated {now})", "",
          "Generated from the repository by `rsi/loop/paper_sync.py`; do not edit. In LaTeX, "
          "`\\input{results/numbers.tex}` then `\\res{<key>-mean}` (also `-runs`, `-of`, `-total`). "
          "`best` = the checkpoint chosen on validation (marked *); `start` = the starting skill.", ""]
    for name in SETS:
        part = [r for r in rows if r["set"] == name]
        if not part:
            continue
        md += [f"## {name}", "", "| key | executor | improver | runs | mean | of |", "|---|---|---|---|---|---|"]
        for r in part:
            md.append(f"| `{key(r)}`{' *' if r['selected'] else ''} | {r['model']} | {r['improver'] or '-'} | "
                      f"{'/'.join(map(str, r['runs']))} | {r['mean']} | {r['of']} |")
        md.append("")
    md += ["## Pending (configured, no results in the repository yet)", ""]
    md += [f"- `{p['folder']}`: {p['model']}, improver {p['improver'] or '-'}" for p in pending] or ["- none"]
    md += ["", "## Executor tokens (tokens.json, made by token_report.py)", ""]
    md += [f"- {line}" for line in TOKEN_DEFINITIONS]
    md += ["", "Macros: `\\res{<key>-tokens-M}`, also `-tokens-nocache-M`, `-cached-share`, `-reasoning-M`, `-usd`, "
           "`-per-run-tokens-k`, `-per-run-tokens-nocache-k`, `-per-run-usd`, `-token-runs` (the number of runs the tokens cover; `-runs` stays the passes per run); for Claude, the same per model "
           "as `<key>-model-<model>-...`.", "",
           "| key | part | runs | tokens (M) | without cached (M) | cached share | per run (k) | USD | per run USD |",
           "|---|---|---|---|---|---|---|---|---|"]
    for prefix, label, s in token_list:
        if not s or not s.get("runs"):
            continue
        m = dict(token_macros(prefix, s))
        g = lambda f: m.get(f"{prefix}-{f}", "-")
        md.append(f"| `{prefix}` | {label} | {s['runs']} | {g('tokens-M')} | {g('tokens-nocache-M')} | "
                  f"{g('cached-share')}% | {g('per-run-tokens-k')} | {g('usd')} | {g('per-run-usd')} |")
        for model in (s.get("models") or {}) if len(s.get("models") or {}) > 1 else ():
            mm = f"{prefix}-model-{model}"
            md.append(f"| `{mm}` | {label}, {model} only | {m.get(mm + '-token-runs', '-')} | {m.get(mm + '-tokens-M', '-')} | "
                      f"{m.get(mm + '-tokens-nocache-M', '-')} | {m.get(mm + '-cached-share', '-')}% | "
                      f"{m.get(mm + '-per-run-tokens-k', '-')} | {m.get(mm + '-usd', '-')} | {m.get(mm + '-per-run-usd', '-')} |")
    if not token_list:
        md.append("- none yet")
    md += ["", "## Improver tokens per training step (improver_tokens.json; key `<executor>-<condition>-improver-...`)", "",
           "| folder | improver | improver calls measured (steps with no failure make no call) | mean per call | total measured |",
           "|---|---|---|---|---|"]
    md += [f"| `{k}` | {v['improver']} | {v['steps_measured']}/{v['improver_calls']} | {v['mean_per_step']} | {v['total_measured']} |"
           for k, v in improver.items()]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows, {len(pending)} pending -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    write(Path(sys.argv[1]))
