"""Self-contained results browser, built directly from the curated experiment exports.

  python rsi/loop/results_explorer.py
  python rsi/loop/results_explorer.py rsi/results/split_v1/luna [-o page.html]

With no folder argument, builds rsi/results/explorer.html for the six current
seed-0 configurations under results/split_v2, using evaluation summaries and curated training edits only.
It does not read raw logs or require local cluster-status snapshots.

With a folder argument, retains the deep historical explorer. Reads every variant folder and, for each seed: summary.json, train.json, every
training/step-K/ (step.json, candidates.json, SKILL.md) and every batch folder holding graded.json + facts.json
(training batches, probes, validation, tests). Nothing is interpreted: the page shows the grader's verdict and checks,
the agent's own verdict, checks and final message, and the skill text after each step. Default output:
test-results/self_improvement/explorer-<model>-<skill>.html (not in git).
"""
import argparse, datetime, hashlib, html, json, pathlib, re, shlex, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from results_layout import current_folder

REPO = pathlib.Path(__file__).resolve().parents[2]
SUMMARY_CHARS = 4000
BATCHES = REPO / "test-results" / "rpod-batch"
CODE_FILES = ("constraint_candidate_template_", "validation_", "case_params", "diagnose")
CODE_CHARS = 12000
IMPROVER_DIR = pathlib.Path.home() / "rpod-si"   # run_improver.py writes <arm>-step-K.out.txt here
ENTRY = re.compile(r"^\[(\d\d:\d\d:\d\d) \+(\d+:\d\d)\] \[[^\]]*\] ([~>]) ?", re.M)


FILE_CHARS = 8000
OUTPUT_CHARS = 2000
HERE = re.compile(r"@(['\"])\r?\n(.*?)\r?\n\1@\s*\|\s*(Set-Content|Out-File|python)([^\n]*)", re.S)
FILE_NAME = re.compile(r"[\w$.-]+\.(?:py|json|md|txt)")


def log_times(batch, pid):
    """Elapsed time of each action in actions.log, in order (messages and commands)."""
    f = BATCHES / batch / pid / "actions.log"
    if not f.exists():
        return []
    text = f.read_text(encoding="utf-8", errors="replace")
    marks = list(ENTRY.finditer(text))
    return [m.group(2) for i, m in enumerate(marks)
            if not text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)].strip().startswith("# ")]


def names_in(text):
    return list(dict.fromkeys(pathlib.PureWindowsPath(x).name for x in re.findall(r"[\w./\\$-]+\.(?:md|py|json|txt|log)", text)))


SOLVE = re.compile(r"python[^\n;|]*?run_scenario\.py['\"]?\s+([\w$][\w.$-]*)((?:\s+--[\w-]+)*)")
RUN_REF = re.compile(r"runs[\\/]+([\w.-]+)[\\/]+(\d+)")
PY_WRITES = re.compile(r"""["']([\w$.-]+\.(?:py|json|md))["']\s*\)?\s*(?:\)\s*)?\.write_text|open\(\s*[^,]*?["']([\w$.-]+\.(?:py|json|md))["'][^)]*["']w""")


def unquote(cmd):
    """Codex logs 'powershell.exe -Command <script>' shell-quoted; return the script itself."""
    try:
        args = shlex.split(cmd, posix=True)
        return args[-1] if len(args) >= 3 and args[-2].lower() == "-command" else cmd
    except ValueError:
        return cmd


def command_parts(cmd, output):
    """Split one shell command into what it did, in order: files written (with their text), scripts, solver runs, reads."""
    cmd = unquote(cmd)
    found = []
    rest = HERE.sub(lambda m: " " * len(m.group(0)), cmd)
    # PowerShell variables holding a file path: $x = Join-Path $dir 'file' or $x = '...file'
    var_file = {v: FILE_NAME.findall(val)[-1] for v, val in re.findall(r"\$(\w+)\s*=\s*([^;]*?\.(?:py|json|md)['\"]?\)?)\s*;", rest)
                if FILE_NAME.findall(val)}
    strings = dict(re.findall(r"\$(\w+)\s*=\s*'([\w.-]+)'\s*[;\n]", rest))
    for m in HERE.finditer(cmd):
        body, how, tail = m.group(2), m.group(3), m.group(4)
        if how == "python":
            written = [a or b for a, b in PY_WRITES.findall(body)]
            found.append((m.start(), {"kind": "script", "text": "Python script" + (" that writes " + ", ".join(written) if written else ""),
                                      "code": body[:FILE_CHARS], "files": written}))
        else:
            head = tail.split(";")[0]
            names = FILE_NAME.findall(head) or [var_file[v] for v in re.findall(r"\$(\w+)", head) if v in var_file]
            name = names[-1] if names else "a file"
            for v, val in strings.items():  # $label = 'dock_slow_approach' -> constraint_candidate_template_$label.py
                name = name.replace("$" + v, val)
            found.append((m.start(), {"kind": "write", "text": name, "code": body[:FILE_CHARS]}))
    # $s = Get-Content -Raw $x; $s = $s.Replace('a','b'); Set-Content $x $s, and $j.key = value on a JSON file
    target, current = None, {}
    for m in re.finditer(r"\$(\w+)\s*=\s*([^;\n]*?\.(?:py|json|md)['\"]?\)?)\s*[;\n]|Get-Content\s+-Raw\s+\$(\w+)|\.Replace\(\s*'((?:[^']|'')*)'\s*,\s*'((?:[^']|'')*)'\s*\)|\$\w+\.(\w+)\s*=\s*([^;]+);", rest):
        if m.group(1):  # a variable now holds this file (variables are reused for several files)
            names = FILE_NAME.findall(m.group(2))
            if names:
                current[m.group(1)] = names[-1]
        elif m.group(3):
            target = current.get(m.group(3), var_file.get(m.group(3)))
        elif m.group(4) is not None and target:
            found.append((m.start(), {"kind": "edit", "text": target, "old": m.group(4).replace("''", "'"), "new": m.group(5).replace("''", "'")}))
        elif m.group(6) and "ConvertFrom-Json" in rest:
            found.append((m.start(), {"kind": "param", "text": "case_params.json", "old": m.group(6), "new": m.group(7).strip()}))
    for m in SOLVE.finditer(rest):
        flags = m.group(2).split()
        found.append((m.start(), {"kind": "diagnose" if "--diagnose" in flags else "solve",
                                  "text": "run_scenario " + strings.get(m.group(1).lstrip("$"), m.group(1)) + " " + " ".join(flags), "output": (output or "")[-OUTPUT_CHARS:],
                                  "run_ref": ["/".join(x) for x in RUN_REF.findall(output or "")][-1:] }))
    parts = [p for _, p in sorted(found, key=lambda x: x[0])]
    if not parts:
        if re.search(r"Get-Content|cat |type |Select-String|rg |grep ", rest):
            parts.append({"kind": "read", "text": ", ".join(names_in(rest)) or rest.strip()[-200:]})
        else:
            parts.append({"kind": "command", "text": rest.strip().splitlines()[-1][-300:] if rest.strip() else ""})
    return parts


def claude_actions(events, times):
    """Claude Code stream-json: assistant text and tool calls (Write/Edit carry the full text), results from tool_result."""
    results = {}
    for e in events:
        if e.get("type") == "user":
            for c in (e.get("message") or {}).get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    body = c.get("content")
                    if isinstance(body, list):
                        body = "\n".join(x.get("text", "") for x in body if isinstance(x, dict))
                    results[c.get("tool_use_id")] = (str(body or ""), bool(c.get("is_error")))
    calls = [c for e in events if e.get("type") == "assistant"
             for c in (e.get("message") or {}).get("content") or [] if isinstance(c, dict) and c.get("type") in ("text", "tool_use")]
    out = []
    for i, c in enumerate(calls):
        t = times[i] if len(times) == len(calls) else None
        if c["type"] == "text":
            out.append({"t": t, "kind": "say", "text": c.get("text", "")[:1500]})
            continue
        name, inp = c.get("name"), c.get("input") or {}
        output, err = results.get(c.get("id"), ("", False))
        if name == "Write":
            out.append({"t": t, "kind": "write", "text": pathlib.PureWindowsPath(inp.get("file_path", "")).name, "code": (inp.get("content") or "")[:FILE_CHARS]})
        elif name in ("Edit", "MultiEdit"):
            fname = pathlib.PureWindowsPath(inp.get("file_path", "")).name
            for ed in inp.get("edits") or [inp]:
                out.append({"t": t, "kind": "edit", "text": fname, "old": ed.get("old_string", ""), "new": ed.get("new_string", "")})
        elif name in ("Bash", "PowerShell"):
            parts = command_parts(inp.get("command", ""), output)
            for j, p in enumerate(parts):
                p.update({"t": t, "exit": 1 if err and j == len(parts) - 1 else None})
                out.append(p)
        elif name == "Read":
            out.append({"t": t, "kind": "read", "text": pathlib.PureWindowsPath(inp.get("file_path", "")).name})
        else:
            out.append({"t": t, "kind": "command", "text": name + " " + json.dumps(inp, ensure_ascii=False)[:200]})
    return out


def log_marks(batch, pid):
    """Times of the '~' (text) and '>' (tool) lines of actions.log, in order."""
    f = BATCHES / batch / pid / "actions.log"
    if not f.exists():
        return []
    return [m.group(2) for m in ENTRY.finditer(f.read_text(encoding="utf-8", errors="replace"))]


def actions(batch, pid):
    """The agent's actions in order, from events.jsonl (full commands), with times from actions.log."""
    f = BATCHES / batch / pid / "events.jsonl"
    if not f.exists():
        return actions_from_log(batch, pid)
    events = []
    for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    if any(e.get("type") == "assistant" for e in events):  # Claude Code
        return claude_actions(events, log_marks(batch, pid))
    items = []
    for e in events:
        it = e.get("item") or {}
        if e.get("type") == "item.completed" and it.get("type") in ("agent_message", "command_execution", "file_change"):
            items.append(it)
    times = log_times(batch, pid)
    out = []
    for i, it in enumerate(items):
        t = times[i] if len(times) == len(items) else None
        if it["type"] == "agent_message":
            out.append({"t": t, "kind": "say", "text": (it.get("text") or "")[:1500]})
        elif it["type"] == "file_change":
            files = [pathlib.PureWindowsPath(c.get("path", "")).name for c in it.get("changes", [])]
            out.append({"t": t, "kind": "write", "text": ", ".join(files), "note": "edited with the file tool; text not logged, see the final files"})
        else:
            code = it.get("exit_code")
            parts = command_parts(it.get("command") or "", it.get("aggregated_output"))
            for j, p in enumerate(parts):  # the exit code belongs to the whole command: show it on its last step
                p.update({"t": t, "exit": code if code not in (0, None) and j == len(parts) - 1 else None})
                out.append(p)
    return out


def timeline(acts, history, final_files, scen_dir=None):
    """Annotate the agent's actions in place: each solver run gets its result (from the run history, matched by the
    run id the solver printed) and the constraint code it was given (the last version written before it, with the
    PowerShell .Replace edits applied). Solver runs in the history that no logged command started are added at the end."""
    final = {c["file"]: c["text"] for c in final_files}
    code, known, cfile, prev, k, used = None, False, None, None, 0, set()
    last_write = {}
    for i, a in enumerate(acts):
        if a["kind"] == "write":
            for name in [n.strip() for n in a["text"].split(",")]:
                last_write[name] = i
                if name.startswith("constraint_candidate"):
                    code, known, cfile = a.get("code"), a.get("code") is not None, name
        elif a["kind"] == "edit":
            last_write[a["text"]] = i
            if a["text"].startswith("constraint_candidate") and known:
                code = code.replace(a["old"], a["new"])
        elif a["kind"] == "script" and any(f.startswith("constraint_candidate") for f in a.get("files", [])):
            known = False
        elif a["kind"] == "solve":
            ref = (a.get("run_ref") or [None])[0]
            h = next((x for x in history if x.get("run") == ref), None) or next((x for x in history[k:] if x.get("run") not in used), {})
            used.add(h.get("run"))
            k = history.index(h) + 1 if h in history else k
            a["result"] = {"run": h.get("run"), "status": h.get("status"), "solve": h.get("solve")}
            rep = next(iter(scen_dir.glob("*/runs/" + h["run"] + "/report.json")), None) if scen_dir and h.get("run") else None
            if rep:  # the agent's own validation of this solve, written by run_scenario after every run
                try:
                    a["result"]["checks"] = [{k: c.get(k) for k in ("name", "passed", "value", "limit", "units", "detail")}
                                             for c in json.loads(rep.read_text(encoding="utf-8")).get("checks", [])]
                except ValueError:
                    pass
            given = code if known else None
            a["given"] = {"file": cfile, "code": given, "prev": prev}
            if given is not None:
                prev = given
    # a file written with the file tool or never shown: its final text goes on its last write
    for name, i in last_write.items():
        a = acts[i]
        if a["kind"] == "write" and not a.get("code") and name in final:
            a["code"], a["code_note"] = final[name], "final version of the file (this write is not in the log)"
    solves = [a for a in acts if a["kind"] == "solve"]
    if solves and solves[-1]["given"]["code"] is None and solves[-1]["given"]["file"] in final:
        later = acts[acts.index(solves[-1]) + 1:]
        if not any(x["kind"] in ("write", "edit", "script") and "constraint_candidate" in x.get("text", "") for x in later):
            solves[-1]["given"].update({"code": final[solves[-1]["given"]["file"]], "from_final": True})
    extra = [{"t": None, "kind": "solve", "text": "solver run started from a script (not in the log)",
              "result": {"run": h.get("run"), "status": h.get("status"), "solve": h.get("solve")}, "given": {}}
             for h in history if h.get("run") not in used]
    if extra:
        at = len(acts) - 1 if acts and acts[-1]["kind"] == "say" else len(acts)
        acts[at:at] = extra
    return acts


def actions_from_log(batch, pid):
    """Fallback when there is no events.jsonl: the short actions.log."""
    f = BATCHES / batch / pid / "actions.log"
    if not f.exists():
        return []
    text = f.read_text(encoding="utf-8", errors="replace")
    marks = list(ENTRY.finditer(text))
    out = []
    for i, m in enumerate(marks):
        body = text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)].strip()
        if body.startswith("# "):
            continue
        ex = re.search(r"\(exit (-?\d+)\)\s*$", body)
        code = int(ex.group(1)) if ex else None
        body = re.sub(r"\s*\(exit -?\d+\)\s*$", "", body)
        if m.group(3) == "~":
            kind, what = "say", body[:700]
        elif body.startswith("edit:"):
            files = [pathlib.PureWindowsPath(x.strip()).name for x in body[5:].split(",") if x.strip()]
            kind, what = "write", ", ".join(files)
        elif "run_scenario.py" in body:
            run = body[body.index("run_scenario.py"):].splitlines()[0].strip("'\" ")
            kind, what = "solve", run.replace("run_scenario.py", "run_scenario").strip()
        elif re.search(r"Get-Content|cat |type |Select-String|rg |grep ", body):
            names = list(dict.fromkeys(pathlib.PureWindowsPath(x).name for x in re.findall(r"[\w./\\-]+\.(?:md|py|json|txt|log)", body)))
            kind, what = "read", ", ".join(names) if names else body.splitlines()[-1][-200:]
        else:
            kind, what = "command", body.splitlines()[-1][-200:]
        out.append({"t": m.group(2), "kind": kind, "text": what, "exit": code})
    return out


def tokens(batch, pid):
    f = BATCHES / batch / pid / "status.txt"
    if not f.exists():
        return {}
    kv = dict(l.split("=", 1) for l in f.read_text(encoding="utf-8").splitlines() if "=" in l)
    num = lambda k: int(kv[k]) if kv.get(k, "").isdigit() else None
    return {"in": num("input_tokens"), "out": num("output_tokens"), "turns": num("num_turns")}


def improver(arm, step):
    """What the improver wrote while working, and its token count, from its saved output."""
    f = IMPROVER_DIR / f"{arm}-step-{step}.out.txt"
    if not f.exists():
        return None
    text = f.read_text(encoding="utf-8", errors="replace")
    notes = [b.strip()[:800] for b in re.findall(r"^codex\n(.*?)(?=^(?:mcp:|exec|codex|tokens used|--- stderr)|\Z)", text, re.M | re.S) if b.strip()]
    if not notes:  # Claude improver: stdout is only its final message
        final = text.split("\n--- stderr")[0].strip()
        notes = [final[:3000]] if final else []
    tok = re.search(r"tokens used\s*\n\s*([\d.,]+)", text)
    reads = len(re.findall(r"read_file \(completed\)", text))
    return {"notes": notes, "tokens": int(re.sub(r"[.,]", "", tok.group(1))) if tok else None, "file_reads": reads}


def scenario_code(batch, pid, scenario):
    """The files the agent wrote for its final scenario: constraint, validation, parameters, diagnosis."""
    if not scenario:
        return []
    d = BATCHES / batch / pid / "agent_outputs" / "OCP Gen Results" / "rpod-constraint-integration" / "scenarios" / scenario
    out = []
    for f in sorted(d.glob("*")) if d.is_dir() else []:
        if f.is_file() and f.name.startswith(CODE_FILES):
            out.append({"file": f.name, "text": f.read_text(encoding="utf-8", errors="replace")[:CODE_CHARS]})
    return out


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def learned_rules(skill_text):
    """The '## Learned rules' section of a SKILL.md, or ''."""
    m = re.search(r"^## Learned rules\s*$(.*)", skill_text, re.M | re.S)
    return m.group(1).strip() if m else ""


def batch_kind(rel):
    parts = rel.split("/")
    if parts[0] == "training":
        return "probe" if parts[2].startswith("probe") else "training"
    return parts[0]  # validation or test


def run_row(g, f):
    """One run: the grader's row plus the agent's facts, without interpretation."""
    keep_g = ("outcome", "verdict", "agent_validation", "agent_solve", "source", "scenario", "final_run",
              "dv_mm_s", "dv_reference_mm_s", "dv_ratio", "review_reasons")
    row = {k: g.get(k) for k in keep_g}
    row["checks"] = [{k: c.get(k) for k in ("name", "passed", "value", "limit", "units", "counted", "detail")}
                     for c in g.get("checks", [])]
    if f:
        row.update({"minutes": f.get("duration_min"), "turns": f.get("turns"), "n_runs": f.get("n_runs"),
                    "run_history": f.get("run_history"), "agent_status": f.get("status"), "solve": f.get("solve"),
                    "iterations": f.get("iterations"), "errors": f.get("errors"),
                    "summary": (f.get("summary") or "")[:SUMMARY_CHARS],
                    "agent_checks": [{k: c.get(k) for k in ("name", "passed", "value", "limit", "units")}
                                     for c in f.get("checks") or []],
                    "params": f.get("params")})
    return row


def collect(root):
    data = {"root": str(root.relative_to(REPO)).replace("\\", "/"), "variants": [], "runs": {}, "prompts": {}}
    for exp in sorted(root.glob("*/experiment.json")):
        vdir = exp.parent
        var = {"name": vdir.name, "experiment": load(exp), "seeds": []}
        start = vdir / "SKILL_start.md"
        var["skill_start"] = start.read_text(encoding="utf-8") if start.exists() else ""
        for sdir in sorted(vdir.glob("seed-*")):
            seed = {"seed": sdir.name, "batches": [], "steps": []}
            for name in ("summary.json", "train.json"):
                p = sdir / name
                seed[name.split(".")[0]] = load(p) if p.exists() else None
            best = sdir / "SKILL_best.md"
            seed["skill_best"] = best.read_text(encoding="utf-8") if best.exists() else ""
            for stepdir in sorted((sdir / "training").glob("step-*"), key=lambda p: int(p.name.split("-")[1])):
                n = int(stepdir.name.split("-")[1])
                info, cands = stepdir / "step.json", stepdir / "candidates.json"
                st = {"n": n, "info": load(info) if info.exists() else {}, "candidates": load(cands) if cands.exists() else []}
                sk = stepdir / "SKILL.md"
                st["skill"] = sk.read_text(encoding="utf-8") if sk.exists() else ""
                rp = stepdir / "report.md"  # what the improver read: the batch's failed runs and a few passing ones
                st["report"] = rp.read_text(encoding="utf-8")[:80000] if rp.exists() else ""
                arm = st["info"].get("arm") or (seed.get("train") or {}).get("arm")
                st["improver"] = improver(arm, n) if arm else None
                seed["steps"].append(st)
            for gp in sorted(sdir.rglob("graded.json")):
                bdir = gp.parent
                rel = str(bdir.relative_to(sdir)).replace("\\", "/")
                g = load(gp)
                fp = bdir / "facts.json"
                facts = {r["id"]: r for r in load(fp)["runs"]} if fp.exists() else {}
                ids = []
                for r in g["runs"]:
                    pid = r["prompt"]
                    key = g["batch"] + "|" + pid
                    if key not in data["runs"]:
                        data["runs"][key] = run_row(r, facts.get(pid))
                        data["runs"][key]["code"] = scenario_code(g["batch"], pid, r.get("scenario"))
                        row = data["runs"][key]
                        row["actions"] = actions(g["batch"], pid)
                        row["actions"] = timeline(row["actions"], row.get("run_history") or [], row["code"],
                                                  BATCHES / g["batch"] / pid / "agent_outputs" / "OCP Gen Results" / "rpod-constraint-integration" / "scenarios")
                        row.pop("code", None)
                        data["runs"][key]["tokens"] = tokens(g["batch"], pid)
                    if pid in facts and facts[pid].get("prompt"):
                        data["prompts"].setdefault(pid, facts[pid]["prompt"])
                    ids.append(pid)
                seed["batches"].append({"path": rel, "kind": batch_kind(rel), "batch": g["batch"], "prompts": ids})
            var["seeds"].append(seed)
        data["variants"].append(var)
    # prompt texts not seen in facts (no_trajectory runs keep them too, but fill from the split's datasets if any)
    for f in (REPO / "rsi" / "requests").glob("*/*.json"):
        try:
            items = load(f)
        except Exception:
            continue
        if isinstance(items, list):
            for x in items:
                if isinstance(x, dict) and "id" in x and "prompt" in x:
                    data["prompts"].setdefault(x["id"], x["prompt"])
    return data


def collect_campaign():
    """Current curated campaign only: never join historical grades to local raw batches."""
    variants = [('gated', 'train_split_v1'), ('direct', 'train_split_v1_no_gate_one_rule'),
                ('memory', 'train_split_v1_no_gate_memory')]
    data = {'root': 'Current campaign · split_v2 · seed 0', 'campaign': [],
            'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'variants': [], 'runs': {}, 'prompts': {}, 'sources': []}
    for model in ('gpt-6-luna', 'claude-haiku-5-5'):
        for version, variant in variants:
            folder = current_folder(model, variant, REPO)
            config = folder / 'experiment.json'
            if not config.exists():
                continue
            def read(relative):
                path = folder / relative
                if not path.exists():
                    return None
                raw = path.read_bytes()
                data['sources'].append({'path': path.relative_to(REPO).as_posix(),
                                        'sha256': hashlib.sha256(raw).hexdigest()})
                return json.loads(raw) if path.suffix == '.json' else raw.decode('utf-8-sig')
            summary = read('evaluation/summary.json')
            selection = read('evaluation/selection-seed-0.json')
            if summary and (summary['model'] != model or summary['split'] != 'split_v2'):
                raise ValueError(f'Wrong evaluation model/split: {folder}')
            if summary:
                for values in summary.get('sets', {}).values():
                    for row in values.values():
                        if sum(row['passes_per_run']) != sum(row['prompts'].values()):
                            raise ValueError(f'Inconsistent counts: {folder}')
                        if (any(not 0 <= n <= row['of'] for n in row['passes_per_run'])
                                or any(not 0 <= n <= len(row['passes_per_run']) for n in row['prompts'].values())):
                            raise ValueError(f'Out-of-range counts: {folder}')
                selected = summary.get('versions', {}).get('s0-validation-best')
                if selected and (not selection or selection['selected_commit'] != selected):
                    raise ValueError(f'Test checkpoint does not match frozen selection: {folder}')
            train = read('seed-0/train.json') or {}
            steps = []
            for step in train.get('steps', []):
                number = step['step']
                info = read(f'seed-0/training/step-{number}/step.json') or {}
                grade = read(f'seed-0/training/step-{number}/batch/graded.json') or {}
                prompts = set(step.get('batch', []))
                verdicts = {r['prompt']: r.get('verdict') for r in grade.get('runs', []) if r.get('prompt') in prompts}
                training = {'passes': sum(v == 'pass' for v in verdicts.values()),
                            'graded': sum(v in ('pass', 'fail') for v in verdicts.values()),
                            'review': sum(v == 'pending' for v in verdicts.values()),
                            'available': len(verdicts), 'expected': len(prompts)}
                steps.append({'step': number, 'epoch': step.get('epoch'),
                              'commit': step.get('commit'), 'winner': info.get('winner'),
                              'edits': info.get('edits', []), 'skipped': info.get('skipped'),
                              'learned_rules': step.get('learned_rules'), 'training': training})
            data['campaign'].append({'model': model, 'version': version, 'variant': variant,
                                     'folder': folder.relative_to(REPO).as_posix(),
                                     'experiment': read('experiment.json'),
                                     'summary': summary, 'selection': selection,
                                     'steps': steps, 'skill': read('seed-0/SKILL_best.md') or '',
                                     'partial_memory': model == 'gpt-6-luna' and version == 'memory'})
    # Prompt text is attached only from the frozen evaluation split, not historical files with reused IDs.
    for path in sorted((REPO / 'rsi/requests/split_v2').glob('*.json')):
        content = load(path)
        if isinstance(content, list):
            for row in content:
                if isinstance(row, dict) and 'id' in row and 'prompt' in row:
                    data['prompts'][row['id']] = row['prompt']
    return data


def campaign_preview(data):
    """Only native model disclosures and Training/Validation/Test tables; no JS needed."""
    esc = lambda value: html.escape(str(value))
    def table(headers, records, caption=None):
        kind = 'validation' if 'Checkpoint' in headers else 'training' if 'Final rules' in headers else 'test'
        body, previous = [], None
        for record in records:
            group = record[0]
            classes = []
            if previous is not None and group != previous:
                classes.append('group-start')
            if group == 'Initial':
                classes.append('baseline')
            if kind == 'validation' and 'selected' in record[1]:
                classes.append('checkpoint-selected')
            cells = [record[0] if group != previous or kind != 'validation' else ''] + list(record[1:])
            body.append('<tr class="' + ' '.join(classes) + '">' + ''.join('<td>' + str(c) + '</td>' for c in cells) + '</tr>')
            previous = group
        return '<div class="tw"><table class="score-table ' + kind + '-table">' + ('<caption>' + esc(caption) + '</caption>' if caption else '') + '<thead><tr>' + ''.join(
            '<th>' + esc(h) + '</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(body) + '</tbody></table></div>'
    def sets(item, split):
        return ((item.get('summary') or {}).get('sets') or {}).get(split, {})
    def value(row):
        if not row or not row.get('passes_per_run') or not row.get('of'):
            return None
        n = row['of'] * len(row['passes_per_run'])
        return sum(row['passes_per_run']), n
    def delta(row, baseline):
        v, b = value(row), value(baseline)
        if not v or not b:
            return '—'
        diff = 100 * (v[0] / v[1] - b[0] / b[1])
        if abs(diff) < .00001:
            return '—'
        return '<span class="delta ' + ('up' if diff > 0 else 'down') + f'">{diff:+.1f} pp</span>'
    def total(row):
        v = value(row)
        if not v:
            return '<span class="muted">Pending</span>'
        text = f'<b>{v[0]}/{v[1]}</b>'
        if row.get('review'):
            text += f'<span class="reps">{row["review"]} review</span>'
        return text
    def run_cells(row, baseline=None):
        counts = (row or {}).get('passes_per_run', [])
        return [str(counts[i]) + '/' + str(row['of']) if i < len(counts) else '—' for i in range(3)] + [total(row), delta(row, baseline)]
    def label(item):
        return item['version'] + ('*' if item['partial_memory'] else '')
    content = []
    for model, name in [('gpt-6-luna', 'Luna'), ('claude-haiku-5-5', 'Haiku')]:
        items = [item for item in data['campaign'] if item['model'] == model]
        if not items:
            continue
        training = []
        for item in items:
            epochs = []
            for epoch in range(3):
                steps = [s for s in item['steps'] if s.get('epoch') == epoch]
                scores = [s['training'] for s in steps]
                expected = sum(s['expected'] for s in scores)
                available = sum(s['available'] for s in scores)
                epochs.append({'passes_per_run': [sum(s['passes'] for s in scores)], 'of': expected,
                               'review': sum(s['review'] for s in scores)}
                              if len(steps) == 4 and expected and available == expected else None)
            cells = [label(item), total(epochs[0])]
            cells += [total(epochs[e]) + '<div class="training-delta">' + delta(epochs[e], epochs[0]) + '</div>' for e in [1, 2]]
            rules = item['steps'][-1].get('learned_rules') if item['steps'] else None
            training.append(cells + [str(rules) if rules is not None else '—'])
        validation = []
        initial = next((sets(item, 'validation').get('start') for item in items if sets(item, 'validation').get('start')), None)
        validation.append(['Initial', 'Start'] + run_cells(initial))
        for item in items:
            rows = sets(item, 'validation')
            for epoch in range(1, 4):
                key = f's0-epoch{epoch}'
                selected = (item.get('selection') or {}).get('selected_version') == key
                validation.append([label(item), f'Epoch {epoch}' + (' · selected' if selected else '')] + run_cells(rows.get(key), initial))
        test = []
        for split, caption in [('test_improvement', 'Hard'), ('test_retention', 'Easy')]:
            initial = next((sets(item, split).get('start') for item in items if sets(item, split).get('start')), None)
            records = [['Initial'] + run_cells(initial)]
            for item in items:
                records.append([label(item)] + run_cells(sets(item, split).get('s0-validation-best'), initial))
            test.append(table(['Variant', 'Run 1', 'Run 2', 'Run 3', 'Total', 'Δ vs initial'], records, caption))
        content.append('<details class="panel model"><summary>' + name + '</summary><div class="detail-stack">' +
                       '<section><h2>Training</h2>' + table(['Variant', 'Epoch 1', 'Epoch 2 · Δ vs 1', 'Epoch 3 · Δ vs 1', 'Final rules'], training) + '</section>' +
                       '<section><h2>Validation</h2>' + table(['Variant', 'Checkpoint', 'Run 1', 'Run 2', 'Run 3', 'Total', 'Δ vs initial'], validation) + '</section>' +
                       '<section><h2>Test</h2>' + ''.join(test) + '</section>' +
                       ('<p class="muted footnote">* memory: partial memory — rules.md was unavailable to the improver.</p>' if model == 'gpt-6-luna' else '') +
                       '</div></details>')
    return ''.join(content)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs='?', help="Optional historical/deep explorer for one model/skill; omit for current campaign")
    ap.add_argument("-o", "--out", help="output html")
    a = ap.parse_args()
    if a.folder:
        root = (REPO / a.folder).resolve() if not pathlib.Path(a.folder).is_absolute() else pathlib.Path(a.folder)
        data = collect(root)
        parts = root.relative_to(REPO / "rsi" / "results").parts
        default_out = REPO / "test-results" / "self_improvement" / f"explorer-{parts[0]}-{parts[-1]}.html"
    else:
        data = collect_campaign()
        default_out = REPO / 'rsi/results/explorer.html'
    out = pathlib.Path(a.out) if a.out else default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    is_campaign = 'campaign' in data
    # Plain, escaped JSON avoids async decompression and works offline across browser contexts.
    payload = json.dumps(data, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    page = (pathlib.Path(__file__).with_name("results_explorer.html").read_text(encoding="utf-8")
            .replace("__TITLE__", html.escape(data['root']))
            .replace('__ROOT__', html.escape(data['root']))
            .replace('__CAMPAIGN_HIDDEN__', '' if is_campaign else 'hidden')
            .replace('__LEGACY_HIDDEN__', 'hidden' if is_campaign else '')
            .replace('__CAMPAIGN_CONTENT__', campaign_preview(data) if is_campaign else '')
            .replace("__DATA__", payload))
    page = re.sub(r'<p id="template-note".*?</p>', '', page)
    out.write_text(page, encoding="utf-8")
    print(f"{out}  ({len(data.get('campaign', data['variants']))} variants, {len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
