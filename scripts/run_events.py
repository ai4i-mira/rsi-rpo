"""Parse Claude Code event streams into a run trace (actions, tokens, milestones).

Reads either the live `events.jsonl` written by stream_logger.py (claude
`--output-format stream-json`) or a copied session `transcript.jsonl`; both carry
a per-event `timestamp` and the same assistant/user message shapes.
"""
import datetime
import json
import pathlib
import re

SCENARIO_ROOT = pathlib.Path("OCP Gen Results") / "rpod-constraint-integration"


def parse_ts(value):
    if not value:
        return None
    try:
        ts = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=datetime.timezone.utc)
    return ts.astimezone()


def load_events(path):
    path = pathlib.Path(path)
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _short_path(value, cwd):
    p = str(value or "").replace("\\", "/")
    if cwd:
        root = str(cwd).replace("\\", "/").rstrip("/") + "/"
        if p.lower().startswith(root.lower()):
            p = p[len(root):]
    for marker in ("OCP Gen Results/rpod-constraint-integration/", ".claude/skills/rpod-constraint-integration/"):
        if marker in p:
            p = ("results/" if marker.startswith("OCP") else "skill/") + p.split(marker, 1)[1]
    return p


def _first_line(text, limit=160):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summarize_tool(name, inp, cwd=None):
    inp = inp if isinstance(inp, dict) else {}
    if name in ("Bash", "PowerShell"):
        return _first_line(inp.get("description") or inp.get("command"))
    if name in ("Read", "Write", "Edit"):
        return _short_path(inp.get("file_path"), cwd)
    if name == "NotebookEdit":
        return _short_path(inp.get("notebook_path"), cwd)
    if name in ("Glob", "Grep"):
        where = "/".join(_short_path(inp.get("path"), cwd).split("/")[-2:]) if inp.get("path") else ""
        return _first_line(f"{inp.get('pattern', '')}" + (f"  in {where}" if where else ""))
    if name == "Skill":
        return str(inp.get("skill", ""))
    if name == "Agent":
        return _first_line(inp.get("description") or inp.get("prompt"))
    if name == "TodoWrite":
        return f"updated task list ({len(inp.get('todos') or [])} items)"
    return _first_line(json.dumps(inp)[:200])


def _match_text(name, inp):
    """Small searchable string (paths/commands only, never file contents)."""
    inp = inp if isinstance(inp, dict) else {}
    keys = ("file_path", "notebook_path", "command", "skill", "path", "pattern", "description")
    return (name + " " + " ".join(str(inp.get(k, "")) for k in keys)).replace("\\", "/")


def _norm_dir(value):
    return str(value or "").replace("\\", "/").rstrip("/").lower()


DENIED_PATTERN = re.compile(r"has been denied|denied by your permission settings|was blocked", re.IGNORECASE)

# Per-session temp/scratch space is not shared knowledge, so touching it is not a leak.
_ALLOWED_OUTSIDE = ("/appdata/local/temp/", "/tmp/")


def outside_path(inp, cwd):
    """Absolute file path a file tool touched outside the run's own worktree, else None."""
    if not isinstance(inp, dict) or not cwd:
        return None
    own = _norm_dir(cwd) + "/"
    for key in ("file_path", "notebook_path", "path"):
        raw = inp.get(key)
        if not raw:
            continue
        p = str(raw).replace("\\", "/")
        is_abs = bool(re.match(r"^([a-zA-Z]:/|/|~)", p))
        if not is_abs:
            continue
        low = p.lower()
        if re.match(r"^/[a-z]/", low):  # MSYS form /c/Users/... -> c:/users/...
            low = low[1] + ":" + low[2:]
        if (low.rstrip("/") + "/").startswith(own) or any(a in low for a in _ALLOWED_OUTSIDE):
            continue
        return p
    return None


def outside_outcome(entry):
    """blocked (permission denied), failed (other error), or reached (the tool call succeeded)."""
    action = entry["action"]
    if action.get("denied"):
        return "blocked"
    return "failed" if action["status"] == "error" else "reached"


def _count(n, word):
    return f"{n} outside attempt{'s' if n != 1 else ''} {word}"


def isolation_summary(trace):
    """(state, notes) where state is clean / leak / unknown; blocked or failed attempts leaked nothing."""
    iso = trace["isolation"]
    problems = []
    if iso["memory_paths"]:
        problems.append("auto-memory on")
    if iso["mcp_servers"]:
        problems.append("MCP: " + ", ".join(iso["mcp_servers"]))
    for d in iso["extra_dirs"]:
        problems.append("extra dir: " + str(d))
    outcomes = [outside_outcome(o) for o in iso["outside"]]
    reached = outcomes.count("reached")
    if reached:
        problems.append(f"{reached} file access{'es' if reached != 1 else ''} outside worktree")
    notes = [_count(outcomes.count(w), w) for w in ("blocked", "failed") if outcomes.count(w)]
    if problems:
        return "leak", problems + notes
    return ("clean" if iso["known"] else "unknown"), notes


def build_trace(events, cwd=None):
    trace = {
        "started": None,
        "last_event": None,
        "session_id": None,
        "model": None,
        "actions": [],
        "todos": [],
        "result": None,
        "tokens": {"input": 0, "output": 0, "context": 0, "final": False},
        # known=False until an init event or environment snapshot says what the session loaded.
        "isolation": {"known": False, "memory_paths": None, "mcp_servers": [], "extra_dirs": [], "outside": []},
    }
    by_tool_id = {}
    msg_usage = {}
    iso = trace["isolation"]

    for e in events:
        att = e.get("attachment")
        if isinstance(att, dict) and att.get("type") == "environment":
            snap = att.get("snapshot") or {}
            cwd = cwd or snap.get("workingDirectory")
            own = [_norm_dir(cwd), _norm_dir(snap.get("workingDirectory"))]
            iso["extra_dirs"] = [
                d for d in snap.get("additionalWorkingDirectories") or []
                if not any(o and (_norm_dir(d) == o or _norm_dir(d).startswith(o + "/")) for o in own)
            ]
            iso["known"] = True
        ts = parse_ts(e.get("timestamp") or e.get("_received_at"))
        if ts:
            trace["started"] = trace["started"] or ts
            trace["last_event"] = ts
        etype = e.get("type")
        trace["session_id"] = trace["session_id"] or e.get("session_id") or e.get("sessionId")

        if etype == "system" and e.get("subtype") == "init":
            trace["model"] = e.get("model")
            cwd = cwd or e.get("cwd")
            iso["known"] = True
            iso["memory_paths"] = e.get("memory_paths") or None
            iso["mcp_servers"] = [s.get("name") if isinstance(s, dict) else str(s) for s in e.get("mcp_servers") or []]
            continue

        if etype == "result":
            trace["result"] = e
            continue

        msg = e.get("message")
        if not isinstance(msg, dict):
            continue
        sub = bool(e.get("parent_tool_use_id") or e.get("isSidechain"))
        content = msg.get("content") if isinstance(msg.get("content"), list) else []

        if etype == "assistant":
            usage = msg.get("usage") or {}
            mid = msg.get("id")
            if usage and mid:
                prompt_side = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                prev = msg_usage.get(mid, (0, 0))
                msg_usage[mid] = (max(prev[0], prompt_side), max(prev[1], int(usage.get("output_tokens") or 0)))
                if not sub:
                    trace["tokens"]["context"] = prompt_side
            for c in content:
                ctype = c.get("type")
                if ctype == "tool_use":
                    if c.get("id") in by_tool_id:
                        continue
                    name = c.get("name", "?")
                    inp = c.get("input")
                    if name == "TodoWrite" and isinstance(inp, dict):
                        trace["todos"] = inp.get("todos") or []
                    action = {
                        "t": ts,
                        "end": None,
                        "tool": name,
                        "summary": summarize_tool(name, inp, cwd),
                        "match": _match_text(name, inp),
                        "path": str((inp or {}).get("file_path") or (inp or {}).get("notebook_path") or "").replace("\\", "/") if isinstance(inp, dict) else "",
                        "status": "running",
                        "sub": sub,
                    }
                    by_tool_id[c.get("id")] = action
                    trace["actions"].append(action)
                    outside = outside_path(inp, cwd)
                    if outside:
                        iso["outside"].append({"t": ts, "tool": name, "path": outside, "action": action})
                elif ctype == "text" and not sub and str(c.get("text", "")).strip():
                    trace["actions"].append(
                        {"t": ts, "end": ts, "tool": "note", "summary": _first_line(c["text"], 220), "match": "", "path": "", "status": "ok", "sub": False}
                    )
        elif etype == "user":
            for c in content:
                if c.get("type") != "tool_result":
                    continue
                action = by_tool_id.get(c.get("tool_use_id"))
                if action:
                    action["status"] = "error" if c.get("is_error") else "ok"
                    action["end"] = ts
                    # Shell commands aren't path-checked above; a permission denial still marks a blocked attempt.
                    body = c.get("content") if isinstance(c.get("content"), str) else json.dumps(c.get("content"))
                    action["denied"] = bool(c.get("is_error") and DENIED_PATTERN.search(body or ""))
                    if action["denied"] and not any(o["action"] is action for o in iso["outside"]):
                        iso["outside"].append({"t": action["t"], "tool": action["tool"], "path": action["summary"], "action": action})

    trace["tokens"]["input"] = sum(v[0] for v in msg_usage.values())
    trace["tokens"]["output"] = sum(v[1] for v in msg_usage.values())
    if trace["result"]:
        apply_result(trace, trace["result"])
    return trace


def apply_result(trace, result):
    """Attach the final result event (from the stream or result.json): exact token totals, closed actions."""
    trace["result"] = result
    if not trace["model"] and isinstance(result.get("modelUsage"), dict) and result["modelUsage"]:
        trace["model"] = next(iter(result["modelUsage"]))
    final_usage = result.get("usage")
    if isinstance(final_usage, dict) and final_usage:
        trace["tokens"]["input"] = sum(int(final_usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        trace["tokens"]["output"] = int(final_usage.get("output_tokens") or 0)
        trace["tokens"]["final"] = True
    for a in trace["actions"]:
        if a["status"] == "running":
            a["status"] = "unknown"


# --- Milestones: the skill's Standard Workflow, detected from actions and output files ---

def _any_action(trace, pattern):
    rx = re.compile(pattern, re.IGNORECASE)
    for a in trace["actions"]:
        if a["match"] and rx.search(a["match"]):
            return a["t"]
    return None


def _write_action(trace, name_pattern):
    rx = re.compile(r"/scenarios/.*" + name_pattern, re.IGNORECASE)
    for a in trace["actions"]:
        if a["tool"] in ("Write", "Edit", "NotebookEdit") and rx.search(a["path"]):
            return a["t"]
    return None


def _oldest_file(root, patterns):
    if root is None or not root.exists():
        return None
    times = []
    for pat in patterns:
        try:
            for p in root.glob(pat):
                try:
                    times.append(p.stat().st_mtime)
                except OSError:
                    pass
        except OSError:
            # Unreadable subtree (e.g. over MAX_PATH in old OneDrive worktrees): fall back to event detection.
            continue
    if not times:
        return None
    return datetime.datetime.fromtimestamp(min(times)).astimezone()


MILESTONES = [
    ("skill", "Load the RPOD skill", lambda t, r: _any_action(t, r"^Skill .*rpod|rpod-constraint-integration/SKILL\.md"), None),
    ("params", "Create scenario folder + case_params.json", lambda t, r: _write_action(t, r"case_params\.json$"), ["scenarios/*/case_params.json"]),
    ("scp", "Generate SCP constraint file", lambda t, r: _write_action(t, r"constraint_candidate_template_[^/]*\.py$"), ["scenarios/*/constraint_candidate_template_*.py"]),
    ("validation", "Generate validation module", lambda t, r: _write_action(t, r"/validation_[^/]*\.py$"), ["scenarios/*/validation_*.py"]),
    ("plotting", "Generate plotting + plot config", lambda t, r: _write_action(t, r"/plot(ting|_config)_[^/]*\.py$"), ["scenarios/*/plotting_*.py"]),
    ("readme", "Write scenario README", lambda t, r: _write_action(t, r"/README\.md$"), ["scenarios/*/README.md"]),
    # run_scenario.py since the runner replaced per-scenario notebooks; nbconvert etc. for older batches.
    ("execute", "Run the scenario (solve + validate)", lambda t, r: _any_action(t, r"run_scenario\.py|nbconvert|papermill|nbclient|ExecutePreprocessor|jupyter\s+execute"), ["scenarios/**/report.json"]),
    ("dashboards", "Dashboards rebuilt", lambda t, r: None, ["dashboards/master_dashboard.html"]),
    ("final", "Final run marked", lambda t, r: _any_action(t, r"run_scenario\.py.*--(final|mark-final)"), ["scenarios/*/final_run.json"]),
    ("summary", "Final summary", lambda t, r: t["last_event"] if t["result"] else None, None),
]


def milestones(trace, worktree_dir=None, running=False):
    results_root = pathlib.Path(worktree_dir) / SCENARIO_ROOT if worktree_dir else None
    out = []
    for key, label, detect, file_patterns in MILESTONES:
        when = detect(trace, results_root)
        done = when is not None
        if not done and file_patterns:
            when = _oldest_file(results_root, file_patterns)
            done = when is not None
            # Files can be rewritten after the run (e.g. re-running the notebook by hand);
            # a modification time past the run's end says nothing about when the step happened.
            if when and not running and trace["last_event"] and when > trace["last_event"]:
                when = None
        out.append({"key": key, "label": label, "done_at": when, "state": "done" if done else "pending"})
    # The first open step after the last completed one is where the agent is heading.
    last_done = max((i for i, m in enumerate(out) if m["state"] == "done"), default=-1)
    for i, m in enumerate(out):
        if m["state"] == "pending" and i < last_done:
            m["state"] = "skipped"
    if running and last_done + 1 < len(out):
        out[last_done + 1]["state"] = "current"
    return out


def dashboards(worktree_dir):
    """(label, path) for the master dashboard and every per-run dashboard."""
    if not worktree_dir:
        return []
    root = pathlib.Path(worktree_dir) / SCENARIO_ROOT / "dashboards"
    found = []
    master = root / "master_dashboard.html"
    if master.exists():
        found.append(("Master dashboard", master))
    for p in sorted((root / "scenarios").glob("*/dashboard.html")):
        found.append((p.parent.name, p))
    return found


def fmt_tokens(n):
    n = int(n or 0)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def fmt_elapsed(seconds):
    seconds = int(max(0, seconds or 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
