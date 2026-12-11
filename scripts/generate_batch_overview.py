"""Build the batch test overview pages under test-results/rpod-batch/.

  overview.html                 every batch, newest first
  <batch>/index.html            live cards for each run: checklist, current action, tokens, dashboards
  <batch>/<run>/run.html        full time-stamped action timeline for one run

Pages auto-refresh while any run is active. run-rpod-batch.sh regenerates them every
few seconds during a batch; run this script by hand to refresh at any other time.
"""
import datetime
import html
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_events  # noqa: E402
from run_events import fmt_elapsed, fmt_tokens  # noqa: E402

STALL_MINUTES = 60
REFRESH_SECS = 10


def path_exists(path: pathlib.Path) -> bool:
    if path.exists():
        return True
    # Windows MAX_PATH (260 char) workaround: retry with the extended-length prefix.
    return pathlib.Path("\\\\?\\" + str(path)).exists()


def read_text(path: pathlib.Path):
    if path_exists(path):
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return pathlib.Path("\\\\?\\" + str(path)).read_text(encoding="utf-8")
    return None


def read_status(status_path: pathlib.Path):
    text = read_text(status_path)
    if text is None:
        return None
    fields = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            fields[k] = v
    return fields


def esc(value):
    return html.escape(str(value if value is not None else ""))


def clock(ts):
    return ts.strftime("%H:%M:%S") if ts else "-"


def since(ts, start):
    return "+" + fmt_elapsed((ts - start).total_seconds()) if ts and start else ""


# --- Data collection ---------------------------------------------------------

def final_trajectory(worktree_dir):
    """The run the agent put forward: {'scenario', 'run', 'status', 'marked'} or None.

    Reads scenarios/<label>/final_run.json (run_scenario.py --final / --mark-final) and that run's
    report.json. If no run is marked final, falls back to the newest report, with marked=False.
    """
    if worktree_dir is None:
        return None
    scen_root = pathlib.Path(worktree_dir) / run_events.SCENARIO_ROOT / "scenarios"
    if not path_exists(scen_root):
        return None
    best = None
    for scen in sorted(p for p in scen_root.iterdir() if p.is_dir()):
        marker = read_text(scen / "final_run.json")
        if marker:
            try:
                ref = json.loads(marker).get("run")
            except json.JSONDecodeError:
                ref = None
            report_text = read_text(scen / "runs" / ref / "report.json") if ref else None
            status = "UNKNOWN"
            if report_text:
                try:
                    status = (json.loads(report_text).get("validation") or {}).get("status") or "UNKNOWN"
                except json.JSONDecodeError:
                    pass
            return {"scenario": scen.name, "run": ref, "status": status, "marked": True}
        try:
            reports = list(scen.glob("runs/*/*/report.json"))
        except OSError:  # unreadable subtree (e.g. over MAX_PATH in old OneDrive worktrees)
            reports = []
        for report in reports:
            try:
                mtime = report.stat().st_mtime
                if best is None or mtime > best[0]:
                    best = (mtime, scen.name, report)
            except OSError:
                continue
    if best is None:
        return None
    _, scen_name, report = best
    try:
        status = (json.loads(report.read_text(encoding="utf-8")).get("validation") or {}).get("status") or "UNKNOWN"
    except (OSError, json.JSONDecodeError):
        status = "UNKNOWN"
    return {"scenario": scen_name, "run": f"{report.parent.parent.name}/{report.parent.name}", "status": status, "marked": False}

def collect_run(batch_id, run_dir, worktree_base, legacy_worktree_base, now):
    run_id = run_dir.name
    fields = read_status(run_dir / "status.txt")
    worktree_dir = worktree_base / f"{batch_id}-{run_id}"
    if not path_exists(worktree_dir):
        # Batches created before worktrees moved out of OneDrive.
        legacy_dir = legacy_worktree_base / f"rpod-batch-{batch_id}-{run_id}"
        worktree_dir = legacy_dir if path_exists(legacy_dir) else None

    live_events = run_dir / "events.jsonl"
    events = run_events.load_events(live_events if live_events.exists() else run_dir / "transcript.jsonl")
    if live_events.exists():
        # The stream has no environment snapshot (extra working dirs); the copied transcript does.
        events = [
            e for e in run_events.load_events(run_dir / "transcript.jsonl")
            if isinstance(e.get("attachment"), dict) and e["attachment"].get("type") == "environment"
        ] + events
    trace = run_events.build_trace(events, cwd=worktree_dir)
    if trace["result"] is None:
        # Older runs (json output format): the transcript has no result event, result.json does.
        result_text = read_text(run_dir / "result.json")
        try:
            result = json.loads(result_text) if result_text else None
        except json.JSONDecodeError:
            result = None
        if isinstance(result, dict) and result.get("type") == "result":
            run_events.apply_result(trace, result)

    if fields is not None:
        is_error = fields.get("is_error", "?")
        state = "done" if is_error in ("False", "false", "0") else "error"
    elif live_events.exists():
        idle = (now - trace["last_event"]).total_seconds() / 60 if trace["last_event"] else 0
        state = "stalled" if idle > STALL_MINUTES else "running"
    else:
        # Worktrees are created up front, so a worktree without events is still waiting for a slot.
        state = "queued"

    active = state in ("running", "starting")
    start = trace["started"]
    end = trace["last_event"] if not active else now
    pending = [a for a in trace["actions"] if a["status"] == "running"]
    result = trace["result"] or {}

    return {
        "batch_id": batch_id,
        "run_id": run_id,
        "state": state,
        "active": active,
        "prompt": (read_text(run_dir / "prompt.txt") or "").strip(),
        "fields": fields or {},
        "trace": trace,
        "start": start,
        "elapsed": (end - start).total_seconds() if start and end else None,
        "idle_minutes": (now - trace["last_event"]).total_seconds() / 60 if trace["last_event"] and active else None,
        "current": pending[-1] if pending else (trace["actions"][-1] if trace["actions"] else None),
        "current_pending": bool(pending),
        "milestones": run_events.milestones(trace, worktree_dir, running=active),
        "dashboards": run_events.dashboards(worktree_dir),
        "worktree": worktree_dir,
        "isolation": run_events.isolation_summary(trace),
        "final": final_trajectory(worktree_dir),
        "final_text": result.get("result") or "",
        "has_log": (run_dir / "actions.log").exists(),
        "has_diff": (run_dir / "diff.patch").exists(),
    }


def collect_batches(results_root, worktree_base, legacy_worktree_base, now, only=None):
    batches = []
    if not results_root.exists():
        return batches
    for batch_dir in sorted((d for d in results_root.iterdir() if d.is_dir() and (only is None or d.name == only)),
                            key=lambda d: d.name, reverse=True):
        run_dirs = sorted(d for d in batch_dir.iterdir() if d.is_dir())
        if not run_dirs:
            continue  # pre-batch-ID layout (run folders directly under rpod-batch/)
        meta = {}
        meta_text = read_text(batch_dir / "batch.json")
        if meta_text:
            try:
                meta = json.loads(meta_text)
            except json.JSONDecodeError:
                meta = {}
        runs = [collect_run(batch_dir.name, d, worktree_base, legacy_worktree_base, now) for d in run_dirs]
        starts = [r["start"] for r in runs if r["start"]]
        ends = [r["start"] + datetime.timedelta(seconds=r["elapsed"]) for r in runs if r["start"] and r["elapsed"] is not None]
        batches.append(
            {
                "id": batch_dir.name,
                "dir": batch_dir,
                "meta": meta,
                "runs": runs,
                "active": any(r["active"] for r in runs),
                "start": min(starts) if starts else None,
                "elapsed": (max(ends) - min(starts)).total_seconds() if starts and ends else None,
                "tokens_in": sum(r["trace"]["tokens"]["input"] for r in runs),
                "tokens_out": sum(r["trace"]["tokens"]["output"] for r in runs),
            }
        )
    return batches


# --- HTML --------------------------------------------------------------------

CSS = """
:root{--bg:#f4f3ef;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e4e2dc;
--accent:#1f6fc7;--track:#d7e5f5;--good:#0ca30c;--warn:#fab219;--crit:#d03b3b;--link:#1f6fc7}
@media (prefers-color-scheme: dark){:root{--bg:#121211;--surface:#1a1a19;--ink:#ffffff;--ink2:#c3c2b7;--muted:#898781;
--line:#2e2e2c;--accent:#5a9be0;--track:#243548;--link:#7fb3ea}}
*{box-sizing:border-box} body{margin:0;font-family:"Segoe UI",system-ui,sans-serif;color:var(--ink);background:var(--bg);font-size:14px}
a{color:var(--link)} .wrap{max-width:1280px;margin:0 auto;padding:20px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-top:14px}
h1{font-size:1.45rem;margin:0 0 4px} h2{font-size:1.05rem;margin:0} h3{font-size:.9rem;margin:14px 0 6px;color:var(--ink2)}
.sub{color:var(--ink2)} .muted{color:var(--muted)} .crumbs{margin-bottom:8px}
table{width:100%;border-collapse:collapse} th,td{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;font-size:.8rem} td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.st{white-space:nowrap} .ic{display:inline-block;width:1.1em;text-align:center;font-weight:700}
.ic.good{color:var(--good)} .ic.warn{color:var(--warn)} .ic.crit{color:var(--crit)} .ic.muted{color:var(--muted)} .ic.accent{color:var(--accent)}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:10px 14px;min-width:130px}
.tile .label{color:var(--ink2);font-size:.8rem} .tile .value{font-size:1.5rem;font-weight:600;font-variant-numeric:tabular-nums}
.meter{display:inline-block;width:120px;height:8px;border-radius:4px;background:var(--track);vertical-align:middle;overflow:hidden}
.meter>span{display:block;height:100%;background:var(--accent);border-radius:4px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:14px}
.card-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.stats{display:flex;gap:14px;flex-wrap:wrap;color:var(--ink2);margin-top:4px;font-variant-numeric:tabular-nums}
.now{margin-top:10px;padding:8px 10px;border-left:3px solid var(--accent);background:var(--bg);border-radius:4px}
ol.check{list-style:none;padding:0;margin:0} ol.check li{display:flex;gap:6px;padding:2px 0}
ol.check li .when{margin-left:auto;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
ol.check li.current{font-weight:600} ol.check li.pending,ol.check li.skipped{color:var(--muted)}
.acts{font-size:.85rem;table-layout:fixed} .acts td{padding:4px 6px} .acts .tool{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.acts td.sum{overflow-wrap:anywhere} .card-acts col.c-time{width:62px} .card-acts col.c-ic{width:22px} .card-acts col.c-tool{width:88px} .card-acts col.c-dur{width:46px}
.page-acts col.c-time{width:70px} .page-acts col.c-since{width:70px} .page-acts col.c-ic{width:24px} .page-acts col.c-tool{width:130px} .page-acts col.c-dur{width:56px}
td.nowrap,.nowrap{white-space:nowrap} .links a{overflow-wrap:anywhere}
.acts tr.note td{color:var(--ink2);font-style:italic} .acts tr.sub td.sum{padding-left:22px}
.links{display:flex;gap:12px;flex-wrap:wrap;margin-top:10px}
.btn{display:inline-block;text-decoration:none;border-radius:8px;background:var(--accent);color:#fff;padding:4px 10px;font-weight:600;font-size:.85rem}
details summary{cursor:pointer;color:var(--ink2)} pre{white-space:pre-wrap;font-family:inherit;margin:6px 0 0}
"""

STATE_ICON = {
    "done": ("✓", "good", "Done"),
    "error": ("✗", "crit", "Error"),
    "running": ("●", "warn", "Running"),
    "starting": ("●", "warn", "Starting"),
    "stalled": ("!", "crit", "Stalled"),
    "queued": ("○", "muted", "Queued"),
}
STEP_ICON = {
    "done": ("✓", "good", "done"),
    "current": ("▶", "accent", "in progress"),
    "pending": ("○", "muted", "not started"),
    "skipped": ("–", "muted", "not detected"),
}
ACTION_ICON = {"ok": ("✓", "good"), "error": ("✗", "crit"), "running": ("●", "warn"), "unknown": ("?", "muted")}


def state_badge(state):
    icon, cls, label = STATE_ICON.get(state, ("?", "muted", state))
    return f"<span class='st'><span class='ic {cls}' aria-hidden='true'>{icon}</span> {esc(label)}</span>"


def meter(done, total):
    pct = int(round(100 * done / total)) if total else 0
    return f"<span class='meter' title='{done} of {total} workflow steps done' role='img' aria-label='{done} of {total} steps'><span style='width:{pct}%'></span></span> <span class='muted'>{done}/{total}</span>"


def page(title, body, refresh):
    head_refresh = f"<meta http-equiv='refresh' content='{REFRESH_SECS}'>" if refresh else ""
    note = f"Auto-refreshes every {REFRESH_SECS}s while runs are active." if refresh else "No active runs; page is static."
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>{head_refresh}<title>{esc(title)}</title>"
        f"<style>{CSS}</style></head><body><div class='wrap'>{body}"
        f"<p class='muted'>Updated {esc(stamp)}. {esc(note)}</p></div></body></html>"
    )


def checklist_html(run):
    items = []
    for m in run["milestones"]:
        icon, cls, label = STEP_ICON[m["state"]]
        when = f"{clock(m['done_at'])} {since(m['done_at'], run['start'])}" if m["done_at"] else ""
        items.append(
            f"<li class='{m['state']}' title='{esc(label)}'><span class='ic {cls}' aria-hidden='true'>{icon}</span>"
            f"<span>{esc(m['label'])}</span><span class='when'>{esc(when)}</span></li>"
        )
    return f"<ol class='check'>{''.join(items)}</ol>"


def now_html(run):
    a = run["current"]
    if run["state"] in ("done", "error"):
        return ""
    if run["state"] == "queued":
        return "<div class='now'><b>Now:</b> <span class='muted'>queued, waiting for a free run slot</span></div>"
    if a is None:
        return "<div class='now'><b>Now:</b> <span class='muted'>waiting for the first action</span></div>"
    ref = datetime.datetime.now().astimezone()
    age = fmt_elapsed((ref - a["t"]).total_seconds()) if a["t"] else "?"
    verb = f"running for {age}" if run["current_pending"] else f"last action {age} ago"
    idle = ""
    if run["state"] == "stalled":
        idle = f" <b>No events for {int(run['idle_minutes'] or 0)} min; the batch process may have stopped.</b>"
    return f"<div class='now'><b>Now:</b> {esc(a['tool'])}: {esc(a['summary'])} <span class='muted'>({esc(verb)})</span>{idle}</div>"


def actions_table(run, actions, compact):
    if compact:
        cols = "<colgroup><col class='c-time'><col class='c-ic'><col class='c-tool'><col><col class='c-dur'></colgroup>"
        head = ""
    else:
        cols = "<colgroup><col class='c-time'><col class='c-since'><col class='c-ic'><col class='c-tool'><col><col class='c-dur'></colgroup>"
        head = "<thead><tr><th>Time</th><th>Since start</th><th></th><th>Tool</th><th>What</th><th>Took</th></tr></thead>"
    body = actions_rows(run, actions, compact) or f"<tr><td colspan='6' class='muted'>No actions yet.</td></tr>"
    return f"<table class='acts {'card-acts' if compact else 'page-acts'}'>{cols}{head}<tbody>{body}</tbody></table>"


def actions_rows(run, actions, compact=False):
    rows = []
    for a in actions:
        icon, cls = ACTION_ICON.get(a["status"], ("?", "muted"))
        dur = ""
        if a["end"] and a["t"] and a["tool"] != "note":
            dur = fmt_elapsed((a["end"] - a["t"]).total_seconds())
        klass = "note" if a["tool"] == "note" else ("sub" if a["sub"] else "")
        tool = "note" if a["tool"] == "note" else a["tool"] + (" (subagent)" if a["sub"] else "")
        since_cell = "" if compact else f"<td class='num muted'>{esc(since(a['t'], run['start']))}</td>"
        rows.append(
            f"<tr class='{klass}'><td class='num' title='{esc(since(a['t'], run['start']))} since start'>{esc(clock(a['t']))}</td>{since_cell}"
            f"<td><span class='ic {cls}' title='{esc(a['status'])}'>{icon}</span></td><td class='tool' title='{esc(tool)}'>{esc(tool)}</td>"
            f"<td class='sum'>{esc(a['summary'])}</td><td class='num muted'>{esc(dur)}</td></tr>"
        )
    return "".join(rows)


def dashboards_html(run):
    if not run["dashboards"]:
        return "<span class='muted'>No dashboards yet.</span>"
    links = [f"<a class='btn' href='{esc(p.as_uri())}'>{esc(label)}</a>" if label == "Master dashboard" else f"<a href='{esc(p.as_uri())}'>{esc(label)}</a>" for label, p in run["dashboards"]]
    return "<div class='links'>" + "".join(links) + "</div>"


ISO_ICON = {
    "clean": ("✓", "good", "Isolated"),
    "leak": ("!", "crit", "Not isolated"),
    "unknown": ("?", "muted", "Isolation unknown"),
}


def final_badge(run):
    """Did the run end with a passing trajectory? Based on the run the agent marked final."""
    f = run.get("final")
    if not f:
        return "<span class='nowrap' title='no scenario run found'><span class='ic muted'>&ndash;</span> No trajectory</span>"
    passed = f["status"] == "PASS"
    icon, cls = ("✓", "good") if passed else ("✗", "crit")
    word = "passing" if passed else f"not passing ({esc(f['status'])})"
    if f["marked"]:
        label = f"Final trajectory {word}"
        title = f"final run {f['scenario']}/runs/{f['run']}"
    else:
        icon, cls = ("?", "warn")
        label = f"No final run marked (latest {esc(f['status'])})"
        title = f"latest run {f['scenario']}/runs/{f['run']}; the agent did not mark a final run"
    return f"<span class='nowrap' title='{esc(title)}'><span class='ic {cls}' aria-hidden='true'>{icon}</span> {label}</span>"


def isolation_badge(run):
    state, problems = run["isolation"]
    icon, cls, label = ISO_ICON[state]
    detail = "; ".join(problems) if problems else (
        "no auto-memory, no MCP servers, no extra directories, no file access outside the worktree"
        if state == "clean" else "run predates isolation checks (no init event recorded)"
    )
    return f"<span class='nowrap' title='{esc(detail)}'><span class='ic {cls}' aria-hidden='true'>{icon}</span> {esc(label)}</span>"


def isolation_section(run):
    state, problems = run["isolation"]
    iso = run["trace"]["isolation"]
    if state == "unknown":
        return f"<h3>Isolation</h3><p class='muted'>{isolation_badge(run)}: this run predates isolation checks.</p>"
    items = "".join(f"<li>{esc(p)}</li>" for p in problems) or "<li>No auto-memory, no MCP servers, no extra directories, no file access outside the worktree.</li>"
    outside = "".join(
        f"<tr><td class='num'>{esc(clock(o['t']))}</td><td class='tool'>{esc(o['tool'])}</td>"
        + {
            "blocked": "<td><span class='ic good' aria-hidden='true'>✓</span> blocked</td>",
            "failed": "<td><span class='ic muted' aria-hidden='true'>✗</span> failed</td>",
            "reached": "<td><span class='ic crit' aria-hidden='true'>!</span> reached</td>",
        }[run_events.outside_outcome(o)]
        + f"<td class='sum'>{esc(o['path'])}</td></tr>"
        for o in iso["outside"]
    )
    table = (
        "<table class='acts page-acts'><colgroup><col class='c-time'><col class='c-tool'><col class='c-tool'><col></colgroup>"
        f"<thead><tr><th>Time</th><th>Tool</th><th>Result</th><th>Path outside the worktree</th></tr></thead><tbody>{outside}</tbody></table>"
    ) if outside else ""
    return f"<h3>Isolation {isolation_badge(run)}</h3><ul>{items}</ul>{table}"


def tokens_text(run):
    t = run["trace"]["tokens"]
    approx = "" if t["final"] else "~"
    return f"in {fmt_tokens(t['input'])} (incl. cache) · out {approx}{fmt_tokens(t['output'])} · context {fmt_tokens(t['context'])}"


def run_card(run):
    done = sum(1 for m in run["milestones"] if m["state"] == "done")
    total = len(run["milestones"])
    elapsed = fmt_elapsed(run["elapsed"]) if run["elapsed"] is not None else "-"
    recent = [a for a in run["trace"]["actions"] if a["tool"] != "note"][-8:]
    file_links = [f"<a href='{esc(run['run_id'])}/run.html'>Full timeline</a>"]
    if run["has_log"]:
        file_links.append(f"<a href='{esc(run['run_id'])}/actions.log'>actions.log</a>")
    file_links.append(f"<a href='{esc(run['run_id'])}/prompt.txt'>prompt</a>")
    if run["has_diff"]:
        file_links.append(f"<a href='{esc(run['run_id'])}/diff.patch'>diff</a>")
    return f"""<section class='panel'>
<div class='card-head'><h2>{esc(run['run_id'])}</h2>{state_badge(run['state'])}</div>
<div class='stats'><span><b>{final_badge(run)}</b></span>{isolation_badge(run)}</div>
<div class='stats'><span>Elapsed {esc(elapsed)}</span><span>Tokens {esc(tokens_text(run))}</span><span>{esc(len(run['trace']['actions']))} events</span></div>
<p class='sub'>{esc(run['prompt'])}</p>
<div>{meter(done, total)}</div>
{now_html(run)}
<h3>Workflow checklist</h3>{checklist_html(run)}
<h3>Recent actions</h3>
{actions_table(run, recent, compact=True)}
<div class='links'>{''.join(file_links)}</div>
<h3>Run dashboards</h3>{dashboards_html(run)}
</section>"""


def write_run_page(run, run_dir, refresh):
    t = run["trace"]
    done = sum(1 for m in run["milestones"] if m["state"] == "done")
    final = f"<section class='panel'><h2>Agent's final summary</h2><pre>{esc(run['final_text'])}</pre></section>" if run["final_text"] else ""
    body = f"""<div class='crumbs'><a href='../../overview.html'>All batches</a> / <a href='../index.html'>{esc(run['batch_id'])}</a> / {esc(run['run_id'])}</div>
<section class='panel'><div class='card-head'><h1>{esc(run['run_id'])}</h1>{state_badge(run['state'])}</div>
<div class='stats'><span>Started {esc(clock(run['start']))}</span><span>Elapsed {esc(fmt_elapsed(run['elapsed']) if run['elapsed'] is not None else '-')}</span>
<span>Tokens {esc(tokens_text(run))}</span><span>Model {esc(t['model'] or '-')}</span></div>
<div class='stats'><span><b>{final_badge(run)}</b></span>{f"<span class='muted'>{esc(run['final']['scenario'])}/runs/{esc(run['final']['run'])}</span>" if run.get('final') else ''}</div>
<p class='sub'>{esc(run['prompt'])}</p>{now_html(run)}
<h3>Workflow checklist {meter(done, len(run['milestones']))}</h3>{checklist_html(run)}
{isolation_section(run)}
<h3>Run dashboards</h3>{dashboards_html(run)}</section>
<section class='panel'><h2>Timeline</h2>
{actions_table(run, t['actions'], compact=False)}</section>
{final}"""
    (run_dir / "run.html").write_text(page(f"{run['batch_id']} {run['run_id']}", body, refresh), encoding="utf-8")


def write_batch_page(batch):
    runs = batch["runs"]
    meta = batch["meta"]
    counts = {s: sum(1 for r in runs if r["state"] == s) for s in STATE_ICON}
    info = " · ".join(
        x for x in [
            f"Model {meta['model']}" if meta.get("model") else "",
            f"Base {meta.get('base_branch')} @ {meta.get('base_commit')}" if meta.get("base_branch") else "",
            f"Started {batch['start'].strftime('%Y-%m-%d %H:%M')}" if batch["start"] else "",
        ] if x
    )
    finals = [r.get("final") for r in runs]
    final_pass = sum(1 for f in finals if f and f["marked"] and f["status"] == "PASS")
    tiles = [
        ("Final trajectories passing", f"{final_pass}/{len(runs)}"),
        ("Runs", str(len(runs))),
        ("Done", str(counts["done"])),
        ("Active", str(counts["running"] + counts["starting"])),
        ("Errors / stalled", str(counts["error"] + counts["stalled"])),
        ("Elapsed", fmt_elapsed(batch["elapsed"]) if batch["elapsed"] is not None else "-"),
        ("Input tokens", fmt_tokens(batch["tokens_in"])),
        ("Output tokens", fmt_tokens(batch["tokens_out"])),
    ]
    tiles_html = "".join(f"<div class='tile'><div class='label'>{esc(l)}</div><div class='value'>{esc(v)}</div></div>" for l, v in tiles)
    body = f"""<div class='crumbs'><a href='../overview.html'>All batches</a> / {esc(batch['id'])}</div>
<section class='panel'><h1>Batch {esc(batch['id'])}</h1><div class='sub'>{esc(info)}</div></section>
<div class='kpis'>{tiles_html}</div>
<div class='cards' style='margin-top:14px'>{''.join(run_card(r) for r in runs)}</div>"""
    (batch["dir"] / "index.html").write_text(page(f"Batch {batch['id']}", body, batch["active"]), encoding="utf-8")
    for r in runs:
        write_run_page(r, batch["dir"] / r["run_id"], r["active"])


def write_overview(results_root, batches):
    rows = []
    for b in batches:
        runs = b["runs"]
        states = "<br>".join(
            f"<span class='nowrap'><span class='ic {STATE_ICON[s][1]}' aria-hidden='true'>{STATE_ICON[s][0]}</span> {n} {esc(STATE_ICON[s][2].lower())}</span>"
            for s in STATE_ICON
            if (n := sum(1 for r in runs if r["state"] == s))
        )
        done_steps = sum(sum(1 for m in r["milestones"] if m["state"] == "done") for r in runs)
        total_steps = sum(len(r["milestones"]) for r in runs)
        prompts = "; ".join(" ".join(r["prompt"].split())[:60] for r in runs)
        prompts_short = prompts if len(prompts) <= 110 else prompts[:109] + "…"
        finals = [r.get("final") for r in runs]
        n_pass = sum(1 for f in finals if f and f["marked"] and f["status"] == "PASS")
        n_fail = sum(1 for f in finals if f and f["marked"] and f["status"] != "PASS")
        n_unmarked = len(runs) - n_pass - n_fail
        final_cell = "<br>".join(x for x in [
            f"<span class='nowrap'><span class='ic good' aria-hidden='true'>✓</span> {n_pass} passing</span>" if n_pass else "",
            f"<span class='nowrap'><span class='ic crit' aria-hidden='true'>✗</span> {n_fail} not passing</span>" if n_fail else "",
            f"<span class='nowrap' title='no run marked final (older batches, or the agent did not mark one)'><span class='ic muted' aria-hidden='true'>?</span> {n_unmarked} not marked</span>" if n_unmarked else "",
        ] if x)
        iso_states = [r["isolation"][0] for r in runs]
        iso_key = "leak" if "leak" in iso_states else ("unknown" if "unknown" in iso_states else "clean")
        leaks = iso_states.count("leak")
        iso_cell = (
            f"<span class='nowrap'><span class='ic {ISO_ICON[iso_key][1]}' aria-hidden='true'>{ISO_ICON[iso_key][0]}</span> "
            f"{esc(f'{leaks} of {len(runs)} not isolated' if iso_key == 'leak' else ISO_ICON[iso_key][2])}</span>"
        )
        rows.append(
            f"<tr><td class='nowrap'><a href='{esc(b['id'])}/index.html'><b>{esc(b['id'])}</b></a></td>"
            f"<td class='num'>{esc(b['start'].strftime('%Y-%m-%d %H:%M') if b['start'] else '-')}</td>"
            f"<td>{states}</td><td>{final_cell}</td><td>{iso_cell}</td><td>{meter(done_steps, total_steps)}</td>"
            f"<td class='num'>{esc(fmt_elapsed(b['elapsed']) if b['elapsed'] is not None else '-')}</td>"
            f"<td class='num'>{esc(fmt_tokens(b['tokens_in']))} / {esc(fmt_tokens(b['tokens_out']))}</td>"
            f"<td class='muted' title='{esc(prompts)}'>{esc(prompts_short)}</td></tr>"
        )
    body = f"""<section class='panel'><h1>RPOD batch tests</h1><div class='sub'>Each batch runs every prompt in its prompts file (rsi/requests/). Open a batch to follow its runs live.</div></section>
<section class='panel'><table><thead><tr><th>Batch</th><th>Started</th><th>Runs</th><th>Final trajectories</th><th>Isolation</th><th>Workflow progress</th><th>Elapsed</th><th>Tokens in (incl. cache) / out</th><th>Prompts</th></tr></thead>
<tbody>{''.join(rows) or "<tr><td colspan='9' class='muted'>No batches yet.</td></tr>"}</tbody></table></section>"""
    out_path = results_root / "overview.html"
    out_path.write_text(page("RPOD batch tests", body, any(b["active"] for b in batches)), encoding="utf-8")
    return out_path


def main():
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    results_root = repo_root / "test-results" / "rpod-batch"
    worktree_base = pathlib.Path(os.environ.get("WORKTREE_BASE") or pathlib.Path.home() / "rpod-wt")
    legacy_worktree_base = repo_root.parent / f"{repo_root.name}.worktrees"
    now = datetime.datetime.now().astimezone()

    results_root.mkdir(parents=True, exist_ok=True)
    # --only <batch>: rebuild that batch's pages alone. With hundreds of batches the full rebuild takes minutes, so the
    # batch script uses this while it runs; overview.html is then rebuilt only by hand (no argument).
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    batches = collect_batches(results_root, worktree_base, legacy_worktree_base, now, only)
    for b in batches:
        write_batch_page(b)
    if only:
        print(f"Wrote the pages of {only}")
        return
    out_path = write_overview(results_root, batches)
    print(f"Wrote overview to {out_path} ({len(batches)} batches, {sum(len(b['runs']) for b in batches)} runs)")


if __name__ == "__main__":
    main()
