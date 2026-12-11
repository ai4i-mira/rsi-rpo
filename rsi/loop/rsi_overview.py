"""One page for every self-improvement experiment: test-results/self_improvement/index.html.

  python rsi/loop/rsi_overview.py [--publish]

--publish also writes rsi/results/historical/rsi_experiments.html, for git: the same page, without the links to the local runs.
The loop and run_experiment.py call refresh(), which writes both, after every step.

Reads each arm's train.json and step.json, and the judge's graded.json of each batch. Arms named <skill>-s<seed> are
grouped by skill, with the mean of the test scores when they exist. train() also rebuilds the page at the end of a run.
"""
import html, json, pathlib, re, statistics, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import report as R  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "test-results" / "self_improvement"
GRADING = REPO / "test-results" / "grading"
BATCHES = "../rpod-batch"
LOCAL_LINKS = True
STYLE = """
:root { --bg:#f7f7f4; --panel:#fff; --ink:#20211f; --soft:#62645f; --line:#d6d7d0; --pass:#1e6b38; --pass-bg:#e3f1e6;
  --fail:#a2341b; --fail-bg:#fae2dc; --wait:#7a5500; --wait-bg:#fbf0d3; --win:#1d4a86; --win-bg:#dfe9f8; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#171816; --panel:#22231f; --ink:#ecece6;
  --soft:#a8aaa2; --line:#41433d; --pass:#a8e0b5; --pass-bg:#1f3a26; --fail:#f4b5a2; --fail-bg:#47241b; --wait:#f0d58c;
  --wait-bg:#3d3115; --win:#aecbf5; --win-bg:#1d2f4a; } }
:root[data-theme="dark"] { --bg:#171816; --panel:#22231f; --ink:#ecece6; --soft:#a8aaa2; --line:#41433d; --pass:#a8e0b5;
  --pass-bg:#1f3a26; --fail:#f4b5a2; --fail-bg:#47241b; --wait:#f0d58c; --wait-bg:#3d3115; --win:#aecbf5; --win-bg:#1d2f4a; }
* { box-sizing:border-box } body { margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif }
main { max-width:1000px; margin:0 auto; padding:32px 24px 56px } h1 { font-size:1.8rem; margin:0 0 6px }
h3 { font-size:.95rem; margin:14px 0 6px } p { margin:0 0 8px } .soft { color:var(--soft); font-size:.9rem }
a { color:var(--win) }
code { font:.85em ui-monospace,Consolas,monospace; overflow-wrap:anywhere }
details { background:var(--panel); border:1px solid var(--line); border-radius:10px; margin-top:10px; min-width:0 }
details details { background:var(--bg) } summary { cursor:pointer; padding:11px 14px; font-weight:650 }
summary .soft { font-weight:400; margin-left:8px } .inside { padding:0 14px 14px; min-width:0 }
.scroll { overflow-x:auto } table { border-collapse:collapse; width:100%; font-size:.9rem }
th,td { border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top } th { color:var(--soft); font-size:.78rem }
.v { display:inline-block; padding:0 8px; border-radius:5px; font-weight:600; font-size:.82rem; white-space:nowrap }
.pass { background:var(--pass-bg); color:var(--pass) } .fail { background:var(--fail-bg); color:var(--fail) }
.pending { background:var(--wait-bg); color:var(--wait) } .winner { background:var(--win-bg); color:var(--win) }
.agent { display:block; color:var(--soft); font-size:.74rem } .off { color:var(--fail); font-weight:700 }
.rule { border-left:3px solid var(--line); padding:4px 0 4px 10px; margin:8px 0; font-size:.92rem } .rule.won { border-color:var(--win) }
@media (max-width:680px) { main { padding:24px 16px 40px } h1 { font-size:1.5rem } .inside { padding:0 8px 10px } }
"""


def esc(x):
    return html.escape(str(x))


def graded(batch):
    """prompt id -> row of this batch's graded.json, or {} if it is not there."""
    path = GRADING / batch / "graded.json"
    if not path.exists():
        return {}
    return {r["prompt"]: r for r in json.loads(path.read_text(encoding="utf-8"))["runs"]}


def cell(verdict, row=None):
    """The judge's verdict, with the agent's own under it when known, marked when the two disagree."""
    verdict = verdict or "-"
    agent = (row or {}).get("agent_validation")
    note = ""
    if agent:
        off = (agent == "PASS") != (verdict == "pass")
        note = f"<span class='agent{' off' if off else ''}'>agent {esc(agent)}{' !' if off else ''}</span>"
    elif row is not None:
        note = "<span class='agent'>agent: none</span>"
    return f"<span class='v {esc(verdict)}'>{esc(verdict)}</span>{note}"


def batch_section(tag, s):
    """1. The current skill on this step's batch: what the improver learns from."""
    rows = graded(f"{tag}-batch")
    ids = s.get("batch_prompts", [])
    out = [f"<h3>1. Batch: the current skill on {len(ids)} prompts. The improver learns from these</h3>"]
    if not rows:
        return "".join(out) + f"<p class='soft'>Failed: {esc(', '.join(s.get('failed', [])) or 'none')}. Verdicts of an earlier batch, given with --graded.</p>"
    others = [r for r in rows.values() if r["verdict"] != "pass"]
    out.append("<div class='scroll'><table><tr><th>Prompt</th><th>Judge and agent</th><th>What was missed</th></tr>")
    for r in sorted(others, key=lambda x: (x["verdict"] != "fail", x["prompt"])):
        missed = "; ".join(R.failed_checks(r)) or "-"
        out.append(f"<tr><td>{esc(r['prompt'])}</td><td>{cell(r['verdict'], r)}</td><td>{esc(missed)}</td></tr>")
    out.append("</table></div>")
    passed = sorted(r["prompt"] for r in rows.values() if r["verdict"] == "pass")
    out.append(f"<p class='soft' style='margin-top:8px'>{len(passed)} passed: {esc(', '.join(passed))}.</p>")
    return "".join(out)


def step_section(arm, s, source):
    n, tag = s["step"], f"si-{arm}-{s['step']}"
    results = {"current": s.get("probe_baseline", {}), **s.get("probe_results", {})}
    rows = {name: graded(f"{tag}-{name}") for name in results}
    won = s.get("winner")
    if s.get("skipped"):
        what = f"skipped: {s['skipped']}"
    else:
        what = f"{len(s.get('failed', []))} failed in the batch · " + (f"{won} wins" if won else "no winner")
    out = [f"<details><summary>Step {n}<span class='soft'>{esc(what)}</span></summary><div class='inside'>", batch_section(tag, s)]
    out.append("<h3>2. Candidates: rules proposed from those failures</h3>")
    if not s.get("edits"):
        out.append("<p class='soft'>None.</p>")
    for i, e in enumerate(s.get("edits", []), 1):
        name, edit = f"cand-{i}", e["edit"]
        state = "rejected by the audit" if e.get("rejected") else "wins" if name == won else "not chosen"
        out.append(f"<div class='rule{' won' if name == won else ''}'><b>{name}</b> <span class='soft'>{state}</span><br>{esc(edit.get('rule') or edit.get('mechanism', ''))}</div>")
    if results.get("current") or s.get("probe_results"):
        names = list(results)
        before = s.get("previous", {})
        n_fail = sum(v == "fail" for v in before.values())
        out.append(f"<h3>3. Probe: {len(s.get('probe', []))} other prompts, {n_fail} of them failing before</h3>")
        out.append(f"<p class='soft'><b>Before</b> comes from {esc(source)}. <b>current</b> is the same skill, run again. Each column shows the judge's verdict, with the agent's under it.</p>")
        out.append("<div class='scroll'><table><tr><th>Prompt</th><th>Before</th>")
        out += [f"<th>{esc(x)}</th>" for x in names]
        out.append("</tr>")
        for q in sorted(s.get("probe", []), key=lambda x: (before.get(x) != "fail", x)):
            out.append(f"<tr><td>{esc(q)}</td><td>{cell(before.get(q))}</td>")
            out += [f"<td>{cell(results[x].get(q), rows[x].get(q) if rows[x] else None)}</td>" for x in names]
            out.append("</tr>")
        out.append("</table></div>")
    if s.get("gate"):
        out.append("<h3>4. Gate: (F − F0) − (R − R0) &gt; 0 and R ≤ R0</h3><p class='soft'>F: failing before, passing now. R: passing before, failing now. F0 and R0: the same for current.</p><div class='scroll'><table><tr><th>Candidate</th><th>F</th><th>R</th><th>F0</th><th>R0</th><th>Score</th><th>Accepted</th></tr>")
        for g in s["gate"]:
            out.append(f"<tr><td>{esc(g['candidate'])}</td><td>{g['F']}</td><td>{g['R']}</td><td>{g['F0']}</td><td>{g['R0']}</td><td>{g['score']}</td><td>{'yes' if g['accepted'] else 'no'}</td></tr>")
        out.append("</table></div>")
    batches = ["batch", *results]
    links = [f"<a href='{BATCHES}/{tag}-{b}/index.html'>{esc(b)}</a>" for b in batches if LOCAL_LINKS and (OUT.parent / "rpod-batch" / f"{tag}-{b}").exists()]
    if links:
        out.append(f"<p class='soft' style='margin-top:10px'>Run details: {' · '.join(links)}</p>")
    if s.get("skill_chars"):
        out.append(f"<p class='soft'>Skill after this step: {s['skill_chars']} characters, {s.get('learned_rules', 0)} learned rules.</p>")
    out.append("</div></details>")
    return "".join(out)


def probe_source(train, i):
    """Where the Before column of step i (from 0) comes from."""
    if not train:
        return "the prompts chosen by hand, with their earlier verdicts"
    steps = train["steps"]
    if i >= len(steps):
        return "earlier verdicts"
    earlier = [x["step"] for x in steps[:i] if x["epoch"] == steps[i]["epoch"]]
    if earlier:
        return "the batch of step " + ", ".join(map(str, earlier))
    if steps[i]["epoch"] == 0:
        return "the verdicts of the starting skill, before this run"
    return f"the previous epoch ({steps[i]['epoch'] - 1})"


def full_config(folder):
    """full_runs.json: a list of whole-set runs [{"label": ..., "graded": path from the repository}, ...], or
    {"skill_file": path, "score": text for the summary line, "groups": [{"title": ..., "note": ..., "runs": [...]}, ...]}."""
    path = folder / "full_runs.json"
    if not path.exists():
        return {}
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(cfg, list):
        cfg = {"groups": [{"title": "Whole set: the same prompts it learned from, one run per prompt",
                           "note": "Not a test score: verdicts flip between reruns of the same skill, so a difference of a few prompts can be noise.",
                           "runs": cfg}]}
    return cfg


def group_section(group):
    runs = group["runs"]
    for r in runs:
        rows = json.loads((REPO / r["graded"]).read_text(encoding="utf-8"))["runs"]
        r["rows"] = {x["prompt"]: x for x in rows}
    out = [f"<h3>{esc(group['title'])}</h3><div class='scroll'><table><tr><th>Skill</th><th>Pass</th><th>Fail</th><th>To review</th></tr>"]
    for r in runs:
        v = [x["verdict"] for x in r["rows"].values()]
        out.append(f"<tr><td>{esc(r['label'])}</td><td>{v.count('pass')}</td><td>{v.count('fail')}</td><td>{v.count('pending')}</td></tr>")
    out.append("</table></div>")
    ids = sorted({q for r in runs for q in r["rows"]})
    changed = [q for q in ids if len({r["rows"].get(q, {}).get("verdict") for r in runs}) > 1 or runs[-1]["rows"].get(q, {}).get("verdict") != "pass"]
    if changed:
        out.append(f"<details><summary>Prompts that changed or do not pass<span class='soft'>{len(changed)}</span></summary><div class='scroll'><table><tr><th>Prompt</th>")
        out += [f"<th>{esc(r['label'])}</th>" for r in runs]
        out.append("</tr>")
        for q in changed:
            out.append(f"<tr><td>{esc(q)}</td>")
            out += [f"<td>{cell(r['rows'].get(q, {}).get('verdict'), r['rows'].get(q))}</td>" for r in runs]
            out.append("</tr>")
        out.append("</table></div></details>")
    if group.get("note"):
        out.append(f"<p class='soft' style='margin-top:8px'>{esc(group['note'])}</p>")
    return "".join(out)


def test_line(cfg):
    """'test 13 -> 21 of 25' from a group titled Test in full_runs.json, or None."""
    for g in cfg.get("groups", []):
        if g["title"].lower() == "test" or g["title"].lower().startswith("test:"):
            counts = []
            for r in g["runs"]:
                v = [x["verdict"] for x in json.loads((REPO / r["graded"]).read_text(encoding="utf-8"))["runs"]]
                counts.append((v.count("pass"), len(v)))
            name = g["title"].split(":", 1)[1].strip() + " " if ":" in g["title"] else ""
            return f"test {name}" + " -> ".join(str(c[0]) for c in counts) + f" of {counts[-1][1]}"
    return None


def full_section(folder):
    return "".join(group_section(g) for g in full_config(folder).get("groups", []))


def arm_info(folder):
    steps = []
    for path in sorted(folder.glob("step-*/step.json"), key=lambda q: int(q.parent.name.split("-")[1])):
        steps.append(json.loads(path.read_text(encoding="utf-8")))
    train = folder / "train.json"
    return {"name": folder.name, "full": full_section(folder), "skill_file": full_config(folder).get("skill_file"), "steps": steps, "train": json.loads(train.read_text(encoding="utf-8")) if train.exists() else None}


def counts_of(path):
    v = [x["verdict"] for x in json.loads((REPO / path).read_text(encoding="utf-8"))["runs"]]
    return v.count("pass"), len(v)


def place(a):
    """(model, skill, experiment, seed) from the results path of the final skill, or from the arm's name."""
    parts = pathlib.PurePosixPath(a.get("skill_file") or "").parts
    if len(parts) > 6 and parts[3] == "self_improvement":
        return parts[2], parts[4], parts[5], parts[6].replace("seed-", "")
    return "", a["name"], "", str(a.get("seed", ""))


def summary_row(a, cfg):
    model, skill, exp, seed = place(a)
    groups = cfg.get("groups", [])
    val = next((g for g in groups if g["title"].lower().startswith("validation")), None)
    val_text = "-"
    if val:
        c = [counts_of(r["graded"]) for r in val["runs"]]
        val_text = f"{c[0][0]} → {max(x[0] for x in c)} of {c[0][1]}"
    tests = []
    for g in groups:
        if g["title"].lower().startswith("test:"):
            runs = [r for r in g["runs"] if "rerun" not in r["label"]]
            c = [counts_of(r["graded"]) for r in runs]
            tests.append(f"{g['title'].split(':', 1)[1].strip()} {' → '.join(str(x[0]) for x in c)} of {c[-1][1]}")
    test_text = cfg.get("score") or "; ".join(tests) or "-"
    kept = sum(1 for s in a["steps"] if s.get("winner"))
    return (f"<tr><td>{esc(model)}</td><td>{esc(skill)}</td><td><a href='#{esc(a['name'])}'>{esc(exp or a['name'])}</a></td><td>{esc(seed)}</td>"
            f"<td>{len(a['steps'])}</td><td>{kept}</td><td>{esc(val_text)}</td><td>{esc(test_text)}</td></tr>")


def steps_table(a):
    out = ["<div class='scroll'><table><tr><th>Step</th><th>Batch failures</th><th>Gate score of each candidate</th><th>Accepted</th></tr>"]
    for s in a["steps"]:
        gate = ", ".join(f"{g['candidate']} {g['score']:+d}" for g in s.get("gate") or []) or (esc(s.get("skipped")) if s.get("skipped") else "-")
        out.append(f"<tr><td>{s['step']}</td><td>{len(s.get('failed', []))}</td><td>{gate}</td><td>{esc(s.get('winner') or 'none')}</td></tr>")
    return "".join(out) + "</table></div>"


def build(root=OUT):
    arms = [arm_info(d) for d in sorted(pathlib.Path(root).iterdir()) if d.is_dir() and list(d.glob("step-*/step.json"))]
    for a in arms:
        m = re.fullmatch(r"(.+)-s(\d+)", a["name"])
        a["seed"] = int(m[2]) if m else None
    arms.sort(key=lambda a: place(a))
    body = ["<h1>Self-improvement experiments</h1>",
            "<p class='soft'>One row per experiment and seed. Validation: passes with the starting skill → with the version chosen on it. "
            "Tests: passes with the starting skill → after training. Folders are in rsi/results/&lt;model&gt;/self_improvement/&lt;skill&gt;/&lt;experiment&gt;/; "
            "datasets are described in rsi/requests/README.md.</p>",
            "<div class='scroll'><table><tr><th>Model</th><th>Starting skill</th><th>Experiment</th><th>Seed</th><th>Steps</th><th>Rules accepted</th><th>Validation</th><th>Tests</th></tr>"]
    body += [summary_row(a, full_config(pathlib.Path(root) / a["name"])) for a in arms]
    body.append("</table></div><h2 style='margin-top:28px'>Details</h2><p class='soft'>Click a line to open it. The judge's verdict decides; the agent's own is shown under it, marked ! when the two disagree.</p>")
    for a in arms:
        model, skill, exp, seed = place(a)
        body.append(f"<details id='{esc(a['name'])}'><summary>{esc(skill)} / {esc(exp or a['name'])}<span class='soft'>{esc(model)} · seed {esc(seed)}</span></summary><div class='inside'>")
        if a.get("skill_file"):
            body.append(f"<p class='soft'>Final skill: <code>{esc(a['skill_file'])}</code>.</p>")
        body.append(a["full"])
        body.append("<h3>Steps</h3>" + steps_table(a))
        body.append("<details><summary>Every step in detail<span class='soft'>batch, candidates, probe, gate</span></summary><div class='inside'>")
        body += [step_section(a["name"], s, probe_source(a["train"], i)) for i, s in enumerate(a["steps"])]
        body.append("</div></details></div></details>")
    page = f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>RSI Experiments</title><style>{STYLE}</style></head><body><main>{''.join(body)}</main></body></html>"
    (pathlib.Path(root) / "index.html").write_text(page, encoding="utf-8")
    return pathlib.Path(root) / "index.html"


def publish():
    """Write rsi/results/historical/rsi_experiments.html: the same page, without the links to local runs."""
    global LOCAL_LINKS
    LOCAL_LINKS = False
    try:
        page = build().read_text(encoding="utf-8")
    finally:
        LOCAL_LINKS = True
    target = REPO / "test-results" / "rsi_experiments.html"
    page = page.replace('<main>', '<main><p data-results-history="true">Training/history overview. '
                        'For current split_v2 comparisons, open <a href="../explorer.html">the results explorer</a>. '
                        'This overview is not the current evaluation snapshot.</p>', 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    build()
    return target


def refresh():
    """Rebuild the local page and the published one. The loop calls this after every step."""
    build()
    return publish()


if __name__ == "__main__":
    print(build())
    if "--publish" in sys.argv:
        print(publish())
