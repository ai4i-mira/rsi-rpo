"""Collect per-run facts for a batch into JSON. Usage: collect.py <batch_id> <out.json>
Reads the run logs in test-results/rpod-batch/<batch>/ and each run's agent outputs (harvested copy, else worktree)."""
import ast, json, pathlib, re, subprocess, sys

from _paths import C30, C50, FEAS, PAPER, RAW, REPO, RESULTS, SKILL_CODE, run_tree  # noqa: F401

REPO = REPO
B, out_path = sys.argv[1], pathlib.Path(sys.argv[2])
res_root = RAW / B


def lp(p):
    s = str(p)
    return pathlib.Path(s) if s.startswith("\\\\?\\") else pathlib.Path("\\\\?\\" + str(pathlib.Path(p).resolve()))


def rel_figs(p):
    """Figures folder as a path relative to the repo when it lies inside it (harvested), else absolute."""
    s = str(p)[4:] if str(p).startswith("\\\\?\\") else str(p)
    try:
        return pathlib.Path(s).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return s


def usage(d):
    u = d.get("usage")
    if isinstance(u, str):
        try:
            u = ast.literal_eval(u)
        except Exception:
            u = {}
    return u or {}


runs = []
for rd in sorted(d for d in res_root.iterdir() if d.is_dir()):
    rid = rd.name
    wt = run_tree(B, rid)
    item = {"id": rid, "prompt": (rd / "prompt.txt").read_text(encoding="utf-8").strip()}
    try:
        res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
    except Exception:
        res = {}
    u = usage(res)
    item.update(duration_min=round(res.get("duration_ms", 0) / 60000, 1), turns=res.get("num_turns"),
                input_tokens=(u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)),
                output_tokens=u.get("output_tokens", 0), summary=res.get("result", ""))
    acts = (rd / "actions.log").read_text(encoding="utf-8", errors="replace") if (rd / "actions.log").exists() else ""
    item["used_diagnose"] = "--diagnose" in acts or "diagnose" in acts.lower() and "run_scenario" in acts
    scen_root = wt / "OCP Gen Results/rpod-constraint-integration/scenarios"
    scens = [p for p in scen_root.iterdir() if p.is_dir()] if scen_root.exists() else []
    if not scens:
        runs.append(item); continue
    scen = scens[0]
    item["scenario"] = scen.name
    reports = sorted(lp(scen / "runs").glob("*/*/report.json"), key=lambda p: p.stat().st_mtime)
    item["n_runs"] = len(reports)
    item["run_history"] = []
    for p in reports:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        item["run_history"].append({"run": f"{p.parent.parent.name}/{p.parent.name}", "status": r.get("validation", {}).get("status"),
                                    "solve": r.get("solve_status")})
    try:
        fin = json.loads((scen / "final_run.json").read_text(encoding="utf-8"))
    except Exception:
        fin = {}
    item["final_run"] = fin.get("run")
    fdir = lp(scen / "runs" / fin["run"]) if fin.get("run") else None
    if fdir and (fdir / "report.json").exists():
        r = json.loads((fdir / "report.json").read_text(encoding="utf-8"))
        item.update(status=r.get("validation", {}).get("status"), solve=r.get("solve_status"),
                    iterations=(r.get("solver") or {}).get("iterations"),
                    checks=[{k: c.get(k) for k in ("name", "passed", "value", "limit", "tol", "units", "worst_index")} for c in r.get("checks", [])],
                    params=r.get("parameters", {}), errors=[e.splitlines()[0][:200] for e in r.get("errors", [])])
        figs = sorted(p.name for p in (fdir / "figs").glob("*.png"))
        item["figs_dir"] = rel_figs(fdir / "figs")  # repo-relative when harvested
        item["agent_figs"] = [f for f in figs if not f.startswith("dashboard_")]
        item["dashboard_figs"] = [f for f in figs if f.startswith("dashboard_")]
    readme = scen / "README.md"
    item["readme"] = readme.read_text(encoding="utf-8", errors="replace") if readme.exists() else ""
    if (wt / "MANIFEST.json").exists():  # harvested copy: the manifest lists every changed file
        man = json.loads((wt / "MANIFEST.json").read_text(encoding="utf-8"))
        st = "\n".join(f"{f['status']:>2} {f['path']}" for f in man["files"])
    else:
        st = subprocess.run(["git", "-C", str(wt), "status", "--porcelain"], capture_output=True, text=True).stdout
    item["outside_changes"] = [l for l in st.splitlines() if "OCP Gen Results" not in l]
    runs.append(item)

out_path.write_text(json.dumps({"batch": B, "runs": runs}, indent=1), encoding="utf-8")
print(len(runs), "runs ->", out_path)
