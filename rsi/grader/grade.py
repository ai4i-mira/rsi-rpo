"""Grade batch runs independently of the skill: judge each run's final trajectory with our own measures.

Only the delta-v sequence comes from the run. The trajectory it produces is re-propagated with our dynamics
(the solver runtime's dynamics module, from this checkout, never the agent's copy) from the prompt's start
state, and that propagated trajectory is what gets measured, with the reference measures in
rsi/feasibility/constraint_library.py and the mapping in prompt_constraints.json. Nothing the agent wrote
(its constraints, validation checks or report) decides the result; its own verdict is recorded for comparison.

Counted (all must pass):
  start_state, dynamics   the run's saved states match the propagation of its delta-v from the prompt's start
  end_state               the propagated final state is the goal's end state
  control_limit           every burn within the runtime's per-burn cap (u_max)
  <type>[_i]              each of the prompt's constraints, at the nodes, with the feasibility tolerances; a
                          time between two nodes may be met at either (see "node placement" below)
  not_parked              docking goals: not at the target before the final approach (last two nodes)
Outcomes: pass, fail, no_trajectory, no_prompt_mapping, or needs_review when something unclear decides
the result: a constraint marked "review" in the mapping (the prompt leaves a value open, for example "a period
around the midpoint") that misses our reference reading, a trajectory not on the runtime's problem, or several
scenarios with a final run. A person decides those (see "manual review" below); every other outcome is final.
Reported, not counted:
  scenario_keep_out       the runtime's scenario-wide 5 m keep-out (the prompts do not ask for it)
  dv_mm_s, dv_ratio       total delta-v, and its ratio to our reference solve of the same prompt

A run's trajectory is <run folder>/trajectory.npz of its final run (written by run_scenario.py), or, for runs
made before that file existed, test-results/grading/backfill/<batch>/<run>/trajectory.npz
(backfill_trajectories.py).

Usage:
  python rsi/grader/grade.py <batch> [RUN ...] [--out FILE] [--reviews FILE]
Writes test-results/grading/<batch>/graded.json (each run's outcome, verdict and checks) and review_queue.md
(what a reviewer needs for each pending run). Reviews: rsi/results/reviews/<batch>.json.
"""
import argparse, copy, datetime, itertools, json, math, pathlib, re, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO / "rsi" / "analysis", REPO / "rsi" / "feasibility"):
    sys.path.insert(0, str(_p))
from _paths import FEAS, RAW, RESULTS, SKILL_CODE, run_tree  # noqa: E402
import check_feasibility as F  # noqa: E402  (START, TOL, missed, load_prompts)
import constraint_library as L  # noqa: E402

GRADING = REPO / "test-results" / "grading"
BACKFILL = GRADING / "backfill"
SCENARIOS = pathlib.PurePath("OCP Gen Results", "rpod-constraint-integration", "scenarios")
STATE_TOL_M = 0.01      # start, end and dynamics agreement (ROE are in meters)
TIME_TOL_S = 1e-3       # node times must be the runtime's grid
DOCKED_RADIUS_M = 0.01  # closer than this counts as docked (as the runtime and feasibility checks use)

_problem = None


def problem():
    """The fixed problem every run solves, built from this checkout's runtime: node times, chief orbit, dynamics."""
    global _problem
    if _problem is None:
        sys.path.insert(0, str(SKILL_CODE))
        import runtime_rpod.Optimization.SCP.parameters as param
        from runtime_rpod.Optimization.SCP.optimization_SCVX import NonConvexOCP
        t, oe0 = np.asarray(param.tvec_sec, float), np.asarray(param.oec0, float)
        d = NonConvexOCP.generate_dynamics(oe0, t)
        _problem = {"t": t, "oe0": oe0, "stm": d["stm"], "cim": d["cim"], "psi": d["psi"], "u_max": float(param.u_max)}
    return _problem


def propagate(dv, start):
    """ROE at every node from the start state and the delta-v at each node (same model as the solver)."""
    P = problem()
    s = np.zeros((len(P["t"]), 6))
    s[0] = start
    for k in range(len(s) - 1):
        s[k + 1] = P["stm"][k] @ (s[k] + P["cim"][k] @ dv[k])
    return s


def _check(name, passed, value=None, limit=None, units="", counted=True, detail=""):
    return {"name": name, "passed": bool(passed), "value": None if value is None else float(value),
            "limit": limit, "units": units, "counted": counted, "detail": detail}


# ------------------------------------------------------------------ node placement
# A prompt's times are fractions of the trajectory ("one third of the way", "the last 10%"); node k sits at
# k / (n - 1). When a time falls between two nodes, either node is a fair reading (agents map fractions with
# k / (n - 1) or k / n, round or floor), so the grader does not insist on the library's choice:
#   "at": f            met at either node next to f (the better of the two counts)
#   cone "start": f    the approach may start at either node next to f (its standoff is checked there)
#   window edge f0/f1  the node just inside an edge that lies between nodes is not required
# Edges exactly on a node stay as they are. Each check also keeps the strict (library) margin.

def _edge_in(f, n, upper):
    """Window edge moved one node inward when it lies between nodes (unchanged when it is on a node)."""
    x = float(f) * (n - 1)
    if abs(x - round(x)) < 1e-9:
        return float(f)
    k = math.floor(x) - 1 if upper else math.ceil(x) + 1
    return k / (n - 1)


def _lenient_window(w, n):
    lo, hi = _edge_in(w[0], n, False), _edge_in(w[1], n, True)
    return [lo, hi] if lo <= hi + 1e-12 else list(w)  # keep tiny windows as they are


def _at_options(f, n):
    x = float(f) * (n - 1)
    return sorted({math.floor(x + 1e-9) / (n - 1), math.ceil(x - 1e-9) / (n - 1)})


def lenient_variants(params, n):
    """Every reading of a constraint's params allowed by node placement (windows relaxed, "at" either node)."""
    p = copy.deepcopy(params)
    choices = []  # (container, key, options) for each event time: "at", and a cone's "start"

    def relax(d):
        if "window" in d and d["window"] is not None:
            d["window"] = _lenient_window(d["window"], n)
        if "windows" in d:
            d["windows"] = [_lenient_window(w, n) for w in d["windows"]]
        for key in ("at", "start"):
            if d.get(key) is not None:
                choices.append((d, key, _at_options(d[key], n)))

    relax(p)
    for pt in p.get("points", []):
        relax(pt)
    variants = []
    for combo in itertools.product(*[opts for _, _, opts in choices]):
        for (d, key, _), f in zip(choices, combo):
            d[key] = f
        variants.append(copy.deepcopy(p))
    return variants


def measure(ctype, rtn, dv, n, params):
    """(lenient measure, strict measure) of one constraint: lenient is the best reading under node placement."""
    fn = L.TYPES[ctype][2]
    strict = fn(rtn, dv, n, params)
    # the library's own reading is always a candidate, so node placement never makes a check stricter
    lenient = min([strict] + [fn(rtn, dv, n, v) for v in lenient_variants(params, n)],
                  key=lambda m: m["margin"] if m["margin"] is not None else float("-inf"))
    return lenient, strict


def grade_trajectory(traj, spec):
    """Checks for one trajectory (dict with t_sec, roe, dv_rtn[, oe_chief0]) against one prompt mapping entry."""
    P = problem()
    n = len(P["t"])
    t, roe, dv = (np.asarray(traj[k], float) for k in ("t_sec", "roe", "dv_rtn"))
    if t.shape != (n,) or roe.shape != (n, 6) or dv.shape != (n, 3) or np.abs(t - P["t"]).max() > TIME_TOL_S:
        return {"outcome": "problem_mismatch", "checks": [],
                "detail": f"expected {n} nodes on the runtime's time grid; got t {t.shape}, roe {roe.shape}, dv {dv.shape}"}
    if "oe_chief0" in traj and not np.allclose(np.asarray(traj["oe_chief0"], float), P["oe0"], rtol=1e-9, atol=1e-9):
        return {"outcome": "problem_mismatch", "checks": [], "detail": "chief orbit differs from the runtime's"}

    start, goal = np.asarray(F.START, float), np.asarray(L.GOALS[spec["goal"]], float)
    s = propagate(dv, start)
    rtn = np.einsum("nij,nj->ni", P["psi"], s)
    checks = [
        _check("start_state", np.abs(roe[0] - start).max() <= STATE_TOL_M, np.abs(roe[0] - start).max(), STATE_TOL_M, "m",
               detail="saved initial ROE vs the prompt's start"),
        _check("dynamics", np.abs(roe - s).max() <= STATE_TOL_M, np.abs(roe - s).max(), STATE_TOL_M, "m",
               detail="saved ROE vs propagating the saved delta-v from the start (largest difference over the nodes)"),
        _check("end_state", np.abs(s[-1] - goal).max() <= STATE_TOL_M, np.abs(s[-1] - goal).max(), STATE_TOL_M, "m",
               detail=f"propagated final ROE vs the '{spec['goal']}' end state"),
        _check("control_limit", np.linalg.norm(dv, axis=1).max() <= P["u_max"], np.linalg.norm(dv, axis=1).max(), P["u_max"], "m/s",
               detail="largest single burn vs the runtime's per-burn cap"),
    ]
    counts = {}
    for c in spec["constraints"]:
        counts[c["type"]] = counts.get(c["type"], 0) + 1
    seen = {}
    for c in spec["constraints"]:
        m, strict = measure(c["type"], rtn, dv, n, c["params"])
        seen[c["type"]] = seen.get(c["type"], 0) + 1
        name = c["type"] + (f"_{seen[c['type']]}" if counts[c["type"]] > 1 else "")
        chk = _check(name, not F.missed(m), m["margin"], F.TOL.get(m["units"], 0.01), m["units"],
                     detail=f"{L.TYPES[c['type']][0]}: signed margin at the worst node {m['worst_step']} "
                            f"(<= 0 met, > 0 by how much it is missed)")
        chk |= {"worst_step": m["worst_step"], "strict_value": strict["margin"], "strict_passed": not F.missed(strict),
                "strict_worst_step": strict["worst_step"]}
        if c.get("review") and not chk["passed"]:  # the prompt leaves this open: a person decides
            chk |= {"needs_review": True, "review_note": c["review"]}
        checks.append(chk)
    if spec["goal"] == "dock":
        early = np.flatnonzero(np.linalg.norm(rtn[:n - 2, :3], axis=1) < DOCKED_RADIUS_M)
        checks.append(_check("not_parked", early.size == 0, early.size, 0, "nodes",
                             detail="nodes before the final approach already at the target"
                                    + (f" (from step {int(early[0])})" if early.size else "")))
    koz = L.measure_scenario_koz(rtn, dv, n)
    checks.append(_check("scenario_keep_out", not F.missed(koz), koz["margin"], F.TOL["m"], "m", counted=False,
                         detail="runtime's scenario-wide keep-out (5 m until 80%); reported only"))
    failed = [c for c in checks if c["counted"] and not c["passed"]]
    outcome = ("fail" if any(not c.get("needs_review") for c in failed)
               else "needs_review" if failed else "pass")
    return {"outcome": outcome, "checks": checks, "dv_mm_s": round(float(np.linalg.norm(dv, axis=1).sum()) * 1e3, 4)}


# ------------------------------------------------------------------ finding a run's final trajectory
def final_run(tree):
    """(scenario folder, final_run.json data, number of scenarios with a final run) or (None, None, 0)."""
    finals = []
    for f in sorted(pathlib.Path(tree).glob(f"{SCENARIOS.as_posix()}/*/final_run.json")):
        try:
            finals.append((f.parent, json.loads(f.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError):
            continue
    if not finals:
        return None, None, 0
    scen, data = max(finals, key=lambda x: str(x[1].get("marked_at", "")))
    return scen, data, len(finals)


def load_trajectory(batch, run):
    """(trajectory dict or None, info dict) for one batch run's final run."""
    tree = run_tree(batch, run)
    scen, final, n_finals = final_run(tree)
    info = {"scenario": scen.name if scen else None, "final_run": final.get("run") if final else None,
            "scenarios_with_final_run": n_finals}
    if final is None:
        return None, info | {"source": None, "detail": "no final run marked"}
    run_dir = scen / "runs" / final["run"]
    info["run_dir"] = str(run_dir).removeprefix("\\\\?\\")
    info["agent_validation"], info["agent_solve"] = final.get("validation"), final.get("solve")
    for source, path in (("run", run_dir / "trajectory.npz"), ("backfill", BACKFILL / batch / run / "trajectory.npz")):
        if path.exists():
            with np.load(path) as z:
                return {k: z[k] for k in z.files}, info | {"source": source}
    return None, info | {"source": None, "detail": "final run has no trajectory.npz (and no backfill)"}


def prompt_id(run):
    # Keep a version suffix: P08v2 is its own prompt, not P08; so is a training variant P08-v05 (rsi/request_variants).
    m = re.search(r"P\d+(?:v\d+)?(?:-v\d+)?", run)
    return m.group(0) if m else run


def reference_dv(pid):
    try:
        return json.loads((RESULTS / "feasibility" / f"{pid}.json").read_text(encoding="utf-8"))["full"].get("dv_mm_s")
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def grade_run(batch, run, specs):
    """Automatic grade of one run: outcome pass / fail / needs_review / no_trajectory / no_prompt_mapping."""
    pid = prompt_id(run)
    rec = {"batch": batch, "run": run, "prompt": pid, "review_reasons": []}
    if pid not in specs:
        return rec | {"outcome": "no_prompt_mapping", "checks": []}
    traj, info = load_trajectory(batch, run)
    rec |= info
    if traj is None:
        return rec | {"outcome": "no_trajectory", "checks": []}
    rec |= grade_trajectory(traj, specs[pid])
    ref = reference_dv(pid)
    rec["dv_reference_mm_s"] = ref
    rec["dv_ratio"] = round(rec["dv_mm_s"] / ref, 4) if ref and rec.get("dv_mm_s") is not None else None

    reasons = rec["review_reasons"]
    reasons += [f"{c['name']} missed by {c['value']:.4g} {c['units']}, but the prompt leaves it open: {c['review_note']}"
                for c in rec["checks"] if c.get("needs_review")]
    if rec["outcome"] == "problem_mismatch":
        reasons.append("trajectory is not on the runtime's problem: " + rec.get("detail", ""))
    if rec.get("scenarios_with_final_run", 0) > 1 and rec["outcome"] != "fail":
        reasons.append(f"{rec['scenarios_with_final_run']} scenarios have a final run; graded the latest marked "
                       f"({rec['scenario']}). Check it is the one the agent put forward.")
    if reasons and rec["outcome"] in ("pass", "problem_mismatch"):
        rec["outcome"] = "needs_review"
    return rec


# ------------------------------------------------------------------ manual review
# Runs whose outcome is needs_review get their verdict from a person, recorded in
# rsi/results/reviews/<batch>.json:
#   {"batch": "<batch>", "reviews": {"<run>": {"verdict": "pass" | "fail", "reviewer": "...", "date": "YYYY-MM-DD",
#                                              "note": "why"}}}
# A review counts only while the run still needs one; the automatic outcome is never overridden otherwise.
REVIEWS = RESULTS / "reviews"
AUTO_VERDICT = {"pass": "pass", "fail": "fail", "no_trajectory": "fail"}


def apply_reviews(rows, reviews):
    for r in rows:
        rev = reviews.get(r["run"])
        if r["outcome"] == "needs_review":
            ok = isinstance(rev, dict) and rev.get("verdict") in ("pass", "fail")
            r["verdict"], r["review"] = (rev["verdict"], rev) if ok else ("pending", None)
        else:
            r["verdict"] = AUTO_VERDICT.get(r["outcome"])
            if rev:
                r["review_ignored"] = f"automatic outcome is {r['outcome']}; the review applies only to needs_review"
    return rows


def write_queue(batch, rows, specs, path):
    """review_queue.md: what a reviewer needs for every run still pending, with the entry to add."""
    pending = [r for r in rows if r["verdict"] == "pending"]
    lines = [f"# Runs to review ({len(pending)})", "",
             f"Record each decision in `{(REVIEWS / f'{batch}.json').relative_to(REPO).as_posix()}`, "
             "then grade again.", ""]
    for r in pending:
        spec = specs.get(r["prompt"], {})
        lines += [f"## {r['run']}", "", f"> {spec.get('prompt', '')}", "", "Why it needs review:"]
        lines += [f"- {x}" for x in r["review_reasons"]]
        lines += ["", "Constraint checks (lenient margin; strict margin):"]
        for c in r["checks"]:
            if c["counted"] and "strict_value" in c:
                lines.append(f"- {c['name']}: {'met' if c['passed'] else 'missed'}, {c['value']:.4g} {c['units']} at node "
                             f"{c['worst_step']}; strict {c['strict_value']:.4g} at node {c['strict_worst_step']}")
        if r.get("run_dir"):
            params = pathlib.Path(r["run_dir"]) / "case_params.json"
            try:
                p = json.loads(pathlib.Path("\\\\?\\" + str(params) if sys.platform == "win32" else params).read_text(encoding="utf-8-sig"))
                lines += ["", "Agent's parameters: `" + json.dumps({k: v for k, v in p.items() if k != "requirement"}) + "`"]
            except (OSError, json.JSONDecodeError):
                pass
            lines += ["", f"Run folder (figures in `figs/`): `{r['run_dir']}`"]
        lines += ["", "Entry:", "```json", f'"{r["run"]}": {{"verdict": "pass", "reviewer": "", "date": "", "note": ""}}', "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(pending)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("batch")
    ap.add_argument("runs", nargs="*", help="run ids (default: every run in the batch)")
    ap.add_argument("--out", help="output JSON (default test-results/grading/<batch>/graded.json)")
    ap.add_argument("--reviews", help="manual review file (default rsi/results/reviews/<batch>.json, if it exists)")
    a = ap.parse_args()
    runs = a.runs or sorted(d.name for d in (RAW / a.batch).iterdir() if d.is_dir())
    specs = F.load_prompts()
    rev_path = pathlib.Path(a.reviews) if a.reviews else REVIEWS / f"{a.batch}.json"
    reviews = json.loads(rev_path.read_text(encoding="utf-8")).get("reviews", {}) if rev_path.exists() else {}
    rows = apply_reviews([grade_run(a.batch, r, specs) for r in runs], reviews)

    out = pathlib.Path(a.out) if a.out else GRADING / a.batch / "graded.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"batch": a.batch, "graded_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                               "mapping": str(FEAS / "prompt_constraints.json"),
                               "reviews": str(rev_path) if rev_path.exists() else None, "runs": rows}, indent=1), encoding="utf-8")
    queue = out.parent / "review_queue.md"
    n_pending = write_queue(a.batch, rows, specs, queue)

    print(f"{'run':10} {'outcome':13} {'verdict':8} {'agent':6} {'source':9} {'dv':>9} {'ratio':>6}  failing (counted)")
    for r in rows:
        failing = [c["name"] + ("?" if c.get("needs_review") else "") for c in r["checks"] if c["counted"] and not c["passed"]]
        dv = "-" if r.get("dv_mm_s") is None else f"{r['dv_mm_s']:.2f}"
        ratio = "-" if r.get("dv_ratio") is None else f"{r['dv_ratio']:.3f}"
        print(f"{r['run']:10} {r['outcome']:13} {str(r['verdict'] or '-'):8} {str(r.get('agent_validation') or '-'):6} "
              f"{str(r.get('source') or '-'):9} {dv:>9} {ratio:>6}  {', '.join(failing) or '-'}")
    tally = {}
    for r in rows:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    print("\nverdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items(), key=lambda x: str(x[0]))) + f"   ({out})")
    if n_pending:
        print(f"{n_pending} run(s) need a manual review: {queue}")
    for r in rows:
        if r.get("review_ignored"):
            print(f"note: review for {r['run']} not used ({r['review_ignored']})")


if __name__ == "__main__":
    main()
