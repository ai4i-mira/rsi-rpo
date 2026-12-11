"""Feasibility and binding checks for the campaign prompts, using our reference constraints.

Solves each prompt with the solver runtime directly and the constraints in constraint_library.py
(written by us; the skill, its agents and its runner are not involved). The runtime also applies
the scenario-wide keep-out (5 m until 80%) to every solve, as it will for the agents.

Per prompt:
  baseline   : no prompt constraints (only the scenario-wide keep-out), one solve per goal, cached
  full       : all of the prompt's constraints          -> feasible?
  leave-out  : each constraint removed (multi only)     -> is each constraint needed?
Per constraint: binds (violated in the baseline), met (satisfied in the full solve), needed.
Constraints are judged at the nodes only.

Usage:
  python check_feasibility.py [IDS ...] [--jobs 3] [--out DIR]   run (all prompts by default)
  python check_feasibility.py --summary [--out DIR]               table of saved results
"""
import argparse, concurrent.futures, contextlib, io, json, pathlib, subprocess, sys, time, traceback

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
CODE = REPO / ".claude" / "skills" / "rpod-constraint-integration" / "code"
MAPPING = HERE / "prompt_constraints.json"
DEFAULT_OUT = REPO / "rsi" / "results" / "feasibility"
START = [0.0, -100.0, 0.0, 0.0, 0.0, 0.0]
TOL = {"m": 0.01, "mm/s": 0.01, "burns": 0.5, "deg": 0.05, "nodes": 0.5}  # at nodes; a margin above this counts as missed


def load_prompts():
    path = pathlib.Path(__import__("os").environ.get("FEAS_MAPPING", MAPPING))
    return {p["id"]: p for p in json.loads(path.read_text(encoding="utf-8"))["prompts"]}


# ------------------------------------------------------------------ one solve
def solve(specs, goal):
    """Solve with the given constraint specs. Returns (record, rtn, a); rtn/a are None without a trajectory."""
    sys.path.insert(0, str(CODE))
    sys.path.insert(0, str(HERE))
    import matplotlib; matplotlib.use("Agg")
    import numpy as np
    import constraint_library as L
    import runtime_rpod.Optimization.SCP.run_generated_scp_code as rg
    from runtime_rpod.Optimization.SCP.run_scp import Test_RPOD
    from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

    params = {"initial_state_roe": START, "default_final_state_roe": L.GOALS[goal]}

    def cands(self, p, _specs=tuple(json.dumps(s) for s in specs)):
        out = []
        for s in map(json.loads, _specs):
            out += L.TYPES[s["type"]][1](self, s["params"])
        return out

    cls = type("FeasibilityCheck", (ScenarioSCP,), {"constraint_candidates": cands})
    cls.case_params = params
    test = Test_RPOD(scvx_class=cls)
    rg._apply_case_state_overrides(test, params)
    t0 = time.time()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        test.setup_ocp(); test.get_warm_start(); test.solve_problem()
    sol = test.sol[0] if isinstance(test.sol, tuple) else test.sol
    sub = test.ocp.SCVX_sub_problem
    rec = {"status": sol.get("status"), "seconds": round(time.time() - t0, 1),
           "iterations": sum(1 for line in log.getvalue().splitlines() if line.strip()[:1].isdigit() and "||" in line),
           "runtime_scenario_koz": getattr(sub, "scenario_koz", None)}
    if sol.get("s_opt") is None:
        return rec, None, None
    s, a = np.asarray(sol["s_opt"], float), np.asarray(sol["a_opt"], float)
    rtn = np.einsum("nij,nj->ni", np.asarray(test.ocp.psi, float), s)
    rec["dv_mm_s"] = round(float(np.linalg.norm(a, axis=1).sum()) * 1e3, 4)
    return rec, rtn, a


def evaluate(rtn, a, specs, goal):
    """Measures of each spec and the scenario-wide keep-out on a trajectory, plus early-docking nodes."""
    import numpy as np
    import constraint_library as L
    n = len(rtn)
    m = [L.TYPES[s["type"]][2](rtn, a, n, s["params"]) for s in specs]
    out = {"measures": m, "scenario_koz": L.measure_scenario_koz(rtn, a, n)}
    if goal == "dock":
        out["docked_early_nodes"] = int((np.linalg.norm(rtn[:n - 2, :3], axis=1) < 0.01).sum())
    return out


def missed(measure):
    return measure["violation"] > TOL.get(measure["units"], 0.01)


# ------------------------------------------------------------------ baselines and prompts
def run_baseline(goal, out):
    import numpy as np
    rec, rtn, a = solve([], goal)
    path = out / f"baseline_{goal}.npz"
    if rtn is not None:
        np.savez(path, rtn=rtn, a=a)
    (out / f"baseline_{goal}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def run_prompt(pid, out):
    import numpy as np
    sys.path.insert(0, str(HERE))
    import constraint_library as L
    p = load_prompts()[pid]
    specs, goal = p["constraints"], p["goal"]
    res = {"id": pid, "types": p["types"], "goal": goal, "n_constraints": len(specs), "prompt": p["prompt"]}
    base = np.load(out / f"baseline_{goal}.npz")
    res["baseline"] = json.loads((out / f"baseline_{goal}.json").read_text(encoding="utf-8")) | evaluate(base["rtn"], base["a"], specs, goal)

    rec, rtn, a = solve(specs, goal)
    res["full"] = rec | (evaluate(rtn, a, specs, goal) if rtn is not None else {})
    res["leave_out"] = []
    if len(specs) > 1:
        for i in range(len(specs)):
            rest = specs[:i] + specs[i + 1:]
            r2, rtn2, a2 = solve(rest, goal)
            entry = {"left_out": i, "type": specs[i]["type"]} | r2
            if rtn2 is not None:
                entry["left_out_measure"] = L.TYPES[specs[i]["type"]][2](rtn2, a2, len(rtn2), specs[i]["params"])
            res["leave_out"].append(entry)

    koz = rec.get("runtime_scenario_koz") or {}
    res["runtime_koz_matches"] = (abs(koz.get("radius_m", -1) - L.SCENARIO_KOZ["radius"]) < 1e-9
                                  and abs(koz.get("until_frac", -1) - L.SCENARIO_KOZ["window"][1]) < 1e-9)
    per = []
    for i, s in enumerate(specs):
        bm = res["baseline"]["measures"][i]
        fm = res["full"]["measures"][i] if "measures" in res["full"] else None
        lo = next((e for e in res["leave_out"] if e["left_out"] == i), None)
        per.append({"type": s["type"], "tune": s.get("tune", []),
                    "binds": missed(bm), "baseline_margin": bm["margin"], "units": bm["units"],
                    "met": (fm is not None and not missed(fm)), "full_margin": fm["margin"] if fm else None,
                    "needed": (None if lo is None else ("left_out_measure" in lo and missed(lo["left_out_measure"])))})
    res["per_constraint"] = per
    full_ok = "measures" in res["full"] and all(c["met"] for c in per) and not missed(res["full"]["scenario_koz"])
    res["verdict"] = {
        "feasible": bool(full_ok),
        "all_bind": all(c["binds"] for c in per),
        "all_needed": None if len(specs) == 1 else all(c["needed"] for c in per),
        "parked": (res["full"].get("docked_early_nodes", 0) or 0) > 0,
    }
    (out / f"{pid}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res["verdict"]


# ------------------------------------------------------------------ driver
def _child(args, out):
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), *args, "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode, tail, r.stderr[-1500:]


def drive(ids, jobs, out):
    prompts = load_prompts()
    ids = ids or list(prompts)
    goals = sorted({prompts[i]["goal"] for i in ids} - {g for g in {prompts[i]["goal"] for i in ids} if (out / f"baseline_{g}.npz").exists()})
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for g, (rc, tail, err) in zip(goals, ex.map(lambda g: _child(["--baseline", g], out), goals)):
            print(f"baseline {g}: {tail}" + (f"\n{err}" if rc else ""), flush=True)
        futs = {ex.submit(_child, ["--one", i], out): i for i in ids}
        for f in concurrent.futures.as_completed(futs):
            rc, tail, err = f.result()
            print(f"{futs[f]}: {tail}" + (f"\n{err}" if rc else ""), flush=True)


def summary(out):
    import csv
    rows = [r for r in (json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.json"))
                        if not p.name.startswith("baseline_")) if "verdict" in r]
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "types", "goal", "full_status", "feasible", "all_bind", "all_needed", "parked",
                    "dv_baseline", "dv_full", "constraint", "binds", "baseline_margin", "met", "full_margin", "needed", "units", "tune"])
        for r in rows:
            v = r["verdict"]
            for c in r["per_constraint"]:
                w.writerow([r["id"], "+".join(r["types"]), r["goal"], r["full"].get("status"), v["feasible"], v["all_bind"],
                            v["all_needed"], v["parked"], r["baseline"].get("dv_mm_s"), r["full"].get("dv_mm_s"),
                            c["type"], c["binds"], c["baseline_margin"], c["met"], c["full_margin"], c["needed"], c["units"],
                            " ".join(c["tune"])])
    fmt = lambda x: "-" if x is None else (f"{x:+.3g}" if isinstance(x, float) else str(x))
    print(f"{'id':4} {'types':14} {'goal':15} {'status':22} feas bind need park  dv base->full   per constraint (baseline margin -> full margin)")
    for r in rows:
        v = r["verdict"]
        per = "; ".join(f"{c['type']} {fmt(c['baseline_margin'])}->{fmt(c['full_margin'])} {c['units']}"
                        + ("" if c["binds"] else " NOT-BINDING") + ("" if c["met"] else " MISSED")
                        + ("" if c["needed"] in (None, True) else " NOT-NEEDED") for c in r["per_constraint"])
        print(f"{r['id']:4} {'+'.join(r['types']):14} {r['goal']:15} {str(r['full'].get('status')):22} "
              f"{'Y' if v['feasible'] else 'n':4} {'Y' if v['all_bind'] else 'n':4} "
              f"{'-' if v['all_needed'] is None else ('Y' if v['all_needed'] else 'n'):4} {'Y' if v['parked'] else '-':4} "
              f"{fmt(r['baseline'].get('dv_mm_s'))}->{fmt(r['full'].get('dv_mm_s'))}   {per}")
    print(f"\n{len(rows)} prompts; feasible {sum(r['verdict']['feasible'] for r in rows)}, "
          f"all binding {sum(r['verdict']['all_bind'] for r in rows)}, parked {sum(r['verdict']['parked'] for r in rows)}; "
          f"runtime keep-out matches library: {all(r.get('runtime_koz_matches') for r in rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--one"); ap.add_argument("--baseline"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--mapping", help="prompt mapping JSON (default prompt_constraints.json)")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.mapping:
        __import__("os").environ["FEAS_MAPPING"] = str(pathlib.Path(a.mapping).resolve())  # children inherit it
    try:
        if a.baseline:
            rec = run_baseline(a.baseline, out); print(f"{rec['status']} dv {rec.get('dv_mm_s')} mm/s ({rec['seconds']} s)")
        elif a.one:
            v = run_prompt(a.one, out); print(json.dumps(v))
        elif a.summary:
            summary(out)
        else:
            drive(a.ids, a.jobs, out); summary(out)
    except Exception:
        traceback.print_exc(); sys.exit(1)


if __name__ == "__main__":
    main()
