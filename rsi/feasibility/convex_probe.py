"""Convex-only probe: dynamics, control limit, start/end state and a prompt's convex constraints,
solved directly (no SCP, no trust region, no non-convex constraints).

Tells whether a prompt's convex part is feasible at all, and the smallest delta-v a window needs.
Usage: python convex_probe.py ID [--minimize-window F0 F1] [--mapping FILE]
"""
import argparse, contextlib, io, json, pathlib, sys

import cvxpy as cp
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_feasibility as CF  # noqa: E402
sys.path.insert(0, str(CF.CODE))
import constraint_library as L  # noqa: E402


def problem_data(goal):
    import runtime_rpod.Optimization.SCP.run_generated_scp_code as rg
    from runtime_rpod.Optimization.SCP.run_scp import Test_RPOD
    from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP
    from runtime_rpod.Optimization.SCP import parameters as param
    params = {"initial_state_roe": CF.START, "default_final_state_roe": L.GOALS[goal]}
    cls = type("Probe", (ScenarioSCP,), {}); cls.case_params = params
    test = Test_RPOD(scvx_class=cls); rg._apply_case_state_overrides(test, params)
    with contextlib.redirect_stdout(io.StringIO()):
        test.setup_ocp()
    o = test.ocp
    return o, np.asarray(params["initial_state_roe"]), np.asarray(params["default_final_state_roe"]), float(param.u_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id"); ap.add_argument("--minimize-window", nargs=2, type=float); ap.add_argument("--mapping")
    a = ap.parse_args()
    if a.mapping:
        __import__("os").environ["FEAS_MAPPING"] = str(pathlib.Path(a.mapping).resolve())
    p = CF.load_prompts()[a.id]
    o, s0, sf, umax = problem_data(p["goal"])
    n = o.n_time
    s, u = cp.Variable((n, 6)), cp.Variable((n, 3))
    fake = type("S", (), {"n_time": n, "nx": 6, "s": s, "a": u, "psi": np.asarray(o.psi)})()
    con = [s[0] == s0, s[-1] == sf] + [s[k + 1] == o.stm[k] @ (s[k] + o.cim[k] @ u[k]) for k in range(n - 1)]
    con += [cp.norm(u[k]) <= umax for k in range(n)]
    skipped = []
    for c in p["constraints"]:
        for cand in L.TYPES[c["type"]][1](fake, c["params"]):
            if cand["type"] != "convex":
                skipped.append(cand["label"]); continue
            for t in cand["trigger_condition"]["indices"]:
                con += cand["constraint"](t)
    if a.minimize_window:
        idx = L.steps(n, a.minimize_window)
        obj = cp.sum(cp.hstack([cp.norm(u[k]) for k in idx]))
    else:
        obj = cp.sum(cp.norm(u, axis=1))
    prob = cp.Problem(cp.Minimize(obj), con)
    prob.solve(solver="CLARABEL")
    print(f"{a.id}: {prob.status}; objective {prob.value * 1e3 if prob.value is not None else None} mm/s; "
          f"non-convex parts left out: {skipped or 'none'}")


if __name__ == "__main__":
    main()
