"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
Evaluate each check on the same quantity the constraint constrains.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # Example: position magnitude stays under a limit inside an index window.
    # limit = float(p.get("max_range_m", 30.0))
    # window = np.arange(int(p.get("window_start_idx", 0)), int(p.get("window_end_idx", ctx.n_time - 1)) + 1)
    # checks.append(threshold_check("max_range", np.linalg.norm(ctx.pos, axis=1), limit,
    #                               kind="max", tol=1e-3, active=window, units="m"))

    return checks
