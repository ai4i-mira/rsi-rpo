"""Helpers that put scenario validation checks into the format run_scenario.py reports.

A check is a dict:
    {"name": str, "passed": bool, "value": float|None, "limit": float|None, "tol": float|None,
     "worst_index": int|None, "units": str, "detail": str, "informational": bool}
The runner derives the overall PASS/FAIL from "passed" of the checks that are not informational;
informational checks (e.g. values between nodes) are reported but never decide the status.
"""
import numpy as np


def make_check(name, passed, value=None, limit=None, tol=None, worst_index=None, units="", detail="",
               informational=False):
    """Build a check dict for a custom rule. informational=True: reported, not counted in PASS/FAIL."""
    return {
        "name": str(name),
        "passed": bool(passed),
        "value": None if value is None else float(value),
        "limit": None if limit is None else float(limit),
        "tol": None if tol is None else float(tol),
        "worst_index": None if worst_index is None else int(worst_index),
        "units": str(units),
        "detail": str(detail),
        "informational": bool(informational),
    }


def _active_indices(n, active):
    if active is None:
        return np.arange(n)
    active = np.asarray(active)
    if active.dtype == bool:
        return np.flatnonzero(active)
    return np.asarray(active, dtype=int)


def threshold_check(name, values, limit, kind="max", tol=1e-6, active=None, units="", detail="", informational=False):
    """Check values <= limit + tol (kind="max") or values >= limit - tol (kind="min").

    values: per-time-step metric, shape (n_time,). active: time indices or a boolean mask
    for the steps the constraint applies to (default: all). Reports the worst step.
    """
    values = np.asarray(values, dtype=float).reshape(-1)
    idx = _active_indices(values.size, active)
    if idx.size == 0:
        return make_check(name, True, limit=limit, tol=tol, units=units, detail=detail or "no active time steps",
                          informational=informational)
    window = values[idx]
    if kind == "max":
        worst = idx[int(np.argmax(window))]
        passed = bool(np.all(window <= limit + tol))
    elif kind == "min":
        worst = idx[int(np.argmin(window))]
        passed = bool(np.all(window >= limit - tol))
    else:
        raise ValueError(f"kind must be 'max' or 'min', got {kind!r}")
    return make_check(name, passed, value=values[worst], limit=limit, tol=tol, worst_index=worst, units=units, detail=detail,
                      informational=informational)
