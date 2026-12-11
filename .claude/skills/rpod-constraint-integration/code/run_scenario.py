"""Run one RPOD scenario end to end: solve, validate, plot, write report.json, rebuild dashboards.

Usage (from anywhere in the repository):
    python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label-or-folder>
        [--set key=value ...]   override parameters for this run (value parsed as JSON if possible)
        [--tag NAME]            name the run folder instead of auto-numbering 1, 2, 3, ...
        [--list-params]         print this scenario's parameters and files, then exit
        [--no-dashboards]       skip rebuilding the HTML dashboards

Each run is written to scenarios/<label>/runs/<label>__<param_signature>/<test>/ with its own
case_params.json, report.json, solver_log.txt, trajectory.npz and figs/. The same parameters always map to the
same <label>__<param_signature> folder.

Exit code: 0 = validation PASS (solver optimal or max_iter/max_w), 1 = validation FAIL, no checks,
or an infeasible solve, 2 = error (exception while loading, solving, or validating).
"""
import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import inspect
import json
import os
import re
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

RESULTS_REL = Path("OCP Gen Results") / "rpod-constraint-integration"
DEFAULT_STATES = {
    "initial_state_roe": [0.0, -100.0, 0.0, 0.0, 0.0, 0.0],
    "default_final_state_roe": [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
}
NON_CASE_KEYS = {"constraint_label", "requirement"}
SOLVE_OK = {"optimal", "optimal_inaccurate", "converged", "converged_stagnation"}
SOLVE_WARN = {"max_iter", "max_w"}
WINDOWS_PATH_BUDGET = 240
TEST_NAME_RESERVE = 16  # room kept for the test folder name when sizing the case folder


# --- Paths -------------------------------------------------------------------------------

def repo_root():
    """Nearest ancestor of this skill with a .git entry (outputs are anchored there)."""
    for p in [CODE_DIR] + list(CODE_DIR.parents):
        if (p / ".git").exists():
            return p
    return CODE_DIR.parents[3]


def results_root():
    return repo_root() / RESULTS_REL


def resolve_scenario(arg):
    candidate = Path(arg)
    if candidate.is_dir():
        return candidate.resolve()
    return (results_root() / "scenarios" / arg).resolve()


def scenario_files(scenario_dir):
    def one(pattern):
        found = sorted(scenario_dir.glob(pattern))
        return found[0] if found else None
    return {
        "scp": one("constraint_candidate_template_*.py"),
        "validation": one("validation_*.py"),
        "plotting": one("plotting_*.py"),
        "plot_config": one("plot_config_*.py"),
        "params": scenario_dir / "case_params.json",
        "readme": scenario_dir / "README.md",
    }


# --- Parameters and run folder naming ----------------------------------------------------

def parse_overrides(pairs):
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def load_params(scenario_dir, overrides=None):
    path = scenario_dir / "case_params.json"
    base = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    merged = {**DEFAULT_STATES, **base, **(overrides or {})}
    merged.setdefault("constraint_label", scenario_dir.name)
    return merged


def _slug(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(value)).strip("-")


def param_signature(params):
    """Deterministic, date-free name for a parameter set (states only when non-default)."""
    items = {
        k: v for k, v in params.items()
        if k not in NON_CASE_KEYS and not (k in DEFAULT_STATES and list(v) == DEFAULT_STATES[k])
    }
    if not items:
        return "default"
    parts = []
    for key, value in sorted(items.items()):
        if isinstance(value, float):
            v = f"{value:.6g}"
        elif isinstance(value, (list, tuple)):
            v = "-".join(str(x) for x in value)
        else:
            v = str(value)
        parts.append(f"{_slug(key)}-{_slug(v)}")
    signature = "__".join(parts)
    if len(signature) <= 80:
        return signature
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "params-" + hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:10]


def _probe_len(case_dir, test_name):
    return len(str(case_dir / test_name / "figs" / "dashboard_iter_subplots_10.png"))


def fit_case_name(case_name, runs_root, label):
    """Shorten the case folder name on Windows so figure paths stay under MAX_PATH."""
    reserve = "x" * TEST_NAME_RESERVE
    if os.name != "nt" or _probe_len(runs_root / case_name, reserve) <= WINDOWS_PATH_BUDGET:
        return case_name
    digest = hashlib.sha1(case_name.encode("utf-8")).hexdigest()[:8]
    prefix = case_name
    while len(prefix) > 12:
        candidate = f"{prefix.rstrip('-_.')}-{digest}"
        if _probe_len(runs_root / candidate, reserve) <= WINDOWS_PATH_BUDGET:
            return candidate
        prefix = prefix[:-1]
    return f"{label}-{digest}"


def pick_test_name(case_dir, tag):
    if tag and str(tag).strip():
        name = _slug(tag)
        if os.name == "nt" and _probe_len(case_dir, name) > WINDOWS_PATH_BUDGET:
            name = "t-" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:6]
        if not (case_dir / name).exists():
            return name
        idx = 2
        while (case_dir / f"{name}-{idx}").exists():
            idx += 1
        return f"{name}-{idx}"
    existing = [int(p.name) for p in case_dir.iterdir() if p.is_dir() and p.name.isdigit()] if case_dir.exists() else []
    return str(max(existing, default=0) + 1)


def make_run_dir(scenario_dir, params, tag):
    label = scenario_dir.name
    runs_root = scenario_dir / "runs"
    case_dir = runs_root / fit_case_name(f"{label}__{param_signature(params)}", runs_root, label)
    case_dir.mkdir(parents=True, exist_ok=True)
    run_dir = case_dir / pick_test_name(case_dir, tag)
    (run_dir / "figs").mkdir(parents=True, exist_ok=True)
    return run_dir


# --- Loading scenario modules ------------------------------------------------------------

def load_module(path, name):
    if path is None or not path.exists():
        return None
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _n_params(fn):
    try:
        return len([p for p in inspect.signature(fn).parameters.values() if p.default is inspect.Parameter.empty])
    except (TypeError, ValueError):
        return 1


# --- Validation --------------------------------------------------------------------------

def normalize_checks(raw):
    """Accept the list-of-checks format, or a legacy {name: bool} dict."""
    from validation_tools import make_check

    if isinstance(raw, dict):
        return [make_check(k, v) for k, v in raw.items() if k not in {"all_pass", "status"} and isinstance(v, (bool, int))]
    checks = []
    for item in raw or []:
        if isinstance(item, dict) and "name" in item and "passed" in item:
            checks.append(make_check(**{k: item.get(k) for k in ("name", "passed", "value", "limit", "tol", "worst_index")},
                                     units=item.get("units") or "", detail=item.get("detail") or "",
                                     informational=bool(item.get("informational"))))
        else:
            raise ValueError(f"validation check must be a dict with 'name' and 'passed', got {item!r}")
    return checks


def run_validation(module, ctx):
    fn = getattr(module, "run_all_validations", None) if module else None
    if fn is None:
        return [], "no run_all_validations() in the validation module"
    raw = fn(ctx) if _n_params(fn) == 1 else fn(ctx.sol, ctx.psi, ctx.tvec_sec)
    return normalize_checks(raw), ""


COAST_SAMPLES = 50  # samples per interval between nodes for the coast check
COAST_TOL_DEFAULT = 1e-3  # between-nodes tolerance when a constraint sets no "tol" (row_func units)
DOCKED_RADIUS_M = 0.01  # closer than this to the target counts as docked (early-docking check)


def coast_checks(art, ctx):
    """One informational check per non-convex constraint: its value along the coast between nodes.

    The solver enforces every non-convex row_func constraint on the coast samples too (see
    ScenarioSCP._add_coast_constraints), mainly so trajectories and plots do not cut through
    zones; this evaluates the same samples on the final trajectory. The checks are informational:
    reported, never counted in PASS/FAIL (the constraints themselves are judged at the nodes).
    Returns (checks, summary).
    """
    import numpy as np
    from validation_tools import make_check

    sub = getattr(art["test"].ocp, "SCVX_sub_problem", None)
    items = getattr(sub, "coast_constraints", None) or []
    if not items:
        return [], None
    Z = np.hstack([ctx.s, ctx.a])
    checks = []
    for item in items:
        vals = np.asarray(item["func"](Z), dtype=float)[:-1]
        mask = np.asarray(sub._compute_trigger_mask(item["trigger_condition"], n_rows=len(vals) + 1, ref_z_val=Z), dtype=bool)[:-1]
        if not mask.any():
            continue
        k = int(np.flatnonzero(mask)[np.argmax(vals[mask])])
        # Default 1e-3 suits row_funcs in meters; constraints in m/s or normalized units set "tol".
        tol = float(item["tol"]) if item.get("tol") is not None else COAST_TOL_DEFAULT
        checks.append(make_check(
            f"{item['label']}_between_nodes", vals[k] <= tol, value=vals[k], limit=0.0, tol=tol, worst_index=k,
            detail="informational, not counted in PASS/FAIL: largest value of this constraint's function along "
                   "the coast between nodes (<= 0 means satisfied; for a keep-out zone, how far inside it the coast gets)",
            informational=True,
        ))
    summary = {"samples_per_coast": getattr(sub, "COAST_SAMPLES", 50) - 1,
               "constraints": [item["label"] for item in items]}
    return checks, summary


def scenario_checks(art, ctx):
    """Checks for the scenario-wide requirements the runtime adds to every scenario (counted)."""
    import numpy as np
    from validation_tools import make_check

    sub = getattr(art["test"].ocp, "SCVX_sub_problem", None)
    koz = getattr(sub, "scenario_koz", None)
    if not koz:
        return []
    last = min(int(koz["last_step"]), len(ctx.pos) - 1)
    rng = np.linalg.norm(ctx.pos[:last + 1], axis=1)
    k = int(np.argmin(rng))
    tol = 1e-3
    return [make_check(
        "scenario_keep_out", rng[k] >= koz["radius_m"] - tol, value=rng[k], limit=koz["radius_m"], tol=tol,
        worst_index=k, units="m",
        detail=f"scenario-wide requirement: at least {koz['radius_m']:g} m from the target at every node up to "
               f"{koz['until_frac']:.0%} of the trajectory (step {last})",
    )]


def docking_checks(art, ctx):
    """For docking scenarios: the chaser must not reach the target early and wait there.

    Waiting at the target satisfies trivially every constraint active meanwhile (an approach
    cone with its apex at the target, a speed limit), so the requested approach never happens.
    Docked = closer than DOCKED_RADIUS_M; the last two nodes are the arrival itself.
    Opt out with "allow_early_docking": true in case_params.
    """
    import numpy as np
    from validation_tools import make_check

    rng = np.linalg.norm(ctx.pos, axis=1)
    n = len(rng)
    if n < 3 or rng[-1] >= DOCKED_RADIUS_M or (ctx.params or {}).get("allow_early_docking"):
        return []
    docked = np.flatnonzero(rng[:n - 2] < DOCKED_RADIUS_M)
    detail = ("nodes before the final approach where the chaser already sits at the target "
              f"(closer than {DOCKED_RADIUS_M * 100:g} cm)")
    if docked.size:
        sub = getattr(art["test"].ocp, "SCVX_sub_problem", None)
        idle = []
        for c in list(getattr(sub, "_convex_candidates", None) or []) + list(getattr(sub, "non_convex_constraints", None) or []):
            label = str(c.get("label", ""))
            if label.endswith("__coast"):
                continue
            try:
                mask = np.asarray(sub._compute_trigger_mask(c.get("trigger_condition", "always"), n_rows=n), dtype=bool)
            except Exception:  # noqa: BLE001 - the list of affected constraints is only a hint
                continue
            active = np.flatnonzero(mask[:n - 1])
            if active.size and np.isin(active, docked).mean() >= 0.5:
                idle.append(label)
        detail += (f"; docked from step {int(docked[0])}, so the constraints active after that are met "
                   "without flying the approach")
        if idle:
            detail += f" (mostly idle: {', '.join(idle)})"
        detail += ("; make the approach use its window (e.g. require a standoff distance at the window start), "
                   "or set allow_early_docking only if the prompt asks to arrive early")
    return [make_check("docks_at_end_not_early", docked.size == 0, value=int(docked.size), limit=0,
                       worst_index=int(docked[0]) if docked.size else None, units="nodes", detail=detail)]


def merge_checks(scenario_checks, automatic_checks):
    """Scenario checks plus the runner's automatic ones; automatic names get '(auto)' if taken."""
    merged = list(scenario_checks)
    taken = {c["name"] for c in merged}
    for c in automatic_checks:
        if c["name"] in taken:
            c = {**c, "name": f"{c['name']} (auto)"}
        taken.add(c["name"])
        merged.append(c)
    return merged


def build_ctx(art, params):
    """Validation/plotting context from solver artifacts, or None if the solve gave no trajectory."""
    import numpy as np

    sol = art["sol"]
    if not isinstance(sol, dict) or sol.get("s_opt") is None:
        return None
    s = np.asarray(sol["s_opt"], dtype=float)
    a = np.asarray(sol["a_opt"], dtype=float)
    psi = np.asarray(art["psi"], dtype=float)
    rtn = np.einsum("nij,nj->ni", psi, s)
    ocp = art["test"].ocp
    coast_t, _, coast_rtn = ocp.propagate_ct(s, a, ocp.tvec_sec, n=COAST_SAMPLES)
    return SimpleNamespace(sol=sol, s=s, a=a, psi=psi, rtn=rtn, pos=rtn[:, :3], vel=rtn[:, 3:6],
                           tvec_sec=np.asarray(art["tvec_sec"], dtype=float), n_time=s.shape[0], params=params,
                           coast_t=np.asarray(coast_t), coast_pos=np.asarray(coast_rtn)[:, :3],
                           coast_vel=np.asarray(coast_rtn)[:, 3:6])


TRAJECTORY_FILE = "trajectory.npz"
TRAJECTORY_FORMAT = 1


def save_trajectory(path, art, ctx):
    """Write the run's trajectory at the nodes (the iterate the checks were run on) to an .npz file.

    t_sec (n,) node times [s]; roe (n, 6) relative orbital elements [m]; rtn (n, 6) RTN position and
    velocity [m, m/s]; dv_rtn (n, 3) impulsive delta-v applied at each node, RTN [m/s];
    oe_chief0 (6,) chief orbital elements at t = 0 [m, rad]; format (int).
    """
    import numpy as np

    np.savez(long_path(path), format=TRAJECTORY_FORMAT, t_sec=ctx.tvec_sec, roe=ctx.s, rtn=ctx.rtn, dv_rtn=ctx.a,
             oe_chief0=np.asarray(art["test"].ocp.oe_i, dtype=float))


def classify(solve_status, checks, error):
    if error:
        return "ERROR"
    s = str(solve_status).lower()
    # stopped_*: a late subproblem failed; the last accepted iterate was returned (warning, like max_iter).
    if s not in SOLVE_OK | SOLVE_WARN and not s.startswith("stopped_"):
        return "FAIL"
    counted = [c for c in checks if not c.get("informational")]  # informational checks never decide
    if not counted:
        return "NO_CHECKS"
    return "PASS" if all(c["passed"] for c in counted) else "FAIL"


# --- Plots -------------------------------------------------------------------------------

def plot_config(module, ctx):
    fn = getattr(module, "get_plot_config", None) if module else None
    if fn is None:
        return {"dashboard": {}, "constraint_specific": {}}
    n = len(inspect.signature(fn).parameters)
    cfg = fn(ctx.tvec_sec, ctx.params) if n >= 2 else (fn(ctx.tvec_sec) if n == 1 else fn())
    return cfg if isinstance(cfg, dict) else {"dashboard": {}, "constraint_specific": {}}


def make_plots(art, ctx, run_dir, plotting, plot_cfg_module, errors):
    import matplotlib.pyplot as plt

    # Figures are saved to figs/; keep plotting code's plt.show() calls from displaying them
    # mid-run (in a notebook they would appear twice).
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        _make_plots(art, ctx, run_dir, plotting, plot_cfg_module, errors)
    finally:
        plt.show = original_show
        plt.close("all")


# Colors come from runtime_rpod/Plotting/style.py so every run's figures match; scenario
# plot configs (older ones set these) cannot override them.
STYLE_OWNED_KEYS = {"keep_out_fill_color", "keep_out_edge_color", "gate_color", "gate_window_color"}


def long_path(path):
    """On Windows, prefix \\\\?\\ so files deep inside long repo paths can still be written
    (MAX_PATH is 260 characters; figure paths under a deep repo can exceed it)."""
    path = Path(path)
    if os.name != "nt" or str(path).startswith("\\\\?\\"):
        return path
    return Path("\\\\?\\" + str(path.resolve()))


def _make_plots(art, ctx, run_dir, plotting, plot_cfg_module, errors):
    from runtime_rpod.Plotting import style
    from runtime_rpod.Plotting.dashboard_runner import render_standard_dashboard

    style.apply()
    run_dir = long_path(run_dir)
    cfg = {}
    try:
        cfg = plot_config(plot_cfg_module, ctx)
    except Exception as exc:  # noqa: BLE001 - reported, not fatal
        errors.append(f"plot_config: {exc}")
    allowed = set(inspect.signature(render_standard_dashboard).parameters) - STYLE_OWNED_KEYS
    dash_cfg = {k: v for k, v in (cfg.get("dashboard") or {}).items() if k in allowed}
    try:
        render_standard_dashboard(test=art["test"], sol=art["sol"], solver_log=art["solver_log"], output_dir=run_dir, **dash_cfg)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"standard figures: {exc}")
    if plotting is not None:
        try:
            if hasattr(plotting, "plot_constraint_visuals"):
                plotting.plot_constraint_visuals(ctx, run_dir / "figs", cfg.get("constraint_specific") or {})
            elif hasattr(plotting, "plot_all_constraint_visuals"):
                plotting.plot_all_constraint_visuals(ctx.sol, ctx.psi, ctx.tvec_sec, figs_dir=run_dir / "figs")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"constraint figures: {exc}")


# --- Dashboards --------------------------------------------------------------------------

def rebuild_dashboards(run_dir, label, errors):
    import dashboard_generator as dg

    root = results_root()
    try:
        manifest = dg.ensure_manifest(root)
        dg.generate_scenario_dashboard(run_dir, manifest, is_fallback=False)
        dg.generate_scenario_page(label, root, manifest)
        dg.generate_master_dashboard(root)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"dashboards: {exc}")
        return None
    key = dg._dashboard_key(run_dir.relative_to(root / "scenarios").as_posix(), root)
    return root / "dashboards" / "scenarios" / key / "dashboard.html"


# --- Main --------------------------------------------------------------------------------

def _fmt(v):
    return "-" if v is None else f"{v:.6g}"


def print_summary(result):
    r = result.report
    solver = r.get("solver", {})
    print(f"\n{r['constraint_label']}  run {r['run']['case']}/{r['run']['test']}")
    print(f"  solve: {solver.get('status')} ({solver.get('iterations')} iter)   validation: {r['validation']['status']}")
    bn = r.get("between_nodes")
    if bn and bn.get("constraints"):
        print(f"  also enforced between nodes ({bn['samples_per_coast']} samples per coast): {', '.join(bn['constraints'])}")
    for c in r.get("checks", []):
        mark = "ok  " if c["passed"] else ("info" if c.get("informational") else "FAIL")
        where = ""
        if c.get("worst_index") is not None:
            t = result.ctx.tvec_sec if result.ctx is not None else None
            where = f" at step {c['worst_index']}" + (f" ({t[c['worst_index']]:.0f} s)" if t is not None else "")
        limit = f" (limit {_fmt(c.get('limit'))}, tol {_fmt(c.get('tol'))})" if c.get("limit") is not None else ""
        units = f" {c['units']}" if c.get("units") else ""
        value = f": worst {_fmt(c.get('value'))}{units}{where}{limit}" if c.get("value") is not None else ""
        print(f"  [{mark}] {c['name']}{value}{('  ' + c['detail']) if c.get('detail') else ''}")
    if not r.get("checks"):
        print("  (no validation checks returned)")
    shown = {k: v for k, v in r["parameters"].items() if k not in NON_CASE_KEYS}
    print("  params: " + ", ".join(f"{k}={v}" for k, v in sorted(shown.items())))
    for e in r.get("errors", []):
        print(f"  error: {e.splitlines()[0]}")
    print(f"  run folder: {result.run_dir}")
    print(f"  solver log: {result.run_dir / 'solver_log.txt'}")
    if result.dashboard:
        print(f"  dashboard:  {result.dashboard}")


def run(scenario, overrides=None, tag=None, dashboards=True, verbose=True, final=False):
    """Run a scenario; returns SimpleNamespace(report, run_dir, ctx, dashboard, exit_code, figs).

    final=True also labels this run as the scenario's final run (see mark_final).
    """
    import numpy as np
    import dashboard_generator as dg
    import runtime_rpod.Optimization.SCP.run_generated_scp_code as rg

    scenario_dir = resolve_scenario(scenario)
    files = scenario_files(scenario_dir)
    if files["scp"] is None:
        raise SystemExit(f"No constraint_candidate_template_*.py in {scenario_dir}")
    label = scenario_dir.name
    dg.ensure_results_layout(results_root())

    params = load_params(scenario_dir, overrides)
    run_dir = make_run_dir(scenario_dir, params, tag)
    (run_dir / "case_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    errors, checks, ctx, art = [], [], None, None
    solve_status, iterations = "not_run", None
    crashed = False  # an exception while solving or validating (status ERROR, exit 2)
    if verbose:
        print(f"Solving {label} -> {run_dir.relative_to(scenario_dir)} (solver log: solver_log.txt)", flush=True)
    log_path = run_dir / "solver_log.txt"
    try:
        with open(log_path, "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            art = rg.auto_execute_class_from_file(str(files["scp"]), case_params=params)
        solve_status = art["solve_status"]
        iterations = sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if re.match(r"^\s*\d+\s+\|\|", line))
        ctx = build_ctx(art, params)
        if ctx is None:
            errors.append(f"solve: status {solve_status!r} returned no trajectory (see solver_log.txt)")
    except Exception:  # noqa: BLE001
        errors.append("solve: " + traceback.format_exc())
        crashed = True

    between_nodes = None
    trajectory = None
    if ctx is not None:
        try:
            save_trajectory(run_dir / TRAJECTORY_FILE, art, ctx)
            trajectory = TRAJECTORY_FILE
        except Exception:  # noqa: BLE001 - the run's checks and figures still stand
            errors.append("trajectory file: " + traceback.format_exc())
        try:
            checks, note = run_validation(load_module(files["validation"], f"validation_{label}"), ctx)
            if note:
                errors.append(f"validation: {note}")
        except Exception:  # noqa: BLE001
            errors.append("validation: " + traceback.format_exc())
            crashed = True
        try:
            extra_checks, between_nodes = coast_checks(art, ctx)
            checks = merge_checks(checks, extra_checks)
        except Exception:  # noqa: BLE001 - the scenario's own checks still stand
            errors.append("between-nodes check: " + traceback.format_exc())
        try:
            checks = merge_checks(checks, scenario_checks(art, ctx))
        except Exception:  # noqa: BLE001
            errors.append("scenario keep-out check: " + traceback.format_exc())
        try:
            checks = merge_checks(checks, docking_checks(art, ctx))
        except Exception:  # noqa: BLE001
            errors.append("early-docking check: " + traceback.format_exc())
        make_plots(art, ctx, run_dir,
                   _safe_load(files["plotting"], f"plotting_{label}", errors),
                   _safe_load(files["plot_config"], f"plot_config_{label}", errors), errors)

    status = classify(solve_status, checks, crashed)
    report = {
        "constraint_label": label,
        "solve_status": solve_status,
        "solver": {"status": solve_status, "iterations": iterations, "log": "solver_log.txt"},
        "parameters": params,
        "validation": {**{c["name"]: c["passed"] for c in checks},
                       "all_pass": status == "PASS", "status": status},
        "checks": checks,
        "between_nodes": between_nodes,
        "trajectory": trajectory,
        "run": {"case": run_dir.parent.name, "test": run_dir.name, "tag": tag or ""},
        "errors": errors,
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    n_errors = len(errors)
    if final:
        previous = read_final_run(scenario_dir)
        report["final"] = True
        write_final_run(scenario_dir, run_dir, status, solve_status)  # also sets "final" on report.json
    dashboard = rebuild_dashboards(run_dir, label, errors) if dashboards else None
    if final and dashboards and previous and previous.get("run") and (scenario_dir / "runs" / previous["run"]).is_dir():
        rebuild_dashboards(scenario_dir / "runs" / previous["run"], label, errors)  # drop its final badge
    if len(errors) != n_errors:  # dashboard errors: record them too
        (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    exit_code = 0 if status == "PASS" else (2 if status == "ERROR" else 1)
    result = SimpleNamespace(report=report, run_dir=run_dir, ctx=ctx, dashboard=dashboard, exit_code=exit_code,
                             figs=sorted((run_dir / "figs").glob("*.png")))
    if verbose:
        print_summary(result)
    return result


# --- Diagnose ----------------------------------------------------------------------------

def _solve_variant(base_cls, params, keep):
    """Solve with only the constraints whose labels are in keep (None = all). Returns (art, iterations)."""
    import io

    import runtime_rpod.Optimization.SCP.run_generated_scp_code as rg
    from runtime_rpod.Optimization.SCP.run_scp import Test_RPOD

    if keep is None:
        cls = type("Variant", (base_cls,), {})
    else:
        def constraint_candidates(self, p, _keep=frozenset(keep)):
            return [c for c in base_cls.constraint_candidates(self, p) if c.get("label") in _keep]
        cls = type("Variant", (base_cls,), {"constraint_candidates": constraint_candidates})
    cls.case_params = dict(params)
    test = Test_RPOD(scvx_class=cls)
    rg._apply_case_state_overrides(test, params)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        test.setup_ocp()
        test.get_warm_start()
        test.solve_problem()
    sol, solver_log = test.sol if isinstance(test.sol, tuple) else (test.sol, None)
    art = {"test": test, "sol": sol, "solver_log": solver_log, "psi": test.ocp.psi,
           "tvec_sec": test.ocp.tvec_sec, "solve_status": sol.get("status", "unknown") if isinstance(sol, dict) else "unknown"}
    iterations = sum(1 for line in log.getvalue().splitlines() if re.match(r"^\s*\d+\s+\|\|", line))
    return art, iterations


def diagnose(scenario, overrides=None):
    """Find which constraint (or pair) makes a scenario infeasible or fail, and which constraints bind.

    Solves: all constraints; none (baseline); each constraint alone; each removed; and, if every
    single constraint is fine alone but all together fail, each pair. Every variant is checked with
    the scenario's validator. Writes diagnose.json in the scenario folder; changes nothing else.
    """
    import itertools

    import runtime_rpod.Optimization.SCP.run_generated_scp_code as rg

    scenario_dir = resolve_scenario(scenario)
    files = scenario_files(scenario_dir)
    params = load_params(scenario_dir, overrides)
    base_cls = rg._load_class_from_file(str(files["scp"]))
    validation = _safe_load(files["validation"], f"validation_{scenario_dir.name}_diag", [])
    if not callable(getattr(base_cls, "constraint_candidates", None)):
        raise SystemExit("--diagnose needs a scenario built on ScenarioSCP (constraint_candidates).")

    rows = []

    def evaluate(name, keep):
        print(f"  solving: {name} ...", flush=True)
        try:
            art, iterations = _solve_variant(base_cls, params, keep)
            ctx = build_ctx(art, params)
            failing = None
            if ctx is not None:
                checks, _ = run_validation(validation, ctx)
                checks = merge_checks(checks, coast_checks(art, ctx)[0])
                checks = merge_checks(checks, scenario_checks(art, ctx))
                failing = [c["name"] for c in checks if not c["passed"] and not c.get("informational")]
            row = {"variant": name, "keep": None if keep is None else sorted(keep), "status": art["solve_status"],
                   "iterations": iterations, "trajectory": ctx is not None, "failing_checks": failing,
                   "labels": list(getattr(art["test"].ocp.SCVX_sub_problem, "constraint_labels", []) or [])}
        except Exception as exc:  # noqa: BLE001
            row = {"variant": name, "keep": None if keep is None else sorted(keep), "status": f"error: {exc}",
                   "iterations": None, "trajectory": False, "failing_checks": None, "labels": []}
        rows.append(row)
        return row

    def ok(row):
        s = str(row["status"]).lower()
        return row["trajectory"] and (s in SOLVE_OK | SOLVE_WARN or s.startswith("stopped_"))

    full = evaluate("all constraints", None)
    labels = [l for l in full["labels"] if l]
    baseline = evaluate("no scenario constraints (baseline)", set())
    alone = {l: evaluate(f"only {l}", {l}) for l in labels}
    without = {l: evaluate(f"without {l}", set(labels) - {l}) for l in labels} if len(labels) > 1 else {}

    findings = []
    if baseline["failing_checks"] is not None:
        if not baseline["failing_checks"]:
            findings.append("The baseline (no scenario constraints) already passes every check: the constraints do not change the fuel-optimal trajectory (not binding).")
        else:
            findings.append("Without any scenario constraints these checks fail, so the constraints behind them are active (binding): "
                            + ", ".join(baseline["failing_checks"]) + ".")
    for l, row in alone.items():
        if not ok(row):
            findings.append(f"'{l}' is infeasible on its own with these start/end states and parameters ({row['status']}).")
    if not ok(full) or full["failing_checks"]:
        fixed_by = [l for l, row in without.items() if ok(row) and not row["failing_checks"]]
        if fixed_by:
            findings.append("Removing any one of these makes the rest solve and pass: " + ", ".join(fixed_by) + " (they conflict with the others).")
        elif labels and all(ok(r) for r in alone.values()) and len(labels) > 2:
            for a, b in itertools.combinations(labels, 2):
                row = evaluate(f"only {a} + {b}", {a, b})
                if not ok(row) or row["failing_checks"]:
                    findings.append(f"'{a}' and '{b}' conflict with each other ({row['status']}).")
        if ok(full) and full["failing_checks"] and not fixed_by:
            findings.append("All constraints together solve but checks fail: " + ", ".join(full["failing_checks"])
                            + ". Check whether the validator measures the same quantity/window as the constraint, or whether the constraint is soft (non-convex) and not fully satisfied.")
    if not findings:
        findings.append("All constraints together solve and pass; nothing to diagnose.")

    print(f"\nDiagnose {scenario_dir.name}: {len(labels)} constraint(s): {', '.join(labels) or '-'}")
    print(f"  {'variant':44} {'solve':22} {'iter':>4}  failing checks")
    for row in rows:
        failing = "-" if row["failing_checks"] is None else (", ".join(row["failing_checks"]) or "none")
        print(f"  {row['variant'][:44]:44} {str(row['status'])[:22]:22} {row['iterations'] if row['iterations'] is not None else '-':>4}  {failing}")
    print("Findings:")
    for f in findings:
        print(f"  - {f}")
    out = scenario_dir / "diagnose.json"
    out.write_text(json.dumps({"scenario": scenario_dir.name, "parameters": params, "variants": rows, "findings": findings}, indent=2), encoding="utf-8")
    print(f"  (saved {out.name})")
    return rows, findings


# --- Final run ---------------------------------------------------------------------------

FINAL_RUN_FILE = "final_run.json"


def read_final_run(scenario_dir):
    path = Path(scenario_dir) / FINAL_RUN_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_final_run(scenario_dir, run_dir, validation, solve):
    """Record run_dir as the final run: final_run.json, and "final" true on its report only.

    Every other report of the scenario loses its "final" flag, so report.json and
    final_run.json never disagree.
    """
    scenario_dir, run_dir = Path(scenario_dir), Path(run_dir)
    runs_root = scenario_dir / "runs"
    data = {
        "run": run_dir.resolve().relative_to(runs_root.resolve()).as_posix(),
        "validation": validation, "solve": solve,
        "marked_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (scenario_dir / FINAL_RUN_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")
    target = run_dir.resolve()
    try:
        reports = list(long_path(runs_root).glob("*/*/report.json"))
    except OSError:
        reports = []
    for path in reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        is_final = Path(str(path.parent).removeprefix("\\\\?\\")).resolve() == target
        if bool(report.get("final")) != is_final:
            report["final"] = is_final
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return data


def mark_final(scenario, run_ref):
    """Label one existing run as the scenario's final run (the one put forward as the result).

    run_ref: "<case>/<test>" under scenarios/<label>/runs/, or a path to the run folder. Writes
    scenarios/<label>/final_run.json and rebuilds the dashboards of this and the previous final run.
    """
    scenario_dir = resolve_scenario(scenario)
    runs_root = scenario_dir / "runs"
    candidate = Path(run_ref)
    run_dir = candidate if candidate.is_dir() else runs_root / run_ref
    report_path = long_path(run_dir) / "report.json"
    if not report_path.exists():
        raise SystemExit(f"No report.json in {run_dir}; run it first.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    previous = read_final_run(scenario_dir)
    data = write_final_run(scenario_dir, run_dir, report.get("validation", {}).get("status"), report.get("solve_status"))
    errors = []
    rebuild_dashboards(run_dir, scenario_dir.name, errors)
    if previous and previous.get("run") and previous["run"] != data["run"] and (runs_root / previous["run"]).is_dir():
        rebuild_dashboards(runs_root / previous["run"], scenario_dir.name, errors)
    print(f"final run of {scenario_dir.name}: {data['run']} (validation {data['validation']}, solve {data['solve']})")
    for e in errors:
        print(f"  error: {e.splitlines()[0]}")
    return data


def _safe_load(path, name, errors):
    try:
        return load_module(path, name)
    except Exception:  # noqa: BLE001
        errors.append(f"loading {name}: " + traceback.format_exc())
        return None


def list_params(scenario):
    scenario_dir = resolve_scenario(scenario)
    params = load_params(scenario_dir)
    print(f"{scenario_dir.name}  ({scenario_dir})")
    for k, v in sorted(params.items()):
        print(f"  {k} = {json.dumps(v)}")
    print("files:")
    for k, v in scenario_files(scenario_dir).items():
        print(f"  {k}: {v.name if v and v.exists() else '(missing)'}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario", help="scenario label (folder under scenarios/) or path to the scenario folder")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a parameter for this run")
    ap.add_argument("--tag", default=None, help="run folder name (default: next number)")
    ap.add_argument("--list-params", action="store_true", help="print parameters and files, then exit")
    ap.add_argument("--no-dashboards", action="store_true", help="skip rebuilding the HTML dashboards")
    ap.add_argument("--diagnose", action="store_true",
                    help="find which constraint (or pair) makes the scenario infeasible or fail, and which constraints bind")
    ap.add_argument("--final", action="store_true",
                    help="label this run as the scenario's final run (the one put forward as the result)")
    ap.add_argument("--mark-final", metavar="CASE/TEST", default=None,
                    help="label an existing run (under runs/) as the final run, without re-solving")
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")  # command line: figures are only saved (the notebook keeps its inline backend)
    if args.list_params:
        list_params(args.scenario)
        return 0
    if args.diagnose:
        diagnose(args.scenario, parse_overrides(args.set))
        return 0
    if args.mark_final:
        mark_final(args.scenario, args.mark_final)
        return 0
    return run(args.scenario, parse_overrides(args.set), args.tag, dashboards=not args.no_dashboards,
               final=args.final).exit_code


if __name__ == "__main__":
    sys.exit(main())
