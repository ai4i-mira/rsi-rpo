"""Render a run's standard figures into <run>/figs.

The main figures (position planes, range, speed, burns, RTN components) come from Plotting/figures.py and
show the final iterate with the scenario's constraint geometry. The convergence figures (3D trajectory and
state subplots by SCP iteration, fuel by iteration, slack diagnostics) come from the iteration plotters and
are grouped under "Solver diagnostics" on the dashboard.

Overlays come from the scenario's plot_config "dashboard" entry. The current keys are `regions`, `limits`,
`windows` and `time_unit` (see figures.py). The older keys (show_koz / koz_radius, show_gate / r_gate,
show_cone / cone_*, time_annotations, horizontal_lines, plot_time_lines) are still accepted and translated.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from Plotting.RPOD_constraint_materializer import constraint_materializer
from Plotting import figures as F
from Plotting import style as S


def _coerce_solution(sol: Any) -> dict:
    return sol[0] if isinstance(sol, tuple) else sol


def _collect_iteration_history(sol_current: dict, solver_log: dict | None, target_n: int):
    """Iteration trajectories with the expected time length."""
    history_raw = (solver_log.get("sol_history", []) or []) if isinstance(solver_log, dict) else []
    sols, skipped = [], []
    for idx, sdict in enumerate(history_raw):
        if not (isinstance(sdict, dict) and isinstance(sdict.get("z"), dict) and sdict["z"].get("state") is not None):
            continue
        n_state = int(sdict["z"]["state"].shape[0])
        (sols if n_state == target_n else skipped).append(sdict if n_state == target_n else (f"iter_{idx}", n_state))
    if not sols and isinstance(sol_current, dict) and isinstance(sol_current.get("z"), dict) and sol_current["z"].get("state") is not None:
        n_state = int(sol_current["z"]["state"].shape[0])
        (sols if n_state == target_n else skipped).append(sol_current if n_state == target_n else ("final", n_state))
    return sols, skipped


def _time_to_index(time_value, time_sec) -> int:
    t = np.asarray(time_sec, float)
    return int(np.argmin(np.abs(t - float(time_value)))) if t.size else 0


def _translate_legacy(kw: dict, time_sec, n_time: int) -> tuple[list, list, list]:
    """Older plot_config keys -> regions / limits / windows."""
    regions, limits, windows = [], [], []
    if kw.get("show_koz") and kw.get("koz_radius"):
        regions.append({"kind": "keep_out", "center": [0, 0, 0], "radius": float(kw["koz_radius"]), "label": f"Keep-out {float(kw['koz_radius']):g} m"})
    if kw.get("show_gate") and kw.get("r_gate"):
        regions.append({"kind": "keep_in", "center": [0, 0, 0], "radius": float(kw["r_gate"]), "label": f"Gate {float(kw['r_gate']):g} m"})
    ann = kw.get("time_annotations") or []
    named = {}
    for a in ann:
        if not isinstance(a, dict):
            continue
        if a.get("kind", "window") == "window" and "start_sec" in a and "end_sec" in a:
            w = {"start": _time_to_index(a["start_sec"], time_sec), "end": _time_to_index(a["end_sec"], time_sec), "label": a.get("label")}
            windows.append(w)
            if a.get("id"):
                named[a["id"]] = (w["start"], w["end"])
        elif a.get("kind") == "line" and "time_sec" in a:
            k = _time_to_index(a["time_sec"], time_sec)
            windows.append({"start": k, "end": k, "label": a.get("label")})
    if kw.get("show_cone"):
        window = kw.get("cone_window") or named.get("cone_window")
        regions.append({"kind": "cone", "axis": kw.get("cone_direction", "-R"), "half_angle_deg": float(kw.get("cone_half_angle_deg", 15.0)),
                        "extent": float(kw.get("cone_t_extent", 45.0)), "window": list(window) if window else None,
                        "label": f"Cone {kw.get('cone_direction', '-R')} ±{float(kw.get('cone_half_angle_deg', 15.0)):g}°"})
    if kw.get("show_horizontal_lines"):
        for h in (kw.get("horizontal_lines") or []):
            limits.append({"metric": "range", "value": float(h), "kind": "min", "label": f"{float(h):g} m"})
    if kw.get("show_time_lines"):
        for k in (kw.get("plot_time_lines") or []):
            k = max(0, min(int(k), n_time - 1))
            windows.append({"start": k, "end": k})
    return regions, limits, windows


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path)


def _run_plot_step(output_dir: Path, prefix: str, fn) -> list[str]:
    """Run one plotting step from the iteration plotters and save any figures it created."""
    created, saved = [], set()

    def flush():
        output_dir.mkdir(parents=True, exist_ok=True)
        for num in list(plt.get_fignums()):
            if num in saved:
                continue
            fig = plt.figure(num)
            path = output_dir / f"{prefix}_{len(created) + 1}.png"
            fig.savefig(path, dpi=130, bbox_inches="tight")
            created.append(str(path)); saved.add(num)

    original_show = plt.show
    plt.show = lambda *a, **k: flush()
    try:
        fn(); flush()
    finally:
        plt.show = original_show
        for num in saved:
            plt.close(num)
    return created


def render_standard_dashboard(
    test,
    sol,
    solver_log,
    output_dir,
    *,
    regions: list[dict] | None = None,
    limits: list[dict] | None = None,
    windows: list[dict] | None = None,
    time_unit: str = "orbits",
    planes: tuple[str, ...] = ("RT", "TN"),
    include_components: bool = True,
    include_iteration_figures: bool = True,
    include_slack_debug: bool = True,
    figs_subdir: str = "figs",
    # older keys, still accepted
    plot_time_lines: list[int] | None = None,
    time_annotations: list[dict] | None = None,
    horizontal_lines: list[float] | None = None,
    koz_radius: float = 20.0,
    r_gate: float = 35.0,
    show_koz: bool = False,
    show_gate: bool = False,
    show_time_lines: bool = False,
    show_horizontal_lines: bool = False,
    show_cone: bool = False,
    cone_window: tuple[int, int] | None = None,
    cone_half_angle_deg: float = 15.0,
    cone_t_extent: float = 45.0,
    cone_direction: str = "-R",
    keep_out_fill_color: str = S.KEEP_OUT,
    keep_out_edge_color: str = S.KEEP_OUT,
    gate_color: str = S.ALLOWED,
    gate_window_color: str = S.WINDOW,
) -> dict:
    """Render and save the run's standard figures. Returns a dict of figure paths by group."""
    output_dir = Path(output_dir)
    figs_dir = output_dir / figs_subdir
    figs_dir.mkdir(parents=True, exist_ok=True)
    S.apply()

    sol_current = _coerce_solution(sol)
    ocp = test.ocp
    tvec = np.asarray(ocp.tvec_sec, float)
    n_time = len(tvec)
    s = np.asarray(sol_current["s_opt"], float)
    a = np.asarray(sol_current["a_opt"], float)
    psi = np.asarray(ocp.psi, float)
    rtn = np.einsum("nij,nj->ni", psi, s)
    try:
        coast_t, _, coast_rtn = ocp.propagate_ct(s, a, tvec, n=50)
        coast_t, coast_rtn = np.asarray(coast_t, float), np.asarray(coast_rtn, float)
    except Exception:  # noqa: BLE001 - the node trajectory still draws
        coast_t, coast_rtn = tvec, rtn

    legacy = dict(show_koz=show_koz, koz_radius=koz_radius, show_gate=show_gate, r_gate=r_gate, time_annotations=time_annotations,
                  show_cone=show_cone, cone_window=cone_window, cone_direction=cone_direction, cone_half_angle_deg=cone_half_angle_deg,
                  cone_t_extent=cone_t_extent, show_horizontal_lines=show_horizontal_lines, horizontal_lines=horizontal_lines,
                  show_time_lines=show_time_lines, plot_time_lines=plot_time_lines)
    r2, l2, w2 = _translate_legacy(legacy, tvec, n_time)
    regions = list(regions or []) + r2
    limits = list(limits or []) + l2
    windows = list(windows or []) + w2
    sub = getattr(ocp, "SCVX_sub_problem", None)
    scenario_koz = getattr(sub, "scenario_koz", None) if sub is not None else None

    rf = F.RunFigures(tvec, rtn[:, :3], rtn[:, 3:6], a, coast_t, coast_rtn[:, :3], coast_rtn[:, 3:6],
                      period_sec=getattr(ocp, "period", None), regions=regions, limits=limits, windows=windows,
                      scenario_koz=scenario_koz, time_unit=time_unit)

    outputs: dict[str, Any] = {"figs_dir": str(figs_dir), "trajectory": [], "metrics": [], "diagnostics": [], "errors": []}
    for which in planes:
        try:
            outputs["trajectory"].append(_save(rf.plane(which), figs_dir / f"dashboard_plane_{which.lower()}.png"))
        except Exception as exc:  # noqa: BLE001
            outputs["errors"].append(f"plane {which}: {exc}"); plt.close("all")
    for name, fn in (("range", rf.range), ("speed", rf.speed), ("burns", rf.burns)):
        try:
            outputs["metrics"].append(_save(fn(), figs_dir / f"dashboard_{name}.png"))
        except Exception as exc:  # noqa: BLE001
            outputs["errors"].append(f"{name}: {exc}"); plt.close("all")
    if include_components:
        try:
            outputs["metrics"].append(_save(rf.components(), figs_dir / "dashboard_components.png"))
        except Exception as exc:  # noqa: BLE001
            outputs["errors"].append(f"components: {exc}"); plt.close("all")

    if include_iteration_figures:
        sols, skipped = _collect_iteration_history(sol_current, solver_log, n_time)
        outputs["skipped_lengths"] = skipped
        outputs["used_iteration_count"] = len(sols)
        if sols:
            plotter = constraint_materializer(sols[-1], tvec, test.oec, psi)
            koz_r = float(scenario_koz["radius_m"]) if scenario_koz else None
            outputs["diagnostics"] += _run_plot_step(figs_dir, "dashboard_iter_3d",
                                                     lambda: plotter.plot_3d_trajectory(sols=sols, every_n=1, show_koz=koz_r is not None, koz_radius=koz_r or 0.0))
            outputs["diagnostics"] += _run_plot_step(figs_dir, "dashboard_iter_subplots",
                                                     lambda: plotter.plot_subplots(sols=sols, every_n=1, horizontal_lines=None, plot_time_lines=None, time_annotations=None))
            outputs["diagnostics"] += _run_plot_step(figs_dir, "dashboard_fuel_iterations",
                                                     lambda: plotter.plot_fuel_over_iterations(sols=sols, every_n=1))
    if include_slack_debug:
        outputs["diagnostics"] += _run_plot_step(figs_dir, "dashboard_slack_debug", lambda: test.plot_slack_debug())
    return outputs
