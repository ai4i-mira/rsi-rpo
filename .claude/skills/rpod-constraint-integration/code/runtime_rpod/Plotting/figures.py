"""The run's standard figures, drawn from the solved trajectory in the house style (see style.py).

RunFigures takes the final iterate (node states, delta-v) plus the smooth coast between nodes, and the
scenario's overlays, and draws:
    plane("RT" | "TN" | "RN")   trajectory in a position plane with burns, markers and constraint geometry
    range()                     range to the target over time with keep-out / keep-in limits and windows
    speed()                     relative speed over time with speed limits
    burns()                     impulsive burns as a stem plot with any per-burn cap
    components()                R, T, N position and velocity small multiples

Overlays are plain dicts (from the scenario's plot_config "dashboard" entry):
    regions: [{"kind": "keep_out", "center": [R, T, N], "radius": r, "label": "...", "window": [i0, i1]},
              {"kind": "keep_in", "center": ..., "radius": r, "label": ..., "window": ...},
              {"kind": "waypoint", "center": ..., "radius": eps, "at": k, "label": ...},
              {"kind": "cone", "axis": "-T", "half_angle_deg": a, "extent": d, "window": [i0, i1], "label": ...},
              {"kind": "halfspace", "normal": "-T", "offset": d, "label": ...}]
    limits:  [{"metric": "range" | "speed" | "burn", "value": v, "kind": "min" | "max", "label": "...",
               "window": [i0, i1]}]        (speed and burn values in m/s; drawn in mm/s)
    windows: [{"start": i0, "end": i1, "label": "..."}]       shaded on the time plots
Windows are node indices (inclusive). Radii and offsets in metres.
"""
from __future__ import annotations

import numpy as np

from Plotting import style as S

AXES = {"R": 0, "T": 1, "N": 2}
PLANES = {"RT": (1, 0, "T, along-track (m)", "R, radial (m)"),
          "TN": (1, 2, "T, along-track (m)", "N, cross-track (m)"),
          "RN": (2, 0, "N, cross-track (m)", "R, radial (m)")}
BURN_FLOOR_MM_S = 1e-3  # smaller burns are not drawn


def _unit(axis):
    s = str(axis).strip().upper()
    sign = -1.0 if s.startswith("-") else 1.0
    v = np.zeros(3)
    v[AXES[s.lstrip("+-")]] = sign
    return v


def _circle(center, radius, ix, iy, n=240):
    th = np.linspace(0.0, 2.0 * np.pi, n)
    return center[ix] + radius * np.cos(th), center[iy] + radius * np.sin(th)


class RunFigures:
    def __init__(self, tvec_sec, pos, vel, dv, coast_t=None, coast_pos=None, coast_vel=None, period_sec=None,
                 regions=None, limits=None, windows=None, scenario_koz=None, time_unit="orbits"):
        self.t = np.asarray(tvec_sec, float)
        self.pos, self.vel, self.dv = (np.asarray(x, float) for x in (pos, vel, dv))
        self.n = len(self.t)
        has_coast = coast_t is not None and coast_pos is not None
        self.ct = np.asarray(coast_t, float) if has_coast else self.t
        self.cpos = np.asarray(coast_pos, float) if has_coast else self.pos
        self.cvel = np.asarray(coast_vel, float) if (has_coast and coast_vel is not None) else self.vel
        self.period = float(period_sec) if period_sec else None
        self.regions = list(regions or [])
        self.limits = list(limits or [])
        self.windows = list(windows or [])
        self.scenario_koz = scenario_koz  # {"radius_m", "last_step"} from the runtime, drawn on the range plot
        self.time_unit = time_unit if (self.period or time_unit != "orbits") else "hours"
        self.dv_mm = np.linalg.norm(self.dv, axis=1) * 1e3
        self.burn = self.dv_mm > BURN_FLOOR_MM_S

    # --- time axis -------------------------------------------------------------------------
    def tx(self, t_sec):
        t_sec = np.asarray(t_sec, float)
        if self.time_unit == "orbits":
            return t_sec / self.period
        if self.time_unit == "hours":
            return t_sec / 3600.0
        return t_sec

    @property
    def time_label(self):
        return {"orbits": "Time (orbits)", "hours": "Time (hours)"}.get(self.time_unit, "Time (s)")

    def _idx_window(self, w):
        if w is None:
            return 0, self.n - 1
        i0, i1 = int(w[0]), int(w[1])
        return max(0, min(i0, i1)), min(self.n - 1, max(i0, i1))

    def _shade_windows(self, ax):
        seen = set()
        for w in self.windows:
            i0, i1 = self._idx_window((w.get("start", 0), w.get("end", self.n - 1)))
            label = w.get("label")
            S.shade_window(ax, self.tx(self.t[i0]), self.tx(self.t[i1]), label=label if label and label not in seen else None)
            if label:
                seen.add(label)

    def _limits_for(self, metric):
        return [l for l in self.limits if l.get("metric") == metric]

    def _draw_limit(self, ax, lim, scale=1.0, unit=""):
        i0, i1 = self._idx_window(lim.get("window"))
        y = float(lim["value"]) * scale
        label = lim.get("label") or f"{'min' if lim.get('kind') == 'min' else 'limit'} {y:g}{unit}"
        span = None if (i0 == 0 and i1 == self.n - 1) else (self.tx(self.t[i0]), self.tx(self.t[i1]))
        S.limit_line(ax, y, label=label, keep_out=True, span=span)
        if span is not None:
            S.shade_window(ax, *span)

    # --- planes ------------------------------------------------------------------------------
    def plane(self, which="RT"):
        ix, iy, xl, yl = PLANES[which]
        fig, ax = S.figure(S.PLANE_SIZE)
        handles = []
        for reg in self.regions:
            h = self._draw_region(ax, reg, ix, iy)
            if h is not None:
                handles.append(h)
        ax.plot(self.cpos[:, ix], self.cpos[:, iy], color=S.TRAJECTORY, lw=1.5, zorder=10)
        handles.insert(0, S.line_handle(S.TRAJECTORY, "Trajectory", lw=1.5))
        if self.burn.any():
            S.burn_markers(ax, self.pos[self.burn, ix], self.pos[self.burn, iy])
            handles.insert(1, S.line_handle(S.BURN, "Burn", ls="none", marker="o", mfc="white"))
        S.start_marker(ax, self.pos[0, ix], self.pos[0, iy])
        S.goal_marker(ax, self.pos[-1, ix], self.pos[-1, iy])
        S.target_marker(ax, 0.0, 0.0)
        S.label_point(ax, (self.pos[0, ix], self.pos[0, iy]), "start")
        S.label_point(ax, (self.pos[-1, ix], self.pos[-1, iy]), "end")
        S.label_point(ax, (0.0, 0.0), "target", dy=-12)
        S.plane(ax, xl, yl)
        ax.set_title(f"Trajectory in the {which[0]}–{which[1]} plane")
        S.legend(ax, handles, loc="best")
        fig.tight_layout(pad=0.4)
        return fig

    def _draw_region(self, ax, reg, ix, iy):
        kind = reg.get("kind", "keep_out")
        label = reg.get("label")
        if kind in ("keep_out", "keep_in", "waypoint"):
            c = np.asarray(reg.get("center", [0.0, 0.0, 0.0]), float)
            r = float(reg["radius"])
            color = S.KEEP_OUT if kind == "keep_out" else S.ALLOWED
            x, y = _circle(c, r, ix, iy)
            ax.fill(x, y, color=color, alpha=S.REGION_ALPHA, zorder=2, lw=0)
            ax.plot(x, y, color=color, lw=1.0, ls="--" if kind == "keep_out" else "-", zorder=3)
            if kind == "waypoint" and reg.get("at") is not None:
                k = int(reg["at"])
                ax.scatter([self.pos[k, ix]], [self.pos[k, iy]], s=28, marker="D", color=color, edgecolor="white", lw=0.6, zorder=22)
            if label:
                S.label_region(ax, (c[ix], c[iy] + r), label, color)  # above the circle, clear of the trajectory
            return S.region_handle(color, label or {"keep_out": "Keep-out", "keep_in": "Keep-in", "waypoint": "Waypoint"}[kind])
        if kind == "cone":
            axis = _unit(reg.get("axis", "-T"))
            ax_x, ax_y = axis[ix], axis[iy]
            half = np.deg2rad(float(reg.get("half_angle_deg", 15.0)))
            extent = float(reg.get("extent", np.abs(self.pos[:, [ix, iy]]).max()))
            color = S.ALLOWED
            if abs(ax_x) < 1e-9 and abs(ax_y) < 1e-9:  # axis normal to this plane: footprint circle
                rad = extent * np.tan(half)
                x, y = _circle(np.zeros(3), rad, ix, iy)
                ax.fill(x, y, color=color, alpha=S.REGION_ALPHA, zorder=2, lw=0)
                ax.plot(x, y, color=color, lw=1.0, zorder=3)
            else:
                a2 = np.array([ax_x, ax_y]); a2 /= np.linalg.norm(a2)
                perp = np.array([-a2[1], a2[0]])
                d1, d2 = np.cos(half) * a2 + np.sin(half) * perp, np.cos(half) * a2 - np.sin(half) * perp
                poly = np.vstack([[0.0, 0.0], extent * d1, extent * d2])
                ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=S.REGION_ALPHA, zorder=2, lw=0)
                ax.plot([0, extent * d1[0]], [0, extent * d1[1]], color=color, lw=1.0, zorder=3)
                ax.plot([0, extent * d2[0]], [0, extent * d2[1]], color=color, lw=1.0, zorder=3)
                if label:  # at the wedge's outer corner on its upper edge, outside the fill
                    up = d1 if d1[1] >= d2[1] else d2
                    corner = extent * up
                    S.label_region(ax, (corner[0], corner[1]), label, color, dx=0, dy=4,
                                   ha="left" if up[0] >= 0 else "right")
            return S.region_handle(color, label or f"Cone {reg.get('axis', '-T')} ±{np.rad2deg(half):.0f}°")
        if kind == "halfspace":
            nv = _unit(reg.get("normal", "-T"))
            d = float(reg.get("offset", 0.0))
            nx, ny = nv[ix], nv[iy]
            if abs(nx) < 1e-9 and abs(ny) < 1e-9:
                return None  # boundary plane is parallel to this plot plane
            color = S.KEEP_OUT
            x0, x1 = ax.get_xlim() if ax.has_data() else (self.cpos[:, ix].min(), self.cpos[:, ix].max())
            y0, y1 = ax.get_ylim() if ax.has_data() else (self.cpos[:, iy].min(), self.cpos[:, iy].max())
            pad = 0.6 * max(x1 - x0, y1 - y0, 1.0)
            xs = np.linspace(x0 - pad, x1 + pad, 2)
            if abs(ny) > 1e-9:  # boundary: nx*x + ny*y = d ; forbidden side: n.r < d
                yb = (d - nx * xs) / ny
                lo = y0 - pad
                ax.fill_between(xs, lo if ny > 0 else y1 + pad, yb, color=color, alpha=S.REGION_ALPHA, zorder=2, lw=0)
                ax.plot(xs, yb, color=color, lw=1.0, ls="--", zorder=3)
            else:
                xb = d / nx
                ys = np.array([y0 - pad, y1 + pad])
                ax.fill_betweenx(ys, x0 - pad if nx > 0 else x1 + pad, xb, color=color, alpha=S.REGION_ALPHA, zorder=2, lw=0)
                ax.plot([xb, xb], ys, color=color, lw=1.0, ls="--", zorder=3)
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
            return S.region_handle(color, label or "Forbidden side")
        return None

    # --- time plots --------------------------------------------------------------------------
    def range(self):
        fig, ax = S.figure(S.WIDE_SIZE)
        self._shade_windows(ax)
        rng_c = np.linalg.norm(self.cpos[:, :3], axis=1)
        ax.plot(self.tx(self.ct), rng_c, color=S.TRAJECTORY, lw=1.5, zorder=5, label="Range to target")
        handles = [S.line_handle(S.TRAJECTORY, "Range to target", lw=1.5)]
        for lim in self._limits_for("range"):
            self._draw_limit(ax, lim, unit=" m")
        for reg in self.regions:  # keep-outs / keep-ins centred on the target are range limits too
            c = np.asarray(reg.get("center", [0, 0, 0]), float)
            if reg.get("kind") in ("keep_out", "keep_in") and not np.any(c):
                self._draw_limit(ax, {"value": reg["radius"], "window": reg.get("window"), "kind": "min" if reg["kind"] == "keep_out" else "max",
                                      "label": reg.get("label") or f"{'Keep-out' if reg['kind'] == 'keep_out' else 'Keep-in'} {float(reg['radius']):g} m"}, unit=" m")
        if self.scenario_koz and float(self.scenario_koz.get("radius_m", 0)) > 0:
            k = int(self.scenario_koz.get("last_step", self.n - 1))
            r = float(self.scenario_koz["radius_m"])
            ax.plot([self.tx(self.t[0]), self.tx(self.t[k])], [r, r], color=S.MUTED, ls=":", lw=1.0, zorder=3)
            handles.append(S.line_handle(S.MUTED, f"Scenario keep-out {r:g} m", ls=":", lw=1.0))
        h2, _ = ax.get_legend_handles_labels()
        handles += [h for h in h2 if h.get_label() not in ("Range to target",) and not h.get_label().startswith("_")]
        ax.set_ylim(bottom=0)
        ax.set_xlim(self.tx(self.t[0]), self.tx(self.t[-1]))
        S.finish(ax, "Range to target", self.time_label, "Range (m)")
        S.legend(ax, handles, loc="best")
        fig.tight_layout(pad=0.4)
        return fig

    def speed(self):
        fig, ax = S.figure(S.WIDE_SIZE)
        self._shade_windows(ax)
        sp = np.linalg.norm(self.cvel[:, :3], axis=1) * 1e3
        ax.plot(self.tx(self.ct), sp, color=S.TRAJECTORY, lw=1.5, zorder=5, label="Relative speed")
        for lim in self._limits_for("speed"):
            self._draw_limit(ax, lim, scale=1e3, unit=" mm/s")
        ax.set_ylim(bottom=0)
        ax.set_xlim(self.tx(self.t[0]), self.tx(self.t[-1]))
        S.finish(ax, "Relative speed", self.time_label, "Speed (mm/s)")
        S.legend(ax, loc="best")
        fig.tight_layout(pad=0.4)
        return fig

    def burns(self):
        fig, ax = S.figure(S.WIDE_SIZE)
        self._shade_windows(ax)
        if self.burn.any():
            ml, sl, bl = ax.stem(self.tx(self.t[self.burn]), self.dv_mm[self.burn], basefmt=" ")
            import matplotlib.pyplot as plt
            plt.setp(sl, color=S.TRAJECTORY, linewidth=1.2); plt.setp(ml, color=S.TRAJECTORY, markersize=3.5)
        handles = [S.line_handle(S.TRAJECTORY, "Burn", marker="o", lw=1.2)]
        for lim in self._limits_for("burn"):
            self._draw_limit(ax, lim, scale=1e3, unit=" mm/s")
        h2, _ = ax.get_legend_handles_labels()
        handles += [h for h in h2 if not h.get_label().startswith("_")]
        top = max(self.dv_mm.max() * 1.25, 1e-3)
        for lim in self._limits_for("burn"):
            top = max(top, float(lim["value"]) * 1e3 * 1.3)
        ax.set_ylim(0, top)
        ax.set_xlim(self.tx(self.t[0]) - 0.02 * (self.tx(self.t[-1]) - self.tx(self.t[0])), self.tx(self.t[-1]))
        total = self.dv_mm.sum()
        S.finish(ax, f"Impulsive maneuvers (total {total:.1f} mm/s, {int(self.burn.sum())} burns)", self.time_label, r"$\|\Delta v_k\|$ (mm/s)")
        S.legend(ax, handles, loc="upper center", ncol=len(handles))
        fig.tight_layout(pad=0.4)
        return fig

    def components(self):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=S.SMALL_MULTIPLES_SIZE, sharex=True)
        names = ["R, radial", "T, along-track", "N, cross-track"]
        for i in range(3):
            ax = axes[0, i]
            self._shade_windows(ax)
            ax.plot(self.tx(self.ct), self.cpos[:, i], color=S.TRAJECTORY, lw=1.3)
            ax.axhline(0, color=S.MUTED, lw=0.7)
            S.finish(ax, names[i], ylabel="Position (m)" if i == 0 else None)
            ax = axes[1, i]
            self._shade_windows(ax)
            ax.plot(self.tx(self.ct), self.cvel[:, i] * 1e3, color=S.TRAJECTORY, lw=1.3)
            ax.axhline(0, color=S.MUTED, lw=0.7)
            S.finish(ax, None, xlabel=self.time_label, ylabel="Velocity (mm/s)" if i == 0 else None)
        for ax in axes.ravel():
            ax.set_xlim(self.tx(self.t[0]), self.tx(self.t[-1]))
        fig.suptitle("RTN position and velocity", y=0.995)
        fig.tight_layout(pad=0.5)
        return fig


def metric_figure(t_sec, values, *, title, ylabel, period_sec=None, limit=None, limit_label=None, keep_out=True,
                  window=None, window_label=None, log=False, label=None):
    """One metric over time with an optional limit and active window, for scenario-specific figures.

    t_sec: node or coast times; values: the metric; limit in the metric's units; window = (t0_sec, t1_sec);
    label: legend entry for the curve (none by default: the title says what it is).
    Returns (fig, ax); the caller saves it.
    """
    fig, ax = S.figure(S.WIDE_SIZE)
    tx = (lambda s: np.asarray(s, float) / period_sec) if period_sec else (lambda s: np.asarray(s, float) / 3600.0)
    if window is not None:
        S.shade_window(ax, tx(window[0]), tx(window[1]), label=window_label)
    ax.plot(tx(t_sec), values, color=S.TRAJECTORY, lw=1.5, zorder=5, label=label)
    if limit is not None:
        span = None if window is None else (tx(window[0]), tx(window[1]))
        S.limit_line(ax, limit, label=limit_label or f"limit {limit:g}", keep_out=keep_out, span=span)
    if log:
        ax.set_yscale("log")
    ax.set_xlim(tx(t_sec)[0], tx(t_sec)[-1])
    S.finish(ax, title, "Time (orbits)" if period_sec else "Time (hours)", ylabel)
    S.legend(ax, loc="best")
    fig.tight_layout(pad=0.4)
    return fig, ax
