import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from Plotting import style as S


def _normalize_window(window, n_state):
        if window is None:
                return None
        if not isinstance(window, (tuple, list)) or len(window) != 2:
                raise ValueError("Window must be a tuple/list with two indices: (start, end).")
        a = int(np.clip(window[0], 0, n_state - 1))
        b = int(np.clip(window[1], 0, n_state - 1))
        if b < a:
                a, b = b, a
        return (a, b)



def _finish_plane(ax, min_ratio=0.45, legend_fontsize=8):
        """Equal axis scales, but never a thin strip: the short axis spans at least
        min_ratio of the long one. The legend goes below the plot so it cannot cover the data."""
        ax.autoscale_view()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        xs, ys = x1 - x0, y1 - y0
        if ys < min_ratio * xs:
                yc, half = 0.5 * (y0 + y1), 0.5 * min_ratio * xs
                ax.set_ylim(yc - half, yc + half)
        elif xs < min_ratio * ys:
                xc, half = 0.5 * (x0 + x1), 0.5 * min_ratio * ys
                ax.set_xlim(xc - half, xc + half)
        ax.set_aspect("equal", adjustable="box")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
                ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                          ncol=min(len(handles), 4), fontsize=legend_fontsize, frameon=False)

def _normalize_time_window(window, time_sec):
        if window is None:
                return None
        if not isinstance(window, (tuple, list)) or len(window) != 2:
                raise ValueError("Time window must be a tuple/list with two times: (start_sec, end_sec).")

        time_arr = np.asarray(time_sec, dtype=float).reshape(-1)
        if time_arr.size == 0:
                return None

        start_sec = float(window[0])
        end_sec = float(window[1])
        if end_sec < start_sec:
                start_sec, end_sec = end_sec, start_sec

        mask = (time_arr >= start_sec) & (time_arr <= end_sec)
        if not np.any(mask):
                return None

        idx = np.where(mask)[0]
        return (int(idx[0]), int(idx[-1]))


CONE_DIRECTIONS = ("+T", "-T", "+R", "-R", "+N", "-N")


def _cone_direction(cone_direction):
        """Normalize cone_direction: the side of the target the cone opens toward."""
        key = str(cone_direction).strip().upper()
        direction = {"POSITIVE": "+T", "NEGATIVE": "-T"}.get(key, key)
        if direction not in CONE_DIRECTIONS:
                raise ValueError(f"cone_direction must be one of: {', '.join(repr(d) for d in CONE_DIRECTIONS)}.")
        return direction


def _draw_cone_wedge(ax, axis, half_angle, extent, cone_color, label):
        """Cone cut by a plane containing its axis: a wedge from the target along axis (plot x, y)."""
        axis = np.asarray(axis, dtype=float)
        perp = np.array([-axis[1], axis[0]])
        angle = np.deg2rad(half_angle)
        d1 = np.cos(angle) * axis + np.sin(angle) * perp
        d2 = np.cos(angle) * axis - np.sin(angle) * perp
        s = np.linspace(0.0, extent, 120)
        b1 = s[:, None] * d1[None, :]
        b2 = s[:, None] * d2[None, :]
        center = s[:, None] * axis[None, :]
        poly = np.vstack([np.array([[0.0, 0.0]]), b1, b2[::-1], np.array([[0.0, 0.0]])])
        ax.fill(poly[:, 0], poly[:, 1], color=cone_color, alpha=0.14, zorder=1, label=label)
        ax.plot(b1[:, 0], b1[:, 1], color=cone_color, lw=1.1, ls='-.', alpha=0.85)
        ax.plot(b2[:, 0], b2[:, 1], color=cone_color, lw=1.1, ls='-.', alpha=0.85)
        ax.plot(center[:, 0], center[:, 1], color=cone_color, lw=0.9, ls=':', alpha=0.85)


def _draw_cone_footprint(ax, half_angle, extent, cone_color, direction):
        """Cone whose axis is normal to the plot plane: its cross-section at the plotted extent."""
        radius = extent * np.tan(np.deg2rad(half_angle))
        theta = np.linspace(0.0, 2.0 * np.pi, 200)
        ax.fill(radius * np.cos(theta), radius * np.sin(theta), color=cone_color, alpha=0.14, zorder=1,
                label=f"Cone {direction} footprint +/-{half_angle:.0f} deg")
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color=cone_color, lw=1.1, ls='-.', alpha=0.85)


def _draw_rt_cone(ax, *, show_cone, cone_half_angle_deg, cone_t_extent, cone_direction, cone_color):
        """Approach cone on the R-T plane (x = T, y = R)."""
        if not show_cone:
                return
        half_angle = float(cone_half_angle_deg)
        extent = abs(float(cone_t_extent))
        if extent <= 0.0 or half_angle <= 0.0:
                return
        direction = _cone_direction(cone_direction)
        if direction in ("+N", "-N"):
                _draw_cone_footprint(ax, half_angle, extent, cone_color, direction)
                return
        axis = {"+T": (1.0, 0.0), "-T": (-1.0, 0.0), "+R": (0.0, 1.0), "-R": (0.0, -1.0)}[direction]
        _draw_cone_wedge(ax, axis, half_angle, extent, cone_color, f"Cone {direction} +/-{half_angle:.0f} deg")


def _draw_tn_cone(ax, *, show_cone, cone_half_angle_deg, cone_t_extent, cone_direction, cone_color):
        """Approach cone on the T-N plane (x = T, y = N)."""
        if not show_cone:
                return
        half_angle = float(cone_half_angle_deg)
        extent = abs(float(cone_t_extent))
        if extent <= 0.0 or half_angle <= 0.0:
                return
        direction = _cone_direction(cone_direction)
        if direction in ("+R", "-R"):
                _draw_cone_footprint(ax, half_angle, extent, cone_color, direction)
                return
        axis = {"+T": (1.0, 0.0), "-T": (-1.0, 0.0), "+N": (0.0, 1.0), "-N": (0.0, -1.0)}[direction]
        _draw_cone_wedge(ax, axis, half_angle, extent, cone_color, f"Cone {direction} +/-{half_angle:.0f} deg")


def plot_pretty_trajectory_dashboard(
        x_traj,
        u_traj,
        dt,
        *,
        r_ko=15.0,
        r_gate=None,
        t_a=None,
        t_b=None,
        vr_max=None,
        u_max=None,
        time_sec=None,
        title='RPOD Trajectory - SCvx',
        save_path=None,
        show=True,
        individual=False,
        show_cone=False,
        cone_half_angle_deg=20.0,
        cone_t_extent=80.0,
        cone_direction='negative',
        cone_color=S.ALLOWED,
        cone_window=None,
        keep_out_fill_color=S.KEEP_OUT,
        keep_out_edge_color=S.KEEP_OUT,
        gate_color=S.ALLOWED,
        gate_window_color=S.WINDOW,
):
        """Render a compact dark-theme RPOD dashboard (RT, RN, velocity, control)."""
        x_traj = np.asarray(x_traj, dtype=float)
        u_traj = np.asarray(u_traj, dtype=float)

        if x_traj.ndim != 2 or x_traj.shape[1] < 6:
                raise ValueError("x_traj must be a (N, 6+) array in RTN state form.")
        if u_traj.ndim != 2 or u_traj.shape[1] < 3:
                raise ValueError("u_traj must be a (Nu, 3+) array of control inputs.")
        if dt is None or float(dt) <= 0.0:
                raise ValueError("dt must be positive.")

        n_state = x_traj.shape[0]
        if n_state < 2:
                raise ValueError("x_traj must contain at least two states.")

        if time_sec is None:
                time_sec = np.arange(n_state, dtype=float) * float(dt)
        else:
                time_sec = np.asarray(time_sec, dtype=float).reshape(-1)
                if time_sec.size != n_state:
                        raise ValueError("time_sec length must match x_traj length.")

        gate_window = _normalize_window((t_a, t_b), n_state) if (t_a is not None and t_b is not None) else None
        cone_window = _normalize_time_window(cone_window, time_sec)

        if individual:
                return _plot_pretty_trajectory_individual(
                        x_traj,
                        u_traj,
                        dt,
                        r_ko=r_ko,
                        r_gate=r_gate,
                        gate_window=gate_window,
                        vr_max=vr_max,
                        u_max=u_max,
                        time_sec=time_sec,
                        title=title,
                        save_path=save_path,
                        show=show,
                        show_cone=show_cone,
                        cone_half_angle_deg=cone_half_angle_deg,
                        cone_t_extent=cone_t_extent,
                        cone_direction=cone_direction,
                        cone_color=cone_color,
                        cone_window=cone_window,
                        keep_out_fill_color=keep_out_fill_color,
                        keep_out_edge_color=keep_out_edge_color,
                        gate_color=gate_color,
                        gate_window_color=gate_window_color,
                )

        r = x_traj[:, 0]
        t = x_traj[:, 1]
        n_ = x_traj[:, 2]
        vr_ = x_traj[:, 3]
        vt = x_traj[:, 4]
        vn = x_traj[:, 5]

        vr_limit = None if vr_max is None else max(float(vr_max), 1e-9)
        u_limit = None if u_max is None else max(float(u_max), 1e-9)

        fig = plt.figure(figsize=(14, 9))
        fig.patch.set_facecolor(S.FIG_BG)
        gs = GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

        ax_rt = fig.add_subplot(gs[0:2, 0])
        ax_rn = fig.add_subplot(gs[0:2, 1])
        ax_vel = fig.add_subplot(gs[2, 0])
        ax_u = fig.add_subplot(gs[2, 1])

        for ax in (ax_rt, ax_rn, ax_vel, ax_u):
                ax.set_facecolor(S.SURFACE)
                ax.tick_params(colors=S.INK2)
                for spine in ax.spines.values():
                        spine.set_color(S.GRID)

        cmap = S.SEQUENTIAL
        n_seg = n_state - 1
        colors = cmap(np.linspace(0.0, 1.0, n_seg))

        ax = ax_rt
        for k in range(n_seg):
                ax.plot(t[k:k + 2], r[k:k + 2], color=colors[k], lw=2.5)

        ax.scatter(t[0], r[0], color=S.START, edgecolor='white', s=80, zorder=5, marker='o', label='Start')
        ax.scatter(t[-1], r[-1], color=S.GOAL, edgecolor='white', s=80, zorder=5, marker='s', label='End')
        ax.scatter(0, 0, color=S.TARGET, edgecolor='white', s=140, zorder=6, marker='*', label='Target')

        _draw_rt_cone(
                ax,
                show_cone=show_cone,
                cone_half_angle_deg=cone_half_angle_deg,
                cone_t_extent=cone_t_extent,
                cone_direction=cone_direction,
                cone_color=cone_color,
        )

        theta = np.linspace(0, 2 * np.pi, 200)
        if r_ko is not None and float(r_ko) > 0.0:
                ax.fill(r_ko * np.sin(theta), r_ko * np.cos(theta),
                                color=keep_out_fill_color, alpha=0.15, label=f'Keep-out {r_ko}m')
                ax.plot(r_ko * np.sin(theta), r_ko * np.cos(theta),
                                color=keep_out_edge_color, lw=1.2, ls='--')

        if r_gate is not None:
                ax.plot(r_gate * np.sin(theta), r_gate * np.cos(theta),
                                color=gate_color, lw=1.0, ls=':', alpha=0.6, label=f'Gate {r_gate}m')

        if gate_window is not None:
                g0, g1 = gate_window
                ax.scatter(t[g0:g1 + 1], r[g0:g1 + 1],
                                   color=gate_window_color, s=30, zorder=4, label=f'Gate window [{g0},{g1}]')

        if cone_window is not None:
                c0, c1 = cone_window
                ax.scatter(
                        t[c0:c1 + 1],
                        r[c0:c1 + 1],
                        color=cone_color,
                        edgecolor=S.INK2,
                        linewidth=0.4,
                        s=36,
                        zorder=5,
                        label=f'Cone window [{c0},{c1}]',
                )

        ax.set_xlabel('T (along-track) m', color=S.INK2)
        ax.set_ylabel('R (radial) m', color=S.INK2)
        ax.set_title('R-T Plane', color=S.INK)
        ax.grid(True, alpha=0.25)
        _finish_plane(ax, legend_fontsize=7)

        ax = ax_rn
        for k in range(n_seg):
                ax.plot(t[k:k + 2], n_[k:k + 2], color=colors[k], lw=2.5)
        ax.scatter(t[0], n_[0], color=S.START, edgecolor='white', s=80, zorder=5, marker='o')
        ax.scatter(t[-1], n_[-1], color=S.GOAL, edgecolor='white', s=80, zorder=5, marker='s')
        ax.scatter(0, 0, color=S.TARGET, edgecolor='white', s=140, zorder=6, marker='*')

        _draw_tn_cone(
                ax,
                show_cone=show_cone,
                cone_half_angle_deg=cone_half_angle_deg,
                cone_t_extent=cone_t_extent,
                cone_direction=cone_direction,
                cone_color=cone_color,
        )

        if r_ko is not None and float(r_ko) > 0.0:
                ax.fill(r_ko * np.cos(theta), r_ko * np.sin(theta),
                                color=keep_out_fill_color, alpha=0.15)
                ax.plot(r_ko * np.cos(theta), r_ko * np.sin(theta),
                                color=keep_out_edge_color, lw=1.2, ls='--')
        if cone_window is not None:
                c0, c1 = cone_window
                ax.scatter(
                        t[c0:c1 + 1],
                        n_[c0:c1 + 1],
                        color=cone_color,
                        edgecolor=S.INK2,
                        linewidth=0.4,
                        s=36,
                        zorder=5,
                        label=f'Cone window [{c0},{c1}]',
                )
        ax.set_xlabel('T (along-track) m', color=S.INK2)
        ax.set_ylabel('N (cross-track) m', color=S.INK2)
        ax.set_title('T-N Plane', color=S.INK)
        ax.grid(True, alpha=0.25)
        _finish_plane(ax, legend_fontsize=7)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, time_sec[-1] / 60.0))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=[ax_rt, ax_rn], shrink=0.6, pad=0.02)
        cbar.set_label('Time (min)', color=S.INK2)
        cbar.ax.tick_params(colors=S.INK2)

        time_min = time_sec / 60.0
        ax = ax_vel
        ax.plot(time_min, vr_, color=S.RTN[0], label='v_r (radial)', lw=1.8)
        ax.plot(time_min, vt, color=S.RTN[1], label='v_t (along-track)', lw=1.8)
        ax.plot(time_min, vn, color=S.RTN[2], label='v_n (cross-track)', lw=1.8)
        if vr_limit is not None:
                ax.axhline(vr_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8)
                ax.axhline(-vr_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8, label=f'+/-{vr_limit:.3g} limit')
        if gate_window is not None:
                g0, g1 = gate_window
                ax.axvspan(time_sec[g0] / 60.0, time_sec[g1] / 60.0,
                                   alpha=0.12, color=gate_window_color, label='Gate window')
        ax.set_xlabel('Time (min)', color=S.INK2)
        ax.set_ylabel('Velocity (m/s)', color=S.INK2)
        ax.set_title('Velocity Components', color=S.INK)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.25)

        ax = ax_u
        nu = u_traj.shape[0]
        t_ctrl = (np.arange(nu, dtype=float) + 0.5) * float(dt) / 60.0
        ax.step(t_ctrl, u_traj[:, 0], color=S.RTN[0], where='mid', label='u_r', lw=1.8)
        ax.step(t_ctrl, u_traj[:, 1], color=S.RTN[1], where='mid', label='u_t', lw=1.8)
        ax.step(t_ctrl, u_traj[:, 2], color=S.RTN[2], where='mid', label='u_n', lw=1.8)
        if u_limit is not None:
                ax.axhline(u_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8, label=f'+/-{u_limit:.3g} limit')
                ax.axhline(-u_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8)
        if gate_window is not None:
                g0, g1 = gate_window
                ax.axvspan(time_sec[g0] / 60.0, time_sec[g1] / 60.0, alpha=0.12, color=gate_window_color)
        ax.set_xlabel('Time (min)', color=S.INK2)
        ax.set_ylabel('Acceleration (m/s^2)', color=S.INK2)
        ax.set_title('Control Inputs', color=S.INK)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.25)

        fig.suptitle(title, color=S.INK, fontsize=13)

        if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
                print(f"Saved {save_path}")

        if show:
                plt.show()

        return fig, {
                'ax_rt': ax_rt,
                'ax_rn': ax_rn,
                'ax_vel': ax_vel,
                'ax_u': ax_u,
        }


def _plot_pretty_trajectory_individual(
        x_traj,
        u_traj,
        dt,
        *,
        r_ko,
        r_gate,
        gate_window,
        vr_max,
        u_max,
        time_sec,
        title,
        save_path,
        show,
        show_cone,
        cone_half_angle_deg,
        cone_t_extent,
        cone_direction,
        cone_color,
        cone_window,
        keep_out_fill_color,
        keep_out_edge_color,
        gate_color,
        gate_window_color,
):
        r = x_traj[:, 0]
        t = x_traj[:, 1]
        n_ = x_traj[:, 2]
        vr_ = x_traj[:, 3]
        vt = x_traj[:, 4]
        vn = x_traj[:, 5]

        vr_limit = None if vr_max is None else max(float(vr_max), 1e-9)
        u_limit = None if u_max is None else max(float(u_max), 1e-9)

        base = None
        ext = None
        if save_path:
                dot = save_path.rfind('.')
                if dot > 0:
                        base = save_path[:dot]
                        ext = save_path[dot:]
                else:
                        base = save_path
                        ext = '.png'

        figs = {}
        theta = np.linspace(0, 2 * np.pi, 200)
        n_seg = max(x_traj.shape[0] - 1, 0)
        cmap = S.SEQUENTIAL
        colors = cmap(np.linspace(0.0, 1.0, n_seg)) if n_seg > 0 else []

        # R-T
        fig_rt, ax_rt = plt.subplots(figsize=(10.5, 7.5))
        fig_rt.patch.set_facecolor(S.FIG_BG)
        ax_rt.set_facecolor(S.SURFACE)
        for k in range(n_seg):
                ax_rt.plot(t[k:k + 2], r[k:k + 2], color=colors[k], lw=2.5)
        ax_rt.scatter(t[0], r[0], color=S.START, edgecolor='white', s=80, zorder=5, marker='o', label='Start')
        ax_rt.scatter(t[-1], r[-1], color=S.GOAL, edgecolor='white', s=80, zorder=5, marker='s', label='End')
        ax_rt.scatter(0, 0, color=S.TARGET, edgecolor='white', s=140, zorder=6, marker='*', label='Target')

        _draw_rt_cone(
                ax_rt,
                show_cone=show_cone,
                cone_half_angle_deg=cone_half_angle_deg,
                cone_t_extent=cone_t_extent,
                cone_direction=cone_direction,
                cone_color=cone_color,
        )

        if r_ko is not None and float(r_ko) > 0.0:
                ax_rt.fill(r_ko * np.sin(theta), r_ko * np.cos(theta), color=keep_out_fill_color, alpha=0.15, label=f'Keep-out {r_ko}m')
                ax_rt.plot(r_ko * np.sin(theta), r_ko * np.cos(theta), color=keep_out_edge_color, lw=1.2, ls='--')
        if r_gate is not None:
                ax_rt.plot(r_gate * np.sin(theta), r_gate * np.cos(theta), color=gate_color, lw=1.0, ls=':', alpha=0.6, label=f'Gate {r_gate}m')
        if gate_window is not None:
                g0, g1 = gate_window
                ax_rt.scatter(t[g0:g1 + 1], r[g0:g1 + 1], color=gate_window_color, s=30, zorder=4, label=f'Gate window [{g0},{g1}]')
        if cone_window is not None:
                c0, c1 = cone_window
                ax_rt.scatter(
                        t[c0:c1 + 1],
                        r[c0:c1 + 1],
                        color=cone_color,
                        edgecolor=S.INK2,
                        linewidth=0.4,
                        s=36,
                        zorder=5,
                        label=f'Cone window [{c0},{c1}]',
                )
        ax_rt.set_title(f'{title}: R-T Plane', color=S.INK)
        ax_rt.set_xlabel('T (along-track) m', color=S.INK2)
        ax_rt.set_ylabel('R (radial) m', color=S.INK2)
        ax_rt.tick_params(colors=S.INK2)
        ax_rt.grid(True, alpha=0.25)
        _finish_plane(ax_rt)
        figs['rt'] = fig_rt

        # T-N
        fig_rn, ax_rn = plt.subplots(figsize=(7.5, 6.2))
        fig_rn.patch.set_facecolor(S.FIG_BG)
        ax_rn.set_facecolor(S.SURFACE)
        for k in range(n_seg):
                ax_rn.plot(t[k:k + 2], n_[k:k + 2], color=colors[k], lw=2.5)
        ax_rn.scatter(t[0], n_[0], color=S.START, edgecolor='white', s=80, zorder=5, marker='o', label='Start')
        ax_rn.scatter(t[-1], n_[-1], color=S.GOAL, edgecolor='white', s=80, zorder=5, marker='s', label='End')
        ax_rn.scatter(0, 0, color=S.TARGET, edgecolor='white', s=140, zorder=6, marker='*', label='Target')
        _draw_tn_cone(
                ax_rn,
                show_cone=show_cone,
                cone_half_angle_deg=cone_half_angle_deg,
                cone_t_extent=cone_t_extent,
                cone_direction=cone_direction,
                cone_color=cone_color,
        )
        if r_ko is not None and float(r_ko) > 0.0:
                ax_rn.fill(r_ko * np.cos(theta), r_ko * np.sin(theta), color=keep_out_fill_color, alpha=0.15, label=f'Keep-out {r_ko}m')
                ax_rn.plot(r_ko * np.cos(theta), r_ko * np.sin(theta), color=keep_out_edge_color, lw=1.2, ls='--')
        if cone_window is not None:
                c0, c1 = cone_window
                ax_rn.scatter(
                        t[c0:c1 + 1],
                        n_[c0:c1 + 1],
                        color=cone_color,
                        edgecolor=S.INK2,
                        linewidth=0.4,
                        s=36,
                        zorder=5,
                        label=f'Cone window [{c0},{c1}]',
                )
        ax_rn.set_title(f'{title}: T-N Plane', color=S.INK)
        ax_rn.set_xlabel('T (along-track) m', color=S.INK2)
        ax_rn.set_ylabel('N (cross-track) m', color=S.INK2)
        ax_rn.tick_params(colors=S.INK2)
        ax_rn.grid(True, alpha=0.25)
        _finish_plane(ax_rn)
        figs['tn'] = fig_rn

        # Velocity
        time_min = time_sec / 60.0
        fig_vel, ax_vel = plt.subplots(figsize=(8.5, 4.8))
        fig_vel.patch.set_facecolor(S.FIG_BG)
        ax_vel.set_facecolor(S.SURFACE)
        ax_vel.plot(time_min, vr_, color=S.RTN[0], label='v_r', lw=1.8)
        ax_vel.plot(time_min, vt, color=S.RTN[1], label='v_t', lw=1.8)
        ax_vel.plot(time_min, vn, color=S.RTN[2], label='v_n', lw=1.8)
        if vr_limit is not None:
                ax_vel.axhline(vr_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8)
                ax_vel.axhline(-vr_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8, label=f'+/-{vr_limit:.3g} limit')
        if gate_window is not None:
                g0, g1 = gate_window
                ax_vel.axvspan(time_sec[g0] / 60.0, time_sec[g1] / 60.0, alpha=0.12, color=gate_window_color, label='Gate window')
        ax_vel.set_title(f'{title}: Velocity', color=S.INK)
        ax_vel.set_xlabel('Time (min)', color=S.INK2)
        ax_vel.set_ylabel('Velocity (m/s)', color=S.INK2)
        ax_vel.tick_params(colors=S.INK2)
        ax_vel.grid(True, alpha=0.25)
        ax_vel.legend(fontsize=8)
        figs['vel'] = fig_vel

        # Control
        fig_u, ax_u = plt.subplots(figsize=(8.5, 4.8))
        fig_u.patch.set_facecolor(S.FIG_BG)
        ax_u.set_facecolor(S.SURFACE)
        nu = u_traj.shape[0]
        t_ctrl = (np.arange(nu, dtype=float) + 0.5) * float(dt) / 60.0
        ax_u.step(t_ctrl, u_traj[:, 0], color=S.RTN[0], where='mid', label='u_r', lw=1.8)
        ax_u.step(t_ctrl, u_traj[:, 1], color=S.RTN[1], where='mid', label='u_t', lw=1.8)
        ax_u.step(t_ctrl, u_traj[:, 2], color=S.RTN[2], where='mid', label='u_n', lw=1.8)
        if u_limit is not None:
                ax_u.axhline(u_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8, label=f'+/-{u_limit:.3g} limit')
                ax_u.axhline(-u_limit, color=S.LIMIT, ls='--', lw=1.0, alpha=0.8)
        if gate_window is not None:
                g0, g1 = gate_window
                ax_u.axvspan(time_sec[g0] / 60.0, time_sec[g1] / 60.0, alpha=0.12, color=gate_window_color)
        ax_u.set_title(f'{title}: Control', color=S.INK)
        ax_u.set_xlabel('Time (min)', color=S.INK2)
        ax_u.set_ylabel('Acceleration (m/s^2)', color=S.INK2)
        ax_u.tick_params(colors=S.INK2)
        ax_u.grid(True, alpha=0.25)
        ax_u.legend(fontsize=8)
        figs['u'] = fig_u

        if base is not None:
                for key, fig in figs.items():
                        out = f'{base}_{key}{ext}'
                        fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
                        print(f"Saved {out}")

        if show:
                plt.show()

        return figs, {
                'fig_rt': fig_rt,
                'fig_rn': fig_rn,
                'fig_vel': fig_vel,
                'fig_u': fig_u,
        }