import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import sys, os

# /rpod/
from pathlib import Path


root_folder = Path(__file__).resolve().parent.parent  
sys.path.append(str(root_folder))

from Plotting.RPOD_plotter_scp_iterations import RPOD_plotter_iterations
from Plotting import style as S


class constraint_materializer(RPOD_plotter_iterations):
    """Extended plotter that adds constraint-aware shading to time-domain plots.

    Inherits all base trajectory plotting from RPOD_plotter_iterations.
    The additional *_shaded methods (and the overridden plot_relative_distance)
    fill regions of time-domain plots where a constraint is active or violated.

    Iteration-indexed plots (fuel, cost, slack, KOZ residual vs iteration index)
    are included here unchanged — no shading is applied to them.
    """

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _shade_constraint_regions(ax, tvec, values, threshold, *, violation_color=S.VIOLATION,
                                   zone_color=S.KEEP_OUT, zone_alpha=0.10,
                                   violation_alpha=0.35, label_zone=None,
                                   label_violation=None):
        """Shade the forbidden zone and highlight actual constraint violations.

        Args:
            ax: Matplotlib axes to draw on.
            tvec: 1-D time vector (length N).
            values: 1-D array of the plotted quantity (length N).
            threshold: Scalar constraint boundary (values must stay >= threshold).
            violation_color: Fill colour for time windows where values < threshold.
            zone_color: Background colour for the forbidden zone (0 … threshold).
            zone_alpha: Transparency of the forbidden zone band.
            violation_alpha: Transparency of violation highlight patches.
            label_zone: Legend label for the forbidden zone.  None → no label.
            label_violation: Legend label for violation windows.  None → no label.
        """
        if threshold is None:
            return

        tvec = np.asarray(tvec).reshape(-1)
        values = np.asarray(values).reshape(-1)

        if tvec.size == 0 or values.size == 0:
            return
        if tvec.size != values.size:
            raise ValueError(
                f"tvec and values must have the same length, got {tvec.size} and {values.size}."
            )

        y_min = ax.get_ylim()[0]

        # Shade the entire forbidden zone (y_min → threshold)
        if threshold > y_min:
            ax.axhspan(y_min, threshold, color=zone_color, alpha=zone_alpha,
                       zorder=1, label=label_zone)

        # Highlight every contiguous window where values actually dip below the threshold
        in_violation = values < threshold
        if not np.any(in_violation):
            return

        changes = np.diff(in_violation.astype(int), prepend=0, append=0)
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        first_patch = True
        for s, e in zip(starts, ends):
            t_lo = tvec[s]
            t_hi = tvec[max(min(e - 1, len(tvec) - 1), s)]
            lbl = label_violation if (first_patch and label_violation) else None
            ax.axvspan(t_lo, t_hi, color=violation_color, alpha=violation_alpha,
                       zorder=2, label=lbl)
            first_patch = False

    # ------------------------------------------------------------------
    # Non-iteration time-domain plots (constraint shading applied here)
    # ------------------------------------------------------------------

    def plot_relative_distance(self, lim=None, koz_radius=None):
        R = self.states_rtn[:, 0]
        T = self.states_rtn[:, 1]
        N = self.states_rtn[:, 2]
        relative_distance = np.sqrt(R**2 + T**2 + N**2)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(self.tvec_sec, relative_distance, color=S.TRAJECTORY, linewidth=2,
                label='Relative Distance', zorder=5)

        threshold = koz_radius if koz_radius is not None else lim
        if threshold is not None:
            ax.axhline(threshold, color=S.KEEP_OUT, linestyle='--', linewidth=1.4,
                       label=f'{threshold} m KOZ Radius', zorder=4)

            # Ensure the y-axis lower bound is set before shading
            y_lo = min(0.0, relative_distance.min() * 0.95)
            ax.set_ylim(bottom=y_lo)

            self._shade_constraint_regions(
                ax, self.tvec_sec, relative_distance, threshold,
                zone_color=S.KEEP_OUT, zone_alpha=0.10,
                violation_color=S.VIOLATION, violation_alpha=0.25,
                label_zone='KOZ (forbidden zone)',
                label_violation='KOZ violation',
            )

        ax.set_title('Relative Distance to Chief vs Time', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time [s]', fontsize=11)
        ax.set_ylabel('Relative Distance [m]', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
        ax.legend(loc='upper right', fontsize=9)
        plt.tight_layout()

    # ------------------------------------------------------------------
    # Iteration-indexed plots (no shading — over iterations, not over time)
    # ------------------------------------------------------------------

    def plot_fuel_over_iterations(self, sols=None, every_n=1, include_current_sol=False):
        """Plot total fuel usage (sum ||u_k||_2) versus SCP iteration index.

        Args:
            sols: Optional list of solution dictionaries (typically scp_solver.sol_history).
            every_n: Plot every n-th iteration from sols.
            include_current_sol: If True, append self.sol to the plotted sequence.
        """
        iter_indices, sols_to_plot = self._select_iteration_solutions(
            sols=sols,
            every_n=every_n,
            include_current_sol=include_current_sol,
        )

        total_fuel = []
        for sol in sols_to_plot:
            actions = np.asarray(sol['z']['action'])
            fuel = float(np.sum(np.linalg.norm(actions, axis=1)))
            total_fuel.append(fuel)

        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(iter_indices, total_fuel, color=S.TRAJECTORY, linewidth=2.2, marker='o', markersize=5)

        if len(iter_indices) > 0:
            ax.scatter(iter_indices[0], total_fuel[0], s=90, color=S.START, edgecolor='white',
                       linewidth=1.4, zorder=10, label='Initial')
            ax.scatter(iter_indices[-1], total_fuel[-1], s=90, color=S.FINAL_ITERATION, edgecolor='white',
                       linewidth=1.2, zorder=10, label='Final')

        ax.set_title('Total Fuel Usage vs SCP Iteration', fontsize=13, fontweight='bold')
        ax.set_xlabel('Iteration Index', fontsize=11)
        ax.set_ylabel(r'Total Fuel $\sum_k ||u_k||_2$', fontsize=11)
        ax.grid(True, alpha=0.3)

        if len(iter_indices) > 1:
            ax.set_xlim(min(iter_indices), max(iter_indices))

        ax.legend(loc='best', fontsize=9)
        plt.tight_layout()
        plt.show()

        return np.array(iter_indices), np.array(total_fuel)

    def plot_total_cost_over_iterations(self, sols=None, every_n=1, include_current_sol=False, logy=False):
        """Plot total surrogate cost and its unweighted components versus SCP iteration.

        Requires each solution dict to store sol["metrics"] with keys:
            fuel_total, nonlinear_slack_penalty, dynamics_slack_penalty, total_surrogate_cost
        """
        iter_indices, sols_to_plot = self._select_iteration_solutions(
            sols=sols,
            every_n=every_n,
            include_current_sol=include_current_sol,
        )

        total_cost = []
        fuel = []
        nl_pen = []
        dyn_pen = []

        for sol in sols_to_plot:
            m = sol.get("metrics", {})
            total_cost.append(m.get("total_surrogate_cost", np.nan))
            fuel.append(m.get("fuel_total", np.nan))
            nl_pen.append(m.get("nonlinear_slack_penalty", np.nan))
            dyn_pen.append(m.get("dynamics_slack_penalty", np.nan))

        fig, axes = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
        fig.suptitle('Total Cost and Unweighted Components vs SCP Iteration',
                     fontsize=13, fontweight='bold')

        specs = [
            (axes[0], total_cost, 'Total Surrogate Cost', r'$J_{total}$', 'steelblue'),
            (axes[1], fuel,       'Fuel (unweighted)',    r'$\sum_k ||u_k||_2$', 'crimson'),
            (axes[2], nl_pen,     'Nonlinear Slack Penalty', r'$w \cdot ||s_{nl}||$', 'darkorange'),
            (axes[3], dyn_pen,    'Dynamics Slack Penalty',  r'$w \cdot ||s_{dyn}||$', 'teal'),
        ]

        for ax, data, title, ylabel, color in specs:
            ax.plot(iter_indices, data, color=color, linewidth=2.4, marker='o', markersize=4)
            if len(iter_indices) > 0:
                ax.scatter(iter_indices[0],  data[0],  s=70, color=S.START, edgecolor='white',
                           linewidth=1.3, zorder=10)
                ax.scatter(iter_indices[-1], data[-1], s=70, color=S.FINAL_ITERATION, edgecolor='white',
                           linewidth=1.2, zorder=10)
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.set_ylabel(ylabel, fontsize=10)
            ax.grid(True, alpha=0.3)
            if logy:
                ax.set_yscale('log')

        axes[-1].set_xlabel('Iteration Index', fontsize=11)
        if len(iter_indices) > 1:
            axes[-1].set_xlim(min(iter_indices), max(iter_indices))

        plt.tight_layout()
        plt.show()

        return np.array(iter_indices), {
            "total_surrogate_cost": np.array(total_cost, dtype=float),
            "fuel_total":           np.array(fuel,       dtype=float),
            "nonlinear_slack_penalty": np.array(nl_pen,  dtype=float),
            "dynamics_slack_penalty":  np.array(dyn_pen, dtype=float),
        }

    def plot_slack_penalties_over_iterations(self, sols=None, every_n=1, include_current_sol=False, logy=False):
        """Plot slack penalty terms over SCP iterations.

        Requires each solution dict to store:
            sol["metrics"]["nonlinear_slack_penalty"]
            sol["metrics"]["dynamics_slack_penalty"]
        """
        iter_indices, sols_to_plot = self._select_iteration_solutions(
            sols=sols,
            every_n=every_n,
            include_current_sol=include_current_sol,
        )

        nonlinear_penalty = []
        dynamics_penalty = []
        for sol in sols_to_plot:
            metrics = sol.get("metrics", {})
            nonlinear_penalty.append(metrics.get("nonlinear_slack_penalty", np.nan))
            dynamics_penalty.append(metrics.get("dynamics_slack_penalty", np.nan))

        fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
        fig.suptitle('Slack Penalties vs SCP Iteration', fontsize=13, fontweight='bold')

        axes[0].plot(iter_indices, nonlinear_penalty, color=S.TRAJECTORY, linewidth=2.2, marker='o', markersize=4,
                     label='Nonlinear Constraint Slack Penalty')
        axes[0].set_ylabel('Penalty Value', fontsize=11)
        axes[0].set_title('Nonlinear Constraint Slack Penalty', fontsize=11, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc='best', fontsize=9)

        axes[1].plot(iter_indices, dynamics_penalty, color=S.TRAJECTORY, linewidth=2.2, marker='s', markersize=4,
                     label='Dynamics Infeasibility Slack Penalty')
        axes[1].set_xlabel('Iteration Index', fontsize=11)
        axes[1].set_ylabel('Penalty Value', fontsize=11)
        axes[1].set_title('Dynamics Infeasibility Slack Penalty', fontsize=11, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc='best', fontsize=9)

        if logy:
            axes[0].set_yscale('log')
            axes[1].set_yscale('log')

        if len(iter_indices) > 1:
            axes[1].set_xlim(min(iter_indices), max(iter_indices))
        plt.tight_layout()
        plt.show()

        return np.array(iter_indices), {
            "nonlinear_slack_penalty": np.array(nonlinear_penalty, dtype=float),
            "dynamics_slack_penalty": np.array(dynamics_penalty, dtype=float),
        }

    def plot_slack_norms_over_iterations(self, sols=None, every_n=1, include_current_sol=False, logy=False):
        """Plot raw slack norms over SCP iterations.

        Requires each solution dict to store:
            sol["metrics"]["nonlinear_slack_norm"]
            sol["metrics"]["dynamics_slack_norm"]
        """
        iter_indices, sols_to_plot = self._select_iteration_solutions(
            sols=sols,
            every_n=every_n,
            include_current_sol=include_current_sol,
        )

        nonlinear_norm = []
        dynamics_norm = []
        for sol in sols_to_plot:
            metrics = sol.get("metrics", {})
            nonlinear_norm.append(metrics.get("nonlinear_slack_norm", np.nan))
            dynamics_norm.append(metrics.get("dynamics_slack_norm", np.nan))

        fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
        fig.suptitle('Slack Norms vs SCP Iteration', fontsize=13, fontweight='bold')

        axes[0].plot(iter_indices, nonlinear_norm, color=S.TRAJECTORY, linewidth=2.2, marker='o', markersize=4,
                     label='Nonlinear Constraint Slack Norm')
        axes[0].set_ylabel(r'Norm Value', fontsize=11)
        axes[0].set_title('Nonlinear Constraint Slack Norm', fontsize=11, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc='best', fontsize=9)

        axes[1].plot(iter_indices, dynamics_norm, color=S.TRAJECTORY, linewidth=2.2, marker='s', markersize=4,
                     label='Dynamics Infeasibility Slack Norm')
        axes[1].set_xlabel('Iteration Index', fontsize=11)
        axes[1].set_ylabel(r'Norm Value', fontsize=11)
        axes[1].set_title('Dynamics Infeasibility Slack Norm', fontsize=11, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc='best', fontsize=9)

        if logy:
            axes[0].set_yscale('log')
            axes[1].set_yscale('log')

        if len(iter_indices) > 1:
            axes[1].set_xlim(min(iter_indices), max(iter_indices))
        plt.tight_layout()
        plt.show()

        return np.array(iter_indices), {
            "nonlinear_slack_norm": np.array(nonlinear_norm, dtype=float),
            "dynamics_slack_norm": np.array(dynamics_norm, dtype=float),
        }

    def plot_koz_distance_residual_over_iterations(self, koz_radius=15.0, sols=None, every_n=1,
                                                   include_current_sol=False):
        """Plot KOZ distance residual metrics versus SCP iteration.

        For each iteration, computes:
        - min residual: min_k (||r_k||_2 - koz_radius)
        - max violation: max_k max(koz_radius - ||r_k||_2, 0)

        A negative min residual or positive max violation indicates KOZ violation.
        """
        iter_indices, sols_to_plot = self._select_iteration_solutions(
            sols=sols,
            every_n=every_n,
            include_current_sol=include_current_sol,
        )

        min_residual = []
        max_violation = []
        min_distance = []

        for sol in sols_to_plot:
            states_roe = np.asarray(sol['z']['state'])
            states_rtn = self._roe_to_rtn_for_states(states_roe)
            distance = np.linalg.norm(states_rtn[:, :3], axis=1)

            residual = distance - float(koz_radius)
            min_residual.append(float(np.min(residual)))
            max_violation.append(float(np.max(np.maximum(-residual, 0.0))))
            min_distance.append(float(np.min(distance)))

        fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
        fig.suptitle('KOZ Distance Residual vs SCP Iteration', fontsize=13, fontweight='bold')

        axes[0].plot(iter_indices, min_residual, color=S.TRAJECTORY, linewidth=2.2, marker='o', markersize=4,
                     label=r'Min Residual $\min_k (||r_k||_2 - r_{KOZ})$')
        axes[0].axhline(0.0, color=S.LIMIT, linestyle='--', linewidth=1.2, alpha=0.8, label='KOZ boundary')
        axes[0].set_ylabel('Residual [m]', fontsize=11)
        axes[0].set_title('Minimum Distance Residual (negative means KOZ violation)', fontsize=11, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc='best', fontsize=9)

        axes[1].plot(iter_indices, max_violation, color=S.TRAJECTORY, linewidth=2.2, marker='s', markersize=4,
                     label=r'Max Violation $\max_k (r_{KOZ} - ||r_k||_2)_+$')
        axes[1].set_xlabel('Iteration Index', fontsize=11)
        axes[1].set_ylabel('Violation [m]', fontsize=11)
        axes[1].set_title('Maximum KOZ Violation (0 means feasible)', fontsize=11, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc='best', fontsize=9)

        if len(iter_indices) > 1:
            axes[1].set_xlim(min(iter_indices), max(iter_indices))

        plt.tight_layout()
        plt.show()

        return np.array(iter_indices), {
            "koz_radius": float(koz_radius),
            "min_distance": np.array(min_distance, dtype=float),
            "min_residual": np.array(min_residual, dtype=float),
            "max_violation": np.array(max_violation, dtype=float),
        }

    def plot_subplots(self, sols=None, every_n=1, horizontal_lines=None, show_koz_line=True,
                      plot_time_lines=None, time_annotations=None):
        """Plot ROE, RTN, and distance for one or multiple solutions.

        Args:
            sols: Optional list of solution dicts. If None, uses self.sol.
            every_n: Plot every n-th trajectory from sols (default 1).
            horizontal_lines: Optional list of y-values to draw on the distance subplot.
            show_koz_line: Unused; kept for API compatibility.
            plot_time_lines: Optional list of time indices to draw vertical dashed lines.
            time_annotations: Optional list of dicts describing time windows or lines.
        """
        if every_n < 1:
            raise ValueError("every_n must be >= 1")

        if sols is None:
            sols_to_plot = [self.sol]
        else:
            sols_to_plot = [sol for idx, sol in enumerate(sols) if idx % every_n == 0]
            if not sols_to_plot:
                raise ValueError("No trajectories selected. Check sols length and every_n.")

        traj_data = []
        for sol in sols_to_plot:
            states_roe = sol['z']['state']
            states_rtn = self._roe_to_rtn_for_states(states_roe)
            traj_data.append({"states_roe": states_roe, "states_rtn": states_rtn})

        def _apply_annotations(ax):
            seen_labels = set()
            for annotation in time_annotations or []:
                label = annotation.get('label')
                plot_label = label if label and label not in seen_labels else None
                if plot_label is not None:
                    seen_labels.add(label)

                kind = annotation.get('kind', 'window')
                if kind == 'window':
                    start_sec = float(annotation['start_sec'])
                    end_sec = float(annotation['end_sec'])
                    color = annotation.get('color', S.WINDOW)
                    alpha = float(annotation.get('alpha', 0.08))
                    ax.axvspan(start_sec, end_sec, color=color, alpha=alpha, label=plot_label, zorder=0)
                    if annotation.get('show_boundaries', True):
                        line_color = annotation.get('line_color', color)
                        line_style = annotation.get('line_style', ':')
                        line_alpha = float(annotation.get('line_alpha', 0.7))
                        line_width = float(annotation.get('line_width', 1.2))
                        ax.axvline(start_sec, color=line_color, linestyle=line_style, alpha=line_alpha, linewidth=line_width)
                        if not np.isclose(start_sec, end_sec):
                            ax.axvline(end_sec, color=line_color, linestyle=line_style, alpha=line_alpha, linewidth=line_width)
                elif kind == 'line':
                    ax.axvline(
                        float(annotation['time_sec']),
                        color=annotation.get('color', S.INK2),
                        linestyle=annotation.get('line_style', '--'),
                        alpha=float(annotation.get('alpha', 0.7)),
                        linewidth=float(annotation.get('linewidth', 1.2)),
                        label=plot_label,
                    )

        fig = plt.figure(figsize=(16, 18))
        fig.suptitle(
            f'ROE, RTN, and Relative Distance vs Time ({len(traj_data)} trajectories, every_n={every_n})',
            fontsize=16,
            fontweight='bold'
        )

        outer = GridSpec(3, 1, height_ratios=[2.2, 2.2, 1.0], hspace=0.35)

        # --- ROE subplots (3x2) ---
        roe_gs = GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[0], wspace=0.3, hspace=0.4)
        axes_roe = np.empty((3, 2), dtype=object)

        roe_labels = [r'$\delta a$ [m]', r'$\delta \lambda$ [m]', r'$\delta e_x$ [m]',
                    r'$\delta e_y$ [m]', r'$\delta i_x$ [m]', r'$\delta i_y$ [m]']
        roe_colors = S.ROE

        for i in range(6):
            row = i // 2
            col = i % 2
            ax = fig.add_subplot(roe_gs[row, col])
            axes_roe[row, col] = ax

            for traj_idx, traj in enumerate(traj_data):
                style = self._iteration_style(traj_idx, len(traj_data))
                states_roe = traj["states_roe"]
                ax.plot(
                    self.tvec_sec,
                    states_roe[:, i],
                    color=style["color"],
                    linewidth=style["linewidth"],
                    alpha=style["alpha"],
                    label=style["label"],
                    zorder=style["zorder"],
                )
            first_states_roe = traj_data[0]["states_roe"]
            final_states_roe = traj_data[-1]["states_roe"]
            ax.scatter(self.tvec_sec[0], first_states_roe[0, i], s=60, color=S.START, edgecolor='white',
                linewidth=1.5, zorder=10, marker='o')
            ax.scatter(self.tvec_sec[-1], final_states_roe[-1, i], s=70, color=S.GOAL, edgecolor='white',
                linewidth=1.5, zorder=10, marker='s')

            ax.set_xlabel('Time [s]', fontsize=10)
            ax.set_ylabel(roe_labels[i], fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
            _apply_annotations(ax)
            if plot_time_lines is not None:
                for time_idx in plot_time_lines:
                    ax.axvline(self.tvec_sec[time_idx], color=S.TIME_LINE, linestyle='--', alpha=0.6, linewidth=1.0)

        axes_roe[0, 0].legend(['ROE', 'Start', 'Goal'], loc='best', fontsize=9)
        axes_roe[0, 0].set_title('Relative Orbital Elements (ROE) vs Time', fontsize=12, fontweight='bold', pad=10)

        # --- RTN subplots (3x2) ---
        rtn_gs = GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[1], wspace=0.3, hspace=0.4)
        axes_rtn = np.empty((3, 2), dtype=object)

        rtn_labels = ['Radial (R)', 'Tangential (T)', 'Normal (N)']
        rtn_colors = S.RTN

        for i in range(3):
            ax_pos = fig.add_subplot(rtn_gs[i, 0])
            axes_rtn[i, 0] = ax_pos

            for traj_idx, traj in enumerate(traj_data):
                style = self._iteration_style(traj_idx, len(traj_data))
                states_rtn = traj["states_rtn"]
                ax_pos.plot(
                    self.tvec_sec,
                    states_rtn[:, i],
                    color=style["color"],
                    linewidth=style["linewidth"],
                    alpha=style["alpha"],
                    label=style["label"],
                    zorder=style["zorder"],
                )
            first_states_rtn = traj_data[0]["states_rtn"]
            final_states_rtn = traj_data[-1]["states_rtn"]
            ax_pos.scatter(self.tvec_sec[0], first_states_rtn[0, i], s=60, color=S.START, edgecolor='white',
                        linewidth=1.5, zorder=10, marker='o')
            ax_pos.scatter(self.tvec_sec[-1], final_states_rtn[-1, i], s=70, color=S.GOAL, edgecolor='white',
                        linewidth=1.5, zorder=10, marker='s')

            ax_pos.axhline(0, color=S.MUTED, linestyle='-', alpha=0.5, linewidth=0.8)
            ax_pos.set_xlabel('Time [s]', fontsize=10)
            ax_pos.set_ylabel(f'{rtn_labels[i]} [m]', fontsize=11, fontweight='bold')
            ax_pos.grid(True, alpha=0.3)
            ax_pos.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
            _apply_annotations(ax_pos)
            if plot_time_lines is not None:
                for time_idx in plot_time_lines:
                    ax_pos.axvline(self.tvec_sec[time_idx], color=S.TIME_LINE, linestyle='--', alpha=0.6, linewidth=1.0)

        for i in range(3):
            ax_vel = fig.add_subplot(rtn_gs[i, 1])
            axes_rtn[i, 1] = ax_vel

            for traj_idx, traj in enumerate(traj_data):
                style = self._iteration_style(traj_idx, len(traj_data))
                states_rtn = traj["states_rtn"]
                ax_vel.plot(
                    self.tvec_sec,
                    states_rtn[:, i + 3],
                    color=style["color"],
                    linewidth=style["linewidth"],
                    alpha=style["alpha"],
                    linestyle='--',
                    label=style["label"],
                    zorder=style["zorder"],
                )
            first_states_rtn = traj_data[0]["states_rtn"]
            final_states_rtn = traj_data[-1]["states_rtn"]
            ax_vel.scatter(self.tvec_sec[0], first_states_rtn[0, i + 3], s=60, color=S.START, edgecolor='white',
                        linewidth=1.5, zorder=10, marker='o')
            ax_vel.scatter(self.tvec_sec[-1], final_states_rtn[-1, i + 3], s=70, color=S.GOAL, edgecolor='white',
                        linewidth=1.5, zorder=10, marker='s')

            ax_vel.axhline(0, color=S.MUTED, linestyle='-', alpha=0.5, linewidth=0.8)
            ax_vel.set_xlabel('Time [s]', fontsize=10)
            ax_vel.set_ylabel(f'{rtn_labels[i]} Velocity [m/s]', fontsize=11, fontweight='bold')
            ax_vel.grid(True, alpha=0.3)
            ax_vel.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
            _apply_annotations(ax_vel)
            if plot_time_lines is not None:
                for time_idx in plot_time_lines:
                    ax_vel.axvline(self.tvec_sec[time_idx], color=S.TIME_LINE, linestyle='--', alpha=0.6, linewidth=1.0)

        axes_rtn[0, 0].legend(['Position', 'Start', 'Goal'], loc='best', fontsize=9)
        axes_rtn[0, 1].legend(['Velocity', 'Start', 'Goal'], loc='best', fontsize=9)
        axes_rtn[0, 0].set_title('RTN Position and Velocity vs Time', fontsize=12, fontweight='bold', pad=10)

        # --- Relative distance subplot ---
        ax_dist = fig.add_subplot(outer[2])
        for traj_idx, traj in enumerate(traj_data):
            style = self._iteration_style(traj_idx, len(traj_data))
            states_rtn = traj["states_rtn"]
            R = states_rtn[:, 0]
            T = states_rtn[:, 1]
            N = states_rtn[:, 2]
            relative_distance = np.sqrt(R**2 + T**2 + N**2)
            ax_dist.plot(
                self.tvec_sec,
                relative_distance,
                color=style["color"],
                linewidth=style["linewidth"],
                alpha=style["alpha"],
                label=style["label"],
                zorder=style["zorder"],
            )
        ax_dist.set_title('Relative Distance to Chief vs Time', fontsize=12, fontweight='bold')
        ax_dist.set_xlabel('Time [s]', fontsize=11)
        ax_dist.set_ylabel('Relative Distance [m]', fontsize=11)
        ax_dist.grid(True, alpha=0.3)
        ax_dist.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
        _apply_annotations(ax_dist)
        if plot_time_lines is not None:
            for time_idx in plot_time_lines:
                ax_dist.axvline(self.tvec_sec[time_idx], color=S.TIME_LINE, linestyle='--', alpha=0.6, linewidth=1.0)
        if horizontal_lines is not None:
            for hline in horizontal_lines:
                ax_dist.axhline(hline, color=S.KEEP_OUT, linestyle='--', alpha=0.7, linewidth=1.2,
                                label=f'{hline} m KOZ Radius')

        legend_handles = [
            plt.Line2D([0], [0], color=self._iteration_style(0, len(traj_data))["color"], linewidth=2.0, alpha=self._iteration_style(0, len(traj_data))["alpha"], label='Initial Iteration'),
            plt.Line2D([0], [0], color=self._iteration_style(max(len(traj_data) // 2, 0), len(traj_data))["color"], linewidth=2.0, alpha=self._iteration_style(max(len(traj_data) // 2, 0), len(traj_data))["alpha"], label='Mid Iterations'),
            plt.Line2D([0], [0], color=S.FINAL_ITERATION, linewidth=3.0, label='Final Iteration'),
        ]

        ax_dist.legend(handles=legend_handles, loc='best', fontsize=9)

        plt.show()
