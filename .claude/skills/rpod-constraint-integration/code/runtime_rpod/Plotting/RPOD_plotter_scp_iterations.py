import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from Plotting.pretty_plotting import plot_pretty_trajectory_dashboard
from Plotting import style as S


class RPOD_plotter_iterations:
    def __init__(self, sol, tvec_sec, oec, psi):
        self.sol = sol
        self.states_roe = sol['z']['state']  # Extract ROE states from solution
        self.tvec_sec = tvec_sec
        self.oec = oec
        self.psi = psi
        self.states_rtn = None
        self.roe_to_rtn()

    @staticmethod
    def _compute_delta_v(sol):
        """Compute total delta-v from action history, with a safe fallback."""
        if not isinstance(sol, dict):
            return np.nan

        actions = None
        z = sol.get("z")
        if isinstance(z, dict) and z.get("action") is not None:
            actions = np.asarray(z.get("action"))
        elif sol.get("a_opt") is not None:
            actions = np.asarray(sol.get("a_opt"))

        if actions is not None and actions.ndim == 2:
            if actions.shape[1] == 3:
                return float(np.sum(np.linalg.norm(actions, axis=1)))
            if actions.shape[0] == 3:
                return float(np.sum(np.linalg.norm(actions, axis=0)))

        if sol.get("cost") is not None:
            return float(sol.get("cost"))
        return np.nan
        



    def roe_to_rtn(self):
        # Extract solution and convert from ROE to RTN coordinates
        traj = self.sol['z']  # States in ROE coordinates
        states_roe = traj['state']

        # Convert ROE states to RTN for visualization
        self.states_rtn = np.zeros_like(states_roe)
        for i, t in enumerate(self.tvec_sec):
            T = self.psi[i, :, :] # Transformation matrix
            self.states_rtn[i, :] = T @ states_roe[i, :]

    def _roe_to_rtn_for_states(self, states_roe):
        """Convert one ROE trajectory array (N, 6) into RTN coordinates."""
        states_rtn = np.zeros_like(states_roe)
        for i in range(len(self.tvec_sec)):
            T = self.psi[i, :, :]
            states_rtn[i, :] = T @ states_roe[i, :]
        return states_rtn

    def _iteration_style(self, idx, total):
        """Return a consistent plotting style that emphasizes iteration order."""
        if total <= 1:
            return {
                "color": S.TRAJECTORY,
                "alpha": 0.85,
                "linewidth": 2.6,
                "zorder": 18,
                "label": "Trajectory",
                "is_final": True,
            }

        if idx == 0:
            return {
                "color": S.BLUE_RAMP[0],
                "alpha": 0.95,
                "linewidth": 2.8,
                "zorder": 22,
                "label": "Initial Iteration (0)",
                "is_final": False,
            }

        if idx == total - 1:
            return {
                "color": S.FINAL_ITERATION,
                "alpha": 1.0,
                "linewidth": 3.2,
                "zorder": 25,
                "label": f"Final Iteration ({idx})",
                "is_final": True,
            }

        progress = idx / max(total - 1, 1)
        cmap = S.SEQUENTIAL
        return {
            "color": cmap(0.1 + 0.8 * progress),
            "alpha": 0.18 + 0.45 * progress,
            "linewidth": 1.0 + 1.0 * progress,
            "zorder": 8 + idx,
            "label": None,
            "is_final": False,
        }

    def _select_iteration_solutions(self, sols=None, every_n=1, include_current_sol=False):
        if every_n < 1:
            raise ValueError("every_n must be >= 1")

        if sols is None:
            sols_to_plot = [self.sol]
            iter_indices = [0]
        else:
            filtered_pairs = [(idx, sol) for idx, sol in enumerate(sols) if idx % every_n == 0]
            if not filtered_pairs:
                raise ValueError("No iterations selected. Check sols length and every_n.")
            iter_indices = [idx for idx, _ in filtered_pairs]
            sols_to_plot = [sol for _, sol in filtered_pairs]

        if include_current_sol and sols_to_plot and sols_to_plot[-1] is not self.sol:
            iter_indices.append(iter_indices[-1] + every_n)
            sols_to_plot.append(self.sol)

        return iter_indices, sols_to_plot
        



    # ============ 3D MATPLOTLIB STATIC PLOT ============
    def plot_3d_trajectory(self, sols=None, every_n=1, elev=45, azim=40, koz_radius=15.0, show_koz=True):
        if every_n < 1:
            raise ValueError("every_n must be >= 1")

        if sols is None:
            sols_to_plot = [self.sol]
        else:
            sols_to_plot = [sol for idx, sol in enumerate(sols) if idx % every_n == 0]
            if not sols_to_plot:
                raise ValueError("No trajectories selected. Check sols length and every_n.")

        trajectories = []
        for sol in sols_to_plot:
            states_roe = sol['z']['state']
            states_rtn = self._roe_to_rtn_for_states(states_roe)
            trajectories.append(states_rtn)
        
        fig_mpl = plt.figure(figsize=(10, 8))
        ax = fig_mpl.add_subplot(111, projection='3d')

        # Aggregate bounds across all selected trajectories.
        all_R = np.concatenate([traj[:, 0] for traj in trajectories])
        all_T = np.concatenate([traj[:, 1] for traj in trajectories])
        all_N = np.concatenate([traj[:, 2] for traj in trajectories])

        for traj_idx, states_rtn in enumerate(trajectories):
            style = self._iteration_style(traj_idx, len(trajectories))
            R = states_rtn[:, 0]  # Radial
            T = states_rtn[:, 1]  # Tangential
            N = states_rtn[:, 2]  # Normal

            ax.plot(
                T,
                N,
                R,
                color=style["color"],
                linewidth=style["linewidth"],
                alpha=style["alpha"],
                zorder=style["zorder"],
                label=style["label"],
            )

            if style["is_final"]:
                ax.scatter(
                    T[-1], N[-1], R[-1],
                    marker='D', s=90,
                    color=S.FINAL_ITERATION, edgecolor='white',
                    linewidth=1.5, zorder=30,
                    label='Final Iteration Endpoint'
                )

            if traj_idx == 0 and len(trajectories) > 1:
                ax.scatter(
                    T[-1], N[-1], R[-1],
                    marker='o', s=70,
                    color=S.BLUE_RAMP[0], edgecolor='white',
                    linewidth=1.2, zorder=28,
                    label='Initial Iteration Endpoint'
                )

        # Start and goal markers for the first selected trajectory.
        R0 = trajectories[0][:, 0]
        T0 = trajectories[0][:, 1]
        N0 = trajectories[0][:, 2]
        ax.scatter(T0[0], N0[0], R0[0], marker='o', s=100, color=S.START, edgecolor='white', 
                linewidth=2, zorder=20, label='Start')
        ax.scatter(T0[-1], N0[-1], R0[-1], marker='s', s=120, color=S.GOAL, edgecolor='white', 
                linewidth=2, zorder=20, label='Goal')

        # Chief satellite at origin
        ax.scatter(0, 0, 0, marker='*', s=200, color=S.TARGET, edgecolor='white', 
                linewidth=2, zorder=15, label='Target')

        if show_koz and koz_radius is not None and koz_radius > 0:
            # Plot KOZ as a translucent sphere centered at the chief.
            u = np.linspace(0, 2 * np.pi, 36)
            v = np.linspace(0, np.pi, 18)
            x = koz_radius * np.outer(np.cos(u), np.sin(v))  # T axis
            y = koz_radius * np.outer(np.sin(u), np.sin(v))  # N axis
            z = koz_radius * np.outer(np.ones_like(u), np.cos(v))  # R axis
            ax.plot_surface(x, y, z, color=S.KEEP_OUT, alpha=0.12, linewidth=0, shade=False, zorder=5)
            ax.plot_wireframe(x, y, z, color=S.KEEP_OUT, alpha=0.3, linewidth=0.35, rcount=12, ccount=10)

        # Plot trajectory shadows on the walls
        alpha = 0.3
        # Determine projection plane positions based on trajectory extent
        R_max, T_max, N_max = all_R.max(), all_T.max(), all_N.max()
        R_min, T_min, N_min = all_R.min(), all_T.min(), all_N.min()
        margin = 1.2
        R_proj = R_min * margin if R_min < 0 else -abs(R_max) * 0.3
        T_proj = T_min * margin if T_min < 0 else -abs(T_max) * 0.3
        N_proj = N_min * margin if N_min < 0 else -abs(N_max) * 0.3

        # Project trajectories onto walls
        for traj_idx, states_rtn in enumerate(trajectories):
            style = self._iteration_style(traj_idx, len(trajectories))
            R = states_rtn[:, 0]
            T = states_rtn[:, 1]
            N = states_rtn[:, 2]
            shadow_alpha = min(0.35, style["alpha"] * 0.6)
            ax.plot(T, N, np.full_like(R, R_proj), color=style["color"], alpha=shadow_alpha, linewidth=1, linestyle='--')  # TN plane
            ax.plot(T, np.full_like(N, N_proj), R, color=style["color"], alpha=shadow_alpha, linewidth=1, linestyle='--')  # TR plane
            ax.plot(np.full_like(T, T_proj), N, R, color=style["color"], alpha=shadow_alpha, linewidth=1, linestyle='--')  # NR plane

        # Styling
        ax.set_facecolor(S.FIG_BG)
        ax.grid(True, alpha=0.3)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.pane.fill = False
            axis.line.set_color(S.INK2)
            axis.line.set_linewidth(1.0)

        ax.set_xlabel("Tangential (T) [m]", fontsize=11, fontweight='bold')
        ax.set_ylabel("Normal (N) [m]", fontsize=11, fontweight='bold')
        ax.set_zlabel("Radial (R) [m]", fontsize=11, fontweight='bold')

        # Set viewing angle
        ax.view_init(elev=elev, azim=azim)

        # Make axes equal aspect
        
        max_range = np.array([all_R.max()-all_R.min(), all_T.max()-all_T.min(), all_N.max()-all_N.min()]).max() / 2.0
        mid_r = (all_R.max() + all_R.min()) * 0.5
        mid_t = (all_T.max() + all_T.min()) * 0.5
        mid_n = (all_N.max() + all_N.min()) * 0.5
        ax.set_xlim(mid_t - max_range, mid_t + max_range)
        ax.set_ylim(mid_n - max_range, mid_n + max_range)
        #ax.set_ylim(-1, 1) #N component
        ax.set_zlim(mid_r - max_range, mid_r + max_range) # R component
        

        ax.legend(loc='upper left', fontsize=9)
        if self.tvec_sec is not None:
            dt = self.tvec_sec[1] - self.tvec_sec[0]
            delta_v_final = self._compute_delta_v(sols_to_plot[-1])
            plt.title(f'Rendezvous Trajectory (RTN Frame)\nΔV(final): {delta_v_final * 1000:.2f} mm/s | Time: {self.tvec_sec[-1]:.1f}s | n={len(trajectories)}', 
                    fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.show()


     # ============ PLOT RTN POSITION & VELOCITY vs TIME ============
    def plot_RTN(self):
        fig_rtn, axes_rtn = plt.subplots(3, 2, figsize=(14, 10))
        fig_rtn.suptitle('RTN Position and Velocity vs Time', fontsize=16, fontweight='bold')

        rtn_labels = ['Radial (R)', 'Tangential (T)', 'Normal (N)']
        rtn_colors = S.RTN

        # Left column: Position (R, T, N)
        for i in range(3):
            ax_pos = axes_rtn[i, 0]
            
            # Plot position
            ax_pos.plot(self.tvec_sec, self.states_rtn[:, i], color=rtn_colors[i], linewidth=2, 
                        label=f'{rtn_labels[i]} Position')
            
            # Mark start and end points
            ax_pos.scatter(self.tvec_sec[0], self.states_rtn[0, i], s=100, color=S.START, edgecolor='white', 
                        linewidth=2, zorder=10, marker='o')
            ax_pos.scatter(self.tvec_sec[-1], self.states_rtn[-1, i], s=100, color=S.GOAL, edgecolor='white', 
                        linewidth=2, zorder=10, marker='s')
            
           
            
            # Zero reference line
            ax_pos.axhline(0, color=S.MUTED, linestyle='-', alpha=0.5, linewidth=0.8)
            
            ax_pos.set_xlabel('Time [s]', fontsize=10)
            ax_pos.set_ylabel(f'{rtn_labels[i]} [m]', fontsize=11, fontweight='bold')
            ax_pos.grid(True, alpha=0.3)
            ax_pos.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
            if i == 0:
                ax_pos.legend(['Position', 'Start', 'Goal'], loc='best', fontsize=9)

        # Right column: Velocity (vR, vT, vN)
        for i in range(3):
            ax_vel = axes_rtn[i, 1]
            
            # Plot velocity (columns 3, 4, 5 in states_rtn)
            ax_vel.plot(self.tvec_sec, self.states_rtn[:, i+3], color=rtn_colors[i], linewidth=2, 
                        label=f'{rtn_labels[i]} Velocity', linestyle='--')
            
            # Mark start and end points
            ax_vel.scatter(self.tvec_sec[0], self.states_rtn[0, i+3], s=100, color=S.START, edgecolor='white', 
                        linewidth=2, zorder=10, marker='o')
            ax_vel.scatter(self.tvec_sec[-1], self.states_rtn[-1, i+3], s=100, color=S.GOAL, edgecolor='white', 
                        linewidth=2, zorder=10, marker='s')
            
            
            # Zero reference line
            ax_vel.axhline(0, color=S.MUTED, linestyle='-', alpha=0.5, linewidth=0.8)
            
            ax_vel.set_xlabel('Time [s]', fontsize=10)
            ax_vel.set_ylabel(f'{rtn_labels[i]} Velocity [m/s]', fontsize=11, fontweight='bold')
            ax_vel.grid(True, alpha=0.3)
            ax_vel.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
            if i == 0:
                ax_vel.legend(['Velocity', 'Start', 'Goal'], loc='best', fontsize=9)

        plt.tight_layout()
        plt.show()

        print(f"\nRTN Summary:")
        print(f"{'Component':<20} {'Initial':>12} {'Final':>12} {'Change':>12}")
        print(f"{'-'*57}")
        comp_names = ['R [m]', 'T [m]', 'N [m]', 'vR [m/s]', 'vT [m/s]', 'vN [m/s]']
        for i in range(6):
            initial = self.states_rtn[0, i]
            final = self.states_rtn[-1, i]
            change = final - initial
            print(f"{comp_names[i]:<20} {initial:>12.4f} {final:>12.4f} {change:>12.4f}")


    # ============ PLOT RELATIVE ORBITAL ELEMENTS (ROE) vs TIME ============
    def plot_roe(self):

        
        fig_roe, axes_roe = plt.subplots(3, 2, figsize=(14, 10))
        fig_roe.suptitle('Relative Orbital Elements (ROE) vs Time', fontsize=16, fontweight='bold')

        roe_labels = [r'$\delta a$ [m]', r'$\delta \lambda$ [m]', r'$\delta e_x$ [m]', 
                    r'$\delta e_y$ [m]', r'$\delta i_x$ [m]', r'$\delta i_y$ [m]']
        roe_colors = S.ROE

        for i in range(6):
            row = i // 2
            col = i % 2
            ax = axes_roe[row, col]
            
            # Plot ROE state history
            #print(self.states_roe)
            ax.plot(self.tvec_sec, self.states_roe[:, i], color=roe_colors[i], linewidth=2, label=roe_labels[i])
            
            # Mark start and end points
            ax.scatter(self.tvec_sec[0], self.states_roe[0, i], s=100, color=S.START, edgecolor='white', 
                    linewidth=2, zorder=10, marker='o')
            ax.scatter(self.tvec_sec[-1], self.states_roe[-1, i], s=100, color=S.GOAL, edgecolor='white', 
                    linewidth=2, zorder=10, marker='s')
            
            ax.set_xlabel('Time [s]', fontsize=10)
            ax.set_ylabel(roe_labels[i], fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])

        # Add legend to first subplot
        axes_roe[0, 0].legend(['ROE', 'Start', 'Goal'], loc='best', fontsize=9)

        plt.tight_layout()
        plt.show()

    def plot_pretty_dashboard(
        self,
        r_ko=15.0,
        r_gate=None,
        gate_window=None,
        cone_window=None,
        vr_max=None,
        u_max=None,
        save_path='trajectory.png',
        show=True,
        title='RPOD Trajectory - SCvx',
        individual=False,
        show_cone=False,
        cone_half_angle_deg=20.0,
        cone_t_extent=80.0,
        cone_direction='-T',
        cone_color=S.ALLOWED,
        keep_out_fill_color=S.KEEP_OUT,
        keep_out_edge_color=S.KEEP_OUT,
        gate_color=S.ALLOWED,
        gate_window_color=S.WINDOW,
    ):
        z = self.sol.get('z', {}) if isinstance(self.sol, dict) else {}
        u_traj = z.get('action')
        if u_traj is None:
            raise ValueError("Cannot render pretty dashboard: solution has no 'z.action' controls.")

        if len(self.tvec_sec) > 1:
            dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        else:
            dt = 1.0

        t_a, t_b = (None, None)
        if gate_window is not None:
            t_a, t_b = gate_window

        return plot_pretty_trajectory_dashboard(
            self.states_rtn,
            np.asarray(u_traj),
            dt,
            r_ko=r_ko,
            r_gate=r_gate,
            t_a=t_a,
            t_b=t_b,
            vr_max=vr_max,
            u_max=u_max,
            time_sec=np.asarray(self.tvec_sec),
            title=title,
            save_path=save_path,
            show=show,
            individual=individual,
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

        print(f"\nROE Summary:")
        print(f"{'Element':<15} {'Initial':>12} {'Final':>12} {'Change':>12}")
        print(f"{'-'*52}")
        for i in range(6):
            initial = self.states_roe[0, i]
            final = self.states_roe[-1, i]
            change = final - initial
            print(f"{roe_labels[i]:<15} {initial:>12.3f} {final:>12.3f} {change:>12.3f}")


