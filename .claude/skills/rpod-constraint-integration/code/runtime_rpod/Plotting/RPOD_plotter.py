import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import sys, os

# /rpod/
from pathlib import Path


root_folder = Path(__file__).resolve().parent.parent  
sys.path.append(str(root_folder))

from Plotting.pretty_plotting import plot_pretty_trajectory_dashboard
from Plotting import style as S


class RPOD_plotter:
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

        # Fallback for legacy solution dictionaries.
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
        



    # ============ 3D MATPLOTLIB STATIC PLOT ============
    def plot_3d_trajectory(self, elev=45, azim=40):
        
        fig_mpl = plt.figure(figsize=(10, 8))
        ax = fig_mpl.add_subplot(111, projection='3d')

        # Extract RTN positions (already have states_rtn with columns [R, T, N, vR, vT, vN])
        R = self.states_rtn[:, 0]  # Radial
        T = self.states_rtn[:, 1]  # Tangential
        N = self.states_rtn[:, 2]  # Normal

        # Plot main trajectory
        ax.plot(T, N, R, color=S.TRAJECTORY, linewidth=2.5, zorder=10, label='Trajectory')

        # Start and goal points
        ax.scatter(T[0], N[0], R[0], marker='o', s=100, color=S.START, edgecolor='white', 
                linewidth=2, zorder=20, label='Start')
        ax.scatter(T[-1], N[-1], R[-1], marker='s', s=120, color=S.GOAL, edgecolor='white', 
                linewidth=2, zorder=20, label='Goal')

        # Chief satellite at origin
        ax.scatter(0, 0, 0, marker='*', s=200, color=S.TARGET, edgecolor='white', 
                linewidth=2, zorder=15, label='Target')

        # Plot trajectory shadows on the walls
        alpha = 0.3
        # Determine projection plane positions based on trajectory extent
        R_max, T_max, N_max = R.max(), T.max(), N.max()
        R_min, T_min, N_min = R.min(), T.min(), N.min()
        margin = 1.2
        R_proj = R_min * margin if R_min < 0 else -abs(R_max) * 0.3
        T_proj = T_min * margin if T_min < 0 else -abs(T_max) * 0.3
        N_proj = N_min * margin if N_min < 0 else -abs(N_max) * 0.3

        # Project trajectory onto walls
        ax.plot(T, N, np.full_like(R, R_proj), 'gray', alpha=alpha, linewidth=1, linestyle='--')  # TN plane
        ax.plot(T, np.full_like(N, N_proj), R, 'gray', alpha=alpha, linewidth=1, linestyle='--')  # TR plane
        ax.plot(np.full_like(T, T_proj), N, R, 'gray', alpha=alpha, linewidth=1, linestyle='--')  # NR plane

        # Styling
        ax.set_facecolor('white')
        ax.grid(True, alpha=0.3)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.pane.fill = False
            axis.line.set_color('black')
            axis.line.set_linewidth(1.5)

        ax.set_xlabel("Tangential (T) [m]", fontsize=11, fontweight='bold')
        ax.set_ylabel("Normal (N) [m]", fontsize=11, fontweight='bold')
        ax.set_zlabel("Radial (R) [m]", fontsize=11, fontweight='bold')

        # Set viewing angle
        ax.view_init(elev=elev, azim=azim)

        # Make axes equal aspect
        
        max_range = np.array([R.max()-R.min(), T.max()-T.min(), N.max()-N.min()]).max() / 2.0
        mid_r = (R.max() + R.min()) * 0.5
        mid_t = (T.max() + T.min()) * 0.5
        mid_n = (N.max() + N.min()) * 0.5
        ax.set_xlim(mid_t - max_range, mid_t + max_range)
        ax.set_ylim(-1, 1) #N component
        ax.set_zlim(mid_r - max_range, mid_r + max_range) # R component
        

        ax.legend(loc='upper left', fontsize=9)
        if  self.sol is not None and self.tvec_sec is not None:
            dt = self.tvec_sec[1] - self.tvec_sec[0]
            delta_v = self._compute_delta_v(self.sol)
            plt.title(f'Rendezvous Trajectory (RTN Frame)\nΔV: {delta_v * 1000:.2f} mm/s | Time: {self.tvec_sec[-1]:.1f}s', 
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

        print(f"\nROE Summary:")
        print(f"{'Element':<15} {'Initial':>12} {'Final':>12} {'Change':>12}")
        print(f"{'-'*52}")
        for i in range(6):
            initial = self.states_roe[0, i]
            final = self.states_roe[-1, i]
            change = final - initial
            print(f"{roe_labels[i]:<15} {initial:>12.3f} {final:>12.3f} {change:>12.3f}")


    def plot_relative_distance(self, lim=None):
        # Compute relative distance over time
        R = self.states_rtn[:, 0]  # Radial
        T = self.states_rtn[:, 1]  # Tangential
        N = self.states_rtn[:, 2]  # Normal
        relative_distance = np.sqrt(R**2 + T**2 + N**2)

        plt.figure(figsize=(10, 6))
        plt.plot(self.tvec_sec, relative_distance, color=S.TRAJECTORY, linewidth=2)
        plt.scatter(self.tvec_sec, relative_distance, s=20, color=S.START, edgecolor='white', linewidth=2, zorder=10, marker='o')
        if lim is not None:
            plt.axhline(lim, color=S.KEEP_OUT, linestyle='--', label=f'{lim} m Limit')
            plt.legend(loc='upper right', fontsize=9)
        plt.title('Relative Distance to Chief vs Time', fontsize=14, fontweight='bold')
        plt.xlabel('Time [s]', fontsize=11)
        plt.ylabel('Relative Distance [m]', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xlim(self.tvec_sec[0], self.tvec_sec[-1])


    def plot_subplots(self, plot_time_lines=None):
        fig = plt.figure(figsize=(16, 18))
        fig.suptitle('ROE, RTN, and Relative Distance vs Time', fontsize=16, fontweight='bold')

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

            ax.plot(self.tvec_sec, self.states_roe[:, i], color=roe_colors[i], linewidth=2, label=roe_labels[i])
            ax.scatter(self.tvec_sec[0], self.states_roe[0, i], s=100, color=S.START, edgecolor='white',
                    linewidth=2, zorder=10, marker='o')
            ax.scatter(self.tvec_sec[-1], self.states_roe[-1, i], s=100, color=S.GOAL, edgecolor='white',
                    linewidth=2, zorder=10, marker='s')

            ax.set_xlabel('Time [s]', fontsize=10)
            ax.set_ylabel(roe_labels[i], fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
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

            ax_pos.plot(self.tvec_sec, self.states_rtn[:, i], color=rtn_colors[i], linewidth=2,
                        label=f'{rtn_labels[i]} Position')
            ax_pos.scatter(self.tvec_sec[0], self.states_rtn[0, i], s=100, color=S.START, edgecolor='white',
                        linewidth=2, zorder=10, marker='o')
            ax_pos.scatter(self.tvec_sec[-1], self.states_rtn[-1, i], s=100, color=S.GOAL, edgecolor='white',
                        linewidth=2, zorder=10, marker='s')

            ax_pos.axhline(0, color=S.MUTED, linestyle='-', alpha=0.5, linewidth=0.8)
            ax_pos.set_xlabel('Time [s]', fontsize=10)
            ax_pos.set_ylabel(f'{rtn_labels[i]} [m]', fontsize=11, fontweight='bold')
            ax_pos.grid(True, alpha=0.3)
            ax_pos.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
            if plot_time_lines is not None:
                for time_idx in plot_time_lines:
                    ax_pos.axvline(self.tvec_sec[time_idx], color=S.TIME_LINE, linestyle='--', alpha=0.6, linewidth=1.0)

        for i in range(3):
            ax_vel = fig.add_subplot(rtn_gs[i, 1])
            axes_rtn[i, 1] = ax_vel

            ax_vel.plot(self.tvec_sec, self.states_rtn[:, i + 3], color=rtn_colors[i], linewidth=2,
                        label=f'{rtn_labels[i]} Velocity', linestyle='--')
            ax_vel.scatter(self.tvec_sec[0], self.states_rtn[0, i + 3], s=100, color=S.START, edgecolor='white',
                        linewidth=2, zorder=10, marker='o')
            ax_vel.scatter(self.tvec_sec[-1], self.states_rtn[-1, i + 3], s=100, color=S.GOAL, edgecolor='white',
                        linewidth=2, zorder=10, marker='s')

            ax_vel.axhline(0, color=S.MUTED, linestyle='-', alpha=0.5, linewidth=0.8)
            ax_vel.set_xlabel('Time [s]', fontsize=10)
            ax_vel.set_ylabel(f'{rtn_labels[i]} Velocity [m/s]', fontsize=11, fontweight='bold')
            ax_vel.grid(True, alpha=0.3)
            ax_vel.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
            if plot_time_lines is not None:
                for time_idx in plot_time_lines:
                    ax_vel.axvline(self.tvec_sec[time_idx], color=S.TIME_LINE, linestyle='--', alpha=0.6, linewidth=1.0)

        axes_rtn[0, 0].legend(['Position', 'Start', 'Goal'], loc='best', fontsize=9)
        axes_rtn[0, 1].legend(['Velocity', 'Start', 'Goal'], loc='best', fontsize=9)
        axes_rtn[0, 0].set_title('RTN Position and Velocity vs Time', fontsize=12, fontweight='bold', pad=10)

        # --- Relative distance subplot ---
        ax_dist = fig.add_subplot(outer[2])
        R = self.states_rtn[:, 0]
        T = self.states_rtn[:, 1]
        N = self.states_rtn[:, 2]
        relative_distance = np.sqrt(R**2 + T**2 + N**2)

        ax_dist.plot(self.tvec_sec, relative_distance, color=S.TRAJECTORY, linewidth=2)
        ax_dist.set_title('Relative Distance to Chief vs Time', fontsize=12, fontweight='bold')
        ax_dist.set_xlabel('Time [s]', fontsize=11)
        ax_dist.set_ylabel('Relative Distance [m]', fontsize=11)
        ax_dist.grid(True, alpha=0.3)
        ax_dist.set_xlim(self.tvec_sec[0], self.tvec_sec[-1])
        if plot_time_lines is not None:
            for time_idx in plot_time_lines:
                ax_dist.axvline(self.tvec_sec[time_idx], color=S.TIME_LINE, linestyle='--', alpha=0.6, linewidth=1.0)

       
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
        )

        