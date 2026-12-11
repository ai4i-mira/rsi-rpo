
import os,sys 
import numpy as np
import time


# /runtime_rpod/
from pathlib import Path


root_folder = Path(__file__).resolve().parents[2]
if str(root_folder) not in sys.path:
    sys.path.append(str(root_folder))

import Optimization.SCP.parameters as param
from .SCP_LLM_view import scvx_problem_setup
from .optimization_SCVX import NonConvexOCP
import matplotlib.pyplot as plt
from Plotting.RPOD_plotter import RPOD_plotter
from Plotting.debug_plotting import plot_slack_aggregate_diagnostics
import Dynamics.dynamics as dyn
from .scvx import *

class Test_RPOD:
    def __init__(self, scvx_class=None, ocp_target_class=None):
        """
        Initialize RPOD test harness with an injectable SCVX subproblem class.

        Args:
            scvx_class: Preferred argument. Class implementing the SCVX problem setup.
            ocp_target_class: Backward-compatible alias for scvx_class.
        """
        if scvx_class is not None and ocp_target_class is not None:
            raise ValueError("Provide only one of scvx_class or ocp_target_class.")

        self.scvx_class = scvx_class if scvx_class is not None else ocp_target_class
        if self.scvx_class is None:
            self.scvx_class = scvx_problem_setup

        self.ocp = None
        self.sol = None
        self.plotter = None

        self.roe0 = np.array([0, -100, 0,0,0,0])
        self.roe_f = np.array([0, 100, 0,0,0,0])

        self.ntime = param.n_time
        self.chance = False
        self.ct = False
        self.use_passive_safety = False
        self.safety_horizon_sec = None  # None: param.t_safe_sec (one orbit)
        self.koz_dim = None             # None: param.dim_koz
        self.ps_active = None           # None: every node

        self.wyp = np.array([])  # No waypoint
        self.t_idx_wyp = np.array([])  # No waypoint index


        self.current_obs =  {'state':self.roe0, 'goal':self.roe_f, 'ttg':param.tf_sec, 'dt':param.dt_sec, 'oe':param.oec0}
        self.oec = dyn.propagate_oe(param.oec0, param.tvec_sec)


    def setup_ocp(self):
        
        self.ocp = NonConvexOCP(
            prob_definition={
                't_i' : 0,  # Initial time INDEX (0-based index into tvec_sec array)
                't_f' : self.ntime,  # Final time INDEX (0-based index into tvec_sec array, should be the size of the array)
                'tvec_sec' : param.tvec_sec,  # Array of time values in seconds (e.g., np.linspace output with n_time_rpod elements)
                'chance' : self.chance,
                'current_obs' : self.current_obs,
                'waypoint_times' : self.t_idx_wyp,
                'waypoints' : self.wyp,
                'ct':self.ct,
                'use_passive_safety': self.use_passive_safety,
                'safety_horizon_sec': self.safety_horizon_sec,
                'koz_dim': param.dim_koz if self.koz_dim is None else self.koz_dim,
                'ps_active': self.ps_active,
                'verbose': False
                # 'type': "feasibility"
    }
    ,scvx_class=self.scvx_class
        )


    def get_warm_start(self):
        warm_start = self.ocp.ocp_cvx()
        z_ref = warm_start["z"]
        self.ocp.zref = z_ref  # Set the initial reference for SCP to the warm start solution
        self.ocp.sol_0 = {"z": z_ref}  # Set the initial reference for SCP to the warm start solution
        return warm_start

    def solve_problem(self):

        prob = self.ocp
        
        # Generate convex warmstart first
        self.get_warm_start()
        
        s_ref = prob.zref.get("state", None)
        u_ref = prob.zref.get("action", None)
        
        prob.convexified_problem = False
        
        prob.verbose_scvx = True
        prob.verbose = False
        prob.max_scvx_iterations = 50
        # Never switch passive safety off here: the subproblem may have enabled it at build time
        # (scenario keep-out zones), and the built constraint and h must agree.
        if self.use_passive_safety:
            prob.use_passive_safety = True
        prob.generate_scaling(s_ref, u_ref)
        prob.type = "min_fuel"

        sol = solve_scvx(prob)

        self.sol = sol
        







        
    def plot_results(
        self,
        mode="all",
        plot_time_lines=None,
        koz_radius=20.0,
        r_gate=30.0,
        pretty_individual=False,
        show_cone=False,
        cone_window=None,
        cone_half_angle_deg=20.0,
        cone_t_extent=80.0,
        cone_direction="-T",
    ):
        if self.sol is not None:
            # solve_scvx returns (sol_data, log); plotting expects sol_data dict
            sol_plot = self.sol[0] if isinstance(self.sol, tuple) else self.sol
            if sol_plot is None or sol_plot.get("z") is None or sol_plot["z"].get("state") is None:
                status = sol_plot.get("status") if isinstance(sol_plot, dict) else type(sol_plot)
                print(f"No plottable trajectory in solution (status: {status}).")
                return
            tvec_plot = self.ocp.tvec_sec if self.ocp is not None else param.tvec_sec
            self.plotter = RPOD_plotter(sol_plot, tvec_plot, self.oec, self.ocp.psi)
            if mode == "all":
                self.plotter.plot_3d_trajectory()
                self.plotter.plot_relative_distance(koz_radius=koz_radius)
                self.plotter.plot_roe()
            elif mode == "3d":
                self.plotter.plot_3d_trajectory()
            elif mode == "dist":
                self.plotter.plot_relative_distance(koz_radius=koz_radius)
            elif mode == "roe":
                self.plotter.plot_roe()
            elif mode == "rtn":
                self.plotter.plot_RTN()

            elif mode == "subplots":
                self.plotter.plot_subplots(plot_time_lines=plot_time_lines)
            elif mode == "pretty":
                self.plotter.plot_pretty_dashboard(
                    r_ko=koz_radius,
                    gate_window=plot_time_lines,
                    cone_window=cone_window,
                    r_gate=r_gate,
                    individual=pretty_individual,
                    show_cone=show_cone,
                    cone_half_angle_deg=cone_half_angle_deg,
                    cone_t_extent=cone_t_extent,
                    cone_direction=cone_direction,
                )
            elif mode == "pretty_individual":
                self.plotter.plot_pretty_dashboard(
                    r_ko=koz_radius,
                    gate_window=plot_time_lines,
                    cone_window=cone_window,
                    r_gate=r_gate,
                    individual=True,
                    show_cone=show_cone,
                    cone_half_angle_deg=cone_half_angle_deg,
                    cone_t_extent=cone_t_extent,
                    cone_direction=cone_direction,
                )
            else:
                print("Invalid plot mode. Please choose from 'all', '3d', 'dist', 'roe', 'rtn', 'subplots', 'pretty', or 'pretty_individual'.")
        else:
            print("No solution to plot. Please solve the OCP first.")

    def plot_slack_debug(self, eps_opt=1e-3, eps_feas=1e-3):
        if self.sol is None:
            print("No solution to plot. Please solve the OCP first.")
            return

        sol_log = self.sol[1] if isinstance(self.sol, tuple) and len(self.sol) > 1 else None
        if not isinstance(sol_log, dict):
            print("Slack debug plot requires solver log dictionary from solve_scvx.")
            return

        plot_slack_aggregate_diagnostics(sol_log, eps_opt=eps_opt, eps_feas=eps_feas)