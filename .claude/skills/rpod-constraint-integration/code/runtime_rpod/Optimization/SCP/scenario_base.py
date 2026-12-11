"""Shared SCP problem for generated scenarios.

A scenario file subclasses ScenarioSCP and only implements constraint_candidates(self, p);
everything else (variables, dynamics, control limit, terminal state, trust regions,
penalties, constraint integration) is built here, identically for every scenario.
"""
import inspect
import json
from pathlib import Path

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .constraint_materializer import ConstraintMaterializer
from .scvx import solve_cvx_AL_subproblem


class ScenarioSCP(ConstraintMaterializer):
    # Set by the runner to this run's merged parameters (case_params.json + overrides).
    # When unset, case_params.json next to the scenario file is used.
    case_params = None

    def __init__(self, prob):
        self.prob = prob
        self.n_time = prob.n_time
        self.nx = prob.nx
        self.nu = prob.nu
        self.stm = prob.stm
        self.cim = prob.cim
        self.tvec_sec = prob.tvec_sec
        self.psi = prob.psi
        self._cvx_built_AL = False
        self.prob_AL = None
        self.update_flag = True  # flag to indicate when to update references / linearizations
        self.verbose = prob.verbose_scvx
        self.non_convex_constraints = []
        self.convex_constraints = []
        self.convex_slack_vars = []
        self.non_convex_slack_vars = []
        self.build_ocp_cvx_AL()

    def __getattr__(self, name):
        # Delegate all model/state data and utility methods (e.g., compute_f0/compute_P) to parent OCP.
        return getattr(self.prob, name)

    def constraint_candidates(self, p):
        """Return this scenario's constraint candidate dicts. Override in the scenario file."""
        return []

    # Scenario-wide requirement added to every scenario: stay outside a keep-out sphere around the
    # target for the first part of the trajectory. Case parameters override the defaults.
    SCENARIO_KOZ_RADIUS_M = 5.0
    SCENARIO_KOZ_UNTIL_FRAC = 0.8
    SCENARIO_KOZ_MARGIN_M = 0.01  # enforced slightly larger: non-convex constraints are soft

    def scenario_requirements(self, p):
        """Built-in candidates applied to every scenario (not part of constraint_candidates).

        Keep-out sphere of radius scenario_koz_radius_m around the target for the steps whose time
        fraction is <= scenario_koz_until_frac. A radius of 0 disables it. Records self.scenario_koz
        (radius, last step) for the runner's check.
        """
        radius = float(p.get("scenario_koz_radius_m", self.SCENARIO_KOZ_RADIUS_M))
        until = float(p.get("scenario_koz_until_frac", self.SCENARIO_KOZ_UNTIL_FRAC))
        self.scenario_koz = None
        if radius <= 0.0 or until <= 0.0:
            return []
        last = int(np.floor(min(until, 1.0) * (self.n_time - 1) + 1e-9))
        self.scenario_koz = {"radius_m": radius, "until_frac": until, "last_step": last}
        r_enf = radius + self.SCENARIO_KOZ_MARGIN_M
        return [{
            "type": "non-convex",
            "label": "scenario_keep_out",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": last, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: r_enf - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
        }]

    def warm_start_constraints(self, s, a):
        """This scenario's convex constraints written on the warm-start problem's variables.

        Convex constraints are hard in every SCP subproblem, and the first subproblem can only move
        a trust region away from the warm start. Warm-starting from the plain min-fuel path made
        e.g. a keep-in 50 m off-axis infeasible at iteration 0; adding them to the (convex) warm
        start gives SCP a reference that already satisfies them. Callable constraints read self.s /
        self.a when called, so they are re-created on the warm-start expressions.
        """
        saved = self.s, self.a
        self.s, self.a = s, a
        try:
            out = []
            for c in getattr(self, "_convex_candidates", []):
                if callable(c.get("constraint")):
                    out += self._materialize_convex_constraints(dict(c)) or []
            return out
        finally:
            self.s, self.a = saved

    # --- Non-convex constraints along the coast between nodes --------------------------------

    COAST_SAMPLES = 50  # coast points per node interval (run_scenario.py checks the same points)
    _coast_geometry_cache = {}

    def _coast_geometry(self):
        """STMs, ROE->RTN maps and control-input matrices for every coast sample.

        Thrust acts only at nodes, so from node k the chaser coasts: x(tau) = Phi_k(tau) (s_k + B_k a_k).
        Samples tau = i * dt_k / COAST_SAMPLES, i = 1 .. COAST_SAMPLES-1, exactly as
        NonConvexOCP.propagate_ct computes them. Cached per horizon and chief orbit.
        """
        prob = self.prob
        tv = np.asarray(self.tvec_sec, dtype=float)
        key = (tuple(np.round(tv, 6)), tuple(np.round(np.asarray(prob.oe_i, dtype=float), 9)), self.COAST_SAMPLES)
        if key in self._coast_geometry_cache:
            return self._coast_geometry_cache[key]
        dyn = inspect.getmodule(type(prob)).dyn
        n, m = self.n_time, self.COAST_SAMPLES
        oe_nodes = dyn.propagate_oe(prob.oe_i, tv, J2=dyn.J2)
        phi = np.empty((n - 1, m - 1, 6, 6))
        psi = np.empty((n - 1, m - 1, 6, 6))
        cim = np.empty((n - 1, 6, 3))
        for k in range(n - 1):
            cim[k] = prob.f_cim(oe_nodes[k])
            dt = (tv[k + 1] - tv[k]) / m
            for i in range(1, m):
                phi[k, i - 1] = prob.f_stm(oe_nodes[k], i * dt)
                psi[k, i - 1] = prob.f_psi(dyn.propagate_oe(oe_nodes[k], i * dt, J2=dyn.J2))
        geo = (phi, psi, cim)
        self._coast_geometry_cache[key] = geo
        return geo

    def _coast_row_functions(self, row_func):
        """func(Z) and jac(Z) for one row_func over the coasts, in the non-convex constraint format.

        Row k (k < n_time-1) is the worst (largest) value of row_func along the coast from node k to
        node k+1; its gradient is the chain rule through that coast point. The last row is inactive.
        """
        import jax

        phi, psi, cim = self._coast_geometry()
        n, nx, nu, m1 = self.n_time, self.nx, self.nu, self.COAST_SAMPLES - 1
        psi_flat = jnp.asarray(psi.reshape(-1, 6, 6), dtype=jnp.float32)
        row_eval = jax.vmap(row_func, in_axes=(0, 0))
        row_grad = jax.vmap(jax.grad(row_func), in_axes=(0, 0))

        def coast_rows(Z):
            Z = np.asarray(Z, dtype=float)
            x0 = Z[:-1, :nx] + np.einsum("kij,kj->ki", cim, Z[:-1, nx:])
            X = np.einsum("kjab,kb->kja", phi, x0).reshape(-1, nx)
            return np.concatenate([X, np.zeros((X.shape[0], nu))], axis=1)

        def func(Z):
            rows = coast_rows(Z)
            vals = np.asarray(row_eval(jnp.asarray(rows, dtype=jnp.float32), psi_flat), dtype=float).reshape(n - 1, m1)
            out = np.full(n, -1.0, dtype=np.float32)
            out[:-1] = vals.max(axis=1)
            return out

        def jac(Z):
            rows = coast_rows(Z)
            vals = np.asarray(row_eval(jnp.asarray(rows, dtype=jnp.float32), psi_flat), dtype=float).reshape(n - 1, m1)
            j_star = vals.argmax(axis=1)
            idx = np.arange(n - 1) * m1 + j_star
            g = np.asarray(row_grad(jnp.asarray(rows[idx], dtype=jnp.float32), psi_flat[idx]), dtype=float)[:, :nx]
            d_s = np.einsum("ka,kab->kb", g, phi[np.arange(n - 1), j_star])
            out = np.zeros((n, nx + nu), dtype=np.float32)
            out[:-1, :nx] = d_s
            out[:-1, nx:] = np.einsum("kb,kbc->kc", d_s, cim)
            return out

        return func, jac

    def _add_coast_constraints(self, candidates, con_list, x_expr):
        """Enforce every non-convex row_func constraint along the coast between nodes too.

        Constraints only act at the nodes, so a keep-out alone lets the trajectory cut through the
        zone while coasting between them. Each non-convex candidate with a row_func gets a second
        constraint "<label>__coast" (worst coast sample per node interval, linearized and slack-
        penalized like any non-convex constraint) on the same trigger window.
        """
        self.coast_constraints = []
        for c in candidates:
            if c.get("type") != "non-convex" or c.get("row_func") is None or c.get("coast") is False:
                continue
            func, jac = self._coast_row_functions(c["row_func"])
            # The coast from node k to k+1 is constrained only if the constraint applies at both ends.
            # At a window edge the next node may deliberately be where the constraint no longer holds
            # (e.g. a keep-out that ends where the docking approach begins), so the edge coast must
            # be free; constraining it makes the subproblems conflict and the SCP blow up.
            try:
                node_mask = np.asarray(self._compute_trigger_mask(c.get("trigger_condition", "always"), n_rows=self.n_time), dtype=bool)
            except Exception:  # trigger needs a reference trajectory: apply to every coast
                node_mask = np.ones(self.n_time, dtype=bool)
            coast_idx = [k for k in range(self.n_time - 1) if node_mask[k] and node_mask[k + 1]]
            info = {"type": "non-convex", "label": f"{c.get('label')}__coast", "func": func, "jac": jac,
                    "trigger_condition": {"type": "indices", "indices": coast_idx},
                    "inactive_con_value": float(c.get("inactive_con_value", -1.0)),
                    "tol": c.get("tol")}  # between-nodes check tolerance, in the row_func's units
            self.non_convex_constraint_func_setup(info, con_list, x_expr, self.zref_sa_param)
            self.coast_constraints.append({"label": c.get("label"), "func": func,
                                           "trigger_condition": info["trigger_condition"]})

    def _scenario_params(self):
        if isinstance(type(self).case_params, dict):
            return dict(type(self).case_params)
        params_path = Path(inspect.getfile(type(self))).resolve().parent / "case_params.json"
        if params_path.exists():
            with params_path.open("r", encoding="utf-8-sig") as f:
                raw = json.load(f)
            return raw if isinstance(raw, dict) else {}
        return {}

    def build_ocp_cvx_AL(self):
        """
        Build the CVX problem once, with Parameters for all
        quantities that change across SCP iterations.
        """
        n_time = self.n_time

        # scaled (non-dimensional) variables
        self.s_scl = cp.Variable((n_time, self.nx), name='s_scl')
        self.a_scl = cp.Variable((n_time, self.nu), name='a_scl')
        self.xi   = cp.Variable((self.nx,), name="xi")
        self.zeta = cp.Variable((n_time,), nonneg=True, name="zeta")

        # Parameters (store on self)
        self.s_sclref_param   = cp.Parameter((n_time, self.nx), name="s_sclref")
        self.a_sclref_param   = cp.Parameter((n_time, self.nu), name="a_sclref")
        self.pen_lambda_param = cp.Parameter((self.nx,), name="pen_lambda")
        self.pen_mu_param     = cp.Parameter((n_time,), nonneg=True, name="pen_mu")
        self.pen_w_param      = cp.Parameter(nonneg=True, name="pen_w")
        self.convex_pen_param = cp.Parameter(nonneg=True, name="convex_pen")
        self.nonconvex_pen_param = cp.Parameter(nonneg=True, name="nonconvex_pen")
        self.jac_ps_param     = cp.Parameter((n_time - 1, self.nx + self.nu), name="jac_ps")
        self.con_ref_ps_param = cp.Parameter((n_time - 1,), name="con_ref_ps")
        self.zref_sa_param    = cp.Parameter((n_time, self.nx + self.nu), name="zref_sa")
        self.rk_param         = cp.Parameter(nonneg=True, name="rk")
        self.Da_param         = cp.Parameter((self.nu, self.nu), name="Da")
        self.Ds_param         = cp.Parameter((self.nx, self.nx), name="Ds")
        self.cs_param         = cp.Parameter((self.nx,), name="cs")
        self.ca_param         = cp.Parameter((self.nu,), name="ca")
        self.s0_param = cp.Parameter((self.nx,), name="s0")
        self.sf_param = cp.Parameter((self.nx,), name="sf")

        # physical variables
        self.s = self.s_scl @ self.Ds_param + self.cs_param[None, :]
        self.a = self.a_scl @ self.Da_param + self.ca_param[None, :]

        z = {"state": self.s, "action": self.a}

        con = []
        # initial condition
        con += [self.s[0] == self.s0_param]

        # dynamics constraints
        con += [self.s[i+1] == self.stm[i] @ (self.s[i] + self.cim[i] @ self.a[i]) for i in range(n_time-1)]

        # control limits
        con += [cp.norm(self.a[i]) <= param.u_max for i in range(n_time)]

        # terminal constraint (hit the final state exactly)
        con += [self.s[-1] - self.sf_param == 0]

        # Trust regions (scaled variables)
        con += [cp.norm(cp.reshape((self.s_scl - self.s_sclref_param), (-1,), "F"), "inf") <= self.rk_param]
        con += [cp.norm(cp.reshape((self.a_scl - self.a_sclref_param), (-1,), "F"), "inf") <= self.rk_param]

        # Scenario constraints
        psi_jax = jnp.asarray(self.psi, dtype=jnp.float32)
        self.params = self._scenario_params()
        constraint_candidates = list(self.constraint_candidates(self.params) or [])
        self.constraint_labels = [c.get("label") for c in constraint_candidates]
        self._convex_candidates = [c for c in constraint_candidates if c.get("type") == "convex"]
        # Scenario-wide requirements (every scenario): added after the scenario's own candidates.
        constraint_candidates += self.scenario_requirements(self.params)

        # Passive safety (ellipsoidal keep-out along the free drift after each node) when the caller
        # enables it (Test_RPOD flags). Its rows come first in h and share pen_mu[:n_time]; zeta is
        # their slack. Scenario keep-outs are enforced between nodes by _add_coast_constraints instead.
        if getattr(self.prob, "use_passive_safety", False):
            con += [self.con_ref_ps_param
                    + cp.sum(cp.multiply(self.jac_ps_param, cp.hstack([self.s[:-1], self.a[:-1]])), axis=1)
                    <= self.zeta[:-1]]

        self.convex_constraints = []
        self.convex_slack_vars = []
        self.non_convex_constraints = []
        self.non_convex_slack_vars = []
        x_expr = cp.hstack([self.s, self.a])
        self.integrate_constraint_candidates(constraint_candidates, con, x_expr, self.zref_sa_param, psi_jax)
        self._add_coast_constraints(constraint_candidates, con, x_expr)

        f0 = self.compute_f0(z)
        P  = self.compute_P(self.xi, self.zeta,
                            self.pen_lambda_param, self.pen_mu_param, self.pen_w_param)
        convex_slack_penalty = 0.0
        if self.convex_slack_vars:
            convex_slack_penalty = self.convex_pen_param * cp.sum(cp.hstack(self.convex_slack_vars))
        non_convex_slack_penalty = 0.0
        if self.non_convex_slack_vars:
            non_convex_slack_penalty = self.nonconvex_pen_param * cp.sum(cp.hstack(self.non_convex_slack_vars))

        self._f0_expr, self._P_expr = f0, P
        self._convex_slack_penalty_expr = convex_slack_penalty
        self._non_convex_slack_penalty_expr = non_convex_slack_penalty
        self.prob_AL = cp.Problem(cp.Minimize(f0 + P + convex_slack_penalty + non_convex_slack_penalty), con)

        self._cvx_built_AL = True

    @staticmethod
    def set_param(param, val):
        arr = np.asarray(val, dtype=np.float32)
        if arr.shape != param.shape:
            raise ValueError(f"{param.name()} shape mismatch {arr.shape} vs {param.shape}")
        if arr.ndim == 2:
            arr = np.asfortranarray(arr)
        elif arr.ndim == 1:
            arr = np.ascontiguousarray(arr)
        param.value = arr

    def solve_cvx_AL(self):
        return solve_cvx_AL_subproblem(self)
