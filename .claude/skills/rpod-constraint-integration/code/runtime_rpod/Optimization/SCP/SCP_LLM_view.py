import cvxpy as cp
import numpy as np
from . import parameters as param
import jax.numpy as jnp
from .constraint_materializer import ConstraintMaterializer
from .scvx import solve_cvx_AL_subproblem



class scvx_problem_setup(ConstraintMaterializer):
    def __init__(self, prob):
        self.prob = prob
        self.n_time = prob.n_time
        self.nx = prob.nx
        self.nu = prob.nu
        self.stm = prob.stm
        self.cim = prob.cim
        self.t_vec = prob.tvec_sec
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
        self.zref_sa_param    = cp.Parameter((n_time - 1, self.nx + self.nu), name="zref_sa")
        self.rk_param         = cp.Parameter(nonneg=True, name="rk")
        self.Da_param         = cp.Parameter((self.nu, self.nu), name="Da")
        self.Ds_param         = cp.Parameter((self.nx, self.nx), name="Ds")
        self  .cs_param       = cp.Parameter((self.nx,), name="cs")
        self.ca_param         = cp.Parameter((self.nu,), name="ca")
        self.s0_param = cp.Parameter((self.nx,), name="s0")
        self.sf_param = cp.Parameter((self.nx,), name="sf")

        # physical variables
        self.s = self.s_scl @ self.Ds_param + self.cs_param[None, :]
        self.a = self.a_scl @ self.Da_param + self.ca_param[None, :]

        z = {"state": self.s, "action": self.a}

        con = []
        # intitial condition
        con += [self.s[0] == self.s0_param]

        # dynamics constraints 
        con += [self.s[i+1] == self.stm[i] @ (self.s[i] + self.cim[i] @ self.a[i]) for i in range(n_time-1)]

        # control limits
        con += [cp.norm(self.a[i]) <= param.u_max for i in range(n_time)]

        # terminal constraint 
        con += [self.s[-1] - self.sf_param == 0] # removed == self.xi since I want it to hit the final state

        # Passive safety (note: see comment below about linearization form)
        #con += [self.con_ref_ps_param
        #        + cp.sum(cp.multiply(self.jac_ps_param, cp.hstack([self.s[:-1], self.a[:-1]])), axis=1)
        #        <= self.zeta[:-1]]

        # Trust regions (scaled variables)
        con += [cp.norm(cp.reshape((self.s_scl - self.s_sclref_param), (-1,), "F"), "inf") <= self.rk_param]
        con += [cp.norm(cp.reshape((self.a_scl - self.a_sclref_param), (-1,), "F"), "inf") <= self.rk_param]


        #### Generated code start #######################################################################
        psi_jax = jnp.asarray(self.psi[:-1], dtype=jnp.float32)
 
        constraint_candidates = []

        #### Generated code end #############################################################################
        self.convex_constraints = []
        self.convex_slack_vars = []
        self.non_convex_constraints = []
        self.non_convex_slack_vars = []
        self.integrate_constraint_candidates(
            constraint_candidates,
            con,
            cp.hstack([self.s[:-1], self.a[:-1]]),
            self.zref_sa_param,
            psi_jax,
        )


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

        # print("DPP check:", self.prob_AL.is_dpp())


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
    





 
