"""
SCVx* algorithm, a convergence-guaranteed SCP algorithm for non-convex optimal control problems.
Reference: Oguri, "Successive Convexification with Feasibility Guarantee via Augmented Lagrangian for Non-Convex Optimal Control Problems" (2024)
Through a rigorous defintion of the trust region and penalty weight, the algorithm guarantees the convergence to a stationary point of the original problem.
"""

import re
import cvxpy as cp
import numpy as np
import scipy as sp
import time

# Subproblem solvers, tried in order until one returns optimal (see solve_cvx_AL_subproblem).
_INSTALLED_SOLVERS = set(cp.installed_solvers())
SUBPROBLEM_SOLVERS = [(name, opts) for name, opts in [
    ("CLARABEL", {}),
    ("ECOS", {}),
    ("SCS", {"eps": 1e-4, "max_iters": 20000}),
] if name in _INSTALLED_SOLVERS]


def solve_cvx_AL_subproblem(subproblem):
    if not subproblem._cvx_built_AL:
        subproblem.build_ocp_cvx_AL()

    # --- Update references / linearizations if flagged ---
    if subproblem.update_flag:
        zref_scl = getattr(subproblem, "zref_scl", None)
        has_scaled_ref = (
            isinstance(zref_scl, dict)
            and isinstance(zref_scl.get("state", None), np.ndarray)
            and isinstance(zref_scl.get("action", None), np.ndarray)
        )

        if has_scaled_ref:
            s_scl_ref = zref_scl["state"]
            a_scl_ref = zref_scl["action"]
        else:
            # Fallback for first iteration or legacy callers: derive scaled refs from physical refs.
            s_scl_ref = (subproblem.zref["state"] - subproblem.cs[None, :]) @ subproblem.invDs
            a_scl_ref = (subproblem.zref["action"] - subproblem.ca[None, :]) @ subproblem.invDa

        subproblem.set_param(subproblem.s_sclref_param, s_scl_ref)
        subproblem.set_param(subproblem.a_sclref_param, a_scl_ref)

        # these do not need to be updated every time, but it's easier this way
        subproblem.set_param(subproblem.s0_param, subproblem.state_init)
        subproblem.set_param(subproblem.sf_param, subproblem.state_final)
        subproblem.set_param(subproblem.Ds_param, subproblem.Ds)
        subproblem.set_param(subproblem.Da_param, subproblem.Da)
        subproblem.set_param(subproblem.cs_param, subproblem.cs)
        subproblem.set_param(subproblem.ca_param, subproblem.ca)

        zref_phys_n1 = np.hstack([subproblem.zref["state"][:-1], subproblem.zref["action"][:-1]])
        zref_phys = np.hstack([subproblem.zref["state"], subproblem.zref["action"]])
        subproblem.set_param(subproblem.zref_sa_param, zref_phys)
        subproblem.set_param(subproblem.jac_ps_param, subproblem.jac_ps_tmp[:-1])
        subproblem.set_param(subproblem.con_ref_ps_param,
            subproblem.con_ref_ps_tmp[:-1] - np.sum(subproblem.jac_ps_tmp[:-1] * zref_phys_n1, axis=1))

        for constraint_info in subproblem.non_convex_constraints:
            subproblem.update_non_convex_constraint(
                constraint_info,
                constraint_info["jac_param"],
                constraint_info["con_value_param"],
                zref_phys,
            )

    subproblem.set_param(subproblem.pen_lambda_param, subproblem.pen_λ)
    pen_mu_ps = np.maximum(np.asarray(subproblem.pen_μ[:subproblem.n_time], dtype=np.float32), 0.0)
    subproblem.set_param(subproblem.pen_mu_param, pen_mu_ps)
    subproblem.pen_w_param.value = float(subproblem.pen_w)
    subproblem.convex_pen_param.value = float(subproblem.convex_pen)
    subproblem.nonconvex_pen_param.value = float(subproblem.nonconvex_pen)
    subproblem.rk_param.value    = float(subproblem.rk)

    status = "infeasible"
    z_opt = None
    z_scl_opt = None
    solve_error = None
    solver_used = None

    # Try each solver in turn until one returns optimal. The subproblem is never truly unbounded
    # (every objective term is bounded below), so 'unbounded' or a raise is a numerical failure.
    # CLARABEL stalls on some ill-conditioned subproblems (e.g. two keep-outs plus their coast rows)
    # where ECOS solves cleanly and SCS wrongly reports 'unbounded'.
    for solver_name, opts in SUBPROBLEM_SOLVERS:
        if solver_used is not None:
            print(f"Solver {solver_used} returned status '{status}', attempting fallback solver {solver_name}.")
        try:
            # Reset cache to avoid stale canonicalization artifacts between solves.
            subproblem.prob_AL._solver_cache.clear()
            subproblem.prob_AL.solve(solver=solver_name, verbose=subproblem.verbose, warm_start=True, **opts)
            status = subproblem.prob_AL.status
            solve_error = None
        except Exception as e:
            solve_error = e
            status = f"solver_error: {type(e).__name__}: {e}"
        solver_used = solver_name
        if status in ("optimal", "optimal_inaccurate"):
            break

    if status not in ("optimal", "optimal_inaccurate") and "0" not in status:
        z_opt = None
    else:
        # Retrieve raw values from the decision variables.
        soln = subproblem.prob_AL.solution
        pv = soln.primal_vars
        var_by_name = {v.name(): v for v in subproblem.prob_AL.variables()}
        s_scl_id = var_by_name["s_scl"].id
        a_scl_id = var_by_name["a_scl"].id
        xi_id    = var_by_name["xi"].id
        zeta_id  = var_by_name["zeta"].id

        s_scl_val = pv[s_scl_id].reshape(var_by_name["s_scl"].shape, order="F")
        a_scl_val = pv[a_scl_id].reshape(var_by_name["a_scl"].shape, order="F")
        s_opt = s_scl_val @ subproblem.Ds + subproblem.cs[None, :]
        a_opt = a_scl_val @ subproblem.Da + subproblem.ca[None, :]
        z_opt = {"state": s_opt, "action": a_opt}
        z_scl_opt = {
            "state": np.array(s_scl_val, copy=True),
            "action": np.array(a_scl_val, copy=True),
        }
        ξ_opt = pv[xi_id].reshape(var_by_name["xi"].shape, order="F")
        ζ_opt = pv[zeta_id].reshape(var_by_name["zeta"].shape, order="F")

        f0_opt = subproblem.compute_f0(z_opt).value
        pen_mu_ps = np.maximum(np.asarray(subproblem.pen_μ[:subproblem.n_time], dtype=float), 0.0)
        P_opt  = subproblem.compute_P(ξ_opt, ζ_opt, subproblem.pen_λ, pen_mu_ps, subproblem.pen_w).value
        convex_slack_sum = 0.0
        convex_slack_weighted = 0.0
        non_convex_slack_sum = 0.0
        non_convex_slack_weighted = 0.0
        slack_total = 0.0
        slack_weighted = 0.0

        if subproblem.convex_slack_vars:
            convex_slack_vals = []
            for slack_var in subproblem.convex_slack_vars:
                if slack_var.value is None:
                    continue
                convex_slack_vals.append(np.asarray(slack_var.value, dtype=np.float32))
            if convex_slack_vals:
                convex_slack_sum = float(np.sum(np.hstack(convex_slack_vals)))
                convex_slack_weighted = float(subproblem.convex_pen * convex_slack_sum)

        if subproblem.non_convex_slack_vars:
            slack_vals = []
            for slack_var in subproblem.non_convex_slack_vars:
                if slack_var.value is None:
                    continue
                slack_vals.append(np.asarray(slack_var.value, dtype=np.float32))
            if slack_vals:
                non_convex_slack_sum = float(np.sum(np.hstack(slack_vals)))
                non_convex_slack_weighted = float(subproblem.nonconvex_pen * non_convex_slack_sum)

        slack_total = convex_slack_sum + non_convex_slack_sum
        slack_weighted = convex_slack_weighted + non_convex_slack_weighted
        L_opt  = f0_opt + P_opt + slack_weighted

        convex_slack_by_constraint = {}
        for c_info, slack_var in zip(subproblem.convex_constraints, subproblem.convex_slack_vars):
            if slack_var.value is None:
                continue
            convex_slack_by_constraint[c_info["label"]] = np.asarray(slack_var.value, dtype=np.float32)

        non_convex_slack_by_constraint = {}
        for c_info in subproblem.non_convex_constraints:
            slack_var = c_info.get("slack_var")
            if slack_var is None or slack_var.value is None:
                continue
            non_convex_slack_by_constraint[c_info["label"]] = np.asarray(slack_var.value, dtype=np.float32)

    if z_opt is None:
        f0_opt, P_opt, L_opt = None, None, None
        ξ_opt, ζ_opt, s_opt, a_opt = None, None, None, None
        z_scl_opt = None
        convex_slack_sum = None
        convex_slack_weighted = None
        non_convex_slack_sum = None
        non_convex_slack_weighted = None
        slack_total = None
        slack_weighted = None
        convex_slack_by_constraint = None
        non_convex_slack_by_constraint = None

        # Preserve the real solver failure reason instead of masking it as infeasible.
        if solve_error is not None:
            status = f"solver_error: {type(solve_error).__name__}: {solve_error}"

    sol = {
        "z": z_opt, "z_scl": z_scl_opt, "ξ": ξ_opt, "ζ": ζ_opt, "status": status,
        "L": L_opt, "f0": f0_opt, "P": P_opt,
        "s_opt": s_opt, "a_opt": a_opt, "cost": f0_opt,
        "solver": solver_used,
        "convex_penalty": float(subproblem.convex_pen) if z_opt is not None else None,
        "non_convex_penalty": float(subproblem.nonconvex_pen) if z_opt is not None else None,
        "convex_slack_penalty": float(subproblem.convex_pen) if z_opt is not None else None,
        "non_convex_slack_penalty": float(subproblem.nonconvex_pen) if z_opt is not None else None,
        "convex_slack_sum": convex_slack_sum,
        "convex_slack_weighted": convex_slack_weighted,
        "non_convex_slack_sum": non_convex_slack_sum,
        "non_convex_slack_weighted": non_convex_slack_weighted,
        "total_slack_sum": slack_total,
        "total_slack_weighted": slack_weighted,
        "convex_slack_by_constraint": convex_slack_by_constraint,
        "non_convex_slack_by_constraint": non_convex_slack_by_constraint,
    }

    # reset the update flag
    subproblem.update_flag = False
    return sol


def _snapshot_solution(sol):
    """Create a detached copy of a solution dictionary for history logging."""
    out = {}
    for key, val in sol.items():
        if isinstance(val, np.ndarray):
            out[key] = np.array(val, copy=True)
        elif isinstance(val, dict):
            child = {}
            for ckey, cval in val.items():
                if isinstance(cval, np.ndarray):
                    child[ckey] = np.array(cval, copy=True)
                else:
                    child[ckey] = cval
            out[key] = child
        else:
            out[key] = val
    return out

# hyperparameter set 
class SCVxParams: 
    def __init__(self):
        self.iter_max = 50 # maximum number of SCvx iterations
        self.α = np.array([2, 2]) # trust region expansion / contraction factors
        self.β = 1.5 # weight update factor for the AL penalty
        self.β_slack = 1.4 # weight update factor for the slack penalty (reduced from 2.0 to prevent exponential growth)
        self.γ = 0.9 # delta update factor for the optimality condition
        self.ρ = np.array([-1e-4, 0.2, 0.7]) # thresholds for accepting/rejecting SCvx iterations based on the ratio of actual to predicted cost reduction
        self.r_minmax = np.array([1e-6, 10]) # minimum and maximum trust region radius
        self.r0 = 10.0 # initial trust region radius
        self.w0 = 10 # initial penalty weight for the AL penalty
        self.w_slack0 = 1e5 # initial penalty weight for the slack variables (reduced from 1e6 for better conditioning)
        self.ϵopt  = 1e-5 # optimality tolerance for convergence (based on the predicted cost reduction ΔJ)
        self.ϵfeas = 1e-2  # feasibility tolerance for convergence (based on the constraint violation measure χ)
        self.wmax = 1e6 # maximum penalty weight for the AL penalty to prevent numerical issues
        self.w_slackmax = 5e7 # maximum penalty weight for the slack variables to prevent numerical issues (conservative cap)
        self.slack_tol = 1e-6 # tolerance for the total slack sum to trigger the slack penalty update
        self.ϵslack = 1e-6 # convergence tolerance for total slack
        self.L_stag_tol = 1e-8 # objective stagnation tolerance for convergence fallback
        self.k_stag_min = 8 # minimum iterations before enabling stagnation-based convergence
        self.verbose_scvx = True # whether to print detailed logs during SCvx iterations
        self.reject_count_threshold = 3 # number of consecutive rejections before aggressive penalty update


# def scvx_update_weights(z, prob,β):
def scvx_update_weights(prob,β):
    #print('======= weight update! =========')
        
    prob.pen_λ += prob.pen_w * prob.gref
    prob.pen_μ += prob.pen_w * prob.href
    prob.pen_μ[prob.pen_μ < 0.0] = 0
    prob.pen_w *= β
    
    return prob 


def scvx_update_slack_weight(prob, beta_slack, slack_tol, w_slackmax, force_update=False):
    """Update slack penalty weights only when slack exceeds tolerance or force_update is True.
    
    Args:
        prob: optimization problem
        beta_slack: multiplicative factor for penalty growth
        slack_tol: tolerance threshold for slack sum
        w_slackmax: maximum penalty weight cap
        force_update: if True, update penalty regardless of slack_tol (emergency only)
    """
    total_slack = getattr(prob, "candidate_slack_sum", 0.0)
    if total_slack is None:
        total_slack = 0.0
    
    if force_update or total_slack > slack_tol:
        prob.convex_pen = min(prob.convex_pen * beta_slack, w_slackmax)
        prob.nonconvex_pen = min(prob.nonconvex_pen * beta_slack, w_slackmax)
        if getattr(prob, "verbose_scvx", False) and not force_update:
            print(f"  [Slack weight update] slack={total_slack:.2e} exceeds tol={slack_tol:.2e}, "
                  f"new penalties: convex={prob.convex_pen:.2e}, nonconvex={prob.nonconvex_pen:.2e}")
    return prob


def scvx_update_delta(δ, γ, ΔJ):
    return γ * δ if δ < 1e10 else abs(ΔJ) 


def scvx_update_r(r, α, ρ, ρk, r_minmax):
    α1, α2 = α
    _, ρ1, ρ2 = ρ   # ρ0 < ρ1 < ρ2
    r_min, r_max = r_minmax
     
    if ρk < ρ1:
        return np.max([r/α1, r_min])
    elif ρk < ρ2:
        return r    # no change in the trust region 
    else:
        return np.min([α2*r, r_max])


def scvx_compute_dJdL(sol, sol_prev, prob, iter):
    """
    a dictionary "z" will contain all regualr and slack variables that are optimzied in the problem. 
    """
        
    g_sol, dg_sol = prob.compute_g(sol["z"])
    h_sol, dh_sol = prob.compute_h(sol["z"])
        
    def _slack_weighted_with_current_penalty(sol_dict):
        if not isinstance(sol_dict, dict):
            return 0.0
        c_sum = sol_dict.get("convex_slack_sum", 0.0)
        nc_sum = sol_dict.get("non_convex_slack_sum", 0.0)
        c_sum = 0.0 if c_sum is None else float(c_sum)
        nc_sum = 0.0 if nc_sum is None else float(nc_sum)
        return float(prob.convex_pen) * c_sum + float(prob.nonconvex_pen) * nc_sum

    slack_weighted_curr = _slack_weighted_with_current_penalty(sol)
    slack_weighted_prev = _slack_weighted_with_current_penalty(sol_prev)

    J0 = prob.compute_f0(sol["z"]).value      + prob.compute_P(g_sol,     h_sol).value      + slack_weighted_curr
    J1 = prob.compute_f0(sol_prev["z"]).value + prob.compute_P(prob.gref, prob.href).value   + slack_weighted_prev

    if sol.get("L", None) is not None:
        L = float(sol["L"])
    else:
        L = prob.compute_f0(sol["z"]).value + prob.compute_P(sol["ξ"], sol["ζ"]).value + slack_weighted_curr
    
    ΔJ = J1 - J0 
    ΔL = J1 - L 
    
    h_p = np.array([ele if ele >= 0 else 0 for ele in h_sol]) 
    χ = np.linalg.norm(np.hstack((g_sol, h_p)))
    
    # assert np.abs(L - sol["L"]) < 1e-6, "L must be equal to the one computed in cvxpy! "    
    
    if ΔL < 0 and iter!=0 and prob.verbose_scvx:
        # raise ValueError("ΔL must be positive! ")
        print("WARNING: ΔL must be positive! ")
        
    return ΔJ, ΔL, χ, g_sol, dg_sol, h_sol, dh_sol


# main routine 
def solve_scvx(prob):
    """
    General routine for SCvx*.
    Oguri, "Successive Convexification with Feasibility Guarantee via Augmented Lagrangian for Non-Convex Optimal Control Problems" (2023).  

    input variables: 
        z: optimization variables
        r: trust region
        w: penalty weight
        ϵopt: optimality tolerance
        ϵfeas: feasibility tolerance
        ρ0, ρ1, ρ2: trust region thresholds   
        α1, α2, β, γ: trust region / weight update parameters
        sol_0: initial solution dict
    return: 
        zopt: optimal solution
        log: log dictionary 
    """

    param: SCVxParams = SCVxParams() if not hasattr(prob, "scvx_param") else prob.scvx_param
    prob.rk, prob.pen_w = param.r0, param.w0
    prob.convex_pen = param.w_slack0
    prob.nonconvex_pen = param.w_slack0
    prob.candidate_slack_sum = 0.0
    prob.consecutive_rejections = 0  # Track consecutive rejections to detect stalls

    # make a initial solution dictionary    
    sol_prev = prob.sol_0 
    if not isinstance(sol_prev, dict):
        raise ValueError("sol_0 must be a dict with at least key 'z'.")

    z0 = sol_prev.get("z", None)
    if z0 is None or z0.get("state", None) is None or z0.get("action", None) is None:
        raise ValueError("sol_0['z'] must contain both 'state' and 'action' arrays.")

    # Initialize scaled reference cache so trust-region updates remain in scaled coordinates.
    if sol_prev.get("z_scl", None) is None:
        sol_prev["z_scl"] = {
            "state": (z0["state"] - prob.cs[None, :]) @ prob.invDs,
            "action": (z0["action"] - prob.ca[None, :]) @ prob.invDa,
        }
    prob.zref_scl = sol_prev["z_scl"]

    g, dg = prob.compute_g(sol_prev["z"])
    h, dh = prob.compute_h(sol_prev["z"])
    prob.gref, prob.href = g, h
    prob.dgref, prob.dhref = dg, dh
    prob.pen_λ, prob.pen_μ = np.full(np.shape(g), 0.0), np.full(np.shape(h), 0.0) # give a small value to avoid zero multiplier
    # print("initial h:", h[0])
    # if not np.any(h>0):
    #     print("WARNING: initial solution is feasible, so this SCP is likely not necessary...")
    # else:
    #     print("initial solution is infeasible... proceeding with SCP... ")    


    # initialization 
    k = 0 
    ΔJ, χ, δ = np.inf, np.inf, np.inf
    slack_metric = np.inf
    sol = {"L": 1.0}
    log = {
        "ϵopt":[], "ϵfeas":[], "f0":[], "P":[], "L":[], "ΔL":[],
        "ρk": [], "accepted": [],
        "slack_sum": [], "slack_weighted": [],
        "convex_slack_sum": [], "convex_slack_weighted": [],
        "non_convex_slack_sum": [], "non_convex_slack_weighted": [],
        "convex_slack_penalty": [], "non_convex_slack_penalty": [],
        "pen_w": [], "pen_λ_norm": [], "pen_μ_norm": [],  # AL penalty tracking
        "sol_history": []
    }
    sol_feas_subopt = {"z": None, "f0": np.inf}
    
    # Header for the table (run this once before your loop)
    header = f"{'Iter':^5} || {'χ':^9} | {'ΔJ':^9} || {'L':^9} | {'f0':^9} | {'P':^9} | {'Sc':^9} | {'Snc':^9} | {'S':^9} | {'Sw':^9} | {'r':^9} | {'w':^9} | {'ws':^9} | {'ρk':^9} | {'ΔL':^9} | {'δ':^9}"
    
    while abs(ΔJ) > param.ϵopt or χ > param.ϵfeas or slack_metric > param.ϵslack:  # optimality, feasibility, and slack must converge 
        
        if prob.verbose_scvx and np.mod(k, 10) == 0: 
            print("-" * len(header))  
            print(header)
            print("-" * len(header))  

        sol = prob.solve_cvx_AL()
        
        if sol["status"] not in ("optimal", "optimal_inaccurate") and "0" not in sol["status"]:
            status = sol["status"]
            print(f"status is not optimal (cvxpy status: {status})! terminating...")
            if sol_prev.get("s_opt") is not None:
                # A late subproblem failed (e.g. numerically 'unbounded' once penalties are large) after
                # accepted progress: return the last accepted iterate instead of no trajectory, and say
                # so in the status. The runner treats it like max_iter; validation decides.
                reason = re.sub(r"[^a-z0-9]+", "_", str(status).lower()).strip("_")[:40]
                sol_last = dict(sol_prev)
                sol_last["status"] = f"stopped_{reason}"
                print(f"returning the last accepted iterate (status {sol_last['status']})")
                return sol_last, log
            break

        # Store every successful convex subproblem result for iteration plotting.
        log["sol_history"].append(_snapshot_solution(sol))
        
        # t0 = time.time()
        ΔJ, ΔL, χ, g_sol, dg_sol, h_sol, dh_sol = scvx_compute_dJdL(sol, sol_prev, prob, k)

        if np.abs(ΔL) == 0:
            ρk = 1
        else:
            ρk = ΔJ / ΔL
        
        if prob.verbose_scvx:
            convex_slack_sum = sol.get("convex_slack_sum", 0.0)
            non_convex_slack_sum = sol.get("non_convex_slack_sum", 0.0)
            slack_sum = sol.get("total_slack_sum", 0.0)
            slack_weighted = sol.get("total_slack_weighted", 0.0)
            
            # Compute AL multiplier norms
            pen_λ_norm = float(np.linalg.norm(prob.pen_λ[:prob.n_time])) if hasattr(prob, 'pen_λ') and prob.pen_λ is not None else 0.0
            pen_μ_norm = float(np.linalg.norm(np.maximum(prob.pen_μ[:prob.n_time], 0.0))) if hasattr(prob, 'pen_μ') and prob.pen_μ is not None else 0.0
            
            log_line = f"{k:^5} || {χ:9.2e} | {ΔJ:+9.2e} || {sol['L']:9.2e} | {sol['f0']:9.2e} | {sol['P']:9.2e} | {convex_slack_sum:9.2e} | {non_convex_slack_sum:9.2e} | {slack_sum:9.2e} | {slack_weighted:9.2e} | {prob.rk:+9.2e} | {prob.convex_pen:+9.2e} | {prob.nonconvex_pen:+9.2e} | {prob.pen_w:.2e} | {pen_λ_norm:.2e} | {pen_μ_norm:.2e} | {ρk:+9.2e} | {ΔL:+9.2e} | {δ:9.2e}"
            print(log_line)
            # Warn if penalties are growing too fast
            if prob.convex_pen > 1e7 or prob.nonconvex_pen > 1e7:
                print(f"  WARNING: Slack penalties approaching limit. convex_pen={prob.convex_pen:.2e}, nonconvex_pen={prob.nonconvex_pen:.2e}")
            
            # Diagnostic: AL penalty effectiveness
            if pen_λ_norm < 1e-8 and pen_μ_norm < 1e-8 and slack_metric > param.ϵslack:
                print(f"  ⚠ AL multipliers are near-zero (λ={pen_λ_norm:.2e}, μ={pen_μ_norm:.2e}) while slack is high ({slack_metric:.2e})")
                print(f"    This suggests the AL mechanism may not be active or effective.")

        log["ϵopt"].append(ΔJ)
        log["ϵfeas"].append(χ)
        log["f0"].append(sol["f0"])
        log["P"].append(sol["P"])
        log["L"].append(sol.get("L", None))
        log["ΔL"].append(ΔL)
        log["ρk"].append(ρk)
        log["slack_sum"].append(sol.get("total_slack_sum", None))
        log["slack_weighted"].append(sol.get("total_slack_weighted", None))
        log["convex_slack_sum"].append(sol.get("convex_slack_sum", None))
        log["convex_slack_weighted"].append(sol.get("convex_slack_weighted", None))
        log["non_convex_slack_sum"].append(sol.get("non_convex_slack_sum", None))
        log["non_convex_slack_weighted"].append(sol.get("non_convex_slack_weighted", None))
        log["convex_slack_penalty"].append(sol.get("convex_slack_penalty", None))
        log["non_convex_slack_penalty"].append(sol.get("non_convex_slack_penalty", None))
        
        # Track AL penalty for diagnostics
        pen_λ_norm = float(np.linalg.norm(prob.pen_λ[:prob.n_time])) if hasattr(prob, 'pen_λ') and prob.pen_λ is not None else 0.0
        pen_μ_norm = float(np.linalg.norm(np.maximum(prob.pen_μ[:prob.n_time], 0.0))) if hasattr(prob, 'pen_μ') and prob.pen_μ is not None else 0.0
        log["pen_w"].append(prob.pen_w)
        log["pen_λ_norm"].append(pen_λ_norm)
        log["pen_μ_norm"].append(pen_μ_norm)
        prob.candidate_slack_sum = sol.get("total_slack_sum", 0.0)
        slack_metric = 0.0 if prob.candidate_slack_sum is None else float(prob.candidate_slack_sum)
        
        accept_step = ρk >= param.ρ[0]

        if accept_step:
            #print("SCVx* iteration accepted.")
            log["accepted"].append(True)
            sol_prev = sol 
            prob.zref = sol["z"]
            prob.zref_scl = sol.get("z_scl", None)
            prob.update_flag = True 
            prob.consecutive_rejections = 0  # Reset rejection counter on acceptance
            
            prob.gref, prob.dgref = g_sol, dg_sol
            prob.href, prob.dhref = h_sol, dh_sol

            # CRITICAL FIX: Update AL multipliers EVERY ITERATION, not conditionally
            # The AL mechanism drives feasibility and should always be active
            prob = scvx_update_weights(prob, param.β)
            
            if abs(ΔJ) < δ:
                # print('======= weight update! =========')
                δ    = scvx_update_delta(δ, param.γ, ΔJ) 
            # Only increase slack penalty when step is accepted AND slack is above tolerance
            prob = scvx_update_slack_weight(prob, param.β_slack, param.slack_tol, param.w_slackmax, force_update=False)
        else:
            print("SCVx* iteration rejected.")
            log["accepted"].append(False)
            prob.consecutive_rejections = getattr(prob, "consecutive_rejections", 0) + 1
            # On rejection, keep the previous reference/linearization and shrink the trust region.
            prob.zref = sol_prev["z"]
            prob.zref_scl = sol_prev.get("z_scl", None)
            prob.update_flag = False
            # REMOVED: Don't increase slack penalty on rejection. This creates a vicious cycle.
            # Instead, only increase slack penalty if we've had many consecutive rejections (emergency)
            if prob.consecutive_rejections >= param.reject_count_threshold:
                print(f"  Emergency: {prob.consecutive_rejections} consecutive rejections. Increasing slack penalty.")
                prob = scvx_update_slack_weight(prob, param.β_slack, param.ϵslack, param.w_slackmax, force_update=True)
        
        prob.rk = scvx_update_r(prob.rk, param.α, param.ρ, ρk, param.r_minmax)
        
        # store feasible solution 
        if χ < param.ϵfeas and sol['f0'] < sol_feas_subopt['f0']:
            sol_feas_subopt["z"] = sol["z"] 
            sol_feas_subopt["f0"] = sol["f0"]

        # Fallback convergence: if merit has numerically stagnated while feasibility is met,
        # terminate instead of running to max_iter on a noisy ΔJ metric.
        if k >= param.k_stag_min and len(log["L"]) > 1:
            L_curr = log["L"][-1]
            L_prev = log["L"][-2]
            if L_curr is not None and L_prev is not None:
                if abs(L_curr - L_prev) < param.L_stag_tol and χ <= param.ϵfeas and slack_metric <= param.ϵslack:
                    if prob.verbose_scvx:
                        print("SCVx* stagnation convergence reached... terminating...")
                    sol["status"] = "converged_stagnation"
                    return sol, log

        k += 1
        
        # Diagnostic: Warn if penalty growth is ineffective (slack not decreasing despite high penalties)
        if k > 3 and len(log["non_convex_slack_sum"]) >= 2:
            slack_curr = log["non_convex_slack_sum"][-1]
            slack_prev = log["non_convex_slack_sum"][-2]
            if slack_curr is not None and slack_prev is not None:
                slack_change = slack_prev - slack_curr  # positive = improvement
                penalty_ratio = prob.nonconvex_pen / param.w_slack0  # growth factor
                if slack_change < 0 and penalty_ratio > 10:  # Slack increased despite high penalty
                    if prob.verbose_scvx:
                        print(f"  WARNING: Non-convex slack INCREASED while penalty grew {penalty_ratio:.1f}x. "
                              f"Convergence may be hampered. Consider reducing β_slack or reviewing constraints.")
        if k >= param.iter_max:
            if prob.verbose_scvx:
                print("SCVx* did not converge... terminating...")

            sol["status"] = "max_iter"
                        
            # if sol_feas_subopt["z"] is not None:
            #     sol["z"] = sol_feas_subopt["z"]
            #     sol["status"] = "subopt_max_iter"
            # else:
            #     sol["status"] = "max_iter"
                
            return sol, log 

        if prob.pen_w > param.wmax  or prob.nonconvex_pen > param.w_slackmax:
            
            if prob.verbose_scvx:
                print("penalty weight is too large... terminating...")
                print(f"  pen_w={prob.pen_w:.2e} (max={param.wmax:.2e})")
                print(f"  convex_pen={prob.convex_pen:.2e}, nonconvex_pen={prob.nonconvex_pen:.2e} (max={param.w_slackmax:.2e})")

            sol["status"] = "max_w"

            # if sol_feas_subopt["z"] is not None:
            #     sol["z"] = sol_feas_subopt["z"]
            #     sol["status"] = "subopt_max_w"
            # else:
            #     sol["status"] = "max_w"
                
            return sol, log
            
            
        # EXTRA HACK; additional condition for the convergence
        # if χ < prob.ϵfeas and np.abs(log["f0"][-1] - log["f0"][-2]) < prob.ϵopt:
        #     print("optimality not guaranteed, but solution is converged to a feasible solution...")
        #     break
        
        # EXTRA HACK; also, if the solution is stuck, update the solution... 
        # if len(log["ΔL"]) > 1 and np.abs(log["ΔL"][-1] - log["ΔL"][-2]) < prob.ϵfeas:
        #     print("solution is stuck, so the reference is (forcefully) updated ... ")  
        #     sol_prev = sol 
        #     prob.zref = sol["z"]
        
        # print("update steps time", time.time() - t0 )
        
    return sol, log 

