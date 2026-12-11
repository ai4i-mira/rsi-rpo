# Report

1 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario solves and passes validation. The final trajectory ends 100 m ahead of the target and spends 38.6% of its total delta-v after 75% of the horizon, under the 40% limit.

**Result (run `run1`)**
- Solver: optimal, 6 SCP iterations.
- `late_dv_fraction`: 0.386 against a limit of 0.40. Late spend is 2.45 mm/s of 6.35 mm/s total.
- `end_100m_ahead`: final RTN position `[0, 100, 0]` m within 1.4e-6 m.
- `scenario_keep_out`: minimum range 5.07 m against the 5 m scenario-wide keep-out.
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/late_dv_40pct_end_100m_ahead/runs/.../run1`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/late_dv_40pct_end_100m_ahead-runs-late_dv_40pct_end_10-3ee9069db4/dashboard.html`

**Decisions I made (no one was available to ask)**
- **"End 100 m ahead"** is the runtime's default final state, `[0, 100, 0, 0, 0, 0]` ROE: 100 m along +T with zero relative velocity. The start is the default 100 m behind (−T).
- **"Total delta-v"** is the sum of burn magnitudes over all nodes. **"After 75%"** means nodes with time ≥ 0.75 of the horizon.
- **The budget is non-convex as written**, because the early spend must be lower-bounded. I used a conservative convex form: the early spend is replaced by a Cauchy–Schwarz lower bound using the reference burn directions from the previous SCP iterate. The check is evaluated on the actual trajectory, so the reported 38.6% is the real figure, not the bound.
- **Zero-reference steps** use the along-track direction as the bound direction. This is a choice, not something the requirement dictates.
- **Tolerance:** the validation allows 0.001 above 40%, and the end position allows 0.5 m.

**Not verified:** I did not run a baseline without the budget, so I can't say whether the constraint is active. The 38.6% result may come from the optimizer's natural behavior rather than the limit.

**Files:** the scenario lives in the untracked `OCP Gen Results/` folder under the repo root, with the constraint, validation, plotting, plot config, `case_params.json` and README. Nothing was committed, since git is blocked in this run.
```

`constraint_candidate_template_late_dv_40pct_end_100m_ahead.py`:

```python
"""Scenario SCP file: late delta-v budget (40% of total after 75% of the trajectory).

Requirement: spend no more than 40% of the total delta-v after 75% of the way through the trajectory.
The end state (100 m ahead of the target) is the runtime's terminal constraint and needs no candidate here.

Math. Let E = sum of ||a_t|| over early nodes (t < t_split), L = sum of ||a_t|| over late nodes (t >= t_split).
The requirement is L <= f * (E + L), with f = late_dv_max_frac, i.e. (1 - f) * L <= f * E.

E appears with a positive sign on the right, so the constraint needs a lower bound on E, which is a
concave requirement (not convex as written). We use the Cauchy-Schwarz lower bound ||a|| >= u . a for any unit vector u, so E >= E_lb = sum_early u_t . a_t.
u_t is the unit direction of the reference action at node t (the previous SCP iterate). Where the reference
is (near) zero, u_t is the along-track unit vector (the required 100 m drift is along +T). Late nodes have
u_t = 0 because L is kept exact. The constraint

    (1 - f) * sum_late ||a_t||  <=  f * sum_early u_t . a_t

is convex (left side convex, right side affine in the actions), and it implies the true requirement because
E_lb <= E. The direction parameter is refreshed from the SCP reference before every subproblem.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        tv = np.asarray(self.tvec_sec, dtype=float)
        late_frac = float(p.get("late_start_frac", 0.75))
        f = float(p.get("late_dv_max_frac", 0.40))
        t_split = late_frac * tv[-1]
        late_mask = tv >= t_split
        late_idx = [int(i) for i in np.flatnonzero(late_mask)]
        self.dv_late_mask = late_mask

        # Direction parameter for the early lower bound. Initial value: along-track (+T) on early nodes,
        # zero on late nodes. Refreshed from the SCP reference in solve_cvx_AL.
        u0 = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
        u0[late_mask] = 0.0
        self._dv_dir_param = cp.Parameter((n, self.nu), value=u0, name="dv_dir")

        def late_dv_budget(t):
            if t != 0:  # one global constraint, added once
                return []
            late_norm_sum = sum(cp.norm(self.a[i]) for i in late_idx)
            early_lower = cp.sum(cp.multiply(self._dv_dir_param, self.a))
            return [(1.0 - f) * late_norm_sum <= f * early_lower]

        return [
            {
                "type": "convex",
                "label": "late_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": late_dv_budget,
            }
        ]

    def _refresh_dv_direction(self):
        """Set the lower-bound directions from the current SCP reference (zero-safe)."""
        n = self.n_time
        zref_a = self.prob.zref.get("action") if isinstance(self.prob.zref, dict) else None
        if zref_a is None:
            return  # no reference yet: keep the initial directions
        a_ref = np.asarray(zref_a, dtype=float)
        norms = np.linalg.norm(a_ref, axis=1)
        u = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
        ok = norms > 1e-9
        u[ok] = a_ref[ok] / norms[ok, None]
        u[self.dv_late_mask] = 0.0
        self._dv_dir_param.value = u

    def solve_cvx_AL(self):
        if self.update_flag and getattr(self.prob, "zref", None) is not None:
            self._refresh_dv_direction()
        return super().solve_cvx_AL()

```

`validation_late_dv_40pct_end_100m_ahead.py`:

```python
"""Validation: late delta-v budget and end position (100 m ahead of the target)."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    f = float(p.get("late_dv_max_frac", 0.40))
    late_frac = float(p.get("late_start_frac", 0.75))
    frac_tol = float(p.get("dv_frac_tol", 1e-3))
    end_target = np.asarray(p.get("default_final_state_roe_target_rtn_m", [0.0, 100.0, 0.0]), dtype=float)
    end_tol = float(p.get("end_tol_m", 0.5))

    # Delta-v budget: late spend as a fraction of total spend, over the nodes at or after late_start_frac.
    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    total = float(dv.sum())
    late = np.asarray(ctx.tvec_sec, dtype=float) >= late_frac * float(ctx.tvec_sec[-1])
    late_dv = float(dv[late].sum())
    frac = late_dv / total if total > 0.0 else 0.0
    checks.append(make_check(
        "late_dv_fraction",
        passed=bool(frac <= f + frac_tol),
        value=frac,
        limit=f,
        tol=frac_tol,
        units="fraction of total dv",
        detail=f"late dv {late_dv * 1e3:.3f} mm/s of total {total * 1e3:.3f} mm/s "
               f"(nodes at t >= {late_frac:g} of horizon)",
    ))

    # End state: 100 m ahead of the target (along-track), with the target at the origin.
    end_pos = np.asarray(ctx.pos[-1], dtype=float)
    err = float(np.linalg.norm(end_pos - end_target))
    checks.append(make_check(
        "end_100m_ahead",
        passed=bool(err <= end_tol),
        value=err,
        limit=end_tol,
        tol=0.0,
        units="m",
        detail=f"final RTN position {np.array2string(end_pos, precision=3)} m, target {end_target.tolist()} m",
    ))

    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `dock_dv_0p8mmps_per_orbit` docks the chaser with the target and passes every check. Its delta-v stays within 0.8 mm/s in each of the five target orbits.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_0p8mmps_per_orbit/runs/dock_dv_0p8mmps_per_orbit__params-5db23669ae/2/`
- Solve: `optimal` (1 iteration; the problem is fully convex)
- Validation: **PASS**
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_dv_0p8mmps_per_orbit-runs-dock_dv_0p8mmps_per_orb-2d2d2cb40f/dashboard.html`

**Checks, as printed:**

| Check | Worst value | Limit | Result |
|---|---|---|---|
| dv_orbit_1 (nodes 0–14) | 0.799999 mm/s | 0.8 mm/s | ok |
| dv_orbit_2 (nodes 15–29) | 0.753859 mm/s | 0.8 mm/s | ok |
| dv_orbit_3 (nodes 30–44) | ~0 mm/s | 0.8 mm/s | ok |
| dv_orbit_4 (nodes 45–59) | 0.763013 mm/s | 0.8 mm/s | ok |
| dv_orbit_5 (nodes 60–74) | 0.799997 mm/s | 0.8 mm/s | ok |
| docks_at_target_pos | 2.6 µm | 1 mm | ok |
| docks_at_target_vel | ~0 m/s | 0.1 mm/s | ok |
| scenario_keep_out | 12.03 m | 5 m | ok |
| docks_at_end_not_early | 0 nodes | 0 | ok |
| scenario_keep_out_between_nodes | −6.95 | informational | not counted |

Orbits 1 and 5 use the full budget, so the cap is active there. Orbit 3 is essentially a coast. The total spend is about 3.1 mm/s.

**Math:** with impulse `a_j` (m/s) at node `j`, each orbit `k` gets `Σ_{j∈orbit k} ‖a_j‖ ≤ 0.8e-3`. This is convex, and each orbit's constraint is attached to its first node as the trigger. Nodes are assigned by `floor((t_j − t_0)/T)`, with `T = horizon/5`, giving 15 nodes per orbit with the last orbit taking node 74.

**Choices I made (no user available):**
- **Final state changed** from the pass-by default `[0, 100, 0, 0, 0, 0]` to `[0, 0, 0, 0, 0, 0]`, since the requirement is to dock.
- **Start state kept** at the default `[0, −100, 0, 0, 0, 0]`, as the skill requires.
- **Budget tolerance** 1 µm/s, and **docking tolerances** 1 mm position and 0.1 mm/s speed. These were set before seeing results.
- **Parameters** in `case_params.json`: `per_orbit_dv_limit_mps = 0.0008` and `n_orbits = 5`.
- **Figures:** a per-orbit delta-v bar chart against the budget, and orbit windows shaded on the time plots. I did not draw the budget as a per-burn limit, since it is a sum.
- The scenario-wide 5 m keep-out is untouched.

**Earlier run:** `runs/.../1` was an attempt whose validation failed to load because the validation and plotting modules used a relative import. I inlined the helper and re-ran. The first run is kept as a record and is not the final run.

Nothing was committed, and git was not used.
```

`constraint_candidate_template_dock_dv_0p8mmps_per_orbit.py`:

```python
"""Scenario SCP file: dock with the target while using at most 0.8 mm/s of delta-v in any single orbit.

Requirement: the chaser docks with the target (terminal ROE = 0, set in case_params.json) and the
sum of impulse magnitudes ||a[j]|| over the nodes of each target orbit is at most
per_orbit_dv_limit_mps (0.8 mm/s by default).

Each orbit's budget is a convex constraint (a sum of norms, with a cap) attached to one trigger node
of that orbit; the sum over the orbit's node set is written inside the lambda.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def orbit_node_sets(tvec_sec, n_orbits):
    """Node indices of each target orbit. Node j belongs to orbit floor((t_j - t_0) / T), with T = horizon / n_orbits.

    The last node (t = 5 T) is assigned to the last orbit. With 75 nodes over 5 orbits no node sits on an
    orbit boundary except the first and last, so the assignment is unambiguous.
    """
    tvec = np.asarray(tvec_sec, dtype=float)
    rel = tvec - tvec[0]
    period = rel[-1] / n_orbits
    idx = np.minimum(np.floor(rel / period + 1e-9).astype(int), n_orbits - 1)
    return [np.flatnonzero(idx == k).tolist() for k in range(n_orbits)]


def orbit_budget_constraint(problem, node_set, cap):
    """Convex: sum over the orbit's nodes of ||a[j]|| <= cap (delta-v budget for that orbit)."""
    def constraint(t):
        return [sum(cp.norm(problem.a[j]) for j in node_set) <= cap]
    return constraint


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cap = float(p.get("per_orbit_dv_limit_mps", 0.8e-3))
        n_orbits = int(p.get("n_orbits", 5))
        groups = orbit_node_sets(self.tvec_sec, n_orbits)

        candidates = []
        for k, node_set in enumerate(groups):
            candidates.append({
                "type": "convex",
                "label": f"dv_orbit_{k + 1}_cap",
                "trigger_condition": {"type": "indices", "indices": [node_set[0]]},
                "constraint": orbit_budget_constraint(self, node_set, cap),
            })
        return candidates

```

`validation_dock_dv_0p8mmps_per_orbit.py`:

```python
"""Validation: per-orbit delta-v budget and docking at the end.

Checks, one per requirement:
  dv_orbit_<k>      sum of ||a_j|| over the nodes of orbit k <= per_orbit_dv_limit_mps (+ tol)
  docks_at_target   final position and velocity are at the target (within the stated limits)
"""
import numpy as np

from validation_tools import make_check


def orbit_node_sets(tvec_sec, n_orbits):
    """Node indices of each target orbit (same rule as the constraint module): node j belongs to orbit floor((t_j - t_0) / T)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    rel = tvec - tvec[0]
    period = rel[-1] / n_orbits
    idx = np.minimum(np.floor(rel / period + 1e-9).astype(int), n_orbits - 1)
    return [np.flatnonzero(idx == k).tolist() for k in range(n_orbits)]



def run_all_validations(ctx):
    p = ctx.params
    cap = float(p.get("per_orbit_dv_limit_mps", 0.8e-3))
    n_orbits = int(p.get("n_orbits", 5))
    dv_tol = 1e-6  # m/s (1 micrometre/s): solver feasibility tolerance on the budget sum
    dock_pos_limit = 1e-3  # m (1 mm)
    dock_vel_limit = 1e-4  # m/s (0.1 mm/s)
    geo_tol = 1e-6  # m or m/s

    a_mag = np.linalg.norm(ctx.a, axis=1)  # per-node impulse magnitude [m/s]
    checks = []
    for k, node_set in enumerate(orbit_node_sets(ctx.tvec_sec, n_orbits)):
        idx = np.asarray(node_set)
        dv = float(np.sum(a_mag[idx]))
        worst = int(idx[np.argmax(a_mag[idx])])
        checks.append(make_check(
            f"dv_orbit_{k + 1}", dv <= cap + dv_tol, value=dv, limit=cap, tol=dv_tol,
            worst_index=worst, units="m/s",
            detail=f"sum of burn magnitudes over nodes {node_set[0]}..{node_set[-1]} (orbit {k + 1})",
        ))

    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "docks_at_target_pos", pos_end <= dock_pos_limit + geo_tol, value=pos_end, limit=dock_pos_limit,
        tol=geo_tol, worst_index=ctx.n_time - 1, units="m", detail="range to target at the final node",
    ))
    checks.append(make_check(
        "docks_at_target_vel", vel_end <= dock_vel_limit + geo_tol, value=vel_end, limit=dock_vel_limit,
        tol=geo_tol, worst_index=ctx.n_time - 1, units="m/s", detail="relative speed at the final node",
    ))
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `crosstrack_cone_dock` passes all checks. Its final run is `closing-ramp-end73`, solved optimally in 2 iterations, with validation PASS.

**Final run checks** (all tolerances 1 mm):
- `approach_cone_about_+N`: worst 3.2e-6 m, passes (limit 0).
- `standoff_above_plane_at_start`: N = 20 m at step 59, passes.
- `closing_monotone_N`: passes.
- `closing_ramp_N`: passes.
- `docks_at_end_not_early`: 0 early-docked nodes, passes.
- `scenario_keep_out`: minimum 8.97 m against the 5 m limit, passes.
- Informational `scenario_keep_out_between_nodes` is not counted in PASS/FAIL.

**Interpretation and choices:**
- "Above the orbital plane" is +N, the cross-track direction. The cone has its apex at the target and axis along +N, with half-angle 15°. Inside means ‖(R,T)‖ ≤ tan(15°)·N.
- "Last 20%" is nodes 59–74 (`n_time` = 75). The window start is floor(0.8·74) = 59.
- The approach starts at N ≥ 20 m at node 59.
- The terminal state is changed from the pass-by default to docking, `default_final_state_roe = [0, 0, 0, 0, 0, 0]`, because the request is to dock. `initial_state_roe` stays at the default.
- "Closing in gradually" is my own reading and is not in the request. I added two convex rows:
  - `closing_monotone_N`: N never increases over the window.
  - `closing_ramp_N`: N(k) ≥ 20·(73 − k)/14 for k in 59–73. The height falls linearly from 20 m to 0 at step 73.
- The ramp ends at step 73 (`n_time − 2`), not 74. Requiring N > 0 at step 73 made the solve infeasible, and the runner docs say a docking trajectory is at the target by that step.
- Parameters are in `case_params.json`: `cone_half_angle_deg`, `approach_window_frac`, `min_standoff_above_plane_m`, and `cone_extent_m` (figure only).

**Run history (all kept, nothing deleted):**
1. `params-a18d85eb79/1`: solved and validation FAIL. The chaser docked at step 63 and idled, which the cone and monotone rows alone allowed. This was marked final, then superseded.
2. `…/closing-ramp`: the ramp to step 74 made the first subproblem infeasible, and the solver reported `unbounded`. No trajectory was produced.
3. `…/closing-ramp-end73`: **final**, PASS. This is the run marked with `--final`.

**Figures:** The T–N plane shows the chaser approaching from +N, with its burns inside the cone. The approach window at steps 59–73 has R,T/N ratios of 0.01–0.12, well inside the 0.268 limit.

**Caveats:**
- The cone and ramp are enforced at nodes only. Between nodes the chaser can coast slightly outside the cone; the runner does not report this as a failure.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/crosstrack_cone_dock-runs-crosstrack_cone_dock__params-e17f79a968/dashboard.html`
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/crosstrack_cone_dock/`. No git commands were run and nothing was committed.
```

`constraint_candidate_template_crosstrack_cone_dock.py`:

```python
"""Scenario SCP file: cross-track approach cone for the final approach to docking.

Constraints (RTN, target at origin, N = orbit normal = cross-track):
  W = {start, ..., n_time-1}, start = floor(approach_window_frac * (n_time-1))  (last 20% of nodes)
  1. approach_cone_about_+N : ||(R, T)|| <= tan(15 deg) * N             for all nodes in W  (convex)
  2. standoff_above_plane   : N[start] >= 20 m                           (convex, one node)
  3. closing_monotone_N     : N[k+1] <= N[k]  for k in W, k+1 <= n_time-1 (convex, linear)
The terminal state (docking at the target) is set in case_params.json as default_final_state_roe.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 15.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
        standoff_m = float(p.get("min_standoff_above_plane_m", 20.0))
        frac = float(p.get("approach_window_frac", 0.8))
        n_last = self.n_time - 1
        start = int(np.floor(frac * n_last + 1e-9))
        window = {"type": "time_window_idx", "start": start, "end": n_last, "end_inclusive": True}
        window_pairs = {"type": "time_window_idx", "start": start, "end": n_last - 1, "end_inclusive": True}
        ramp_end = n_last - 1
        ramp_window = {"type": "time_window_idx", "start": start, "end": ramp_end, "end_inclusive": True}

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "convex",
                "label": "approach_cone_about_+N",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm(rtn(t)[0:2]) <= tan_half * rtn(t)[2]
                ],
            },
            {
                "type": "convex",
                "label": "standoff_above_plane_at_start",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [rtn(t)[2] >= standoff_m],
            },
            {
                "type": "convex",
                "label": "closing_monotone_N",
                "trigger_condition": window_pairs,
                "constraint": lambda t: [rtn(t + 1)[2] <= rtn(t)[2]],
            },
            {
                # Closing ramp: N(k) >= standoff * (ramp_end - k) / (ramp_end - start) on [start, ramp_end],
                # so the height falls linearly from the standoff at the window start to 0 at ramp_end.
                # ramp_end = n_time-2: a docking trajectory is at the target by step n_time-2 (runner docs),
                # so the ramp must not require N > 0 at the last two nodes.
                "type": "convex",
                "label": "closing_ramp_N",
                "trigger_condition": ramp_window,
                "constraint": lambda t: [
                    rtn(t)[2] >= standoff_m * (ramp_end - t) / float(ramp_end - start)
                ],
            },
        ]

```

`validation_crosstrack_cone_dock.py`:

```python
"""Validation for the cross-track approach cone scenario (one check per constraint)."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time
    half_angle_deg = float(p.get("cone_half_angle_deg", 15.0))
    tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
    standoff_m = float(p.get("min_standoff_above_plane_m", 20.0))
    frac = float(p.get("approach_window_frac", 0.8))
    start = int(np.floor(frac * (n - 1) + 1e-9))
    window = np.arange(start, n)
    tol_m = 1e-3  # 1 mm, chosen before seeing results

    R, T, N = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]

    # 1. Inside the cone about +N (apex at target): lateral - tan(half) * N <= 0 on the window nodes.
    lateral_excess = np.sqrt(R ** 2 + T ** 2) - tan_half * N
    checks.append(threshold_check(
        "approach_cone_about_+N", lateral_excess, 0.0, kind="max", tol=tol_m,
        active=window, units="m",
    ))

    # 2. Standoff: N at the first window node is at least 20 m above the orbital plane.
    checks.append(threshold_check(
        "standoff_above_plane_at_start", N, standoff_m, kind="min", tol=tol_m,
        active=np.array([start]), units="m",
    ))

    # 3. Closing in: N(k+1) - N(k) <= 0 for consecutive window nodes.
    dN = np.zeros(n)
    dN[:-1] = N[1:] - N[:-1]
    pair_nodes = np.arange(start, n - 1)
    checks.append(threshold_check(
        "closing_monotone_N", dN, 0.0, kind="max", tol=tol_m,
        active=pair_nodes, units="m",
    ))

    # 4. Closing ramp: N(k) >= standoff * (ramp_end - k) / (ramp_end - start) on [start, ramp_end].
    ramp_end = n - 2
    ramp_nodes = np.arange(start, ramp_end + 1)
    ramp = standoff_m * (ramp_end - ramp_nodes) / float(ramp_end - start)
    ramp_excess = np.zeros(n)
    ramp_excess[ramp_nodes] = ramp - N[ramp_nodes]
    checks.append(threshold_check(
        "closing_ramp_N", ramp_excess, 0.0, kind="max", tol=tol_m,
        active=ramp_nodes, units="m",
    ))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes on the first solve and is marked as the final run.

**Result: PASS** (solve `optimal`, 10 iterations)

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `pass_point_within_5m` | 5 m at node 19 | ≤ 5 m (tol 1 mm) | ok |
| `out_of_plane_offset` | 10 m at node 44 | ≥ 10 m (tol 1 mm) | ok |
| `last_quarter_delta_v_budget` | 0.00149997 m/s | ≤ 1.5 mm/s (tol 1 µm/s) | ok |
| `scenario_keep_out` (runtime) | 11.93 m at step 37 | ≥ 5 m | ok |
| `scenario_keep_out_between_nodes` | informational | — | ok |

Each of the three requested checks is binding at its limit, which is what an optimum under these constraints should look like.

**Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass_point_plane_budget/runs/pass_point_plane_budget__params-851458b1f0/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_point_plane_budget-runs-pass_point_plane_budget-e5a5d8fb74/dashboard.html`

**Files written** (in `OCP Gen Results/rpod-constraint-integration/scenarios/pass_point_plane_budget/`): the constraint file, validation, plotting and plot-config modules, `case_params.json`, and `README.md`.

**Constraint math (RTN, n_time = 75, nodes 0–74):**
- **Pass point:** ‖r₁₉ − [30, 0, 0] m‖ ≤ 5 m, at node 19 only. Convex (a ball).
- **Out of plane:** N_k ≥ 10 m for k = 30…44. Convex (a half-space).
- **Budget:** Σ_{j=55}^{74} ‖a_j‖ ≤ 1.5 mm/s, with the trigger at node 55. Convex (a sum of norms).

**Choices I made without asking (batch run):**
- **Mode:** create-new, with a new label. The initial state is the default [0, −100, 0, 0, 0, 0] and the final state is the default pass-by [0, 100, 0, 0, 0, 0]. Neither was changed.
- **"Above the target":** taken as +R (radial, away from Earth). The point is therefore at [30, 0, 0] m.
- **25% node:** 0.25 × 74 = 18.5, so I used node 19 (25.7%), the first node at or after 25%.
- **40–60% window:** nodes 30…44. These are the nodes whose time lies inside [40%, 60%].
- **"Either side" out of plane:** written as one-sided on the +N side, as the skill's either-side rule directs. The −N variant was not run because +N passed.
- **Last quarter:** burns from node 55 (the boundary node, 74.3%, on the safe side) through the final node 74.
- **Tolerances:** 1 mm for distances and offsets, 1 µm/s for the budget. Chosen before the run and not changed.
- **Units:** `a` is taken as m/s, the same units the validator reads. The printed budget value of 0.00149997 is consistent with that reading.

I did not use git. Nothing has been committed.
```

`constraint_candidate_template_pass_point_plane_budget.py`:

```python
"""Scenario SCP file: constraints for pass_point_plane_budget.

All three constraints are convex (inside a ball, a half-space, and a sum of norms <= cap).
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Point 30 m radially above the target (R is away from Earth).
        point_rtn = np.array([float(p["pass_point_r_m"]), 0.0, 0.0])
        pass_node = int(p["pass_node_idx"])
        pass_radius = float(p["pass_radius_m"])

        plane_sign = float(p["plane_sign"])          # +1 -> N >= min, -1 -> N <= -min
        plane_min = float(p["plane_min_m"])
        plane_start = int(p["plane_start_idx"])
        plane_end = int(p["plane_end_idx"])

        budget = float(p["budget_mps"])
        budget_start = int(p["budget_start_idx"])
        budget_end = int(p["budget_end_idx"])

        return [
            {
                "type": "convex",
                "label": "pass_point_within_5m",
                "trigger_condition": {"type": "indices", "indices": [pass_node]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - point_rtn) <= pass_radius
                ],
            },
            {
                "type": "convex",
                "label": "out_of_plane_offset",
                "trigger_condition": {"type": "time_window_idx", "start": plane_start,
                                      "end": plane_end, "end_inclusive": True},
                "constraint": lambda t: [
                    plane_sign * (self.psi[t] @ self.s[t])[2] >= plane_min
                ],
            },
            {
                "type": "convex",
                "label": "last_quarter_delta_v_budget",
                "trigger_condition": {"type": "indices", "indices": [budget_start]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[j]) for j in range(budget_start, budget_end + 1)) <= budget
                ],
            },
        ]

```

`validation_pass_point_plane_budget.py`:

```python
"""Validation for pass_point_plane_budget: one check per constraint, judged at the nodes."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    point = np.array([float(p["pass_point_r_m"]), 0.0, 0.0])
    pass_node = int(p["pass_node_idx"])
    pass_radius = float(p["pass_radius_m"])
    tol_m = 1e-3

    d = float(np.linalg.norm(ctx.pos[pass_node] - point))
    checks.append(make_check("pass_point_within_5m", d <= pass_radius + tol_m, value=d, limit=pass_radius,
                             tol=tol_m, worst_index=pass_node, units="m",
                             detail=f"distance to point (R={point[0]:g} m) at node {pass_node}"))

    plane_sign = float(p["plane_sign"])
    plane_min = float(p["plane_min_m"])
    window = np.arange(int(p["plane_start_idx"]), int(p["plane_end_idx"]) + 1)
    checks.append(threshold_check("out_of_plane_offset", plane_sign * ctx.pos[:, 2], plane_min,
                                  kind="min", tol=tol_m, active=window, units="m"))

    b0, b1 = int(p["budget_start_idx"]), int(p["budget_end_idx"])
    total_dv = float(np.sum(np.linalg.norm(ctx.a[b0:b1 + 1], axis=1)))
    budget = float(p["budget_mps"])
    checks.append(make_check("last_quarter_delta_v_budget", total_dv <= budget + 1e-6, value=total_dv,
                             limit=budget, tol=1e-6, units="m/s",
                             detail=f"sum of |a| over nodes {b0}..{b1}"))

    return checks

```

## Run 5

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 11

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal
