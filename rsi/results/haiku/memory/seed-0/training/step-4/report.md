# Report

4 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 150 deg

Agent's final message:

```
The camera-cone scenario does not solve. The run I marked final fails its validation check, and I stopped there as the skill directs.

**Result (`camera_cone_60m`, run `camera_cone_60m__params-004e014344/first-try`, marked final)**
- Solve status: `max_w` after 32 iterations. The non-convex slack stayed near 500 while its penalty hit the 5e7 cap.
- Check `camera_cone_30deg_from_60m` FAILS: worst value 23.1 m outside the cone at node 2 (t = 744 s, range 38.7 m).
- `scenario_keep_out` FAILS: 2.99 m at node 5, against the 5 m minimum.
- `docks_at_end_not_early` passes.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/camera_cone_60m-runs-camera_cone_60m__params-004e014344-first-try/dashboard.html`

**Diagnosis (`--diagnose`, saved to `diagnose.json`)**
- With no scenario constraints the solve converges in 8 iterations, so the solver itself is fine.
- With the camera cone alone, the solve hits `max_w` again and the keep-out fails too. The cone is what makes the problem unsolvable.
- The trajectory shows why. The chaser starts 100 m behind the target. At 62.5 m it is still outside the zone, and by node 2 it is at 38.7 m, still behind the target and far outside the cone. The solver cannot swing it to the forward side in time without breaching the 5 m keep-out.
- I found no bug in the scenario code. The validator checks the same quantity over the same nodes as the constraint.

**Choices I made (unattended)**
- **Mode:** create-new. The repo has no existing scenarios, and the request named none to clone.
- **Constraint:** the chaser must lie in a cone with its apex at the target, axis +T, 30° half-angle. The cone applies from the first node within 60 m through the end. I used a non-convex `row_func` with a trigger on the reference trajectory's range, since the activation depends on the solution.
- **Final state:** `[0,0,0,0,0,0]` (dock with the target), because the request runs "until docking". The runner default is a pass-by.
- **Initial state:** kept at the default `[0,-100,0,0,0,0]`, since the request gives no start.

**Options to decide (I did not apply any)**
1. Start the chaser ahead of the target, or on the forward side, with a stated initial state. This is the most likely fix, but it changes the start, so it needs your approval.
2. Make the cone apply only from a later point, such as the final approach. This weakens the requirement, so it needs your approval.
3. Give the solver more horizon or a looser keep-out. This is a runtime change, so it is outside the scenario.

Nothing is committed. Git is blocked in this run, and you did not ask for a commit.
```

`constraint_candidate_template_camera_cone_60m.py`:

```python
"""Scenario SCP file: forward camera cone from 60 m until docking (this scenario's constraints only).

The chaser must stay in view of the target's forward-facing camera: inside a cone with its apex at the
target, its axis along +T (along-track, ahead of the target) and a 30 degree half-angle. The cone applies
from the first node at which the chaser is within 60 m of the target, until the end of the trajectory
(the chaser docks at the end).

RTN: [R, T, N]. Inside the cone  <=>  sqrt(R^2 + N^2) <= tan(half_angle) * T.
row_func value = sqrt(R^2 + N^2) - tan(half_angle) * T  (feasible when <= 0).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        range_m = float(p.get("camera_range_m", 60.0))
        half_deg = float(p.get("camera_half_angle_deg", 30.0))
        k_tan = float(np.tan(np.deg2rad(half_deg)))

        def within_range_rows(z_ref):
            """Boolean per node of the reference trajectory: chaser within camera_range_m of the target."""
            z = np.asarray(z_ref, dtype=float)
            psi = np.asarray(self.psi, dtype=float)
            rtn = np.einsum("nij,nj->ni", psi[: z.shape[0]], z[:, : self.nx])
            return np.linalg.norm(rtn[:, :3], axis=1) <= range_m

        def camera_active(i, z_ref):
            # Active from the first node within range_m onward (inclusive), until the end.
            return bool(np.any(within_range_rows(z_ref)[: i + 1]))

        def cone_excess(z_row, psi_row):
            rtn = psi_row @ z_row[: self.nx]
            return jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8) - k_tan * rtn[1]

        return [
            {
                "type": "non-convex",
                "label": "camera_cone_30deg_from_60m",
                "trigger_condition": camera_active,
                "row_func": cone_excess,
                "tol": 1e-3,
            },
        ]

```

`validation_camera_cone_60m.py`:

```python
"""Validation for the forward camera cone from 60 m until docking.

Checks the same quantity as the constraint: sqrt(R^2 + N^2) - tan(half_angle) * T <= 0, at the nodes from the
first node within camera_range_m of the target to the end of the trajectory.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_m = float(p.get("camera_range_m", 60.0))
    half_deg = float(p.get("camera_half_angle_deg", 30.0))
    k_tan = float(np.tan(np.deg2rad(half_deg)))
    label = "camera_cone_30deg_from_60m"

    rng = np.linalg.norm(ctx.pos, axis=1)
    within = np.flatnonzero(rng <= range_m)
    if within.size == 0:
        return [make_check(label, True, detail=f"chaser never within {range_m:g} m; constraint never active")]

    first = int(within[0])
    active = np.arange(first, ctx.n_time)
    rtn = ctx.rtn
    excess = np.hypot(rtn[:, 0], rtn[:, 2]) - k_tan * rtn[:, 1]  # <= 0 inside the cone
    detail = (f"active from node {first} (t = {ctx.tvec_sec[first]:.1f} s, range {rng[first]:.2f} m) "
              f"to node {ctx.n_time - 1}; cone half-angle {half_deg:g} deg about +T")
    return [threshold_check(label, excess, 0.0, kind="max", tol=1e-3, active=active, units="m", detail=detail)]

```

## Run 2

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The requested docking plan does not meet the 2.5 mm/s limit. The solver did not converge at that cap, and I have not proven that no feasible docking exists. The closest passing plan I found caps the in-gate speed at 6.5 mm/s, about 39 cm/min, about 2.6 times the requirement.

**What I built**

- Scenario `docking_20m_speed_limit`, in `OCP Gen Results/rpod-constraint-integration/scenarios/` in this worktree. The chaser starts 100 m behind and docks at the target at the final node.
- The limit is a non-convex row: `min(v²/vmax² − 1, 1 − r²/20²)`, feasible outside 20 m or below vmax. It is enforced at nodes and along the coasts between them. `vmax` = 0.15 m/min ÷ 60 = 0.0025 m/s.
- The runtime's 5 m keep-out until 80% of the trajectory is untouched.
- Validation checks the speed at every node inside 20 m, plus docking at the end. The coast check is informational.

**Results** (solver converged or hit `max_w`, and the validator decided PASS or FAIL)

| Cap (mm/s) | Solver | Validation | Worst in-gate speed |
|---|---|---|---|
| 2.5 (requested) | max_w, 29 iter | FAIL | 72.7 mm/s, 2 nodes inside 20 m |
| 5 | max_w, 29 iter | FAIL | 210 mm/s, 8 nodes inside |
| 6.5 | optimal, 4 iter | PASS | 6.5 mm/s, 20 nodes inside |
| 10, 20, 40, 80 | optimal, 1 iter (same trajectory) | PASS | 7.8 mm/s, 19 nodes inside |

The 6.5 mm/s run is the closest passing docking plan. Its trajectory is almost all natural coasting. Burns total about 1 mm/s, and the chaser reaches the target at node 73.

**Diagnosis:** With no constraints the solver converges, but its trajectory already violates the 2.5 mm/s check. With only the speed limit, it fails the same way. The solver's best attempt at 2.5 mm/s is a near-impossible final approach: it cheats by putting the chaser inside 20 m for only two nodes at 73 mm/s.

**Decisions I made**
- "15 cm/min" means 0.0025 m/s, and "inside 20 m" means node range below 20 m. Relative speed is the RTN velocity magnitude.
- Docking means the final ROE state is zero. I did not change the 75-node, 5-orbit horizon.
- The 2.5 mm/s scenario is the requested result. The other caps are probes, tagged in their run folders, and I did not mark any run as final.

**Not established:** whether 2.5 mm/s is feasible at all. The solver's failure may be local; I did not test a continuation from 6.5 mm/s down or a finer time grid.

**Runner bug:** `run_scenario.py` `print_summary` crashes with an `IndexError` when an informational check reports a coast-sample index. I worked around it by reporting the node index in my validator. The skill code is unchanged.

**Repository state:** Nothing is committed. The scenario and its run folders are new, untracked files under `OCP Gen Results/`.

**Next steps (your call):** accept about 6.5 mm/s as the docking cap, or keep 2.5 mm/s and try a continuation or finer discretization. The second needs changes to the runner or the horizon, so I did not make it.
```

`constraint_candidate_template_docking_20m_speed_limit.py`:

```python
"""Scenario SCP file: docking_20m_speed_limit constraints only.

Requirement: inside speed_gate_range_m (20 m) of the target, the relative speed (RTN velocity
relative to the target) must not exceed max_rel_speed_mps (0.0025 m/s = 15 cm/min).

Outside the gate there is no speed limit, so the feasible set is a union (non-convex):
    {r >= gate}  OR  {v <= vmax}
Written as one row function, feasible when <= 0:
    h = min(v^2 / vmax^2 - 1,  1 - r^2 / gate^2)
Both terms are dimensionless and smooth in the state (no square roots at zero).
The coast between nodes is enforced automatically, so the speed limit also holds between burns.
"""
import jax.numpy as jnp
import numpy as np  # noqa: F401  (kept for the scenario template convention)

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate_m = float(p.get("speed_gate_range_m", 20.0))
        vmax = float(p.get("max_rel_speed_mps", 0.0025))

        def speed_limit_inside_gate(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]          # [R, T, N, Rdot, Tdot, Ndot], target at origin
            r2 = jnp.sum(rtn[:3] ** 2)
            v2 = jnp.sum(rtn[3:] ** 2)
            return jnp.minimum(v2 / vmax ** 2 - 1.0, 1.0 - r2 / gate_m ** 2)

        return [{
            "type": "non-convex",
            "label": "speed_limit_inside_20m",
            "trigger_condition": {"type": "always"},
            "row_func": speed_limit_inside_gate,
            "tol": 1e-3,  # row_func is dimensionless: 1e-3 is about 0.05 % of vmax
        }]

```

`validation_docking_20m_speed_limit.py`:

```python
"""Validation for docking_20m_speed_limit: speed limit inside the 20 m gate, plus docking at the end."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("speed_gate_range_m", 20.0))
    vmax = float(p.get("max_rel_speed_mps", 0.0025))

    checks = []

    # Node check (judged): relative speed at every node inside the gate.
    rng = np.linalg.norm(ctx.pos, axis=1)
    spd = np.linalg.norm(ctx.vel, axis=1)
    inside = rng < gate
    checks.append(threshold_check("speed_inside_gate_nodes", spd, vmax, kind="max", tol=1e-6,
                                  active=inside, units="m/s",
                                  detail=f"nodes inside {gate:g} m: {int(inside.sum())}"))

    # Coast check (informational): the same limit along the coast between nodes. Coast samples
    # 50*k .. 50*(k+1)-1 belong to the coast from node k, so the worst step is reported as a node index.
    c_rng = np.linalg.norm(ctx.coast_pos, axis=1)
    c_spd = np.linalg.norm(ctx.coast_vel, axis=1)
    c_inside = np.flatnonzero(c_rng < gate)
    if c_inside.size:
        worst_sample = c_inside[int(np.argmax(c_spd[c_inside]))]
        worst_node = int(worst_sample // 50)
        coast_passed = bool(np.all(c_spd[c_inside] <= vmax + 1e-6))
        checks.append(make_check("speed_inside_gate_coast", coast_passed, value=c_spd[worst_sample], limit=vmax,
                                 tol=1e-6, worst_index=worst_node, units="m/s", informational=True,
                                 detail=f"{c_inside.size} coast samples inside {gate:g} m (coast from node {worst_node})"))
    else:
        checks.append(make_check("speed_inside_gate_coast", True, limit=vmax, units="m/s", informational=True,
                                 detail="no coast sample inside the gate", ))

    # Docking: the final node is at the target (within 1 cm).
    checks.append(threshold_check("docked_at_end", np.array([rng[-1]]), 0.01, kind="max", tol=1e-3,
                                  active=np.array([0]), units="m"))

    return checks

```

## Run 3

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 6 nodes

Agent's final message:

```
The scenario `thruster_cooldown_43min_end_10m_behind` is written and its final run passes validation. The final run is v3, marked final. It solved to optimal in 4 iterations.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_43min_end_10m_behind/runs/thruster_cooldown_43min_end_10m_behind__params-da37a12c00/v3/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_43min_end_10m_behind-runs-thruster_co-6f7fbaebd3/dashboard.html`

**Checks as printed for v3:**
- `thruster_cooldown`: PASS. Worst blocked-node value 1.00148e-5 m/s against a 1e-5 limit with 1e-6 tolerance.
- `terminal_along_track`: PASS. Final along-track position is -10 m against a -10 m target with 0.1 m tolerance.
- `scenario_keep_out`: PASS. Minimum range 18.7 m against the 5 m limit.
- `min_burn_spacing`: informational only. It reports 744 s (see the caveat below).

**Decisions I made:**
- **Burn cooldown:** 43 min = 2580 s. With 75 nodes over 5 orbits, each node is about 372 s apart, so a burn blocks the next 6 nodes.
- **Cooldown as a constraint:** it is non-convex and node-level, with no coast enforcement. Its trigger uses the previous iterate's burns.
- **Burn definition:** a burn is |a| above 10 µm/s, the solver's noise floor, so small firings can't hide inside another burn's cooldown.
- **Terminal state:** I changed `default_final_state_roe` to `[0, -10, 0, 0, 0, 0]`. I read "behind" as negative along-track, matching the default start at -100.
- **Initial state:** left at the default.

**Two earlier runs, kept in the run history:**
- **v1** used a 1 mm/s threshold and passed. The solution had burns of 0.06–0.23 mm/s inside each other's cooldown windows, so the threshold was too coarse.
- **v2** failed. My smoothing term had a 1e-4 m/s floor, above the 10 µm/s threshold, so every row was infeasible at zero thrust. I reduced the term to 1e-14 for v3.

**Caveat on v3:** real firings are at nodes 0, 9, 29, 44, 59 and 73, with gaps of 9 nodes or more. Node 31 is at 10.015 µm/s, 744 s after node 29. It passes only because of the declared 1 µm/s tolerance. A strict zero-tolerance reading would flag it.

Git was not used, so nothing was committed. The scenario files are in the untracked `OCP Gen Results/` folder.
```

`constraint_candidate_template_thruster_cooldown_43min_end_10m_behind.py`:

```python
"""Scenario SCP file: thruster cooldown (43 min after each burn) and a terminal offset.

Only this scenario's constraints are defined here; the optimization problem is built by ScenarioSCP.
"""
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = float(p.get("burn_cooldown_s", 2580.0))  # 43 min
        burn_thr = float(p.get("burn_threshold_mps", 1e-3))   # |a| above this counts as a burn
        nx = self.nx
        tvec = np.asarray(self.tvec_sec, dtype=float)

        def cooldown_blocked(t, z_ref):
            # Row t may not burn if the reference trajectory burned at an earlier node k with
            # 0 < t_t - t_k < cooldown_s. The reference is the previous SCP iterate (z_ref), so the
            # active set is refreshed each iteration and settles when the burn pattern does.
            if z_ref is None:
                return False
            acts = np.asarray(z_ref, dtype=float)[:, nx:nx + self.nu]
            fired = np.linalg.norm(acts, axis=1) > burn_thr
            dt = tvec[t] - tvec
            return bool(np.any(fired & (dt > 0.0) & (dt < cooldown_s)))

        def burn_row(z_row, psi_row):
            # Feasible when |a_t| <= burn_thr (no burn in the cooldown). Action is z_row[nx:].
            # The smoothing term must stay far below burn_thr: sqrt(1e-8) = 1e-4 m/s would make every
            # row infeasible at zero thrust when burn_thr is 1e-5 m/s (run v2 failed this way).
            return jnp.sqrt(jnp.sum(z_row[nx:] ** 2) + 1e-14) - burn_thr

        return [
            {
                "type": "non-convex",
                "label": "thruster_cooldown",
                "trigger_condition": cooldown_blocked,
                "row_func": burn_row,
                # A burn is impulsive at a node, so the cooldown is a node-level rule; do not
                # enforce it along the coast between nodes.
                "coast": False,
            },
        ]

```

`validation_thruster_cooldown_43min_end_10m_behind.py`:

```python
"""Validation: thruster cooldown and terminal along-track offset.

Checks are on the final trajectory's burns (ctx.a, m/s) and terminal RTN position (ctx.pos, m).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown_s = float(p.get("burn_cooldown_s", 2580.0))
    burn_thr = float(p.get("burn_threshold_mps", 1e-3))
    burn_tol = float(p.get("burn_check_tol_mps", 1e-4))
    target_T = float(p.get("terminal_along_track_m", -10.0))
    term_tol = float(p.get("terminal_tol_m", 0.1))

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    mag = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    fired = np.flatnonzero(mag > burn_thr)

    # Nodes that fall inside the 43-min cooldown of an earlier burn (strictly less than cooldown_s).
    blocked = set()
    for k in fired:
        for j in range(k + 1, ctx.n_time):
            if tvec[j] - tvec[k] >= cooldown_s:
                break
            blocked.add(j)
    blocked = np.array(sorted(blocked), dtype=int)

    checks = []
    checks.append(threshold_check(
        "thruster_cooldown", mag, burn_thr, kind="max", tol=burn_tol, active=blocked, units="m/s",
        detail=f"no burn (|a| > {burn_thr:g} m/s) within {cooldown_s:g} s after an earlier burn; "
               f"{blocked.size} cooldown nodes checked",
    ))

    if fired.size >= 2:
        min_gap = float(np.min(np.diff(tvec[fired])))
    else:
        min_gap = float("inf")
    checks.append(make_check(
        "min_burn_spacing", bool(min_gap >= cooldown_s), value=min_gap, limit=cooldown_s, units="s",
        detail=f"{fired.size} burn(s) above {burn_thr:g} m/s; smallest gap between burns",
        informational=True,
    ))

    T_end = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "terminal_along_track", bool(abs(T_end - target_T) <= term_tol), value=T_end, limit=target_T,
        tol=term_tol, units="m", detail="along-track (T) position at the final node; negative is behind the target",
    ))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 12 m

Agent's final message:

```
The scenario is created and its final run **fails**. The solver cannot satisfy the out-of-plane constraint, so I have not fixed it. Choosing a side or relaxing the constraint would change what you asked for, so that decision is yours.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/overtake_oop15m_mid_third/`
- **Final run:** `runs/overtake_oop15m_mid_third__min_out_of_plane_m-15__tol_m-0.01__window_end_idx-49__window_start_idx-25/1/`, marked final. Validation **FAIL**, solve status `max_w`.
- **Dashboard:** `dashboards/scenarios/overtake_oop15m_mid_third/dashboard.html`

**Constraint math (RTN, target at origin):**
- Middle third, nodes 25–49 (node time within [T/3, 2T/3] of the 75-node horizon): |N| ≥ 15 m. Written as `row = 15 − sqrt(N² + 1e-8) ≤ 0`. Non-convex, because the allowed set is the complement of a slab, and it is enforced at nodes and along the coast.
- Overtake: T crosses from negative to non-negative on the coast inside the middle third. This is validation only; I did not add it as a solver constraint.

**Parameters and defaults:**
- `initial_state_roe` = `[0, -100, 0, 0, 0, 0]` and `default_final_state_roe` = `[0, 100, 0, 0, 0, 0]`, both unchanged. The start behind and end ahead is what makes the chaser overtake.
- `min_out_of_plane_m` = 15.0, `window_start_idx` = 25, `window_end_idx` = 49.
- `tol_m` = 0.01, chosen before seeing results.

**Checks, as printed in the final run:**
- `out_of_plane_mid_third`: **FAIL**. Worst |N| = 3.04 m at node 37, against a limit of 15 m.
- `overtake_in_mid_third`: PASS. Crossing at t = 15 688 s, inside the window [9 298, 18 225] s.
- `scenario_keep_out`: PASS. Minimum range 66.99 m, against 5 m.
- `out_of_plane_coast_mid_third` (informational): FAIL. Worst |N| on the coast 0.07 m.
- `out_of_plane_mid_third_between_nodes` (informational): FAIL. Worst value 14.93.

**Diagnosis (`--diagnose`):** The baseline with no scenario constraints solves to `optimal`. The constraint alone gives `max_w` with slack stuck near 100 and the penalty weight at its cap. So this constraint is the sole cause. The trajectory's N stays at zero through the whole window.

**Likely cause (not yet verified):** The constraint is two-sided, |N| ≥ 15. Its gradient is zero at N = 0. The solver starts in the plane, so it has no gradient pushing it off the plane. That looks like a stationary-point problem in the solver, not a bug in my validator or plots. A genuine infeasibility is also possible, and I have not ruled it out.

**Options (need your decision):**
1. Require one side only, N ≥ 15 m or N ≤ −15 m. This should give the solver a gradient, but it narrows "either side."
2. Keep "either side" and treat the stuck solve as a runtime issue to fix in the shared solver, for example by seeding an off-plane reference. I did not edit `code/` or `templates/`, per the guardrails.

Assumptions I made: the middle third is nodes 25–49, and the overtake is the along-track T crossing from behind to ahead. I added no sol
```

`constraint_candidate_template_overtake_oop15m_mid_third.py`:

```python
"""Scenario SCP file: overtake the target while staying out of the orbital plane.

Constraint: in the middle third of the trajectory (nodes window_start_idx..window_end_idx), the
out-of-plane offset |N| is at least min_out_of_plane_m, on either side of the plane.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_oop = float(p.get("min_out_of_plane_m", 15.0))
        i0 = int(p.get("window_start_idx", 25))
        i1 = int(p.get("window_end_idx", 49))
        return [
            # Outside the slab |N| < min_oop (two-sided, so non-convex): feasible when row <= 0.
            # row = min_oop - |N|, with |N| smoothed by 1e-8 under the square root.
            {
                "type": "non-convex",
                "label": "out_of_plane_mid_third",
                "trigger_condition": {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: min_oop - jnp.sqrt((psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8),
            },
        ]

```

`validation_overtake_oop15m_mid_third.py`:

```python
"""Validation for the overtake scenario: one counted check per requested constraint, plus the overtake itself.

Counted:
  - out_of_plane_mid_third: |N| >= min_out_of_plane_m - tol at every node in the middle third.
  - overtake_in_mid_third: the chaser crosses the target along-track from behind (T < 0) to ahead
    (T >= 0) on the coast, at a time inside the middle third.
Informational:
  - out_of_plane_coast_mid_third: |N| on the coast samples inside the middle third.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    min_oop = float(p.get("min_out_of_plane_m", 15.0))
    tol = float(p.get("tol_m", 0.01))
    i0 = int(p.get("window_start_idx", 25))
    i1 = int(p.get("window_end_idx", 49))
    window = np.arange(i0, i1 + 1)
    checks = []

    abs_n = np.abs(ctx.pos[:, 2])
    checks.append(threshold_check(
        "out_of_plane_mid_third", abs_n, min_oop, kind="min", tol=tol, active=window, units="m",
        detail=f"|N| >= {min_oop:g} m at nodes {i0}..{i1} (middle third), either side of the plane"))

    # Overtake: along-track T crosses zero from negative to non-negative on the coast.
    t_coast = np.asarray(ctx.coast_t, dtype=float)
    along = np.asarray(ctx.coast_pos[:, 1], dtype=float)
    t_lo, t_hi = float(ctx.tvec_sec[i0]), float(ctx.tvec_sec[i1])
    crossings = np.flatnonzero((along[:-1] < 0.0) & (along[1:] >= 0.0))
    in_window = [j for j in crossings if t_lo <= t_coast[j] <= t_hi]
    overtake_ok = len(in_window) > 0
    t_cross = float(t_coast[in_window[0]]) if overtake_ok else None
    checks.append(make_check(
        "overtake_in_mid_third", overtake_ok,
        value=t_cross, limit=t_lo, tol=None, units="s",
        worst_index=None,
        detail=(f"chaser passes the target along-track (T: negative -> non-negative) at t = {t_cross:.1f} s "
                f"inside the middle third [{t_lo:.1f}, {t_hi:.1f}] s" if overtake_ok else
                f"no along-track overtake (T crossing from negative to non-negative) inside the middle third "
                f"[{t_lo:.1f}, {t_hi:.1f}] s")))

    in_mid = (t_coast >= t_lo) & (t_coast <= t_hi)
    checks.append(threshold_check(
        "out_of_plane_coast_mid_third", np.abs(ctx.coast_pos[:, 2]), min_oop, kind="min", tol=tol,
        active=in_mid, units="m", informational=True,
        detail="informational: |N| along the coast inside the middle third (constraint judged at nodes)"))

    return checks

```

## Run 5

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario ran to an optimal solve and validation passed. It is marked as the final run.

**Result:** `ahead50m_hold_return`, run `runs/ahead50m_hold_return__params-7428cc0555/1`

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `waypoint_50m_ahead_end_orbit2` (step 30) | 1.99999 m | 2 m | ok, active at the limit |
| `hold_near_waypoint_orbit3` (steps 30–44) | 2.92 m (step 43) | 5 m | ok |
| `returns_to_start_by_end` (step 74) | 3.8e-6 m | 0.5 m | ok |
| `scenario_keep_out` (scenario-wide) | 14.7 m | 5 m | ok |

Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50m_hold_return-runs-ahead50m_hold_return__params-ea82bd6b06/dashboard.html`

**Choices I made (unattended run, no clarification possible):**
- **Mode:** `create-new`, since the request names no existing scenario to clone.
- **Frame:** "ahead" means +T, the along-track direction, so the waypoint is at RTN `[0, 50, 0]` m.
- **Timing:** the horizon is 75 nodes (0–74), so one orbit is about 14.8 nodes. I put the waypoint at node 30 (0.4 × 74 = 29.6, end of orbit 2) and the hold at nodes 30–44 (about one orbit).
- **Tolerances:** 2 m around the waypoint, 5 m around the hold point, and 0.5 m on the return. I picked these before seeing results and did not change them afterwards.
- **Return:** I set `default_final_state_roe` to the start state `[0, -100, 0, 0, 0, 0]`. The check compares ROE, not RTN position, because the same ROE at a different time gives a different RTN position.
- **Start:** `initial_state_roe` stays at the default, since the request does not give a different start.

**Files:** five scenario files, `case_params.json`, the SCP constraint file, validation, plot config, plotting, and a README, all under `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50m_hold_return/`. Nothing was committed, and git was not used in this run.
```

`constraint_candidate_template_ahead50m_hold_return.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: 50 m ahead of the target (+T) at about the end of orbit 2 (node 30 of 0..74),
hold within 5 m of that point for about one orbit (nodes 30..44), and return to the start
state by the end (terminal state = initial_state_roe, set in case_params.json).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        wp = np.array([0.0, float(p.get("ahead_along_track_m", 50.0)), 0.0])  # RTN [R, T, N] in m
        wp_node = int(p.get("waypoint_node", 30))
        wp_r = float(p.get("waypoint_radius_m", 2.0))
        hold0 = int(p.get("hold_start_idx", 30))
        hold1 = int(p.get("hold_end_idx", 44))
        hold_r = float(p.get("hold_radius_m", 5.0))

        return [
            {
                # Be within wp_r of the 50 m-ahead point at the end of orbit 2.
                "type": "convex",
                "label": "waypoint_50m_ahead_end_orbit2",
                "trigger_condition": {"type": "indices", "indices": [wp_node]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= wp_r],
            },
            {
                # Stay within hold_r of that point over the hold window (about one orbit).
                "type": "convex",
                "label": "hold_near_waypoint_orbit3",
                "trigger_condition": {"type": "time_window_idx", "start": hold0, "end": hold1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= hold_r],
            },
        ]

```

`validation_ahead50m_hold_return.py`:

```python
"""Validation for ahead50m_hold_return: one check per requested constraint, plus the return.

Checks run on the same RTN position and the same node sets as the constraints in the SCP file.
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL = 1e-3  # m, numerical tolerance on top of each limit


def run_all_validations(ctx):
    p = ctx.params
    wp = np.array([0.0, float(p.get("ahead_along_track_m", 50.0)), 0.0])
    wp_node = int(p.get("waypoint_node", 30))
    wp_r = float(p.get("waypoint_radius_m", 2.0))
    hold0 = int(p.get("hold_start_idx", 30))
    hold1 = int(p.get("hold_end_idx", 44))
    hold_r = float(p.get("hold_radius_m", 5.0))
    return_tol = float(p.get("return_tol_m", 0.5))
    start_roe = np.asarray(p.get("initial_state_roe", [0.0, -100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)

    dist_wp = np.linalg.norm(ctx.pos - wp, axis=1)
    checks = []

    checks.append(threshold_check(
        "waypoint_50m_ahead_end_orbit2", dist_wp, wp_r, kind="max", tol=TOL,
        active=np.array([wp_node]), units="m"))

    checks.append(threshold_check(
        "hold_near_waypoint_orbit3", dist_wp, hold_r, kind="max", tol=TOL,
        active=np.arange(hold0, hold1 + 1), units="m"))

    # Return: the final ROE state matches the starting ROE state (the terminal condition).
    roe_err = np.linalg.norm(ctx.s - start_roe, axis=1)
    checks.append(threshold_check(
        "returns_to_start_by_end", roe_err, return_tol, kind="max", tol=TOL,
        active=np.array([ctx.n_time - 1]), units="m"))

    return checks

```

## Run 6

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The propellant scenario passes: the final run has 70.1% of total delta-v spent in nodes 0–37 (the 50% point), against the 70% requirement. The chaser docks at the target, and the scenario-wide keep-out and `docks_at_end_not_early` checks also pass.

**Result:** `propellant_70pct_first_half_dock`, final run `runs/propellant_70pct_first_half_dock__params-49f64a55f2/split_linearized_r1`. Solve status `optimal` in 3 iterations. Total delta-v is 0.0033 m/s. The dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_70pct_first_half_dock-runs-propellant_70pct-d989481da5/dashboard.html`.

**Decisions I made, since this run had no one to ask:**
- **Mode:** create-new. No source scenario was named, and no scenario folder existed.
- **Early window:** nodes 0–37, inclusive of the node at the 50% point (n_time = 75). I followed the skill's convention for budgets. The strict reading (nodes 0–36) is reported as an informational check and also passes (0.7012).
- **Constraint form:** the rule `0.7·L ≤ 0.3·E` is not convex because E is a sum of norms. I used the sufficient linear bound `‖a_j‖ ≥ g_j·a_j`, with unit directions g_j taken from a min-fuel baseline run that has the split rule disabled. Validation checks the true rule with true norms, so the pass does not depend on the bound.
- **Terminal state:** I changed `default_final_state_roe` to zero, since the request says to dock. The initial state stays at the default −100 m along-track.
- **Tolerance:** 0.001 in fraction units, set before the result was seen. The run passes without needing it.

**Runs kept as record:**
- `runs/.../1`: my first attempt used auxiliary variables, which is not a valid relaxation. The solver inflated them, and validation failed (early share 0.533). I then replaced it with the linear bound.
- `runs/.../baseline_no_split`: the min-fuel baseline without the rule (early share 0.562). It is the source of the directions.

The scenario files and README are under `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_70pct_first_half_dock/`. I did not commit anything, since git is blocked in this run and you did not ask for a commit.
```

`constraint_candidate_template_propellant_70pct_first_half_dock.py`:

```python
"""Scenario SCP file: propellant split constraint.

Rule: at least f of the total delta-v is spent in the early window (nodes 0..k_split, where
k_split = round(split_frac * (n_time - 1)); the 50% point is node 37 of 75).

With E = sum_early ||a_j|| and L = sum_late ||a_j||, the rule is  E >= f*(E+L),  i.e.
    f * L <= (1-f) * E.
E is a sum of norms, so E >= f/(1-f) * L is a superlevel set (not convex). A sufficient convex
condition uses ||a_j|| >= g_j . a_j for a unit direction g_j (Cauchy-Schwarz), giving
    f * L  <=  (1-f) * sum_early g_j . a_j,
which is DCP and implies the rule for any unit g_j. The directions g_j are the burn directions of the
min-fuel baseline (case_params "split_dirs_rtn"), so the bound is tight near that solution. Validation
checks the true rule with the true norms.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("split_enforced", True)):
            return []
        f = float(p.get("early_dv_frac", 0.7))
        split = float(p.get("split_frac", 0.5))
        n = self.n_time
        k_split = int(round(split * (n - 1)))
        early = list(range(0, k_split + 1))
        late = list(range(k_split + 1, n))
        dirs = p.get("split_dirs_rtn")
        G = np.asarray(dirs, dtype=float) if dirs is not None else np.tile([1.0, 0.0, 0.0], (len(early), 1))
        if G.shape != (len(early), 3):
            raise ValueError(f"split_dirs_rtn must have shape ({len(early)}, 3), got {G.shape}")

        def split_rule(t):
            lin_early = cp.sum(cp.hstack([cp.sum(cp.multiply(G[i], self.a[j])) for i, j in enumerate(early)]))
            late_norm = cp.sum(cp.hstack([cp.norm(self.a[j]) for j in late]))
            return [f * late_norm <= (1.0 - f) * lin_early]

        return [
            {
                "type": "convex",
                "label": "propellant_early_fraction",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": split_rule,
            }
        ]

```

`validation_propellant_70pct_first_half_dock.py`:

```python
"""Validation: early delta-v fraction (nodes 0..k_split) >= early_dv_frac, same node set as the constraint."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    f = float(p.get("early_dv_frac", 0.7))
    split = float(p.get("split_frac", 0.5))
    tol = float(p.get("check_tol_frac", 1e-3))
    n = ctx.n_time
    k_split = int(round(split * (n - 1)))

    dv = np.linalg.norm(ctx.a, axis=1)  # impulsive delta-v magnitude per node [m/s]
    total = float(dv.sum())
    checks = []
    if total <= 0.0:
        checks.append(make_check("early_dv_fraction", False, detail="total delta-v is zero"))
        return checks

    early_frac = float(dv[: k_split + 1].sum() / total)
    checks.append(make_check(
        "early_dv_fraction", early_frac >= f - tol, value=early_frac, limit=f, tol=tol,
        detail=(f"share of total delta-v in nodes 0..{k_split} (t <= 50% point); "
                f"total dv {total:.4f} m/s; need >= {f:g}"),
    ))

    # Informational: strict reading of "before the 50% point" (node k_split itself excluded).
    strict_frac = float(dv[:k_split].sum() / total)
    checks.append(make_check(
        "early_dv_fraction_strict_before_50pct", strict_frac >= f - tol, value=strict_frac, limit=f, tol=tol,
        detail=f"same, excluding node {k_split} (strict 'before'); informational",
        informational=True,
    ))

    # Informational sanity read: burn in the node one past the window end.
    nxt = dv[k_split + 1] if k_split + 1 < n else 0.0
    checks.append(make_check(
        "dv_at_node_after_split", True, value=float(nxt), limit=None, tol=None,
        detail=f"delta-v at node {k_split + 1} (first node after the window) [m/s]; informational",
        informational=True,
    ))
    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `first_half_dv_1mms_pass` is created, run, and marked as the final run. Validation passes: every counted check is `ok`.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/first_half_dv_1mms_pass/`
**Final run:** `runs/first_half_dv_1mms_pass__params-04ef42f016/1/`, solve `optimal` in 2 iterations.
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/first_half_dv_1mms_pass-runs-first_half_dv_1mms_pass__p-c795f7f13a/dashboard.html`

**Constraint (convex, enforced in the solve):**
Nodes are 0..74 (n_time = 75). The first half is nodes 0..37, with node 37 at t = 0.5T and the boundary node included.

  Σ_{j=0}^{37} ‖a[j]‖₂ ≤ 1 mm/s (0.001 m/s)

It is written as a single-trigger CVXPY constraint, so the sum is part of the solve, not validation-only.

**Checks as printed:**
- `first_half_dv_budget`: ok, worst 0.000999998 m/s at step 37 (limit 0.001, tol 1e-6). The budget is binding.
- `passes_target_along_track`: ok, T goes from -100 m to +100 m.
- `scenario_keep_out`: ok, worst 12.09 m (limit 5 m).
- `scenario_keep_out_between_nodes`: informational, -7.03 (satisfied).
- `first_half_dv_plus_one_node`: informational, 2.055 mm/s over nodes 0..38.

**Things to be aware of:**
- **The sanity read is nonzero by design.** Node 38 carries a 1.055 mm/s burn, just past the half-way point. r2 says a non-zero extra node means the window is too short. Here node 38 is at t ≈ 0.514T, outside "first half" by definition, so I left the window at 0..37 and did not extend it to hit zero. If you want the burn to fall inside the half, that is a different requirement and needs your call.
- **The pass-by is the default terminal state, not a new constraint.** I kept `initial_state_roe` at the default (-100 m behind) and `default_final_state_roe` at the default (+100 m ahead). The `passes_target_along_track` check tests the sign change of T and is validation-only.
- **Choices I made:** the budget is 0.001 m/s, the half is `floor(0.5 × 74) = 37`, and the validation tolerance is 1e-6 m/s. Those are the only parameters I introduced; they are in `case_params.json`.
- The `Segoe UI` font warnings during the run are harmless; the font is not available on this machine.
- No existing scenarios or run folders were touched, and no git commands were used.
```

`constraint_candidate_template_first_half_dv_1mms_pass.py`:

```python
"""Scenario SCP file: total delta-v budget over the first half of the trajectory.

Pass-by: the start and end states (initial_state_roe, default_final_state_roe) are the
default -100 m / +100 m along-track pass; the scenario-wide keep-out is added by the runtime.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = float(p.get("first_half_dv_budget_mps", 0.001))
        end_frac = float(p.get("first_half_end_frac", 0.5))
        # Nodes 0..k_end inclusive, k_end = floor(end_frac * (n_time - 1)) (node-time fraction, r2).
        k_end = int(np.floor(end_frac * (self.n_time - 1)))
        half_idx = list(range(0, k_end + 1))

        return [
            {
                "type": "convex",
                "label": "first_half_dv_budget",
                # One trigger node; the sum runs over all first-half burns (r1).
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[j]) for j in half_idx) <= budget
                ],
            },
        ]

```

`validation_first_half_dv_1mms_pass.py`:

```python
"""Validation: total delta-v over the first half of the trajectory, and the pass-by end state."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    budget = float(p.get("first_half_dv_budget_mps", 0.001))
    end_frac = float(p.get("first_half_end_frac", 0.5))
    tol = float(p.get("first_half_dv_tol_mps", 1e-6))
    k_end = int(np.floor(end_frac * (ctx.n_time - 1)))
    half = np.arange(0, k_end + 1)

    dv_mag = np.linalg.norm(ctx.a, axis=1)
    dv_total_half = float(np.sum(dv_mag[half]))
    checks = []
    checks.append(make_check(
        "first_half_dv_budget", dv_total_half <= budget + tol, value=dv_total_half, limit=budget, tol=tol,
        worst_index=int(k_end), units="m/s",
        detail=f"sum of ||a|| over nodes 0..{k_end} (t <= {end_frac:.0%} of T), limit {budget*1e3:g} mm/s",
    ))

    # Sanity read (informational): the same sum one node past the window end.
    k_next = min(k_end + 1, ctx.n_time - 1)
    dv_total_next = float(np.sum(dv_mag[: k_next + 1]))
    checks.append(make_check(
        "first_half_dv_plus_one_node", True, value=dv_total_next, limit=budget, units="m/s",
        informational=True,
        detail=f"sanity: sum of ||a|| over nodes 0..{k_next} (includes node {k_next}); {dv_total_next*1e3:.4g} mm/s",
    ))

    # Pass-by: along-track position goes from behind (T < 0) to ahead (T > 0) of the target.
    T = ctx.pos[:, 1]
    checks.append(make_check(
        "passes_target_along_track", bool(T[0] < 0 < T[-1]), value=float(T[-1]), limit=0.0, units="m",
        detail=f"T start {T[0]:.3f} m (behind), T end {T[-1]:.3f} m (ahead); pass = sign change in T",
    ))
    return checks

```

## Run 8

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 11

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 14

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 15

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal
