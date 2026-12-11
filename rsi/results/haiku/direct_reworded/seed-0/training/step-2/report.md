# Report

4 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Flight, we need a docking plan where, once the chaser is inside 15 m of range, the line from the target to the chaser is held to no more than 10 degrees off the direction ahead of the target, meaning the positive along-track direction.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 43.3 deg

Agent's final message:

```
The docking plan does not solve: the final run is **FAIL**. The solver stops as `stopped_unbounded` and the cone check is violated, so there is no passing trajectory to hand off.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/docking_los_cone_15m/runs/docking_los_cone_15m__params-ef1a320db2/2/` (marked final)
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_los_cone_15m-runs-docking_los_cone_15m__params-ef1a320db2-2/dashboard.html`

**Checks, final run:**
- `los_cone_within_15m`: **FAIL**. Worst 2.78 m at step 69 (limit 0, tol 1 mm). The angle at that node is 53°.
- `reaches_15m_zone`: ok. The chaser comes within 15 m (closest approach ~3 mm).
- `scenario_keep_out`: ok. Minimum distance 96 m at step 1; the 5 m keep-out is not violated.
- `docks_at_end_not_early`: ok.
- `los_angle_within_15m_info` (informational): 53.3° worst at step 69, limit 10°.

**What the solver did:** CLARABEL and ECOS failed, SCS returned unbounded, and the solver kept the last accepted iterate after 20 iterations. The solver log shows the non-convex slack growing while its penalty rose about 15×.

**Diagnosis (`--diagnose`, `diagnose.json`):**
- No scenario constraints: optimal in 8 iterations, but the cone check fails. The baseline approaches from behind along −T (about 180°), as expected.
- `los_cone_within_15m` alone: `stopped_unbounded` after 20 iterations, the same as the full scenario.

So the constraint alone breaks the solve. The diagnosis does not show the problem is infeasible. Given that, I'd treat it as a solver/linearization problem, not a proof that the requirement cannot be met.

**Formulation history (both runs kept in `runs/`):**
- Run `1` used `min(sqrt(R²+N²) − tan(10°)·T, 15 − r)`. It failed after 8 iterations with a 3.9 m violation. I suspected the `sqrt` gradient near the +T axis.
- Run `2` (the final run) uses the squared form `min(max((R²+N²−tan²·T²)/15, −T), 15 − r)`. It is the same feasible set, but it still fails with a 2.8 m violation after 20 iterations.

I stopped here, per the skill's two-round limit, so I did not sweep parameters or windows.

**Decisions I made:**
- **Reading of the requirement:** at every node within 15 m, and along the coast between nodes, the angle from +T is at most 10°. I did not latch the constraint after the first entry into 15 m. The docking end state makes the two readings coincide in practice.
- **Final state changed** from the default pass-by `[0,100,0,0,0,0]` to docking `[0,0,0,0,0,0]`, because this is a docking plan.
- **Initial state kept** at the default `[0,−100,0,0,0,0]`, since you gave no other start.
- **Validation tolerance** 1 mm (`los_tol_m`), chosen once and not changed.
- **Scenario-wide keep-out** untouched.

**Options for you:**
1. Report the solver `stopped_unbounded` behaviour with a single non-convex min/max row as a runtime issue. Fixing it means changing shared code, which I did not do.
2. Accept a convex restriction (for example, 
```

`constraint_candidate_template_docking_los_cone_15m.py`:

```python
"""Scenario SCP file: line-of-sight cone inside 15 m of the target (docking approach).

Requirement: once the chaser is within 15 m of the target, the line from the target to the chaser
is within 10 degrees of the +T direction (positive along-track). Outside 15 m there is no cone.

Math (RTN, target at origin, axis +T, apex at target):
    range    = |(R, T, N)|
    cone     = R^2 + N^2 - tan(10 deg)^2 * T^2     <= 0 inside the double cone
    forward  = -T                                   <= 0 on the +T side
    inside   = max(cone, forward) / 15 m            <= 0 exactly inside the 10 deg cone around +T
    zone     = 15 - range                           <= 0 outside the 15 m zone
    row      = min(inside, zone)                    feasible when <= 0
Violated only when the chaser is inside 15 m AND outside the cone.

The squared form is used instead of sqrt(R^2 + N^2): sqrt has a gradient that blows up when the chaser
is near the +T axis, which is where the SCP linearization starts and the cone is tight.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        zone_m = float(p.get("los_zone_radius_m", 15.0))
        half_angle_deg = float(p.get("los_half_angle_deg", 10.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
        nx = self.nx

        def los_cone_row(z_row, psi_row):
            # Scaled by the zone radius so the row is in meters (the coast tolerance is in row units).
            # max(cone, forward) <= 0 exactly when the chaser is inside the cone around +T (apex at target).
            # The range is smoothed with 1e-8 only; it is needed only where the zone term is active.
            rtn = psi_row @ z_row[:nx]
            cone = (rtn[0] ** 2 + rtn[2] ** 2 - tan_half ** 2 * rtn[1] ** 2) / zone_m
            forward = -rtn[1]
            inside = jnp.maximum(cone, forward)
            rng = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            zone = zone_m - rng
            return jnp.minimum(inside, zone)

        return [
            {
                "type": "non-convex",
                "label": "los_cone_within_15m",
                "trigger_condition": {"type": "always"},
                "row_func": los_cone_row,
            },
        ]

```

`validation_docking_los_cone_15m.py`:

```python
"""Validation for docking_los_cone_15m: one counted check for the cone, one that the approach reaches the zone.

Same quantity as the constraint: off-axis (sqrt(R^2+N^2)) minus tan(half angle) * T, at every node whose
range is within the zone radius. An informational check reports the angle itself (off +T) at nodes 1 m or
more from the target, where the angle is meaningful.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    zone_m = float(p.get("los_zone_radius_m", 15.0))
    half_angle_deg = float(p.get("los_half_angle_deg", 10.0))
    tol = float(p.get("los_tol_m", 1e-3))

    R = ctx.rtn[:, 0]
    T = ctx.rtn[:, 1]
    N = ctx.rtn[:, 2]
    rng = np.linalg.norm(ctx.rtn[:, :3], axis=1)
    off_axis = np.hypot(R, N)
    in_zone = np.where(rng <= zone_m)[0]

    checks = []

    cone_excess = off_axis - np.tan(np.deg2rad(half_angle_deg)) * T
    checks.append(threshold_check(
        "los_cone_within_15m", cone_excess, 0.0, kind="max", tol=tol, active=in_zone, units="m",
        detail=f"nodes within {zone_m:g} m of the target: sqrt(R^2+N^2) - tan({half_angle_deg:g} deg) * T <= 0",
    ))

    checks.append(make_check(
        "reaches_15m_zone", passed=in_zone.size > 0, value=float(rng.min()), limit=zone_m, units="m",
        detail="the chaser comes within the zone radius at some node (the cone is then enforced)",
    ))

    angle_deg = np.degrees(np.arctan2(off_axis, T))
    meaningful = np.where((rng <= zone_m) & (rng >= 1.0))[0]
    checks.append(threshold_check(
        "los_angle_within_15m_info", angle_deg, half_angle_deg, kind="max", tol=0.0, active=meaningful,
        units="deg", informational=True,
        detail="angle between the target-to-chaser line and +T at nodes 1 m to 15 m from the target",
    ))

    return checks

```

## Run 2

Request:

> Plan a trajectory that ends docked to the target, and whenever the chaser is within 8 metres of the target, keep its relative speed under 9 centimetres per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 83.8 mm/s

Agent's final message:

```
The scenario ran, but the trajectory fails the 8 m speed rule, so I have not produced a passing plan. The solver did not converge on it, and I stopped rather than loosen the requirement.

**What I built** (scenario `docking_near_speed_limit`, under `OCP Gen Results/rpod-constraint-integration/scenarios/`):
- **Speed rule:** whenever range to target is at most 8 m, relative speed (RTN velocity relative to the target) must be at most 9 cm/min = 0.0015 m/s. It is a non-convex row function, violated only when inside 8 m *and* faster than the limit. It is enforced along the coasts too.
- **Docked at the end:** terminal state set to the target, `[0,0,0,0,0,0]`, instead of the 100 m pass-by default.
- **Start state:** the default 100 m behind the target, since the request gives none.
- **Tolerance:** 1e-5 m/s on the speed check, chosen before solving.

**Final run** (marked final): `runs/docking_near_speed_limit__params-82933813c2/1`
- Solve status `max_w` after 29 iterations, validation **FAIL**.
- `near_target_speed_limit`: FAIL, worst 0.0853 m/s at step 73 against 0.0015 m/s.
- `docked_at_end`: ok (2.96e-6 m). `scenario_keep_out`: ok (55.9 m against 5 m). `docks_at_end_not_early`: ok.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_near_speed_limit-runs-docking_near_speed_limit__param-52c2db0fbf/dashboard.html`

**Diagnosis** (`--diagnose`, one run):
- Baseline with no speed rule solves optimally in 8 iterations, but still fails the 8 m speed check. So the rule is binding, and the natural docking trajectory violates it.
- The rule alone also ends at `max_w`.
- The failing point is the arrival at the target. The chaser reaches the target at step 73 at 85 mm/s, and only the burn at step 73 brings it to rest at step 74. The validator reads that arrival speed, so the rule fails there. The solver did not find a slower arrival.

I judge this an infeasibility or hard-convergence problem for this horizon and burn structure. It is not a bug in the row or validator, since they use the same quantity and steps. I did not weaken the constraint, change the tolerance, or edit the runtime, because the skill forbids those.

**Options (need your decision):**
1. Exempt the final docking burn from the rule (for example, apply it only before the last two nodes). This changes the requirement, so it needs your approval.
2. Allow a longer horizon or more nodes, which would give the approach more room to slow down. This is a runtime change.
3. Relax the limit (for example to 15 cm/min) to check whether the problem is the margin or the structure.

**Other notes:**
- I did not commit anything. The scenario files and run outputs are in the working tree.
- The scenario folder also contains `diagnose.json`.
```

`constraint_candidate_template_docking_near_speed_limit.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: whenever the chaser is within 8 m of the target, its relative speed (RTN velocity
relative to the target) stays under 9 cm/min = 0.0015 m/s. The trajectory must end docked
(terminal state = target, set in case_params.json).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R = float(p.get("near_target_radius_m", 8.0))
        vmax = float(p.get("near_target_speed_limit_mps", 0.0015))

        def near_speed_row(z_row, psi_row):
            # Feasible when <= 0. Violated (> 0) only when BOTH the chaser is inside the radius
            # AND its relative speed exceeds the limit: min(a, b) > 0 iff a > 0 and b > 0.
            # Both terms are dimensionless so one tolerance fits the coast checks.
            rtn = psi_row @ z_row[:self.nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            v = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-8)
            return jnp.minimum((R - r) / R, (v - vmax) / vmax)

        return [
            {
                "type": "non-convex",
                "label": "near_target_speed_limit",
                "trigger_condition": {"type": "always"},
                "row_func": near_speed_row,
                "tol": 1e-3,
            },
        ]

```

`validation_docking_near_speed_limit.py`:

```python
"""Validation: the 8 m speed rule at the nodes, and docking at the end."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R = float(p.get("near_target_radius_m", 8.0))
    vmax = float(p.get("near_target_speed_limit_mps", 0.0015))
    tol = float(p.get("near_target_speed_tol_mps", 1e-5))
    docked_r = float(p.get("docked_radius_m", 0.01))

    rng = np.linalg.norm(ctx.pos, axis=1)     # range to target [m]
    speed = np.linalg.norm(ctx.vel, axis=1)   # relative speed, RTN [m/s]
    near = np.flatnonzero(rng <= R)           # nodes inside 8 m (same definition as the constraint)

    checks = []
    if near.size:
        checks.append(threshold_check(
            "near_target_speed_limit", speed, vmax, kind="max", tol=tol, active=near, units="m/s",
            detail=f"relative speed at nodes within {R:g} m (limit {vmax * 60 * 100:g} cm/min)"))
    else:
        checks.append(make_check("near_target_speed_limit", True, detail="no node within the radius"))

    checks.append(threshold_check(
        "docked_at_end", rng, docked_r, kind="max", tol=1e-6, active=[ctx.n_time - 1], units="m",
        detail="range to target at the final node (docked)"))
    return checks

```

## Run 3

Request:

> Trajectory specification: the chaser shall pass within 2 m of a waypoint located 40 m behind and 15 m below the target at the midpoint of the trajectory, and shall subsequently pass by the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 34.8 m

Agent's final message:

```
The scenario passes: the chaser comes within 2 m of the waypoint at the midpoint and then passes the target. Validation is PASS and the solve is optimal (1 iteration). The run is marked final.

**Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/waypoint_midpoint_pass_by/runs/…/baseline/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/waypoint_midpoint_pass_by-runs-waypoint_midpoint_pass_by__way-1d1222d691/dashboard.html`

**Checks, as printed by the runner:**

| Check | Result | Counts |
|---|---|---|
| `midpoint_waypoint_within_2m` | worst 2 m at step 37, limit 2 m (tol 1 mm) | yes, ok |
| `pass_by_target_after_midpoint` | T crosses 0 at step 50 | yes, ok |
| `min_range_after_midpoint` | 10.84 m at step 49 | info only |
| `scenario_keep_out` | worst 10.84 m, limit 5 m | yes, ok |
| `scenario_keep_out_between_nodes` | −5.83 (satisfied along coasts) | info only |

**Decisions I made (no user was available):**
- **Frame:** RTN with the target at the origin. "Below" is R = −15 m and "behind" is T = −40 m, with N = 0. The waypoint is therefore [−15, −40, 0] m.
- **Midpoint:** the node at index `n_time // 2`.
- **Waypoint constraint:** a convex ball, ‖r[mid] − r_wp‖ ≤ 2 m, enforced exactly at that node. No margin was needed because it is convex.
- **Pass-by:** handled by the default terminal state `[0, 100, 0, 0, 0, 0]` (about 100 m ahead) and a validation check. The check requires along-track T to cross from negative to non-negative after the midpoint. I did not add a solver constraint for it.
- **Initial state:** unchanged at `[0, −100, 0, 0, 0, 0]`.
- **Keep-out:** the runtime's scenario-wide keep-out was not modified.

**Caveats:**
- The `pass_by_target_after_midpoint` line prints "worst 5.31 m", but that number is the along-track T at the crossing node, not a range. The actual closest approach after the midpoint is 10.84 m (see `min_range_after_midpoint`).
- The solver put the chaser exactly on the 2 m boundary at the midpoint, as expected for an active constraint.
- This was one baseline run with no parameter sweeps.
- Git was not used, so nothing was committed. The new files are untracked under `OCP Gen Results/`.
```

`constraint_candidate_template_waypoint_midpoint_pass_by.py`:

```python
"""Scenario SCP file: midpoint waypoint constraint for waypoint_midpoint_pass_by.

Requirement: the chaser passes within 2 m of a waypoint located 40 m behind and 15 m below the
target at the midpoint of the trajectory. The subsequent pass-by of the target is the default
terminal state (default_final_state_roe) and is checked in validation.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # RTN waypoint relative to the target: R radial (negative = below), T along-track (negative = behind).
        wp = np.array([
            float(p.get("waypoint_R_m", -15.0)),
            float(p.get("waypoint_T_m", -40.0)),
            float(p.get("waypoint_N_m", 0.0)),
        ])
        radius = float(p.get("waypoint_radius_m", 2.0))
        mid = self.n_time // 2

        return [
            {
                # Staying inside a ball is convex: |r[mid] - wp| <= radius, enforced at the midpoint node.
                "type": "convex",
                "label": "midpoint_waypoint_within_2m",
                "trigger_condition": {"type": "indices", "indices": [mid]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= radius
                ],
            },
        ]

```

`validation_waypoint_midpoint_pass_by.py`:

```python
"""Validation for waypoint_midpoint_pass_by: one check per requirement.

1. midpoint_waypoint_within_2m: distance from the chaser to the waypoint at the midpoint node <= 2 m.
2. pass_by_target_after_midpoint: after the midpoint, the chaser's along-track coordinate T crosses
   from negative (behind the target) to non-negative (ahead of it) at a node, i.e. it passes the target.
3. min_range_after_midpoint (informational): closest node-level approach to the target after the midpoint.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    wp = np.array([
        float(p.get("waypoint_R_m", -15.0)),
        float(p.get("waypoint_T_m", -40.0)),
        float(p.get("waypoint_N_m", 0.0)),
    ])
    radius = float(p.get("waypoint_radius_m", 2.0))
    n = int(ctx.n_time)
    mid = n // 2

    # 1. Waypoint passage at the midpoint node.
    dist_wp = np.linalg.norm(ctx.pos - wp, axis=1)
    checks.append(threshold_check(
        "midpoint_waypoint_within_2m", dist_wp, radius, kind="max", tol=1e-3,
        active=np.array([mid]), units="m",
        detail=f"waypoint RTN = {wp.tolist()} m at node {mid}",
    ))

    # 2. Pass-by of the target after the midpoint: T goes from < 0 to >= 0 at a node after mid.
    along = ctx.pos[:, 1]
    crossing = None
    if along[mid] < 0.0:
        for k in range(mid + 1, n):
            if along[k - 1] < 0.0 and along[k] >= 0.0:
                crossing = k
                break
    passed = crossing is not None
    checks.append(make_check(
        "pass_by_target_after_midpoint", passed,
        value=None if crossing is None else along[crossing],
        limit=0.0, units="m",
        worst_index=crossing,
        detail=(f"along-track T crosses 0 at node {crossing} (T at midpoint = {along[mid]:.3f} m)"
                if passed else f"no node after midpoint {mid} where T crosses from <0 to >=0"),
    ))

    # 3. Informational: closest node-level approach to the target after the midpoint.
    rng = np.linalg.norm(ctx.pos, axis=1)
    k_min = mid + 1 + int(np.argmin(rng[mid + 1:])) if mid + 1 < n else mid
    checks.append(make_check(
        "min_range_after_midpoint", True, value=float(rng[k_min]), units="m",
        worst_index=k_min, informational=True,
        detail=f"closest node after midpoint at node {k_min}",
    ))

    return checks

```

## Run 4

Request:

> New scenario requirements: the chaser passes within 6 m of a point 20 m above the target a quarter of the way through the trajectory, it stays at least 8 m out of the orbital plane on either side from 40% to 60% of the way through, and its total delta-v in the last quarter before passing by the target is no more than 0.6 mm/s.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 4.45 m
- T08 (delta-v budget): missed by 177 mm/s

Agent's final message:

```
The scenario does not pass. The pass-by requirement and the delta-v cap cannot both be met, so the run is marked FAIL and I did not relax any limit.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/pass20m_quarter_dv_cap/`, label `pass20m_quarter_dv_cap`)
- **Pass-by (convex):** the chaser is within 6 m of the point (+20 m R, 0, 0) at node 19, which is 25% of the 75-node trajectory.
- **Out of plane (non-convex):** |N| ≥ 8 m at nodes 30–44 (40%–60%), with a 1 cm margin in the solve and the check at 8 m.
- **Delta-v cap (convex):** Σ‖aᵢ‖ over nodes 0–19 ≤ 0.6 mm/s.

**Assumptions I made, since no one was available to ask**
- "20 m above the target" is +R (radial, away from Earth).
- "Out of the orbital plane" means |N| ≥ 8 m, on either side.
- "The last quarter before passing" is 0%–25%, and I included the burn at the pass node (the stricter reading).
- Node indices come from `round(f·(n−1))`: 25% → 19, 40% → 30, 60% → 44.
- Tolerances: 1 mm on the two position checks, 1e-6 m/s on the delta-v check.
- Initial state and default final state are unchanged. The scenario-wide 5 m keep-out is untouched.

**Result (final run `pass20m_quarter_dv_cap__params-da4b5ef685/run1`)**
- Solve: `stopped_unbounded`. The solver log shows the convex subproblems reported infeasible on every iteration.
- `pass_point_within_6m`: PASS, 5.99986 m.
- `out_of_plane_min_8m`: FAIL, worst 3.55 m at step 37.
- `dv_cap_before_pass`: FAIL, 15.5 mm/s against a 0.6 mm/s cap.
- `scenario_keep_out`: PASS, 14.2 m.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass20m_quarter_dv_cap-runs-pass20m_quarter_dv_cap__params-da-2db4825628/dashboard.html`

**Diagnosis (`--diagnose`, run once)**
- The pass-by ball and the delta-v cap are infeasible together (`stopped_unbounded`). This is the core conflict.
- Physically, moving the chaser about 14 m radially takes roughly 8 mm/s or more of delta-v in the first quarter. That is an estimate from orbital sensitivity, not a measured minimum. The 0.6 mm/s cap is about an order of magnitude too small.
- The out-of-plane constraint alone did not converge in 50 iterations, so I could not confirm it is satisfiable by itself. This is separate from the delta-v conflict and needs its own look.
- I found no coding error. The constraint and the validator use the same quantities, nodes and tolerances.

**Options (not applied; need your decision)**
1. Raise the delta-v cap to a value the pass-by actually needs (about 8–15 mm/s, to be confirmed).
2. Move the pass to a later fraction, or widen the pre-pass window, so more delta-v is allowed before the pass.
3. Keep the requirement as written and accept it as infeasible.

I did not commit anything, and git was not used in this run.
```

`constraint_candidate_template_pass20m_quarter_dv_cap.py`:

```python
"""Scenario SCP file: pass-by point, out-of-plane band and delta-v cap before the pass.

Node indices come from time fractions of the horizon: node = round(frac * (n_time - 1)), ties up.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _node(frac, n_time):
    return int(np.floor(float(frac) * (n_time - 1) + 0.5))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        i_pass = _node(p["pass_fraction"], n)
        i_op0 = _node(p["offplane_from_frac"], n)
        i_op1 = _node(p["offplane_to_frac"], n)
        pass_pt = np.array([float(p["pass_offset_R_m"]), 0.0, 0.0])  # +R = 20 m above the target
        pass_rad = float(p["pass_radius_m"])
        n_min = float(p["offplane_min_m"]) + float(p.get("offplane_margin_m", 0.01))
        dv_cap = float(p["dv_cap_mps"])

        return [
            {
                # Pass-by: inside the 6 m ball around the point, at the pass node (convex).
                "type": "convex",
                "label": "pass_point_within_6m",
                "trigger_condition": {"type": "indices", "indices": [i_pass]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - pass_pt) <= pass_rad],
            },
            {
                # Out of the orbital plane: |N| >= n_min over the 40-60% window (non-convex, soft).
                "type": "non-convex",
                "label": "out_of_plane_8m",
                "trigger_condition": {"type": "time_window_idx", "start": i_op0, "end": i_op1, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: n_min - jnp.sqrt((psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8),
            },
            {
                # Total delta-v over nodes 0..i_pass (the quarter before the pass) <= cap (convex).
                # One constraint on one node, summing the burns over all the nodes it needs.
                "type": "convex",
                "label": "dv_cap_before_pass",
                "trigger_condition": {"type": "indices", "indices": [i_pass]},
                "constraint": lambda t: [sum(cp.norm(self.a[i]) for i in range(i_pass + 1)) <= dv_cap],
            },
        ]

```

`validation_pass20m_quarter_dv_cap.py`:

```python
"""Validation: one check per requested constraint, on the same nodes and quantities as the constraints."""
import numpy as np

from validation_tools import make_check, threshold_check


def _node(frac, n_time):
    return int(np.floor(float(frac) * (n_time - 1) + 0.5))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    i_pass = _node(p["pass_fraction"], n)
    i_op0 = _node(p["offplane_from_frac"], n)
    i_op1 = _node(p["offplane_to_frac"], n)
    pass_pt = np.array([float(p["pass_offset_R_m"]), 0.0, 0.0])
    checks = []

    # 1. Distance to the pass point at the pass node <= 6 m (tol 1 mm).
    d_pass = np.linalg.norm(ctx.pos - pass_pt, axis=1)
    checks.append(threshold_check("pass_point_within_6m", d_pass, float(p["pass_radius_m"]), kind="max",
                                  tol=1e-3, active=np.array([i_pass]), units="m"))

    # 2. |N| (out of the orbital plane) >= 8 m over 40-60% (tol 1 mm).
    checks.append(threshold_check("out_of_plane_min_8m", np.abs(ctx.pos[:, 2]), float(p["offplane_min_m"]),
                                  kind="min", tol=1e-3, active=np.arange(i_op0, i_op1 + 1), units="m"))

    # 3. Cumulative delta-v through the pass node <= 0.6 mm/s (tol 1e-6 m/s = 0.001 mm/s).
    cum_dv = np.cumsum(np.linalg.norm(ctx.a, axis=1))
    checks.append(threshold_check("dv_cap_before_pass", cum_dv, float(p["dv_cap_mps"]), kind="max",
                                  tol=1e-6, active=np.array([i_pass]), units="m/s"))

    return checks

```

## Run 5

Request:

> Flight, we need a plan where the chaser holds at least 25 m behind the target until the midpoint of the trajectory, and after that the chaser goes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. The chaser holds at least 25 m behind the target through the trajectory midpoint, then passes the target.

**Result (final run):** solver status `optimal` (4 iterations), validation PASS.
- `hold_behind_target`: worst along-track T = −25 m at step 37 (the midpoint), limit −25 m, tol 0.001 m. The constraint is active right at the boundary, as expected.
- `passes_by_target_at_end`: T = +100 m at the final node, so the chaser ends ahead of the target.
- `scenario_keep_out`: closest node approach 5.08 m against the 5 m runtime keep-out, so it holds.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/hold_behind_25m_to_midpoint/` holds the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`. The final run is at `runs/.../hold-behind-25m/`, and the dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/hold_behind_25m_to_midpoint-runs-hold_behind_25m_to_midpoint-0c2c05a0f8/dashboard.html`. The along-track plot shows T staying at or below −25 m through the shaded hold window, then rising through zero to +100 m.

**Decisions I made without asking:**
- **"Behind"** means the −T side of the target. That matches the default starting state, which sits 100 m along −T.
- **Constraint form:** a single convex halfspace, T ≤ −25 m, at every node from the start through the midpoint. Being 25 m or more on the −T side also implies at least 25 m from the target.
- **Midpoint:** node index `round(0.5 × (n_time − 1))`, inclusive, which is step 37 here.
- **Pass-by:** I kept the default terminal state, +100 m along T. I added no constraint after the midpoint.
- **Tolerance:** 1 mm, chosen before the run and not changed afterward.
- **Dashboard:** I did not draw the halfspace on the position planes, since it would cover the whole trajectory. The hold window is shaded on the time plots instead.

Everything was written as untracked files under `OCP Gen Results/`. I did not commit anything, and I did not use git.
```

`constraint_candidate_template_hold_behind_25m_to_midpoint.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The chaser holds at least 25 m behind the target (along-track T <= -25 m, RTN) at every node
from the start up to the trajectory midpoint. After the midpoint there is no requested
constraint, so the chaser passes the target (terminal state is the default +100 m ahead).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_behind_m = float(p.get("min_behind_m", 25.0))
        hold_until_frac = float(p.get("hold_until_frac", 0.5))
        # Last node of the hold window: the trajectory midpoint (inclusive).
        mid_idx = int(round(hold_until_frac * (self.n_time - 1)))

        return [
            {
                # Behind = the -T side of the target (along-track T <= -min_behind_m).
                # Halfspace in RTN, linear in the ROE state: convex, enforced exactly at each node.
                "type": "convex",
                "label": "hold_behind_target",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": 0,
                    "end": mid_idx,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -min_behind_m],
            },
        ]

```

`validation_hold_behind_25m_to_midpoint.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks the along-track position T (RTN) at the nodes over the hold window, from the start to
the midpoint (inclusive), against T <= -min_behind_m. A final check confirms the chaser ends
on the far side of the target (it has passed by).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    min_behind_m = float(p.get("min_behind_m", 25.0))
    hold_until_frac = float(p.get("hold_until_frac", 0.5))
    tol = float(p.get("behind_check_tol_m", 1e-3))
    mid_idx = int(round(hold_until_frac * (ctx.n_time - 1)))
    window = np.arange(0, mid_idx + 1)

    along_track = ctx.rtn[:, 1]  # T [m]; negative = behind the target
    checks.append(threshold_check(
        "hold_behind_target", along_track, -min_behind_m,
        kind="max", tol=tol, active=window, units="m",
    ))

    # The requested pass-by: after the midpoint the chaser is ahead of the target at the end.
    checks.append(make_check(
        "passes_by_target_at_end", bool(along_track[-1] > 0.0),
        value=float(along_track[-1]), limit=0.0, units="m",
        detail="along-track position at the final node (must be ahead of the target, T > 0)",
    ))

    return checks

```

## Run 6

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `waypoint_20m_radial_third` is written, run, and marked as the final run. Solve status is optimal (1 iteration) and validation is PASS.

**Result: the requirement is met.**

| Check | Result | Limit |
|---|---|---|
| `waypoint_20m_radial_third` | worst 3 m at step 25 (9298 s) | ≤ 3 m (tol 0.001) |
| `pass_by_target_after_waypoint` | T at node 25 = −0.295 m, T at end = +100 m | T(k) ≤ 0 and T(end) > 0 |
| `scenario_keep_out` (runtime) | worst 10.07 m at step 46 | ≥ 5 m until 80% |
| `scenario_keep_out_between_nodes` (info) | −4.88 | ≤ 0 |

The waypoint check sits exactly on its limit because the convex ball is active at the node. The R–T figure confirms the chaser passes through the 20 m waypoint circle at the one-third node and then sweeps past the target, ending about 100 m ahead.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/waypoint_20m_radial_third/runs/waypoint_20m_radial_third__waypoint_radial_m-20__waypoint_tol_m-3/waypoint-third-v1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/waypoint_20m_radial_third-runs-waypoint_20m_radial_third__way-8922714c7a/dashboard.html`

**Decisions I made (no one was available to ask):**
- **"Above the target"** means +R, away from Earth. The waypoint is at RTN `[20, 0, 0]` m.
- **"One-third point"** is node `n_time // 3` (node 25 here). The constraint, validation, plot and plot config all use the same index.
- **Waypoint constraint** is convex: `||r(k) − [20,0,0]|| ≤ 3 m`, enforced exactly at that node.
- **"Pass by the target"** has no solver constraint. I checked it in validation only: the chaser is behind the target's along-track line at the waypoint and ahead of it at the end. The default terminal state `[0, 100, 0, 0, 0, 0]` already implements the pass-by, so I kept it.
- **Initial state** is the default `[0, −100, 0, 0, 0, 0]`.
- **Tolerance** for the validation check is 1e-3 m, set before seeing results.

**Files:** the scenario folder is under `OCP Gen Results/` at the repo root, which is new and untracked. I did not commit anything, and I did not use git, since it is blocked in this run. The waypoint node is also drawn with the scenario-wide keep-out unchanged.
```

`constraint_candidate_template_waypoint_20m_radial_third.py`:

```python
"""Scenario SCP file: waypoint 20 m radially above the target at the one-third node."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        wp_r = float(p.get("waypoint_radial_m", 20.0))   # radial (+R, away from Earth) offset of the waypoint
        wp_tol = float(p.get("waypoint_tol_m", 3.0))     # allowed distance from the waypoint
        k = self.n_time // 3                              # one-third node
        wp = np.array([wp_r, 0.0, 0.0])                   # RTN, target at origin

        return [
            {
                "type": "convex",
                "label": "waypoint_20m_radial_third",
                "trigger_condition": {"type": "indices", "indices": [k]},
                # ||r(k) - wp|| <= 3 m  (convex ball, enforced exactly at the node)
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= wp_tol
                ],
            },
        ]

```

`validation_waypoint_20m_radial_third.py`:

```python
"""Validation: waypoint 20 m radial at the one-third node, and a pass-by of the target afterwards."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    wp_r = float(p.get("waypoint_radial_m", 20.0))
    wp_tol = float(p.get("waypoint_tol_m", 3.0))
    k = ctx.n_time // 3
    wp = np.array([wp_r, 0.0, 0.0])

    # 1) Distance from the waypoint at the one-third node <= 3 m (same quantity and node as the constraint).
    dist = np.linalg.norm(ctx.pos - wp, axis=1)
    checks.append(threshold_check("waypoint_20m_radial_third", dist, wp_tol, kind="max",
                                  tol=1e-3, active=np.array([k]), units="m"))

    # 2) Pass-by: the chaser is behind the target (along-track T < 0) at the waypoint node and
    #    ahead of it (T > 0) at the end, so it passes the target after the waypoint.
    T = ctx.pos[:, 1]
    passed = bool(T[k] <= 1e-3 and T[-1] > 0.0)
    checks.append(make_check("pass_by_target_after_waypoint", passed,
                             value=float(T[-1]), limit=0.0, tol=1e-3, worst_index=int(ctx.n_time - 1),
                             units="m",
                             detail=f"T at waypoint node {k} = {T[k]:.3f} m (need <= 0), T at end = {T[-1]:.3f} m (need > 0)"))

    return checks

```

## Run 7

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario solves to optimal and passes validation, and the final run is marked. The chaser stays under 1 mm/s relative speed at every node in the last 30% and docks with the target at the end. One caveat: between nodes the speed reaches 1.155 mm/s, so the limit holds only at the nodes.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/late_speed_dock/runs/late_speed_dock__params-a53b501c56/coast-check-fixed/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/late_speed_dock-runs-late_speed_dock__params-a53b501c56-coast-d66b4e11b0/dashboard.html`

**Checks, as printed by the runner:**
- `late_relative_speed_limit` (ok): worst 0.999995 mm/s at step 60, against the 1 mm/s limit at nodes 52–74.
- `late_relative_speed_coast` (info, not counted): worst 1.155 mm/s on the coast at 26042 s.
- `scenario_keep_out` (ok): worst 5.01 m at step 59, against the 5 m minimum.
- `docks_at_end_not_early` (ok): 0 nodes docked early.
- `scenario_keep_out_between_nodes` (info): satisfied.

**Decisions I made:**
- **Window:** the last 30% is nodes 52–74 of 75, computed as `ceil(0.7 × 74)`.
- **Speed constraint:** a convex relative-speed limit on RTN velocity at each node in that window, so it is enforced exactly rather than as a soft constraint.
- **Tolerance:** 1 µm/s (`1e-6` m/s) on the node check, for solver round-off. The limit itself is not loosened.
- **Terminal state:** I changed `default_final_state_roe` from the pass-by default `[0, 100, 0, 0, 0, 0]` to `[0, 0, 0, 0, 0, 0]`, the target itself, so the chaser docks. The initial state is unchanged at `[0, -100, 0, 0, 0, 0]`.
- **Between-node speed:** I did not add a between-node speed constraint. Making it hard would require a soft non-convex form, which the skill treats as weaker. The 1.155 mm/s coast peak is reported as informational instead. If you need the speed held continuously, that needs a separate change.

**Run history:** the first attempt (`.../late_speed_dock__params-a53b501c56/1`) solved and passed the speed check, but the runner crashed while printing the summary. The cause was my informational coast check, which reported a coast-sample index that the runner read as a node index. I fixed that check and re-ran. The crashed run folder is still on disk, and the final mark moved to the re-run.

**Files written** (all under `OCP Gen Results/rpod-constraint-integration/scenarios/late_speed_dock/`): the constraint, validation, plotting and plot-config modules, `case_params.json`, `README.md`, `final_run.json`, and `runs/`. Nothing in `code/` or `templates/` was changed. Git was not used, and nothing was committed.
```

`constraint_candidate_template_late_speed_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Relative speed (RTN velocity of the chaser with respect to the target) stays below
max_relative_speed_mps at every node in the last (1 - slow_phase_start_frac) of the trajectory.
The terminal state (default_final_state_roe = 0) is docking with the target.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        v_max = float(p.get("max_relative_speed_mps", 0.001))
        start_frac = float(p.get("slow_phase_start_frac", 0.7))
        # first node at or after start_frac of the trajectory; last node is n_time - 1
        start = int(np.ceil(start_frac * (self.n_time - 1) - 1e-9))
        end = self.n_time - 1
        return [
            {
                "type": "convex",
                "label": "late_relative_speed_limit",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_max],
            },
        ]

```

`validation_late_speed_dock.py`:

```python
"""Validation for late_speed_dock: relative speed at the nodes of the last 30% of the trajectory."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    v_max = float(p.get("max_relative_speed_mps", 0.001))
    tol = float(p.get("speed_check_tol_mps", 1e-6))
    start_frac = float(p.get("slow_phase_start_frac", 0.7))
    start = int(np.ceil(start_frac * (ctx.n_time - 1) - 1e-9))
    window = np.arange(start, ctx.n_time)

    checks = [threshold_check(
        "late_relative_speed_limit", np.linalg.norm(ctx.vel, axis=1), v_max, kind="max", tol=tol,
        active=window, units="m/s",
        detail=f"relative speed at nodes {start}..{ctx.n_time - 1} (last {100 * (1 - start_frac):.0f}% of the trajectory)",
    )]

    # Informational: relative speed sampled along the coasts inside the window (not enforced between nodes).
    # Coast samples are not nodes, so the worst sample is described in the detail text only (no worst_index).
    n_per = (len(ctx.coast_t) - 1) // (ctx.n_time - 1)
    coast_idx = np.arange(start * n_per, len(ctx.coast_t))
    coast_speed = np.linalg.norm(ctx.coast_vel[coast_idx], axis=1)
    k = int(np.argmax(coast_speed))
    worst_t = float(ctx.coast_t[coast_idx[k]])
    worst = float(coast_speed[k])
    passed = worst <= v_max + tol
    checks.append(make_check(
        "late_relative_speed_coast", passed, value=worst, limit=v_max, tol=tol, units="m/s", informational=True,
        detail=f"between-node samples in the window: worst {worst * 1e3:.4f} mm/s at {worst_t:.0f} s "
               "(informational, not enforced between nodes)",
    ))
    return checks

```

## Run 8

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Consecutive burns must never be less than 25 minutes apart, and the trajectory should end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Keep the relative speed under 12 cm per minute and the lateral offset from the along-track approach axis under 0.75 m throughout the last 15 m or so of range, and make sure the trajectory ends with a docking from behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Keeping the chaser inside a 20 degree cone around the cross-track direction above the orbital plane for the last 20% of the trajectory, with that approach beginning at least 40 m above the orbital plane and closing in gradually so contact only happens at the very end, bring the chaser spacecraft to dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Plan a trajectory in which the chaser spacecraft passes the target, with relative speed below 6 millimetres per second during the middle third of the trajectory, total delta-v of no more than 0.7 millimetres per second in the first half, and no thruster firing during the last quarter.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Plan a docking with the target from behind, with the requirement that whenever the chaser is within 8 m of the target, its radial and cross-track offsets stay within 0.75 m of the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Inspect the target with these requirements: about 1.25 orbit spent inside roughly 12 m of it, in one continuous stretch, and a final position 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Finish 100 m ahead of the target. Space every pair of consecutive burns at least 28 minutes apart, no exceptions.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Flight, we need the plan to hold a minimum of 38 minutes between burns so the thruster can cool, and to end up 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Keep the radial offset from the along-track axis to 0.75 m at all times when the chaser is within 15 m of the target, and have the trajectory finish by docking with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Never fire a braking burn, meaning thrust with a component directed away from the target, once within roughly 40 m of it, except for the contact burn at the target itself. Dock from behind, never leaving a 10 degree half-angle cone over the last orbit, and never entering that cone closer than 30 m back.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded
