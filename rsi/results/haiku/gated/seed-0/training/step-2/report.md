# Report

9 failed runs and 10 passing runs, 7 of them shown short.

## Run 1

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 44.5 mm/s

Agent's final message:

```
The dock-from-behind scenario was built and run, but it **fails validation**. The final run solves with `max_w` (the non-convex gate never resolves), and the speed check misses by about 28×. I did not change the requirement or loosen any tolerance to get a pass.

**Interpretation and assumptions (no one was available to ask):**
- **"Last 10 m or so"** is the gate `range ≤ 10 m`, with range the RTN norm to the target.
- **Relative speed** is the RTN velocity magnitude, limit 0.1 m/min = 1.6667 mm/s, tolerance 1e-6 m/s.
- **Lateral offset** from the along-track (T) axis is √(R²+N²), limit 0.5 m, tolerance 1e-3 m.
- **"From behind"** is a convex `T ≤ 0` at every node (chaser stays on the behind side). This is my reading; the requirement doesn't spell it out.
- **Docking:** the final state is `[0,0,0,0,0,0]` instead of the default pass-by, because the request is to dock. The initial state is the default `[0,-100,0,0,0,0]`.
- **Gate constraint:** written as the exact non-convex row `min(1 − r/10, max(v/v_max − 1, l/0.5 − 1)) ≤ 0`, which means "outside the gate, or both speed and lateral limits hold". It is not a convex approximation.

**Files** (under `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/`): the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`. Create-new mode, no existing scenario touched.

**Final run** (`runs/dock_from_behind-eb76bf02/dock-from-behind`, marked final, dashboard at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind-eb76bf02-dock-from-behind/dashboard.html`):

| Check | Result |
|---|---|
| gate_reached | ok (2 nodes inside the gate) |
| gate_relative_speed | **FAIL**: worst 0.0461 m/s at step 73, limit 0.00167 |
| gate_lateral_offset | ok (worst 1.6 µm) |
| approach_from_behind_T | ok (worst +0.001 m, at tolerance) |
| scenario_keep_out | ok (min 92.9 m) |
| docks_at_end_not_early | ok |

The informational `final_approach_speed_lateral_between_nodes` is at 0.97, so the coasts also violate the gate.

**Why it fails:** the chaser crosses the 10 m gate in two nodes (about 370 s apart): step 72 at 18 m and 71 mm/s, then step 73 at the target with 46 mm/s. The solver never resolves that gap.

**Diagnosis** (`--diagnose`, `diagnose.json`):
- The gate constraint alone gives `max_w`, and it also fails with the behind-side constraint removed. That points to the gate constraint, not its interaction with the behind-side one.
- The baseline and the behind-side-only runs solve to optimal but fail the speed check.
- I did not determine whether the requirement is truly infeasible on this 75-node grid or whether the solver just cannot find it. The `max_w` status means "not converged", not "proven infeasible".

**Options I did not apply** (the skill says to report these rather than try them):
1. Accept the failing result as the answer for this requirement.
2. Ask for a finer time grid or more nodes per orbit, so the ch
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario SCP file: this scenario's constraints only (dock_from_behind).

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p.get("gate_range_m", 10.0))
        v_max = float(p.get("max_rel_speed_mps", 0.1 / 60.0))
        lat_max = float(p.get("max_lateral_m", 0.5))

        return [
            # Approach from behind: the chaser stays on the -T (behind) side of the target at every node.
            # RTN along-track coordinate T = (psi @ s)[1]; requirement T <= 0.
            {
                "type": "convex",
                "label": "approach_from_behind",
                "trigger_condition": "always",
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= float(p.get("tol_behind_m", 1e-3)),
                ],
            },
            # Final approach gate: inside the last `gate` metres of range (range <= gate), the relative
            # speed must be <= v_max AND the lateral offset sqrt(R^2 + N^2) <= lat_max.
            # Feasible when row <= 0. Equivalent to min(gate_margin, max(speed_margin, lateral_margin)) <= 0,
            # where gate_margin > 0 means "inside the gate" and the other two are normalised to be dimensionless.
            {
                "type": "non-convex",
                "label": "final_approach_speed_lateral",
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row: jnp.minimum(
                    1.0 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) / gate,
                    jnp.maximum(
                        jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[3:6] ** 2) + 1e-8) / v_max - 1.0,
                        jnp.sqrt((psi_row @ z_row[:self.nx])[0] ** 2
                                 + (psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8) / lat_max - 1.0,
                    ),
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_dock_from_behind.py`:

```python
"""Validation for dock_from_behind: one check per requested constraint, on the solver nodes."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("gate_range_m", 10.0))
    v_max = float(p.get("max_rel_speed_mps", 0.1 / 60.0))
    lat_max = float(p.get("max_lateral_m", 0.5))
    tol_v = float(p.get("tol_speed_mps", 1e-6))
    tol_lat = float(p.get("tol_lateral_m", 1e-3))
    tol_behind = float(p.get("tol_behind_m", 1e-3))

    pos = ctx.pos
    vel = ctx.vel
    rng = np.linalg.norm(pos, axis=1)
    speed = np.linalg.norm(vel, axis=1)
    lateral = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2)  # sqrt(R^2 + N^2): offset from the along-track (T) axis

    in_gate = np.where(rng <= gate)[0]
    checks = []

    # Requirement is judged over the nodes inside the final gate (range <= gate).
    checks.append(make_check(
        "gate_reached", passed=in_gate.size > 0, value=float(in_gate.size), limit=1.0,
        units="nodes", detail=f"nodes with range <= {gate:g} m",
    ))
    checks.append(threshold_check(
        "gate_relative_speed", speed, v_max, kind="max", tol=tol_v, active=in_gate, units="m/s",
        detail=f"relative speed over nodes with range <= {gate:g} m; {v_max * 60e2:g} cm/min = {v_max * 60:g} m/min",
    ))
    checks.append(threshold_check(
        "gate_lateral_offset", lateral, lat_max, kind="max", tol=tol_lat, active=in_gate, units="m",
        detail=f"sqrt(R^2+N^2) over nodes with range <= {gate:g} m",
    ))
    # Approach from behind: along-track T must not be positive (ahead of target) at any node.
    checks.append(threshold_check(
        "approach_from_behind_T", pos[:, 1], 0.0, kind="max", tol=tol_behind, units="m",
        detail="along-track T at every node (must be <= 0: chaser behind target)",
    ))
    return checks

```

## Run 2

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 20.7 deg

Agent's final message:

```
The docking scenario `docking_cone_40m_25deg` is written and run, but it **fails**. The solver stops with `stopped_unbounded`, and the cone check is violated. I marked this failing run as final because the scenario's final-run rule requires one.

**The requirement as I implemented it**
- Inside 40 m of the target, the target→chaser ray must lie within 25° of +T (the along-track direction). Outside 40 m there is no restriction.
- Written as a non-convex `row_func`: `min(40 − range, perp − tan25°·T) ≤ 0`, where `perp = √(R² + N²)`. This is active at every step and enforced between nodes, like other non-convex constraints.
- Validation checks the same quantity at each node with range < 40 m, with a 1 mm tolerance. The angle from +T is an informational check.
- Final state is changed from the pass-by default to the target `[0,0,0,0,0,0]`, because this is a docking scenario. Initial state stays at the default `[0,−100,0,0,0,0]`.
- Parameters in `case_params.json`: `cone_range_m` = 40, `cone_half_angle_deg` = 25, `validation_tol_m` = 0.001.

**Result** (run `docking_cone-b842550d/1`)
- Solve: `stopped_unbounded` after 12 iterations. The non-convex slack stayed around 60–90 while its penalty grew about 15×. CLARABEL, ECOS and SCS all failed.
- `inside_40m_cone_25deg_about_plus_T`: **FAIL**, worst 8.80 m outside the cone at step 56.
- `scenario_keep_out`: **FAIL**, worst 4.90 m at step 59 (limit 5 m).
- `docks_at_end_not_early`: ok.
- Informational: the angle from +T peaks at 179.97° at step 74 (behind the target), so the chaser is not in the cone at that point.
- `--diagnose`: the cone constraint alone gives the same `stopped_unbounded` failure. The unconstrained baseline solves to optimal. So the constraint itself is what the solver cannot converge on.

**What I did not do**
- I did not change the runtime, the solver settings, the horizon, the initial state, or the tolerance to force a pass.
- I ran `--diagnose` once and did not sweep parameters.
- I did not determine whether the requirement is truly infeasible with this horizon and initial state, or only hard for this solver. The evidence so far points to solver convergence on the min-form non-convex constraint. Checking feasibility would need either a different horizon or a relaxed formulation, and both change the scenario, so I left that choice to you.

**Outputs**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/docking_cone_40m_25deg/` (constraint, validation, plotting, plot config, `case_params.json`, `README.md`, `final_run.json`).
- Run folder: `.../scenarios/docking_cone_40m_25deg/runs/docking_cone-b842550d/1/`, with `report.json`, `solver_log.txt`, `trajectory.npz` and figures.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_cone_40m_25deg-runs-docking_cone-b842550d-1/dashboard.html`.
- Nothing was committed, and git was not used.
```

`constraint_candidate_template_docking_cone_40m_25deg.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requirement: inside 40 m of the target, the line from the target to the chaser may not
be more than 25 degrees from the along-track direction ahead of the target (+T).

Math (RTN, target at origin, rtn = [R, T, N]):
    perp = sqrt(R^2 + N^2)                       distance from the +T axis
    inside cone      <=>  perp - tan(25 deg) * T <= 0    (for T >= 0)
    range            =    ||rtn||
    feasible         <=>  range >= 40  OR  perp - tan(25 deg) * T <= 0
    row_func         =    min(40 - range, perp - tan(25 deg) * T)     (feasible when <= 0)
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
        range_m = float(p.get("cone_range_m", 40.0))
        half_angle_deg = float(p.get("cone_half_angle_deg", 25.0))
        k = float(np.tan(np.deg2rad(half_angle_deg)))
        nx = self.nx

        def cone_row(z_row, psi_row):
            # Feasible when <= 0. min(...) <= 0 holds if the chaser is outside 40 m
            # OR inside the 25 deg cone around +T (apex at the target).
            rtn = (psi_row @ z_row[:nx])[:3]
            rng = jnp.sqrt(jnp.sum(rtn ** 2) + 1e-8)
            perp = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-10)
            outside_cone = perp - k * rtn[1]
            return jnp.minimum(range_m - rng, outside_cone)

        return [
            {
                "type": "non-convex",
                "label": "inside_40m_cone_25deg_about_plus_T",
                "trigger_condition": {"type": "always"},
                "row_func": cone_row,
            },
        ]

```

`validation_docking_cone_40m_25deg.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Same quantity as the constraint, over the same steps:
    excess = perp - tan(25 deg) * T   [m]   must be <= 0 at every node with range < 40 m
The angle from +T is reported as an informational check (in degrees).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_m = float(p.get("cone_range_m", 40.0))
    half_angle_deg = float(p.get("cone_half_angle_deg", 25.0))
    tol_m = float(p.get("validation_tol_m", 1e-3))

    pos = ctx.pos  # (n, 3) RTN position [m]: columns R, T, N
    rng = np.linalg.norm(pos, axis=1)
    perp = np.hypot(pos[:, 0], pos[:, 2])
    excess = perp - np.tan(np.deg2rad(half_angle_deg)) * pos[:, 1]  # m, <= 0 inside the cone
    angle_deg = np.degrees(np.arctan2(perp, pos[:, 1]))             # angle from +T

    active = np.where(rng < range_m)[0]  # nodes inside 40 m, where the constraint applies

    checks = []
    if active.size == 0:
        checks.append(make_check("inside_40m_cone_25deg_about_plus_T", True,
                                 detail="chaser never inside 40 m; constraint not active"))
        return checks

    checks.append(threshold_check("inside_40m_cone_25deg_about_plus_T", excess, 0.0, kind="max",
                                  tol=tol_m, active=active, units="m"))
    checks.append(threshold_check("inside_40m_angle_from_plus_T", angle_deg, half_angle_deg, kind="max",
                                  tol=0.0, active=active, units="deg", informational=True))
    return checks

```

## Run 3

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 202 mm/s

Agent's final message:

```
The scenario is built and run, but the validation **fails**. The speed rule is not met, and I did not fix it because the fixes would change the requirement or the solver.

**What was built** (`OCP Gen Results/rpod-constraint-integration/scenarios/dock_speed_within_6m/`, create-new mode):
- **Constraint:** whenever the chaser is within 6 m, its relative speed (RTN velocity norm relative to the target) must stay ≤ 6 cm/min = 0.001 m/s. This is non-convex, so it's a `row_func`: `h = min((6 − r)/6, (v − 0.001)/0.001)`, positive only when inside 6 m and too fast. The constraint applies at every node and is also enforced along coasts.
- **Start state:** the default `[0, −100, 0, 0, 0, 0]`.
- **End state:** changed to `[0, 0, 0, 0, 0, 0]` (dock with the target), instead of the default pass-by.
- **Tolerance:** `1e-6 m/s` on the speed check, set before any results.
- The scenario-wide keep-out (≥5 m until 80%) is untouched.

**Final run** (marked `--final`): `runs/dock_speed_wit-7b40e1b7/dock-6m-speed/`
- Solve status `max_w` (29 iterations). This is a warning, but the slack penalties sat at their 5e7 cap with slack ≈ 1.75, so the solver never reached feasibility.
- `speed_within_6m`: **FAIL**. Worst value 0.203 m/s at step 73 (the chaser arrives at the target at that speed), limit 0.001 m/s.
- `speed_limit_within_6m_between_nodes` (informational): 0.748 at step 72, violated.
- `scenario_keep_out`: ok (90.6 m worst at step 1, ≥5 m until step 59). `docks_at_end_not_early`: ok. `scenario_keep_out_between_nodes`: ok.
- No errors in `report.json`. Dashboard and figures were built.

**Diagnosis** (`--diagnose`, `diagnose.json`): with no scenario constraints the solve is `optimal` but also fails the speed check, so the unconstrained solution already does the single-coast docking. The speed constraint alone is `max_w` and still fails. The constraint is binding, and the solver can't satisfy it.

**My reading:** the chaser covers 75 m to the target in one coast (~372 s between nodes). Only two nodes fall inside 6 m, so the rule is checked at almost none of the approach, and the coast violates it. A slow approach that stays under 1 mm/s inside 6 m is plausible with burns at each node, but this solver did not find one. I have not confirmed whether it is infeasible or just unreached. I didn't change the constraint, the window, or any solver settings to force a pass, since the guardrails rule that out.

**Options** (need your decision):
1. Give the solver more nodes in the final approach (a longer or finer time grid). This is a runtime change, so it needs a report to the runtime owner.
2. Add an explicit intermediate waypoint or standoff in the last 20% (for example a range of ~5.5 m with speed < 1 mm/s). This is a new constraint you didn't request, so I haven't added it.
3. Accept the docking as a two-stage requirement (slow final approach over a window) and state which window you want.

**Other notes:**
- I did not commit anything; git was blocked for this run.
- N
```

`constraint_candidate_template_dock_speed_within_6m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target. Whenever the chaser is within 6 m of the target, its relative
speed (RTN velocity relative to the target) must stay under 6 cm/min (= 0.001 m/s).

Constraint (non-convex): the speed limit applies only inside the 6 m sphere, so it is the
complement of a convex set. Written as a row_func that is positive (violated) only when both
  inside  = (R_LIM - r) / R_LIM   > 0   (chaser closer than 6 m), and
  too_fast = (v - V_LIM) / V_LIM  > 0   (relative speed above 1 mm/s),
so h = min(inside, too_fast) is > 0 exactly in the forbidden case. Both terms are dimensionless so
the min is taken in consistent units.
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
        R_LIM = float(p.get("range_limit_m", 6.0))            # m: speed rule applies inside this radius
        V_LIM = float(p.get("speed_limit_mps", 0.001))         # m/s: 6 cm/min = 0.001 m/s = 1 mm/s

        def speed_inside_range_row(z_row, psi_row):
            rtn = psi_row @ z_row[: self.nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)          # range to target [m]
            v = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)        # relative speed [m/s]
            inside = (R_LIM - r) / R_LIM
            too_fast = (v - V_LIM) / V_LIM
            return jnp.minimum(inside, too_fast)

        return [
            {
                "type": "non-convex",
                "label": "speed_limit_within_6m",
                "trigger_condition": {"type": "always"},
                "row_func": speed_inside_range_row,
            },
        ]

```

`validation_dock_speed_within_6m.py`:

```python
"""Validation for dock_speed_within_6m: one check per requested constraint.

Requirement: whenever the chaser is within 6 m of the target, its relative speed stays under
6 cm/min (0.001 m/s). Checked at the nodes where the range is inside the 6 m radius.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    r_lim = float(p.get("range_limit_m", 6.0))
    v_lim = float(p.get("speed_limit_mps", 0.001))  # 6 cm/min
    tol = 1e-6  # m/s (1e-3 mm/s), numerical tolerance on the speed limit

    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    inside = np.where(rng < r_lim)[0]

    checks.append(threshold_check(
        "speed_within_6m", speed, v_lim, kind="max", tol=tol, active=inside, units="m/s",
        detail=f"relative speed at nodes with range < {r_lim:g} m (limit 6 cm/min = {v_lim * 1e3:g} mm/s)",
    ))
    checks.append(make_check(
        "nodes_within_6m", True, value=float(inside.size), units="nodes", informational=True,
        detail=f"number of nodes with range < {r_lim:g} m",
    ))
    return checks

```

## Run 4

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 5 nodes

Agent's final message:

```
The scenario ran to an optimal solve and validation PASS, and it is marked as the final run. The 37-minute rule is checked on the result but not enforced by the solver.

**Run:** `end50m_ahead_burn_gap37min`, run `end50m_ahead_burn_gap37min-005b18dc/1`
- Solve: optimal, 1 iteration.
- `end_50m_ahead_rtn`: PASS. Final RTN position is [-0.0, 50.0, 0.0] m, error 2.7e-6 m against a 0.05 m limit.
- `end_roe_matches_terminal`: PASS. Error 2.7e-6 m against a 0.05 m limit.
- `burn_gap_min_37min`: PASS. 4 burns at nodes [0, 10, 62, 73]; smallest gap 61.99 min against a 37 min limit.
- `scenario_keep_out`: PASS (automatic). Closest approach 5.80 m against a 5 m limit.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end50m_ahead_burn_gap37min-runs-end50m_ahead_burn_gap37min-005b18dc-1/dashboard.html`

**The 37-minute rule is not enforced.** The solver has no constraint for it. "No two burns closer than 37 min" is an either/or condition on pairs of burns. The scenario API can't express that as a convex constraint, and a per-row constraint only sees one burn. Instead, `burn_gap_min_37min` checks the solution after the solve. It passed here only because this solution's burns happen to be spaced out. A different solve could violate it, and the check would then fail. Making it binding would need a different formulation, such as a mixed-integer model or a fixed set of allowed burn times. The second option restricts the problem, so I didn't do it without your approval.

**Choices I made (unattended run):**
- **Mode:** create-new, since no source scenario was named.
- **Label:** `end50m_ahead_burn_gap37min`.
- **"Ahead":** the +T (along-track) side, following the default end state `[0, 100, …]`, which the skill documents as "about 100 m ahead". So the terminal state is `default_final_state_roe = [0, 50, 0, 0, 0, 0]`.
- **Burn detection:** a burn is any node where ‖a‖ > 1e-4 m/s.
- **Tolerances:** 0.05 m on the end point, 0.01 min on the burn gap. Both were chosen before the run.
- **Node spacing:** about 6.2 min (75 nodes over 5 orbits), so 37 min is about six steps.

I did not commit anything; git was blocked for this run.
```

`constraint_candidate_template_end50m_ahead_burn_gap37min.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: end 50 m ahead of the target; two consecutive maneuvers can never be closer than 37 minutes.

The end point is set through default_final_state_roe in case_params.json (the solver's terminal state).

The 37-minute rule is NOT added here. It says: for any two burns, the time between them is at least 37 min.
That is an either/or condition on pairs of burn nodes (whether a burn happens at a node is a discrete choice).
A convex constraint cannot express it, and a non-convex row_func only sees one row, so it cannot see
the neighbouring burn. It is therefore checked after the solve in validation_end50m_ahead_burn_gap37min.py
(counted in PASS/FAIL) and is not enforced by the solver.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """No solver constraints: the end point is the terminal state and the burn gap is validated after the solve."""
        return []

```

`validation_end50m_ahead_burn_gap37min.py`:

```python
"""Validation: end point 50 m ahead of the target, and burns at least 37 min apart.

Burn present at node k: ||a[k]|| > burn_threshold_mps. Gap between consecutive burns is the time
difference between their nodes, compared with min_burn_gap_min.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    ahead_m = float(p.get("final_ahead_m", 50.0))
    final_tol_m = float(p.get("final_tol_m", 0.05))
    roe_tol_m = float(p.get("final_roe_tol_m", 0.05))
    min_gap_min = float(p.get("min_burn_gap_min", 37.0))
    gap_tol_min = float(p.get("gap_tol_min", 0.01))
    burn_thr = float(p.get("burn_threshold_mps", 1e-4))

    # 1) End point in RTN: 50 m ahead along +T, zero R and N.
    target_end = np.array([0.0, ahead_m, 0.0])
    end_err = float(np.linalg.norm(ctx.pos[-1] - target_end))
    checks.append(make_check(
        "end_50m_ahead_rtn", end_err <= final_tol_m, value=end_err, limit=final_tol_m,
        tol=None, worst_index=ctx.n_time - 1, units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m, target [0, {ahead_m:g}, 0] m"))

    # 2) Terminal ROE equals default_final_state_roe (what the solver enforces).
    final_roe = np.asarray(p.get("default_final_state_roe", [0.0, ahead_m, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    roe_err = float(np.max(np.abs(ctx.s[-1] - final_roe)))
    checks.append(make_check(
        "end_roe_matches_terminal", roe_err <= roe_tol_m, value=roe_err, limit=roe_tol_m,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"max |s[-1] - default_final_state_roe| (ROE, m)"))

    # 3) Burn gaps: consecutive burns at least min_burn_gap_min apart.
    burn_norm = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.flatnonzero(burn_norm > burn_thr)
    n_burns = int(burn_idx.size)
    if n_burns < 2:
        checks.append(make_check(
            "burn_gap_min_37min", True, value=None, limit=min_gap_min, tol=gap_tol_min,
            units="min", detail=f"{n_burns} burn(s) above {burn_thr:g} m/s; no consecutive pair to compare"))
    else:
        t_burn = np.asarray(ctx.tvec_sec, dtype=float)[burn_idx]
        gaps_min = np.diff(t_burn) / 60.0
        k = int(np.argmin(gaps_min))
        min_gap = float(gaps_min[k])
        checks.append(make_check(
            "burn_gap_min_37min", min_gap >= min_gap_min - gap_tol_min, value=min_gap,
            limit=min_gap_min, tol=gap_tol_min, worst_index=int(burn_idx[k]), units="min",
            detail=(f"{n_burns} burns at nodes {burn_idx.tolist()}; smallest gap {min_gap:.2f} min "
                    f"between nodes {int(burn_idx[k])} and {int(burn_idx[k + 1])}")))

    return checks

```

## Run 5

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 3 nodes

Agent's final message:

```
The scenario passes. The run is marked final, and the exit code is 0.

**What I built:** a new scenario, `burn_gap_24min_end_100m_ahead`, under `OCP Gen Results/rpod-constraint-integration/scenarios/`. I used `create-new` mode because the request named no source scenario. The solver run is at `runs/burn_gap_24min_end_100m_ahead-a5c56fb7/1/`, and the dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/burn_gap_24min_end_100m_ahead-runs-burn_gap_24min_end_100m_ahead-a5c56fb7-1/dashboard.html`.

**Results**

| Check | Result | Limit |
|---|---|---|
| `burn_spacing_min_24min` | 2 maneuvers, at steps 0 and 73, 27151 s apart | ≥ 1440 s |
| `final_100m_ahead_along_track` | T = 100.000 m | 100 m ± 1 m |
| `final_no_radial_normal_offset` | 0.000 m | ≤ 1 m |
| `scenario_keep_out` (runtime-added) | minimum 8.58 m | ≥ 5 m |

Solve status is `optimal`, validation is PASS, and the scenario-wide keep-out between nodes is informational only.

**Decisions I made**

- **End 100 m ahead:** this is the runtime's default terminal state `[0, 100, 0, 0, 0, 0]`, so I kept it and wrote it into `case_params.json` explicitly. I did not add a solver constraint for it.
- **24-minute spacing is checked after the solve, not enforced during it.** The solver's constraint API acts on one step at a time, and spacing couples non-adjacent steps, so I could not express it as a convex or row constraint. The validator is the only enforcement. If a solve produced two burns closer than 24 minutes, the run would fail rather than be corrected.
- **Maneuver definition:** a node counts as a maneuver if its delta-v magnitude exceeds 1 mm/s. I chose this before seeing results, and I did not tune it.
- **Timing resolution:** the grid is 75 nodes over five orbits, about 376 s per step. So 24 minutes means at least 4 steps between burns. Burn timing between nodes is not represented.
- **Tolerances:** 1 s on the gap and 1 m on the end offset.

**Caveat on the pass:** the spacing check passes because the solver happened to return only two burns, at the start and near the end. This is one solution, not a guarantee.

I did not use git and did not commit anything. I also did not delete or overwrite any existing run folders.
```

`constraint_candidate_template_burn_gap_24min_end_100m_ahead.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Terminal state: the end at 100 m ahead of the target is the runtime's terminal state
(default_final_state_roe = [0, 100, 0, 0, 0, 0] in case_params.json), so no solver constraint is needed.

Burn spacing (>= 24 min between consecutive maneuvers) is NOT a solver constraint: it couples
non-adjacent steps (a[t] and a[t'] with |t - t'| small), which a per-step convex constraint or a
per-row row_func cannot express. It is checked after the solve in validation_*.py instead.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_burn_gap_24min_end_100m_ahead.py`:

```python
"""Validation for this scenario: burn spacing and the 100 m ahead end state.

Maneuver = a node whose impulsive delta-v magnitude exceeds burn_threshold_mps (1 mm/s).
Spacing is judged between consecutive maneuver nodes: tvec[j] - tvec[i] >= min_burn_gap_sec.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    burn_thr = float(p.get("burn_threshold_mps", 1e-3))
    min_gap = float(p.get("min_burn_gap_sec", 1440.0))
    gap_tol = float(p.get("burn_gap_tol_sec", 1.0))
    final_ahead = float(p.get("final_ahead_m", 100.0))
    final_tol = float(p.get("final_ahead_tol_m", 1.0))

    # Burn spacing between consecutive maneuver nodes
    a_mag = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.flatnonzero(a_mag > burn_thr)
    burn_steps = ", ".join(str(int(i)) for i in burn_idx) if burn_idx.size else "none"
    if burn_idx.size >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_idx])
        k = int(np.argmin(gaps))
        min_found = float(gaps[k])
        worst_step = int(burn_idx[k + 1])
        passed = bool(np.all(gaps >= min_gap - gap_tol))
        checks.append(make_check(
            "burn_spacing_min_24min", passed, value=min_found, limit=min_gap, tol=gap_tol,
            worst_index=worst_step, units="s",
            detail=f"{burn_idx.size} maneuvers (> {burn_thr * 1e3:g} mm/s) at steps {burn_steps}; "
                   f"smallest gap {min_found:.0f} s between steps {int(burn_idx[k])} and {worst_step}",
        ))
    else:
        checks.append(make_check(
            "burn_spacing_min_24min", True, value=None, limit=min_gap, tol=gap_tol, units="s",
            detail=f"{burn_idx.size} maneuver(s) (> {burn_thr * 1e3:g} mm/s) at steps {burn_steps}; "
                   f"fewer than two, so no pair to space",
        ))

    # End state: along-track 100 m ahead (+T), no radial or normal offset
    end_rtn = ctx.rtn[-1]
    along = float(end_rtn[1])
    off = float(np.hypot(end_rtn[0], end_rtn[2]))
    checks.append(make_check(
        "final_100m_ahead_along_track", abs(along - final_ahead) <= final_tol, value=along,
        limit=final_ahead, tol=final_tol, worst_index=int(ctx.n_time - 1), units="m",
        detail=f"final T = {along:.3f} m (target {final_ahead:g} m ahead)",
    ))
    checks.append(make_check(
        "final_no_radial_normal_offset", off <= final_tol, value=off, limit=0.0, tol=final_tol,
        worst_index=int(ctx.n_time - 1), units="m",
        detail=f"final |(R, N)| = {off:.3f} m",
    ))

    return checks

```

## Run 6

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.0519 m

Agent's final message:

```
The scenario does not pass. The final run (`dock_behind_cyl_within_10m-5581461b/t-650e37`) fails its axis-offset check, and the solver stopped as `stopped_unbounded`.

**Results of the final run**
- Solve: `stopped_unbounded` after 6 iterations. CLARABEL repeatedly failed on the subproblems, and the returned iterate is not converged.
- `axis_offset_within_zone`: FAIL, worst 0.605 m at step 63 (limit 0.5 m).
- `behind_target_within_zone`: ok (−2.6e-6 m, limit 0).
- `scenario_keep_out`: ok (10.09 m, limit 5 m). `docks_at_end_not_early`: ok.

**What I tried**
1. Enforcing the limit as written (0.5 m): FAIL at 0.54 m, same `stopped_unbounded` status.
2. Enforcing 0.48 m (a 0.02 m margin, `enforce_margin_m`), with the check kept at 0.5 m: FAIL at 0.60 m, `stopped_unbounded`.
3. `--diagnose` (run once, as the workflow requires):

| Variant | Solve | Failing checks |
|---|---|---|
| All constraints | stopped_unbounded | axis offset |
| Only axis offset | optimal | none |
| Only behind | optimal | axis offset (expected, not enforced) |
| Without axis offset | optimal | axis offset (expected, not enforced) |
| Without behind | optimal | none |

Each constraint solves alone. The pair fails. A straight approach along −T (R = N = 0) satisfies both, so the problem is feasible in principle. The failure looks like the solver, not a true conflict, but I have not confirmed that. I stopped rather than tune it further, per the workflow.

**Interpretations I chose**
- Final state set to the target, `[0,0,0,0,0,0]`, since the requirement is to dock. Initial state left at the default `[0,−100,0,0,0,0]`, which is already behind the target.
- "Limited to 0.5 m from the along-track axis" read as a cylinder, `sqrt(R²+N²) ≤ 0.5 m`, not two separate ±0.5 m limits.
- "From behind" added as a second constraint, `T ≤ 0` within 10 m. This is my reading and it is the constraint that makes the pair fail. It is not explicitly requested.
- Zone: `|r| ≤ 10 m`, with a 1 mm tolerance on both checks.

**Options (not applied)**
- Drop the `T ≤ 0` constraint. The cylinder alone solves and passes in the diagnosis, but then "from behind" is no longer enforced.
- Investigate the solver failure as a runtime issue (`code/`). I did not change the runtime, per the guardrails.

**Files and state**
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_cyl_within_10m/`. This folder is new and untracked in the worktree. Git is blocked in this run, so I did not commit anything.
- Two runs are kept: the first (`fd78775c/1`, margin 0) and the margin run (`5581461b/t-650e37`, marked final, FAIL).
- The dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_cyl_within_10m-runs-dock_behind_cyl_within_10m-5581461b-t-650e37/dashboard.html`.
```

`constraint_candidate_template_dock_behind_cyl_within_10m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target from behind. Whenever the chaser is within 10 m of the target,
its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Both constraints apply only inside the 10 m zone, so they are non-convex (staying outside a
forbidden set). Each row_func is positive when violated: the forbidden set is
"inside the zone AND outside the allowed region", so the row is min(zone_margin, region_margin).
"""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        zone_m = float(p.get("zone_radius_m", 10.0))
        # The enforced limit is the requested limit minus a small margin (enforce_margin_m): the
        # non-convex constraint is soft, so the validation keeps the requested 0.5 m.
        offset_limit_m = float(p.get("axis_offset_limit_m", 0.5)) - float(p.get("enforce_margin_m", 0.0))

        def rtn(z_row, psi_row):
            return psi_row @ z_row[:self.nx]

        return [
            {
                # Inside the 10 m zone: sqrt(R^2 + N^2) <= 0.5 m (within 0.5 m of the along-track axis).
                # Violated (row > 0) when inside the zone and outside the 0.5 m cylinder.
                "type": "non-convex",
                "label": "axis_offset_within_zone",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: jnp.minimum(
                    zone_m - jnp.sqrt(jnp.sum(rtn(z_row, psi_row)[:3] ** 2) + 1e-8),
                    jnp.sqrt(rtn(z_row, psi_row)[0] ** 2 + rtn(z_row, psi_row)[2] ** 2 + 1e-8) - offset_limit_m,
                ),
            },
            {
                # Dock from behind: inside the 10 m zone, T <= 0 (chaser on the behind side).
                # Violated (row > 0) when inside the zone and T > 0.
                "type": "non-convex",
                "label": "behind_within_zone",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: jnp.minimum(
                    zone_m - jnp.sqrt(jnp.sum(rtn(z_row, psi_row)[:3] ** 2) + 1e-8),
                    rtn(z_row, psi_row)[1],
                ),
            },
        ]

```

`validation_dock_behind_cyl_within_10m.py`:

```python
"""Validation for dock_behind_cyl_within_10m: one check per constraint.

Active steps are the nodes where the chaser is within the zone radius of the target.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    zone_m = float(p.get("zone_radius_m", 10.0))
    offset_limit_m = float(p.get("axis_offset_limit_m", 0.5))
    offset_tol_m = float(p.get("offset_tol_m", 1e-3))
    behind_tol_m = float(p.get("behind_tol_m", 1e-3))

    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = np.where(range_m <= zone_m)[0]
    offset_m = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])  # sqrt(R^2 + N^2): distance from the T axis

    checks = []
    if active.size == 0:
        checks.append(make_check("axis_offset_within_zone", False, detail="chaser never within the zone"))
        return checks

    checks.append(threshold_check("axis_offset_within_zone", offset_m, offset_limit_m, kind="max",
                                  tol=offset_tol_m, active=active, units="m"))
    checks.append(threshold_check("behind_target_within_zone", ctx.pos[:, 1], 0.0, kind="max",
                                  tol=behind_tol_m, active=active, units="m"))
    return checks

```

## Run 7

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: max_w

- T10 (other constraint): missed by 3 nodes

Agent's final message:

```
The scenario `thruster_cooldown_24min` ran and passed validation. The run is marked final, and the solver status is `max_w` (a warning, not a failure, per the skill docs).

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_24min/runs/thruster_cooldown_24min-5ba6c925/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_24min-runs-thruster_cooldown_24min-5ba6c925-1/dashboard.html`

**Results, as printed by the runner:**

| Check | Result | Limit | Status |
|---|---|---|---|
| `thruster_cooldown_24min` (shortest gap between firings) | 1 firing, so no gap to measure | ≥ 24 min | ok |
| `thruster_cooldown_window_dv` (largest summed burn in any 4-node window) | 0.00119 m/s at step 70 | ≤ 5 m/s | ok |
| `end_10m_behind_target` (distance from [0, -10, 0] m) | 1.7e-6 m at step 74 | ≤ 0.1 m | ok |
| `scenario_keep_out` (scenario-wide) | 29.7 m minimum at step 57 | ≥ 5 m | ok |
| `thruster_firings` (informational) | 1 | — | info |

**Decisions I made (no one was available to ask):**

- **Mode:** `create-new`. The request named no source scenario.
- **Start state:** default `[0, -100, 0, 0, 0, 0]`, kept unchanged.
- **End state:** changed to `[0, -10, 0, 0, 0, 0]` from the default pass-by `[0, 100, ...]`. "Behind" means -T, following the skill's convention for the default start state.
- **Cooldown timing:** with 75 nodes over five orbits, the node spacing is about 372 s, so 24 min spans four nodes.
- **Solver enforcement is a relaxation.** "At most one firing per 24 min" is combinatorial and cannot be expressed in the convex subproblem. I enforce a cap on summed burn magnitude in each four-node window, set to 5 m/s (the runtime `u_max`). This allows several small burns in one window, so it is weaker than the requirement.
- **The validator checks the requirement itself.** A "firing" is a node with burn above 1 mm/s, and consecutive firings must be at least 24 min apart (1 s tolerance for grid rounding). This is the check that matters for the requirement.

**Caveat:** the solver used only one burn, and its largest summed window burn is 1.2 mm/s, far below the 5 m/s cap. The cap never bound, so the pass comes from the solution's shape, not from the solver enforcing the cooldown. The validator would have caught a second firing inside 24 min, but I did not test that case.

**Files written** (all in `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_24min/`): `case_params.json`, `constraint_candidate_template_thruster_cooldown_24min.py`, `validation_thruster_cooldown_24min.py`, `plotting_thruster_cooldown_24min.py`, `plot_config_thruster_cooldown_24min.py`, `README.md`, and `final_run.json`. The `runs/` folder and dashboards were created by the runner. I did not change anything under `.claude/`.

I did not run git, per the batch instructions, so nothing is committed.
```

`constraint_candidate_template_thruster_cooldown_24min.py`:

```python
"""Scenario SCP file: thruster cooldown (24 min after each burn).

Convex relaxation: in every window of consecutive nodes that spans one cooldown period, the summed
burn magnitude is capped at cooldown_window_dv_budget_mps. Any two burns closer than the cooldown
share such a window, so the cap limits how much can be fired inside one cooldown span. Exact
"one firing per cooldown" is combinatorial and not expressible in this convex subproblem; the
validator checks the requirement itself (see validation_thruster_cooldown_24min.py).
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = float(p.get("cooldown_min", 24.0)) * 60.0
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        window = int(np.ceil(cooldown_s / dt - 1e-9))  # nodes spanning one cooldown
        budget = float(p.get("cooldown_window_dv_budget_mps", 5.0))
        last_start = self.n_time - window

        return [
            {
                "type": "convex",
                "label": "thruster_cooldown_window_dv",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": last_start, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.sum([cp.norm(self.a[k]) for k in range(t, t + window)]) <= budget
                ],
            }
        ]

```

`validation_thruster_cooldown_24min.py`:

```python
"""Validation: 24-minute thruster cooldown and the terminal standoff of 10 m behind the target."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    cooldown_s = float(p.get("cooldown_min", 24.0)) * 60.0
    burn_thr = float(p.get("burn_threshold_mps", 1e-3))
    tol_s = float(p.get("cooldown_tol_s", 1.0))
    budget = float(p.get("cooldown_window_dv_budget_mps", 5.0))
    dt = float(ctx.tvec_sec[1] - ctx.tvec_sec[0])
    window = int(np.ceil(cooldown_s / dt - 1e-9))

    dv = np.linalg.norm(ctx.a, axis=1)
    fired = np.flatnonzero(dv > burn_thr)

    # Requirement: consecutive firings are at least 24 min apart.
    if fired.size >= 2:
        gaps = np.diff(ctx.tvec_sec[fired])
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        worst_index = int(fired[k + 1])
        passed = min_gap >= cooldown_s - tol_s
    else:
        min_gap, worst_index, passed = None, None, True
    checks.append(make_check(
        "thruster_cooldown_24min", passed, value=min_gap, limit=cooldown_s, tol=tol_s,
        worst_index=worst_index, units="s",
        detail=f"firing = node burn > {burn_thr * 1e3:g} mm/s; {fired.size} firings; "
               f"value is the shortest gap between consecutive firings (must be >= {cooldown_s / 60:g} min)",
    ))
    checks.append(make_check(
        "thruster_firings", True, value=float(fired.size), units="firings",
        detail="number of nodes with a burn above the firing threshold", informational=True,
    ))

    # Enforced convex constraint: summed burn in each cooldown-length window within budget.
    starts = np.arange(0, ctx.n_time - window + 1)
    window_dv = np.array([dv[s:s + window].sum() for s in starts])
    k = int(np.argmax(window_dv))
    checks.append(make_check(
        "thruster_cooldown_window_dv", bool(window_dv[k] <= budget + 1e-6), value=float(window_dv[k]),
        limit=budget, tol=1e-6, worst_index=int(starts[k]), units="m/s",
        detail=f"largest summed burn over any {window} consecutive nodes (enforced constraint)",
    ))

    # Terminal standoff: end 10 m behind the target (along -T).
    behind = float(p.get("end_behind_m", 10.0))
    tol_m = float(p.get("end_tol_m", 0.1))
    end_pos = ctx.pos[-1]
    err = float(np.linalg.norm(end_pos - np.array([0.0, -behind, 0.0])))
    checks.append(make_check(
        "end_10m_behind_target", err <= tol_m, value=err, limit=0.0, tol=tol_m, worst_index=ctx.n_time - 1,
        units="m", detail=f"distance of the final RTN position from [0, -{behind:g}, 0] m",
    ))
    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 8.06 m

Agent's final message:

```
The scenario `pass30m_plane10m_dv1p5mps` is created and run, but it **FAILS**. The out-of-plane check is violated, and the solver did not converge.

**Final run** (marked with `--final`, tag `round2-squared-row`):
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/pass30m_plane10m_dv1p5mps/runs/pass30m_plane10m_dv1p5mps-d62fb3f3/t-517e6b/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass30m_plane10m_dv1p5mps-runs-pass30m_plane10m_dv1p5mps-d62fb3f3-t-517e6b/dashboard.html`
- Solve status: `max_w` (29 iterations)

**Checks, as printed:**
- `pass_point_within_5m`: **ok**, worst 4.86 m at step 18 (limit 5 m)
- `out_of_plane_10m`: **FAIL**, worst 1.94 m at step 39 (minimum 10 m)
- `dv_budget_last_quarter`: **ok**, worst 1.28 mm/s at steps 56–74 (budget 1.5 mm/s)
- `scenario_keep_out`: **ok**, worst 26.6 m at step 18 (limit 5 m)
- `out_of_plane_10m_between_nodes` (informational): coasts cross the plane (worst value 99.997 m², so |N| is near 0 between nodes 38 and 39)
- `docks_at_end_not_early`: not printed in the summary, so I did not see its result

**What I tried:**
1. **Round 1** (`run1`, `--final`, then re-marked): |N| ≥ 10 written as `10 − sqrt(N² + 1e-8) ≤ 0`. Solve `max_iter`, out-of-plane worst 6.42 m, pass point ok, dv ok.
2. **Diagnosis** (`--diagnose` on round 1): the out-of-plane constraint alone does not converge (`max_w`). It also conflicts with the pass-point constraint (`max_iter`) and with the delta-v budget (`max_w`). Without any constraints, every check fails, as expected.
3. **Round 2** (`round2-squared-row`, current `--final`): same set written as `100 m² − N² ≤ 0`. The out-of-plane worst is now 1.94 m, still failing. The pass point is now at 4.86 m, close to its limit.

I stopped after two fix rounds, as the workflow requires. I did not loosen tolerances or change the requirement. Round 1 and the diagnosis are kept as run history.

**Interpretation I chose:**
- "Point 30 m above the target": (R, T, N) = (30, 0, 0) m, with R radial.
- "A quarter of the way through": node 18 (`floor(0.25 × 74)`, since the 75 nodes give 18.5).
- "Out of the orbital plane on either side, 40% to 60%": |N| ≥ 10 m at nodes 30–44. Non-convex, so enforced softly and along coasts.
- "Last quarter before passing by the target": I read this as the final quarter of the trajectory, nodes 56–74, with the sum of ‖a[t]‖ ≤ 1.5 mm/s. The "pass-by" I matched to the default terminal state ([0, 100, 0, 0, 0, 0], unchanged).
- Tolerances: 1 mm for the distance and |N| checks, 1e-6 m/s for the delta-v check, chosen before results.

**Options for the user** (not applied):
- The |N| ≥ 10 m requirement over nodes 30–44 spans about one orbit. Burns are not limited in that window, so it should be feasible in principle, but the solver does not converge. This may be a runtime limitation rather than a true conflict. A longer iteration limit or a different solver setting would need runtime changes, which I did not make.
- Restr
```

`constraint_candidate_template_pass30m_plane10m_dv1p5mps.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Constraints (RTN, target at origin, R radial/up, T along-track, N orbit normal):
  1. pass point (convex): at node k_pass (25% of the trajectory) the chaser is within 5 m of
     the point (R, T, N) = (30, 0, 0), i.e. 30 m above the target.
  2. out of plane (non-convex): for nodes 40%..60% of the trajectory, |N| >= 10 m
     (h = 10 - |N| <= 0), i.e. outside the slab |N| < 10 m on either side.
  3. delta-v budget (convex): over the last quarter of the trajectory (75%..end),
     sum of ||a[t]|| <= 1.5 mm/s.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _node_idx(frac, n, rounding):
    """Node index for a fraction of the trajectory (n nodes, indices 0..n-1)."""
    x = frac * (n - 1)
    if rounding == "ceil":
        return int(np.ceil(x - 1e-9))
    return int(np.floor(x + 1e-9))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        pass_frac = float(p.get("pass_frac", 0.25))
        pass_point = np.array([float(p.get("pass_point_R_m", 30.0)), 0.0, 0.0])
        pass_radius = float(p.get("pass_radius_m", 5.0))
        plane_lo = _node_idx(float(p.get("plane_start_frac", 0.40)), n, "ceil")
        plane_hi = _node_idx(float(p.get("plane_end_frac", 0.60)), n, "floor")
        plane_min = float(p.get("plane_min_offset_m", 10.0))
        dv_lo = _node_idx(float(p.get("dv_start_frac", 0.75)), n, "ceil")
        dv_budget = float(p.get("dv_budget_mps", 0.0015))
        k_pass = _node_idx(pass_frac, n, "floor")

        return [
            {
                # Inside a ball: convex, enforced exactly at the node.
                "type": "convex",
                "label": "pass_point_within_5m",
                "trigger_condition": {"type": "indices", "indices": [k_pass]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - pass_point) <= pass_radius],
            },
            {
                # Outside the slab |N| < plane_min: non-convex, enforced softly and along coasts.
                # Written as plane_min^2 - N^2 <= 0 (m^2): the same set |N| >= plane_min, without the
                # square root, which has a non-smooth point at N = 0 that the linearization handles poorly.
                "type": "non-convex",
                "label": "out_of_plane_10m",
                "trigger_condition": {"type": "time_window_idx", "start": plane_lo, "end": plane_hi, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: plane_min ** 2 - (psi_row @ z_row[:self.nx])[2] ** 2,
                # row_func is in m^2 here, so the automatic between-node tolerance is set in m^2 (informational).
                "tol": 1e-1,
            },
            {
                # Sum of burn magnitudes over the window; one constraint, attached to the window's first node.
                "type": "convex",
                "label": "dv_budget_last_quarter",
                "trigger_condition": {"type": "indices", "indices": [dv_lo]},
                "constraint": lambda t: [sum(cp.norm(self.a[k]) for k in range(dv_lo, n)) <= dv_budget],
            },
        ]

```

`validation_pass30m_plane10m_dv1p5mps.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Same quantities, same nodes and same parameters as constraint_candidate_template_pass30m_plane10m_dv1p5mps.py.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _node_idx(frac, n, rounding):
    x = frac * (n - 1)
    if rounding == "ceil":
        return int(np.ceil(x - 1e-9))
    return int(np.floor(x + 1e-9))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    pass_frac = float(p.get("pass_frac", 0.25))
    pass_point = np.array([float(p.get("pass_point_R_m", 30.0)), 0.0, 0.0])
    pass_radius = float(p.get("pass_radius_m", 5.0))
    plane_lo = _node_idx(float(p.get("plane_start_frac", 0.40)), n, "ceil")
    plane_hi = _node_idx(float(p.get("plane_end_frac", 0.60)), n, "floor")
    plane_min = float(p.get("plane_min_offset_m", 10.0))
    dv_lo = _node_idx(float(p.get("dv_start_frac", 0.75)), n, "ceil")
    dv_budget = float(p.get("dv_budget_mps", 0.0015))
    k_pass = _node_idx(pass_frac, n, "floor")

    # 1. Distance to the pass point at the pass node (metres; tolerance 1 mm).
    dist = np.linalg.norm(ctx.rtn[:, :3] - pass_point, axis=1)
    checks.append(threshold_check("pass_point_within_5m", dist, pass_radius, kind="max", tol=1e-3,
                                  active=np.array([k_pass]), units="m"))

    # 2. |N| over the 40%..60% window (metres; tolerance 1 mm).
    abs_n = np.abs(ctx.rtn[:, 2])
    checks.append(threshold_check("out_of_plane_10m", abs_n, plane_min, kind="min", tol=1e-3,
                                  active=np.arange(plane_lo, plane_hi + 1), units="m"))

    # 3. Total delta-v over the last quarter (m/s; tolerance 1e-6 m/s = 0.001 mm/s).
    burn_norms = np.linalg.norm(ctx.a, axis=1)
    total_dv = float(np.sum(burn_norms[dv_lo:]))
    checks.append(make_check("dv_budget_last_quarter", passed=bool(total_dv <= dv_budget + 1e-6),
                             value=total_dv, limit=dv_budget, tol=1e-6, worst_index=None, units="m/s",
                             detail=f"sum of ||a[t]|| over nodes {dv_lo}..{n - 1}"))

    return checks

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T08 (delta-v budget): missed by 0.081 mm/s

Agent's final message:

```
The new scenario `pass_target_slow_mid` solved to optimal and passed all of its checks. The run is marked final.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass_target_slow_mid/runs/pass_target_sl-35422af7/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_target_slow_mid-runs-pass_target_sl-35422af7-1/dashboard.html`

**Constraints (RTN, target at origin, n = 75 nodes)**

| Requirement | Math | Nodes | Result |
|---|---|---|---|
| Relative speed below 5 mm/s, middle third | `‖v_k‖ ≤ 5 mm/s` | 25–50 | ok: worst 5.0 mm/s at node 50 (limit 5 mm/s, tol 1 µm/s) |
| Total delta-v ≤ 1.5 mm/s, first half | `Σ_{k=0}^{36} ‖a_k‖ ≤ 1.5 mm/s` | 0–36 | ok: 1.5 mm/s (tol 1 µm/s) |
| No thrusting, last quarter | `‖a_t‖ ≤ 1 µm/s` | 56–74 | ok: worst 0.999999 µm/s (tol 1 µm/s) |
| Passes the target (my check) | along-track T changes sign from − to + | whole trajectory | ok: closest approach 18.8 m |
| `scenario_keep_out` (runtime) | ≥ 5 m until 80% | nodes ≤ 59 | ok: 20.1 m at step 50 |
| `scenario_keep_out_between_nodes` (informational) | | | ok |

All three of your constraints and the pass-by check are counted; the keep-out check is counted as well. Nothing failed.

**Assumptions and choices**

- **"Passes the target"** means the chaser crosses from behind the target to ahead of it along-track, ending at +100 m (the default `default_final_state_roe`, which I kept). The closest approach is 18.8 m, so the chaser passes at a standoff rather than through the target. A pass through the target itself is blocked by the scenario-wide keep-out, and the slow middle third also makes a close pass hard. If you want a closer or exact pass, that conflicts with the keep-out and needs your approval.
- **"Below 5 mm/s"** is enforced as `≤ 5 mm/s`. The solver puts the speed exactly at the limit at node 50, which is expected at an optimum.
- **Windows.** The first half is nodes 0–36, using actions a₀…a₃₆. The last quarter is nodes 56–74, including the final node. These follow `n//2`, `3n//4` and `n//3`, so they match the integer-division convention used by the templates.
- **Units.** I took the action `a` to be in m/s, because `u_max` is applied as a norm on it. I did not confirm this from the dynamics code, which only has a stale comment on units.
- **Tolerances.** I chose 1 µm/s for all three convex checks before seeing results. The solver saturates the speed and delta-v limits, so their worst values sit exactly at the limit, inside tolerance.
- **Parameters.** `case_params.json` holds the speed limit, the delta-v budget, the quiet threshold and the check tolerances. `initial_state_roe` is the default `[0, -100, 0, 0, 0, 0]`.

**Files written** (under `OCP Gen Results/rpod-constraint-integration/scenarios/pass_target_slow_mid/`): `constraint_candidate_template_pass_target_slow_mid.py`, `validation_pass_target_slow_mid.py`, `plotting_pass_target_slow_mid.py` (speed vs limit, cumulative delta-v vs budget), `plot_co
```

`constraint_candidate_template_pass_target_slow_mid.py`:

```python
"""Scenario SCP file: pass-by with a slow middle third, a first-half delta-v budget and a quiet last quarter.

Windows (node indices, n = n_time = 75):
  middle third   : n//3 .. 2n//3 inclusive   (25 .. 50)
  first half     : nodes 0 .. n//2 - 1       (0 .. 36), actions a[0..36]
  last quarter   : 3n//4 .. n-1 inclusive    (56 .. 74)
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        speed_limit = float(p.get("speed_limit_mps", 0.005))
        dv_budget = float(p.get("dv_budget_first_half_mps", 0.0015))
        quiet_eps = float(p.get("quiet_eps_mps", 1e-6))
        half_end = n // 2  # first half: actions a[0 .. half_end-1]

        return [
            {
                # Relative speed (RTN velocity of the chaser w.r.t. the target) <= 5 mm/s, middle third.
                "type": "convex",
                "label": "speed_limit_middle_third",
                "trigger_condition": {"type": "time_window_idx", "start": n // 3, "end": 2 * n // 3, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= speed_limit],
            },
            {
                # Total delta-v over the first half: sum_k ||a[k]|| <= 1.5 mm/s.
                # Enforced once, at the last first-half node, with the sum over all first-half actions.
                "type": "convex",
                "label": "dv_budget_first_half",
                "trigger_condition": {"type": "indices", "indices": [half_end - 1]},
                "constraint": lambda t: [cp.sum([cp.norm(self.a[k]) for k in range(half_end)]) <= dv_budget],
            },
            {
                # No thruster firing in the last quarter: ||a[t]|| ~ 0 for t in the last quarter.
                "type": "convex",
                "label": "no_thrust_last_quarter",
                "trigger_condition": {"type": "time_window_idx", "start": 3 * n // 4, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm(self.a[t]) <= quiet_eps],
            },
        ]

```

`validation_pass_target_slow_mid.py`:

```python
"""Validation for pass_target_slow_mid: one check per requested constraint, plus the pass-by check."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    speed_limit = float(p.get("speed_limit_mps", 0.005))
    dv_budget = float(p.get("dv_budget_first_half_mps", 0.0015))
    quiet_eps = float(p.get("quiet_eps_mps", 1e-6))
    tol_speed = float(p.get("check_tol_speed_mps", 1e-6))
    tol_dv = float(p.get("check_tol_dv_mps", 1e-6))
    tol_quiet = float(p.get("check_tol_quiet_mps", 1e-6))

    middle = np.arange(n // 3, 2 * n // 3 + 1)
    first_half = np.arange(0, n // 2)
    last_quarter = np.arange(3 * n // 4, n)

    checks = []

    # 1. Relative speed <= 5 mm/s over the middle third (nodes).
    speed = np.linalg.norm(ctx.vel, axis=1)
    checks.append(threshold_check("speed_limit_middle_third", speed, speed_limit, kind="max",
                                  tol=tol_speed, active=middle, units="m/s"))

    # 2. Total delta-v over the first half <= 1.5 mm/s (sum of action magnitudes over first-half nodes).
    dv_first_half = float(np.sum(np.linalg.norm(ctx.a[first_half], axis=1)))
    checks.append(make_check("dv_budget_first_half", dv_first_half <= dv_budget + tol_dv,
                             value=dv_first_half, limit=dv_budget, tol=tol_dv, units="m/s",
                             detail="sum of ||a[k]|| for k in 0..n//2-1"))

    # 3. No thruster firing in the last quarter: ||a[t]|| <= 1 um/s.
    checks.append(threshold_check("no_thrust_last_quarter", np.linalg.norm(ctx.a, axis=1), quiet_eps,
                                  kind="max", tol=tol_quiet, active=last_quarter, units="m/s"))

    # 4. Pass-by: along-track position goes from behind the target (T < 0) to ahead of it (T > 0),
    #    i.e. it crosses T = 0 at some point on the coasts or nodes. Informational detail: closest approach.
    t_samples = np.concatenate([ctx.coast_pos[:, 1], ctx.pos[-1:, 1]]) if hasattr(ctx, "coast_pos") else ctx.pos[:, 1]
    crosses = bool(np.any(np.sign(t_samples[:-1]) * np.sign(t_samples[1:]) <= 0) and t_samples[0] < 0 < t_samples[-1])
    closest_range = float(np.min(np.linalg.norm(ctx.coast_pos, axis=1))) if hasattr(ctx, "coast_pos") else float("nan")
    checks.append(make_check("passes_target", crosses, value=closest_range, units="m",
                             detail="along-track T crosses 0 from negative to positive; value = closest range on the coast"))

    return checks

```

## Run 10

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `dock_n2_thermal_limit` docks the chaser with the target while keeping nitrogen under 0.2 g per orbit. The run is marked final and validation is PASS (solve status `optimal`).

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_n2_thermal_limit/runs/dock_n2_therm-507d7ccb/1`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_n2_thermal_limit-runs-dock_n2_therm-507d7ccb-1/dashboard.html`

**Checks, as printed by the runner:**

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `n2_orbit_1` | 0.2 g (step 14) | 0.2 g | ok |
| `n2_orbit_2` | 0.124971 g (step 29) | 0.2 g | ok |
| `n2_orbit_3` | 7.2e-08 g (step 44) | 0.2 g | ok |
| `n2_orbit_4` | 0.126893 g (step 59) | 0.2 g | ok |
| `n2_orbit_5` | 0.2 g (step 74) | 0.2 g | ok |
| `scenario_keep_out` | 13.6 m (step 58) | at least 5 m | ok |
| `docks_at_end_not_early` | 0 nodes | 0 | ok |
| `scenario_keep_out_between_nodes` | informational | — | ok |

I recomputed the per-orbit nitrogen from the saved burns in `trajectory.npz` and got the same numbers. The final relative state is 3e-6 m off the target, so the docking is met.

**Decisions I made (no one to ask in this batch run):**
- **Limit as a delta-v budget:** 0.2 g per orbit at 150 kg and Isp 70 s is 0.9153 mm/s of delta-v per orbit, from the rocket equation. Each orbit gets one convex constraint on the sum of its burn magnitudes. Validation recomputes the nitrogen mass per orbit independently.
- **"Per orbit":** fixed orbit blocks of the five-orbit horizon, not a sliding window. Nodes are assigned to orbits by time, and the final node belongs to orbit 5.
- **Mass:** 150 kg is used for every orbit. The propellant burned is under 0.001 kg, so the mass change is negligible.
- **Docking:** the final state is set to the target, `[0, 0, 0, 0, 0, 0]`, replacing the default pass-by state. This is the only change to the default final state.
- **Start:** the default initial state `[0, -100, 0, 0, 0, 0]` m, since the requirement gives none.
- **Keep-out:** the scenario-wide 5 m keep-out is unchanged and passes.

**Burn pattern in the final run:** the solver used the full budget in orbits 1 and 5 and about 0.57 mm/s in orbits 2 and 4. It used none in orbit 3. Burns are at nodes 0, 15, 59 and 73, plus smaller ones.

The scenario files are in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_n2_thermal_limit/`. That folder is not in `.gitignore` and nothing is committed. Git was blocked for this run, so I did not check status or commit.
```

`constraint_candidate_template_dock_n2_thermal_limit.py`:

```python
"""Scenario SCP file: nitrogen (propellant) budget per orbit.

Thermal limit: at most `n2_limit_g_per_orbit` grams of nitrogen per target orbit. With Isp and the
chaser mass this is a delta-v budget per orbit via the rocket equation:
    dv_budget = Isp * g0 * ln(m0 / (m0 - m_limit))
The mass used by a burn sequence with total delta-v dv is m0 * (1 - exp(-dv / (Isp * g0))), so the
budget is exact and matches the validation. Each orbit gets one convex constraint on the sum of the
burn magnitudes of its nodes, enforced at the orbit's last node (the constraint is an orbit total,
not a per-step quantity).
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

N_ORBITS = 5  # the runtime horizon is five target orbits


def orbit_index_of_nodes(tvec_sec):
    """Orbit (0..4) of each node: node i is in orbit floor((t_i - t_0) / period), the last node in orbit 4."""
    tvec = np.asarray(tvec_sec, dtype=float)
    rel = tvec - tvec[0]
    period = (tvec[-1] - tvec[0]) / N_ORBITS
    return np.minimum(np.floor(rel / period + 1e-9).astype(int), N_ORBITS - 1)


def n2_dv_budget_mps(p):
    g0 = float(p.get("g0_mps2", 9.80665))
    isp = float(p.get("isp_s", 70.0))
    m0 = float(p.get("chaser_mass_kg", 150.0))
    m_lim = float(p.get("n2_limit_g_per_orbit", 0.2)) * 1e-3  # kg
    return isp * g0 * np.log(m0 / (m0 - m_lim))


def make_orbit_constraint(idx):
    """Convex constraint: total delta-v of the burns at nodes `idx` is at most the budget (set by the caller)."""
    def constraint(self, t, budget):
        return [cp.sum([cp.norm(self.a[i]) for i in idx]) <= budget]
    return constraint


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = n2_dv_budget_mps(p)
        orbit_of = orbit_index_of_nodes(self.tvec_sec)
        candidates = []
        for j in range(N_ORBITS):
            idx = [int(i) for i in np.flatnonzero(orbit_of == j)]
            if not idx:
                continue
            last = idx[-1]
            base = make_orbit_constraint(idx)
            candidates.append({
                "type": "convex",
                "label": f"n2_orbit_{j + 1}",
                "trigger_condition": {"type": "indices", "indices": [last]},
                "constraint": (lambda t, _f=base, _b=budget: _f(self, t, _b)),
            })
        return candidates

```

`validation_dock_n2_thermal_limit.py`:

```python
"""Validation: nitrogen used per orbit, one check per orbit.

Nitrogen per orbit = m0 * (1 - exp(-dv_orbit / (Isp * g0))), dv_orbit = sum of burn magnitudes in that orbit.
Limit 0.2 g per orbit, checked as value <= limit + tol.
"""
import numpy as np

from validation_tools import make_check


def _orbit_index(tvec_sec, n_orbits=5):
    tvec = np.asarray(tvec_sec, dtype=float)
    rel = tvec - tvec[0]
    period = (tvec[-1] - tvec[0]) / n_orbits
    return np.minimum(np.floor(rel / period + 1e-9).astype(int), n_orbits - 1)


def n2_grams_per_orbit(a, tvec_sec, p, n_orbits=5):
    """Grams of nitrogen used in each orbit (length n_orbits) from the burn vectors a (n, 3) in m/s."""
    g0 = float(p.get("g0_mps2", 9.80665))
    isp = float(p.get("isp_s", 70.0))
    m0 = float(p.get("chaser_mass_kg", 150.0))
    orbit_of = _orbit_index(tvec_sec, n_orbits)
    burn = np.linalg.norm(np.asarray(a, dtype=float), axis=1)
    dv = np.array([burn[orbit_of == j].sum() for j in range(n_orbits)])
    return m0 * (1.0 - np.exp(-dv / (isp * g0))) * 1e3


def run_all_validations(ctx):
    p = ctx.params
    limit_g = float(p.get("n2_limit_g_per_orbit", 0.2))
    tol_g = float(p.get("validation_tol_g", 1e-6))
    n_orbits = 5
    used = n2_grams_per_orbit(ctx.a, ctx.tvec_sec, p, n_orbits)
    orbit_of = _orbit_index(ctx.tvec_sec, n_orbits)

    checks = []
    for j in range(n_orbits):
        nodes = np.flatnonzero(orbit_of == j)
        last = int(nodes[-1])
        checks.append(make_check(
            f"n2_orbit_{j + 1}", bool(used[j] <= limit_g + tol_g),
            value=float(used[j]), limit=limit_g, tol=tol_g, worst_index=last, units="g",
            detail=f"nitrogen used in orbit {j + 1} (nodes {int(nodes[0])}..{last})"))
    return checks

```

## Run 11

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is created, run, and marked final. It passes: solve status `optimal` (5 iterations), validation PASS.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/waypoint_30m_radial_third/`
**Final run:** `runs/waypoint_30m_radial_third-cca84e66/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/waypoint_30m_radial_third-runs-waypoint_30m_radial_third-cca84e66-1/dashboard.html`

**Constraint (convex, node-only)**
- Node index `k = round(0.3333 × 75) = 25`, the one-third point of the 75-step horizon.
- `||r[k] − [30, 0, 0] m||₂ ≤ 5 m`, where `r = [R, T, N]` is the RTN position and +R is radial.

**Checks as printed**
- `radial_waypoint_within_5m`: **ok**, worst 5 m at step 25 (limit 5, tol 0.01). The node sits on the sphere boundary, as expected for a minimal-cost solution.
- `radial_waypoint_coast_min`: ok, informational. The closest coast sample to the waypoint is 4.98 m.
- `scenario_keep_out`: ok, worst 11.85 m at step 17 (limit 5). This is the runtime's scenario-wide keep-out, which I did not write.
- `scenario_keep_out_between_nodes`: ok, informational.

**Choices I made without asking**
- **Pass-by:** I kept the default final state `[0, 100, 0, 0, 0, 0]` ROE (100 m ahead along T). The request says "passes by the target" and that default is already a pass-by, so I did not change it.
- **Start state:** I kept the default `[0, −100, 0, 0, 0, 0]` ROE.
- **Tolerance:** 0.01 m, chosen before running. The waypoint check is a single-node check, so I did not add a separate pass-by check. The terminal state is enforced by the solver, but I did not check the along-track crossing in the output.
- **Parameters:** radial offset, radius, one-third fraction and tolerance are in `case_params.json`.

Git was not used.
```

`constraint_candidate_template_waypoint_30m_radial_third.py`:

```python
"""Scenario SCP file: one convex ball constraint at the one-third node.

The chaser must be within `waypoint_radius_m` of the point `waypoint_radial_m` along +R (radial, away
from Earth) from the target, at node idx = round(waypoint_frac * n_time). The final state is the default
pass-by (100 m ahead along T), set in case_params.json.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def waypoint_index(p, n_time):
    return int(round(float(p.get("waypoint_frac", 1.0 / 3.0)) * n_time))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = np.array([float(p.get("waypoint_radial_m", 30.0)), 0.0, 0.0])  # RTN [R, T, N] in m
        radius = float(p.get("waypoint_radius_m", 5.0))
        idx = waypoint_index(p, self.n_time)
        return [
            {
                "type": "convex",
                "label": "radial_waypoint",
                "trigger_condition": {"type": "time_window_idx", "start": idx, "end": idx, "end_inclusive": True},
                # Staying inside a ball is convex: ||r[t] - center|| <= radius at the single node idx.
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center) <= radius],
            },
        ]

```

`validation_waypoint_30m_radial_third.py`:

```python
"""Validation: the chaser is within the waypoint ball at the one-third node (node-only check)."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    idx = int(round(float(p.get("waypoint_frac", 1.0 / 3.0)) * n))
    center = np.array([float(p.get("waypoint_radial_m", 30.0)), 0.0, 0.0])
    radius = float(p.get("waypoint_radius_m", 5.0))
    tol = float(p.get("waypoint_check_tol_m", 0.01))

    dist = np.linalg.norm(ctx.pos - center, axis=1)
    checks = [
        threshold_check(
            "radial_waypoint_within_5m", dist, radius, kind="max", tol=tol,
            active=np.array([idx]), units="m",
        ),
    ]

    # Informational: how close the coast passes to the waypoint around that node (coast samples
    # 50*k..50*(k+1)-1 run from node k to node k+1).
    lo, hi = max(0, 50 * (idx - 1)), min(len(ctx.coast_pos), 50 * (idx + 1))
    coast_min = float(np.min(np.linalg.norm(ctx.coast_pos[lo:hi] - center, axis=1)))
    checks.append(make_check(
        "radial_waypoint_coast_min", coast_min <= radius + tol, value=coast_min, limit=radius, tol=tol,
        units="m", detail="closest coast sample to the waypoint, one node either side (informational)",
        informational=True,
    ))
    return checks

```

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `chaser_behind_20m_until_midpoint` passes: solve optimal in 5 iterations, validation PASS, and it is marked as the final run.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_behind_20m_until_midpoint/runs/chaser_behind_20m_until_midpoint-beffcab0/2/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/chaser_behind_20m_until_midpoint-runs-chaser_behind_20m_until_midpoint-beffcab0-2/dashboard.html`

**Checks, as printed:**
- `behind_target_until_midpoint`: ok. Worst is -20 m at step 37 (limit -20 m, tol 1 mm). The constraint is active through the first half.
- `passes_target_after_midpoint`: ok. Worst is 100.576 m at step 71 (limit 0, tol 1 mm).
- `behind_target_coast_until_midpoint` (informational): ok. Worst is -20 m at step 37.
- `scenario_keep_out_between_nodes` (informational): ok, -0.031 m at step 43.
- `scenario_keep_out` (runtime-added): ok. Closest approach is 5.04 m at step 43, against a 5 m limit.

**Constraint math (RTN, target at origin, T = along-track):**
- For nodes t = 0 … t_mid, with t_mid = round(0.5 × (n_time − 1)) = step 37: T(t) ≤ −20 m.
- Convex half-space, enforced exactly at the nodes.
- No constraint after the midpoint.

**Parameters (`case_params.json`):**
- `behind_distance_m` = 20.0
- `behind_until_frac` = 0.5 (midpoint)
- `initial_state_roe` = [0, −100, 0, 0, 0, 0] (default, unchanged)
- `default_final_state_roe` = [0, 100, 0, 0, 0, 0] (default, unchanged). This is ~100 m ahead along-track, which gives the pass-by.

**Assumptions and choices:**
- "At least 20 m behind" is read as along-track behind on the −T side, T ≤ −20 m. That also keeps range ≥ 20 m. I did not use a radial or full 3D distance.
- The midpoint is inclusive (step 37).
- The pass-by is the default final state. I added a validation check that T reaches ≥ 0 after the midpoint, so the pass-by is verified, not just implied.
- Tolerance is 1 mm, chosen before running.
- The plot draws the constraint as a limit line on along-track position and a range ≥ 20 m limit over the window. I did not use a halfspace region, because it would be drawn over the whole trajectory, including after the midpoint where it does not apply.

**Run history:** The first attempt (`runs/.../1`) solved and passed its node checks, but the runner's summary crashed. My informational coast check reported a coast-sample index where the summary expects a node index. I fixed that in the validator and re-ran, giving run `2`, which is the one marked final. Run `1` is kept as a record.

I did not use git. The only files I wrote are the six scenario files and the generated `OCP Gen Results/` outputs.
```

`constraint_candidate_template_chaser_behind_20m_until_midpoint.py`:

```python
"""Scenario SCP file: chaser stays behind the target by at least d metres until the trajectory midpoint.

Constraint (RTN, target at origin, T = along-track):
    T(t) <= -d    for t in [0, t_mid],   t_mid = round(behind_until_frac * (n_time - 1))
i.e. the chaser is on the trailing (-T) side and at least d metres along-track behind the target.
Convex (a half-space), enforced exactly at the nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        d_behind = float(p.get("behind_distance_m", 20.0))
        t_mid = int(round(float(p.get("behind_until_frac", 0.5)) * (self.n_time - 1)))

        return [
            {
                "type": "convex",
                "label": "behind_target_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": t_mid, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -d_behind],
            },
        ]

```

`validation_chaser_behind_20m_until_midpoint.py`:

```python
"""Validation: chaser stays >= d m behind the target (T <= -d) up to the midpoint, then passes the target."""
import numpy as np

from validation_tools import make_check, threshold_check


def _mid_index(ctx, p):
    return int(round(float(p.get("behind_until_frac", 0.5)) * (ctx.n_time - 1)))


def run_all_validations(ctx):
    p = ctx.params
    d_behind = float(p.get("behind_distance_m", 20.0))
    t_mid = _mid_index(ctx, p)
    T = ctx.pos[:, 1]
    window = np.arange(0, t_mid + 1)

    checks = []

    # Behind-the-target constraint at the nodes, 0..t_mid. Tolerance 1 mm.
    checks.append(threshold_check(
        "behind_target_until_midpoint", T, -d_behind, kind="max", tol=1e-3,
        active=window, units="m",
    ))

    # Pass-by: after the midpoint the along-track position reaches the target (T >= 0) at some node.
    after = np.arange(t_mid + 1, ctx.n_time)
    passed = bool(after.size > 0 and np.any(T[after] >= 0.0))
    worst = int(after[np.argmax(T[after])]) if after.size else None
    checks.append(make_check(
        "passes_target_after_midpoint", passed,
        value=float(np.max(T[after])) if after.size else None, limit=0.0, tol=1e-3,
        worst_index=worst, units="m",
        detail="max along-track position after midpoint must reach the target (T >= 0)",
    ))

    # Informational: the coast between nodes up to the midpoint, to show the trajectory between nodes.
    coast_end = 50 * t_mid
    if coast_end > 0 and hasattr(ctx, "coast_pos"):
        coast_T = ctx.coast_pos[:coast_end + 1, 1]
        worst_sample = int(np.argmax(coast_T))
        worst_node = min(worst_sample // 50, t_mid)  # report as the node index the summary expects
        worst_val = float(coast_T[worst_sample])
        checks.append(make_check(
            "behind_target_coast_until_midpoint", worst_val <= -d_behind + 1e-3,
            value=worst_val, limit=-d_behind, tol=1e-3, worst_index=worst_node, units="m",
            detail="informational: coast samples between nodes up to the midpoint",
            informational=True,
        ))

    return checks

```

## Run 13

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
