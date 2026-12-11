# Report

5 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 2 nodes

Agent's final message:

```
**Result: the final run FAILS the cooldown check.** The docking itself works, but the solver does not enforce the 20-minute cooldown, and the solution fires the thruster in adjacent nodes.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_burn_cooldown_20min/runs/dock_burn_cooldown_20min-84bff216/t-12cfb7/`
- Solve status: `optimal` (6 iterations). Validation: **FAIL**.
- `burn_cooldown`: FAIL. Worst gap is 371.9 s (limit 1200 s, tol 1 s) between nodes 30 and 31. Burns are at nodes [0, 3, 4, 8, 9, 29, 30, 31, 32, 44, 45, 59, 60, 73].
- `scenario_keep_out`: pass (worst 11.9 m against a 5 m limit).
- `docks_at_end_not_early`: pass.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_burn_cooldown_20min-runs-dock_burn_cooldown_20min-84bff216-t-12cfb7/dashboard.html`

**Earlier run, superseded:** `runs/dock_burn_cooldown_20min-6aba1870/1` reported PASS. It used a burn threshold of 1e-4 m/s (0.1 mm/s), which hid impulses of 3e-6 to 5e-5 m/s. I then tightened the threshold to 1e-6 m/s after seeing that run's impulse list, and re-ran. That is a tightening, not a loosening, but it was chosen after seeing results, so it should be weighed with that in mind. Both runs are kept in the run history. Only the strict run is marked final.

**Assumptions and choices:**
- Mode: create-new, label `dock_burn_cooldown_20min`.
- "20 minutes" is read as at least 1200 s between consecutive burns. The node spacing is about 372 s, so this means at least four node intervals.
- Terminal state set to `[0,0,0,0,0,0]` to dock with the target. The start state is the default `[0,-100,0,0,0,0]`.
- A burn is any impulse above 1e-6 m/s. Solver noise is about 1e-9 m/s.
- The cooldown is a per-node on/off rule. The convex solver cannot represent it, and a `row_func` only sees one node. So no solver constraint was added and the rule is checked only on the solution.

**Options to get a passing run (not applied):**
1. Use a mixed-integer formulation for the burn on/off choice. The runtime does not support this.
2. Fix a burn schedule with burns only at nodes at least four apart. The first run's large burns at nodes 0, 30, 44, 59, 73 already satisfy that spacing. Forcing the other nodes to zero thrust would enforce the rule.
3. Accept a noise floor above about 1e-4 m/s, which is effectively the first run's result. That treats sub-0.1 mm/s residue as not firing; that is your call, not mine.

I took no git actions and did not commit anything.
```

`constraint_candidate_template_dock_burn_cooldown_20min.py`:

```python
"""Scenario SCP file: dock with the target, with a 20-minute thruster cooldown after each burn.

The cooldown is a combinatorial (on/off) rule: whether a node fires is a binary choice, which
the convex solver cannot represent, and a row_func only sees its own node. So the solver does
not enforce it here; it is checked on the solution by the validation module. No candidate
constraints are added in this file; the scenario-wide keep-out and the docking terminal state
come from the runtime and case_params.json.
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

`validation_dock_burn_cooldown_20min.py`:

```python
"""Validation: burns are separated by at least the thruster cooldown (checked on the solution).

A burn is a node whose impulse magnitude ||a[t]|| exceeds burn_threshold_mps. The check takes the
time between consecutive burns and requires the smallest gap to be at least cooldown_sec.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p.get("cooldown_sec", 1200.0))
    burn_thresh = float(p.get("burn_threshold_mps", 1e-6))
    tol = float(p.get("cooldown_tol_sec", 1.0))

    mag = np.linalg.norm(ctx.a, axis=1)
    burns = np.flatnonzero(mag > burn_thresh)
    checks = []
    if burns.size < 2:
        checks.append(make_check("burn_cooldown", True, value=None, limit=cooldown, tol=tol, units="s",
                                 detail=f"{burns.size} burn(s) above {burn_thresh:g} m/s; no pair to separate"))
        return checks

    times = ctx.tvec_sec[burns]
    gaps = np.diff(times)
    k = int(np.argmin(gaps))
    worst_gap = float(gaps[k])
    passed = worst_gap >= cooldown - tol
    detail = (f"burns at nodes {burns.tolist()} (|a| > {burn_thresh:g} m/s); smallest gap "
              f"{worst_gap:.1f} s between nodes {int(burns[k])} and {int(burns[k + 1])}")
    checks.append(make_check("burn_cooldown", passed, value=worst_gap, limit=cooldown, tol=tol,
                             worst_index=int(burns[k]), units="s", detail=detail))
    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 146 deg

Agent's final message:

```
The scenario is built and has been run, but it **does not pass**. The final run (`forward_cam_cone_60m-a2cee1c1/t-75eaad`) ends with solver status `max_w` and validation FAIL, so I have stopped there as the skill's guardrails require.

**What's in place** (`OCP Gen Results/rpod-constraint-integration/scenarios/forward_cam_cone_60m/`)
- **Constraint:** at every node within 60 m of the target, the chaser must lie inside the +T cone with 30° half-angle: `sqrt(R²+N²) ≤ tan(30°)·T`, or range ≥ 60 m. Written as a non-convex row `min(60 − range, ρ − tan·T) ≤ 0`, so the runtime enforces it softly.
- **Validation:** the same per-node check, tolerance 1e-3 m. Also an informational check on whether the chaser stays within 60 m once it enters.
- **Parameters:** `case_params.json` sets the 30° half-angle and 60 m activation range. The final state is changed to the target (`[0,0,0,0,0,0]`), since the requirement runs until docking. The start state is unchanged.

**Result of the final run**
- Solver: `max_w` after 33 iterations. The log shows slack not decreasing while the penalty grows to its 5e7 cap.
- Cone check: fails at step 53 (6.15 m outside the cone edge).
- Scenario-wide 5 m keep-out: fails at step 55 (3.95 m), which is the runtime's own constraint, so this is the same convergence issue.
- Docking check passes; the chaser does not dock early.

**Diagnosis** (`--diagnose`): the cone constraint alone causes the failure. With no scenario constraints the problem solves in 6 iterations. The cone is the only constraint that changes the trajectory, so this is not a pair conflict.

**Earlier attempt, kept in the run history:** I first enforced the cone from a fixed step (23), taken from an unconstrained reference run where the chaser crosses 60 m. With the cone on, the chaser crosses 60 m at step 8 instead, so the fixed index did not match the requirement. I replaced it with the per-node form above.

**Choices for you to decide**
1. **Fixed activation step.** A convex cone from a chosen step solves exactly, but the requirement then depends on the step you pick, and the chaser's crossing moves when the constraint is on. Tell me the step you want and I'll try that.
2. **Solver settings.** The non-convex form diverges. Changing the penalty scheme or trust region is runtime territory, which the skill forbids me to edit, so this would be a runtime issue for you to look at.
3. **Requirement wording.** "Within 60 m" can be read as a latch (once inside, stay inside until docking). The solver doesn't enforce the latch; validation reports it as informational.

**Other notes**
- No git was used and nothing was committed. The scenario folder is untracked in this worktree.
- Final-run marker points at `a2cee1c1/t-75eaad` (FAIL). The earlier runs are kept.
```

`constraint_candidate_template_forward_cam_cone_60m.py`:

```python
"""Scenario SCP file: forward-camera field of view (a cone along +T with apex at the target).

Requirement: the chaser stays in view of the target's forward-facing camera, a cone of
`cone_half_angle_deg` around the along-track (+T) axis ahead of the target, from around
`cone_activation_range_m` range until docking.

Per-node form (RTN, target at origin, +T along-track, rho = sqrt(R^2 + N^2)):
    range_t >= 60 m   OR   rho_t <= tan(half_angle) * T_t
The cone is only required while the chaser is within 60 m, so the activation is a function of
the state, not a fixed index. Its complement (outside the cone) is non-convex, so it is written
as a row function h = min(60 - range, rho - tan(half_angle) * T), feasible when h <= 0.
The runtime enforces it softly at the nodes and along the coasts between them.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 30.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
        activation_range = float(p.get("cone_activation_range_m", 60.0))

        def in_view_or_far(z_row, psi_row):
            rtn = (psi_row @ z_row[:self.nx])[:3]
            range_m = jnp.sqrt(jnp.sum(rtn ** 2) + 1e-8)
            rho = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8)  # off the +T axis
            outside_cone = rho - tan_half * rtn[1]              # > 0 when outside the cone
            return jnp.minimum(activation_range - range_m, outside_cone)

        return [
            {
                "type": "non-convex",
                "label": "forward_camera_cone",
                "trigger_condition": {"type": "always"},
                "row_func": in_view_or_far,
            }
        ]

```

`validation_forward_cam_cone_60m.py`:

```python
"""Validation: forward-camera cone while the chaser is within 60 m of the target.

Same statement as the solver constraint, at every node:
    range <= 60 m   =>   sqrt(R^2 + N^2) <= tan(half_angle) * T
Check value (metres): rho - tan(half_angle) * T, must be <= 0 (+ tol) at the active nodes.
Tolerance 1e-3 m, chosen once before the run.

Informational: whether the chaser, once inside 60 m, stays inside 60 m until docking
(the "until docking" reading). The solver does not enforce that latch, so it is reported only.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    half_angle_deg = float(p.get("cone_half_angle_deg", 30.0))
    tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
    activation_range = float(p.get("cone_activation_range_m", 60.0))
    tol = 1e-3  # m

    rng = np.linalg.norm(ctx.pos, axis=1)
    active = np.flatnonzero(rng <= activation_range)
    rho = np.sqrt(ctx.rtn[:, 0] ** 2 + ctx.rtn[:, 2] ** 2)
    excess = rho - tan_half * ctx.rtn[:, 1]  # <= 0 inside the cone

    if active.size == 0:
        checks.append(make_check(
            "forward_camera_cone", False,
            detail=f"no node within {activation_range:g} m of the target; the constraint never applies"))
    else:
        checks.append(threshold_check(
            "forward_camera_cone", excess, 0.0, kind="max", tol=tol, active=active, units="m",
        ))
        first = int(active[0])
        leaves = np.flatnonzero(rng[first:] > activation_range)
        if leaves.size:
            detail = (f"first within {activation_range:g} m at step {first}; leaves {activation_range:g} m "
                      f"again at step {first + int(leaves[0])} (range {rng[first + int(leaves[0])]:.2f} m)")
        else:
            detail = f"first within {activation_range:g} m at step {first}; stays within it to the end"
        checks.append(make_check(
            "cone_latch_until_docking", leaves.size == 0, value=float(leaves.size), limit=0.0, tol=None,
            units="nodes", informational=True, detail=detail,
        ))

    return checks

```

## Run 3

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 77.7 mm/s

Agent's final message:

```
The docking plan did not pass. The final run fails validation, so there is no feasible docking trajectory to report yet.

**What the run shows**
- **Final run:** `docking_20m_speed_limit-b0ba83ac/t-a1047e`. Solver status `max_w` (30 iterations, not converged). Validation FAIL.
- **Failing check:** `dock_speed_inside_20m`. The worst value is 80 mm/s at step 69 against a 2.5 mm/s limit.
- **Diagnosis:** With no scenario constraints the solve converges in 6 iterations but breaks the speed limit, so the constraint is binding. With only the 20 m speed constraint the solve does not converge. The non-convex slack keeps growing while the penalty climbs to its cap.
- **Likely cause:** A 2.5 mm/s limit inside 20 m is very tight on this grid. Coasts between nodes are about 372 s, and natural relative motion at 5–20 m exceeds 2.5 mm/s over one coast. The approach then has to fit in the steps left after the 5 m keep-out ends at step 59. The diagnosis cannot tell apart true infeasibility from the solver failing to converge. I did not change any runtime code.

**Decisions I made**
- **Constraint:** `h = min(v/v_max − 1, (20 − r)/20)`, with v_max = 2.5 mm/s (15 cm/min). It is positive only when the chaser is inside 20 m and faster than the limit. It is enforced at nodes and along coasts.
- **Scaling:** The first run used m/s-valued h. Its solver failed numerically (CLARABEL errors, then `stopped_unbounded`). I rescaled to dimensionless form with the same sign convention, which is what produced the `max_w` run above.
- **Final state:** Changed `default_final_state_roe` to zeros, so the chaser docks at the target. The initial state stays at the default (100 m behind).
- **Final marker:** The rescaled run is marked final. The first failed run is kept in the run history.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/docking_20m_speed_limit/` (scenario code, `case_params.json`, README, `diagnose.json`, both runs).

**Options I did not apply** (each changes the requirement or the scenario-wide setup, so they need your approval):
1. Lengthen the horizon or refine the time grid, so the chaser has more steps inside the 20 m zone.
2. Relax the scenario-wide 5 m keep-out before 80% of the trajectory.
3. Accept a slower or later docking profile, or start closer than 100 m.
4. Investigate the SCP convergence on the runtime side: the non-convex penalty grows without bound, which may be a solver limitation rather than a true infeasibility.

I did not commit anything, since no commit was requested.
```

`constraint_candidate_template_docking_20m_speed_limit.py`:

```python
"""Scenario SCP file: docking approach with a relative-speed limit inside 20 m of the target.

Requirement: inside 20 m of range, the relative speed must not exceed 15 cm/min (2.5 mm/s).
Outside 20 m there is no speed limit. The chaser docks at the target at the end of the horizon.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_zone = float(p.get("dock_zone_radius_m", 20.0))
        v_max = float(p.get("dock_max_rel_speed_mps", 0.0025))  # 15 cm/min
        nx = self.nx

        # Violation function h (feasible when h <= 0), with h > 0 only if BOTH:
        #   the chaser is inside the zone      ((r_zone - r)/r_zone > 0), and
        #   the relative speed exceeds v_max   (v/v_max - 1 > 0).
        # h = min(v/v_max - 1, (r_zone - r)/r_zone). Both terms are dimensionless and O(1), so the
        # solver sees a well-scaled constraint (a m/s-valued h of ~1e-2 made the subproblems fail).
        def speed_limit_inside_zone(z_row, psi_row):
            rtn = psi_row @ z_row[:nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            vn = rtn[3:] / v_max
            v_ratio = jnp.sqrt(jnp.sum(vn ** 2) + 1e-8)
            return jnp.minimum(v_ratio - 1.0, (r_zone - r) / r_zone)

        return [{
            "type": "non-convex",
            "label": "dock_speed_limit_inside_20m",
            "trigger_condition": {"type": "always"},
            "row_func": speed_limit_inside_zone,
            "tol": 1e-3,  # row_func is dimensionless: between-nodes tolerance 0.1% of the speed limit
        }]

```

`validation_docking_20m_speed_limit.py`:

```python
"""Validation: relative speed at the nodes inside the 20 m docking zone."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_zone = float(p.get("dock_zone_radius_m", 20.0))
    v_max = float(p.get("dock_max_rel_speed_mps", 0.0025))

    rng = np.linalg.norm(ctx.pos, axis=1)
    spd = np.linalg.norm(ctx.vel, axis=1)
    inside = np.flatnonzero(rng < r_zone)

    checks = [
        make_check(
            "dock_zone_entered", inside.size > 0, value=inside.size, limit=1, units="nodes",
            detail=f"nodes inside {r_zone:g} m of the target (the speed limit applies to these)",
        ),
        threshold_check(
            "dock_speed_inside_20m", spd, v_max, kind="max", tol=1e-6, active=inside, units="m/s",
            detail=f"relative speed (RTN velocity) at nodes inside {r_zone:g} m; limit 15 cm/min = {v_max * 6e4:g} cm/min",
        ),
    ]
    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 1.06 m

Agent's final message:

```
The scenario does not pass. The final run solves with status `stopped_unbounded`, and the lateral check fails. The trailing-side check passes. I stopped after two rounds of changes to my own code and the diagnosis below, so I did not try further fixes.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/rear_dock_lateral_1m/runs/rear_dock_lateral_1m-dad4ceee/t-8eb84e` (tag `squared-form`, marked final)
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/rear_dock_lateral_1m-runs-rear_dock_lateral_1m-dad4ceee-t-8eb84e/dashboard.html`

**Result of the final run**
- Solve: `stopped_unbounded` after 1 iteration. CLARABEL, ECOS and SCS all failed on the first subproblem, so the returned trajectory is not a solved optimum.
- `lateral_offset_within_near_radius`: **FAIL**, worst 2.06 m at step 66 (limit 1 m, tol 1 mm).
- `trailing_side_within_near_radius`: ok, worst −2.7e-6 m at step 73 (limit 0 m).
- `scenario_keep_out`: ok, minimum 15.44 m (limit 5 m).
- `docks_at_end_not_early`: ok, 0 early-docking nodes.
- Informational: `lateral_offset_within_near_radius_between_nodes` is 3.47 (not counted).

**Constraint math (RTN, r = [R, T, N], with the target at the origin)**
- Lateral: within 15 m, |R| ≤ 1 m and |N| ≤ 1 m. Solver row in squared form: `min(15² − ||r||², max(R² − 1, N² − 1)) ≤ 0`. Non-convex.
- Trailing side (my reading of "from behind"): within 15 m, T ≤ 0. Solver row: `min(15 − ||r||, T) ≤ 0`. Non-convex.
- Final state `default_final_state_roe = [0,0,0,0,0,0]` (dock with the target). Start state is the default `[0,−100,0,0,0,0]`.

**Assumptions I made**
- "Radial and cross-track offsets limited to 1 m" means |R| ≤ 1 and |N| ≤ 1 separately, not a radial distance from the axis.
- "From behind" means the trailing side (T ≤ 0) while inside 15 m. The request did not state this explicitly.
- Validation tolerance is 1 mm, chosen once before seeing results.
- The scenario-wide keep-out is unchanged.

**Diagnosis (`--diagnose`, run twice, on both formulations)**
- Baseline with no constraints: optimal, but both checks fail as expected.
- Lateral constraint alone: `stopped_unbounded` at iteration 15–18.
- Trailing constraint alone: optimal, lateral check fails (as expected, nothing constrains it).
- Removing the lateral constraint: optimal, lateral check fails.
- Removing the trailing constraint: `stopped_unbounded`.

So the lateral constraint is what makes the first linearized subproblem unbounded, in both the abs/sqrt form and the squared form. I see no evidence the requirement is infeasible: a straight approach along −T that stays inside the 1 m box once within 15 m satisfies both constraints. The failure looks like a numerical issue in how the runtime linearizes this non-convex row (a min of two terms). I did not patch the runtime or change tolerances to get a pass.

**Options for you**
- Have the runtime's SCP handle this non-convex row (for example a different linearization or a convex relaxation), th
```

`constraint_candidate_template_rear_dock_lateral_1m.py`:

```python
"""Scenario SCP file: rear_dock_lateral_1m constraints only.

Requirement: dock with the target from behind. Whenever the chaser is within 15 m of the
target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Both constraints are non-convex (the feasible set is "outside the 15 m sphere OR inside the
trailing/lateral box"), so each is written as a row_func h <= 0 feasible:
    h = min(R_near - ||r||, g)
    h <= 0  <=>  ||r|| >= R_near  or  g <= 0
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        near_r = float(p.get("near_radius_m", 15.0))
        lat_lim = float(p.get("max_lateral_offset_m", 1.0))
        nx = self.nx

        def _rtn_and_range(z_row, psi_row):
            rtn = psi_row @ z_row[:nx]
            rng = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            return rtn, rng

        # Squared form (same feasible set, no abs/sqrt kinks, which made the first
        # linearized subproblem unbounded): units m^2.
        #   near: near_r^2 - ||r||^2 <= 0 is "outside the sphere" when feasible.
        #   box:  max(R^2 - lat_lim^2, N^2 - lat_lim^2) <= 0  <=>  |R| <= lat_lim and |N| <= lat_lim.
        def lateral_row(z_row, psi_row):
            rtn = psi_row @ z_row[:nx]
            r2 = jnp.sum(rtn[:3] ** 2)
            g = jnp.maximum(rtn[0] ** 2 - lat_lim ** 2, rtn[2] ** 2 - lat_lim ** 2)
            return jnp.minimum(near_r ** 2 - r2, g)

        # Within near_r of the target: approach from behind, i.e. T <= 0 (trailing side).
        def trailing_row(z_row, psi_row):
            rtn, rng = _rtn_and_range(z_row, psi_row)
            return jnp.minimum(near_r - rng, rtn[1])

        return [
            {
                "type": "non-convex",
                "label": "lateral_offset_within_near_radius",
                "trigger_condition": {"type": "always"},
                "row_func": lateral_row,
            },
            {
                "type": "non-convex",
                "label": "trailing_side_within_near_radius",
                "trigger_condition": {"type": "always"},
                "row_func": trailing_row,
            },
        ]

```

`validation_rear_dock_lateral_1m.py`:

```python
"""Validation for rear_dock_lateral_1m: one check per requested constraint.

Active nodes are those with range <= near_radius_m (the same set the solver constraints act on).
Tolerance: 1 mm (1e-3 m), chosen once.
"""
import numpy as np

from validation_tools import threshold_check

TOL_M = 1e-3


def run_all_validations(ctx):
    p = ctx.params
    near_r = float(p.get("near_radius_m", 15.0))
    lat_lim = float(p.get("max_lateral_offset_m", 1.0))

    rng = np.linalg.norm(ctx.pos, axis=1)
    active = np.where(rng <= near_r)[0]

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]
    lat = np.maximum(np.abs(R), np.abs(N))

    checks = []
    checks.append(threshold_check(
        "lateral_offset_within_near_radius", lat, lat_lim, kind="max", tol=TOL_M,
        active=active, units="m"))
    checks.append(threshold_check(
        "trailing_side_within_near_radius", T, 0.0, kind="max", tol=TOL_M,
        active=active, units="m"))
    return checks

```

## Run 5

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal_inaccurate

- T10 (other constraint): missed by 6 nodes

Agent's final message:

```
**Result: FAIL.** The scenario ran and was marked final, but the cooldown check fails. The solver does not enforce the 43-minute cooldown, and the scenario has no solver-side constraint for it.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_43min_end_10m_behind/runs/thruster_cooldown_43min_end_10m_behind-df46edc8/1/`
- Solve status: `optimal_inaccurate` (26 iterations)
- Validation: FAIL, exit code 1
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_43min_end_10m_behind-runs-thruster_cooldown_4-a3eae13534/dashboard.html`

| Check | Result |
|---|---|
| `cooldown_43min` | **FAIL**: 18 violating pairs of 429. Burning nodes include 29 and 30 (6.2 min apart, 0.09 and 0.26 mm/s), and 59 and 60 (6.2 min apart). |
| `end_10m_behind` | PASS: final RTN position (0, −10, 0) m, error 7e-7 m |
| `start_state` | PASS: first-node ROE error 1e-8 m |
| `end_state` | PASS: last-node ROE error 7e-7 m, relative velocity 1e-11 m/s |
| `burns_consistent` | PASS: max segment position residual 2.8 mm |
| `scenario_keep_out` (runtime) | PASS: minimum 21.4 m, limit 5 m |

**Why it fails:** The cooldown is a pairwise rule ("no two burns closer than 43 min"). Neither a per-node constraint nor a convex set can express it, so I left `constraint_candidates` empty and enforce it only in validation. The solver then fires at 15 nodes, many of them closer together than the cooldown allows. I did not add a relaxation to make it pass.

**Decisions and assumptions:**
- **Cooldown:** 43 min = 2580 s. Node spacing is about 372 s, so a burn forbids burns at the next 6 nodes. A burn 7 nodes later is allowed.
- **End state:** `default_final_state_roe = [0, −10, 0, 0, 0, 0]`, reading "end 10 m behind" as −T. Start state is the default.
- **Burn threshold changed mid-run:** My first run used 1 mm/s and reported PASS (`...-572a8d8f/1`). That was a loophole: it treated real firings of 0.1–0.7 mm/s as non-burns. I changed the threshold to 1 µm/s, far above the solver's ~1e-9 m/s noise floor, and re-ran. The first run is still in the run history and is not the final run.
- **Consistency checks (rule r3):** The solve status is `optimal_inaccurate`, so I added start, end, and trajectory-consistency checks. I found the burn convention empirically: the state is taken before each node's burn, and the post-burn convention fails by up to 0.26 m. The tolerances (0.1 m, 0.1 mm/s, 1 mm ROE) were chosen after I had seen the residuals (about 3 mm). They are loose relative to those residuals, but I chose them after looking.
- **Not run:** I did not run `--diagnose`, because there are no solver constraints to diagnose.

**Options for the user to choose:**
1. **Burn schedule:** fix burn nodes at least 7 apart (for example 0, 7, 14, …) and zero the other actions. This is exact and convex, but it restricts the physics, so it needs approval.
2. **Mixed-integer formulation:** an on/off burn variable per node with cooldown co
```

`constraint_candidate_template_thruster_cooldown_43min_end_10m_behind.py`:

```python
"""Scenario SCP file: thruster cooldown, end 10 m behind the target.

Mode: create-new (built from templates/, no source scenario).

Requirement: after each burn the thruster needs 43 minutes to cool before it can fire again.
Math (RTN not needed; the rule is on burns a[t] at the nodes):
    for nodes i < j with t_j - t_i < 43 min:  min(||a_i||, ||a_j||) <= burn_threshold

The rule is combinatorial (a pairwise "not both burning" condition). A one-row constraint
(row_func or per-step CVXPY constraint) cannot express it, and no convex set does, so it is
NOT enforced inside the solver. It is checked exactly on the solved trajectory by
validation_thruster_cooldown_43min_end_10m_behind.py; that check decides PASS/FAIL.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # No solver constraint: the cooldown is validated exactly (see module docstring).
        return []

```

`validation_thruster_cooldown_43min_end_10m_behind.py`:

```python
"""Validation: thruster cooldown, end 10 m behind the target, and run consistency.

Checks (all counted toward PASS/FAIL):
1. cooldown_43min: for every pair of nodes i < j with t_j - t_i < 43 min (cooldown_min),
   min(||a_i||, ||a_j||) <= burn_threshold_mps + tol. A node "burns" when ||a|| > burn_threshold_mps.
   Equivalent to: no two burns closer together than 43 min.
2. end_10m_behind: the final RTN position is (0, -10, 0) m (10 m behind the target along -T),
   max component error <= end_pos_tol_m.
3. start_state: first node ROE equals initial_state_roe (max abs error <= roe_tol_m).
4. end_state: last node ROE equals default_final_state_roe (max abs error <= roe_tol_m), and the
   last node RTN relative velocity is ~0 (<= end_vel_tol_mps).
5. burns_consistent: the saved trajectory follows from its burns. Each node's state is taken
   before its burn; the burn is applied and the state coasted to the next node with
   Clohessy-Wiltshire dynamics (circular chief, chief_sma_m, mu_m3_s2). Per-segment residuals must
   be <= seg_pos_tol_m in position and <= seg_vel_tol_mps in velocity.
"""
import numpy as np

from validation_tools import make_check


def _cw_phi(n, tau):
    s, c = np.sin(n * tau), np.cos(n * tau)
    phi = np.zeros((6, 6))
    phi[0, 0] = 4 - 3 * c
    phi[0, 3] = s / n
    phi[0, 4] = 2 * (1 - c) / n
    phi[1, 0] = 6 * (s - n * tau)
    phi[1, 1] = 1.0
    phi[1, 3] = -2 * (1 - c) / n
    phi[1, 4] = (4 * s - 3 * n * tau) / n
    phi[2, 2] = c
    phi[2, 5] = s / n
    phi[3, 0] = 3 * n * s
    phi[3, 3] = c
    phi[3, 4] = 2 * s
    phi[4, 0] = 6 * n * (c - 1)
    phi[4, 3] = -2 * s
    phi[4, 4] = 4 * c - 3
    phi[5, 2] = -n * s
    phi[5, 5] = c
    return phi


def run_all_validations(ctx):
    p = ctx.params
    cool_s = float(p.get("cooldown_min", 43.0)) * 60.0
    eps = float(p.get("burn_threshold_mps", 1e-6))
    tol = float(p.get("cooldown_tol_mps", 1e-9))
    end_behind = float(p.get("end_behind_m", 10.0))
    end_target = np.array([0.0, -end_behind, 0.0])
    end_tol = float(p.get("end_pos_tol_m", 0.05))
    roe_tol = float(p.get("roe_tol_m", 1e-3))
    end_vel_tol = float(p.get("end_vel_tol_mps", 1e-4))
    seg_pos_tol = float(p.get("seg_pos_tol_m", 0.1))
    seg_vel_tol = float(p.get("seg_vel_tol_mps", 1e-4))
    init_roe = np.asarray(p.get("initial_state_roe", [0, -100, 0, 0, 0, 0]), dtype=float)
    final_roe = np.asarray(p.get("default_final_state_roe", [0, -10, 0, 0, 0, 0]), dtype=float)

    t = np.asarray(ctx.tvec_sec, dtype=float)
    n = int(ctx.n_time)
    a = np.asarray(ctx.a, dtype=float)
    mag = np.linalg.norm(a, axis=1)

    # 1. cooldown: no two burns closer than the cooldown
    worst_val, worst_pair, n_pairs, n_viol = 0.0, None, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            if t[j] - t[i] >= cool_s:
                break
            n_pairs += 1
            m = float(min(mag[i], mag[j]))
            if m > eps:
                n_viol += 1
            if m > worst_val:
                worst_val, worst_pair = m, (i, j)
    burns = [k for k in range(n) if mag[k] > eps]
    burn_txt = ", ".join(f"{k} (t={t[k] / 60:.1f} min, |a|={mag[k] * 1e3:.4f} mm/s)" for k in burns) or "none"
    if worst_pair is None:
        cool_detail = "no node pairs closer than the cooldown"
        cool_idx = None
    else:
        i, j = worst_pair
        cool_idx = i
        cool_detail = (f"worst pair nodes {i},{j} gap {(t[j] - t[i]) / 60:.1f} min, "
                       f"min burn {worst_val * 1e3:.4f} mm/s; {n_viol} violating pair(s) of {n_pairs}; "
                       f"burning nodes ({len(burns)}): {burn_txt}")
    checks = [
        make_check("cooldown_43min", n_viol == 0 and worst_val <= eps + tol, value=worst_val, limit=eps,
                   tol=tol, worst_index=cool_idx, units="m/s", detail=cool_detail),
    ]

    # 2. terminal RTN position
    end_dev = float(np.max(np.abs(np.asarray(ctx.pos[-1], dtype=float) - end_target)))
    checks.append(make_check(
        "end_10m_behind", end_dev <= end_tol, value=end_dev, limit=0.0, tol=end_tol,
        worst_index=n - 1, units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m vs target {end_target.tolist()} m",
    ))

    # 3. start state (ROE) at the first node
    s = np.asarray(ctx.s, dtype=float)
    start_err = float(np.max(np.abs(s[0] - init_roe)))
    checks.append(make_check("start_state", start_err <= roe_tol, value=start_err, limit=0.0, tol=roe_tol,
                             worst_index=0, units="m", detail=f"first-node ROE {np.round(s[0], 4).tolist()} vs {init_roe.tolist()}"))

    # 4. end state (ROE) and relative velocity at the last node
    end_roe_err = float(np.max(np.abs(s[-1] - final_roe)))
    end_v = float(np.linalg.norm(np.asarray(ctx.vel[-1], dtype=float)))
    checks.append(make_check("end_state", end_roe_err <= roe_tol and end_v <= end_vel_tol, value=end_roe_err,
                             limit=0.0, tol=roe_tol, worst_index=n - 1, units="m",
                             detail=f"last-node ROE error {end_roe_err:.2e} m; relative velocity {end_v:.2e} m/s (tol {end_vel_tol:g})"))

    # 5. the saved trajectory follows from its burns (CW, burn applied at the node, state before burn)
    mu = float(p.get("mu_m3_s2", 3.986004418e14))
    sma = float(p.get("chief_sma_m", 6738140.0))
    nmm = float(np.sqrt(mu / sma ** 3))
    rtn = np.asarray(ctx.rtn, dtype=float)
    pos_res, vel_res = [], []
    for k in range(n - 1):
        z = rtn[k].copy()
        z[3:] += a[k]
        pred = _cw_phi(nmm, t[k + 1] - t[k]) @ z
        pos_res.append(np.linalg.norm(pred[:3] - rtn[k + 1, :3]))
        vel_res.append(np.linalg.norm(pred[3:] - rtn[k + 1, 3:]))
    pos_res, vel_res = np.asarray(pos_res), np.asarray(vel_res)
    ok = bool(np.all(pos_res <= seg_pos_tol) and np.all(vel_res <= seg_vel_tol))
    worst_seg = int(np.argmax(pos_res))
    checks.append(make_check(
        "burns_consistent", ok, value=float(pos_res.max()), limit
```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I created a new scenario, `pass_target_dv_first_half_1mms`, and ran it. The solve is `optimal` and validation is PASS. The run is marked final.

**Mode:** create-new. No source scenario was named, and no existing scenarios folder was present, so I built from `templates/` rather than cloning.

**Files** (in `OCP Gen Results/rpod-constraint-integration/scenarios/pass_target_dv_first_half_1mms/`):
- `constraint_candidate_template_…py`, `validation_…py`, `plotting_…py`, `plot_config_…py`, `case_params.json`, `README.md`

**Constraint (convex):**
- First half is the closed node range 0..k, with k = round(0.5 × 74) = 37 (75 nodes).
- Budget: Σ‖a_t‖ over nodes 0..37 ≤ 1 mm/s.
- The solver uses 0.98 mm/s (a 0.02 mm/s margin). The check stays at the requested 1 mm/s.
- The aggregate is emitted once, at node 0, through the trigger window.

**Pass-by:** I kept the default states. The start is `[0, -100, 0, 0, 0, 0]` and the end is `[0, 100, 0, 0, 0, 0]` ROE, so the pass-by comes from the terminal state rather than a constraint I wrote. The chaser's closest node approach is about 12 m, and the runtime keep-out (≥5 m up to 80%) is respected.

**Validation tolerance:** 1e-6 m/s (1 µm/s), chosen before seeing results.

**Results (final run `pass_target_dv_first_half_1mms-f4592110/1`):**
- `first_half_total_dv`: 0.979996 mm/s at step 37, limit 1 mm/s — **ok**. The solver is sitting at its tightened 0.98 mm/s limit, so the budget is binding.
- `passes_target_along_track`: T goes from −100 m at the start to +100 m at the end — **ok**.
- `closest_node_range`: 11.9994 m (informational) — **ok**.
- `scenario_keep_out`: minimum 11.9994 m against a 5 m limit — **ok**.
- `scenario_keep_out_between_nodes` (informational): −6.98, i.e. satisfied along the coasts.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_target_dv_first_half_1mms-runs-pass_target_dv_first_half_1-7c7bb9113f/dashboard.html`

**Decisions and caveats:**
- The 1 mm/s budget is over the closed node range 0..37, following the inclusive-window rule.
- I did not check the figures visually; I confirmed that they were generated.
```

`constraint_candidate_template_pass_target_dv_first_half_1mms.py`:

```python
"""Scenario SCP file: first-half total delta-v budget for a target pass-by.

The pass-by itself is the default terminal state (start 100 m behind the target along -T,
end 100 m ahead along +T); the only added constraint is the delta-v budget.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = float(p.get("dv_budget_mps", 1e-3))
        frac = float(p.get("dv_window_end_frac", 0.5))
        margin = float(p.get("dv_solver_margin_mps", 2e-5))
        # Closed window: nodes 0..k inclusive, k = round(frac * (n_time - 1)).
        k = int(round(frac * (self.n_time - 1)))
        limit_solver = budget - margin  # solver budget tightened by a stated margin

        def dv_budget(t):
            # One aggregate constraint, emitted once (at node 0) over all window nodes.
            if t != 0:
                return []
            return [cp.sum(cp.hstack([cp.norm(self.a[j]) for j in range(k + 1)])) <= limit_solver]

        return [{
            "type": "convex",
            "label": "first_half_dv_budget",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k, "end_inclusive": True},
            "constraint": dv_budget,
        }]

```

`validation_pass_target_dv_first_half_1mms.py`:

```python
"""Validation: first-half total delta-v <= 1 mm/s, and the chaser passes the target along track."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    budget = float(p.get("dv_budget_mps", 1e-3))
    frac = float(p.get("dv_window_end_frac", 0.5))
    tol = float(p.get("dv_check_tol_mps", 1e-6))
    k = int(round(frac * (ctx.n_time - 1)))  # same closed window as the solver: nodes 0..k

    checks = []

    # 1) Total delta-v over nodes 0..k (sum of ||a_t||), against the requested budget.
    dv_norms = np.linalg.norm(ctx.a, axis=1)
    dv_first_half = float(np.sum(dv_norms[: k + 1]))
    checks.append(make_check(
        "first_half_total_dv",
        passed=dv_first_half <= budget + tol,
        value=dv_first_half * 1e3,
        limit=budget * 1e3,
        tol=tol * 1e3,
        worst_index=k,
        units="mm/s",
        detail=f"sum of ||a_t|| over nodes 0..{k} (inclusive) vs {budget * 1e3:g} mm/s",
    ))

    # 2) Pass-by: along-track position T is behind the target at the start and ahead at the end.
    T = ctx.rtn[:, 1]
    passes = bool(T[0] < 0.0 < T[-1])
    checks.append(make_check(
        "passes_target_along_track",
        passed=passes,
        value=float(T[-1]),
        limit=0.0,
        tol=0.0,
        worst_index=ctx.n_time - 1,
        units="m",
        detail=f"T at start {T[0]:.3f} m (must be < 0), at end {T[-1]:.3f} m (must be > 0)",
    ))

    # 3) Informational: closest approach to the target at the nodes (the scenario-wide keep-out
    #    separately requires >= 5 m up to 80% of the trajectory).
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks.append(make_check(
        "closest_node_range",
        passed=True,
        value=float(np.min(rng)),
        units="m",
        detail="minimum range to target at the nodes (informational)",
        informational=True,
    ))

    return checks

```

## Run 7

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The final run passes: the solve is `optimal` and every check is PASS, including the propellant rule and docking.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_share_dock/runs/propellant_share_dock-bce6f87b/t-d594c2/` (marked final in `final_run.json`)
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_share_dock-runs-propellant_share_dock-bce6f87b-t-d594c2/dashboard.html`

**Checks, as printed by the runner:**

| Check | Result | Limit |
|---|---|---|
| `propellant_before_mid_share` | ok, worst 0.72542 | ≥ 0.7 (tol 0.001) |
| `start_state_matches` | ok, 9.9e-09 m | 0 (tol 0.001 m) |
| `dock_end_state_matches` | ok, 8.1e-07 m | 0 (tol 0.001 m) |
| `dock_final_range` | ok, 8.3e-07 m | 0 (tol 0.001 m) |
| `scenario_keep_out` | ok, 14.82 m | ≥ 5 m (runtime) |
| `docks_at_end_not_early` | ok, 0 nodes | 0 |
| `scenario_keep_out_between_nodes` | informational, satisfied | not counted |

**Constraint and assumptions:**
- **Propellant rule:** the 50% node is k = round(0.5·74) = 37. The solver enforces the convex sufficient condition Σ_{t≥37}‖a_t‖ ≤ 0.3·D, where D is the total delta-v of a reference solve with no share rule. The validation checks the true ratio at ≥ 0.7 with tolerance 1e-3.
- **Reference:** D = 0.003060501490622682 m/s. Without the rule, only 58.6% of the delta-v is spent before the midpoint, so the rule is active.
- **Result:** the final run's total delta-v is 0.00334333 m/s, about 9% above the reference. This is the cost of the rule.
- **Docking:** I set the end state to `[0,0,0,0,0,0]` (target itself) instead of the pass-by default, since the requirement says to dock.
- **Start state:** left at the default `[0,-100,0,0,0,0]`, since the request gave no other start.
- **Label and mode:** I chose the label `propellant_share_dock` and create-new mode, since no source scenario was named.

**Reference run:** `runs/propellant_share_dock-aa4ae65e/t-02ab61/` (tag `reference`, not final). It shows the baseline's validation FAIL, which is expected.

**Scenario files** (in `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_share_dock/`): the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`. The propellant figure is `figs/propellant_share_before_mid.png`.

Nothing was committed, since commits were not requested.
```

`constraint_candidate_template_propellant_share_dock.py`:

```python
"""Scenario SCP file: propellant share rule for the propellant_share_dock scenario.

Rule: at least 70% of the total delta-v is spent before the 50% point of the trajectory.

Let k = round(0.5 * (n_time - 1)) (50% point, node k included in the 'after' window).
Let D = total delta-v of a reference solve with the same terminal state and no share rule
(read from case_params.json as reference_total_dv_mps; the reference is fuel-optimal, so any
feasible trajectory has total >= D).

Convex sufficient condition (rule r1):
    sum_{t=k}^{n-1} ||a[t]||  <=  (1 - 0.7) * D  =  0.3 * D
Since the total is >= D, the late share is <= 0.3 * D / total <= 0.3, i.e. at least 70% is
spent before node k. The validation checks the true ratio at the requested limit.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return the propellant share constraint (convex, one global constraint)."""
        n = self.n_time
        mid_frac = float(p.get("propellant_mid_frac", 0.5))
        mid_k = int(round(mid_frac * (n - 1)))
        min_before = float(p.get("propellant_before_mid_min_share", 0.7))
        late_share_max = 1.0 - min_before

        if not bool(p.get("enforce_propellant_share", True)):
            return []

        ref_dv = p.get("reference_total_dv_mps")
        if ref_dv is None:
            raise ValueError(
                "reference_total_dv_mps is missing: run the reference solve (enforce_propellant_share=false) "
                "and record its total delta-v in case_params.json"
            )
        cap = late_share_max * float(ref_dv)

        return [
            {
                "type": "convex",
                "label": "propellant_share_before_mid",
                # one global constraint over the late nodes, placed once at the midpoint index
                "trigger_condition": {"type": "indices", "indices": [mid_k]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[j]) for j in range(mid_k, n)) <= cap
                ],
            }
        ]

```

`validation_propellant_share_dock.py`:

```python
"""Validation for propellant_share_dock: propellant share before the 50% point, plus docking/start checks."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    mid_k = int(round(float(p.get("propellant_mid_frac", 0.5)) * (n - 1)))
    min_before = float(p.get("propellant_before_mid_min_share", 0.7))
    checks = []

    # 1) Propellant share: fraction of total delta-v spent on nodes before the 50% point (nodes 0..k-1).
    mag = np.linalg.norm(ctx.a, axis=1)
    total = float(mag.sum())
    before = float(mag[:mid_k].sum())
    share_before = before / total if total > 0 else 0.0
    tol_share = 1e-3  # unitless fraction
    checks.append(make_check(
        "propellant_before_mid_share",
        passed=bool(share_before >= min_before - tol_share),
        value=share_before,
        limit=min_before,
        tol=tol_share,
        units="fraction",
        detail=f"share of total dv before node {mid_k} (50% point); total dv {total:.6g} m/s",
    ))

    # 2) Start node equals the requested initial ROE state (rule r3). ROE in m, tol 1e-3 m.
    tol_state = 1e-3
    s0_ref = np.asarray(p.get("initial_state_roe"), dtype=float)
    start_err = float(np.max(np.abs(ctx.s[0] - s0_ref)))
    checks.append(make_check(
        "start_state_matches",
        passed=bool(start_err <= tol_state),
        value=start_err,
        limit=0.0,
        tol=tol_state,
        units="m",
        detail="max |s[0] - initial_state_roe|",
    ))

    # 3) Docking: last node equals the requested terminal ROE (zero = target), rule r3. ROE in m, tol 1e-3 m.
    sf_ref = np.asarray(p.get("default_final_state_roe"), dtype=float)
    end_err = float(np.max(np.abs(ctx.s[-1] - sf_ref)))
    checks.append(make_check(
        "dock_end_state_matches",
        passed=bool(end_err <= tol_state),
        value=end_err,
        limit=0.0,
        tol=tol_state,
        units="m",
        detail="max |s[-1] - default_final_state_roe|",
    ))

    # 4) Docked at the last node: RTN position magnitude at the final node.
    tol_pos = 1e-3  # m
    final_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check(
        "dock_final_range",
        passed=bool(final_range <= tol_pos),
        value=final_range,
        limit=0.0,
        tol=tol_pos,
        units="m",
        detail="range to target at the last node",
    ))

    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I created the scenario `end50m_ahead_late_dv40`, and its final run passes all checks. The final run is `runs/end50m_ahead_late_dv40-2fdfa26b/2`, and its dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end50m_ahead_late_dv40-runs-end50m_ahead_late_dv40-2fdfa26b-2/dashboard.html`. Git was not used.

**Result (final run, solve status `optimal`, 7 iterations, validation PASS)**

| Check | Worst value | Limit (tol) | Result |
|---|---|---|---|
| `first_node_is_start` | 1.9e-06 m (ROE) | 0 (0.01) | ok |
| `last_node_is_end` | 1.2e-07 m (ROE) | 0 (0.01) | ok |
| `end_50m_ahead` | T = 50 m at last node | 50 (1 m) | ok |
| `late_dv_share` | 0.3618 | 0.40 (0.001) | ok |
| `scenario_keep_out` | 5.06 m at step 48 | ≥ 5 m | ok |
| `scenario_keep_out_between_nodes` | informational | — | ok |

The late window carries 0.001529 m/s out of 0.004225 m/s total, which is 36.2%.

**Constraint math**
- Terminal state: ROE `[0, 50, 0, 0, 0, 0]`, so the chaser ends at T = +50 m, R = N = 0.
- Late window: nodes k0..74 inclusive, with k0 = round(0.75·74) = 56 (the horizon is `n_time = 75`).
- Share constraint (convex, solver): `Σ_{k=56}^{74} ||a_k|| ≤ 0.40·(1 − 0.005)·D_ref`.
- Validation: `Σ_{k=56}^{74} ||a_k|| / Σ_{k=0}^{74} ||a_k|| ≤ 0.40 + 0.001`.

**Decisions I made**
- **Share cap from a reference run.** I first solved the same terminal problem without the share constraint. That gave D_ref = 0.00384066 m/s, and it put 49.8% of the delta-v in the late window, so the 40% limit is binding. The cap is built from D_ref because every feasible trajectory has total delta-v ≥ D_ref. That guarantees the ratio is at most 0.398 in the solver, below the 40% limit.
- **Solver margin.** I added a 0.5% margin to the cap, so the solver targets 0.398·D_ref. This is a deliberate tightening, not a loosened check.
- **Terminal ROE changed.** The default final state is `[0, 100, 0, 0, 0, 0]`. I set it to `[0, 50, 0, 0, 0, 0]` because the requirement says 50 m ahead. The initial state is unchanged at `[0, -100, 0, 0, 0, 0]`.
- **Tolerances, chosen before results:** 1 m for the 50 m end position, 0.01 m for the endpoint ROE match, and 0.001 for the share ratio.
- **Reference run.** It is tagged `reference-no-share`, is not final, and its FAIL on the share check is expected because that constraint is off in that run.

**Files**: `case_params.json`, the constraint, validation, plotting and plot-config modules, and `README.md` under `OCP Gen Results/rpod-constraint-integration/scenarios/end50m_ahead_late_dv40/`. I did not modify any existing scenario or shared runtime file.

**Run history**: the first constrained run (`runs/end50m_ahead_late_dv40-2fdfa26b/1`) also passed with the same numbers. I re-ran it after writing the README so that the final run was built from the complete scenario, and the `/2` run is the one marked final.
```

`constraint_candidate_template_end50m_ahead_late_dv40.py`:

```python
"""Scenario SCP file: late delta-v share cap (the terminal 50 m-ahead state is the runtime's terminal state).

Requirement: delta-v used from 75% of the trajectory onward <= 40% of the total delta-v.

Math (RTN-free, on the impulsive actions a[k], |a| in m/s):
    k0      = round(late_start_frac * (n_time - 1))            (= 56 for n_time = 75; window nodes k0..n_time-1, inclusive)
    D_ref   = total delta-v of the reference run without this constraint (case_params reference_total_dv_mps)
    cap     = late_dv_share_max * (1 - solver_margin_frac) * D_ref
    solver: sum_{k=k0}^{n_time-1} ||a[k]||  <=  cap      (convex; sum of norms, one constraint at node k0)

Why this implies the requirement: every feasible trajectory has total delta-v >= D_ref (D_ref is the
unconstrained fuel-optimal minimum), so late / total <= cap / D_ref = 0.398 < 0.40. The validation
check tests the true ratio late / total <= 0.40.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """One convex constraint: the late-window delta-v sum is capped at a fraction of the reference total."""
        if not bool(p.get("enforce_late_dv_share", True)):
            # Reference run: terminal state only, no share constraint (used to measure D_ref).
            return []
        n = self.n_time
        k0 = int(round(float(p.get("late_start_frac", 0.75)) * (n - 1)))
        share_max = float(p.get("late_dv_share_max", 0.40))
        margin = float(p.get("solver_margin_frac", 0.005))
        d_ref = float(p["reference_total_dv_mps"])
        cap = share_max * (1.0 - margin) * d_ref

        return [
            {
                "type": "convex",
                "label": "late_dv_share_cap",
                "trigger_condition": {"type": "indices", "indices": [k0]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[k]) for k in range(k0, n)) <= cap
                ],
            }
        ]

```

`validation_end50m_ahead_late_dv40.py`:

```python
"""Validation: end state 50 m ahead, late delta-v share, and endpoint sanity checks."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    start_s = np.asarray(p["initial_state_roe"], dtype=float)
    end_s = np.asarray(p["default_final_state_roe"], dtype=float)
    state_tol = float(p.get("state_tol", 0.01))

    # Endpoint sanity (solver state equals the requested start and end).
    err0 = float(np.max(np.abs(ctx.s[0] - start_s)))
    checks.append(make_check("first_node_is_start", err0 <= state_tol, value=err0, limit=0.0,
                             tol=state_tol, units="m (ROE)", detail="max |s[0] - initial_state_roe|"))
    errn = float(np.max(np.abs(ctx.s[-1] - end_s)))
    checks.append(make_check("last_node_is_end", errn <= state_tol, value=errn, limit=0.0,
                             tol=state_tol, units="m (ROE)", detail="max |s[-1] - default_final_state_roe|"))

    # 50 m ahead of the target at the final node (along-track T, target at origin).
    target = float(p.get("end_ahead_m", 50.0))
    tol = float(p.get("end_ahead_tol_m", 1.0))
    t_end = float(ctx.pos[-1, 1])
    checks.append(make_check("end_50m_ahead", abs(t_end - target) <= tol, value=t_end, limit=target,
                             tol=tol, units="m", detail="along-track T of the chaser at the last node"))

    if p.get("enforce_late_dv_share", True):
        k0 = int(round(float(p.get("late_start_frac", 0.75)) * (n - 1)))
        share_max = float(p.get("late_dv_share_max", 0.40))
        share_tol = float(p.get("share_tol", 0.001))
        a_norm = np.linalg.norm(ctx.a, axis=1)
        total = float(a_norm.sum())
        late = float(a_norm[k0:].sum())
        ratio = late / total if total > 0 else 0.0
        checks.append(make_check(
            "late_dv_share", ratio <= share_max + share_tol, value=ratio, limit=share_max, tol=share_tol,
            units="fraction of total dv",
            detail=f"sum |a| nodes {k0}..{n - 1} = {late:.4g} m/s over total {total:.4g} m/s",
        ))

    return checks

```

## Run 9

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal_inaccurate

## Run 14

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
