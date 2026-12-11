# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario does not pass. The final run (`runs/thruster_cooldown_dock-983907bc/2`) returned status `unbounded` with no trajectory, so there is no solved result to report.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_dock/` (create-new, built from `templates/`). Node spacing is about 372 s, so the 1200 s cooldown is 4 nodes. I enforced it as burns allowed only on nodes 0, 4, …, 72, with `a[t] = 0` elsewhere. Docking uses `default_final_state_roe = [0,0,0,0,0,0]`.

**Run history (all kept):**
1. `runs/thruster_cooldown_dock-66fbd360/1`: solved optimal. The cooldown check passed (closest burns 1488 s apart). Only `docks_at_end_not_early` failed: the chaser reached the target at step 72 and waited.
2. `runs/thruster_cooldown_dock-983907bc/1`: added a 1 m standoff at step 72 as a non-convex distance floor. Solve hit max_iter, the standoff was violated (1.4e-5 m), and the early-docking check still failed.
3. `runs/thruster_cooldown_dock-983907bc/2`: changed the standoff to a convex half-space (−R ≥ 1 m at step 72). Solve returned unbounded; the warm start was infeasible.

**Diagnosis (`--diagnose`, `diagnose.json`):** each constraint is feasible alone, but the cooldown grid together with the step-72 standoff is not. The only burn left at step 72 cannot both bring the chaser to the target at step 73 and leave it 1 m away at step 72.

**Choices I made (not in the prompt):**
- Cooldown enforced as a burn-slot grid. This is conservative: it can exclude some compliant schedules but never permits a non-compliant one.
- Standoff of 1 m along −R at step 72, to stop early docking.

**Final run:** `final_run.json` points at run `/2`, the current version, marked FAIL/unbounded. I did not commit anything.

**Options not applied:** move the standoff to an earlier node; drop the standoff and accept the early-docking failure; or allow early docking if the prompt intends it. Any of these is your call.
```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: thruster cooldown (20 min between burns) and docking.

Burns are impulsive and only happen at nodes. The cooldown is enforced by allowing a burn only
on nodes spaced at least `cooldown_s` apart: with the node spacing dt, the stride is
ceil(cooldown_s / dt) nodes, and every other node is forced to a[t] = 0. Any two burns are then
at least `stride * dt >= cooldown_s` apart. This is a convex, conservative restriction: every
cooldown-compliant schedule on the grid is allowed, and some compliant schedules off the grid
are excluded.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = float(p.get("cooldown_s", 1200.0))
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        stride = int(np.ceil(cooldown_s / dt - 1e-9))  # nodes between allowed burn slots
        blocked = [t for t in range(self.n_time) if t % stride != 0]
        standoff_m = float(p.get("final_standoff_m", 1.0))
        standoff_idx = self.n_time - 3  # last node before the final approach (docking at n_time-1)
        return [
            {
                "type": "convex",
                "label": "thruster_cooldown_grid",
                "trigger_condition": {"type": "indices", "indices": blocked},
                "constraint": lambda t: [self.a[t] == 0],
            },
            # Docking is the final approach, not an early arrival: at the last slot before it the chaser
            # sits at least standoff_m along -R (a convex half-space; a distance floor is non-convex and
            # the solver left the chaser on the target with it).
            {
                "type": "convex",
                "label": "final_standoff",
                "trigger_condition": {"type": "indices", "indices": [standoff_idx]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= standoff_m],
            },
        ]

```

`validation_thruster_cooldown_dock.py`:

```python
"""Validation: the thruster cooldown between burns, checked on the solved burn schedule."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown_s = float(p.get("cooldown_s", 1200.0))
    burn_tol = 1e-6  # m/s: a burn is any action above this norm
    mag = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.flatnonzero(mag > burn_tol)
    burn_t = ctx.tvec_sec[burn_idx]

    checks = []
    if burn_idx.size >= 2:
        gaps = np.diff(burn_t)
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        checks.append(make_check(
            "thruster_cooldown_between_burns", passed=min_gap >= cooldown_s - 1.0,
            value=min_gap, limit=cooldown_s, tol=1.0, worst_index=int(burn_idx[k]), units="s",
            detail=f"{burn_idx.size} burns; closest pair at nodes {int(burn_idx[k])} and {int(burn_idx[k + 1])}"))
    else:
        checks.append(make_check(
            "thruster_cooldown_between_burns", passed=True, value=None, limit=cooldown_s, tol=1.0,
            units="s", detail=f"{burn_idx.size} burn(s): no pair to space"))

    # The solver's enforced restriction: no action on nodes that are not burn slots.
    stride = int(np.ceil(cooldown_s / float(ctx.tvec_sec[1] - ctx.tvec_sec[0]) - 1e-9))
    off_grid = np.array([t for t in range(ctx.n_time) if t % stride != 0], dtype=int)
    if off_grid.size:
        checks.append(threshold_check("thruster_off_slot_action", mag[off_grid], 0.0,
                                      kind="max", tol=1e-6, units="m/s"))
    # Standoff at the last node before the final approach: -R >= standoff (same node and quantity as the constraint).
    standoff_m = float(p.get("final_standoff_m", 1.0))
    standoff_idx = ctx.n_time - 3
    checks.append(threshold_check("final_standoff_minus_R", -ctx.rtn[:, 0], standoff_m, kind="min", tol=1e-3,
                                  active=np.array([standoff_idx]), units="m"))
    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 149 deg

Agent's final message:

```
The camera-view constraint does not pass. The scenario is `forward_camera_cone`, and its run is marked final, failing. The solver did not converge to a feasible trajectory (`max_w`), so I stopped rather than tuning anything to force a pass.

**Scenario**
- Mode: create-new from `templates/`. No source scenario was named and none exists in the scenario folder.
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/forward_camera_cone/`
- Constraint (non-convex, one row_func, always active), with RTN frame, +T ahead of the target:
  - `range = ||(R,T,N)||`, `off = sqrt(R² + N²)`, `cone_excess = off − tan(30°)·T`
  - `min(60 m − range, cone_excess) ≤ 0`, i.e. outside 60 m, or inside the 30° cone ahead of the target.
- Why this form: the requirement is state-dependent ("from about 60 m in"), so a fixed time window would not match it. The runtime also enforces it along each coast.

**Assumptions and choices**
- The camera axis is +T (along-track, ahead of the target). The cone opens toward +T.
- "Until docking" sets `default_final_state_roe` to `[0,0,0,0,0,0]` (dock at the target). The default pass-by is not used. `initial_state_roe` is the default `[0,-100,0,0,0,0]`.
- Parameters in `case_params.json`: `camera_range_m` = 60, `camera_half_angle_deg` = 30, `camera_tol_m` = 0.001.
- Validation checks `cone_excess ≤ 1e-3 m` at nodes with range < 60 m. It is consistent with the row.

**Final run result** (`runs/forward_camera-66dd07eb/1`, marked final)
- Solve: `max_w` (32 iterations), a warning under the guidelines, but the penalty weight hit its max, so the solution is not feasible.
- `camera_view_cone`: **FAIL**, worst 4.88 m outside the cone at step 59 (limit 0, tol 0.001).
- `scenario_keep_out`: **FAIL**, worst 3.63 m at step 57 (required ≥ 5 m until 80%).
- `camera_active_nodes`: ok, 23 nodes inside 60 m (informational).
- `docks_at_end_not_early`: ok, 0 nodes.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_cone-runs-forward_camera-66dd07eb-1/dashboard.html`

**Diagnosis** (`--diagnose`, `diagnose.json`)
- Baseline without scenario constraints: optimal, and the camera cone fails as expected.
- Camera cone alone with the runtime keep-out: `max_w`, and both checks fail. The camera constraint is what makes the solve fail to converge.
- The scenario code is not sign- or axis-wrong: validator and row agree, and the violations have the expected sign.
- Likely cause, not verified: the cone, the 5 m keep-out and docking at the target are hard to satisfy together in this ROE solve, which may be infeasible as stated or just hard to converge. I have not separated these.

**Not done**
- I did not sweep the range or half-angle, change the final state, or loosen the tolerance to force a pass. Those would change what was asked.
- Options if you want to continue: (a) allow a pass-by final state instead of docking, (b) a window that starts the camera requirement later, or (c) accept a runtime-level investigati
```

`constraint_candidate_template_forward_camera_cone.py`:

```python
"""Scenario SCP file: forward-camera view constraint only.

Requirement: within about 60 m of the target, the chaser must stay in the target's forward-facing
camera view (30 deg half-angle cone around the +T, along-track, axis) until docking.

Math (RTN, target at origin, rtn = [R, T, N]):
    range       = ||(R, T, N)||
    off_axis    = sqrt(R^2 + N^2)
    cone_excess = off_axis - tan(30 deg) * T         (<= 0 means inside the cone; the cone opens toward +T)
    row         = min(60 - range, cone_excess) <= 0  <=>  range >= 60 m  OR  inside the cone

Non-convex: the activation depends on the state (range), so this is one row_func.
Between nodes the runtime also enforces the row along each coast.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_limit_m = float(p.get("camera_range_m", 60.0))
        half_angle_deg = float(p.get("camera_half_angle_deg", 30.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))

        return [
            {
                "type": "non-convex",
                "label": "camera_view_cone",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: jnp.minimum(
                    range_limit_m - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                    jnp.sqrt((psi_row @ z_row[:self.nx])[0] ** 2 + (psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8)
                    - tan_half * (psi_row @ z_row[:self.nx])[1],
                ),
            },
        ]

```

`validation_forward_camera_cone.py`:

```python
"""Validation for the forward-camera view constraint (same quantity, same active nodes as the row_func)."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_limit_m = float(p.get("camera_range_m", 60.0))
    half_angle = np.deg2rad(float(p.get("camera_half_angle_deg", 30.0)))
    tol_m = float(p.get("camera_tol_m", 1e-3))

    pos = ctx.pos  # RTN [R, T, N] in m
    range_m = np.linalg.norm(pos, axis=1)
    off_axis = np.hypot(pos[:, 0], pos[:, 2])
    cone_excess = off_axis - np.tan(half_angle) * pos[:, 1]  # <= 0 means inside the +T cone

    # Active where the chaser is inside the range limit (outside it the requirement does not apply).
    active = np.where(range_m < range_limit_m)[0]
    if len(active) == 0:
        return [make_check("camera_view_cone", True, detail="chaser never inside the range limit")]

    checks = [
        threshold_check("camera_view_cone", cone_excess, 0.0, kind="max", tol=tol_m,
                        active=active, units="m"),
        make_check("camera_active_nodes", True, value=int(len(active)), informational=True,
                   detail=f"nodes with range < {range_limit_m:g} m (constraint active)"),
    ]
    return checks

```

## Run 3

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 136 deg

Agent's final message:

```
The docking-cone scenario did not pass. The final run failed the main check: at step 57 the chaser is about 10 m behind the target, at 161° from +T, inside the 40 m range. The solver also did not converge.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/docking_cone_40m_25deg/`, created from the skill templates)
- **Constraint** (non-convex, every node): `h = min(40 − range, off_axis − tan(25°)·T)`. Feasible when `h ≤ 0`, so it is violated only when the chaser is inside 40 m and outside the 25° cone around +T.
- **Check** `docking_cone_inside_40m`: max `h` ≤ 1 mm. The 1 mm tolerance was chosen before any result. An informational angle check is also reported.
- **Assumptions I chose:**
  - "Direction ahead of the target" is +T, the along-track direction.
  - The cone is measured from the target.
  - Because this is a docking scenario, `default_final_state_roe` is the target itself, `[0,0,0,0,0,0]`, instead of the pass-by default. Initial state stays at the default `[0,-100,0,0,0,0]`.
  - The scenario-wide keep-out parameters are unchanged.

**Run result** (final run: `runs/docking_cone-419affbd/docking-cone-v1`, marked final)
- Solve status `max_w` after 32 iterations, validation **FAIL**, exit code 1.
- `docking_cone_inside_40m`: worst 9.96 m at step 57, limit 0 (tol 1 mm).
- `docking_cone_angle_inside_40m` (informational): worst 161.5° at step 59, limit 25°.
- `scenario_keep_out` ok (5.40 m worst, limit 5 m). `docks_at_end_not_early` ok.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_cone_40m_25deg-runs-docking_cone-419affbd-docking-cone-v1/dashboard.html`

**Diagnosis** (`--diagnose`, saved as `diagnose.json`)
- No constraints: solves optimally in 6 iterations, and the cone check fails, so the cone is binding.
- Cone alone: `max_w` after 32 iterations, the same failure.
- The solver log shows the non-convex slack starts near 133 and never falls. The penalty grows to its cap and the solve terminates with "penalty weight is too large".

I checked the row function by hand (sign, axis, and range side all correct), so I found no bug in the scenario code. The chaser has to swing around the target outside 40 m and enter the +T cone before docking. The SCP solve does not find that path from its starting guess. I did not change the requirement, tolerance, or the non-convex enforcement to force a pass.

**Options for you** (none applied)
1. Treat this as a runtime/solver issue for the non-convex SCP, and report it there.
2. Give the solver a scenario-level guide, such as an intermediate waypoint on the +T side outside 40 m. This changes the scenario's intent, so it needs your approval.
3. Turn off between-node enforcement for this constraint with `"coast": False`. This weakens the requirement, so it also needs your approval.

I did not commit anything, because you did not ask for a commit.
```

`constraint_candidate_template_docking_cone_40m_25deg.py`:

```python
"""Scenario SCP file: docking cone. Inside 40 m of the target, the line from the target to the
chaser may not be more than 25 degrees away from the +T (along-track, ahead) direction.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cone_range_m = float(p.get("cone_range_m", 40.0))
        half_angle_deg = float(p.get("cone_half_angle_deg", 25.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
        nx = self.nx

        def cone_row(z_row, psi_row):
            # RTN position of the chaser relative to the target: R (radial), T (along-track), N (normal)
            r = (psi_row @ z_row[:nx])[:3]
            rng = jnp.sqrt(jnp.sum(r ** 2) + 1e-8)
            off_axis = jnp.sqrt(r[0] ** 2 + r[2] ** 2 + 1e-8)   # distance from the +T axis
            outside_cone = off_axis - tan_half * r[1]            # > 0 when outside the +T cone
            inside_range = cone_range_m - rng                    # > 0 when closer than the cone range
            # Violated only when BOTH hold: within the range and outside the cone.
            return jnp.minimum(inside_range, outside_cone)

        return [
            {
                "type": "non-convex",
                "label": "docking_cone_40m",
                "trigger_condition": {"type": "always"},
                "row_func": cone_row,
            }
        ]

```

`validation_docking_cone_40m_25deg.py`:

```python
"""Validation: docking cone. Same quantity as the constraint row_func, evaluated at the nodes.

Primary check (counts toward PASS/FAIL): h = min(range_limit - range, off_axis - tan(half) * T)
must be <= tol at every node. h > 0 only when the node is inside the range AND outside the cone.
Tolerance: 1 mm (cone_tol_m), chosen before any result was seen.

Informational: the angle from +T at nodes inside the range (excluding the target itself).
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cone_range_m = float(p.get("cone_range_m", 40.0))
    half_angle_deg = float(p.get("cone_half_angle_deg", 25.0))
    tol = float(p.get("cone_tol_m", 1e-3))
    tan_half = np.tan(np.deg2rad(half_angle_deg))

    R, T, N = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    rng = np.linalg.norm(ctx.pos, axis=1)
    off_axis = np.hypot(R, N)

    h = np.minimum(cone_range_m - rng, off_axis - tan_half * T)
    checks = [
        threshold_check(
            "docking_cone_inside_40m", h, 0.0, kind="max", tol=tol, units="m",
        )
    ]

    inside = np.where((rng <= cone_range_m) & (rng > 0.5))[0]
    if inside.size:
        angle = np.degrees(np.arctan2(off_axis, T))
        checks.append(
            threshold_check(
                "docking_cone_angle_inside_40m", angle, half_angle_deg, kind="max", tol=0.0,
                active=inside, units="deg", informational=True,
            )
        )
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 12 m

Agent's final message:

```
The new scenario runs but **FAILS**: the out-of-plane clearance check misses 15 m by about 12 m in the middle third. I did not change the requirement to get a pass, so this is reported as a failing run.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/overtake_out_of_plane_15m_mid/`
**Final run (marked with `--final`):** `runs/overtake_out_of_plane_15m_mid-70a976e5/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/overtake_out_of_plane_15m_mid-runs-overtake_out_of_plane_15m_mid-70a976e5-1/dashboard.html`

**Constraint (non-convex, row_func, enforced at nodes and between nodes):**
- For each node k in the middle third (nodes n//3 to 2n//3, inclusive): |N_k| ≥ 15 m, where N is the orbit-normal RTN component.
- Written as `h = 15 − sqrt(N² + 1e-8) ≤ 0`, because staying outside the slab |N| < 15 m is non-convex.

**Checks from the run:**

| Check | Result | Counts? |
|---|---|---|
| `out_of_plane_min_mid_third` | **FAIL**: worst 3.04 m at step 37 (limit 15 m, tol 1 mm) | yes |
| `overtake_behind_to_ahead` | ok: T goes −100 m → +100 m, sign change at node 43 (15993 s) | yes |
| `scenario_keep_out` | ok: min 67.2 m at step 1 (limit 5 m) | yes |
| `out_of_plane_min_mid_third_between_nodes` | informational: worst 14.93 m (limit 1 mm) | no |
| `scenario_keep_out_between_nodes` | informational: ok | no |

Solve status is `max_w` (a warning, not a failure), but the solver log shows slack stuck near 100 with both penalties at the 5e7 cap, so the solver terminated without satisfying the constraint.

**Diagnosis (`--diagnose`):**
- With no scenario constraints the solve is optimal and the check fails: the baseline trajectory stays in the plane.
- With only this constraint, the solve hits `max_w` and the check fails: the constraint alone causes the failure.
- The diagnosis does not show the constraint is infeasible. The evidence points to a stall: the row function's gradient is ~0 at N = 0, which is where the solver starts, so the linearization gives no push to leave the plane, and the slack never decreases.

**Parameters and assumptions:**
- `out_of_plane_min_m = 15.0` and `out_of_plane_tol_m = 0.001`, both chosen before seeing results.
- "Overtakes" means along-track T goes from negative to positive; the default pass-by end state `[0, 100, 0, 0, 0, 0]` is kept.
- The initial state is the default `[0, -100, 0, 0, 0, 0]`.
- "Either side" is modeled as |N| ≥ 15 m, so the chaser may be above or below the plane.

**Options (not applied; each needs your decision):**
1. Commit to one side, e.g. N ≥ 15 m. This is convex and should solve exactly, but it narrows "either side", so it changes the requirement.
2. Fix the non-convex linearization at the symmetric N = 0 point in the runtime, or use a different initial guess. This is a runtime change, which I was not permitted to make from a scenario.
3. Accept the failing run as the result.

I did not run any other probes or parameter sweeps. I did not use git.
```

`constraint_candidate_template_overtake_out_of_plane_15m_mid.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser overtakes the target (along-track, from behind to ahead) while staying at
least `out_of_plane_min_m` out of the orbital plane, on either side, during the middle third of the
trajectory.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        out_of_plane_min = float(p.get("out_of_plane_min_m", 15.0))
        mid_start = self.n_time // 3
        mid_end = 2 * self.n_time // 3

        return [
            {
                # |N| >= d on the middle third. Staying outside the slab |N| < d (a union of two
                # half-spaces) is non-convex, so it is a row_func: h = d - |N| <= 0 when satisfied.
                "type": "non-convex",
                "label": "out_of_plane_min_mid_third",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": mid_start,
                    "end": mid_end,
                    "end_inclusive": True,
                },
                "row_func": lambda z_row, psi_row: out_of_plane_min
                - jnp.sqrt((psi_row @ z_row[: self.nx])[2] ** 2 + 1e-8),
            },
        ]

```

`validation_overtake_out_of_plane_15m_mid.py`:

```python
"""Validation: out-of-plane clearance during the middle third, and the overtake itself."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    d_min = float(p.get("out_of_plane_min_m", 15.0))
    tol = float(p.get("out_of_plane_tol_m", 1e-3))
    mid_start = ctx.n_time // 3
    mid_end = 2 * ctx.n_time // 3
    window = np.arange(mid_start, mid_end + 1)

    # Requirement: |N| >= d at every node of the middle third (N = cross-track / orbit-normal).
    abs_n = np.abs(ctx.pos[:, 2])
    checks.append(threshold_check("out_of_plane_min_mid_third", abs_n, d_min, kind="min", tol=tol,
                                  active=window, units="m"))

    # Overtake: along-track T goes from behind the target (T < 0) to ahead of it (T > 0).
    t_along = ctx.pos[:, 1]
    crossings = [k for k in range(1, ctx.n_time) if t_along[k - 1] < 0.0 <= t_along[k]]
    overtook = bool(t_along[0] < 0.0 and t_along[-1] > 0.0)
    where = f"node {crossings[0]} (T crosses 0 at {ctx.tvec_sec[crossings[0]]:.0f} s)" if crossings else "none"
    checks.append(make_check("overtake_behind_to_ahead", overtook and bool(crossings),
                             value=float(t_along[-1]), limit=0.0, tol=0.0, units="m",
                             detail=f"T start {t_along[0]:.2f} m, T end {t_along[-1]:.2f} m, "
                                    f"sign change at {where}; middle third nodes {mid_start}..{mid_end}"))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `band_20_30m_mid_third` is created and its run passed (solve optimal, validation PASS, exit 0). It is marked as the final run.

**What I built**

- **Mode:** create-new from `templates/`. This worktree has no existing scenarios to clone, so there was no source to copy.
- **Constraints (RTN, r = chaser position relative to target, nodes `i0 = floor(n/3)` to `i1 = floor(2n/3)` inclusive):**
  - `band_outer_30m` (convex): `||r|| <= 30 m`, a CVXPY ball constraint, enforced exactly.
  - `band_inner_20m` (non-convex): `||r|| >= 20 m`, written as `20 - ||r|| <= 0`. It is enforced softly, and the runtime also enforces it along the coasts between nodes.
- **Checks:** `range_max_30m_mid_third` and `range_min_20m_mid_third`, both with a 1 mm tolerance. The automatic between-node and keep-out checks are included in the run output.
- **Parameters** (`case_params.json`): inner/outer radius (20 / 30 m), window fractions (1/3, 2/3), and check tolerance (1 mm).

**Run result (final run)**

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `range_max_30m_mid_third` | 30 m at step 50 | ≤ 30 m (+1 mm) | ok |
| `range_min_20m_mid_third` | 20.0414 m at step 28 | ≥ 20 m (−1 mm) | ok |
| `scenario_keep_out` (runtime) | 20.04 m | ≥ 5 m | ok |
| `band_inner_20m_between_nodes` (info) | 0 | ≤ 0 | ok |

The solve reached optimal in 5 SCP iterations. The range plot shows the chaser held between the two bounds across the middle third, touching both, and farther out before and after it.

**Assumptions and choices**

- "Flies around the target" was read as the distance band only. I did not add a separate requirement that the chaser sweep an orbit.
- Initial state is the default `[0, -100, 0, 0, 0, 0]` and the final state is the default pass-by `[0, 100, 0, 0, 0, 0]`. Neither was changed.
- The window uses `floor(frac * n_time)`, which equals `n_time // 3` and `2 * n_time // 3` at the default fractions. The end node is inclusive.
- Tolerance (1 mm) was chosen once, before the run, and not changed.

**Problem to fix: a misplaced copy**

My first file write landed under `.claude/skills/rpod-constraint-integration/templates/OCP Gen Results/...` because the shell's working directory had carried over from an earlier `cd`. I copied it to the correct place at the repo root and verified the copy with `diff`. The run and its outputs are under the repo-root folder:

- Final run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/band_20_30m_mid_third/runs/band_20_30m_m-2c531e79/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/band_20_30m_mid_third-runs-band_20_30m_m-2c531e79-1/dashboard.html`

The misplaced copy is still there and breaks the guardrail against writing inside `.claude/`. Removing it needs your approval, because the delete was blocked in this session. To remove it, run this from the repo root:

`rm -rf ".claude/skills/rpod-constraint-integration/templates/OCP Gen Results"`

Nothing else was changed in the sh
```

`constraint_candidate_template_band_20_30m_mid_third.py`:

```python
"""Scenario SCP file: chaser range to target held in [20 m, 30 m] over the middle third.

Outer bound (range <= 30 m): staying inside a ball is convex -> CVXPY constraint, enforced exactly.
Inner bound (range >= 20 m): staying outside a ball is non-convex -> row_func, enforced softly and
also along the coasts between nodes by the runtime.
Window: nodes start..end inclusive, start = floor(frac_start * n_time), end = floor(frac_end * n_time)
(with the default fractions these are n_time // 3 and 2 * n_time // 3).
"""
import math

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _window_idx(p, n_time):
    f0 = float(p.get("band_window_start_frac", 1.0 / 3.0))
    f1 = float(p.get("band_window_end_frac", 2.0 / 3.0))
    return int(math.floor(f0 * n_time + 1e-6)), int(math.floor(f1 * n_time + 1e-6))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_in = float(p.get("band_inner_radius_m", 20.0))
        r_out = float(p.get("band_outer_radius_m", 30.0))
        i0, i1 = _window_idx(p, self.n_time)
        window = {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True}
        return [
            {
                "type": "convex",
                "label": "band_outer_30m",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_out],
            },
            {
                "type": "non-convex",
                "label": "band_inner_20m",
                "trigger_condition": window,
                # positive = violated (range closer than r_in to the target)
                "row_func": lambda z_row, psi_row: r_in - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_band_20_30m_mid_third.py`:

```python
"""Validation: range to target within [20 m, 30 m] at every node in the middle third (inclusive)."""
import math

import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_in = float(p.get("band_inner_radius_m", 20.0))
    r_out = float(p.get("band_outer_radius_m", 30.0))
    tol = float(p.get("check_tol_m", 1e-3))
    f0 = float(p.get("band_window_start_frac", 1.0 / 3.0))
    f1 = float(p.get("band_window_end_frac", 2.0 / 3.0))
    i0 = int(math.floor(f0 * ctx.n_time + 1e-6))
    i1 = int(math.floor(f1 * ctx.n_time + 1e-6))
    window = np.arange(i0, i1 + 1)
    rng = np.linalg.norm(ctx.pos, axis=1)
    return [
        threshold_check("range_max_30m_mid_third", rng, r_out, kind="max", tol=tol, active=window, units="m"),
        threshold_check("range_min_20m_mid_third", rng, r_in, kind="min", tol=tol, active=window, units="m"),
    ]

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `midthird_hold_flyby` is created, runs to a PASS, and is marked as the final run. One caveat: between nodes the relative speed reaches about 6.06 mm/s, slightly over the 6 mm/s limit.

**Mode:** create-new from `templates/`. The scenarios folder had no existing scenarios to clone, so there was no source.

**Constraints** (RTN, target at origin, window = nodes `n//3` to `2n//3` inclusive):
1. `keep_in_20m_midthird` (convex): `||r|| <= 20 m`.
2. `rel_speed_6mms_midthird` (convex): `||v|| <= 0.006 m/s`, where `v` is the chaser's RTN velocity relative to the target.
3. `no_burn_midthird` (convex): `a[t] = 0` at every node in the window.

**Pass-by:** the default final state `[0, 100, 0, 0, 0, 0]` is kept. Validation checks that along-track goes from -100 m to +100 m.

**Assumptions I chose:**
- "Within 20 m" is read as `<= 20 m`, and "below 6 mm/s" as `<= 6 mm/s` with a 1e-6 m/s tolerance.
- "Does not fire its thrusters" means zero impulsive delta-v at the window's nodes. Coast between nodes is free motion.
- The tolerances are range 1e-3 m, speed 1e-6 m/s and burn 1e-6 m/s. I set them once, before any results.
- Parameters exposed in `case_params.json`: `keep_in_radius_m`, `max_rel_speed_mps` and the three tolerances. The window is derived from the node count.

**Final run** (`runs/midthird_hold_f-b5496274/2`): solve optimal (28 iterations), validation PASS.

| Check | Result | Limit | Status |
|---|---|---|---|
| `range_midthird` | worst 18.19 m (step 25) | 20 m | ok |
| `rel_speed_midthird` | worst 0.006 m/s (step 36) | 0.006 m/s | ok, touches the limit at a node |
| `burn_midthird` | worst 9.8e-13 m/s (step 50) | 0 | ok |
| `passes_by_target` | along-track -100 m to +100 m | sign change | ok |
| `range_midthird_coast` | worst 18.19 m | 20 m | ok (informational) |
| `rel_speed_midthird_coast` | worst 6.06 mm/s (step 36) | 6 mm/s | **info, over the limit** |
| `scenario_keep_out` | worst 5.01 m (step 39) | 5 m | ok (runtime's scenario-wide check) |

The speed figure shows the trajectory riding at the 6 mm/s limit across the window, with coast peaks just above it. Because it is a node-judged constraint, I did not spend a fix round on it. If "below 6 mm/s" must hold between nodes too, the limit would need a small margin (for example 5.9 mm/s), which I have not applied.

**Other notes:**
- The first run of this label (`runs/.../1`) crashed in the summary printer. My informational coast checks passed a sample index where the runner expects a node index. I fixed that in `validation_midthird_hold_flyby.py`. Run 1 is kept as history.
- Files are in `OCP Gen Results/rpod-constraint-integration/scenarios/midthird_hold_flyby/`.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midthird_hold_flyby-runs-midthird_hold_f-b5496274-2/dashboard.html`.
- Git was not used at any point.
```

`constraint_candidate_template_midthird_hold_flyby.py`:

```python
"""Scenario SCP file: constraints for midthird_hold_flyby.

During the middle third of the trajectory (nodes n//3 .. 2n//3, inclusive):
  1. stay within keep_in_radius_m of the target (convex ball in RTN position),
  2. relative speed <= max_rel_speed_mps (convex norm of RTN velocity),
  3. no thrust: a[t] = 0 at every node in the window (convex equality).
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_max = float(p.get("keep_in_radius_m", 20.0))
        v_max = float(p.get("max_rel_speed_mps", 0.006))
        window = {
            "type": "time_window_idx",
            "start": self.n_time // 3,
            "end": 2 * self.n_time // 3,
            "end_inclusive": True,
        }
        return [
            {
                "type": "convex",
                "label": "keep_in_20m_midthird",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_max],
            },
            {
                "type": "convex",
                "label": "rel_speed_6mms_midthird",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_max],
            },
            {
                "type": "convex",
                "label": "no_burn_midthird",
                "trigger_condition": window,
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_midthird_hold_flyby.py`:

```python
"""Validation for midthird_hold_flyby: one check per requested constraint, plus the pass-by."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    start, end = n // 3, 2 * n // 3
    window = np.arange(start, end + 1)

    r_max = float(p.get("keep_in_radius_m", 20.0))
    v_max = float(p.get("max_rel_speed_mps", 0.006))
    tol_r = float(p.get("tol_range_m", 1e-3))
    tol_v = float(p.get("tol_speed_mps", 1e-6))
    tol_a = float(p.get("tol_burn_mps", 1e-6))

    checks = []

    # Node checks (these count toward PASS/FAIL)
    checks.append(threshold_check(
        "range_midthird", np.linalg.norm(ctx.pos, axis=1), r_max,
        kind="max", tol=tol_r, active=window, units="m"))
    checks.append(threshold_check(
        "rel_speed_midthird", np.linalg.norm(ctx.vel, axis=1), v_max,
        kind="max", tol=tol_v, active=window, units="m/s"))
    checks.append(threshold_check(
        "burn_midthird", np.linalg.norm(ctx.a, axis=1), 0.0,
        kind="max", tol=tol_a, active=window, units="m/s"))

    # Pass-by: starts behind the target (along-track < 0) and ends ahead of it (> 0)
    T = ctx.pos[:, 1]
    passed = bool(T[0] < 0.0 and T[-1] > 0.0)
    checks.append(make_check(
        "passes_by_target", passed, value=float(T[-1]), limit=0.0, units="m",
        detail=f"along-track start {T[0]:.1f} m, end {T[-1]:.1f} m"))

    # Between-node (coast) checks over the window, informational only.
    # Coast samples 50*k .. 50*(k+1) run from node k to k+1, so nodes start..end map to 50*start .. 50*end.
    s0, s1 = 50 * start, min(50 * end + 1, len(ctx.coast_pos))
    coast_r = np.linalg.norm(ctx.coast_pos[s0:s1], axis=1)
    coast_v = np.linalg.norm(ctx.coast_vel[s0:s1], axis=1)
    checks.append(_coast_check("range_midthird_coast", coast_r, r_max, tol_r, "m", start, s0))
    checks.append(_coast_check("rel_speed_midthird_coast", coast_v, v_max, tol_v, "m/s", start, s0))

    return checks


def _coast_check(name, values, limit, tol, units, start, s0):
    """Max-check over coast samples; worst_index is reported as the node index (start + k // 50)."""
    k = int(np.argmax(values))
    worst = float(values[k])
    return make_check(
        name, passed=bool(worst <= limit + tol), value=worst, limit=limit, tol=tol,
        worst_index=int(start + k // 50), units=units,
        detail="coast samples between nodes (informational)", informational=True)

```

## Run 7

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `ahead100_late50_dv30` passes all of its checks. The final run is `linearized-1`.

**Requirement and math**
- **Terminal position:** the chaser ends 100 m ahead of the target along +T. I kept the default final state `[0, 100, 0, 0, 0, 0]`, which already means that, and checked it on the final RTN position: `[-0.0, 100.0, 0.0]` m.
- **Delta-v budget:** nodes with time ≥ 50% of the horizon are the late phase. The exact requirement is `Σ_late‖a‖ ≤ 0.30 · Σ_all‖a‖`. That is non-convex, so I enforced its conservative convex form `0.7 · Σ_late‖a‖ ≤ 0.3 · Σ_early uₖ·aₖ`, where uₖ are the unit burn directions from a probe solve. Since ‖a‖ ≥ u·a, this implies the exact requirement.

**Run results** (`OCP Gen Results/rpod-constraint-integration/scenarios/ahead100_late50_dv30/runs/ahead100_late5-51d00974/linearized-1/`)
- Solve: optimal, 3 iterations. Validation: PASS.
- `late_dv_share`: 0.2924 against the 0.30 limit (tolerance 1e-3). Late delta-v is 1.90 mm/s of 6.51 mm/s total.
- `end_ahead_100m`: 1.5e-6 m deviation against a 1.0 m tolerance.
- `scenario_keep_out`: minimum 5.09 m against the 5 m limit. The informational between-node check is satisfied.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead100_late50_dv30-runs-ahead100_late5-51d00974-linearized-1/dashboard.html`
- Figure `dv_budget_cumulative.png` agrees with the check: cumulative spend reaches 0.71 before the 50% point, and the late burn near 4.9 orbits is the remaining 29%.

**Decisions and assumptions**
- Probe run `probe-no-share` (no budget constraint) gave a late share of 49.9%, so the constraint is active. It is tagged, not final.
- The linearization point came from that probe, and the exact ratio passed on the first linearized solve, so no re-linearization was needed.
- "100 m ahead" means +T (along-track, the velocity direction). The default `initial_state_roe` and the scenario-wide keep-out are unchanged.
- The 50% split puts the node at exactly 50% in the late phase.
- Tolerances were set before solving: 1e-3 on the ratio, 1.0 m on the terminal position.
- The burn directions are stored in `case_params.json`, so the final run is reproducible without the probe folder.
- The `OCP Gen Results` folder did not exist, so I created it under the repo root.
- I did not use git. I also didn't read the runtime code beyond grepping the scenario loader and the burn-variable definition.
```

`constraint_candidate_template_ahead100_late50_dv30.py`:

```python
"""Scenario SCP file: delta-v budget after the 50% point of the trajectory (see README.md).

Requirement: the delta-v used from 50% of the trajectory onward is at most 30% of the delta-v of
the whole trajectory. The exact ratio  late / (early + late) <= f  is a difference of convex terms,
so it is enforced through its conservative convex form (rule r1 of the skill):

    (1 - f) * sum_late ||a_k||  <=  f * sum_early u_k . a_k

where u_k = a_k / ||a_k|| are the burn directions of a probe solve (no budget constraint). Since
||a_k|| >= u_k . a_k, this implies late <= f * total exactly. The ending position (100 m ahead of the
target) is the terminal state (default_final_state_roe) and is not a constraint here.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param  # noqa: F401  (kept for consistency with the template)
from .scenario_base import ScenarioSCP


def phase_indices(tvec_sec, frac):
    """Nodes split at time frac * horizon: early = t < point, late = t >= point (inclusive side)."""
    tv = np.asarray(tvec_sec, dtype=float)
    t0 = frac * tv[-1]
    early = [i for i in range(len(tv)) if tv[i] < t0]
    late = [i for i in range(len(tv)) if tv[i] >= t0]
    return early, late


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p.get("late_start_frac", 0.5))
        share = float(p.get("late_dv_share_max", 0.30))
        early, late = phase_indices(self.tvec_sec, frac)

        # Probe solve: no budget constraint, used only to obtain the early burn directions.
        if p.get("probe_no_share", False):
            return []

        dirs = p.get("early_burn_unit_directions_rtn")
        if dirs is None:
            raise ValueError("early_burn_unit_directions_rtn is missing: run the probe solve first "
                             "and store its unit burn directions in case_params.json")
        U = np.asarray(dirs, dtype=float)
        if U.shape != (self.n_time, 3):
            raise ValueError(f"early_burn_unit_directions_rtn must be ({self.n_time}, 3), got {U.shape}")

        def budget(t):
            late_norm = sum(cp.norm(self.a[k]) for k in late)
            early_proj = sum(cp.sum(cp.multiply(U[k], self.a[k])) for k in early)
            return [(1.0 - share) * late_norm <= share * early_proj]

        return [
            {
                "type": "convex",
                "label": "late_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": budget,
            }
        ]

```

`validation_ahead100_late50_dv30.py`:

```python
"""Validation for this scenario: one check per requested requirement.

Checks:
  1. late_dv_share: delta-v from the 50% point onward / total delta-v <= 0.30 (exact ratio, tolerance).
  2. end_ahead_100m: final RTN position is 100 m ahead of the target (along-track +T), within tolerance.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    frac = float(p.get("late_start_frac", 0.5))
    share_max = float(p.get("late_dv_share_max", 0.30))
    share_tol = float(p.get("dv_share_tol", 1e-3))
    ahead = float(p.get("final_ahead_m", 100.0))
    ahead_tol = float(p.get("final_ahead_tol_m", 1.0))

    # 1. delta-v budget: late (t >= frac * horizon) over total, exact ratio on the burns.
    norms = np.linalg.norm(ctx.a, axis=1)
    total = float(norms.sum())
    t0 = frac * float(ctx.tvec_sec[-1])
    late_mask = np.asarray(ctx.tvec_sec, dtype=float) >= t0
    late_share = float(norms[late_mask].sum() / total) if total > 0 else 0.0
    checks.append(make_check(
        "late_dv_share",
        passed=late_share <= share_max + share_tol,
        value=late_share,
        limit=share_max,
        tol=share_tol,
        worst_index=int(np.argmax(late_mask)) if late_mask.any() else None,
        units="fraction",
        detail=f"late delta-v {norms[late_mask].sum():.4g} m/s of total {total:.4g} m/s "
               f"from t >= {t0:.1f} s ({frac:.0%} point)",
    ))

    # 2. terminal position: 100 m ahead of the target (+T), no radial / normal offset.
    end_pos = np.asarray(ctx.pos[-1], dtype=float)
    dev = float(np.linalg.norm(end_pos - np.array([0.0, ahead, 0.0])))
    checks.append(make_check(
        "end_ahead_100m",
        passed=dev <= ahead_tol,
        value=dev,
        limit=0.0,
        tol=ahead_tol,
        worst_index=int(ctx.n_time - 1),
        units="m",
        detail=f"final RTN position [R, T, N] = {np.round(end_pos, 3).tolist()} m, target [0, {ahead:g}, 0] m",
    ))

    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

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

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 17

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
