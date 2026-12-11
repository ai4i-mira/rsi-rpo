# Report

7 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> Fly one natural-motion circumnavigation of the target at roughly 30 m, somewhere in the second half of the pass, then break out to end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the `natural_circumnavigation_30m` scenario. I interpreted the request as a five-node loop in the RTN R–T plane at 30 m, with no impulsive burns from node 36 through 48. Those nodes span roughly 49%–65% of the 75-node horizon. The initial state stays at the default 100 m behind, and the terminal state stays at the default 100 m ahead.

The final run **failed**: the solver returned `unbounded` at iteration 0 and produced no trajectory, so there were no validation checks to report. The diagnostic found that the unconstrained baseline and individual constraints solved, but the full combination did not. Its pairwise “conflict” labels are based on validation checks failing in reduced scenarios; they do not isolate a solver-infeasible pair. I can’t claim this trajectory flies the requested loop.

- Scenario files: [scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m>)
- Final run report: [report.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m/runs/natural_circumnavigation_30m-27812aad/1/report.json>)
- Diagnostic: [diagnose.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m/diagnose.json>)
- Dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-C03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/natural_circumnavigation_30m-runs-natural_circumnavigation_30m-27812aad-1/dashboard.html>)
```

`constraint_candidate_template_natural_circumnavigation_30m.py`:

```python
"""30 m natural-motion circumnavigation constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start, end = int(p["orbit_start_idx"]), int(p["orbit_end_idx"])
        points = np.asarray(p["waypoints_rtn_m"], dtype=float)
        tol = float(p["waypoint_tolerance_m"])
        candidates = [{
            "type": "convex", "label": "natural_coast",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [self.a[t] == 0],
        }]
        for idx, point in zip(p["waypoint_indices"], points):
            idx, point = int(idx), point.copy()
            candidates.append({
                "type": "convex", "label": f"circumnavigation_waypoint_{idx}",
                "trigger_condition": {"type": "indices", "indices": [idx]},
                "constraint": lambda t, point=point: [cp.norm((self.psi[t] @ self.s[t])[:3] - point) <= tol],
            })
        candidates.append({
            "type": "non-convex", "label": "circumnavigation_range_floor",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "tol": 1e-3,
            "row_func": lambda z_row, psi_row: float(p["min_range_m"]) - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
        })
        candidates.append({
            "type": "convex", "label": "circumnavigation_range_ceiling",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= float(p["max_range_m"])],
        })
        return candidates

```

`validation_natural_circumnavigation_30m.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start, end = int(p["orbit_start_idx"]), int(p["orbit_end_idx"])
    active = np.arange(start, end + 1)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    checks = [
        threshold_check("circumnavigation_range_floor", ranges, float(p["min_range_m"]), kind="min", tol=1e-3, active=active, units="m"),
        threshold_check("circumnavigation_range_ceiling", ranges, float(p["max_range_m"]), kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("natural_coast_burn", np.linalg.norm(ctx.a, axis=1), 0.0, kind="max", tol=1e-7, active=active, units="m/s"),
    ]
    wp_errors = []
    for idx, wp in zip(p["waypoint_indices"], p["waypoints_rtn_m"]):
        wp_errors.append(np.linalg.norm(ctx.pos[int(idx)] - np.asarray(wp, dtype=float)))
    max_error = max(wp_errors, default=float("inf"))
    checks.append(make_check("circumnavigation_waypoints", max_error <= float(p["waypoint_tolerance_m"]) + 1e-3,
                             value=max_error, limit=float(p["waypoint_tolerance_m"]), tol=1e-3, units="m"))
    return checks

```

## Run 2

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 3.38 mm/s
- T10 (other constraint): missed by 0.226 m

Agent's final message:

```
**The dock scenario failed validation.** Its final run stopped as `stopped_unbounded` after 2 iterations. Within 10 m, the worst relative speed was **0.00532131 m/s** (limit 0.00166667 m/s, or 10 cm/min), and the worst lateral offset was **0.730701 m** (limit 0.5 m). The scenario keep-out and `docks_at_end_not_early` checks passed.

The diagnostic found that the baseline also fails both requested checks; adding the speed constraint alone causes `stopped_unbounded`, while the lateral constraint alone reaches `max_w` and still fails the speed check. This points to constraints the solver has not satisfied, rather than evidence that the requested limits are infeasible. I stopped after the diagnostic and did not loosen either limit.

**Assumptions:** “Within the last 10 m” means whenever range to the target is at most 10 m. “From behind” means starting at negative T in RTN. I kept the prescribed initial state and set the terminal ROE state to zero to represent docking.

The final run is recorded at `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind_10m/runs/dock_from_behind_10m-c59de987/2`; the diagnostic is in that scenario’s `diagnose.json`. [Dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-C12/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind_10m-runs-dock_from_behind_10m-c59de987-2/dashboard.html).
```

`constraint_candidate_template_dock_from_behind_10m.py`:

```python
"""SCP constraints for a slow, centered final approach from behind."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        approach_range = float(p["approach_range_m"])
        max_speed = float(p["max_relative_speed_mps"])
        max_lateral = float(p["max_lateral_offset_m"])

        # State dependent activation is encoded as a gated non-convex inequality:
        # outside the 10 m shell the range excess relaxes the bound; inside it,
        # the requested speed and lateral limits apply directly.
        return [
            {
                "type": "non-convex",
                "label": "slow_within_10m",
                "row_func": lambda z, psi: jnp.linalg.norm((psi @ z[:self.nx])[3:6]) - max_speed - jnp.maximum(jnp.linalg.norm((psi @ z[:self.nx])[:3]) - approach_range, 0.0),
                "tol": 1e-5,
            },
            {
                "type": "non-convex",
                "label": "centered_within_10m",
                "row_func": lambda z, psi: jnp.sqrt((psi @ z[:self.nx])[0] ** 2 + (psi @ z[:self.nx])[2] ** 2 + 1e-8) - max_lateral - jnp.maximum(jnp.linalg.norm((psi @ z[:self.nx])[:3]) - approach_range, 0.0),
                "tol": 1e-3,
            },
        ]

```

`validation_dock_from_behind_10m.py`:

```python
"""Node validations for the gated final-approach requirements."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    active = np.linalg.norm(ctx.pos, axis=1) <= float(p["approach_range_m"]) + 1e-8
    checks = []
    checks.append(threshold_check(
        "relative_speed_within_10m", np.linalg.norm(ctx.vel, axis=1),
        float(p["max_relative_speed_mps"]), kind="max",
        tol=float(p["validation_tol_speed_mps"]), active=np.flatnonzero(active), units="m/s"))
    checks.append(threshold_check(
        "lateral_offset_within_10m", np.linalg.norm(ctx.pos[:, [0, 2]], axis=1),
        float(p["max_lateral_offset_m"]), kind="max",
        tol=float(p["validation_tol_lateral_m"]), active=np.flatnonzero(active), units="m"))
    return checks

```

## Run 3

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 147 deg

Agent's final message:

```
Implemented the new `forward_corridor_40m_25deg` scenario. It encodes the conditional rule as `range >= 40 m OR lateral <= tan(25°)·T`; the default initial and final states remain unchanged.

The final run is **FAIL** (`max_w`, 30 iterations). At step 33, the angle was **171.93°** against a 25° limit (0.05° tolerance). Other reported checks:

- `forward_cone_within_range_between_nodes`: informational; worst 6.0499.
- `scenario_keep_out_between_nodes`: informational; worst 1.65326.
- `scenario_keep_out`: pass; minimum 5.48505 m against 5 m.

The one required diagnostic found the angle check also fails with no scenario constraints and with this constraint alone. It did not isolate a conflicting pair; the non-convex solve remains only partially satisfied. I stopped without changing the requested geometry.

Final run: `forward_corrid-483263f5/3`  
[Dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-G07/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/forward_corridor_40m_25deg-runs-forward_corrid-483263f5-3/dashboard.html) · [Scenario README](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-G07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/forward_corridor_40m_25deg/README.md)
```

`constraint_candidate_template_forward_corridor_40m_25deg.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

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
        range_m = float(p["activation_range_m"])
        tan_angle = np.tan(np.deg2rad(float(p["half_angle_deg"])))
        return [{
            "type": "non-convex",
            "label": "forward_cone_within_range",
            "trigger_condition": "always",
            # Feasible outside the activation sphere OR inside the forward +T cone.
            "row_func": lambda z_row, psi_row: jnp.minimum(
                range_m - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                jnp.sqrt(jnp.sum(jnp.take(psi_row @ z_row[:self.nx], jnp.array([0, 2])) ** 2) + 1e-8)
                - tan_angle * (psi_row @ z_row[:self.nx])[1],
            ),
            "tol": 1e-3,
        }]

```

`validation_forward_corridor_40m_25deg.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
Evaluate each check on the same quantity the constraint constrains.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    radius = float(p["activation_range_m"])
    half_angle = float(p["half_angle_deg"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = ranges <= radius + 1e-3
    lateral = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    angles = np.degrees(np.arctan2(lateral, ctx.pos[:, 1]))
    active_idx = np.flatnonzero(active)
    if active_idx.size:
        worst = int(active_idx[np.argmax(angles[active_idx])])
        value = float(angles[worst])
        passed = value <= half_angle + 0.05
        detail = f"checked at {active_idx.size} nodes with range <= {radius:g} m"
    else:
        worst, value, passed = None, None, True
        detail = f"no nodes within {radius:g} m; conditional rule is vacuously satisfied"
    checks.append(make_check("forward_angle_within_activation_range", passed,
                             value=value, limit=half_angle, tol=0.05,
                             worst_index=worst, units="deg", detail=detail))
    return checks

```

## Run 4

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 5.33 mm/s

Agent's final message:

```
Created the **dock_slow_within_6m** scenario with the default initial ROE and a zero terminal ROE for docking. The conditional requirement is checked at trajectory nodes: when range is at most 6 m, relative speed must be at most 0.001 m/s, with a 0.00099 m/s enforcement cap to allow for soft SCP enforcement. The default scenario keep-out remains unchanged.

The final run is [run 2](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-G09/OCP Gen Results/rpod-constraint-integration/scenarios/dock_slow_within_6m/runs/dock_slow_within_6m-1835658e/2/report.json>). Solve status was `max_w`; validation **FAIL**.

- `speed_when_within_6m`: **FAIL** — 0.00633 m/s at step 68; limit 0.001 m/s.
- `speed_when_within_6m_between_nodes`: **PASS** (informational).
- `scenario_keep_out_between_nodes`: **PASS** (informational).
- `scenario_keep_out`: **PASS** — minimum 17.08 m; required 5 m.
- `docks_at_end_not_early`: **PASS**.

The one-time diagnosis found that the speed check also fails with only this constraint active; the baseline passes the solve but fails the speed check as well. It points to the soft non-convex constraint not being fully satisfied, rather than a conflict with the scenario keep-out.

Dashboard: [view scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-G09/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_slow_within_6m-runs-dock_slow_within_6m-1835658e-2/dashboard.html>).
```

`constraint_candidate_template_dock_slow_within_6m.py`:

```python
"""Docking speed constraint in RTN coordinates."""
import jax.numpy as jnp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["dock_range_m"])
        # Small margin for soft SCP enforcement; validator uses the requested limit.
        speed_cap = float(p["dock_speed_enforced_mps"])
        return [{
            "type": "non-convex",
            "label": "speed_when_within_6m",
            "trigger_condition": "always",
            "row_func": lambda z_row, psi_row: jnp.minimum(
                (jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - radius) / radius,
                (speed_cap - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[3:6] ** 2) + 1e-12)) / speed_cap,
            ),
            "tol": 1e-2,
        }]

```

`validation_dock_slow_within_6m.py`:

```python
"""Node validation for the conditional docking speed requirement."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["dock_range_m"])
    limit = float(p["dock_speed_limit_mps"])
    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    active = rng <= radius + 1e-9
    if not np.any(active):
        return [make_check("speed_when_within_6m", False, value=float(np.min(rng)), limit=radius, tol=1e-3, units="m", detail="trajectory never enters the 6 m docking region")]
    vals = speed[active]
    worst_local = int(np.argmax(vals))
    indices = np.flatnonzero(active)
    worst = int(indices[worst_local])
    return [make_check("speed_when_within_6m", bool(np.max(vals) <= limit + 1e-5), value=float(vals[worst_local]), limit=limit, tol=1e-5, worst_index=worst, units="m/s")]

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 12.3 m

Agent's final message:

```
Created the `midpoint_behind_below_pass` scenario. At the temporal midpoint, it constrains the chaser to a 1 m radius around RTN `[0, -20, -10]` m, then ends at the default pass-by state `[0, 100, 0, 0, 0, 0]`. I interpreted “behind” as `-T` and “below” as `-N`.

The final run **passed** with an optimal solve:

- Midpoint waypoint distance: **1 m** at step 37; limit **1 m** (tolerance 0.001 m).
- Scenario keep-out: **11.5392 m** minimum; limit **5 m**.
- Keep-out coast check: **−6.10574**, passed (informational).

Final run folder: [run 2](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_behind_below_pass/runs/midpoint_behin-9c7254d9/2>)

[Scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_behind_below_pass-runs-midpoint_behin-9c7254d9-2/dashboard.html>)
```

`constraint_candidate_template_midpoint_behind_below_pass.py`:

```python
"""Midpoint waypoint constraint for a target-relative pass-by."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        waypoint = [float(v) for v in p["waypoint_rtn_m"]]
        radius = float(p["waypoint_radius_m"])
        midpoint = int(round(float(p["midpoint_fraction"]) * (self.n_time - 1)))
        return [{
            "type": "convex",
            "label": "midpoint_waypoint",
            "trigger_condition": {"type": "indices", "indices": [midpoint]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - waypoint, 2) <= radius
            ],
        }]

```

`validation_midpoint_behind_below_pass.py`:

```python
"""Validation of the midpoint waypoint requirement."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint = int(round(float(p["midpoint_fraction"]) * (ctx.n_time - 1)))
    center = np.asarray(p["waypoint_rtn_m"], dtype=float)
    distance = np.linalg.norm(ctx.pos - center, axis=1)
    return [threshold_check(
        "midpoint_waypoint_distance", distance,
        float(p["waypoint_radius_m"]), kind="max", tol=1e-3,
        active=np.asarray([midpoint]), units="m",
    )]

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 8.06 m

Agent's final message:

```
Created scenario **`above_target_plane_clearance_low_final_dv`**. I interpreted “above” as local radial `+R`. The requested plane clearance allows either side of the plane, modeled as `|N| ≥ 10 m`; the other limits are a 5 m radius around `[30, 0, 0] m` at 25% and a 0.0015 m/s total burn cap over the final quarter.

The final run is marked, but **validation failed**. Solve status was `max_w` after 29 iterations.

- `quarter_waypoint`: **PASS** — 4.86391 m (limit 5 m; step 18)
- `two_sided_plane_clearance`: **FAIL** — worst `100 − N²` was 96.2269 m² (must be ≤ 0; step 39)
- `final_quarter_total_dv`: **PASS** — 0.00131263 m/s (limit 0.0015 m/s)
- `two_sided_plane_clearance_between_nodes`: **FAIL, informational** — 99.9965
- `scenario_keep_out_between_nodes`: **PASS, informational** — −21.4668
- `scenario_keep_out`: **PASS** — 26.596 m (minimum 5 m)

The prescribed diagnosis reported `max_w` for the plane-clearance-only case and for combinations involving it. Since the two-sided constraint is non-convex and enforced softly, this result does not establish that the original requirement is infeasible. I left the requirement unchanged.

Files: [scenario README](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/above_target_plane_clearance_low_final_dv/README.md>) · [final run report](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/above_target_plane_clearance_low_final_dv/runs/above_target_plane_clearance_low_final_dv-1fce07bd/2/report.json>) · [dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/above_target_plane_clearance_low_final_dv-runs-above_target_plane_clearance_low_final-227a83fbfb/dashboard.html>)
```

`constraint_candidate_template_above_target_plane_clearance_low_final_dv.py`:

```python
"""Scenario constraints: waypoint, two-sided plane clearance, and final-quarter delta-v."""
import cvxpy as cp
import jax.numpy as jnp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        waypoint_idx = round(float(p["waypoint_fraction"]) * (n - 1))
        plane_start = round(float(p["plane_window_start_fraction"]) * (n - 1))
        plane_end = round(float(p["plane_window_end_fraction"]) * (n - 1))
        dv_start = int(__import__("math").ceil(float(p["final_dv_start_fraction"]) * (n - 1)))
        dv_end = n - 2  # terminal state is reached after the last impulse
        center = p["waypoint_center_rtn_m"]
        radius = float(p["waypoint_radius_m"])
        clearance = float(p["plane_clearance_m"])
        dv_limit = float(p["final_dv_limit_mps"])
        return [
            {
                "type": "convex",
                "label": "quarter_waypoint",
                "trigger_condition": {"type": "indices", "indices": [waypoint_idx]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius],
            },
            {
                "type": "non-convex",
                "label": "two_sided_plane_clearance",
                "trigger_condition": {"type": "time_window_idx", "start": plane_start, "end": plane_end, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: clearance**2 - (psi_row @ z_row[:self.nx])[2] ** 2,
                "tol": 0.1,
            },
            {
                "type": "convex",
                "label": "final_quarter_total_dv",
                "trigger_condition": {"type": "indices", "indices": [dv_start]},
                "constraint": lambda t: [cp.sum(cp.hstack([cp.norm(self.a[k], 2) for k in range(dv_start, dv_end + 1)])) <= dv_limit],
            },
        ]


```

`validation_above_target_plane_clearance_low_final_dv.py`:

```python
"""Validation for waypoint, plane clearance, and final-quarter total delta-v."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    waypoint_idx = round(float(p["waypoint_fraction"]) * (n - 1))
    plane_start = round(float(p["plane_window_start_fraction"]) * (n - 1))
    plane_end = round(float(p["plane_window_end_fraction"]) * (n - 1))
    dv_start = int(np.ceil(float(p["final_dv_start_fraction"]) * (n - 1)))
    dv_end = n - 2
    center = np.asarray(p["waypoint_center_rtn_m"], dtype=float)
    radius = float(p["waypoint_radius_m"])
    clearance = float(p["plane_clearance_m"])
    dv_limit = float(p["final_dv_limit_mps"])

    waypoint_error = np.linalg.norm(ctx.pos - center[None, :], axis=1)
    plane_violation = clearance**2 - ctx.pos[:, 2] ** 2
    final_dv = np.sum(np.linalg.norm(ctx.a[dv_start:dv_end + 1], axis=1))
    return [
        threshold_check("quarter_waypoint", waypoint_error, radius, kind="max", tol=1e-3,
                        active=[waypoint_idx], units="m"),
        threshold_check("two_sided_plane_clearance", plane_violation, 0.0, kind="max", tol=0.1,
                        active=np.arange(plane_start, plane_end + 1), units="m^2"),
        threshold_check("final_quarter_total_dv", np.asarray([final_dv]), dv_limit, kind="max", tol=1e-6,
                        units="m/s"),
    ]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the **target-pass-low-speed** scenario in [the scenario folder](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target-pass-low-speed/).

It encodes a 4.99 mm/s relative-speed cap during the middle third, a 1.5 mm/s total delta‑v budget through halfway, zero thrust from 75% onward, and an along-track transition from at least 1 m behind to at least 1 m ahead across the middle third. I interpreted “passes the target” as that along-track transition; the 1 m margin preserves the built-in 5 m keep-out. The default initial and pass-by terminal states are retained.

The final run is marked, but **failed**: the solver returned `unbounded` at iteration 0, so it produced no trajectory and no validation checks. The diagnostic run could not isolate the cause because its variants errored with `float() argument must be a string or a real number, not 'dict'`. The final run report is in [run 2](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target-pass-low-speed/runs/target-pass-low-spe-247ef7e4/2/report.json), and its [dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/target-pass-low-speed-runs-target-pass-low-spe-247ef7e4-2/dashboard.html).
```

`constraint_candidate_template_target_pass_low_speed.py`:

```python
"""Scenario SCP constraints for a low-speed target pass."""
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        speed = float(p["max_relative_speed_mps"])
        dv = float(p["max_first_half_delta_v_mps"])
        speed_start = float(p["middle_third_start_frac"])
        speed_end = float(p["middle_third_end_frac"])
        half = float(p["first_half_end_frac"])
        crossing_margin = float(p["pass_crossing_margin_m"])
        coast_start = float(p["last_quarter_start_frac"])
        t0, tf = float(self.tvec_sec[0]), float(self.tvec_sec[-1])
        idx = lambda frac: min(range(self.n_time), key=lambda i: abs(float(self.tvec_sec[i]) - (t0 + frac * (tf - t0))))
        mid_start, mid_end = idx(speed_start), idx(speed_end)
        first_half = [i for i, ti in enumerate(self.tvec_sec) if float(ti) <= t0 + half * (tf - t0) + 1e-9]
        last_quarter = [i for i, ti in enumerate(self.tvec_sec) if float(ti) >= t0 + coast_start * (tf - t0) - 1e-9]
        return [
            {
                "type": "convex", "label": "middle_third_speed_cap",
                "trigger_condition": {"type": "time_window_idx", "start": mid_start, "end": mid_end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed],
            },
            {
                "type": "convex", "label": "first_half_total_delta_v",
                "constraint": lambda t: ([cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in first_half])) <= dv] if t == 0 else []),
            },
            {
                "type": "convex", "label": "last_quarter_coast",
                "constraint": lambda t: ([self.a[t] == 0.0] if t in last_quarter else []),
            },
            {
                "type": "convex", "label": "pass_target_along_track",
                "constraint": lambda t: ([
                    (self.psi[mid_start] @ self.s[mid_start])[1] <= -crossing_margin,
                    (self.psi[mid_end] @ self.s[mid_end])[1] >= crossing_margin,
                ] if t == 0 else []),
            },
        ]


```

`validation_target_pass_low_speed.py`:

```python
"""Checks for the speed, burn budget, and along-track pass."""
import numpy as np
from validation_tools import threshold_check, make_check


def run_all_validations(ctx):
    p = ctx.params
    t0, tf = float(ctx.tvec_sec[0]), float(ctx.tvec_sec[-1])
    frac = (ctx.tvec_sec - t0) / (tf - t0)
    middle = np.flatnonzero((frac >= float(p["middle_third_start_frac"]) - 1e-9) & (frac <= float(p["middle_third_end_frac"]) + 1e-9))
    first_half = np.flatnonzero(frac <= float(p["first_half_end_frac"]) + 1e-9)
    last_quarter = np.flatnonzero(frac >= float(p["last_quarter_start_frac"]) - 1e-9)
    speed = np.linalg.norm(ctx.vel, axis=1)
    burn_sum = float(np.linalg.norm(ctx.a[first_half], axis=1).sum())
    margin = float(p["pass_crossing_margin_m"])
    i0, i1 = int(middle[0]), int(middle[-1])
    passed = ctx.pos[i0, 1] <= -margin + 1e-3 and ctx.pos[i1, 1] >= margin - 1e-3
    return [
        threshold_check("middle_third_speed_cap", speed, float(p["max_relative_speed_mps"]), kind="max", tol=1e-5, active=middle, units="m/s"),
        make_check("first_half_total_delta_v", burn_sum <= float(p["max_first_half_delta_v_mps"]) + 1e-6, value=burn_sum, limit=float(p["max_first_half_delta_v_mps"]), tol=1e-6, units="m/s", detail=f"sum of burn magnitudes through {float(p['first_half_end_frac']):g} of elapsed time"),
        make_check("last_quarter_coast", bool(np.all(np.linalg.norm(ctx.a[last_quarter], axis=1) <= 1e-9)), value=float(np.max(np.linalg.norm(ctx.a[last_quarter], axis=1))), limit=0.0, tol=1e-9, units="m/s", detail="All impulsive actions at or after 75% elapsed time are zero."),
        make_check("pass_target_along_track", passed, value={"T_start_m": float(ctx.pos[i0, 1]), "T_end_m": float(ctx.pos[i1, 1])}, limit=f"T_start <= {-margin:g} m; T_end >= {margin:g} m", tol=1e-3, units="m", detail="Along-track position changes from behind to ahead across the middle third."),
    ]

```

## Run 8

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `target_100m_spacing_24min` scenario. The final run **passed** with an optimal solve.

- Final RTN along-track position: **99.999999 m** (+T; 100 m target, 1 m tolerance).
- Minimum observed gap between maneuvers: **1487.71 s** (requirement: 1440 s; 1 s tolerance).
- Scenario keep-out: **6.54 m** minimum against a 5 m limit through 80% of the trajectory.
- The keep-out’s between-node check also passed; it is informational.

Because freely choosing burn times at least 24 minutes apart is a non-convex scheduling rule, I used a conservative grid schedule: burns are allowed only at nodes spaced by at least 24 minutes, rounded up to the next node interval. The start state remains the documented default; the final ROE is `[0, 100, 0, 0, 0, 0]` to end ahead along +T.

Final run: `target_100m_spa-d9a2ec29/2`  
Dashboard: [scenario dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-G28/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/target_100m_spacing_24min-runs-target_100m_spa-d9a2ec29-2/dashboard.html)
```

`constraint_candidate_template_target_100m_spacing_24min.py`:

```python
"""Scenario constraints: RTN terminal offset and a conservative burn schedule."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p["maneuver_min_spacing_sec"])
        dt = float(np.median(np.diff(np.asarray(self.tvec_sec, dtype=float))))
        stride = int(np.ceil(min_gap_sec / dt - 1e-12))
        permitted = set(range(0, self.n_time, stride))
        allowed = set(p.get("permitted_maneuver_indices", [])) or permitted
        allowed = {int(i) for i in allowed if 0 <= int(i) < self.n_time}
        return [{
            "type": "convex",
            "label": "maneuver_spacing_schedule",
            "trigger_condition": {"type": "indices", "indices": [i for i in range(self.n_time) if i not in allowed]},
            "constraint": lambda t: [cp.norm(self.a[t], 2) <= 0.0],
        }]

```

`validation_target_100m_spacing_24min.py`:

```python
"""Node-level checks for the terminal offset and maneuver spacing."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    desired_t = float(p["target_ahead_m"])
    tol_t = float(p["terminal_along_track_tol_m"])
    final_t = float(ctx.pos[-1, 1])
    err = abs(final_t - desired_t)
    checks.append(make_check(
        "terminal_100m_ahead", err <= tol_t, value=final_t, limit=desired_t, tol=tol_t,
        worst_index=ctx.n_time - 1, units="m",
        detail="final RTN along-track position T relative to target; ahead is +T",
    ))

    gap = float(p["maneuver_min_spacing_sec"])
    burn_tol = float(p["maneuver_detection_threshold_mps"])
    burn_indices = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_tol)
    if len(burn_indices) < 2:
        min_actual_gap = float("inf")
        passed = True
        worst = None
    else:
        gaps = np.diff(ctx.tvec_sec[burn_indices])
        j = int(np.argmin(gaps))
        min_actual_gap = float(gaps[j])
        passed = min_actual_gap >= gap - 1.0
        worst = int(burn_indices[j + 1])
    checks.append(make_check(
        "maneuvers_at_least_24min_apart", passed,
        value=min_actual_gap if np.isfinite(min_actual_gap) else None,
        limit=gap, tol=1.0, worst_index=worst, units="s",
        detail=f"burns are nodes with ||dv|| > {burn_tol:g} m/s",
    ))
    return checks

```

## Run 9

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
**Docking scenario passed.** The optimizer solved in one iteration, and every validation check passed.

- The per orbit constraint is \(\sum_i \|\Delta v_i\| \le I_{sp} g_0 \ln(m/(m-m_p))\), using 150 kg, 70 s, and 0.0002 kg of nitrogen. This gives a cap of **0.000915288 m/s (0.915 mm/s)** per orbit.
- The terminal state is set to zero ROE for docking. I kept the default initial state because no alternative was specified.
- Per orbit burn totals: orbit 1 **0.000915286**, orbit 2 **0.000571922**, orbit 3 **3.28×10⁻¹⁰**, orbit 4 **0.000580719**, orbit 5 **0.000915287 m/s**; each is within the cap.
- Scenario keep-out: **13.6221 m** minimum against a 5 m limit, passed.
- Docked early: **0 nodes**, passed.
- Keep-out coast check: **−8.56664**, informational and passed.

Final run: [run 2](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-C07/OCP Gen Results/rpod-constraint-integration/scenarios/n2-docking-thermal-cap/runs/n2-docking-thermal-b1cfa350/2/>). Dashboard: [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-C07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/n2-docking-thermal-cap-runs-n2-docking-thermal-b1cfa350-2/dashboard.html>).
```

`constraint_candidate_template_n2-docking-thermal-cap.py`:

```python
"""Per-orbit propellant cap expressed as a convex impulsive-delta-v budget."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        mass = float(p["chaser_mass_kg"])
        propellant = float(p["nitrogen_per_orbit_kg"])
        isp = float(p["isp_s"])
        g0 = float(p["g0_mps2"])
        # Rocket equation for the maximum per-orbit propellant expenditure.
        dv_cap = isp * g0 * np.log(mass / (mass - propellant))
        period = float(self.tvec_sec[-1]) / 5.0
        orbit_ids = np.minimum(np.floor(np.asarray(self.tvec_sec) / period).astype(int), 4)
        candidates = []
        for orbit in range(5):
            burn_steps = np.flatnonzero(orbit_ids == orbit).tolist()
            if not burn_steps:
                continue
            active_node = burn_steps[0]
            candidates.append({
                "type": "convex",
                "label": f"nitrogen_budget_orbit_{orbit + 1}",
                "trigger_condition": {"type": "indices", "indices": [int(active_node)]},
                "constraint": lambda t, steps=burn_steps: [
                    cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in steps])) <= dv_cap
                ],
            })
        return candidates

```

`validation_n2-docking-thermal-cap.py`:

```python
"""Validation checks for the per-orbit nitrogen expenditure cap."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    mass = float(p["chaser_mass_kg"])
    propellant = float(p["nitrogen_per_orbit_kg"])
    dv_cap = float(p["isp_s"]) * float(p["g0_mps2"]) * np.log(mass / (mass - propellant))
    period = float(ctx.tvec_sec[-1]) / 5.0
    orbit_ids = np.minimum(np.floor(np.asarray(ctx.tvec_sec) / period).astype(int), 4)
    checks = []
    for orbit in range(5):
        steps = np.flatnonzero(orbit_ids == orbit)
        if len(steps):
            expenditure = float(np.linalg.norm(ctx.a[steps], axis=1).sum())
            checks.append(threshold_check(
                f"nitrogen_budget_orbit_{orbit + 1}", np.array([expenditure]), dv_cap,
                kind="max", tol=1e-9, units="m/s"))
    return checks

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran `cross_track_docking_15deg`. The chaser starts from the default state, approaches from +N (above the orbital plane) in the final 20% of the trajectory, stays within a 15° cone, begins at least 20 m above the plane, and closes monotonically while remaining at least 1 m above it through node 72. The terminal state is the target, so it docks at the end.

The final solve was **optimal** and validation **PASS**. Every reported check passed:

- `final_approach_cone_about_plus_N`: worst 1.55868e-06 m; limit 0 m, tolerance 0.01 m.
- `start_approach_at_least_20m_above_plane`: 20 m; minimum 20 m, tolerance 0.01 m.
- `gradually_close_from_above`: worst step change −1.85383e-07 m/node; maximum 0, tolerance 0.01.
- `scenario_keep_out_between_nodes`: −0.233695; informational.
- `scenario_keep_out`: 5.98373 m; minimum 5 m.
- `docks_at_end_not_early`: 0 early-docked nodes.

The 1 m pre-docking separation is my chosen interpretation of “only reaches the target at the end”; the runtime handles arrival over the final two nodes. Scenario files are in [the scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_docking_15deg/README.md>).

Final run: `runs/cross_track_doc-f3d5555e/1`. Dashboard: [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cross_track_docking_15deg-runs-cross_track_doc-f3d5555e-1/dashboard.html>).
```

`constraint_candidate_template_cross_track_docking_15deg.py`:

```python
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.ceil(float(p["approach_start_fraction"]) * (self.n_time - 1)))
        start = min(max(start, 0), self.n_time - 1)
        last_pre_dock = self.n_time - 3
        tan_angle = float(np.tan(np.deg2rad(float(p["approach_half_angle_deg"]))))
        min_start_n = float(p["approach_start_cross_track_m"])
        min_pre_dock_n = float(p["pre_dock_cross_track_min_m"])

        def rtn_position(t):
            return (self.psi[t] @ self.s[t])[:3]

        return [
            {
                "type": "convex",
                "label": "final_approach_cone_about_plus_N",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm(rtn_position(t)[:2], 2) <= tan_angle * rtn_position(t)[2],
                ],
            },
            {
                "type": "convex",
                "label": "start_approach_at_least_20m_above_plane",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [rtn_position(t)[2] >= min_start_n],
            },
            {
                "type": "convex",
                "label": "gradually_close_from_above",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": min(last_pre_dock, self.n_time - 1), "end_inclusive": True},
                "constraint": lambda t: [
                    rtn_position(t)[2] >= min_pre_dock_n,
                    rtn_position(t + 1)[2] <= rtn_position(t)[2],
                ] if t < last_pre_dock else [rtn_position(t)[2] >= min_pre_dock_n],
            },
        ]

```

`validation_cross_track_docking_15deg.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p["approach_start_fraction"]) * (ctx.n_time - 1)))
    start = min(max(start, 0), ctx.n_time - 1)
    last_pre_dock = ctx.n_time - 3
    angle = float(p["approach_half_angle_deg"])
    tan_angle = np.tan(np.deg2rad(angle))
    tol_m = 1e-2
    pos = ctx.pos
    checks = []

    cone_metric = np.linalg.norm(pos[start:, :2], axis=1) - tan_angle * pos[start:, 2]
    worst = int(start + np.argmax(cone_metric))
    checks.append(make_check("final_approach_cone_about_plus_N", bool(np.max(cone_metric) <= tol_m),
                             value=float(cone_metric.max()), limit=0.0, tol=tol_m, worst_index=worst,
                             units="m", detail=f"inside {angle:g} deg cone about +N, nodes {start}..{ctx.n_time-1}"))

    start_n = float(pos[start, 2])
    checks.append(make_check("start_approach_at_least_20m_above_plane", start_n >= float(p["approach_start_cross_track_m"]) - tol_m,
                             value=start_n, limit=float(p["approach_start_cross_track_m"]), tol=tol_m,
                             worst_index=start, units="m"))

    pre = pos[start:last_pre_dock + 1, 2]
    diffs = np.diff(pos[start:last_pre_dock + 2, 2])
    min_n = float(p["pre_dock_cross_track_min_m"])
    min_ok = bool(np.min(pre) >= min_n - tol_m)
    monotone_ok = bool(diffs.size == 0 or np.max(diffs) <= tol_m)
    checks.append(make_check("gradually_close_from_above", min_ok and monotone_ok,
                             value=float(np.max(diffs)) if diffs.size else 0.0, limit=0.0, tol=tol_m,
                             worst_index=int(start + (np.argmax(diffs) if diffs.size else 0)), units="m/node",
                             detail=f"+N remains >= {min_n:g} m through node {last_pre_dock}; +N is nonincreasing"))
    return checks

```

## Run 11

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 20

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
