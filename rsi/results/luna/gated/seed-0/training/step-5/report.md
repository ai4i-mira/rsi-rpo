# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
**The final run fails validation.** The solver reached `max_iter` after 50 iterations. It met the cooldown and terminal docking checks, but docked early at step 72.

The scenario uses zero-action constraints outside eligible burn nodes spaced at least 1,200 seconds apart. This is a conservative schedule because the scenario API doesn’t support a direct pairwise cooldown constraint. The terminal ROE is `[0, 0, 0, 0, 0, 0]` for docking; the initial state stays at the documented default.

In the final run, `thruster_cooldown_slots`, `burn_cooldown`, `terminal_docking`, `avoid_early_docking_between_nodes` (informational), `scenario_keep_out_between_nodes` (informational), and `scenario_keep_out` passed. `no_early_docking` and `docks_at_end_not_early` failed. The solver remained within 1 cm of the target from step 72, despite the added standoff constraint. Diagnosis showed that `avoid_early_docking` alone solves, but with both constraints the run reaches `max_iter` and the node check still fails; the skill’s procedure calls for stopping here.

- Final run: [report.json](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-C20/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cooldown_docking/runs/cooldown_docking__params-4f31c209/2/report.json)
- Dashboard: [dashboard.html](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-C20/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cooldown_docking-runs-cooldown_docking__params-4f31c209-2/dashboard.html)
- Diagnosis: [diagnose.json](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-C20/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cooldown_docking/diagnose.json)
```

`constraint_candidate_template_cooldown_docking.py`:

```python
"""Cooldown-constrained docking scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p["cooldown_sec"])
        times = np.asarray(self.tvec_sec, dtype=float)
        allowed = []
        next_time = times[0]
        for i, time_sec in enumerate(times):
            if time_sec + 1e-8 >= next_time:
                allowed.append(i)
                next_time = time_sec + cooldown
        allowed_set = set(allowed)
        return [{
            "type": "convex",
            "label": "thruster_cooldown_slots",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "avoid_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 3,
                                  "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.011 - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-4,
        }]

```

`validation_cooldown_docking.py`:

```python
"""Checks for the cooldown schedule and terminal docking."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p["cooldown_sec"])
    tol_action = float(p["action_zero_tol_mps"])
    active = []
    next_time = ctx.tvec_sec[0]
    for i, time_sec in enumerate(ctx.tvec_sec):
        if time_sec + 1e-8 >= next_time:
            active.append(i)
            next_time = time_sec + cooldown
    inactive = np.array([i for i in range(ctx.n_time) if i not in set(active)], dtype=int)
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    worst = float(np.max(magnitudes[inactive])) if inactive.size else 0.0
    checks = [make_check("thruster_cooldown_slots", worst <= tol_action, value=worst,
                         limit=tol_action, tol=0.0, worst_index=int(inactive[np.argmax(magnitudes[inactive])]) if inactive.size else None,
                         units="m/s", detail=f"Actions outside nodes spaced at least {cooldown:g} s apart")]
    burns = np.flatnonzero(magnitudes > tol_action)
    min_gap = float(np.min(np.diff(ctx.tvec_sec[burns]))) if burns.size > 1 else cooldown
    checks.append(make_check("burn_cooldown", min_gap >= cooldown - 1e-6, value=min_gap,
                             limit=cooldown, tol=1e-6, units="s"))
    pos_range = np.linalg.norm(ctx.pos[-1])
    speed = np.linalg.norm(ctx.vel[-1])
    terminal_error = max(float(pos_range), float(speed))
    dock_tol = float(p["dock_tol_m"])
    checks.append(make_check("terminal_docking", terminal_error <= dock_tol,
                             value=terminal_error, limit=dock_tol, tol=0.0,
                             worst_index=ctx.n_time - 1, units="max(m, m/s)",
                             detail=f"Terminal range={pos_range:.6g} m, relative speed={speed:.6g} m/s"))
    preterminal = np.arange(max(0, ctx.n_time - 2))
    preterminal_range = np.linalg.norm(ctx.pos[preterminal], axis=1)
    min_preterminal = float(np.min(preterminal_range)) if preterminal.size else float("inf")
    checks.append(make_check("no_early_docking", min_preterminal >= dock_tol - 1e-4,
                             value=min_preterminal, limit=dock_tol, tol=1e-4,
                             worst_index=int(preterminal[np.argmin(preterminal_range)]) if preterminal.size else None,
                             units="m"))
    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 107 deg

Agent's final message:

```
Created the `forward_camera_docking` scenario. I assumed the camera points along **+T** and interpreted “from around 60 m in” as activating visibility whenever the chaser’s range is at most 60 m.

The requirement is a 30° solid cone: `T ≥ 0` and `√(R² + N²) ≤ tan(30°) · T`, checked at active nodes through docking. I retained the default initial state and set the terminal state to `[0, 0, 0, 0, 0, 0]` to represent docking.

The final run **fails**: SCP reached `max_iter` (50 iterations), and `forward_camera_visibility` has a worst violation of **41.3761 m at step 3**. The coast check is informational and also reports an excursion. The scenario keep-out and `docks_at_end_not_early` checks pass. The diagnostic found the visibility constraint binding; with the non-convex constraint alone, SCP also reached `max_iter`. I’m reporting this result without changing the requested geometry or activation.

- Final run: [run folder](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/forward_camera_docking/runs/forward_camera_doc-66f0c8fd/1)
- Dashboard: [scenario run dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_docking-runs-forward_camera_doc-66f0c8fd-1/dashboard.html)
- Scenario files: [README](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/forward_camera_docking/README.md)
```

`constraint_candidate_template_forward_camera_docking.py`:

```python
"""Forward camera visibility during the final approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        entry_range = float(p["camera_entry_range_m"])
        tan_half_angle = np.tan(np.deg2rad(float(p["camera_half_angle_deg"])))

        def visibility_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            # +T is the forward axis. The max enforces both the cone side and
            # forward-facing half-space. Before reaching entry range this is inactive.
            cone_violation = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - tan_half_angle * pos[1]
            in_view_violation = jnp.maximum(cone_violation, -pos[1])
            return jnp.where(range_m <= entry_range, in_view_violation, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_camera_visibility",
            "trigger_condition": "always",
            "row_func": visibility_row,
            "coast": True,
            "tol": 1e-3,
        }]

```

`validation_forward_camera_docking.py`:

```python
"""Node checks for forward camera visibility after 60 m range entry."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    entry = float(p["camera_entry_range_m"])
    half_angle = float(p["camera_half_angle_deg"])
    pos = np.asarray(ctx.pos)
    ranges = np.linalg.norm(pos, axis=1)
    active = ranges <= entry + 1e-8
    # Cone inequality in meters, including the forward-facing side condition.
    side = np.linalg.norm(pos[:, [0, 2]], axis=1) - np.tan(np.deg2rad(half_angle)) * pos[:, 1]
    violation = np.maximum(side, -pos[:, 1])
    if not np.any(active):
        return [make_check("forward_camera_visibility", False, value=float(np.min(ranges)),
                           limit=entry, tol=1e-3, units="m",
                           detail="trajectory never entered the requested camera range")]
    worst_local = int(np.argmax(violation[active]))
    worst_idx = int(np.flatnonzero(active)[worst_local])
    worst = float(violation[worst_idx])
    return [make_check("forward_camera_visibility", worst <= 1e-3, value=worst,
                       limit=0.0, tol=1e-3, worst_index=worst_idx, units="m",
                       detail=f"active at {int(np.sum(active))} nodes with range <= {entry:g} m")]

```

## Run 3

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 148 deg

Agent's final message:

```
Created the new scenario in [the scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/target_forward_cone_40m_25deg/>) and marked run 3 as final.

The constraint applies at every trajectory node: within 40 m, the target-to-chaser position must lie inside a 25° cone around +T. I assumed “inside 40 m” means the condition activates at ranges less than or equal to 40 m. The range and angle are parameterized; the template initial and final states were retained.

**Final run: FAIL.** The solver stopped at `max_w` after 30 iterations. The forward-cone check failed with a worst violation of **5.91068 m at step 35** (tolerance 0.02 m). The scenario keep-out check passed at **6.12476 m** against a 5 m minimum. Both between-node checks were informational; their worst values were 5.89386 and 1.54366, respectively.

Diagnosis found that the baseline and the constraint-only solve also fail the forward-cone check; with the constraint enabled, the solve reaches `max_w`. This indicates the requested constraint is binding and remains unsatisfied by the solver. I made no further changes to its meaning or activation window.

- Final run folder: [run 3](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/target_forward_cone_40m_25deg/runs/target_forward_cone_40m_25deg-8ed0313b/3/>)
- Dashboard: [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/target_forward_cone_40m_25deg-runs-target_forward_cone_40m_25deg-8ed0313b-3/dashboard.html>)
```

`constraint_candidate_template_target_forward_cone_40m_25deg.py`:

```python
"""Scenario constraints: forward approach cone inside a range sphere."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["activation_range_m"])
        angle = np.deg2rad(float(p["half_angle_deg"]))
        tangent = float(np.tan(angle))

        # The condition is range > radius OR inside the +T cone. A positive
        # row_func value means both clauses fail simultaneously.
        def violation(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            range_violation = radius - jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            transverse = jnp.sqrt(position[0] ** 2 + position[2] ** 2 + 1e-8)
            cone_violation = transverse - tangent * position[1]
            return jnp.minimum(range_violation, cone_violation)

        return [{
            "type": "non-convex",
            "label": "forward_cone_within_range",
            "trigger_condition": "always",
            "row_func": violation,
            "tol": 0.02,
        }]

```

`validation_target_forward_cone_40m_25deg.py`:

```python
"""Node validation for the forward cone condition."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["activation_range_m"])
    tangent = np.tan(np.deg2rad(float(p["half_angle_deg"])))
    position = ctx.pos
    ranges = np.linalg.norm(position, axis=1)
    transverse = np.sqrt(position[:, 0] ** 2 + position[:, 2] ** 2)
    # <= 0 means either outside the activation sphere or inside the +T cone.
    violation = np.minimum(radius - ranges, transverse - tangent * position[:, 1])
    return [threshold_check(
        "forward_cone_within_range", violation, 0.0, kind="max", tol=0.02,
        units="m", detail="max violation of range/cone disjunction over all nodes",
    )]

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T03 (waypoint): missed by 37.9 m

Agent's final message:

```
Created the new **radial_waypoint_then_passby** scenario under `OCP Gen Results/rpod-constraint-integration/scenarios/`. It requires the chaser to come within 5 m of **[30, 0, 0] m in RTN** at the node nearest one third of the trajectory, then uses the default terminal state for a target pass-by. I kept the default initial state and scenario-wide keep-out.

The solver started, but the run did not complete: its log ends at iteration 22, and there is no validation report or `final_run.json`. The available Windows command runner returned control after about 30 seconds despite the requested longer timeout, so I can’t report a solve result or mark a final run. The scenario files are in place, but the required run remains unfinished.
```

`constraint_candidate_template_radial_waypoint_then_passby.py`:

```python
"""Constraints for the radial waypoint followed by target pass-by scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        waypoint = np.asarray(p["waypoint_rtn_m"], dtype=float)
        radius = float(p["waypoint_radius_m"])
        idx = int(round((self.n_time - 1) * float(p["waypoint_time_frac"])))
        return [{
            "type": "non-convex",
            "label": "radial_waypoint_within_5m",
            "trigger_condition": {"type": "indices", "indices": [idx]},
            "row_func": lambda z_row, psi_row: jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] - waypoint) ** 2 + 1e-8) - radius,
            "tol": 1e-3,
        }]

```

`validation_radial_waypoint_then_passby.py`:

```python
"""Node validation for the radial waypoint."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    idx = int(round((ctx.n_time - 1) * float(p["waypoint_time_frac"])))
    waypoint = np.asarray(p["waypoint_rtn_m"], dtype=float)
    distance = np.linalg.norm(ctx.pos - waypoint, axis=1)
    return [threshold_check(
        "radial_waypoint_distance", distance, float(p["waypoint_radius_m"]),
        kind="max", tol=1e-3, active=np.array([idx]), units="m",
    )]

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 12.2 m

Agent's final message:

```
Created the new scenario at [mid_third_out_of_plane_overtake](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/mid_third_out_of_plane_overtake/README.md>). I treated “overtakes during the middle third” as being at least 1 m behind at the window’s start and at least 1 m ahead at its end; that brackets the crossing within the interval. The 15 m clearance applies at every node in that window and allows either side of the plane.

The final run was marked, but **validation failed** (`solve_status: max_w`):

- Behind at entry: PASS
- Ahead at exit: PASS
- Out-of-plane clearance: FAIL; minimum was 2.78 m at step 12, against 15 m
- Out-of-plane between nodes: FAIL (informational; not counted toward PASS/FAIL)
- Scenario keep-out between nodes: PASS (informational)
- Scenario keep-out: PASS

Final run folder: [run 1](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/mid_third_out_of_plane_overtake/runs/mid_third_out_of_plane_overtake-1aaec5dd/1>). The optimizer stopped after 29 iterations with excessive slack, so this run does not demonstrate the requested clearance.
```

`constraint_candidate_template_mid_third_out_of_plane_overtake.py`:

```python
"""Constraints for a mid-trajectory out-of-plane overtake."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = self.n_time // 3
        end = 2 * self.n_time // 3
        standoff = float(p["overtake_standoff_m"])
        plane_clearance = float(p["out_of_plane_min_m"])
        return [
            {
                "type": "convex",
                "label": "behind_at_middle_third_entry",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -standoff
                ],
            },
            {
                "type": "convex",
                "label": "ahead_at_middle_third_exit",
                "trigger_condition": {"type": "indices", "indices": [end]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] >= standoff
                ],
            },
            {
                "type": "non-convex",
                "label": "out_of_plane_clearance_middle_third",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": start,
                    "end": end,
                    "end_inclusive": True,
                },
                "row_func": lambda z_row, psi_row: plane_clearance - jnp.abs(
                    (psi_row @ z_row[:6])[2]
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_mid_third_out_of_plane_overtake.py`:

```python
"""Validation for the mid-third overtake and plane clearance."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = ctx.n_time // 3
    end = 2 * ctx.n_time // 3
    standoff = float(p["overtake_standoff_m"])
    plane_clearance = float(p["out_of_plane_min_m"])
    checks = [
        threshold_check(
            "behind_at_middle_third_entry",
            ctx.pos[start, 1],
            -standoff,
            kind="max",
            tol=1e-3,
            units="m along-track",
        ),
        threshold_check(
            "ahead_at_middle_third_exit",
            ctx.pos[end, 1],
            standoff,
            kind="min",
            tol=1e-3,
            units="m along-track",
        ),
        threshold_check(
            "out_of_plane_clearance_middle_third",
            np.abs(ctx.pos[start : end + 1, 2]),
            plane_clearance,
            kind="min",
            tol=1e-3,
            units="m",
        ),
    ]
    return checks

```

## Run 6

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```
Created the `dock_behind_target` scenario and marked its final run. The chaser docks at zero terminal ROE; whenever its range is at most 20 m, it must satisfy the 12° cone centered on negative along-track, expressed as \(\sqrt{R^2+N^2} \le \tan(12^\circ)(-T)\). The default initial state is unchanged. I assumed the 12° is a half-angle.

The final run **passed** (solver status: `max_iter`, 50 iterations). All counted checks passed:

- `near_target_range`: 18.3368 m maximum (20 m limit)
- `behind_target_cone`: −5.80601×10⁻⁷ m worst excess (0 m limit, 0.001 m tolerance)
- `scenario_keep_out`: 10.8983 m minimum (5 m limit)
- `docks_at_end_not_early`: passed

The cone’s between-node check reported 0.00655776 m, informational and not counted toward validation. The SCP constraint uses a 2.5 mm inward margin; validation checks the requested 12° boundary.

Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-G36/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_target/runs/dock_behind_target__pa-93c16486/2>)  
Dashboard: [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-G36/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_target-runs-dock_behind_target__pa-93c16486-2/dashboard.html>)
```

`constraint_candidate_template_dock_behind_target.py`:

```python
"""Dock at the target while respecting a nearby behind-target approach cone."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["cone_activation_range_m"])
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))

        def cone_violation(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            distance = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            # Small inner margin counters SCP's soft enforcement; the validator
            # still checks the user's exact 12 degree boundary.
            cone_excess = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8) - jnp.tan(half_angle) * (-rtn[1]) + 0.0025
            return jnp.where(distance <= radius, cone_excess, -1.0)

        return [{
            "type": "non-convex",
            "label": "near_target_behind_cone",
            "trigger_condition": "always",
            "row_func": cone_violation,
            "tol": 1e-3,
        }]

```

`validation_dock_behind_target.py`:

```python
"""Validate the near-target range and behind-target cone at every node."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["cone_activation_range_m"])
    angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = ranges <= radius + 1e-3
    lateral = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    axis_depth = -ctx.pos[:, 1]
    cone_excess = lateral - np.tan(angle) * axis_depth
    # Outside the activation region this requirement is inactive.
    worst = float(np.max(np.where(active, cone_excess, -1.0)))
    worst_idx = int(np.argmax(np.where(active, cone_excess, -1.0)))
    return [
        make_check("near_target_range", bool(np.all(ranges[active] <= radius + 1e-3)),
                   value=float(np.max(ranges[active])) if np.any(active) else None,
                   limit=radius, tol=1e-3, worst_index=int(np.argmax(np.where(active, ranges, -np.inf))) if np.any(active) else None,
                   units="m", detail="All nodes within the activation distance are checked."),
        make_check("behind_target_cone", bool(worst <= 1e-3), value=worst, limit=0.0,
                   tol=1e-3, worst_index=worst_idx, units="m",
                   detail="Lateral distance in R-N is bounded by tan(half-angle) times negative T depth; checked inside 20 m."),
    ]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario. **Solve: optimal; validation: PASS.** The final run is marked final.

- At the node nearest one third of the horizon, the chaser must satisfy `||r_RTN − [30, 0, 0] m||₂ ≤ 5 m`.
- Every maneuver must satisfy `||Δv||₂ ≤ 0.002 m/s` (2 mm/s).
- The scenario uses the default pass-by terminal state `[0, 100, 0, 0, 0, 0]` ROE.

All reported checks passed:

- Waypoint distance: **5 m** (limit 5 m, tolerance 0.05 m).
- Largest maneuver: **0.002 m/s** (limit 0.002 m/s, tolerance 0.00001 m/s).
- Scenario keep-out: **10.3442 m** minimum (limit 5 m).
- Keep-out between nodes: **satisfied** (informational).

I assumed “above” means the positive radial `+R` direction and used the single node nearest one third of the discretized horizon. The waypoint check’s reported step 0 is its one-element check array; the constraint itself is applied at the selected one-third node.

Scenario files: [README.md](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_waypoint_passby_2mms/README.md>) · [case_params.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_waypoint_passby_2mms/case_params.json>)

Run: `runs/radial_waypoi-6046d8de/1`  
[Dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_waypoint_passby_2mms-runs-radial_waypoi-6046d8de-1/dashboard.html>)
```

`constraint_candidate_template_radial_waypoint_passby_2mms.py`:

```python
"""Scenario SCP constraints for a radial waypoint and bounded maneuvers."""
import cvxpy as cp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = np.asarray(p["waypoint_center_rtn_m"], dtype=float)
        radius = float(p["waypoint_radius_m"])
        max_dv = float(p["max_maneuver_dv_mps"])
        waypoint_idx = int(round(float(p["waypoint_time_fraction"]) * (self.n_time - 1)))
        return [
            {
                "type": "convex",
                "label": "radial_waypoint",
                "trigger_condition": {"type": "indices", "indices": [waypoint_idx]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius],
            },
            {
                "type": "convex",
                "label": "maneuver_delta_v_cap",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.norm(self.a[t], 2) <= max_dv],
            },
        ]

```

`validation_radial_waypoint_passby_2mms.py`:

```python
"""Physical node checks for waypoint clearance and each impulsive maneuver."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p = ctx.params
    idx = int(round(float(p["waypoint_time_fraction"]) * (ctx.n_time - 1)))
    center = np.asarray(p["waypoint_center_rtn_m"], dtype=float)
    distance = float(np.linalg.norm(ctx.pos[idx] - center))
    waypoint_check = threshold_check(
        "radial_waypoint", np.array([distance]), float(p["waypoint_radius_m"]),
        kind="max", tol=float(p["waypoint_check_tolerance_m"]), units="m")
    dv = np.linalg.norm(ctx.a, axis=1)
    dv_check = threshold_check(
        "maneuver_delta_v_cap", dv, float(p["max_maneuver_dv_mps"]),
        kind="max", tol=float(p["dv_check_tolerance_mps"]), units="m/s")
    return [waypoint_check, dv_check]

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `middle_third_range_20_30m` scenario. I interpreted “distance” as the 3D Euclidean norm of the chaser’s RTN position and defined the middle third as nodes `floor(n_time/3)` through `floor(2*n_time/3)`, inclusive.

The scenario enforces a 20–30 m range band at those nodes. The solve was **optimal** and validation **PASS**: the maximum was 30 m, and the minimum was 20.0414 m. Validation used a 1 mm tolerance. Initial and final states use the standard pass-by defaults.

- Scenario files: [scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/middle_third_range_20_30m>)
- Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/middle_third_range_20_30m/runs/middle_third_ra-0400a9be/1>)
- Dashboard: [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/middle_third_range_20_30m-runs-middle_third_ra-0400a9be-1/dashboard.html>)
```

`constraint_candidate_template_middle_third_range_20_30m.py`:

```python
"""Scenario SCP constraints: remain in a 20–30 m RTN range band mid-trajectory."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.floor(float(p["window_start_fraction"]) * self.n_time))
        end = int(np.floor(float(p["window_end_fraction"]) * self.n_time))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}
        r_min = float(p["range_min_m"])
        r_max = float(p["range_max_m"])
        return [
            {
                "type": "convex",
                "label": "range_max_30m",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= r_max],
            },
            {
                "type": "non-convex",
                "label": "range_min_20m",
                "trigger_condition": window,
                "row_func": lambda z_row, psi_row: r_min - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
        ]

```

`validation_middle_third_range_20_30m.py`:

```python
"""Node validation for the middle-third range band."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.floor(float(p["window_start_fraction"]) * ctx.n_time))
    end = int(np.floor(float(p["window_end_fraction"]) * ctx.n_time))
    active = np.arange(start, end + 1)
    distance = np.linalg.norm(ctx.pos, axis=1)
    return [
        threshold_check("range_max_30m", distance, float(p["range_max_m"]), kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("range_min_20m", distance, float(p["range_min_m"]), kind="min", tol=1e-3, active=active, units="m"),
    ]

```

## Run 9

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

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
Solver status: stopped_unbounded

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

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
