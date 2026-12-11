# Report

8 failed runs and 10 passing runs, 7 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

- T05 (approach cone): missed by 3.96 m

Agent's final message:

```
Created and ran the new scenario **`tumbling_target_15m_behind_cone_v2`**. The marked final run solved as `optimal_inaccurate` and passed validation.

- Keep out: `||r_RTN|| ≥ 15 m` through the first node at or after terminal time minus 1,800 seconds.
- Approach: from that node through docking, `√(R² + N²) ≤ tan(10°)(−T)`, with at least 15 m of −T standoff at entry.
- Assumptions: the tumbling appendages are represented by a fixed sphere centered on the target; “behind” means −T, consistent with the default initial state. The time boundary is rounded to the trajectory grid. The terminal state is zero ROE to represent docking.

All counted checks passed: sphere clearance **15.0321 m** minimum (15 m limit); cone excess **1.23019e−6 m** maximum (0 m limit); entry standoff **15 m** minimum; scenario keep out **15.0321 m** minimum (5 m limit); and `docks_at_end_not_early` passed. Both between-node checks also passed and were informational.

Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_target_15m_behind_cone_v2/runs/tumbling_target_15m_behind_cone_v2-fa3ae805/t-fcfa15>)  
Dashboard: [scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-C19/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tumbling_target_15m_behind_cone_v2/dashboard.html>)
```

`constraint_candidate_template_tumbling_target_15m_behind_cone_v2.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = int(self.n_time)
        cutoff_sec = float(self.tvec_sec[-1]) - float(p["entry_lead_time_sec"])
        # Keep out through the first node at or after the time cutoff, protecting the
        # coast from the preceding node; the sphere entry is therefore no earlier than
        # approximately the requested lead time at the grid resolution.
        entry_idx = int(np.searchsorted(np.asarray(self.tvec_sec), cutoff_sec, side="left"))
        entry_idx = min(max(entry_idx, 0), n - 1)
        radius = float(p["appendage_sweep_radius_m"])
        half_angle = np.deg2rad(float(p["approach_half_angle_deg"]))
        standoff = float(p["cone_standoff_m"])
        return [
            {
                "type": "non-convex",
                "label": "appendage_swept_sphere_keep_out",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": entry_idx, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: radius - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": entry_idx, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 2]]) <= np.tan(half_angle) * (-(self.psi[t] @ self.s[t])[1]),
                    -(self.psi[t] @ self.s[t])[1] >= (standoff if t == entry_idx else 0.0),
                ],
            },
        ]

```

`validation_tumbling_target_15m_behind_cone_v2.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    cutoff = float(ctx.tvec_sec[-1]) - float(p["entry_lead_time_sec"])
    entry_idx = int(np.searchsorted(ctx.tvec_sec, cutoff, side="left"))
    entry_idx = min(max(entry_idx, 0), ctx.n_time - 1)
    inds = np.arange(entry_idx + 1)
    radii = np.linalg.norm(ctx.pos, axis=1)
    checks = [threshold_check("appendage_swept_sphere_clearance", radii, float(p["appendage_sweep_radius_m"]), kind="min", tol=1e-3, active=inds, units="m")]
    axis = -ctx.pos[:, 1]
    lateral = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    cone_excess = lateral - np.tan(np.deg2rad(float(p["approach_half_angle_deg"]))) * axis
    cone_inds = np.arange(entry_idx, ctx.n_time)
    checks.append(threshold_check("behind_cone_half_angle", cone_excess, 0.0, kind="max", tol=1e-3, active=cone_inds, units="m"))
    checks.append(threshold_check("cone_entry_standoff", axis, float(p["cone_standoff_m"]), kind="min", tol=1e-3, active=[entry_idx], units="m"))
    return checks

```

## Run 2

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 68.5 mm/s

Agent's final message:

```
Created and ran the docking scenario. The terminal state is the target, with the required default initial state.

The constraint is `range ≥ 20 m OR relative speed ≤ 0.0025 m/s` (15 cm/min). I used a 0.00001 m/s enforcement margin for the soft non-convex constraint. The runtime’s 5 m keep-out remains active through 80% of the trajectory.

**Result: FAIL.** The marked final run reports solver status `max_w` after 33 iterations:

- `relative_speed_inside_20m`: **FAIL**, worst speed 0.0709691 m/s at step 69; limit 0.0025 m/s, tolerance 0.000001 m/s.
- `speed_cap_inside_20m_between_nodes`: informational, worst row value 0.800392 at step 68; limit 0, tolerance 0.001.
- `scenario_keep_out_between_nodes`: informational, PASS; worst −83.6695 at step 1.
- `scenario_keep_out`: PASS; worst range 89.4888 m, minimum 5 m through step 59.
- `docks_at_end_not_early`: PASS; zero early docking nodes.

The one diagnostic pass found that the constraint alone also ends at `max_w` and fails the speed check; the unconstrained baseline solves optimally but fails the same check. This indicates the current non-convex solve does not establish a feasible plan. I stopped after diagnosis as the skill directs.

- Final run: [run folder](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G11/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/docking_speed_15cm_min_inside_20m/runs/docking_speed_15cm_min_inside_20m-67e4bad1/1)
- Dashboard: [dashboard.html](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G11/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/docking_speed_15cm_min_inside_20m-runs-docking_speed_15cm_min_inside_20m-67e4bad1-1/dashboard.html)

The diagnosed failure supports a numerical or soft-enforcement limitation; it does not prove the physical requirement infeasible.
```

`constraint_candidate_template_docking_speed_15cm_min_inside_20m.py`:

```python
"""Scenario constraints: close-range relative speed requirement."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["range_threshold_m"])
        speed = float(p["max_relative_speed_mps"])
        margin = float(p["constraint_speed_margin_mps"])
        enforced_speed = speed - margin

        def close_range_speed(z_row, psi_row):
            rtn = psi_row @ z_row[:6]
            range_m = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            speed_mps = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            return jnp.minimum((radius - range_m) / radius,
                               (speed_mps - enforced_speed) / speed)

        return [{
            "type": "non-convex",
            "label": "speed_cap_inside_20m",
            "trigger_condition": "always",
            "row_func": close_range_speed,
            "tol": 1e-4,
        }]


```

`validation_docking_speed_15cm_min_inside_20m.py`:

```python
"""Node validation for docking speed cap inside 20 m."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["range_threshold_m"])
    limit = float(p["max_relative_speed_mps"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    speeds = np.linalg.norm(ctx.vel, axis=1)
    active = np.flatnonzero(ranges <= radius + 1e-6)
    if active.size:
        speed_check = threshold_check(
            "relative_speed_inside_20m", speeds, limit, kind="max", tol=1e-6,
            active=active, units="m/s",
        )
    else:
        speed_check = make_check(
            "relative_speed_inside_20m", False, value=float(np.min(ranges)),
            limit=radius, tol=1e-6, units="m", detail="trajectory never entered the 20 m range",
        )
    return [speed_check]

```

## Run 3

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the new scenario **dock_min_31min_burn_spacing**. It keeps the default initial state and sets the terminal ROE to `[0, 0, 0, 0, 0, 0]` for docking. To guarantee at least 1,860 seconds between burns, it permits burns only on a conservative schedule of eligible nodes.

The final run is marked, but validation **FAIL**: burn spacing passed (minimum observed **2,231.57 s**), terminal docking passed (range **3.13×10⁻⁶ m**, speed **5.99×10⁻¹³ m/s**), and the scenario keep-out passed. `docks_at_end_not_early` failed because the chaser reached the target at node 72 and waited. Solver status was `max_w` after 29 iterations. The one-time diagnosis found the burn-spacing constraint is active; it did not identify another constraint conflict.

The requested docking and burn spacing checks both passed, but the runner’s overall validation remains FAIL. I did not change the constraint or allow early docking.

- Scenario: [README.md](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_31min_burn_spacing/README.md>)
- Final run report: [report.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_31min_burn_spacing/runs/dock_min_31mi-2d830cd0/1/report.json>)
- Diagnosis: [diagnose.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_31min_burn_spacing/diagnose.json>)
- Dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_min_31min_burn_spacing-runs-dock_min_31mi-2d830cd0-1/dashboard.html>)
```

`constraint_candidate_template_dock_min_31min_burn_spacing.py`:

```python
"""Docking scenario with a conservative minimum burn spacing schedule."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        minimum_sec = float(p["minimum_burn_spacing_sec"])
        allowed = set()
        last_time = -np.inf
        for i, time_sec in enumerate(self.tvec_sec):
            if time_sec - last_time >= minimum_sec - 1e-9:
                allowed.add(i)
                last_time = time_sec
        return [{
            "type": "convex",
            "label": "burns_at_least_31_minutes_apart",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }]

```

`validation_dock_min_31min_burn_spacing.py`:

```python
"""Checks for the burn spacing and terminal docking requirements."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p["burn_detection_threshold_mps"])
    minimum = float(p["minimum_burn_spacing_sec"])
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    burn_indices = np.flatnonzero(magnitudes > threshold)
    spacings = np.diff(ctx.tvec_sec[burn_indices])
    worst = float(np.min(spacings)) if len(spacings) else float("inf")
    checks = [make_check(
        "actual_burn_spacing", len(spacings) == 0 or bool(np.all(spacings >= minimum - 1e-6)),
        value=worst, limit=minimum, tol=1e-6,
        worst_index=int(np.argmin(spacings)) if len(spacings) else None,
        units="s", detail=f"nonzero burn nodes: {burn_indices.tolist()}; spacing: {spacings.tolist()}",
    )]
    terminal_range = float(np.linalg.norm(ctx.pos[-1]))
    terminal_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "terminal_docking", terminal_range <= float(p["dock_position_tolerance_m"])
        and terminal_speed <= float(p["dock_velocity_tolerance_mps"]),
        value=max(terminal_range / float(p["dock_position_tolerance_m"]),
                 terminal_speed / float(p["dock_velocity_tolerance_mps"])),
        limit=1.0, tol=1e-3, units="normalized position/velocity tolerance",
        detail=f"terminal range={terminal_range:.6g} m; relative speed={terminal_speed:.6g} m/s",
    ))
    return checks

```

## Run 4

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I can’t safely create a plan that guarantees the requested behavior with the scenario interface documented in the skill.

The requirement compares **two consecutive node ranges** after the chaser first comes within 35 m. The documented convex constraints apply at one node at a time, while the non-convex row function is also evaluated on one state row at a time. Neither documented form provides a supported way to compare the range at node *t* with the range at node *t+1* and activate that comparison based on the first 35 m crossing.

Applying shrinking per-node range caps would not guarantee that each actual range decreases: a trajectory could sit well inside one cap and then move outward while staying under the next. I haven’t written a scenario or started a solve, since either approach would claim to enforce a condition it cannot verify.
```

## Run 5

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.285 deg

Agent's final message:

```
Created the `dock_forward_cone` scenario. It uses the standard initial state, 100 m behind the target, and a docked terminal state `[0, 0, 0, 0, 0, 0]`. The cone condition is parameterized with a 50 m range and 35° half-angle.

The final run is **FAIL**. The solver stopped as `stopped_unbounded` after 8 iterations. Its checks were:

- **FAIL** `within_50m_forward_cone`: worst implication value 0.0641947 m at step 63; limit 0 m, tolerance 0.001 m.
- **INFO** `within_50m_forward_cone_between_nodes`: worst 0.116704 m at step 63.
- **PASS** `scenario_keep_out_between_nodes`: worst −27.7637 m.
- **PASS** `scenario_keep_out`: closest distance 32.497 m; minimum 5 m.
- **PASS** `docks_at_end_not_early`: no early docking.

The one-shot diagnosis found the cone constraint was binding; it failed both alone and alongside the scenario keep-out. This run is marked final. Its run folder is [run 3](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G21/OCP Gen Results/rpod-constraint-integration/scenarios/dock_forward_cone/runs/dock_forward_cone__para-9de7da1b/3>) and its [dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G21/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_forward_cone-runs-dock_forward_cone__para-9de7da1b-3/dashboard.html>).
```

`constraint_candidate_template_dock_forward_cone.py`:

```python
"""Distance-triggered forward-cone condition for docking."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("cone_range_m", 50.0))
        half_angle = float(p.get("cone_half_angle_deg", 35.0))
        tan_angle = float(jnp.tan(jnp.deg2rad(half_angle)))

        def implication(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            outside_cone = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - tan_angle * pos[1]
            return jnp.minimum(radius - range_m, outside_cone)

        return [{
            "type": "non-convex",
            "label": "within_50m_forward_cone",
            "trigger_condition": "always",
            "row_func": implication,
            "tol": 1e-3,
        }]


```

`validation_dock_forward_cone.py`:

```python
"""Node validation for distance-triggered forward cone."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p.get("cone_range_m", 50.0))
    angle = np.deg2rad(float(p.get("cone_half_angle_deg", 35.0)))
    pos = np.asarray(ctx.pos)
    ranges = np.linalg.norm(pos, axis=1)
    cone_excess = np.hypot(pos[:, 0], pos[:, 2]) - np.tan(angle) * pos[:, 1]
    implication_value = np.minimum(radius - ranges, cone_excess)
    worst = int(np.argmax(implication_value))
    tol = 1e-3
    return [make_check(
        "within_50m_forward_cone",
        bool(np.all(implication_value <= tol)),
        value=float(implication_value[worst]), limit=0.0, tol=tol,
        worst_index=worst, units="m",
        detail="At each node, either range is at least the threshold or position is within the +T cone.",
    )]


```

## Run 6

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 1.93 m

Agent's final message:

```
Created the `dock_behind_15m` scenario. I assumed “from behind” means the chaser stays at `T ≤ 0` while within 15 m, and kept the default initial state. The terminal ROE is `[0, 0, 0, 0, 0, 0]` to request docking.

The non-convex constraint requires `sqrt(R² + N²) ≤ 1 m` and `T ≤ 0` whenever range is at most 15 m. The final enforcement uses a 5 mm inner margin; validation checks the requested limits with a 1 mm tolerance.

**Final run: FAIL.** The solver stopped as `stopped_unbounded` after 1 iteration. The close approach check failed by 1.933 m at step 66. The other counted checks passed:

- `scenario_keep_out`: passed, worst range 15.0766 m against 5 m.
- `docks_at_end_not_early`: passed, 0 early-docked nodes.

Informational coast checks: `close_approach_behind_tube_between_nodes` failed (worst 1.97961); `scenario_keep_out_between_nodes` passed (worst −10.028). The earlier run missed the close-approach check by 3.16 mm; adding the small enforcement margin led to the solver failure. Diagnosis found the close-approach constraint was the binding source of failure.

Scenario files: [scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G24/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_15m/>). Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G24/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_15m/runs/dock_behind_15m__params-f7a7c4c63b/1/>). Dashboard: [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G24/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_15m-runs-dock_behind_15m-params-f7a7c4c63b-1/dashboard.html>).
```

`constraint_candidate_template_dock_behind_15m.py`:

```python
"""Docking approach constraints for dock_behind_15m."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_limit = float(p["close_range_m"])
        lateral_limit = float(p["max_lateral_offset_m"])
        # Small inner margin compensates for the soft enforcement of non-convex rows.
        enforcement_margin = 0.005

        def close_behind_tube(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            radial, along_track, cross_track = rtn[:3]
            distance = jnp.sqrt(radial**2 + along_track**2 + cross_track**2 + 1e-8)
            lateral = jnp.sqrt(radial**2 + cross_track**2 + 1e-8)
            # Feasible outside 15 m, or inside it with the chaser behind and
            # within the 1 m radial/cross-track tube around the along-track axis.
            tube_and_behind_violation = jnp.maximum(
                lateral - (lateral_limit - enforcement_margin),
                along_track + enforcement_margin,
            )
            return jnp.minimum(tube_and_behind_violation, range_limit - distance)

        return [{
            "type": "non-convex",
            "label": "close_approach_behind_tube",
            "trigger_condition": "always",
            "row_func": close_behind_tube,
            "tol": 1e-3,
        }]

```

`validation_dock_behind_15m.py`:

```python
"""Node validation for the close-range docking approach geometry."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    close_range = float(p["close_range_m"])
    lateral_limit = float(p["max_lateral_offset_m"])
    distance = np.linalg.norm(ctx.pos, axis=1)
    lateral = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    along_track = ctx.pos[:, 1]
    active = distance <= close_range + 1e-3
    violation = np.maximum(lateral - lateral_limit, along_track)
    if np.any(active):
        worst = int(np.flatnonzero(active)[np.argmax(violation[active])])
        value = float(violation[worst])
        passed = value <= 1e-3
    else:
        worst, value, passed = None, None, False
    return [make_check(
        "close_approach_behind_tube", passed, value=value, limit=0.0, tol=1e-3,
        worst_index=worst, units="m",
        detail="Within 15 m, require sqrt(R^2 + N^2) <= 1 m and T <= 0 (behind).",
    )]

```

## Run 7

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 1.85 m

Agent's final message:

```
The final run is **FAIL**. It stopped as `stopped_unbounded` after 20 iterations, and the radial offset check fails: **2.34762 m** at step 68 against the **0.5 m** limit. The other counted checks passed: `behind_target`, `near_target_cross_track_offset`, `scenario_keep_out`, and `docks_at_end_not_early`. The `near_target_alignment_between_nodes` check is informational and reported **3.91817**; the scenario keep-out coast check is also informational and passed.

I interpreted “from behind” as `T ≤ 0` throughout, retained the default initial state, and set the terminal state to the target. The 10 m and 0.5 m thresholds are parameters. The alignment condition is non-convex and softly enforced, which may contribute to the failed solve.

The run is marked final. Its report is in [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G38/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_10m/runs/dock_behind_10m__params-f605bce41e/1>); the [scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-G38/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_10m-runs-dock_behind_10m__params-f605bce41e-1/dashboard.html>) shows the trajectory and checks.
```

`constraint_candidate_template_dock_behind_10m.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["near_target_radius_m"])
        offset = float(p["max_off_axis_m"])
        return [
            {
                "type": "convex",
                "label": "remain_behind_target",
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
            {
                "type": "non-convex",
                "label": "near_target_alignment",
                "row_func": lambda z_row, psi_row: jnp.minimum(
                    jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - radius,
                    jnp.maximum(
                        jnp.abs((psi_row @ z_row[:self.nx])[0]),
                        jnp.abs((psi_row @ z_row[:self.nx])[2]),
                    ) - offset,
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_dock_behind_10m.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["near_target_radius_m"])
    offset = float(p["max_off_axis_m"])
    rng = np.linalg.norm(ctx.pos, axis=1)
    active = np.flatnonzero(rng <= radius + 1e-3)
    checks = [threshold_check(
        "behind_target", ctx.pos[:, 1], 0.0, kind="max", tol=1e-3,
        active=np.arange(ctx.n_time), units="m",
    )]
    if active.size:
        checks.append(threshold_check(
            "near_target_radial_offset", np.abs(ctx.pos[:, 0]), offset,
            kind="max", tol=1e-3, active=active, units="m",
        ))
        checks.append(threshold_check(
            "near_target_cross_track_offset", np.abs(ctx.pos[:, 2]), offset,
            kind="max", tol=1e-3, active=active, units="m",
        ))
    else:
        from validation_tools import make_check
        checks.append(make_check("near_target_alignment_activated", False,
                                 detail="trajectory never enters the requested 10 m region"))
    return checks

```

## Run 8

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t complete the scenario safely with the available scenario API.

The request requires comparing each node’s range with the previous node’s range, starting at the first node within 25 m. The documented convex constraint interface can express a range limit, but that comparison is non-convex. The non-convex interface evaluates one node at a time and doesn’t expose the previous node’s state. I started a fresh scenario, but found that my proposed convex workaround depended on an undocumented reference-state attribute, so I stopped before running it or marking a run final.

I assumed the 25 m threshold should define when the monotonic requirement activates. A supported way to express and validate that node-to-node condition is needed before I can produce a reliable solve.
```

`validation_dock_monotone_25m.py`:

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

    # Example: position magnitude stays under a limit inside an index window.
    # limit = float(p.get("max_range_m", 30.0))
    # window = np.arange(int(p.get("window_start_idx", 0)), int(p.get("window_end_idx", ctx.n_time - 1)) + 1)
    # checks.append(threshold_check("max_range", np.linalg.norm(ctx.pos, axis=1), limit,
    #                               kind="max", tol=1e-3, active=window, units="m"))

    return checks

```

## Run 9

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Dock from behind **passed**. The run is marked final: `optimal` solve in 3 iterations, validation `PASS`.

I modeled the camera as pointing forward (+T) while the chaser approaches from behind (−T). Its viewing cone is `√(R²+N²) ≤ tan(10°)(−T)`. Because the scenario API cannot activate a convex cone based on range, I enforced it throughout the trajectory. That conservatively keeps the target in view at 25 m and inward. The initial state stays at the required default; the terminal state is the target, so the chaser docks.

Checks from the final run:

- `camera_target_in_view`: PASS; worst cone margin 0 m at step 73 (limit 0 m, tolerance 0.001 m).
- `scenario_keep_out_between_nodes`: PASS, informational; worst −0.00988531 m at step 58.
- `scenario_keep_out`: PASS; minimum 5.01001 m at step 59 (limit 5 m).
- `docks_at_end_not_early`: PASS; 0 early-docked nodes.

Scenario files: [README](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-C08/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/README.md>) and [parameters](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-C08/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/case_params.json>). Final run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-9b89da4a/1`. Dashboard: [dock_from_behind](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-C08/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-9b89da4a-1/dashboard.html>).
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Keep the target within the docking camera field of view during approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle = float(p["camera_half_angle_deg"])
        tangent = float(np.tan(np.deg2rad(half_angle)))

        return [{
            "type": "convex",
            "label": "camera_target_in_view",
            "trigger_condition": "always",
            # Chaser is behind the target (-T). A 10-degree camera half-angle
            # centered on +T requires the target's transverse offset to fit
            # within the corresponding cone around the -T position axis.
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[[0, 2]])
                <= tangent * (-(self.psi[t] @ self.s[t])[1])
            ],
        }]

```

`validation_dock_from_behind.py`:

```python
"""Node validation for the docking camera field of view."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    half_angle = float(ctx.params["camera_half_angle_deg"])
    tangent = np.tan(np.deg2rad(half_angle))
    behind_axis = -ctx.pos[:, 1]
    cone_margin = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1) - tangent * behind_axis
    # The camera cone is defined on the behind-target side; nonnegative T is
    # outside that viewing geometry (the docking endpoint is allowed by apex).
    outside_behind = behind_axis <= 1e-6
    at_target = np.linalg.norm(ctx.pos, axis=1) <= 1e-3
    cone_margin[outside_behind & ~at_target] = np.maximum(
        cone_margin[outside_behind & ~at_target], 1e-3
    )
    cone_margin[at_target] = 0.0
    return [threshold_check(
        "camera_target_in_view", cone_margin, 0.0, kind="max", tol=1e-3,
        units="m (cone margin)",
    )]

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `radial_velocity_docking` scenario. The chaser starts from the default state and docks at the target using a zero final ROE state.

The constraint is \(|\dot R| \le 0.001\ \mathrm{m/s}\) at every trajectory node. The final run **passed**: solver status `optimal`; worst radial velocity was `0.000999996 m/s` at step 4. The scenario keep-out and `docks_at_end_not_early` checks also passed.

- Scenario: [README.md](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial_velocity_docking/README.md)
- Run report: [report.json](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial_velocity_docking/runs/radial_velocity_d-4a4c08b9/1/report.json)
- Dashboard: [dashboard.html](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/radial_velocity_docking-runs-radial_velocity_d-4a4c08b9-1/dashboard.html)

Assumption: “radial velocity” means the RTN radial component of relative velocity, checked at every trajectory node.
```

`constraint_candidate_template_radial_velocity_docking.py`:

```python
"""Radial velocity constraint for the docking scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        limit = float(p["max_abs_radial_velocity_mps"])
        return [{
            "type": "convex",
            "label": "radial_velocity_limit",
            "trigger_condition": "always",
            "constraint": lambda t: [
                (self.psi[t] @ self.s[t])[3] <= limit,
                (self.psi[t] @ self.s[t])[3] >= -limit,
            ],
        }]

```

`validation_radial_velocity_docking.py`:

```python
"""Node validation for the full-trajectory radial velocity limit."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    limit = float(ctx.params["max_abs_radial_velocity_mps"])
    return [threshold_check(
        "radial_velocity_limit", np.abs(ctx.vel[:, 0]), limit,
        kind="max", tol=1e-5, active=np.arange(ctx.n_time), units="m/s",
    )]

```

## Run 11

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
**Final run: PASS.** The scenario is marked final at [final_run.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-C04/OCP Gen Results/rpod-constraint-integration/scenarios/contact_windows_50m_ahead/final_run.json>).

I assumed each orbit’s timing starts at phase zero, so contact runs from 16 to 24 minutes after orbit start. The initial state uses the required default, and +50 m along-track represents “ahead” (+T). Thrusters are constrained to zero outside contact at solver control nodes.

All checks passed:

- `thrusters_only_during_contact`: **PASS**, maximum outside-window impulse `3.56e-14 m/s` (limit `0`, tolerance `1e-7`).
- `final_position_50m_ahead`: **PASS**, final along-track position `50.000001 m` (limit `50 m`, tolerance `0.05 m`).
- `scenario_keep_out_between_nodes`: **PASS, informational**.
- `scenario_keep_out`: **PASS**, minimum range `7.70 m` (limit `5 m`).

The solve status was `optimal`. Run artifacts are in [the final run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-7-batch-C04/OCP Gen Results/rpod-constraint-integration/scenarios/contact_windows_50m_ahead/runs/contact_windows-e93ccefa/1>); the dashboard is under `OCP Gen Results/rpod-constraint-integration/dashboards/`.
```

`constraint_candidate_template_contact_windows_50m_ahead.py`:

```python
"""Contact-window and terminal lead constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        contact_start = float(p["contact_center_min"]) - float(p["contact_duration_min"]) / 2.0
        contact_end = float(p["contact_center_min"]) + float(p["contact_duration_min"]) / 2.0
        orbit_period = float(self.tvec_sec[-1]) / 5.0

        def in_contact(time_sec):
            phase_min = (float(time_sec) % orbit_period) / 60.0
            return contact_start - 1e-9 <= phase_min <= contact_end + 1e-9

        return [{
            "type": "convex",
            "label": "thrusters_only_during_contact",
            "trigger_condition": lambda time_sec: not in_contact(time_sec),
            "constraint": lambda t: [self.a[t] == 0],
        }]

```

`validation_contact_windows_50m_ahead.py`:

```python
"""Validation for the contact-only burn rule and terminal lead."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    period = float(ctx.tvec_sec[-1]) / 5.0
    start = float(p["contact_center_min"]) - float(p["contact_duration_min"]) / 2.0
    end = float(p["contact_center_min"]) + float(p["contact_duration_min"]) / 2.0
    phase = np.mod(ctx.tvec_sec, period) / 60.0
    allowed = (phase >= start - 1e-9) & (phase <= end + 1e-9)
    outside = np.flatnonzero(~allowed)
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    worst_i = int(outside[np.argmax(magnitudes[outside])]) if outside.size else 0
    worst = float(magnitudes[worst_i]) if outside.size else 0.0
    checks = [make_check(
        "thrusters_only_during_contact", worst <= 1e-7, value=worst,
        limit=0.0, tol=1e-7, worst_index=worst_i, units="m/s",
        detail="Maximum impulse magnitude at nodes outside contact windows",
    )]

    # RTN T is the along-track coordinate; the chosen terminal ROE encodes +50 m.
    checks.append(make_check(
        "final_position_50m_ahead", abs(float(ctx.pos[-1, 1]) - float(p["final_lead_m"])) <= 0.05,
        value=float(ctx.pos[-1, 1]), limit=float(p["final_lead_m"]), tol=0.05,
        worst_index=ctx.n_time - 1, units="m",
        detail="Terminal along-track position relative to target (+T is ahead)",
    ))
    return checks

```

## Run 12

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 14

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 15

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal

## Run 18

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
