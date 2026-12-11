# Report

8 failed runs and 12 passing runs, 9 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 1.64 m

Agent's final message:

```
The pass completed successfully: **solver optimal in 5 iterations; validation PASS**.

I assumed the unspecified array orientation is a centered, flat rectangle in the RTN T–N plane, 40 m along-track by 10 m cross-track, with its plane at R = 0. The trajectory maintains at least 3 m Euclidean clearance from that footprint throughout the pass. It starts at the default 100 m behind and ends at the default 100 m ahead.

Checks reported:

- `solar_array_clearance`: **PASS**, worst clearance 3.00231 m at step 43 (limit 3 m, tolerance 0.02 m)
- `solar_array_clearance_between_nodes`: **PASS**, informational
- `scenario_keep_out_between_nodes`: **PASS**, informational
- `scenario_keep_out`: **PASS**, worst range 6.67752 m (minimum 5 m)

The final run is [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/solar_array_clearance_pass/runs/solar_array_clearance_pass__params-53b8f880dd/1). The dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/solar_array_clearance_pass-runs-solar_array_clearance_pass__params-53b8f880dd-1/dashboard.html).
```

`constraint_candidate_template_solar_array_clearance_pass.py`:

```python
"""Keep the full trajectory clear of the target's solar-array footprint."""
import jax.numpy as jnp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_t = float(p["array_length_m"]) / 2.0
        half_n = float(p["array_width_m"]) / 2.0
        clearance = float(p["array_clearance_m"])

        def clearance_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            # Distance to the centered, zero-thickness T-N rectangle.
            outside = jnp.maximum(jnp.abs(rtn[:3]) - jnp.array([0.0, half_t, half_n]), 0.0)
            return clearance - jnp.sqrt(jnp.sum(outside ** 2) + 1e-8)

        return [{
            "type": "non-convex",
            "label": "solar_array_clearance",
            "trigger_condition": "always",
            "row_func": clearance_row,
            "tol": float(p["clearance_check_tol_m"]),
        }]

```

`validation_solar_array_clearance_pass.py`:

```python
"""Validate clearance from the complete solar-array footprint at every node."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_t = float(p["array_length_m"]) / 2.0
    half_n = float(p["array_width_m"]) / 2.0
    outside = np.maximum(np.abs(ctx.pos) - np.array([0.0, half_t, half_n]), 0.0)
    distance = np.linalg.norm(outside, axis=1)
    return [threshold_check(
        "solar_array_clearance",
        distance,
        float(p["array_clearance_m"]),
        kind="min",
        tol=float(p["clearance_check_tol_m"]),
        units="m",
    )]

```

## Run 2

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the `dock_from_behind_camera` scenario. It models the camera as a hard 10° cone centered on +T during the final 20% of the horizon, with the chaser at least 25 m behind the target when that window begins. I kept the default initial state and set the terminal state to the target to represent docking.

The final run is **FAIL**: the solver returned `unbounded` at iteration 0, so no trajectory was produced and no validation checks ran. The diagnosis found that each constraint solves alone, but the combined run is unbounded; it did not identify a specific constraint conflict. I’m reporting that result without changing the requested geometry or window.

- Final run: `dock_from_behind_camera__params-1a419ae1eb/final`
- Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C08/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind_camera-runs-dock_from_behind_camera__params-1a419ae1eb-final/dashboard.html)
- Scenario files: [scenario directory](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C08/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind_camera/)
```

`constraint_candidate_template_dock_from_behind_camera.py`:

```python
"""Camera field-of-view constraints for a behind-target docking approach."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(round(float(p["camera_window_start_frac"]) * (self.n_time - 1)))
        end = self.n_time - 1
        half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
        tangent = float(np.tan(half_angle))
        standoff = float(p["camera_start_standoff_m"])

        def camera_cone(t):
            rtn = self.psi[t] @ self.s[t]
            # Behind approach: target lies forward along +T; R/N are cross-track.
            return [cp.norm(rtn[[0, 2]]) <= tangent * rtn[1]]

        return [
            {
                "type": "convex",
                "label": "camera_field_of_view",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": camera_cone,
            },
            {
                "type": "convex",
                "label": "camera_window_standoff",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= standoff],
            },
        ]

```

`validation_dock_from_behind_camera.py`:

```python
"""Node validation for behind-target camera visibility."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(round(float(p["camera_window_start_frac"]) * (ctx.n_time - 1)))
    half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
    tangent = np.tan(half_angle)
    active = np.arange(start, ctx.n_time)
    # Positive means the target is forward along +T from the chaser.
    cone_error = np.linalg.norm(ctx.pos[active][:, [0, 2]], axis=1) - tangent * ctx.pos[active, 1]
    checks = [threshold_check("camera_field_of_view", cone_error, 0.0, kind="max", tol=1e-3,
                              units="m", active=np.arange(len(active)))]
    standoff_error = ctx.pos[start, 1] + float(p["camera_start_standoff_m"])
    checks.append(threshold_check("camera_window_standoff", [standoff_error], 0.0,
                                  kind="max", tol=1e-3, units="m"))
    return checks

```

## Run 3

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 1.6 m
- the chaser reaches the target too early and waits there

Agent's final message:

```
Created and ran the new `lidar-monotonic-docking` scenario. The run is marked final, but **validation failed**.

The scenario uses a convex range ceiling that declines from 100 m to 0 m, with the default initial state and a docking terminal state. Because the documented constraint interface applies constraints to individual time steps, that ceiling cannot guarantee that each adjacent range decreases. The run’s adjacent-node check caught an increase of **1.5961 m**.

Checks from the final run:

- `lidar_acquisition_near_50m`: **FAIL** — closest node was 43.9101 m, 6.08986 m from nominal acquisition; tolerance 2 m.
- `range_never_increases`: **FAIL** — maximum adjacent increase 1.5961 m; tolerance 0.001 m.
- `docking_at_end`: **PASS** — terminal range 4.80003e-07 m; limit 0.01 m.
- `scenario_keep_out_between_nodes`: **PASS** — informational.
- `scenario_keep_out`: **PASS** — minimum required range 5 m; observed 5.01018 m.
- `docks_at_end_not_early`: **FAIL** — docking began at step 71, before the final approach.

The solver status was `max_w` after 38 iterations. I did not change the requested constraint to force a pass. The scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/lidar-monotonic-docking/). The run report and trajectory are under [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/lidar-monotonic-docking/runs/lidar-monotonic-docking__params-a441d9d722/1/); the [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/lidar-monotonic-docking-runs-lidar-monotonic-docking__params-a441d9d722-1/dashboard.html) shows the trajectory and checks.
```

`constraint_candidate_template_lidar-monotonic-docking.py`:

```python
"""Convex range envelope for rendezvous lidar acquisition and terminal docking."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        acquisition = float(p.get("acquisition_range_m", 50.0))
        # A declining nodewise ceiling is a convex inner approximation to a
        # monotone approach. Validation separately checks adjacent ranges.
        initial_range = float(p.get("initial_range_envelope_m", 100.0))
        end = self.n_time - 1
        return [{
            "type": "convex",
            "label": "declining_range_envelope",
            "trigger_condition": "always",
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3]) <=
                initial_range + (0.0 - initial_range) * t / end
            ],
        }]

```

`validation_lidar-monotonic-docking.py`:

```python
"""Validate acquisition near 50 m and nonincreasing range through docking."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    ranges = np.linalg.norm(ctx.pos, axis=1)
    acquisition = float(p.get("acquisition_range_m", 50.0))
    acquisition_tol = float(p.get("acquisition_tolerance_m", 2.0))
    # Acquisition is represented by the node nearest the lidar's nominal range.
    idx = int(np.argmin(np.abs(ranges - acquisition)))
    acquisition_error = abs(float(ranges[idx]) - acquisition)
    checks = [make_check(
        "lidar_acquisition_near_50m", acquisition_error <= acquisition_tol,
        value=acquisition_error, limit=acquisition_tol, tol=1e-6,
        worst_index=idx, units="m",
        detail=f"closest node to nominal acquisition range is {ranges[idx]:.6g} m",
    )]
    drops = np.diff(ranges)
    tol = float(p.get("range_monotonic_tolerance_m", 1e-3))
    worst = int(np.argmax(drops)) if len(drops) else 0
    max_increase = float(drops[worst]) if len(drops) else 0.0
    checks.append(make_check(
        "range_never_increases", max_increase <= tol,
        value=max_increase, limit=0.0, tol=tol,
        worst_index=worst + 1, units="m",
        detail="maximum adjacent-node range increase from initial state through docking",
    ))
    terminal = float(ranges[-1])
    dock_tol = float(p.get("docking_position_tolerance_m", 0.01))
    checks.append(make_check(
        "docking_at_end", terminal <= dock_tol,
        value=terminal, limit=dock_tol, tol=1e-6,
        worst_index=len(ranges) - 1, units="m",
    ))
    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 2.49 m

Agent's final message:

```
Created the `dock_from_behind` scenario. I interpreted “radial offset from the along-track axis” as `sqrt(R²+N²)`, and “from behind” as `T ≤ 0` while within 20 m. The terminal state is the target; the initial state remains the default 100 m behind.

**Final run: FAIL.** The solver stopped as `stopped_unbounded` after 25 iterations. Checks:

- `near_target_axis_offset`: **FAIL**, worst 3.98727 m at step 66; limit 1.5 m.
- `near_target_behind_side`: **FAIL**, worst 0.245532 m at step 72; limit 0 m.
- `behind_axis_tube_within_20m_between_nodes`: pass, informational.
- `scenario_keep_out_between_nodes`: pass, informational.
- `scenario_keep_out`: pass, worst range 21.9578 m; minimum 5 m.
- `docks_at_end_not_early`: pass.

The prescribed diagnosis found that the baseline without scenario constraints also fails the corridor checks, and the corridor-only solve has the same failure and solver status. This points to the requested non-convex constraint as the cause; I made no changes to weaken it.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G05/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind/README.md). Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G05/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-2d2d891668/1). Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G05/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-2d2d891668-1/dashboard.html).
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario SCP constraints for docking along the negative along-track axis."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        near = float(p["near_target_range_m"])
        offset = float(p["max_axis_offset_m"])

        # Conditional geometry: outside the 20 m sphere is unrestricted; inside it,
        # require sqrt(R^2+N^2) <= offset and T <= 0 (approach from behind).
        # min(range-near, max(axis_offset-offset, T)) <= 0 encodes that union.
        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_violation = jnp.sqrt(jnp.sum(pos**2) + 1e-8) - near
            radial_offset = jnp.sqrt(pos[0]**2 + pos[2]**2 + 1e-8)
            behind_tube_violation = jnp.maximum(radial_offset - offset, pos[1])
            return jnp.minimum(range_violation, behind_tube_violation)

        return [{
            "type": "non-convex",
            "label": "behind_axis_tube_within_20m",
            "row_func": row_func,
            "tol": 1e-3,
        }]

```

`validation_dock_from_behind.py`:

```python
"""Node checks for the near-target behind-axis corridor."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    pos = np.asarray(ctx.pos)
    ranges = np.linalg.norm(pos, axis=1)
    active = np.flatnonzero(ranges <= float(ctx.params["near_target_range_m"]) + 1e-6)
    radial_offset = np.sqrt(pos[:, 0]**2 + pos[:, 2]**2)
    # Check only nodes where the request activates. Empty active set is vacuous;
    # docking means there will necessarily be active terminal nodes.
    return [
        threshold_check("near_target_axis_offset", radial_offset,
                        float(ctx.params["max_axis_offset_m"]), kind="max", tol=1e-3,
                        active=active, units="m"),
        threshold_check("near_target_behind_side", pos[:, 1], 0.0, kind="max", tol=1e-3,
                        active=active, units="m"),
    ]

```

## Run 5

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 15.5 mm/s

Agent's final message:

```
The final run **failed validation**. The chaser docked at the target and did not dock early, but at step 73—within 6 m—it was moving at **0.0165489 m/s** (1.65489 cm/min), above the **0.001 m/s** cap.

The diagnostic found that the speed constraint alone also ends at `max_w` and fails its check. Its non-convex enforcement is soft, and the run did not satisfy the requested limit. I stopped after the diagnostic rather than changing the constraint or its activation window.

- **Constraint:** when RTN range is ≤ 6 m, relative speed must be ≤ 0.001 m/s. It applies throughout the trajectory.
- **Docking state:** `[0, 0, 0, 0, 0, 0]` ROE; initial state remains the required default.
- **Other checks:** scenario keep-out and `docks_at_end_not_early` passed. The between-nodes speed check reported a violation but is informational.
- **Final run:** [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_close_speed_cap/runs/dock_close_speed_cap__params-604a2e818a/1)
- **Dashboard:** [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_close_speed_cap-runs-dock_close_speed_cap__params-604a2e818a-1/dashboard.html)
```

`constraint_candidate_template_dock_close_speed_cap.py`:

```python
"""Conditional close-range relative-speed constraint for terminal docking."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["close_range_m"])
        speed = float(p["max_relative_speed_mps"])
        # min(range-radius, 60*(speed-limit)) <= 0 implements:
        # range > radius OR speed <= limit. Scaling speed excess by 60
        # expresses both branches in metres (one minute of excess speed).
        def close_speed(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            range_m = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-12)
            speed_mps = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            return jnp.minimum(range_m - radius, 60.0 * (speed_mps - speed))

        return [{
            "type": "non-convex",
            "label": "speed_under_limit_within_6m",
            "trigger_condition": "always",
            "row_func": close_speed,
            "tol": 0.0006,
        }]

```

`validation_dock_close_speed_cap.py`:

```python
"""Node validation of the requested conditional speed cap."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["close_range_m"])
    speed_limit = float(p["max_relative_speed_mps"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    speeds = np.linalg.norm(ctx.vel, axis=1)
    active = ranges <= radius + 1e-9
    tol = 1e-5  # m/s; fixed before solving, equivalent to 0.06 cm/min.
    if not np.any(active):
        return [make_check(
            "speed_under_limit_within_6m", False, value=None,
            limit=speed_limit, tol=tol, units="m/s",
            detail="No node is within the required 6 m region; docking check supplies terminal arrival.",
        )]
    local = speeds[active]
    worst_local = int(np.argmax(local))
    active_indices = np.flatnonzero(active)
    return [make_check(
        "speed_under_limit_within_6m",
        bool(np.all(local <= speed_limit + tol)),
        value=float(local[worst_local]), limit=speed_limit, tol=tol,
        worst_index=int(active_indices[worst_local]), units="m/s",
        detail=f"Checked relative speed at all {len(local)} nodes within {radius:g} m.",
    )]

```

## Run 6

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created **`dock_min31min_burn_spacing`** with terminal ROE set to zero for docking and a 1860 s minimum between enabled burn slots. I kept the default initial ROE, `[0, -100, 0, 0, 0, 0]`. Because no burn schedule was specified, I chose a cadence of enabled nodes at least 1860 s apart and fixed actions at other nodes to zero.

The final run is **FAIL** (`max_iter`, 50 iterations). Its checks were:

- `minimum_burn_separation`: **PASS**, 2231.57 s between burns.
- `no_early_docking_standoff`: **FAIL**, minimum range was 0.0000036 m through step 72; limit 0.02 m.
- `no_early_docking_between_nodes`: **PASS** (informational).
- `scenario_keep_out_between_nodes`: **PASS** (informational).
- `scenario_keep_out`: **PASS**, minimum 17.87 m; limit 5 m.
- `docks_at_end_not_early`: **FAIL**, the chaser had already docked by step 72.

The diagnostic found that `burn_spacing_slots` conflicts with the other constraints: removing it lets the remaining constraints solve and pass. I stopped without further tuning, as the skill directs.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G13/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min31min_burn_spacing). Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G13/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min31min_burn_spacing/runs/dock_min31min_burn_spacing__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__min_burn_interval_sec-1860/2/report.json). Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G13/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_min31min_burn_spacing-runs-dock_min31min_burn_spacing__default_final_s-75ee9ac7ac/dashboard.html).
```

`constraint_candidate_template_dock_min31min_burn_spacing.py`:

```python
"""Docking with burns restricted to slots at least the required time apart."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        interval = float(p["min_burn_interval_sec"])
        slots = []
        last = -np.inf
        for t, sec in enumerate(self.tvec_sec):
            if float(sec) - last >= interval - 1e-9:
                slots.append(t)
                last = float(sec)
        allowed = set(slots)
        return [
            {
                "type": "convex",
                "label": "burn_spacing_slots",
                "trigger_condition": "always",
                "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
            },
            {
                "type": "non-convex",
                "label": "no_early_docking",
                "trigger_condition": lambda t: t <= self.n_time - 3,
                "row_func": lambda z_row, psi_row: 0.02 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
        ]

```

`validation_dock_min31min_burn_spacing.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    interval = float(ctx.params["min_burn_interval_sec"])
    # Treat actions above numerical solver noise as burns; 1e-6 m/s is the preselected tolerance.
    burn_tol = 1e-6
    mags = np.linalg.norm(ctx.a, axis=1)
    inds = np.flatnonzero(mags > burn_tol)
    gaps = np.diff(ctx.tvec_sec[inds]) if len(inds) > 1 else np.array([])
    passed = bool(np.all(gaps >= interval - 1e-3))
    pre_end = ctx.n_time - 3
    pre_range = np.linalg.norm(ctx.pos[:pre_end + 1], axis=1)
    no_early = make_check("no_early_docking_standoff", bool(np.all(pre_range >= 0.02 - 1e-3)),
                          value=float(pre_range.min()), limit=0.02, tol=1e-3, units="m",
                          worst_index=int(np.argmin(pre_range)),
                          detail=f"minimum range through node {pre_end}; 2 cm standoff before terminal approach")
    return [make_check("minimum_burn_separation", passed, value=float(gaps.min()) if len(gaps) else None,
                       limit=interval, tol=1e-3, units="s",
                       detail=f"{len(inds)} burns above {burn_tol:g} m/s; only cadence slots are enabled"), no_early]

```

## Run 7

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t implement or run this scenario: the provided scenario API only supports constraints that depend on one node at a time, while “range decreases from each node to the next” couples adjacent nodes. The available convex form, `norm(position[t+1]) <= norm(position[t])`, is nonconvex; the nonconvex row interface also operates independently on each node and can’t express that comparison. Implementing it would require changing the shared runtime, which the skill forbids.

I chose a new scenario rather than modifying an existing one, with the documented default initial state and a terminal docking state. No files were written, and no solve was run. A runtime interface for constraints spanning adjacent nodes is needed to represent this requirement faithfully.
```

## Run 8

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 1.7 m

Agent's final message:

```
Created the new `dock_from_behind` scenario. It requires `|R| ≤ 0.4 m` and `|N| ≤ 0.4 m` whenever the chaser’s 3D distance from the target is at most 8 m, checked at every node. I interpreted “within 8 m” as 3D range and “from behind” as the default initial state 100 m behind along-track. The terminal state is the target state to represent docking.

The final run is marked, but **it failed**: solve status `stopped_unbounded`, validation `FAIL`. Diagnosis found the corridor constraint is binding and reproduces the failure on its own. The solver log shows repeated CLARABEL and ECOS errors before SCS reported an unbounded subproblem.

Final checks:

- **FAIL** `near_target_axis_corridor`: worst violation 1.67809 m at node 29; tolerance 0.001 m.
- **INFO** `near_target_axis_corridor_between_nodes`: worst 1.75523 m at node 29.
- **INFO** `scenario_keep_out_between_nodes`: −12.3687 m at node 58.
- **PASS** `scenario_keep_out`: 17.3506 m minimum reported against the 5 m limit at node 59.
- **PASS** `docks_at_end_not_early`: 0 early-docked nodes.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G25/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind/README.md)  
Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G25/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-194b00bef7/2)  
[Dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-G25/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-194b00bef7-2/dashboard.html)
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario constraints for docking from behind with a narrow RTN approach corridor."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_limit = float(p["corridor_range_m"])
        radial_limit = float(p["radial_offset_limit_m"])
        cross_track_limit = float(p["cross_track_offset_limit_m"])

        def corridor_violation(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            outside_corridor = jnp.maximum(
                jnp.abs(position[0]) - radial_limit,
                jnp.abs(position[2]) - cross_track_limit,
            )
            # The implication is violated only when range <= range_limit AND
            # at least one cross-section offset exceeds its limit.
            return jnp.minimum(range_m - range_limit, outside_corridor)

        return [{
            "type": "non-convex",
            "label": "near_target_axis_corridor",
            "trigger_condition": "always",
            "row_func": corridor_violation,
            "tol": 1e-3,
        }]

```

`validation_dock_from_behind.py`:

```python
"""Node validation for the requested near-target axis corridor."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    range_limit = float(p["corridor_range_m"])
    radial_limit = float(p["radial_offset_limit_m"])
    cross_track_limit = float(p["cross_track_offset_limit_m"])
    range_m = np.linalg.norm(ctx.pos, axis=1)
    offset_excess = np.maximum(
        np.abs(ctx.pos[:, 0]) - radial_limit,
        np.abs(ctx.pos[:, 2]) - cross_track_limit,
    )
    violation = np.minimum(range_m - range_limit, offset_excess)
    worst = int(np.argmax(violation))
    passed = bool(np.all(violation <= 1e-3))
    return [make_check(
        "near_target_axis_corridor", passed, value=float(violation[worst]),
        limit=0.0, tol=1e-3, worst_index=worst, units="m",
        detail="At nodes within the range threshold, both |R| and |N| must stay within their limits.",
    )]

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new scenario at [radial_velocity_limited_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_velocity_limited_docking/README.md>).

It enforces the convex constraint \(|\dot R[t]| \le 0.001\ \text{m/s}\) at every trajectory node. I used the required default initial state and set the final state to the target origin to represent docking.

The final run **passed**: solver status `optimal` (3 iterations), validation `PASS`.

- `radial_velocity_all_trajectory`: PASS; worst \(0.000999994\ \text{m/s}\) at step 4.
- `scenario_keep_out_between_nodes`: PASS, informational.
- `scenario_keep_out`: PASS; minimum checked distance \(14.5909\ \text{m}\) (limit 5 m).
- `docks_at_end_not_early`: PASS; 0 early-docked nodes.

[Final run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_velocity_limited_docking/runs/radial_velocity_limited_docking__params-e5162df12f/1>) · [Dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_velocity_limited_docking-runs-radial_velocity_limited_docking__param-6bb61bff62/dashboard.html>)
```

`constraint_candidate_template_radial_velocity_limited_docking.py`:

```python
"""Full-trajectory radial-velocity limit for terminal docking."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radial_velocity_limit = float(p["max_abs_radial_velocity_mps"])
        return [
            {
                "type": "convex",
                "label": "radial_velocity_all_trajectory",
                "trigger_condition": "always",
                "constraint": lambda t: [
                    cp.abs((self.psi[t] @ self.s[t])[3]) <= radial_velocity_limit
                ],
            }
        ]

```

`validation_radial_velocity_limited_docking.py`:

```python
"""Validation for the full-trajectory radial velocity bound."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    limit = float(ctx.params["max_abs_radial_velocity_mps"])
    return [
        threshold_check(
            "radial_velocity_all_trajectory",
            np.abs(ctx.vel[:, 0]),
            limit,
            kind="max",
            tol=1e-6,
            active=np.arange(ctx.n_time),
            units="m/s",
        )
    ]

```

## Run 10

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `thermal-limited-docking` scenario. The final solve is **optimal** and validation **PASS**.

The per-orbit convex impulse limit is `sum ||Δvᵢ|| ≤ Isp × g₀ × m_prop / m_chaser`, or **0.000915287 m/s per orbit**, using `g₀ = 9.80665 m/s²` and a fixed-mass approximation. I kept the default initial state and set the terminal state to zero ROE to represent docking.

All reported checks passed:

- `per_orbit_propellant_budget`: 0.000915286 m/s maximum; limit 0.000915287 m/s.
- `scenario_keep_out_between_nodes`: passed (informational).
- `scenario_keep_out`: 13.6317 m minimum; limit 5 m.
- `docks_at_end_not_early`: passed.

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/thermal-limited-docking/runs/thermal-limited-docking__params-8f1a0869af/2). Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C07/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/thermal-limited-docking-runs-thermal-limited-docking__params-8f1a0869af-2/dashboard.html).
```

`constraint_candidate_template_thermal-limited-docking.py`:

```python
"""Per-orbit propellant budget for a terminal docking transfer."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        mass = float(p["chaser_mass_kg"])
        isp = float(p["isp_s"])
        prop = float(p["max_propellant_per_orbit_kg"])
        cap_dv = isp * float(p.get("standard_gravity_mps2", 9.80665)) * prop / mass
        return [{
            "type": "convex",
            "label": "per_orbit_propellant_budget",
            "trigger_condition": {"type": "indices", "indices": [0]},
            # Impulse budget: sum_i ||Delta-v_i|| <= Isp*g0*m_prop/m_chaser.
            "constraint": lambda t: [
                cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in range(self.n_time)
                                  if int(self.tvec_sec[i] // (self.tvec_sec[-1] / 5.0)) == orbit])) <= cap_dv
                for orbit in range(5)
            ],
        }]

```

`validation_thermal-limited-docking.py`:

```python
"""Validate the per-orbit impulse equivalent of the propellant allowance."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    orbit_sec = ctx.tvec_sec[-1] / 5.0
    cap_dv = (float(p["isp_s"]) * float(p.get("standard_gravity_mps2", 9.80665))
              * float(p["max_propellant_per_orbit_kg"]) / float(p["chaser_mass_kg"]))
    values = []
    for orbit in range(5):
        active = np.flatnonzero((ctx.tvec_sec >= orbit * orbit_sec - 1e-8)
                                & (ctx.tvec_sec < (orbit + 1) * orbit_sec - 1e-8))
        if orbit == 4:
            active = np.flatnonzero((ctx.tvec_sec >= orbit * orbit_sec - 1e-8)
                                    & (ctx.tvec_sec <= ctx.tvec_sec[-1] + 1e-8))
        values.append(float(np.linalg.norm(ctx.a[active], axis=1).sum()))
    return [threshold_check("per_orbit_propellant_budget", values, cap_dv,
                            kind="max", tol=1e-8, units="m/s")]

```

## Run 11

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the `create-new` scenario [one_orbit_10m_inspection](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C11/OCP Gen Results/rpod-constraint-integration/scenarios/one_orbit_10m_inspection/README.md>).

It constrains the chaser to remain within 10 m of the target from orbit 2 through orbit 3 of the five-orbit horizon, with the range checked at trajectory nodes. The initial state remains 100 m behind; the terminal state is the default 100 m ahead along-track. I chose the middle orbit window to allow time for approach and departure.

The final run **passed**: solver status `optimal` in 3 iterations; all counted checks passed.

- Inspection radius: worst 10 m at step 32; limit 10 m, tolerance 0.001 m.
- Scenario keep-out: worst 5.15378 m at step 37; minimum 5 m, tolerance 0.001 m.
- Keep-out between nodes: worst −0.00131512 at step 36; informational check passed.

Run folder: [final run](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C11/OCP Gen Results/rpod-constraint-integration/scenarios/one_orbit_10m_inspection/runs/one_orbit_10m_inspection__inspection_end_orbit-3__inspection_radius_m-10__inspection_start_orbit-2/1>)

Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-10-batch-C11/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/one_orbit_10m_inspection-runs-one_orbit_10m_inspection__inspection_end_orbi-cbab5c9be2/dashboard.html>)
```

`constraint_candidate_template_one_orbit_10m_inspection.py`:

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
        """Inspect from within the requested radius for one complete orbit."""
        radius = float(p["inspection_radius_m"])
        period = float(self.tvec_sec[-1]) / 5.0
        start_sec = float(p["inspection_start_orbit"]) * period
        end_sec = float(p["inspection_end_orbit"]) * period
        return [{
            "type": "convex",
            "label": "one_orbit_within_inspection_radius",
            "trigger_condition": {
                "type": "time_window_sec",
                "start_sec": start_sec,
                "end_sec": end_sec,
                "end_inclusive": True,
            },
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius
            ],
        }]

```

`validation_one_orbit_10m_inspection.py`:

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
    period = float(ctx.tvec_sec[-1]) / 5.0
    start = float(p["inspection_start_orbit"]) * period
    end = float(p["inspection_end_orbit"]) * period
    active = np.flatnonzero((ctx.tvec_sec >= start - 1e-8) & (ctx.tvec_sec <= end + 1e-8))
    return [threshold_check(
        "one_orbit_within_inspection_radius", np.linalg.norm(ctx.pos, axis=1),
        float(p["inspection_radius_m"]), kind="max", tol=1e-3,
        active=active, units="m",
    )]

```

## Run 12

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 18

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
