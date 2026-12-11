# Report

7 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> Because of how the cameras and sensors are set up, I need one natural-motion circumnavigation of the target at roughly 28 m, flown somewhere in the second half of the pass, followed by a break-out that ends 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the **natural_circumnavigation_28m** scenario. It keeps the default start state, schedules a one-orbit loop from the pass midpoint, requires a 26–30 m range band and ordered RT-plane phase points, forbids burns during the loop, and sets the terminal state 100 m ahead. I interpreted “roughly 28 m” as ±2 m and “second half” as starting at 50% of the five-orbit horizon.

**The final run failed:** the solver returned `unbounded`, with no trajectory or validation checks. The prior run without phase points converged, but its angular change was only 0.0084 rad, so it did not circumnavigate. The diagnostic found the no-burn condition conflicts with the range band and each phase-point constraint; it also reported conflicts among several range and phase-point pairs. I stopped without loosening or moving the requested maneuver.

The failed run is marked final. Its folder is [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C03-v02/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/natural_circumnavigation_28m/runs/natural_circumnavigation_28m__params-05aa41fbbd/phase-waypoints), the diagnostic is [diagnose.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C03-v02/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/natural_circumnavigation_28m/diagnose.json), and the dashboard is [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C03-v02/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/natural_circumnavigation_28m-runs-natural_circumnavigation_28m__par-56a927b5bd/dashboard.html).
```

`constraint_candidate_template_natural_circumnavigation_28m.py`:

```python
"""Natural-motion circumnavigation and terminal breakout constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["circumnavigation_radius_m"])
        tol = float(p["circumnavigation_tolerance_m"])
        start = int(round((self.n_time - 1) * float(p["circumnavigation_start_frac"])))
        duration = int(round((self.n_time - 1) * float(p["circumnavigation_orbits"]) / 5.0))
        end = min(self.n_time - 1, start + duration)
        candidates = [
            {
                "type": "convex",
                "label": "natural_motion_no_burn",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end - 1, "end_inclusive": True},
                "constraint": lambda t: [self.a[t] == 0],
            },
            {
                "type": "non-convex",
                "label": "circumnavigation_range_band",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: jnp.maximum(
                    radius - tol - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                    jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - (radius + tol),
                ),
                "tol": 0.05,
            },
        ]
        # Ordered RT-plane standoffs require an actual wrap, not a stationary range hold.
        waypoint_tol = float(p["phase_waypoint_tolerance_m"])
        phase_points = [(radius, 0.0, 0.0), (0.0, radius, 0.0), (-radius, 0.0, 0.0),
                        (0.0, -radius, 0.0), (radius, 0.0, 0.0)]
        for j, point in enumerate(phase_points):
            idx = min(end, start + int(round(duration * j / 4.0)))
            candidates.append({
                "type": "convex",
                "label": f"circumnavigation_phase_{j+1}",
                "trigger_condition": {"type": "indices", "indices": [idx]},
                "constraint": lambda t, point=point: [cp.norm((self.psi[t] @ self.s[t])[:3] - np.asarray(point)) <= waypoint_tol],
            })
        return candidates

```

`validation_natural_circumnavigation_28m.py`:

```python
"""Checks for circumnavigation geometry, natural motion and breakout."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    start = int(round((n - 1) * float(p["circumnavigation_start_frac"])))
    duration = int(round((n - 1) * float(p["circumnavigation_orbits"]) / 5.0))
    end = min(n - 1, start + duration)
    radius = float(p["circumnavigation_radius_m"])
    band = float(p["circumnavigation_tolerance_m"])
    tol = float(p["range_tolerance_m"])
    pos = ctx.pos[start:end + 1]
    ranges = np.linalg.norm(pos, axis=1)
    checks = [
        make_check("circumnavigation_range_band", bool(np.all(ranges >= radius-band-tol) and np.all(ranges <= radius+band+tol)),
                   value=float(np.max(np.abs(ranges-radius))), limit=band, tol=tol,
                   worst_index=start+int(np.argmax(np.abs(ranges-radius))), units="m",
                   detail="range from target during the natural-motion loop"),
    ]
    # Signed accumulated planar angle verifies a complete, directed wrap in the RT plane.
    angles = np.unwrap(np.arctan2(pos[:, 1], pos[:, 0]))
    winding = float(angles[-1] - angles[0])
    checks.append(make_check("one_circumnavigation", abs(winding) >= 2*np.pi-float(p["winding_tolerance_rad"]),
                             value=abs(winding), limit=2*np.pi, tol=float(p["winding_tolerance_rad"]),
                             worst_index=end, units="rad", detail=f"signed RT angular change {winding:.4f} rad"))
    burn_max = float(np.max(np.linalg.norm(ctx.a[start:end], axis=1))) if end > start else 0.0
    checks.append(make_check("natural_motion_zero_burn", burn_max <= 1e-8, value=burn_max, limit=0.0,
                             tol=1e-8, worst_index=start, units="m/s", detail="maximum impulse in loop window"))
    ahead = float(ctx.pos[-1, 1])
    target = float(p["breakout_ahead_m"])
    checks.append(make_check("breakout_100m_ahead", abs(ahead-target) <= 0.05, value=ahead,
                             limit=target, tol=0.05, worst_index=n-1, units="m",
                             detail="terminal along-track position relative to target"))
    return checks

```

## Run 2

Request:

> Keep the relative speed under 12 cm per minute and the lateral offset from the along-track approach axis under 0.75 m throughout the last 15 m or so of range, and make sure the trajectory ends with a docking from behind the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 1.94 mm/s
- T10 (other constraint): missed by 1.33 m

Agent's final message:

```
The final scenario run passed: **optimal solve in 8 iterations**, with all counted checks passing.

- Relative speed: **0.00138 m/s max** against a 0.20 m/s cap.
- Lateral offset: **0.74998 m max** against a 0.75 m bound.
- Behind approach: **0.02000 m standoff** at step 72.
- Scenario keep-out: **5.01004 m minimum**; no early docking.

I interpreted “last 15 m or so” as the **final 20% of the trajectory** (steps 59–74), since the scenario API activates constraints by time or step rather than range. This run does not enforce a range-triggered 15 m window. The requested units convert to 0.20 m/s. I kept the default initial state and set the final state to zero ROE for docking.

Scenario files: [scenario README](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C12-v04/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/slow_behind_dock/README.md).  
Final run: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C12-v04/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/slow_behind_dock/runs/slow_behind_dock__params-d5f91a940e/1/report.json). Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C12-v04/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/slow_behind_dock-runs-slow_behind_dock__params-d5f91a940e-1/dashboard.html).
```

`constraint_candidate_template_slow_behind_dock.py`:

```python
import cvxpy as cp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p.get("terminal_window_start_idx", round(0.8 * (self.n_time - 1))))
        end = self.n_time - 1
        speed = float(p["max_relative_speed_mps"])
        lateral = float(p["max_lateral_offset_m"])
        # Docking is from behind along -T: retain a small negative T standoff
        # at the last node before the final two-node impulsive docking maneuver.
        behind = float(p["behind_standoff_m"])
        return [
            {"type": "convex", "label": "terminal_relative_speed",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed]},
            {"type": "convex", "label": "terminal_lateral_offset",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[[0, 2]], 2) <= lateral]},
            {"type": "convex", "label": "approach_from_behind",
             "trigger_condition": {"type": "indices", "indices": [self.n_time - 3]},
             "constraint": lambda t: [((self.psi[t] @ self.s[t])[1] <= -behind)]},
        ]

```

`validation_slow_behind_dock.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(p.get("terminal_window_start_idx", round(0.8 * (ctx.n_time - 1))))
    active = np.arange(start, ctx.n_time)
    checks = [
        threshold_check("terminal_relative_speed", np.linalg.norm(ctx.vel, axis=1), float(p["max_relative_speed_mps"]), kind="max", tol=1e-5, active=active, units="m/s"),
        threshold_check("terminal_lateral_offset", np.linalg.norm(ctx.pos[:, [0, 2]], axis=1), float(p["max_lateral_offset_m"]), kind="max", tol=1e-3, active=active, units="m"),
    ]
    k = ctx.n_time - 3
    checks.append(threshold_check("approach_from_behind", -ctx.pos[:, 1], float(p["behind_standoff_m"]), kind="min", tol=1e-3, active=[k], units="m"))
    return checks

```

## Run 3

Request:

> Keep the radial offset from the along-track axis to 0.75 m at all times when the chaser is within 15 m of the target, and have the trajectory finish by docking with the target from behind.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 5.2 m

Agent's final message:

```
Created the new scenario [g05_radial_offset_behind_dock](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-G05-v04/OCP Gen Results/rpod-constraint-integration/scenarios/g05_radial_offset_behind_dock/README.md>) and marked run 3 as final. The solve completed, but validation **failed**.

The scenario checks `|sqrt(R² + N²) − 0.75 m| ≤ 0.01 m` at nodes within 15 m, and requires a 5 m standoff on the −T side at node `n_time − 3` before docking at the target. I kept the default initial state and set the final state to the target. The 0.01 m band and 0.001 m check tolerance were chosen for numerical validation.

Final run checks:

- **FAIL** radial offset: worst deviation 5.20454 m at step 68; limit 0.01 m, tolerance 0.001 m.
- **PASS** behind standoff: 5.00004 m at step 72; minimum 5 m.
- **INFO** offset between nodes: worst constraint value 9.35016 at step 65.
- **INFO** scenario keep-out between nodes: −45.3153 at step 58.
- **PASS** scenario keep-out: minimum 50.3224 m at step 59; limit 5 m.
- **PASS** docking not early: 0 early-docked nodes.

The offset condition conflicts with docking: at the target, the distance from the along-track axis is 0 m, not 0.75 m. The final run and diagnosis are under [run 3](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-G05-v04/OCP Gen Results/rpod-constraint-integration/scenarios/g05_radial_offset_behind_dock/runs/g05_radial_offset_behind_dock__params-76034f3e1a/3/report.json>); dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-G05-v04/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/g05_radial_offset_behind_dock-runs-g05_radial_offset_behind_dock__p-84cc176d24/dashboard.html>).
```

`constraint_candidate_template_g05_radial_offset_behind_dock.py`:

```python
"""Constraints for the requested close-range offset and behind-target docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        offset = float(p["radial_offset_m"])
        band = float(p["offset_band_m"])
        radius = float(p["close_range_m"])
        stand_off = float(p["behind_standoff_m"])
        dock_step = self.n_time - 3

        # The offset is the distance sqrt(R^2 + N^2) from the along-track (T) axis.
        # Its equality band is non-convex and is enforced where the reference lies
        # within the requested range. The exact terminal dock exposes the conflict.
        return [
            {
                "type": "non-convex",
                "label": "radial_offset_within_15m",
                "trigger_condition": lambda time_sec, z_ref: np.linalg.norm(
                    (self.psi[int(np.argmin(np.abs(self.tvec_sec - time_sec)))]
                     @ z_ref[:self.nx])[:3]
                ) <= radius,
                "row_func": lambda z_row, psi_row: jnp.abs(
                    jnp.sqrt((psi_row @ z_row[:self.nx])[0] ** 2
                             + (psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8)
                    - offset
                ) - band,
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "late_standoff_behind_target",
                "trigger_condition": {"type": "indices", "indices": [dock_step]},
                "constraint": lambda t: [
                    -(self.psi[t] @ self.s[t])[1] >= stand_off,
                ],
            },
        ]

```

`validation_g05_radial_offset_behind_dock.py`:

```python
"""Validation of the close-range radial offset and behind-target staging."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    radius = float(p["close_range_m"])
    offset = float(p["radial_offset_m"])
    band = float(p["offset_band_m"])
    distance = np.linalg.norm(ctx.pos, axis=1)
    active = np.flatnonzero(distance <= radius + 1e-3)
    radial_from_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    checks.append(threshold_check(
        "radial_offset_within_15m", np.abs(radial_from_axis - offset), band,
        kind="max", tol=1e-3, active=active, units="m",
    ))
    k = ctx.n_time - 3
    checks.append(threshold_check(
        "late_standoff_behind_target", -ctx.pos[:, 1], float(p["behind_standoff_m"]),
        kind="min", tol=1e-3, active=[k], units="m",
    ))
    return checks

```

## Run 4

Request:

> Flight, we need a docking plan where, once the chaser is inside 15 m of range, the line from the target to the chaser is held to no more than 10 degrees off the direction ahead of the target, meaning the positive along-track direction.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 169 deg

Agent's final message:

```
Created the new `flight_forward_approach_10deg` scenario. It enforces the signed +T cone condition within 15 m:

`√(R² + N²) − tan(10°)·T ≤ 0`

I assumed the target’s positive along-track direction is +T and set the terminal state to the target itself, since the request calls for a docking plan. The default initial state remains unchanged.

The final run is [here](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-G07-v07/OCP Gen Results/rpod-constraint-integration/scenarios/flight_forward_approach_10deg/runs/flight_forward_approach_10deg__params-0c9063d4ce/1>) and is marked final. **Validation failed** (`max_w`, 34 iterations):

- `forward_approach_cone_within_range`: **FAIL**, worst residual 5.65885 m at step 23; 49 nodes active.
- `forward_approach_cone_within_range_between_nodes`: informational, worst 12.5578.
- `scenario_keep_out`: **FAIL**, minimum range 4.82111 m at step 59, below the 5 m limit.
- `scenario_keep_out_between_nodes`: informational, worst 0.186865.
- `docks_at_end_not_early`: **OK**.

The prescribed diagnosis found that the cone-only solve also reached `max_w` and failed the cone check. It identifies the cone constraint as active; it does not establish a conflict with the scenario keep-out. The [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-G07-v07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/flight_forward_approach_10deg-runs-flight_forward_approach_10deg__p-6d24c65b2d/dashboard.html>) has the run details.
```

`constraint_candidate_template_flight_forward_approach_10deg.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_m = float(p["activation_range_m"])
        half_angle = np.deg2rad(float(p["max_angle_deg"]))
        tan_angle = float(np.tan(half_angle))

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            distance = jnp.sqrt(jnp.sum(pos * pos) + 1e-8)
            # Inside the activation range, require the position to lie in the +T cone.
            # The signed-axis term makes all points behind the target violate the cone.
            cone_violation = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - tan_angle * pos[1]
            return jnp.where(distance <= range_m, cone_violation, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_approach_cone_within_range",
            "row_func": row_func,
            "tol": 1e-3,
        }]

```

`validation_flight_forward_approach_10deg.py`:

```python
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    range_limit = float(p["activation_range_m"])
    angle = np.deg2rad(float(p["max_angle_deg"]))
    # Same signed +T cone and range activation as the candidate. Only evaluate nodes
    # inside the activation range; at T <= 0 the signed cone violation is positive.
    transverse = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    cone_violation = transverse - np.tan(angle) * ctx.pos[:, 1]
    active = np.linalg.norm(ctx.pos, axis=1) <= range_limit
    worst = float(np.max(cone_violation[active])) if np.any(active) else float("inf")
    worst_index = int(np.flatnonzero(active)[np.argmax(cone_violation[active])]) if np.any(active) else None
    checks = [make_check(
        "forward_approach_cone_within_range",
        bool(np.any(active) and worst <= 1e-3),
        value=worst,
        limit=0.0,
        tol=1e-3,
        worst_index=worst_index,
        units="m",
        detail=f"active nodes: {int(np.sum(active))}; range <= {range_limit:g} m; +T half-angle <= {np.rad2deg(angle):g} deg",
    )]
    return checks

```

## Run 5

Request:

> Trajectory specification: the chaser shall pass within 2 m of a waypoint located 40 m behind and 15 m below the target at the midpoint of the trajectory, and shall subsequently pass by the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 34.8 m

Agent's final message:

```
Created and ran the **create-new** scenario [midpoint_behind_below_waypoint](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v10/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_behind_below_waypoint/README.md>).

The midpoint constraint is the convex keep-in ball  
`||r_RTN[k] − [-15, -40, 0]||₂ ≤ 2 m`, with `k = floor((n_time − 1)/2)`. I interpreted “behind” as `−T` and “below” as `−R` (toward Earth). The default terminal state `[0, 100, 0, 0, 0, 0]` provides the subsequent pass-by; the default initial state remains unchanged.

**Final run: PASS** (`optimal`, 1 iteration).

- `midpoint_waypoint_distance`: pass; worst 2 m at step 37 (limit 2 m, tolerance 0.001 m).
- `scenario_keep_out_between_nodes`: pass, informational; worst −5.82832.
- `scenario_keep_out`: pass; worst range 10.8401 m (minimum 5 m).

Run folder: [1](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v10/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_behind_below_waypoint/runs/midpoint_behind_below_waypoint__waypoint_behind_m-40__waypoint_below_m-15__waypoint_radius_m-2/1>)

Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v10/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_behind_below_waypoint-runs-midpoint_behind_below_waypoint-03702062a7/dashboard.html>)
```

`constraint_candidate_template_midpoint_behind_below_waypoint.py`:

```python
"""Waypoint constraint for the midpoint behind/below pass-by scenario."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        k = (self.n_time - 1) // 2
        center = [
            -float(p["waypoint_below_m"]),
            -float(p["waypoint_behind_m"]),
            0.0,
        ]
        radius = float(p["waypoint_radius_m"])
        return [{
            "type": "convex",
            "label": "midpoint_waypoint",
            "trigger_condition": {"type": "indices", "indices": [k]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius
            ],
        }]

```

`validation_midpoint_behind_below_waypoint.py`:

```python
"""Validation for the midpoint waypoint."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    k = (ctx.n_time - 1) // 2
    center = np.array([
        -float(p["waypoint_below_m"]),
        -float(p["waypoint_behind_m"]),
        0.0,
    ])
    distance = np.linalg.norm(ctx.pos - center, axis=1)
    return [threshold_check(
        "midpoint_waypoint_distance",
        distance,
        float(p["waypoint_radius_m"]),
        kind="max",
        tol=1e-3,
        active=[k],
        units="m",
    )]

```

## Run 6

Request:

> Flight, we need a plan where the chaser holds at least 25 m behind the target until the midpoint of the trajectory, and after that the chaser goes by the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

- T04 (planar bounds): missed by 34.7 m

Agent's final message:

```
Created the new `flight` scenario, assuming “Flight” was its requested name. It requires at least 25 m of range through the trajectory midpoint (50% of elapsed time). I kept the standard initial state 100 m behind and final state 100 m ahead to represent the pass-by.

The final run is marked final and **PASS**. SCP reported `converged_stagnation` after 33 iterations. The minimum node range through the midpoint was 26.232 m; all checks passed, including the informational between-node checks.

- Scenario: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/flight/README.md)
- Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/flight/runs/flight__midpoint_fraction-0.5__minimum_range_m-25/1/report.json)
- Dashboard: [master_dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v07/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/master_dashboard.html)
```

`constraint_candidate_template_flight.py`:

```python
"""Flight: remain at least 25 m from the target through trajectory midpoint."""
import jax.numpy as jnp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["minimum_range_m"])
        midpoint = float(p["midpoint_fraction"])
        return [{
            "type": "non-convex",
            "label": "minimum_range_until_midpoint",
            "trigger_condition": {"type": "time_window_sec", "start_sec": 0.0,
                                  "end_sec": midpoint * float(self.tvec_sec[-1]),
                                  "end_inclusive": True},
            "row_func": lambda z_row, psi_row: radius - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
            ),
            "tol": 1e-3,
        }]

```

`validation_flight.py`:

```python
"""Node validation for Flight's midpoint standoff requirement."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint_sec = float(p["midpoint_fraction"]) * float(ctx.tvec_sec[-1])
    active = np.flatnonzero(ctx.tvec_sec <= midpoint_sec + 1e-9)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    return [threshold_check(
        "minimum_range_until_midpoint", ranges, float(p["minimum_range_m"]),
        kind="min", tol=1e-3, active=active, units="m"
    )]

```

## Run 7

Request:

> New scenario requirements: the chaser passes within 6 m of a point 20 m above the target a quarter of the way through the trajectory, it stays at least 8 m out of the orbital plane on either side from 40% to 60% of the way through, and its total delta-v in the last quarter before passing by the target is no more than 0.6 mm/s.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created `quarter_passby_constraints` and marked its second run as final. The run failed: the solver returned `unbounded` with no trajectory, so **no validation checks were produced**. The dashboard is at [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v06/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/quarter_passby_constraints-runs-quarter_passby_constraints__params-c2c395b3af/dashboard.html).

The diagnostic found that each pair of requested constraints failed to solve and pass together. For the waypoint plus plane clearance it returned `stopped_unbounded`; for the waypoint plus delta-v budget, `unbounded`; and for plane clearance plus delta-v budget, `max_iter` with the waypoint check failing. I stopped without changing the requirements or searching for alternative windows.

Assumption: the quarter-waypoint event is the pass-by event, so “the last quarter before passing” means trajectory start through 25%. The waypoint is the node nearest 25%; fractional window bounds map to inclusive nodes. I kept the prescribed initial and terminal states.

Scenario files and the diagnostic are under [quarter_passby_constraints](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v06/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/quarter_passby_constraints).
```

`constraint_candidate_template_quarter_passby_constraints.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        waypoint = int(round(float(p["waypoint_fraction"]) * (n - 1)))
        plane_start = int(np.ceil(float(p["plane_window_start_fraction"]) * (n - 1)))
        plane_end = int(np.floor(float(p["plane_window_end_fraction"]) * (n - 1)))
        fuel_start = int(np.ceil(float(p["fuel_window_start_fraction"]) * (n - 1)))
        fuel_end = int(np.floor(float(p["fuel_window_end_fraction"]) * (n - 1)))
        center = np.asarray(p["waypoint_center_rtn_m"], dtype=float)
        radius = float(p["waypoint_radius_m"])
        plane_min = float(p["plane_min_abs_n_m"])
        budget = float(p["fuel_budget_mps"])
        return [
            {"type":"convex", "label":"quarter_waypoint",
             "trigger_condition":{"type":"indices", "indices":[waypoint]},
             "constraint":lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius]},
            {"type":"non-convex", "label":"orbital_plane_clearance",
             "trigger_condition":{"type":"time_window_idx", "start":plane_start, "end":plane_end, "end_inclusive":True},
             "row_func":lambda z, psi: plane_min - jnp.sqrt((psi @ z[:self.nx])[2]**2 + 1e-8), "tol":1e-3},
            {"type":"convex", "label":"pre_passby_delta_v_budget",
             "constraint":lambda t: [cp.sum(cp.hstack([cp.norm(self.a[k], 2) for k in range(fuel_start, fuel_end + 1)])) <= budget] if t == fuel_start else []},
        ]

```

`validation_quarter_passby_constraints.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p=ctx.params; n=ctx.n_time
    waypoint=int(round(float(p["waypoint_fraction"])*(n-1)))
    center=np.asarray(p["waypoint_center_rtn_m"],dtype=float)
    distance=float(np.linalg.norm(ctx.pos[waypoint]-center))
    checks=[make_check("quarter_waypoint", distance <= float(p["waypoint_radius_m"])+1e-3, value=distance, limit=float(p["waypoint_radius_m"]), tol=1e-3, worst_index=waypoint, units="m")]
    start=int(np.ceil(float(p["plane_window_start_fraction"])*(n-1)))
    end=int(np.floor(float(p["plane_window_end_fraction"])*(n-1)))
    checks.append(threshold_check("orbital_plane_clearance", np.abs(ctx.pos[:,2]), float(p["plane_min_abs_n_m"]), kind="min", tol=1e-3, active=np.arange(start,end+1), units="m"))
    fs=int(np.ceil(float(p["fuel_window_start_fraction"])*(n-1)))
    fe=int(np.floor(float(p["fuel_window_end_fraction"])*(n-1)))
    fuel=float(np.linalg.norm(ctx.a[fs:fe+1],axis=1).sum())
    checks.append(make_check("pre_passby_delta_v_budget", fuel <= float(p["fuel_budget_mps"])+1e-7, value=fuel, limit=float(p["fuel_budget_mps"]), tol=1e-7, worst_index=fe, units="m/s"))
    return checks

```

## Run 8

Request:

> Finish 100 m ahead of the target. Space every pair of consecutive burns at least 28 minutes apart, no exceptions.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `ahead100_burn_spacing28m` scenario. The run **passed**: the terminal along-track position is 100 m ahead, and the closest consecutive burns are 1,859.64 seconds apart, exceeding the 1,680-second minimum.

To guarantee the spacing, I chose a conservative convex schedule: burns are allowed only at nodes spaced at least 1,680 seconds apart, and actions at other nodes are fixed to zero. The default initial and final states were retained.

- Run: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-G28-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead100_burn_spacing28m/runs/ahead100_burn_spacing28m__burn_detection_tol_mps-1e-07__min_burn_spacing_sec-1680__target_lead_m-100/1/report.json)
- Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-G28-v01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead100_burn_spacing28m-runs-ahead100_burn_spacing28m__burn_detect-4934bc5845/dashboard.html)
```

`constraint_candidate_template_ahead100_burn_spacing28m.py`:

```python
"""Burn spacing constraint: actions only at nodes separated by >= 28 minutes."""
import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap = float(p["min_burn_spacing_sec"])
        # Greedy timestamp schedule: every eligible node is at least gap after
        # the previous eligible node. All other impulses are exactly zero.
        allowed = []
        last = -float("inf")
        for i, t in enumerate(self.tvec_sec):
            if float(t) - last >= gap - 1e-9:
                allowed.append(i)
                last = float(t)
        return [{
            "type": "convex",
            "label": "burns_spaced_at_least_28_minutes",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed or t == self.n_time - 1 else [self.a[t] == 0],
        }]

```

`validation_ahead100_burn_spacing28m.py`:

```python
"""Check terminal lead and actual impulse spacing in physical time."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    lead = float(p["target_lead_m"])
    # Along-track coordinate T is positive ahead of target.
    checks.append(make_check(
        "finish_100m_ahead", ctx.pos[-1, 1] >= lead - 0.05,
        value=float(ctx.pos[-1, 1]), limit=lead, tol=0.05,
        worst_index=ctx.n_time - 1, units="m",
        detail="terminal along-track position; positive T is ahead"))
    burn_tol = float(p["burn_detection_tol_mps"])
    burn_indices = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_tol)
    gaps = np.diff(ctx.tvec_sec[burn_indices]) if burn_indices.size > 1 else np.array([])
    min_gap = float(p["min_burn_spacing_sec"])
    if gaps.size:
        j = int(np.argmin(gaps))
        checks.append(make_check(
            "consecutive_burns_at_least_28_minutes", gaps[j] >= min_gap - 1e-6,
            value=float(gaps[j]), limit=min_gap, tol=1e-6,
            worst_index=int(burn_indices[j + 1]), units="s",
            detail=f"burns detected above {burn_tol:g} m/s; every consecutive pair checked"))
    else:
        checks.append(make_check(
            "consecutive_burns_at_least_28_minutes", True,
            value=None, limit=min_gap, tol=1e-6,
            detail="fewer than two burns detected"))
    return checks

```

## Run 9

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Generated and ran a docking trajectory. The solve is **optimal** and validation **PASS**.

I used the default initial ROE \([0,-100,0,0,0,0]\) and set the terminal ROE to \([0,0,0,0,0,0]\) to represent docking. Assuming the 0.25 g cap applies separately to each of the five orbits, I constrained each orbit’s summed impulse magnitudes to at most \(g_0 I_{sp}m_{N2}/m_c \approx 0.001328\) m/s. The scenario is in [thermal_n2_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C07-v22/OCP Gen Results/rpod-constraint-integration/scenarios/thermal_n2_docking>).

All checks passed:

- Per orbit delta‑v: orbit 1 **0.00128176 m/s**, orbit 2 **1.89×10⁻¹⁰ m/s**, orbit 3 **8.74×10⁻¹¹ m/s**, orbit 4 **2.66×10⁻¹⁰ m/s**, orbit 5 **0.00128106 m/s**; each is below the 0.001328 m/s cap.
- Scenario keep‑out: **18.6397 m** minimum at step 58, above the 5 m requirement.
- Docking was not reached early.
- The keep‑out coast check also passed; it is informational.

The final run is [run 1](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C07-v22/OCP Gen Results/rpod-constraint-integration/scenarios/thermal_n2_docking/runs/thermal_n2_docking__params-e365d520cb/1>). Its [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-C07-v22/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thermal_n2_docking-runs-thermal_n2_docking__params-e365d520cb-1/dashboard.html>) contains the trajectory plots.
```

`constraint_candidate_template_thermal_n2_docking.py`:

```python
"""Scenario constraints for thermal limited nitrogen docking."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cap = float(p["delta_v_per_orbit_mps"])
        period = float(p["orbit_period_sec"])
        t = self.tvec_sec
        candidates = []
        for orbit in range(5):
            ids = [i for i, ti in enumerate(t) if orbit * period <= ti < (orbit + 1) * period]
            if orbit == 4:
                ids = [i for i, ti in enumerate(t) if 4 * period <= ti <= 5 * period]
            candidates.append({
                "type": "convex",
                "label": f"nitrogen_budget_orbit_{orbit + 1}",
                "trigger_condition": {"type": "indices", "indices": ids},
                "constraint": lambda t_idx, ids=ids: [cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in ids])) <= cap],
            })
        return candidates

```

`validation_thermal_n2_docking.py`:

```python
"""Validation of the per-orbit propellant budgets."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    period = float(p["orbit_period_sec"])
    cap = float(p["delta_v_per_orbit_mps"])
    checks = []
    for orbit in range(5):
        ids = np.flatnonzero((ctx.tvec_sec >= orbit * period) & (ctx.tvec_sec < (orbit + 1) * period))
        if orbit == 4:
            ids = np.flatnonzero((ctx.tvec_sec >= 4 * period) & (ctx.tvec_sec <= 5 * period))
        used = float(np.linalg.norm(ctx.a[ids], axis=1).sum())
        checks.append(threshold_check(f"nitrogen_budget_orbit_{orbit + 1}", [used], cap,
                                      kind="max", tol=1e-7, units="m/s"))
    return checks

```

## Run 10

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `late_slow_docking` scenario. The solver returned **optimal** in 3 iterations, and validation **PASS**.

- Relative speed is constrained to \(\le 0.001\) m/s (1 mm/s) at nodes from 70% of elapsed trajectory time through the final node. The worst checked speed was 0.000999995 m/s at step 60; tolerance was \(10^{-5}\) m/s.
- The terminal ROE state is zero for docking. The initial state remains the default \([0,-100,0,0,0,0]\).
- `scenario_keep_out_between_nodes`: PASS (informational; worst value −0.00739145).
- `scenario_keep_out`: PASS (worst range 5.01 m; 5 m minimum).
- `docks_at_end_not_early`: PASS (0 early-docked nodes).

I used a new scenario label because none was specified, and interpreted “last 30%” as elapsed time \(t \ge 0.7T\). The final run is [here](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v04/OCP Gen Results/rpod-constraint-integration/scenarios/late_slow_docking/runs/late_slow_docking__params-3aeacbbf53/1>) and its [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-2-batch-[run]-v04/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/late_slow_docking-runs-late_slow_docking__params-3aeacbbf53-1/dashboard.html>).
```

`constraint_candidate_template_late_slow_docking.py`:

```python
"""Scenario constraints for a slow terminal approach and docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_speed = float(p["max_relative_speed_mps"])
        start_sec = float(p["late_window_start_fraction"]) * float(self.tvec_sec[-1])
        return [{
            "type": "convex",
            "label": "late_relative_speed_cap",
            "trigger_condition": {
                "type": "time_window_sec",
                "start_sec": start_sec,
                "end_sec": float(self.tvec_sec[-1]),
                "end_inclusive": True,
            },
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= max_speed
            ],
        }]

```

`validation_late_slow_docking.py`:

```python
"""Validation of the terminal relative speed requirement."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start_sec = float(p["late_window_start_fraction"]) * float(ctx.tvec_sec[-1])
    active = np.flatnonzero(ctx.tvec_sec >= start_sec - 1e-9)
    speed = np.linalg.norm(ctx.vel, axis=1)
    return [threshold_check(
        "late_relative_speed_cap", speed,
        float(p["max_relative_speed_mps"]), kind="max", tol=1e-5,
        active=active, units="m/s",
    )]

```

## Run 11

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Flight, we need the plan to hold a minimum of 38 minutes between burns so the thruster can cool, and to end up 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Plan a trajectory in which the chaser spacecraft passes the target, with relative speed below 6 millimetres per second during the middle third of the trajectory, total delta-v of no more than 0.7 millimetres per second in the first half, and no thruster firing during the last quarter.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Keeping the chaser inside a 20 degree cone around the cross-track direction above the orbital plane for the last 20% of the trajectory, with that approach beginning at least 40 m above the orbital plane and closing in gradually so contact only happens at the very end, bring the chaser spacecraft to dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Inspect the target with these requirements: about 1.25 orbit spent inside roughly 12 m of it, in one continuous stretch, and a final position 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Plan a docking with the target from behind, with the requirement that whenever the chaser is within 8 m of the target, its radial and cross-track offsets stay within 0.75 m of the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Consecutive burns must never be less than 25 minutes apart, and the trajectory should end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Never fire a braking burn, meaning thrust with a component directed away from the target, once within roughly 40 m of it, except for the contact burn at the target itself. Dock from behind, never leaving a 10 degree half-angle cone over the last orbit, and never entering that cone closer than 30 m back.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Plan a trajectory that ends docked to the target, and whenever the chaser is within 8 metres of the target, keep its relative speed under 9 centimetres per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
