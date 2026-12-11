# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t create or run a scenario that satisfies both requirements. The scenario API models burns as continuous impulsive controls, but it provides no integer or disjunctive constraint to enforce “a burn, then at least 20 minutes with no burn.” A validation check could detect a cooldown violation after a solve, but it couldn’t make the solver obey the cooldown.

I treated “dock with the target” as a terminal state of `[0, 0, 0, 0, 0, 0]`, as the API specifies. I did not create or mark a final run because that run would not represent the requested cooldown constraint.
```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 148 deg

Agent's final message:

```
## Result: FAIL

Created the `forward_camera_60m` scenario and marked its run as final. The requirement is modeled as a cone about `+T`: at nodes within 60 m, require `sqrt(R²+N²) - tan(30°)·T <= 0`. The terminal state is the target-relative origin for docking. I kept the standard initial state and scenario-wide 5 m keep-out settings.

The final run ended `max_w` after 39 iterations. Its checks were:

- **FAIL** `forward_camera_cone`: worst residual 44.8839 m at step 2; limit 0 m, tolerance 0.001 m.
- **INFO** `forward_camera_cone_between_nodes`: worst 47.9068 at step 1.
- **INFO** `scenario_keep_out_between_nodes`: worst 2.711 at step 39.
- **FAIL** `scenario_keep_out`: worst range 2.35792 m at step 39; minimum 5 m.
- **PASS** `docks_at_end_not_early`: 0 early-docked nodes.

The prescribed diagnosis found that the unconstrained baseline also fails the camera check; the camera constraint alone ends `max_w` and fails both the camera and scenario keep-out checks. The diagnostic points to incomplete satisfaction of the soft non-convex constraint or solver convergence; it does not establish that the requirement is infeasible.

Assumption: “around 60 m in” means the camera condition activates at range **≤60 m**. The final run is at [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/forward_camera_60m/runs/forward_camera_60m-55a62525/1), and the dashboard is [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_60m-runs-forward_camera_60m-55a62525-1/dashboard.html).
```

`constraint_candidate_template_forward_camera_60m.py`:

```python
"""Forward camera visibility constraint, active inside its configured range."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        activation_range = float(p.get("camera_activation_range_m", 60.0))
        half_angle = float(p.get("camera_half_angle_deg", 30.0))
        tan_half_angle = float(np.tan(np.deg2rad(half_angle)))

        def camera_cone(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            off_axis_m = jnp.sqrt(position[0] ** 2 + position[2] ** 2 + 1e-8)
            cone_residual_m = off_axis_m - tan_half_angle * position[1]
            return jnp.where(range_m <= activation_range, cone_residual_m, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_camera_cone",
            "trigger_condition": "always",
            "row_func": camera_cone,
            "inactive_con_value": -1.0,
            "tol": float(p.get("camera_cone_tolerance_m", 0.001)),
        }]

```

`validation_forward_camera_60m.py`:

```python
"""Validation for forward camera field of view."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    activation_range = float(p.get("camera_activation_range_m", 60.0))
    half_angle = float(np.deg2rad(float(p.get("camera_half_angle_deg", 30.0))))
    tol = float(p.get("camera_cone_tolerance_m", 0.001))
    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = np.flatnonzero(range_m <= activation_range + 1e-9)
    residual = np.sqrt(ctx.pos[:, 0] ** 2 + ctx.pos[:, 2] ** 2) - np.tan(half_angle) * ctx.pos[:, 1]
    return [threshold_check(
        "forward_camera_cone", residual, 0.0, kind="max", tol=tol,
        active=active, units="m",
    )]

```

## Run 3

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 3.26 m

Agent's final message:

```
Created and ran the new `hold_ahead_return` scenario. **The final run passed** with an optimal solve.

The constraint keeps the chaser within 5 m of `[R,T,N] = [0,50,0]` from orbit 1.8 to orbit 2.8. I interpreted “ahead” as +T, chose 1.8 orbits as the start of the hold window so the chaser is near the point by the end of orbit 2, and used the default initial ROE state as the terminal state to specify the return.

Checks reported:

- `hold_near_ahead_point`: PASS — worst distance 4.99992 m; limit 5 m.
- `scenario_keep_out_between_nodes`: PASS (informational).
- `scenario_keep_out`: PASS — minimum node distance 12.763 m; limit 5 m.

The final run is recorded at [final_run.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-C24/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/hold_ahead_return/final_run.json). The run report and dashboard are under [the scenario output folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-C24/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/hold_ahead_return/).
```

`constraint_candidate_template_hold_ahead_return.py`:

```python
"""Convex hold neighborhood around a point 50 m ahead along-track."""
import cvxpy as cp
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center_t = float(p["target_ahead_t_m"])
        radius = float(p["hold_radius_m"])
        period = float(self.tvec_sec[-1]) / 5.0
        start = float(p["hold_start_orbit"]) * period
        end = float(p["hold_end_orbit"]) * period
        return [{
            "type": "convex",
            "label": "hold_near_ahead_point",
            "trigger_condition": {"type": "time_window_sec", "start_sec": start, "end_sec": end, "end_inclusive": True},
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - cp.Constant([0.0, center_t, 0.0]), 2) <= radius],
        }]

```

`validation_hold_ahead_return.py`:

```python
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p = ctx.params
    period = float(ctx.tvec_sec[-1]) / 5.0
    active = np.flatnonzero((ctx.tvec_sec >= float(p["hold_start_orbit"]) * period - 1e-8) & (ctx.tvec_sec <= float(p["hold_end_orbit"]) * period + 1e-8))
    distance = np.linalg.norm(ctx.pos - np.array([0.0, float(p["target_ahead_t_m"]), 0.0]), axis=1)
    return [threshold_check("hold_near_ahead_point", distance, float(p["hold_radius_m"]), kind="max", tol=1e-3, active=active, units="m")]

```

## Run 4

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 154 deg

Agent's final message:

```
Created the **forward_cone_40m_dock** scenario. Its requirement is enforced in RTN as: when range is at most 40 m, `sqrt(R²+N²) ≤ tan(25°)·T`. I chose the default initial state from the skill and a zero relative terminal state to represent docking.

The final run is [run 2](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_40m_dock/runs/forward_cone_40m_dock-abcfa7d7/2/report.json>). **Validation FAIL; solver status `max_w` (32 iterations).**

- `forward_cone_within_40m`: **FAIL**, worst residual 34.4452 m at step 3 (tolerance 0.001 m).
- `scenario_keep_out`: **FAIL**, minimum range 3.65777 m at step 8; required 5 m.
- `forward_cone_within_40m_between_nodes`: **FAIL** (informational), worst residual 38.5073 m.
- `scenario_keep_out_between_nodes`: **FAIL** (informational), worst residual 1.33437 m.
- `docks_at_end_not_early`: **PASS**.

The diagnostic found that the cone constraint alone produces the same cone and keep-out failures; it did not isolate a pairwise conflict. The final run is marked, and its dashboard is [here](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_cone_40m_dock-runs-forward_cone_40m_dock-abcfa7d7-2/dashboard.html>).
```

`constraint_candidate_template_forward_cone_40m_dock.py`:

```python
"""SCP constraint candidates for the forward-cone docking scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("forward_cone_range_m", 40.0))
        half_angle = float(p.get("forward_cone_half_angle_deg", 25.0))
        tan_angle = float(np.tan(np.deg2rad(half_angle)))

        def forward_cone_when_near(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            distance = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            off_axis = jnp.sqrt(position[0] ** 2 + position[2] ** 2 + 1e-8)
            cone_residual = off_axis - tan_angle * position[1]
            return jnp.where(distance <= radius, cone_residual, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_cone_within_40m",
            "row_func": forward_cone_when_near,
            "tol": 1e-3,
        }]

```

`validation_forward_cone_40m_dock.py`:

```python
"""Node validation for the forward +T cone inside the specified range."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p.get("forward_cone_range_m", 40.0))
    half_angle = float(p.get("forward_cone_half_angle_deg", 25.0))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = ranges <= radius
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    residual = off_axis - np.tan(np.deg2rad(half_angle)) * ctx.pos[:, 1]
    if not np.any(active):
        return [make_check("forward_cone_within_40m", True, value=None, limit=0.0, tol=1e-3,
                           units="m", detail="No node is within the 40 m activation range.")]
    worst = int(np.argmax(np.where(active, residual, -np.inf)))
    value = float(residual[worst])
    return [make_check("forward_cone_within_40m", value <= 1e-3, value=value, limit=0.0,
                       tol=1e-3, worst_index=worst, units="m",
                       detail=f"Checked {int(np.sum(active))} nodes at range <= {radius:g} m; residual = sqrt(R^2+N^2) - tan({half_angle:g} deg)*T.")]

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new scenario at [middle_third_coast_close_pass](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/middle_third_coast_close_pass/README.md>).

It constrains RTN range to ≤20 m, relative speed to ≤0.006 m/s, and impulsive action to zero at nodes 25–49. I chose those inclusive indices as the middle third of a 75-node horizon; the start and pass-by end states use the documented defaults.

I attempted the required foreground `--final` run. The runner created a run folder, but produced no report, trajectory, final marker, or solver log, so there is no solve status or validation summary to report. The scenario is therefore **not marked final**, and I can’t claim it passes.
```

`constraint_candidate_template_middle_third_coast_close_pass.py`:

```python
"""Convex mid-trajectory proximity, speed, and coast constraints."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["window_start_idx"])
        end = int(p["window_end_idx"])
        max_range = float(p["max_range_m"])
        max_speed = float(p["max_speed_mps"])
        return [
            {
                "type": "convex",
                "label": "middle_third_range",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= max_range],
            },
            {
                "type": "convex",
                "label": "middle_third_relative_speed",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed],
            },
            {
                "type": "convex",
                "label": "middle_third_no_thrusters",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_middle_third_coast_close_pass.py`:

```python
"""Node checks for the middle-third requirement."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    active = np.arange(int(p["window_start_idx"]), int(p["window_end_idx"]) + 1)
    return [
        threshold_check("middle_third_range", np.linalg.norm(ctx.pos, axis=1), float(p["max_range_m"]), kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("middle_third_relative_speed", np.linalg.norm(ctx.vel, axis=1), float(p["max_speed_mps"]), kind="max", tol=1e-6, active=active, units="m/s"),
        threshold_check("middle_third_thruster_burn", np.linalg.norm(ctx.a, axis=1), 0.0, kind="max", tol=1e-10, active=active, units="m/s"),
    ]

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `radial_waypoint_then_passby` scenario.

At the node nearest one third of the trajectory (step 25, about 9,298 s), the chaser must be within 5 m of the RTN point `[30, 0, 0]` m. I treated “above” as radially outward (`+R`). The standard pass-by endpoint is retained: `[0, 100, 0, 0, 0, 0]`.

The final run **passed**: solver status `optimal` in 5 iterations. The waypoint check’s worst distance was 5 m (limit 5 m, tolerance 0.05 m); the scenario keep-out check’s minimum range was 11.8479 m (limit 5 m). The between-nodes keep-out check also passed and is informational.

- Scenario files: [scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_waypoint_then_passby>)
- Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_waypoint_then_passby/runs/radial_waypoint_then_passby-884baeda/1>)
- Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_waypoint_then_passby-runs-radial_waypoint_then_passby-884baeda-1/dashboard.html>)
```

`constraint_candidate_template_radial_waypoint_then_passby.py`:

```python
"""Single-node radial waypoint constraint."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = [float(v) for v in p["waypoint_center_rtn_m"]]
        radius = float(p["waypoint_radius_m"])
        fraction = float(p["waypoint_fraction"])
        node = int(round(fraction * (self.n_time - 1)))
        return [{
            "type": "convex",
            "label": "radial_waypoint",
            "trigger_condition": {"type": "indices", "indices": [node]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius
            ],
        }]

```

`validation_radial_waypoint_then_passby.py`:

```python
"""Validation for the radial waypoint."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    node = int(round(float(p["waypoint_fraction"]) * (ctx.n_time - 1)))
    center = np.asarray(p["waypoint_center_rtn_m"], dtype=float)
    radius = float(p["waypoint_radius_m"])
    distance = np.linalg.norm(ctx.pos - center[None, :], axis=1)
    active = np.asarray([node], dtype=int)
    return [threshold_check(
        "radial_waypoint_distance", distance, radius, kind="max", tol=0.05,
        active=active, units="m"
    )]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new scenario [middle-third-orbit-20-30m](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/middle-third-orbit-20-30m/README.md>). It enforces a 20–30 m target range at nodes from `floor(n_time/3)` through `floor(2*n_time/3)`, inclusive. The maximum is a convex keep-in sphere; the minimum is a non-convex keep-out sphere. Both radii and window fractions are parameterized. I kept the default initial state and pass-by endpoint.

The final run **passed**: solver status `optimal` in 5 iterations. Checks reported:

- `middle_third_range_max`: **30 m**, step 50 — PASS
- `middle_third_range_min`: **20.0414 m**, step 28 — PASS
- `range_min_20m_between_nodes`: **0**, step 28 — informational
- `scenario_keep_out_between_nodes`: **−14.99**, step 28 — informational
- `scenario_keep_out`: **20.0414 m** against 5 m minimum, step 28 — PASS

Run folder: [final run](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/middle-third-orbit-20-30m/runs/middle-third-orbit-20-30m-d3b8999d/1/>). Dashboard: [scenario run dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/middle-third-orbit-20-30m-runs-middle-third-orbit-20-30m-d3b8999d-1/dashboard.html>).
```

`constraint_candidate_template_middle-third-orbit-20-30m.py`:

```python
"""Range shell constraints for the middle third of the trajectory."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_range = float(p["min_range_m"])
        max_range = float(p["max_range_m"])
        start = int(self.n_time * float(p["window_start_frac"]))
        end = int(self.n_time * float(p["window_end_frac"]))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        return [
            {
                "type": "convex",
                "label": "range_max_30m",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= max_range],
            },
            {
                "type": "non-convex",
                "label": "range_min_20m",
                "trigger_condition": window,
                "row_func": lambda z_row, psi_row: min_range - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_middle-third-orbit-20-30m.py`:

```python
"""Node validation for the requested middle-third range shell."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p = ctx.params
    start = int(ctx.n_time * float(p["window_start_frac"]))
    end = int(ctx.n_time * float(p["window_end_frac"]))
    active = np.arange(start, end + 1)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    return [
        threshold_check("middle_third_range_max", ranges, float(p["max_range_m"]),
                        kind="max", tol=0.01, active=active, units="m"),
        threshold_check("middle_third_range_min", ranges, float(p["min_range_m"]),
                        kind="min", tol=0.01, active=active, units="m"),
    ]

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new **midcourse_out_of_plane_overtake** scenario. The chaser stays at least 15 m on the +N side of the orbital plane throughout the middle third and reaches T = 0 at step 37, with the default endpoints placing it behind the target initially and ahead at the end.

The final run **passed**: solve status `optimal` (12 iterations). All checks passed, including the scenario-wide keep-out. The coast keep-out check was informational and passed.

- Run folder: [run 1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midcourse_out_of_plane_overtake/runs/midcourse_out_of_plane_overtake-56cb4d08/1>)
- Dashboard: [scenario dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midcourse_out_of_plane_overtake-runs-midcourse_out_of_plane_overtake-56cb4d08-1/dashboard.html>)

I chose the +N side, which meets the request’s “either side” allowance.
```

`constraint_candidate_template_midcourse_out_of_plane_overtake.py`:

```python
"""Hard constraints for a mid-course out-of-plane overtake."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["middle_start_idx"])
        end = int(p["middle_end_idx"])
        crossing = int(p["crossing_idx"])
        min_normal = float(p["min_normal_offset_m"])

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "convex",
                "label": "middle_third_out_of_plane",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [rtn(t)[2] >= min_normal],
            },
            {
                "type": "convex",
                "label": "along_track_overtake",
                "trigger_condition": {"type": "indices", "indices": [crossing]},
                "constraint": lambda t: [rtn(t)[1] == 0.0],
            },
        ]

```

`validation_midcourse_out_of_plane_overtake.py`:

```python
"""Node checks matching the enforced middle-third offset and overtake waypoint."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    start, end = int(p["middle_start_idx"]), int(p["middle_end_idx"])
    crossing = int(p["crossing_idx"])
    minimum = float(p["min_normal_offset_m"])
    normal = ctx.pos[start : end + 1, 2]
    worst_offset = float(np.min(normal))
    checks = [make_check(
        "middle_third_out_of_plane", worst_offset >= minimum - 1e-3,
        value=worst_offset, limit=minimum, tol=1e-3, worst_index=start + int(np.argmin(normal)), units="m",
    )]
    along = float(ctx.pos[crossing, 1])
    checks.append(make_check(
        "along_track_overtake", abs(along) <= 1e-2,
        value=along, limit=0.0, tol=1e-2, worst_index=crossing, units="m",
        detail="Along-track position is zero at the designated crossing node.",
    ))
    return checks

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

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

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

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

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

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded
