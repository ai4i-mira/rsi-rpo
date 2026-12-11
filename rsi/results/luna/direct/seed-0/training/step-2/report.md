# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t run the docking scenario because this repository contains no `OCP Gen Results/rpod-constraint-integration` directory, templates, or runner. The skill requires those templates and `run_scenario.py`, and says not to recreate or modify the shared runtime. I stopped without creating a partial scenario or claiming a solve result.

Assumption for the requested setup: the 0.2 g limit applies to **each** orbit across the five-orbit horizon. At 150 kg and 70 s Isp, that is about **0.00915 m/s of Δv per orbit** (using \(g_0=9.80665\ \mathrm{m/s^2}\)); docking would use terminal ROE `[0, 0, 0, 0, 0, 0]`, with the default initial state preserved.

The run status, checks, final-run folder, and dashboard path are unavailable because no scenario could be run.
```

## Run 2

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 50.3 deg

Agent's final message:

```
Implemented the new `forward_cone_40m` docking scenario. Inside 40 m, it requires the target-to-chaser position to lie within 25° of +T, expressed as `T >= 0` and `sqrt(R² + N²) <= tan(25°) T`. The conditional constraint is non-convex.

I assumed “docking scenario” means terminal rendezvous at the target, so the final ROE state is `[0,0,0,0,0,0]`. The initial state remains the documented default. The geometry values are parameterized; validation tolerance is 0.01 m.

**Final run:** `stopped_unbounded` after 2 iterations; validation **FAIL**. The diagnostic found the cone constraint was active in the failure. It also found the unconstrained baseline solved, while the cone alone stopped unbounded, so the result points to difficulty solving this requirement with the current formulation.

Checks from the final run:

- `forward_cone_within_40m`: **FAIL**, 14.1489 m violation at step 56 (limit 0, tolerance 0.01 m).
- `forward_cone_within_40m_between_nodes`: **FAIL** (informational), worst 16.6383.
- `scenario_keep_out_between_nodes`: **PASS** (informational), worst −9.6677.
- `scenario_keep_out`: **PASS**, 14.6735 m minimum observed versus 5 m required.
- `docks_at_end_not_early`: **PASS**, 0 early-docked nodes.

Scenario files: [README.md](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_40m/README.md>) · [constraint code](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_40m/constraint_candidate_template_forward_cone_40m.py>)

Final run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_40m/runs/forward_cone_40m-8a00a223/2`

[Dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-G07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_cone_40m-runs-forward_cone_40m-8a00a223-2/dashboard.html>)
```

`constraint_candidate_template_forward_cone_40m.py`:

```python
"""Forward approach sector requirement for the 40 m terminal neighborhood."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["approach_range_m"])
        angle = float(p["approach_half_angle_deg"])
        tan_angle = float(np.tan(np.deg2rad(angle)))

        def conditional_forward_cone(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            r, t, n = pos[0], pos[1], pos[2]
            range_m = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            cone_violation = jnp.maximum(jnp.sqrt(r * r + n * n + 1e-8) - tan_angle * t, -t)
            # Positive only when both inside the range gate and outside the cone.
            # The min formulation is continuous across the 40 m boundary.
            return jnp.minimum(radius - range_m, cone_violation)

        return [{
            "type": "non-convex",
            "label": "forward_cone_within_40m",
            "trigger_condition": "always",
            "row_func": conditional_forward_cone,
            "tol": float(p["constraint_tol_m"]),
        }]

```

`validation_forward_cone_40m.py`:

```python
"""Node validation for the conditional forward approach cone."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["approach_range_m"])
    half_angle = float(p["approach_half_angle_deg"])
    tol = float(p["constraint_tol_m"])
    pos = np.asarray(ctx.pos)
    ranges = np.linalg.norm(pos, axis=1)
    transverse = np.linalg.norm(pos[:, [0, 2]], axis=1)
    axial = pos[:, 1]
    cone_margin = np.maximum(transverse - np.tan(np.deg2rad(half_angle)) * axial, -axial)
    violation = np.minimum(radius - ranges, cone_margin)
    worst = int(np.argmax(violation))
    return [make_check("forward_cone_within_40m", bool(violation[worst] <= tol),
                       value=float(violation[worst]), limit=0.0, tol=tol,
                       worst_index=worst, units="m",
                       detail=f"Conditional implication: range <= {radius:g} m requires forward half-angle <= {half_angle:g} deg.")]

```

## Run 3

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 7.8 mm/s

Agent's final message:

```
The final run is **FAIL**. The near-target speed requirement is active throughout the scenario and over coast segments, but the solver stopped as `stopped_unbounded` after one iteration. The node check found a worst speed of **0.00880284 m/s** at step 61, above the **0.001 m/s** limit. The diagnosis found the same failure with only this constraint; removing scenario constraints produced an optimal baseline solve, but that baseline also failed the speed check.

Other checks passed: `scenario_keep_out` and `docks_at_end_not_early`. The informational coast check `speed_within_6m_between_nodes` also failed, with a worst constraint value of `0.0220083`. The scenario keep-out coast check passed.

The constraint is `min(||v_RTN|| − 0.001 m/s, ||r_RTN|| − 6 m) ≤ 0`, encoding the 6 cm/min limit whenever range is at most 6 m. I chose the default initial state and a zero ROE terminal state for docking; the runtime’s default 5 m keep-out through 80% remains in effect.

- Scenario: [README.md](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-G09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_with_target_6m/README.md)
- Final run report: [report.json](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-G09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_with_target_6m/runs/dock_with_target_6m-647a76a4/1/report.json)
- Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-G09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_with_target_6m-runs-dock_with_target_6m-647a76a4-1/dashboard.html)
```

`constraint_candidate_template_dock_with_target_6m.py`:

```python
"""Conditional near-target speed requirement."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        close_range = float(p["close_range_m"])
        max_speed = float(p["max_relative_speed_mps"])

        # Implication: range <= close_range => speed <= max_speed.
        # Written as min(speed - cap, range - radius) <= 0, so it is non-convex.
        return [{
            "type": "non-convex",
            "label": "speed_within_6m",
            "trigger_condition": "always",
            "row_func": lambda z_row, psi_row: jnp.minimum(
                jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[3:6] ** 2) + 1e-12) - max_speed,
                jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-12) - close_range,
            ),
            "tol": 1e-5,
        }]

```

`validation_dock_with_target_6m.py`:

```python
"""Node validation for conditional speed while within the close-range radius."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["close_range_m"])
    limit = float(p["max_relative_speed_mps"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    speeds = np.linalg.norm(ctx.vel, axis=1)
    active = ranges <= radius + 1e-9
    excess = np.where(active, speeds - limit, -np.inf)
    worst = int(np.argmax(excess)) if np.any(active) else None
    value = float(speeds[worst]) if worst is not None else 0.0
    checks = [make_check(
        "speed_within_6m", bool(not np.any(active) or np.max(excess) <= 1e-5),
        value=value, limit=limit, tol=1e-5, worst_index=worst, units="m/s",
        detail=(f"checked {int(np.sum(active))} nodes with range <= {radius:g} m"),
    )]
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 12.3 m

Agent's final message:

```
Created and ran the new **midpoint_offset_flyby** scenario. The chaser must satisfy `||(R,T,N) - (0,-20,-10)||₂ ≤ 1 m` at midpoint step 37; “behind” means `-T` and “below” means `-N`. I kept the standard initial state and pass-by terminal state.

The final run solved as `optimal` and validation passed. All checks passed:

- `midpoint_offset_waypoint`: 1 m at step 37 (limit 1 m, tolerance 0.001 m).
- `scenario_keep_out_between_nodes`: −6.10574 (informational).
- `scenario_keep_out`: 11.5392 m at step 46 (minimum 5 m).

Scenario files are in [the scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_offset_flyby>). Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_offset_flyby/runs/midpoint_offset_flyby-cc1e0c5e/1>). Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_offset_flyby-runs-midpoint_offset_flyby-cc1e0c5e-1/dashboard.html>).
```

`constraint_candidate_template_midpoint_offset_flyby.py`:

```python
"""Constraints for the midpoint offset flyby scenario."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        midpoint = self.n_time // 2
        center = [
            float(p.get("waypoint_radial_m", 0.0)),
            float(p.get("waypoint_along_track_m", -20.0)),
            float(p.get("waypoint_normal_m", -10.0)),
        ]
        radius = float(p.get("waypoint_radius_m", 1.0))

        return [{
            "type": "convex",
            "label": "midpoint_offset_waypoint",
            "trigger_condition": {"type": "indices", "indices": [midpoint]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius
            ],
        }]

```

`validation_midpoint_offset_flyby.py`:

```python
"""Validation for the midpoint waypoint constraint."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint = ctx.n_time // 2
    center = np.array([
        float(p.get("waypoint_radial_m", 0.0)),
        float(p.get("waypoint_along_track_m", -20.0)),
        float(p.get("waypoint_normal_m", -10.0)),
    ])
    radius = float(p.get("waypoint_radius_m", 1.0))
    distance = np.linalg.norm(ctx.pos - center, axis=1)
    return [threshold_check(
        "midpoint_offset_waypoint", distance, radius, kind="max", tol=1e-3,
        active=[midpoint], units="m",
    )]

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I created the scenario folder at `OCP Gen Results/rpod-constraint-integration/scenarios/quarterway_standoff_cross_track_dv/` and copied in the four scenario module templates. I couldn’t complete the scenario: its constraint code, parameters, validation, README, and final run are still missing, so there is no solve result to report.

The requested delta-v limit is a sum of burn magnitudes over the final quarter. The API reference describes per-node convex constraints but doesn’t explain how to add a trajectory-wide sum; I did not substitute a stricter per-burn cap. I also haven’t confirmed how the supplied RTN mapping handles the requested “above” direction. These details need resolving before the scenario can be implemented and run correctly.
```

`validation_quarterway_standoff_cross_track_dv.py`:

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

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created [midpoint_standoff_pass](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_standoff_pass/README.md>).

The chaser is constrained to remain at least 20 m behind through midpoint node 37, then ends 100 m ahead of the target. I used the standard initial and terminal states; the terminal state makes the requested pass-by explicit.

The final run solved optimally in 5 iterations and validation passed:

- `behind_target_until_midpoint`: 20 m minimum at step 37; passed.
- `target_ahead_at_end`: 100 m; passed.
- `scenario_keep_out`: 5.04188 m minimum; passed.
- `scenario_keep_out_between_nodes`: passed (informational).

Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_standoff_pass/runs/midpoint_standoff_pass-e848d5ff/1`

[Dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_standoff_pass-runs-midpoint_standoff_pass-e848d5ff-1/dashboard.html>)
```

`constraint_candidate_template_midpoint_standoff_pass.py`:

```python
"""Midpoint standoff and subsequent pass-by constraints."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        standoff = float(p["minimum_behind_m"])
        midpoint = int(p["midpoint_idx"])
        return [{
            "type": "convex",
            "label": "behind_target_until_midpoint",
            "trigger_condition": {
                "type": "time_window_idx", "start": 0, "end": midpoint,
                "end_inclusive": True,
            },
            "constraint": lambda t: [
                (self.psi[t] @ self.s[t])[1] <= -standoff
            ],
        }]

```

`validation_midpoint_standoff_pass.py`:

```python
"""Validation for midpoint standoff and pass-by."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint = int(p["midpoint_idx"])
    minimum = float(p["minimum_behind_m"])
    behind_distance = -ctx.pos[:, 1]
    return [
        threshold_check(
            "behind_target_until_midpoint", behind_distance[:midpoint + 1],
            minimum, kind="min", tol=1e-3,
            active=np.arange(midpoint + 1), units="m",
        ),
        threshold_check(
            "target_ahead_at_end", ctx.pos[-1, 1], 0.0,
            kind="min", tol=1e-3, units="m",
        ),
    ]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `radial_waypoint_passby` scenario. The one-third point is the nearest trajectory node to one third of the horizon; at that node, the chaser must be within 5 m of RTN `[30, 0, 0]` m. I kept the documented default initial state and pass-by final state.

The final run **passed**: solver status `optimal` in 5 iterations. The waypoint check passed at step 25 (worst distance 5 m). The scenario-wide target keep-out check passed (minimum 11.8479 m); its between-node check was informational and passed.

- Scenario files: [scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_waypoint_passby>)
- Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_waypoint_passby/runs/radial_waypoint_passby-334aea13/1>)
- Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_waypoint_passby-runs-radial_waypoint_passby-334aea13-1/dashboard.html>)
```

`constraint_candidate_template_radial_waypoint_passby.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = np.asarray(p.get("waypoint_center_rtn_m", [30.0, 0.0, 0.0]), dtype=float)
        radius = float(p.get("waypoint_radius_m", 5.0))
        fraction = float(p.get("waypoint_time_fraction", 1.0 / 3.0))
        step = int(round(fraction * (self.n_time - 1)))
        return [{
            "type": "convex",
            "label": "radial_waypoint",
            "trigger_condition": {"type": "indices", "indices": [step]},
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius],
        }]

```

`validation_radial_waypoint_passby.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    fraction = float(p.get("waypoint_time_fraction", 1.0 / 3.0))
    step = int(round(fraction * (ctx.n_time - 1)))
    center = np.asarray(p.get("waypoint_center_rtn_m", [30.0, 0.0, 0.0]), dtype=float)
    radius = float(p.get("waypoint_radius_m", 5.0))
    distances = np.linalg.norm(ctx.pos - center[None, :], axis=1)
    return [threshold_check("radial_waypoint", distances, radius, kind="max", tol=1e-3,
                            active=[step], units="m")]

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `dock_speed_last_30pct` scenario. The chaser starts at the default ROE state and targets zero ROE for docking. Relative speed is constrained to **≤ 4 mm/s** from `floor(0.70 × (n_time−1))` through the final node.

The final run solved as **optimal** and **passed all checks**: terminal-window relative speed (worst: 3.99997 mm/s), scenario keep-out, and no early docking. The run is marked final.

- Scenario: [README.md](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock_speed_last_30pct/README.md>)
- Report: [report.json](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock_speed_last_30pct/runs/dock_speed_last_30pct-e2b36fd2/1/report.json>)
- Dashboard: [scenario dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_speed_last_30pct/dashboard.html>)
```

`constraint_candidate_template_dock_speed_last_30pct.py`:

```python
"""Speed constraint for a terminal docking scenario."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int((1.0 - float(p["window_fraction"])) * (self.n_time - 1))
        limit = float(p["max_relative_speed_mps"])
        return [{
            "type": "convex",
            "label": "relative_speed_last_30pct",
            "trigger_condition": {
                "type": "time_window_idx", "start": start,
                "end": self.n_time - 1, "end_inclusive": True,
            },
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= limit],
        }]

```

`validation_dock_speed_last_30pct.py`:

```python
"""Validation of relative speed during the terminal 30 percent."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int((1.0 - float(p["window_fraction"])) * (ctx.n_time - 1))
    active = np.arange(start, ctx.n_time)
    speed = np.linalg.norm(ctx.vel, axis=1)
    return [threshold_check(
        "relative_speed_last_30pct", speed,
        float(p["max_relative_speed_mps"]), kind="max", tol=1e-5,
        active=active, units="m/s",
    )]

```

## Run 9

Request:

> Fly one natural-motion circumnavigation of the target at roughly 30 m, somewhere in the second half of the pass, then break out to end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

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

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
