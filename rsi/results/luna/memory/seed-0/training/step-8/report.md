# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 0.121 mm/s

Agent's final message:

```
Created the **dock-from-behind** scenario. It uses the default initial state, docks at the target, and interprets “behind” as the −T direction. The lateral offset is `sqrt(R²+N²)`; relative speed is the full RTN velocity norm.

I used a sufficient phase split: enforce both limits from the final 20% of the horizon, and keep range above 10.01 m beforehand. The final run entered the 10 m range one node before that window, so the coverage check failed. The second run also exceeded the speed limit at one node.

**Final run:** `dock-from-behind__params-e085690c71/2` — solve status `max_w` (41 iterations), validation **FAIL**. Checks:

- **FAIL** relative speed: 0.0017875 m/s; limit 0.00166667 m/s.
- **PASS** lateral offset: 0.500002 m; limit 0.5 m, with 0.001 m validation tolerance.
- **FAIL** range-trigger coverage: one node outside the enforcement window (step 58).
- **PASS** pre-window range constraint between nodes (informational).
- **PASS** scenario keep-out between nodes (informational).
- **PASS** scenario keep-out at nodes: minimum 8.77413 m; required 5 m.
- **PASS** no early docking.

The required diagnosis found the individual constraints solve, while the combined solve reaches `max_w` and fails the speed and coverage checks. The skill directs stopping here rather than further tuning. The phase split is sufficient but more restrictive than the original range-triggered requirement, so this result does not establish that the original requirement is infeasible.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock-from-behind/README.md)  
Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock-from-behind/runs/dock-from-behind__params-e085690c71/2/report.json)  
Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock-from-behind-runs-dock-from-behind__params-e085690c71-2/dashboard.html)
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Constraints for a low-speed final approach along the -T axis."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = max(0, int(self.n_time * float(p["enforcement_start_fraction"])) - 1)
        final_end = self.n_time - 1
        approach_range = float(p["approach_range_m"])
        buffer = float(p["activation_buffer_m"])
        max_speed = float(p["max_relative_speed_mps"])
        max_lateral = float(p["max_lateral_offset_m"])

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "non-convex",
                "label": "stay_outside_approach_range_before_window",
                "trigger_condition": {
                    "type": "time_window_idx", "start": 0,
                    "end": start - 1, "end_inclusive": True,
                } if start > 0 else "never",
                # Positive inside the buffered 10 m boundary (plus margin).
                "row_func": lambda z, psi: (approach_range + buffer) - jnp.sqrt(
                    jnp.sum((psi @ z[:6])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "final_approach_speed_and_lateral_offset",
                "trigger_condition": {
                    "type": "time_window_idx", "start": start,
                    "end": final_end, "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.norm(rtn(t)[3:6], 2) <= max_speed,
                    cp.norm(rtn(t)[[0, 2]], 2) <= max_lateral,
                ],
            },
        ]

```

`validation_dock_from_behind.py`:

```python
"""Node checks for the final approach requirements."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    start = max(0, int(ctx.n_time * float(p["enforcement_start_fraction"])) - 1)
    idx = np.arange(start, ctx.n_time)
    approach_range = float(p["approach_range_m"])
    speed_limit = float(p["max_relative_speed_mps"])
    lateral_limit = float(p["max_lateral_offset_m"])
    tol_mps = 1e-5
    tol_m = 1e-3

    checks.append(threshold_check(
        "final_approach_relative_speed", np.linalg.norm(ctx.vel, axis=1),
        speed_limit, kind="max", tol=tol_mps, active=idx, units="m/s"))
    checks.append(threshold_check(
        "final_approach_lateral_offset", np.linalg.norm(ctx.pos[:, [0, 2]], axis=1),
        lateral_limit, kind="max", tol=tol_m, active=idx, units="m"))

    in_range = np.flatnonzero(np.linalg.norm(ctx.pos, axis=1) <= approach_range + tol_m)
    uncovered = in_range[in_range < start]
    checks.append(make_check(
        "range_trigger_covered_by_enforcement_window", len(uncovered) == 0,
        value=len(uncovered), limit=0, tol=0, worst_index=int(uncovered[0]) if len(uncovered) else None,
        units="nodes", detail=(f"in-range nodes={in_range.tolist()}, enforcement starts at {start}")))
    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the new **`docking_62min_burn_spacing`** scenario in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/docking_62min_burn_spacing).

I assumed burns are impulsive actions at solver time nodes. The scenario allows actions only at nodes spaced by at least 62 minutes, uses the documented default initial state, and sets the terminal state to the target. I also added a preterminal `-T ≥ 0.01 m` condition to discourage docking before the final approach.

The final run is marked final, but **did not pass**:

- Solve: `stopped_unbounded` (1 iteration); validation: `FAIL`.
- Burn separation: **PASS**, worst gap 4091.21 s (minimum 3720 s).
- No early docking: **FAIL**, worst range 0.00832 m (limit 0.01 m).
- Terminal position: **PASS**, 0.00240 m (limit 0.01 m).
- Terminal velocity: **PASS**, 5.50e-7 m/s (limit 0.0001 m/s).
- Scenario keep-out: **PASS**, minimum 5.15386 m (limit 5 m).
- Keep-out between nodes: **PASS**, informational.
- `docks_at_end_not_early`: **FAIL**, docking began at node 66, before the final two nodes.

The diagnostic pass was inconclusive: its validation step encountered a parameter-key error, which I corrected before the final run. I did not run another diagnosis. The final run is at `runs/docking_62min_burn_spacing__params-497210779e/2`; its dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/docking_62min_burn_spacing-runs-docking_62min_burn_spacing__params-9d9630cb18/dashboard.html).
```

`constraint_candidate_template_docking_62min_burn_spacing.py`:

```python
"""Docking scenario with discrete burn scheduling at least 62 minutes apart."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p["min_burn_separation_min"]) * 60.0
        # Select a sparse set of solver nodes with at least the requested elapsed time
        # between consecutive eligible burns. All actions at other nodes are fixed to zero.
        eligible = []
        last_time = None
        for k, time_sec in enumerate(np.asarray(self.tvec_sec, dtype=float)):
            if last_time is None or time_sec - last_time >= min_gap_sec - 1e-8:
                eligible.append(k)
                last_time = time_sec
        eligible_set = set(eligible)

        return [{
            "type": "convex",
            "label": "minimum_burn_separation",
            "constraint": lambda t: ([cp.norm(self.a[t], 2) <= float(p.get("u_max_mps", 5.0))]
                                      if t in eligible_set else [self.a[t] == 0]),
        }, {
            "type": "convex",
            "label": "no_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0,
                                  "end": self.n_time - 3, "end_inclusive": True},
            # Stay on the initial -T side of the target until the final approach.
            "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= float(p["preterminal_standoff_m"])],
        }]

```

`validation_docking_62min_burn_spacing.py`:

```python
"""Validate docking terminal state and elapsed time between nonzero impulses."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    gap_sec = float(p["min_burn_separation_min"]) * 60.0
    # Treat numerical solver residue below 1e-7 m/s as a zero action.
    burn_tol_mps = 1e-7
    burn_idx = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_tol_mps)
    if burn_idx.size >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_idx])
        worst = int(np.argmin(gaps))
        passed = bool(np.all(gaps >= gap_sec - 1.0))
        checks.append(make_check(
            "burn_separation", passed, value=float(gaps[worst]), limit=gap_sec,
            tol=1.0, worst_index=int(burn_idx[worst + 1]), units="s",
            detail=f"nonzero impulses at nodes {burn_idx.tolist()}; 1 s validation tolerance",
        ))
    else:
        checks.append(make_check(
            "burn_separation", True, value=None, limit=gap_sec, tol=1.0,
            units="s", detail=f"{burn_idx.size} nonzero impulse(s); no pair violates spacing",
        ))

    preterminal_end = ctx.n_time - 3
    preterminal_range = np.linalg.norm(ctx.pos[:preterminal_end + 1], axis=1)
    requested_radius = float(p["preterminal_standoff_m"])
    checks.append(make_check(
        "no_early_docking", bool(np.all(preterminal_range >= requested_radius - 1e-3)),
        value=float(np.min(preterminal_range)), limit=requested_radius, tol=1e-3,
        worst_index=int(np.argmin(preterminal_range)), units="m",
        detail=f"nodes 0 through {preterminal_end}; final two nodes permit docking",
    ))

    pos_err = float(np.linalg.norm(ctx.rtn[-1, :3]))
    vel_err = float(np.linalg.norm(ctx.rtn[-1, 3:]))
    checks.append(make_check(
        "docking_terminal_position", pos_err <= float(p["dock_position_tol_m"]),
        value=pos_err, limit=float(p["dock_position_tol_m"]), tol=0.0,
        worst_index=ctx.n_time - 1, units="m",
    ))
    checks.append(make_check(
        "docking_terminal_velocity", vel_err <= float(p["dock_velocity_tol_mps"]),
        value=vel_err, limit=float(p["dock_velocity_tol_mps"]), tol=0.0,
        worst_index=ctx.n_time - 1, units="m/s",
    ))
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new **behind-then-pass** scenario. It keeps the chaser at least 20 m behind through the time midpoint, then requires it to reach the target’s along-track position afterward and finish 100 m ahead. I interpreted “midpoint” as halfway through total trajectory time and used the repository’s default initial state, 100 m behind.

The final run **passed**. The closest pre-midpoint along-track position was −20 m; after midpoint the trajectory reached +100.575 m. The runtime’s 5 m keep-out also passed. The final run is recorded at [run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/behind-then-pass/runs/behind-then-pass__midpoint_frac-0.5__minimum_behind_m-20/1>) and its [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/behind-then-pass-runs-behind-then-pass__midpoint_frac-0-5__minimum-f5713d390e/dashboard.html>). Scenario definition and constraint details are in [README.md](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/behind-then-pass/README.md>).
```

`constraint_candidate_template_behind-then-pass.py`:

```python
"""Constraint candidates for the behind-then-pass scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        minimum_behind_m = float(p["minimum_behind_m"])
        midpoint_frac = float(p["midpoint_frac"])
        end_idx = int(np.searchsorted(self.tvec_sec, midpoint_frac * self.tvec_sec[-1], side="right") - 1)
        end_idx = max(0, min(end_idx, self.n_time - 1))
        return [{
            "type": "convex",
            "label": "stay_behind_until_midpoint",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": end_idx,
                                  "end_inclusive": True},
            "constraint": lambda t: [
                (self.psi[t] @ self.s[t])[1] <= -minimum_behind_m
            ],
        }]

```

`validation_behind-then-pass.py`:

```python
"""Node checks for the pre-midpoint separation and post-midpoint pass-by."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint_sec = float(p["midpoint_frac"]) * float(ctx.tvec_sec[-1])
    pre = ctx.tvec_sec <= midpoint_sec + 1e-9
    post = ctx.tvec_sec > midpoint_sec + 1e-9
    along_track = ctx.pos[:, 1]
    min_behind = float(p["minimum_behind_m"])
    tol = 1e-3
    worst = int(np.argmax(along_track[pre]))
    checks = [make_check(
        "stay_behind_until_midpoint", along_track[pre][worst] <= -min_behind + tol,
        value=float(along_track[pre][worst]), limit=-min_behind, tol=tol,
        worst_index=int(np.flatnonzero(pre)[worst]), units="m",
        detail="maximum T coordinate through the time midpoint; T<0 is behind",
    )]
    if post.any():
        first_post = int(np.flatnonzero(post)[0])
        crossed = bool(np.any(along_track[first_post:] >= -tol))
        checks.append(make_check(
            "passes_target_after_midpoint", crossed,
            value=float(np.max(along_track[first_post:])), limit=0.0, tol=tol,
            worst_index=int(first_post + np.argmax(along_track[first_post:])), units="m",
            detail="the trajectory reaches T>=0 after midpoint; terminal state is +100 m along T",
        ))
    else:
        checks.append(make_check("passes_target_after_midpoint", False,
                                 detail="no trajectory nodes occur after the selected midpoint"))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

Agent's final message:

```
Created the new **behind_target_20deg_docking** scenario. It enforces a 20° half-angle cone around the negative along-track (−T) direction at every node, starts from the default 100 m behind-target state, and ends at the target. The 5 m initial standoff makes the approach explicit.

The final run is marked in [final_run.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_target_20deg_docking/final_run.json). Validation **PASS**; all six reported checks passed, including the informational between-nodes check and `docks_at_end_not_early`. The solver status was `stopped_unbounded` (25 iterations), with no reported errors. The final dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/behind_target_20deg_docking-runs-behind_target_20deg_docking__param-2c87440387/dashboard.html).

I interpreted “20 degree cone” as a 20° half-angle, and kept the runtime’s default scenario-wide keep-out.
```

`constraint_candidate_template_behind_target_20deg_docking.py`:

```python
"""Cone-constrained approach to docking from behind the target."""
import cvxpy as cp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle = float(p["cone_half_angle_deg"])
        start_standoff = float(p["start_standoff_m"])
        tangent = float(np.tan(np.deg2rad(half_angle)))

        def cone_constraints(t):
            rtn = self.psi[t] @ self.s[t]
            # Axis is -T. The target (cone apex) is included for terminal docking.
            return [cp.norm(rtn[[0, 2]], 2) <= tangent * (-rtn[1]), -rtn[1] >= 0.0]

        return [
            {
                "type": "convex",
                "label": "behind_target_approach_cone",
                "trigger_condition": "always",
                "constraint": cone_constraints,
            },
            {
                "type": "convex",
                "label": "approach_starts_at_standoff",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= start_standoff],
            },
        ]

```

`validation_behind_target_20deg_docking.py`:

```python
"""Node-wise validation of the full-trajectory -T approach cone and initial standoff."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_angle = float(p["cone_half_angle_deg"])
    tangent = np.tan(np.deg2rad(half_angle))
    # Nonpositive residual means inside the cone; separately require the correct (-T) side.
    cone_residual = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1) - tangent * (-ctx.pos[:, 1])
    wrong_side = np.maximum(ctx.pos[:, 1], 0.0)
    checks = [
        threshold_check("behind_target_approach_cone", cone_residual, 0.0, kind="max", tol=1e-3,
                        units="m"),
        threshold_check("cone_axis_side", wrong_side, 0.0, kind="max", tol=1e-3, units="m"),
    ]
    standoff = float(p["start_standoff_m"])
    checks.append(threshold_check("approach_starts_at_standoff", -ctx.pos[0, 1], standoff,
                                  kind="min", tol=1e-3, active=[0], units="m"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new **midpoint_behind_below_waypoint** scenario. At node 37 of the 75-node trajectory, it requires the chaser to pass within 1 m of RTN point `[-10, -20, 0]` m. “Below” is interpreted as `−R` and “behind” as `−T`. The default initial state is retained; the default terminal state places the chaser ahead of the target for a pass-by.

The final run **passed**: optimal in 13 iterations. The midpoint waypoint check passed at 1 m (limit 1 m, tolerance 0.001 m), and the scenario-wide keep-out check passed at 5.02121 m (minimum 5 m). The keep-out coast check also passed; it is informational.

- Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/midpoint_behind_below_waypoint)
- Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/midpoint_behind_below_waypoint/runs/midpoint_behind_below_waypoint__midpoint_idx-37__waypoint_radius_m-1__waypoint_rtn_m-10.0--20.0-0.0/3)
- Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-8-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/midpoint_behind_below_waypoint-runs-midpoint_behind_below_waypoint-e5e7ce61fa/dashboard.html)
```

`constraint_candidate_template_midpoint_behind_below_waypoint.py`:

```python
"""Convex midpoint waypoint constraint for the requested pass-by."""
import cvxpy as cp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = [float(x) for x in p["waypoint_rtn_m"]]
        radius = float(p["waypoint_radius_m"])
        midpoint = int(p["midpoint_idx"])
        return [{
            "type": "convex",
            "label": "midpoint_waypoint",
            "trigger_condition": {"type": "indices", "indices": [midpoint]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius
            ],
        }]

```

`validation_template_midpoint_behind_below_waypoint.py`:

```python
"""Validation of the midpoint waypoint distance."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    k = int(p["midpoint_idx"])
    center = np.asarray(p["waypoint_rtn_m"], dtype=float)
    distance = np.linalg.norm(ctx.pos - center, axis=1)
    return [threshold_check(
        "midpoint_waypoint_distance", distance,
        float(p["waypoint_radius_m"]), kind="max", tol=1e-3,
        active=np.asarray([k]),
        units="m",
    )]

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 17

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal
