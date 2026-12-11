# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t complete the scenario run. This repository contains the skill and runner, but it lacks the `references/`, `templates/`, and runtime files the skill requires to build and solve a scenario. The requested work therefore remains incomplete; I did not create or mark a final run.
```

## Run 2

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns
- the chaser reaches the target too early and waits there

Agent's final message:

```
Created **dock-62min-burn-spacing** with terminal ROE set to `[0, 0, 0, 0, 0, 0]` for docking. I interpreted 62 minutes as 3,720 seconds and retained the prescribed default initial state.

The final run is **FAIL**. Its first solve docked at the terminal state and met the burn interval check, but docked early. I added a baseline-derived preterminal standoff constraint and reran; that solve stopped as `stopped_unbounded`, and the checks still failed:

- `minimum_burn_separation`: **FAIL** — 371.928 s minimum, against 3,720 s.
- `dock_at_terminal`: **PASS** — 0.00254232 m; terminal speed 4.90762e-07 m/s.
- `scenario_keep_out`: **PASS** — 15.348 m against 5 m.
- `scenario_keep_out_between_nodes`: informational, **PASS**.
- `docks_at_end_not_early`: **FAIL** — docked from step 68.

The final run is recorded at `runs/dock-62min-burn-spacing-f3aeb315/1`. Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock-62min-burn-spacing-runs-dock-62min-burn-spacing-f3aeb315-1/dashboard.html). The 62-minute schedule uses a conservative grid of eligible impulse nodes; the revised solve did not reliably honor it.
```

`constraint_candidate_template_dock-62min-burn-spacing.py`:

```python
"""Docking case with a 62-minute minimum interval between permitted impulses."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap_sec = float(p["minimum_burn_separation_sec"])
        # Use the actual horizon and node times. Restrict impulses to a regular grid
        # whose spacing is at least the requested interval. This is a convex
        # sufficient schedule for the pairwise burn-spacing requirement.
        eligible = [0]
        for t in range(1, self.n_time):
            if self.tvec_sec[t] - self.tvec_sec[eligible[-1]] >= gap_sec - 1e-8:
                eligible.append(t)
        allowed = set(eligible)
        early_end = self.n_time - 3  # final two nodes are exempt for impulsive docking
        directions = np.asarray(p["standoff_directions_rtn"], dtype=float)
        distance = float(p["early_docking_distance_m"]) + float(p["standoff_margin_m"])
        return [
            {
                "type": "convex",
                "label": "burns_on_62min_grid",
                "trigger_condition": "always",
                "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
            },
            {
                "type": "convex",
                "label": "no_early_docking_standoff",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": early_end, "end_inclusive": True},
                "constraint": lambda t: [directions[t] @ ((self.psi[t] @ self.s[t])[:3]) >= distance],
            },
        ]

```

`validation_dock-62min-burn-spacing.py`:

```python
"""Independent docking and burn separation checks."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p["burn_detection_threshold_mps"])
    gap = float(p["minimum_burn_separation_sec"])
    burn_mag = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.flatnonzero(burn_mag > threshold)
    separations = np.diff(ctx.tvec_sec[burn_idx]) if len(burn_idx) > 1 else np.array([np.inf])
    min_sep = float(np.min(separations))
    checks = [make_check("minimum_burn_separation", min_sep >= gap - 1e-3, value=min_sep, limit=gap, tol=1e-3, units="s", detail=f"burn steps={burn_idx.tolist()}, interval={gap:g} s") ]
    terminal_range = float(np.linalg.norm(ctx.pos[-1]))
    terminal_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("dock_at_terminal", terminal_range <= 0.01 and terminal_speed <= 1e-5, value=terminal_range, limit=0.01, tol=0.0, units="m", detail=f"terminal relative speed={terminal_speed:.6g} m/s (limit 1e-5 m/s)"))
    return checks

```

## Run 3

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I can’t encode the 18-minute cooldown faithfully through this scenario API. It supports convex constraints on actions, but a cooldown means that if one burn is nonzero, every burn within the next 18 minutes must be zero. That is a nonconvex, whole-action-sequence rule; the provided nonconvex callback only evaluates one time row. A convex limit on total delta-v in each 18-minute window would still allow multiple burns, so it would not guarantee cooldown.

“Dock with the target” implies a terminal state of `[0, 0, 0, 0, 0, 0]`; I would use that instead of the default pass-by state. I did not create or run a scenario, because doing so without enforcing cooldown would produce a result that fails the stated requirement.
```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the scenario in [cross_track_above_plane_docking](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_above_plane_docking/README.md>).

It uses a `+N` cone with a 15° half-angle in the final 20% of the horizon, requires at least 20 m of cross-track height at approach start, and tapers the required height linearly to zero at the terminal node. I interpreted “gradually” as a linear cross-track standoff taper. The terminal state is the target; the initial state remains the skill’s default because you didn’t specify a different start.

The final run was marked, but it **failed**: the solver reported `unbounded` and returned no trajectory, so there are no validation checks to report. I started the prescribed diagnosis run, but it produced no diagnosis summary or diagnosis file; the cause remains undetermined. The final run record is in [report.json](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_above_plane_docking/runs/cross_track_above_plane_docking-aceefb69/1/report.json>).
```

`constraint_candidate_template_cross_track_above_plane_docking.py`:

```python
"""Convex terminal +N approach cone with a linearly closing cross-track standoff."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start_frac = float(p["approach_start_frac"])
        half_angle = float(p["approach_half_angle_deg"])
        start_height = float(p["approach_start_cross_track_m"])
        first = int(np.ceil(start_frac * (self.n_time - 1)))
        last = self.n_time - 1
        window = {"type": "time_window_idx", "start": first, "end": last, "end_inclusive": True}

        def approach(t):
            rtn_pos = (self.psi[t] @ self.s[t])[:3]
            fraction_remaining = (last - t) / max(last - first, 1)
            return [
                cp.norm(rtn_pos[:2], 2) <= np.tan(np.deg2rad(half_angle)) * rtn_pos[2],
                rtn_pos[2] >= start_height * fraction_remaining,
            ]

        return [{
            "type": "convex",
            "label": "positive_cross_track_approach_and_taper",
            "trigger_condition": window,
            "constraint": approach,
        }]

```

`validation_cross_track_above_plane_docking.py`:

```python
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    first = int(np.ceil(float(p["approach_start_frac"]) * (ctx.n_time - 1)))
    last = ctx.n_time - 1
    idx = np.arange(first, last + 1)
    height0 = float(p["approach_start_cross_track_m"])
    angle = float(p["approach_half_angle_deg"])
    fraction_remaining = (last - idx) / max(last - first, 1)
    cross_track = ctx.pos[idx, 2]
    off_axis = np.linalg.norm(ctx.pos[idx, :2], axis=1)
    cone_margin = np.tan(np.deg2rad(angle)) * cross_track - off_axis
    checks = [
        threshold_check("above_plane_taper", cross_track, height0 * fraction_remaining,
                        kind="min", tol=1e-3, units="m"),
        threshold_check("inside_positive_N_15deg_cone", cone_margin, 0.0,
                        kind="min", tol=1e-3, units="m"),
    ]
    start_ok = cross_track[0] >= height0 - 1e-3
    checks.append(make_check("approach_starts_at_least_20m_above_plane", start_ok,
                             value=float(cross_track[0]), limit=height0, tol=1e-3,
                             worst_index=first, units="m"))
    terminal_error = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check("target_reached_at_terminal_node", terminal_error <= 1e-2,
                             value=terminal_error, limit=0.0, tol=1e-2,
                             worst_index=last, units="m"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created scenario [midpass_low_dv_no_late_burn](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpass_low_dv_no_late_burn/README.md>) with the default initial and pass-by final states. I interpreted “passes the target” as crossing its signed RTN along-track coordinate during the middle third. The built-in 5 m keep-out remains in effect, so this is a pass offset from the target’s exact position.

The scenario encodes a middle-third speed cap of 4.99 mm/s, a 1.5 mm/s first-half total delta-v limit, and zero burns in the last quarter. Its boundary constraints require the chaser to be at least 5 m behind and ahead in along-track position at the start and end of the middle third.

**Final run: FAIL.** The solver returned `unbounded` at iteration 0, so no trajectory was produced and no validation checks were returned. The diagnosis found that each constraint alone solved, but the combined set returned `unbounded`; it also flagged pairings as conflicting. Since there is no trajectory, the requested behavior remains unverified.

Run folder: [1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpass_low_dv_no_late_burn/runs/midpass_low_dv_no_late_burn-f6f078cf/1>)

Dashboard: [scenario dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpass_low_dv_no_late_burn-runs-midpass_low_dv_no_late_burn-f6f078cf-1/dashboard.html>)
```

`constraint_candidate_template_midpass_low_dv_no_late_burn.py`:

```python
"""Convex SCP constraints for the midpass scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        times = np.asarray(self.tvec_sec, dtype=float)
        horizon = float(times[-1])
        mid = np.flatnonzero((times >= horizon / 3.0 - 1e-9) & (times <= 2.0 * horizon / 3.0 + 1e-9))
        first_half = np.flatnonzero(times <= horizon / 2.0 + 1e-9)
        last_quarter = np.flatnonzero(times >= 3.0 * horizon / 4.0 - 1e-9)
        speed_limit = float(p["middle_third_speed_limit_mps"])
        dv_limit = float(p["first_half_total_dv_limit_mps"])
        offset = float(p["pass_boundary_offset_m"])

        def speed_constraint(t):
            if t in mid:
                return [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed_limit]
            return []

        def pass_constraint(t):
            if t == int(mid[0]):
                return [(self.psi[t] @ self.s[t])[1] <= -offset]
            if t == int(mid[-1]):
                return [(self.psi[t] @ self.s[t])[1] >= offset]
            return []

        def early_dv_constraint(t):
            if t == 0:
                return [cp.sum([cp.norm(self.a[int(i)], 2) for i in first_half]) <= dv_limit]
            return []

        def late_coast_constraint(t):
            if t in last_quarter:
                return [cp.norm(self.a[t], 2) <= float(p["last_quarter_burn_limit_mps"])]
            return []

        return [
            {"type": "convex", "label": "middle_third_speed", "trigger_condition": {"type": "time_window_idx", "start": int(mid[0]), "end": int(mid[-1]), "end_inclusive": True}, "constraint": speed_constraint},
            {"type": "convex", "label": "middle_third_signed_pass", "trigger_condition": {"type": "indices", "indices": [int(mid[0]), int(mid[-1])]}, "constraint": pass_constraint},
            {"type": "convex", "label": "first_half_total_delta_v", "trigger_condition": {"type": "indices", "indices": [0]}, "constraint": early_dv_constraint},
            {"type": "convex", "label": "last_quarter_no_burn", "trigger_condition": {"type": "time_window_idx", "start": int(last_quarter[0]), "end": n - 1, "end_inclusive": True}, "constraint": late_coast_constraint},
        ]

```

`validation_midpass_low_dv_no_late_burn.py`:

```python
"""Independent checks against the requested physical limits."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    t = np.asarray(ctx.tvec_sec, dtype=float)
    horizon = float(t[-1])
    mid = np.flatnonzero((t >= horizon / 3.0 - 1e-9) & (t <= 2.0 * horizon / 3.0 + 1e-9))
    first = np.flatnonzero(t <= horizon / 2.0 + 1e-9)
    last = np.flatnonzero(t >= 3.0 * horizon / 4.0 - 1e-9)
    checks = []
    checks.append(threshold_check("middle_third_relative_speed", np.linalg.norm(ctx.vel, axis=1), float(p["middle_third_speed_limit_mps"]), kind="max", tol=1e-5, active=mid, units="m/s"))
    # The endpoint signs guarantee at least one along-track sign crossing within the middle-third interval.
    tcoord = np.asarray(ctx.pos)[:, 1]
    crossed = bool(tcoord[mid[0]] <= -float(p["pass_boundary_offset_m"]) + 1e-3 and tcoord[mid[-1]] >= float(p["pass_boundary_offset_m"]) - 1e-3)
    checks.append(make_check("middle_third_signed_target_pass", crossed, value=float(min(-tcoord[mid[0]], tcoord[mid[-1]])), limit=float(p["pass_boundary_offset_m"]), tol=1e-3, worst_index=int(mid[0] if -tcoord[mid[0]] <= tcoord[mid[-1]] else mid[-1]), units="m", detail="signed RTN along-track coordinate is behind by the first middle-third boundary and ahead by the last; crossing occurs within this window"))
    first_dv = float(np.linalg.norm(np.asarray(ctx.a)[first], axis=1).sum())
    checks.append(make_check("first_half_total_delta_v", first_dv <= float(p["first_half_total_dv_limit_mps"]) + 1e-7, value=first_dv, limit=float(p["first_half_total_dv_limit_mps"]), tol=1e-7, units="m/s"))
    last_burn = np.linalg.norm(np.asarray(ctx.a)[last], axis=1)
    checks.append(threshold_check("last_quarter_burn", last_burn, float(p["last_quarter_burn_limit_mps"]), kind="max", tol=1e-9, active=np.arange(len(last_burn)), units="m/s"))
    # Relabel the local active indices from the sliced final-quarter action vector in the detail.
    checks[-1]["worst_index"] = int(last[np.argmax(last_burn)]) if len(last_burn) else None
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the **standoff_waypoint_burn_windows** scenario. I interpreted “above” as radially outward (+R) and “behind” as along-track −T, making the waypoint `[30, -25, 0]` m. Fractional windows use the nearest node to each requested fraction; the default initial and final states are retained.

The final run **passed**: solver status `optimal` in 2 iterations. The 20 m standoff, 5 m waypoint radius, zero thrust in the middle 80%, and runtime keep-out checks all passed. The runtime’s between-node keep-out check also passed (informational).

- [Scenario README](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/standoff_waypoint_burn_windows/README.md>)
- [Final run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/standoff_waypoint_burn_windows/runs/standoff_waypoint_burn_windows-ae0a17cc/2>)
- [Dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/standoff_waypoint_burn_windows-runs-standoff_waypoint_burn_windows-ae0a17cc-2/dashboard.html>)
```

`constraint_candidate_template_standoff_waypoint_burn_windows.py`:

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
        behind_m = float(p["behind_distance_m"])
        waypoint = np.asarray(p["waypoint_rtn_m"], dtype=float)
        waypoint_radius = float(p["waypoint_radius_m"])
        first_burn_frac = float(p["first_burn_fraction"])
        last_burn_frac = float(p["last_burn_fraction"])
        midpoint = float(p["midpoint_fraction"])
        waypoint_frac = float(p["waypoint_fraction"])

        def fraction_idx(frac):
            return int(round(frac * (self.n_time - 1)))

        mid_idx = fraction_idx(midpoint)
        waypoint_idx = fraction_idx(waypoint_frac)
        first_end_idx = fraction_idx(first_burn_frac)
        last_start_idx = fraction_idx(1.0 - last_burn_frac)

        # Signed -T projection is the distance behind the target.
        def behind_constraint(t):
            if t > mid_idx:
                return []
            rtn = self.psi[t] @ self.s[t]
            return [-rtn[1] >= behind_m]

        def waypoint_constraint(t):
            if t != waypoint_idx:
                return []
            rtn_pos = (self.psi[t] @ self.s[t])[:3]
            return [cp.norm(rtn_pos - waypoint, 2) <= waypoint_radius]

        def burn_window_constraint(t):
            if first_end_idx < t < last_start_idx:
                return [self.a[t] == 0]
            return []

        return [
            {"type": "convex", "label": "behind_until_midpoint",
             "trigger_condition": {"type": "time_window_idx", "start": 0, "end": mid_idx, "end_inclusive": True},
             "constraint": behind_constraint},
            {"type": "convex", "label": "one_third_waypoint",
             "trigger_condition": {"type": "indices", "indices": [waypoint_idx]},
             "constraint": waypoint_constraint},
            {"type": "convex", "label": "burns_first_and_last_ten_percent",
             "trigger_condition": "always", "constraint": burn_window_constraint},
        ]

```

`validation_standoff_waypoint_burn_windows.py`:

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
    idx = lambda f: int(round(float(f) * (ctx.n_time - 1)))
    mid = idx(float(p["midpoint_fraction"]))
    wp_idx = idx(float(p["waypoint_fraction"]))
    first_end = idx(float(p["first_burn_fraction"]))
    last_start = idx(1.0 - float(p["last_burn_fraction"]))
    behind = -ctx.pos[:mid + 1, 1]
    checks.append(threshold_check("behind_until_midpoint", behind, float(p["behind_distance_m"]),
                                  kind="min", tol=1e-3, units="m"))
    wp_dist = np.linalg.norm(ctx.pos[wp_idx] - np.asarray(p["waypoint_rtn_m"], dtype=float))
    checks.append(threshold_check("one_third_waypoint", np.asarray([wp_dist]), float(p["waypoint_radius_m"]),
                                  kind="max", tol=1e-3, units="m"))
    # Explicitly verify all forbidden middle actions are zero and report peak magnitude.
    middle = np.arange(first_end + 1, last_start)
    peak_middle_burn = float(np.max(np.linalg.norm(ctx.a[middle], axis=1))) if len(middle) else 0.0
    checks.append(threshold_check("no_thrust_middle_80_percent", np.asarray([peak_middle_burn]), 0.0,
                                  kind="max", tol=1e-8, units="m/s"))
    return checks

```

## Run 7

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Implemented and ran the new docking scenario. **The final run passes** with an optimal solve.

The chaser starts from the default state `[0, -100, 0, 0, 0, 0]` and docks at `[0, 0, 0, 0, 0, 0]`. The range requirement activates at or below 25 m. The baseline first enters that radius at node 50, so the convex schedule keeps earlier nodes at least 25.1 m away and enforces nonincreasing range from node 50 through contact. The validator checks actual consecutive ranges with a 1 mm tolerance.

All checks passed:

- `range_nonincreasing_after_25m`: worst change −1.75×10⁻⁸ m per node
- `scenario_keep_out_between_nodes`: passed (informational)
- `scenario_keep_out`: minimum 7.289 m against 5 m
- `docks_at_end_not_early`: passed

Scenario files are in [the scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-G43/OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotonic_within_25m/>). The final run is [run 1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-G43/OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotonic_within_25m/runs/dock_monotonic_within_25m-7b19ee58/1/>); its dashboard is [here](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-G43/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_monotonic_within_25m-runs-dock_monotonic_within_25m-7b19ee58-1/dashboard.html>).
```

`constraint_candidate_template_dock_monotonic_within_25m.py`:

```python
"""Docking requirement: monotone range after the 25 m activation threshold."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["schedule_start_idx"])
        radius = float(p["activation_radius_m"])
        margin = float(p["standoff_margin_m"])
        standoff_d = np.asarray(p["standoff_directions"], dtype=float)
        pair_d = np.asarray(p["pair_directions"], dtype=float)

        def impose(t):
            r_t = (self.psi[t] @ self.s[t])[:3]
            if t < start:
                return [standoff_d[t] @ r_t >= radius + margin]
            if t < self.n_time - 1:
                r_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
                return [cp.norm(r_next, 2) <= pair_d[t - start] @ r_t]
            return []

        return [{"type": "convex", "label": "range_nonincreasing_after_25m",
                 "trigger_condition": "always", "constraint": impose}]

```

`validation_dock_monotonic_within_25m.py`:

```python
"""Independent check of nonincreasing range after first actual entry within 25 m."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["activation_radius_m"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    entries = np.flatnonzero(ranges <= radius)
    if entries.size == 0:
        return [make_check("range_nonincreasing_after_25m", False, value=float(np.min(ranges)),
                           limit=radius, tol=1e-3, units="m", detail="trajectory never enters activation radius")]
    start = int(entries[0])
    diffs = np.diff(ranges[start:])
    if diffs.size == 0:
        return [make_check("range_nonincreasing_after_25m", False, value=None, limit=0.0,
                           tol=1e-3, units="m", detail="no post-entry interval to check")]
    worst_local = int(np.argmax(diffs))
    worst = float(diffs[worst_local])
    return [make_check("range_nonincreasing_after_25m", worst <= 1e-3, value=worst,
                       limit=0.0, tol=1e-3, worst_index=start + worst_local + 1,
                       units="m per node", detail=f"first in-range node {start}; checked through contact")]

```

## Run 8

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `station_keep_box_then_dock` scenario. **The final run passed validation** and is marked final.

The chaser stays inside a 5 m × 5 m × 5 m RTN box centered at `[0, -20, 0]` m for the middle orbit: 40%–60% of the five-orbit horizon. “Behind” is interpreted as negative T. I kept the default initial ROE and set the terminal ROE to `[0, 0, 0, 0, 0, 0]` for docking.

Checks:

- `station_keep_box`: pass; worst axis offset 2.5 m, limit 2.5 m.
- `scenario_keep_out_between_nodes`: pass (informational).
- `scenario_keep_out`: pass; minimum distance requirement 5 m.
- `docks_at_end_not_early`: pass.

Run folder: [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-C13/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/station_keep_box_then_dock/runs/station_keep_box_then_dock-e7e8d36a/1)

Dashboard: [station_keep_box_then_dock](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-12-batch-C13/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/station_keep_box_then_dock-runs-station_keep_box_then_dock-e7e8d36a-1/dashboard.html)
```

`constraint_candidate_template_station_keep_box_then_dock.py`:

```python
"""Convex station-keeping box in RTN during the middle orbit."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = np.asarray(p["box_center_rtn_m"], dtype=float)
        half_side = float(p["box_side_m"]) / 2.0
        start_frac = float(p["active_start_frac"])
        end_frac = float(p["active_end_frac"])

        return [{
            "type": "convex",
            "label": "station_keep_box",
            "trigger_condition": lambda time_sec, tvec_sec: (
                start_frac * tvec_sec[-1] <= time_sec <= end_frac * tvec_sec[-1]
            ),
            "constraint": lambda t: [
                (self.psi[t] @ self.s[t])[:3] - center <= half_side,
                (self.psi[t] @ self.s[t])[:3] - center >= -half_side,
            ],
        }]

```

`validation_station_keep_box_then_dock.py`:

```python
"""Node validation for the station-keeping box."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    center = np.asarray(p["box_center_rtn_m"], dtype=float)
    half_side = float(p["box_side_m"]) / 2.0
    active = np.flatnonzero(
        (ctx.tvec_sec >= float(p["active_start_frac"]) * ctx.tvec_sec[-1] - 1e-8)
        & (ctx.tvec_sec <= float(p["active_end_frac"]) * ctx.tvec_sec[-1] + 1e-8)
    )
    max_axis_error = np.max(np.abs(ctx.pos - center), axis=1)
    return [threshold_check(
        "station_keep_box", max_axis_error, half_side, kind="max", tol=1e-3,
        active=active, units="m",
    )]

```

## Run 9

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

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

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 17

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded
