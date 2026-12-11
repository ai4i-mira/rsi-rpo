# Report

4 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I created the new docking scenario, but the baseline run did not produce a trajectory, so I could not derive the fixed directions or run and mark the requested range constraint as final. The first run failed on a syntax error in the generated scenario; the corrected run emitted CVXPY warnings but produced no report or trajectory.

The scenario uses the default initial state and a zero terminal state, assuming “docking” means reaching the target. The planned condition interprets “range decreases” as strict decrease at every node pair from the first node at or inside 60 m. The scenario is **not yet solved or validated**; there are no final checks or final run to report.
```

`constraint_candidate_template_monotone_60m_docking.py`:

```python
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p.get("monotone_suffix_start_idx", 0))
        dirs = np.asarray(p.get("baseline_directions", []), dtype=float)
        radius = float(p.get("activation_range_m", 60.0))
        margin = float(p.get("pre_activation_margin_m", 0.1))
        constraints = []
        if dirs.size == 0:
            return []
        for t in range(start, self.n_time - 1):
            d = dirs[t]
            r0 = (self.psi[t] @ self.s[t])[:3]
            r1 = (self.psi[t + 1] @ self.s[t + 1])[:3]
            constraints.append({"type": "convex", "label": f"range_nonincrease_{t}", "trigger_condition": {"type": "indices", "indices": [t]}, "constraint": lambda i, d=d, r0=r0, r1=r1: [cp.norm(r1, 2) <= d @ r0]})
        for t in range(start):
            d = dirs[t]
            r = (self.psi[t] @ self.s[t])[:3]
            constraints.append({"type": "convex", "label": f"stay_outside_activation_{t}", "trigger_condition": {"type": "indices", "indices": [t]}, "constraint": lambda i, d=d, r=r: [d @ r >= radius + margin]})
        # A single candidate callback per node pair is represented as candidates sharing the convex interface.
        return constraints



```

`validation_monotone_60m_docking.py`:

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

## Run 2

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 26.2 deg

Agent's final message:

```
Created the `dock_behind_cone` scenario. It sets the terminal state to the target and enforces the 12° cone behind the target whenever range is at most 20 m. I kept the documented initial state and default 5 m scenario keep-out through 80% of the horizon.

The final run is marked at [final_run.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_behind_cone/final_run.json). It **failed validation** with solver status `stopped_unbounded` after 11 iterations:

- `behind_cone_within_20m`: **FAIL**, worst residual 0.166682 m at step 71; limit 0 m, tolerance 0.001 m.
- `behind_cone_within_20m_between_nodes`: worst 0.167142; informational.
- `scenario_keep_out_between_nodes`: worst −0.179905; informational.
- `scenario_keep_out`: **PASS**, worst range 5.17653 m; minimum 5 m.
- `docks_at_end_not_early`: **PASS**, zero early-docked nodes.

The final run folder is [final](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_behind_cone/runs/dock_behind_cone-a4dc184c/final), and its dashboard is [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_cone-runs-dock_behind_cone-a4dc184c-final/dashboard.html). The run did not satisfy the requested cone condition.
```

`constraint_candidate_template_dock_behind_cone.py`:

```python
"""Range-gated approach cone behind the target."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("activation_range_m", 20.0))
        angle = np.deg2rad(float(p.get("cone_half_angle_deg", 12.0)))
        tan_angle = float(np.tan(angle))

        def cone_residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r, t, n = rtn[0], rtn[1], rtn[2]
            range_m = jnp.sqrt(r * r + t * t + n * n + 1e-8)
            cross_track = jnp.sqrt(r * r + n * n + 1e-8)
            cone_h = jnp.maximum(cross_track - tan_angle * (-t), t)
            return jnp.where(range_m <= radius, cone_h, -1.0)

        return [{
            "type": "non-convex",
            "label": "behind_cone_within_20m",
            "trigger_condition": "always",
            "row_func": cone_residual,
            "inactive_con_value": -1.0,
            "tol": 1e-3,
        }]

```

`validation_dock_behind_cone.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p.get("activation_range_m", 20.0))
    angle = np.deg2rad(float(p.get("cone_half_angle_deg", 12.0)))
    r, t, n = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    rng = np.linalg.norm(ctx.pos, axis=1)
    residual = np.maximum(np.sqrt(r * r + n * n) - np.tan(angle) * (-t), t)
    active = rng <= radius  # Equality is active by requirement.
    vals = residual[active]
    worst_local = int(np.argmax(vals)) if vals.size else None
    worst = float(vals[worst_local]) if vals.size else 0.0
    index = int(np.flatnonzero(active)[worst_local]) if vals.size else None
    return [make_check(
        "behind_cone_within_20m",
        bool(np.all(vals <= 1e-3)),
        value=worst, limit=0.0, tol=1e-3, worst_index=index, units="m",
        detail=f"active nodes: {int(active.sum())}; range threshold {radius:g} m; half-angle {np.rad2deg(angle):g} deg",
    )]

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T04 (planar bounds): missed by 26.4 m

Agent's final message:

```
Created the **standoff_then_pass** scenario. It keeps the chaser at least 20 m from the target through the midpoint, then ends 100 m ahead on the target’s +T side. I used the repository’s default initial and pass-by terminal states.

The final run **passed**: solver status `optimal` (25 iterations). The closest node during the standoff window was 20.8306 m at step 37; terminal T position was 100 m. All checks passed, including the informational between-node checks.

- Scenario: [README.md](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/standoff_then_pass/README.md)
- Final run: `.../scenarios/standoff_then_pass/runs/standoff_then_pass-9d6e7dd6/1`
- Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/standoff_then_pass-runs-standoff_then_pass-9d6e7dd6-1/dashboard.html)
```

`constraint_candidate_template_standoff_then_pass.py`:

```python
"""20 m standoff through the midpoint, followed by a +T pass-by."""
import jax.numpy as jnp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["standoff_radius_m"])
        midpoint = self.n_time // 2
        return [{
            "type": "non-convex",
            "label": "standoff_until_midpoint",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": midpoint, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: radius - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
            ),
            "tol": 1e-3,
        }]

```

`validation_standoff_then_pass.py`:

```python
"""Node checks for the midpoint standoff and terminal pass-by side."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint = ctx.n_time // 2
    radius = float(p["standoff_radius_m"])
    checks = [threshold_check(
        "standoff_until_midpoint", np.linalg.norm(ctx.pos, axis=1), radius,
        kind="min", tol=1e-3, active=np.arange(midpoint + 1), units="m",
    )]
    # +T is the along-track side ahead of the target; terminal state is the prescribed pass-by.
    terminal_t = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "passed_target_to_positive_T", terminal_t >= -1e-3,
        value=terminal_t, limit=0.0, tol=1e-3, worst_index=ctx.n_time - 1,
        units="m", detail="Terminal along-track position must be on the target's +T side.",
    ))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the `radial_docking_last_quarter` scenario. It specifies a `-R` approach (inward radial, toward Earth in RTN), a 10° cone over the final quarter, a 30 m start standoff, monotonic range closing, and docking at the target. I interpreted “gradually” as nonincreasing range at each approach node. The approach begins at node 56 of 75, the first node at or after 75% of the elapsed horizon.

The required final run is **FAIL**: the solver returned `unbounded` at iteration 0, with no validation checks. Diagnosis found conflicts among pairs of the cone, start standoff, monotonic closing, and early-arrival standoff. Each constraint solved in isolation; the conservative fixed-direction restrictions may contribute to the conflict. I did not relax the requested limits.

- Scenario files: [scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_docking_last_quarter>)
- Final run: [solver log](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_docking_last_quarter/runs/radial_docking_last_quarter-bc6cb516/t-662f1d/solver_log.txt>)
- Diagnosis: [diagnose.json](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_docking_last_quarter/diagnose.json>)
- Dashboard: [final run dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_docking_last_quarter-runs-radial_docking_last_quarter-bc6cb516-t-662f1d/dashboard.html>)
```

`constraint_candidate_template_radial_docking_last_quarter.py`:

```python
"""Radial approach constraints for final-quarter docking."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["approach_start_idx"])
        end = self.n_time - 1
        alpha = np.tan(np.deg2rad(float(p["approach_half_angle_deg"])))
        min_start = float(p["approach_start_range_m"]) + float(p["approach_margin_m"])
        early_floor = float(p["early_arrival_floor_m"])
        early_margin = float(p["early_arrival_margin_m"])
        dirs = np.asarray(p["range_directions"], dtype=float)

        def cone(t):
            r = (self.psi[t] @ self.s[t])[:3]
            return [cp.norm(r[1:3], 2) <= alpha * (-r[0])]

        def standoff(t):
            r = (self.psi[t] @ self.s[t])[:3]
            return [-r[0] >= min_start]

        def closing(t):
            r0 = (self.psi[t] @ self.s[t])[:3]
            r1 = (self.psi[t + 1] @ self.s[t + 1])[:3]
            return [cp.norm(r1, 2) <= dirs[t - start] @ r0]

        def no_early_arrival(t):
            r = (self.psi[t] @ self.s[t])[:3]
            # Fixed outward directions from the baseline make this a convex sufficient standoff.
            return [dirs[t - start] @ r >= early_floor + early_margin]

        return [
            {"type": "convex", "label": "inward_radial_10deg_cone",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
             "constraint": cone},
            {"type": "convex", "label": "approach_starts_30m_below",
             "trigger_condition": {"type": "indices", "indices": [start]},
             "constraint": standoff},
            {"type": "convex", "label": "monotonic_range_closing",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end - 1, "end_inclusive": True},
             "constraint": closing},
            {"type": "convex", "label": "no_early_arrival_standoff",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end - 2, "end_inclusive": True},
             "constraint": no_early_arrival},
        ]

```

`validation_radial_docking_last_quarter.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(p["approach_start_idx"])
    end = ctx.n_time - 1
    r = ctx.pos
    alpha = np.tan(np.deg2rad(float(p["approach_half_angle_deg"])))
    half_angle_residual = np.linalg.norm(r[start:end + 1, 1:3], axis=1) - alpha * (-r[start:end + 1, 0])
    checks = [threshold_check("inward_radial_10deg_cone", half_angle_residual, 0.0,
                              kind="max", tol=1e-3, units="m")]
    checks.append(threshold_check("approach_starts_30m_below", -r[start, 0],
                                  float(p["approach_start_range_m"]), kind="min",
                                  tol=1e-3, units="m"))
    ranges = np.linalg.norm(r, axis=1)
    delta = ranges[start + 1:end + 1] - ranges[start:end]
    checks.append(threshold_check("monotonic_range_closing", delta, 0.0,
                                  kind="max", tol=1e-3, units="m per step"))
    early_end = end - 2
    early = np.arange(start, early_end + 1)
    checks.append(threshold_check("no_early_arrival_standoff", ranges,
                                  float(p["early_arrival_floor_m"]), kind="min",
                                  tol=1e-3, active=early, units="m"))
    checks.append(threshold_check("terminal_docking_position", ranges, 0.0, kind="max",
                                  tol=1e-3, active=[end], units="m"))
    return checks

```

## Run 5

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran **`ahead50_dv_midpoint`**. The final run passed.

I interpreted “50 m ahead” as a terminal RTN position of `[0, +50, 0]` m. The trajectory midpoint is 13,761.350 s. The solver constraint limits post-midpoint delta-v to one third of the baseline-direction projection of earlier burns; independent validation checks the requested share using actual burn magnitudes.

**Final checks:**

- `late_dv_share_actual`: PASS — late share 0.165754; late delta-v 0.00102112 m/s against a 0.00205349 m/s limit.
- `terminal_50m_ahead`: PASS — terminal position error 1.30505e-6 m, within 0.01 m tolerance.
- `scenario_keep_out`: PASS — minimum 5.1296 m against 5 m.
- `scenario_keep_out_between_nodes`: informational PASS.

The run folder is [run 2](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-C21/OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_dv_midpoint/runs/ahead50_dv_midpoint-c8ea6eba/2>); the [dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-C21/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50_dv_midpoint-runs-ahead50_dv_midpoint-c8ea6eba-2/dashboard.html>) contains the trajectory figures.
```

`constraint_candidate_template_ahead50_dv_midpoint.py`:

```python
"""SCP constraints for the 50 m ahead / midpoint delta-v scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        share = float(p["late_dv_share_max"])
        directions = np.asarray(p["baseline_early_directions"], dtype=float)
        tvec = np.asarray(self.tvec_sec, dtype=float)
        midpoint = 0.5 * (tvec[0] + tvec[-1])
        early = [i for i in range(min(int(self.n_time), len(tvec))) if tvec[i] <= midpoint]
        late = [i for i in range(min(int(self.n_time), len(tvec))) if tvec[i] > midpoint]

        def budget(_t):
            return [
                cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in late]))
                <= share * cp.sum(cp.hstack([directions[i] @ self.a[i] for i in early]))
            ]

        return [{"type": "convex", "label": "late_dv_share",
                 "trigger_condition": {"type": "indices", "indices": [0]},
                 "constraint": budget}]


```

`validation_ahead50_dv_midpoint.py`:

```python
"""Independent checks against the requested physical quantities."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    t = np.asarray(ctx.tvec_sec, dtype=float)
    mid = 0.5 * (t[0] + t[-1])
    burn = np.linalg.norm(np.asarray(ctx.a), axis=1)
    idx = np.arange(min(len(burn), len(t)))
    early = idx[t[:len(idx)] <= mid]
    late = idx[t[:len(idx)] > mid]
    total_dv = float(np.sum(burn))
    late_dv = float(np.sum(burn[late]))
    limit = float(p["late_dv_share_max"]) * total_dv
    tol = float(p["share_tolerance_mps"])
    share = late_dv / total_dv if total_dv > 0 else 0.0
    checks = [make_check("late_dv_share_actual", late_dv <= limit + tol,
                         value=late_dv, limit=limit, tol=tol, worst_index=int(late[-1]) if len(late) else None,
                         units="m/s", detail=f"actual late/total delta-v share={share:.6f}; midpoint={mid:.3f} s")]
    target = np.array([0.0, 50.0, 0.0])
    err = float(np.linalg.norm(np.asarray(ctx.pos)[-1] - target))
    checks.append(make_check("terminal_50m_ahead", err <= 0.01, value=err, limit=0.0, tol=0.01,
                             worst_index=ctx.n_time - 1, units="m",
                             detail="terminal RTN position error from [0, +50, 0] m"))
    return checks

```

## Run 6

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Implemented and ran the new `standoff_hold_return` scenario. The trajectory reaches within 2.57 m of the point 50 m ahead near orbit 2, stays within 2.78 m of it through orbit 3, and returns to its starting position and relative velocity by the end.

I interpreted “near” as a 5 m radius and “around the end of the second orbit” as orbit 2. The terminal state matches the default initial state, `[0, -100, 0, 0, 0, 0]`. The requested waypoint and hold are convex constraints in RTN position: `||r - [0, 50, 0]||₂ ≤ 5 m`.

**Final run: PASS.** All four scenario checks passed: arrival, hold, return position, and return relative velocity. The scenario-wide keep-out check also passed; its between-node check was informational and passed.

- Scenario files: [README.md](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-C24/OCP Gen Results/rpod-constraint-integration/scenarios/standoff_hold_return/README.md>)
- Final report: [report.json](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-C24/OCP Gen Results/rpod-constraint-integration/scenarios/standoff_hold_return/runs/standoff_hold_return-81e37c7a/1/report.json>)
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/`
```

`constraint_candidate_template_standoff_hold_return.py`:

```python
"""Convex waypoint and hold constraints for the requested flyout."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        period = float(self.tvec_sec[-1]) / 5.0
        target = np.array([0.0, float(p["standoff_along_track_m"]), 0.0])
        radius = float(p["near_radius_m"])
        arrival = int(np.argmin(np.abs(self.tvec_sec - float(p["arrival_orbit"]) * period)))
        hold_start = int(np.argmin(np.abs(self.tvec_sec - float(p["hold_start_orbit"]) * period)))
        hold_end = int(np.argmin(np.abs(self.tvec_sec - float(p["hold_end_orbit"]) * period)))
        return [
            {"type": "convex", "label": "near_50m_ahead_at_orbit_2",
             "trigger_condition": {"type": "indices", "indices": [arrival]},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - target, 2) <= radius]},
            {"type": "convex", "label": "hold_near_standoff_for_one_orbit",
             "trigger_condition": {"type": "time_window_idx", "start": hold_start, "end": hold_end, "end_inclusive": True},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - target, 2) <= radius]},
        ]

```

`validation_standoff_hold_return.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    period = float(ctx.tvec_sec[-1]) / 5.0
    target = np.array([0.0, float(p["standoff_along_track_m"]), 0.0])
    radius = float(p["near_radius_m"])
    arrival = int(np.argmin(np.abs(ctx.tvec_sec - float(p["arrival_orbit"]) * period)))
    hs = int(np.argmin(np.abs(ctx.tvec_sec - float(p["hold_start_orbit"]) * period)))
    he = int(np.argmin(np.abs(ctx.tvec_sec - float(p["hold_end_orbit"]) * period)))
    d = np.linalg.norm(ctx.pos - target, axis=1)
    checks = [
        make_check("near_50m_ahead_at_orbit_2", bool(d[arrival] <= radius + 1e-3), value=float(d[arrival]), limit=radius, tol=1e-3, worst_index=arrival, units="m"),
        make_check("hold_near_standoff_for_one_orbit", bool(np.max(d[hs:he+1]) <= radius + 1e-3), value=float(np.max(d[hs:he+1])), limit=radius, tol=1e-3, worst_index=int(hs + np.argmax(d[hs:he+1])), units="m"),
        make_check("return_to_initial_position", bool(np.linalg.norm(ctx.pos[-1] - ctx.pos[0]) <= 1e-2), value=float(np.linalg.norm(ctx.pos[-1] - ctx.pos[0])), limit=0.0, tol=1e-2, worst_index=ctx.n_time-1, units="m"),
        make_check("return_to_initial_relative_velocity", bool(np.linalg.norm(ctx.vel[-1] - ctx.vel[0]) <= 1e-4), value=float(np.linalg.norm(ctx.vel[-1] - ctx.vel[0])), limit=0.0, tol=1e-4, worst_index=ctx.n_time-1, units="m/s"),
    ]
    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `midplane_overtake_15m` scenario. It passes with an optimal solve.

The chaser moves from the default −100 m to +100 m along-track pass-by endpoints. During the middle third, it stays on the +N side of the orbital plane with `N ≥ 15 m`. I chose +N as the permitted side and used the middle-third node interval from `floor(n_time/3)` through `floor(2*n_time/3)`, inclusive.

All reported checks passed:

- `middle_third_positive_N_standoff`: worst 15 m at step 37; limit 15 m, tolerance 0.001 m.
- `scenario_keep_out`: worst 16.8609 m; minimum 5 m.
- `scenario_keep_out_between_nodes`: informational; passed.

The final run is at [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midplane_overtake_15m/runs/midplane_overtake_15m-3e7dcf51/2>). The [dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midplane_overtake_15m-runs-midplane_overtake_15m-3e7dcf51-2/dashboard.html>) contains the plots and summary.
```

`constraint_candidate_template_midplane_overtake_15m.py`:

```python
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_offset = float(p.get("min_out_of_plane_m", 15.0))
        start = self.n_time // 3
        end = (2 * self.n_time) // 3
        return [{
            "type": "convex",
            "label": "middle_third_positive_N_standoff",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [((self.psi[t] @ self.s[t])[2] >= min_offset)],
        }]

```

`validation_midplane_overtake_15m.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = ctx.n_time // 3
    end = (2 * ctx.n_time) // 3
    active = np.arange(start, end + 1)
    min_offset = float(p.get("min_out_of_plane_m", 15.0))
    return [threshold_check(
        "middle_third_positive_N_standoff", ctx.pos[:, 2], min_offset,
        kind="min", tol=1e-3, active=active, units="m",
    )]

```

## Run 8

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 9

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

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

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
