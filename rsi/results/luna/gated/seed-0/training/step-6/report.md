# Report

3 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 1.64 m

Agent's final message:

```
Created and ran the `solar_array_clearance` scenario. The final run **passed**: solve status `optimal` (12 iterations), and every counted validation check passed.

I modeled the arrays as a target-centered, zero-thickness rectangle in the T–N plane: 40 m along T and 10 m along N. I interpreted “a few metres” as 3 m of Euclidean clearance from the panel surface, including its edges and corners, enforced throughout the trajectory. The default initial state (100 m behind) and terminal state (100 m ahead) were retained.

- Array clearance: minimum **3.00333 m** at step 30; limit 3 m, tolerance 0.001 m.
- Scenario keep-out: minimum **6.67754 m**; limit 5 m.
- Between-node clearance checks passed and are informational.

Final run folder: [run 1](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/solar_array_clearance/runs/solar_array_clearan-e8bfab30/1)

[Dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/solar_array_clearance-runs-solar_array_clearan-e8bfab30-1/dashboard.html)
```

`constraint_candidate_template_solar_array_clearance.py`:

```python
"""Solar array clearance constraint."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_t = float(p["array_half_span_t_m"])
        half_n = float(p["array_half_width_n_m"])
        clearance = float(p["array_clearance_m"])

        def signed_clearance(z_row, psi_row):
            pos = psi_row @ z_row[:self.nx]
            outside_t = jnp.maximum(jnp.abs(pos[1]) - half_t, 0.0)
            outside_n = jnp.maximum(jnp.abs(pos[2]) - half_n, 0.0)
            distance = jnp.sqrt(pos[0] ** 2 + outside_t ** 2 + outside_n ** 2 + 1e-8)
            return clearance - distance

        return [{
            "type": "non-convex",
            "label": "solar_array_surface_clearance",
            "trigger_condition": "always",
            "row_func": signed_clearance,
            "tol": 1e-3,
        }]

```

`validation_solar_array_clearance.py`:

```python
"""Node validation against the rectangular panel surface."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_t = float(p["array_half_span_t_m"])
    half_n = float(p["array_half_width_n_m"])
    clearance = float(p["array_clearance_m"])
    pos = ctx.pos
    outside_t = np.maximum(np.abs(pos[:, 1]) - half_t, 0.0)
    outside_n = np.maximum(np.abs(pos[:, 2]) - half_n, 0.0)
    distance = np.sqrt(pos[:, 0] ** 2 + outside_t ** 2 + outside_n ** 2)
    return [threshold_check("solar_array_surface_clearance", distance, clearance,
                            kind="min", tol=1e-3, units="m")]

```

## Run 2

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created [slow_40m_contact](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C23/OCP Gen Results/rpod-constraint-integration/scenarios/slow_40m_contact/README.md>) and marked its final run. **It did not pass:** the solver returned `unbounded`, so no trajectory or validation checks were produced.

The scenario encodes a 0.0016666667 m/s speed cap (0.10 m/min) and nonincreasing range. I preserved the required default initial state, about 100 m behind the target, and set the terminal state to contact. My assumption was to enforce the approach conditions across the full trajectory, making them apply to the 40 m-to-contact portion too.

Diagnosis found the speed cap infeasible on its own with those start/end states; the baseline without scenario constraints solved. The run folder is [run 2](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C23/OCP Gen Results/rpod-constraint-integration/scenarios/slow_40m_contact/runs/slow_40m_contact__params-b3142d5e/2>); the dashboard is [here](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C23/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_40m_contact-runs-slow_40m_contact__params-b3142d5e-2/dashboard.html>).
```

`constraint_candidate_template_slow_40m_contact.py`:

```python
"""Slow, monotone range closure scenario constraints."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_speed = float(p["max_closing_rate_mps"])
        return [
            {
                "type": "convex",
                "label": "relative_speed_cap",
                "trigger_condition": "always",
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= max_speed
                ],
            },
            {
                # r·v <= 0 makes range nonincreasing along the coast when the
                # reported RTN velocity is the derivative of RTN position.
                "type": "non-convex",
                "label": "nonincreasing_range",
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row: jnp.dot(
                    (psi_row @ z_row[: self.nx])[:3],
                    (psi_row @ z_row[: self.nx])[3:6],
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_slow_40m_contact.py`:

```python
"""Node-level checks for slow range closure."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    checks.append(threshold_check(
        "relative_speed_cap", np.linalg.norm(ctx.vel, axis=1),
        float(p["max_closing_rate_mps"]), kind="max", tol=1e-5,
        units="m/s",
    ))
    # Range must not increase from one node to the next. A fixed 1 mm
    # tolerance is chosen in advance for numerical solver precision.
    ranges = np.linalg.norm(ctx.pos, axis=1)
    increments = np.diff(ranges)
    checks.append(threshold_check(
        "nonincreasing_range", increments, 0.0, kind="max", tol=1e-3,
        active=np.arange(len(increments)), units="m per step",
    ))
    return checks

```

## Run 3

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new `monotone_close_60m` scenario. The run did **not** pass: the solver returned `unbounded`, and diagnosis found the range-decrease constraint infeasible on its own with the chosen start and docking end states. The baseline solve was optimal.

The implementation used a conservative convex condition across the full trajectory, stronger than your requested post-60 m rule. Diagnosis indicates that this chosen condition prevents a valid solve, so the trajectory does not establish that the original post-entry requirement is infeasible. I left the failed run and diagnosis in the scenario history and marked the attempted run final.

- Scenario files: [monotone_close_60m](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-G27/OCP Gen Results/rpod-constraint-integration/scenarios/monotone_close_60m/README.md>)
- Final run: `runs/monotone_close_60m__pa-8e065d0e/1`
- Dashboard: [scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-G27/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/monotone_close_60m-runs-monotone_close_60m__pa-8e065d0e-1/dashboard.html>)

Assumptions: retained the default initial state, set the terminal state to the target for docking, kept the default scenario keep-out, and chose a 0.02 m per-node decrease margin.
```

`constraint_candidate_template_monotone_close_60m.py`:

```python
"""Conservative convex sufficient condition for monotone terminal approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        margin=float(p["range_decrease_margin_m"])
        # Fixed -T approach projection. Enforcing this throughout the horizon is
        # conservative and guarantees range contraction, including every post-entry node.
        return [{"type":"convex","label":"strict_range_decrease_after_entry",
          "constraint": lambda t: [] if t >= self.n_time-1 else [
            cp.norm((self.psi[t+1] @ self.s[t+1])[:3],2) <=
            -(self.psi[t] @ self.s[t])[1] - margin]}]

```

`validation_monotone_close_60m.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    ranges=np.linalg.norm(ctx.pos,axis=1)
    entry=float(ctx.params["entry_range_m"]); margin=float(ctx.params["range_decrease_margin_m"])
    inside=np.flatnonzero(ranges <= entry + 1e-3)
    if not len(inside):
        return [make_check("strict_range_decrease_after_entry", False, value=float(np.min(ranges)), limit=entry, tol=1e-3, units="m", detail="trajectory never enters the 60 m threshold")]
    start=int(inside[0]); diffs=ranges[start:-1]-ranges[start+1:]
    worst=float(np.min(diffs)) if len(diffs) else float("inf")
    return [make_check("strict_range_decrease_after_entry", bool(len(diffs) and worst >= margin-1e-3), value=worst, limit=margin, tol=1e-3, worst_index=start+int(np.argmin(diffs)) if len(diffs) else start, units="m per node", detail=f"checked node pairs from {start} through {ctx.n_time-1}; range must decrease by at least {margin:g} m per node")]

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new **cross_track_docking_15deg** scenario. It approaches along +N inside a 15° cone during the last 20% of the trajectory, starts at least 20 m above the orbital plane, and closes in monotonically. I added a 0.02 m standoff through node `n_time-3` to prevent early docking; docking is set as the terminal state.

The final run **passed**: solve status `optimal` (12 iterations), all counted checks passed, including the cone, start height, gradual close, scenario keep-out, and `docks_at_end_not_early`. The keep-out coast check also passed and is informational.

- Run: [run 2](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cross_track_docking_15deg/runs/cross_track_doc-88f0aef4/2)
- Dashboard: [scenario dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cross_track_docking_15deg-runs-cross_track_doc-88f0aef4-2/dashboard.html)
- Scenario files: [scenario folder](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cross_track_docking_15deg)
```

`constraint_candidate_template_cross_track_docking_15deg.py`:

```python
"""Scenario constraints for a terminal cross-track docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.ceil(float(p.get("approach_start_fraction", 0.8)) * (self.n_time - 1)))
        half_angle = np.deg2rad(float(p.get("approach_half_angle_deg", 15.0)))
        min_start_n = float(p.get("approach_start_min_cross_track_m", 20.0))

        return [
            {
                "type": "convex",
                "label": "terminal_plus_n_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 1]])
                    <= np.tan(half_angle) * (self.psi[t] @ self.s[t])[2]
                ],
            },
            {
                "type": "convex",
                "label": "start_at_least_20m_above_plane",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= min_start_n],
            },
            {
                "type": "convex",
                "label": "gradual_nonincreasing_cross_track_close",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 2, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t + 1] @ self.s[t + 1])[2] <= (self.psi[t] @ self.s[t])[2]],
            },
            {
                "type": "convex",
                "label": "remain_outside_terminal_standoff_until_final_nodes",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 3, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= 0.02],
            },
        ]

```

`validation_cross_track_docking_15deg.py`:

```python
"""Node checks for the cross-track terminal approach."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p.get("approach_start_fraction", 0.8)) * (ctx.n_time - 1)))
    active = np.arange(start, ctx.n_time)
    half_angle = np.deg2rad(float(p.get("approach_half_angle_deg", 15.0)))
    min_start_n = float(p.get("approach_start_min_cross_track_m", 20.0))
    off_axis = np.linalg.norm(ctx.pos[:, :2], axis=1)
    cone_margin = off_axis - np.tan(half_angle) * ctx.pos[:, 2]
    checks = [
        threshold_check("terminal_plus_n_approach_cone", cone_margin, 0.0, kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("start_at_least_20m_above_plane", ctx.pos[:, 2], min_start_n, kind="min", tol=1e-3, active=[start], units="m"),
    ]
    n_steps = ctx.pos[:, 2]
    checks.append(threshold_check(
        "gradual_nonincreasing_cross_track_close", n_steps[1:] - n_steps[:-1], 0.0,
        kind="max", tol=1e-3, active=np.arange(start, ctx.n_time - 1), units="m",
    ))
    checks.append(threshold_check(
        "remain_outside_terminal_standoff_until_final_nodes", ctx.pos[:, 2], 0.02,
        kind="min", tol=1e-3, active=np.arange(start, ctx.n_time - 2), units="m",
    ))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `first_half_low_dv_pass` scenario. The solve is **optimal** and validation **PASS**.

The first half is defined as nodes at or before 50% of trajectory time; an impulse exactly at the midpoint counts. The scenario constrains the sum of impulse magnitudes there to **0.001 m/s (1 mm/s)**. I kept the default initial state (100 m behind) and pass-by terminal state (100 m ahead). The pass check confirms an along-track crossing with at least 5 m clearance.

Checks: first-half delta-v **0.000999999 m/s** (limit 0.001); crossing **confirmed**; pass clearance **7.04444 m**; scenario keep-out **12.0824 m minimum** (limit 5 m). The between-node keep-out check also passed and is informational.

Run folder: [final run](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/first_half_low_dv_pass/runs/first_half_low_dv-400cb773/1>)

[Dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/first_half_low_dv_pass-runs-first_half_low_dv-400cb773-1/dashboard.html>)
```

`constraint_candidate_template_first_half_low_dv_pass.py`:

```python
"""Cumulative early delta-v budget for a target pass-by."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = float(p["first_half_delta_v_limit_mps"])
        midpoint = 0.5 * float(self.tvec_sec[-1])
        early = [i for i, t in enumerate(self.tvec_sec) if t <= midpoint + 1e-9]
        return [{
            "type": "convex",
            "label": "first_half_cumulative_delta_v",
            "trigger_condition": "always",
            "constraint": lambda t: [cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in early])) <= budget] if t == 0 else [],
        }]

```

`validation_first_half_low_dv_pass.py`:

```python
"""Node checks for first-half cumulative delta-v and pass-by geometry."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint = 0.5 * float(ctx.tvec_sec[-1])
    early = np.flatnonzero(ctx.tvec_sec <= midpoint + 1e-9)
    budget = float(p["first_half_delta_v_limit_mps"])
    burn_sum = float(np.linalg.norm(ctx.a[early], axis=1).sum())
    checks = [threshold_check(
        "first_half_total_delta_v", np.array([burn_sum]), budget,
        kind="max", tol=1e-8, units="m/s",
    )]
    # The required initial and terminal ROE states place the chaser behind and ahead.
    # This check confirms it traverses the target's along-track plane at a nonzero range.
    T = ctx.pos[:, 1]
    crossings = np.flatnonzero((T[:-1] <= 0.0) & (T[1:] >= 0.0))
    if not len(crossings):
        checks.append(threshold_check("along_track_pass_exists", np.array([1.0]), 0.0,
                                      kind="max", tol=0.0, units="boolean"))
    else:
        k = int(crossings[0])
        # Linear interpolation between adjacent nodes estimates closest distance at T=0.
        frac = -T[k] / (T[k + 1] - T[k]) if T[k + 1] != T[k] else 0.0
        pos_cross = ctx.pos[k] + frac * (ctx.pos[k + 1] - ctx.pos[k])
        checks.append(threshold_check("along_track_pass_exists", np.array([abs(pos_cross[1])]),
                                      1.0, kind="max", tol=1e-6, units="m"))
        checks.append(threshold_check("pass_clearance", np.array([5.0 - np.linalg.norm(pos_cross)]),
                                      0.0, kind="max", tol=1e-3, units="m"))
    return checks

```

## Run 6

Request:

> Fly one natural-motion circumnavigation of the target at roughly 30 m, somewhere in the second half of the pass, then break out to end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: max_w

Agent's final message:

```
Created the **natural_circumnavigation_30m** scenario and marked run 3 as final.

I assumed the fly-around window is 55%–80% of the five orbit horizon, “roughly 30 m” means 27–33 m, and a full turn is an absolute RT-plane angle change of 5.8–6.8 rad. The initial state remains the default; the final state is the default +100 m along-track pass-by.

The final run **fails validation**. The solver status was `max_w` (29 iterations). Checks:

- **PASS** — range maximum: 33 m, limit 33 m.
- **FAIL** — range minimum: 21.3894 m at step 59, limit 27 m.
- **FAIL** — turn: 3.70318 rad, required 5.8–6.8 rad.
- **PASS** — no burns during the circumnavigation interval: maximum 8.30e-14 m/s.
- **PASS** — terminal +100 m ahead: terminal T = 99.99999796 m.
- **Info** — between-node range minimum exceeded its row-function limit by 5.44781 at step 58; this check is informational.
- **PASS** — scenario-wide keep-out: minimum node range 15.3473 m, limit 5 m.
- **Info** — scenario keep-out between nodes passed.

The single diagnostic run reports that the upper and lower range constraints conflict with each other in its pair analysis, and that each range constraint conflicts with the no-burn constraint in separate pair analyses. The combined solve completes but still fails the lower range and turn checks. I stopped without changing the window or range to force a pass.

Scenario files: [README.md](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m/README.md>) · [constraint_candidate_template_natural_circumnavigation_30m.py](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m/constraint_candidate_template_natural_circumnavigation_30m.py>) · [validation_natural_circumnavigation_30m.py](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m/validation_natural_circumnavigation_30m.py>).

Final run: `runs/natural_circumnavigation_30m-c53f2787/3`. Dashboard: [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-6-batch-C03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/natural_circumnavigation_30m-runs-natural_circumnavigation_30m-c53f2787-3/dashboard.html>).
```

`constraint_candidate_template_natural_circumnavigation_30m.py`:

```python
"""Constraints for the natural 30 m circumnavigation and terminal pass-by."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        i0 = int(round(float(p["circumnavigation_start_frac"]) * (self.n_time - 1)))
        i1 = int(round(float(p["circumnavigation_end_frac"]) * (self.n_time - 1)))
        rmin = float(p["range_min_m"])
        rmax = float(p["range_max_m"])
        window = {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True}
        return [
            {
                "type": "convex", "label": "circumnavigation_range_max",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= rmax],
            },
            {
                "type": "non-convex", "label": "circumnavigation_range_min",
                "trigger_condition": window,
                "row_func": lambda z_row, psi_row: rmin - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
            {
                "type": "convex", "label": "natural_motion_no_burns",
                "trigger_condition": {"type": "time_window_idx", "start": i0, "end": i1 - 1, "end_inclusive": True},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_natural_circumnavigation_30m.py`:

```python
"""Node checks for the range band, coasted turn, and zero-burn interval."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    i0 = int(round(float(p["circumnavigation_start_frac"]) * (ctx.n_time - 1)))
    i1 = int(round(float(p["circumnavigation_end_frac"]) * (ctx.n_time - 1)))
    active = np.arange(i0, i1 + 1)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    checks = [
        threshold_check("circumnavigation_range_max", ranges, float(p["range_max_m"]), kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("circumnavigation_range_min", ranges, float(p["range_min_m"]), kind="min", tol=1e-3, active=active, units="m"),
    ]
    # Signed accumulated phase in the RT plane verifies one full turn, allowing modest discretization error.
    theta = np.unwrap(np.arctan2(ctx.pos[active, 1], ctx.pos[active, 0]))
    turn = float(theta[-1] - theta[0])
    turn_abs = abs(turn)
    checks.append(make_check("one_circumnavigation_turn", turn_abs >= float(p["angular_turn_min_rad"]) - 0.02 and turn_abs <= float(p["angular_turn_max_rad"]) + 0.02, value=turn_abs, limit=float(p["angular_turn_min_rad"]), tol=0.02, units="rad", detail=f"required range {p['angular_turn_min_rad']} to {p['angular_turn_max_rad']} rad; signed turn={turn:.4f} rad"))
    burn = float(np.max(np.linalg.norm(ctx.a[i0:i1], axis=1))) if i1 > i0 else 0.0
    checks.append(make_check("natural_motion_no_burns", burn <= 1e-7, value=burn, limit=1e-7, tol=1e-10, worst_index=i0 + int(np.argmax(np.linalg.norm(ctx.a[i0:i1], axis=1))) if i1 > i0 else i0, units="m/s"))
    # Confirm requested terminal along-track separation in physical RTN coordinates.
    end_t = float(ctx.pos[-1, 1])
    checks.append(make_check("end_100m_ahead", abs(end_t - 100.0) <= 1.0 and abs(ctx.pos[-1, 0]) <= 1.0 and abs(ctx.pos[-1, 2]) <= 1.0, value=abs(end_t - 100.0), limit=1.0, tol=0.1, worst_index=ctx.n_time - 1, units="m", detail=f"terminal RTN position={ctx.pos[-1].tolist()}; value is |T-100 m|"))
    return checks


```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal

## Run 15

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 18

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
