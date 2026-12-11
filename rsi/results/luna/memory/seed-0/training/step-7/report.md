# Report

4 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I can’t proceed with the scenario run because the required skill is at `.claude/skills/rpod-constraint-integration/SKILL.md`, and the active filesystem policy explicitly denies reading `.claude`. The repository README confirms the scenario workflow depends on that skill and its runner. I made no changes and did not run a solve.
```

## Run 2

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 4.03 mm/s

Agent's final message:

```
Created the docking scenario [dock_20m_speed_cap](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G11/OCP Gen Results/rpod-constraint-integration/scenarios/dock_20m_speed_cap/README.md>) and marked its run final.

The constraint is `min(20.02 m − ||r_RTN||, ||v_RTN|| − 0.0025 m/s) ≤ 0`, which applies the 15 cm/min cap whenever range is within 20 m, with a 0.02 m buffer. I kept the default initial state and set the terminal state to the target to represent docking.

**Final run: FAIL.** The solver reported `stopped_unbounded` after 7 iterations. The speed check failed: worst speed was 0.00652756 m/s at step 56, versus the 0.0025 m/s limit, across 19 nodes within 20 m. The between-node speed check also failed (informational). `scenario_keep_out`, `scenario_keep_out_between_nodes`, and `docks_at_end_not_early` passed.

The diagnostic found the same speed-check failure both with all constraints and with only the speed constraint; the baseline also failed that check. This points to the soft non-convex constraint not being fully satisfied, rather than a conflict with the scenario-wide keep-out. Per the skill’s workflow, I stopped after diagnosis rather than changing the constraint or sweeping parameters.

Run folder: [final run](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G11/OCP Gen Results/rpod-constraint-integration/scenarios/dock_20m_speed_cap/runs/dock_20m_speed_cap__params-0eb4c97f33/1/>). Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G11/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_20m_speed_cap-runs-dock_20m_speed_cap__params-0eb4c97f33-1/dashboard.html>).
```

`constraint_candidate_template_dock_20m_speed_cap.py`:

```python
"""Constraint: enforce the terminal approach speed when range is within 20 m."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_limit = float(p["range_threshold_m"])
        speed_limit = float(p["relative_speed_limit_mps"])
        buffer = float(p["activation_buffer_m"])
        # Feasible when range is outside the buffered threshold, or speed is capped.
        # Negative outside branch preserves the implication's correct orientation.
        def residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            range_m = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            speed_mps = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            return jnp.minimum(range_limit + buffer - range_m, speed_mps - speed_limit)

        return [{
            "type": "non-convex",
            "label": "speed_cap_inside_20m",
            "trigger_condition": "always",
            "row_func": residual,
            "tol": 1e-5,
        }]

```

`validation_dock_20m_speed_cap.py`:

```python
"""Node validation for the range-triggered docking speed limit."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    range_limit = float(p["range_threshold_m"])
    speed_limit = float(p["relative_speed_limit_mps"])
    active = np.linalg.norm(ctx.pos, axis=1) <= range_limit + 1e-9
    speeds = np.linalg.norm(ctx.vel, axis=1)
    if not np.any(active):
        return [make_check("speed_cap_within_20m", False, value=None, limit=speed_limit,
                           tol=1e-5, units="m/s", detail="No trajectory node entered the 20 m region")]
    indices = np.flatnonzero(active)
    worst_local = int(np.argmax(speeds[active]))
    worst = float(speeds[active][worst_local])
    return [make_check("speed_cap_within_20m", worst <= speed_limit + 1e-5,
                       value=worst, limit=speed_limit, tol=1e-5,
                       worst_index=int(indices[worst_local]), units="m/s",
                       detail=f"checked {len(indices)} nodes with range <= {range_limit:g} m")]

```

## Run 3

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **FAIL**
Solver status: max_w

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the scenario at [dock_min31m_burn_spacing](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min31m_burn_spacing/README.md>). It uses the default initial state and a zero terminal ROE state for docking. Burns are restricted to time-grid opportunities at least 1860 seconds apart.

**The final run failed validation.** It solved with status `max_w`. The minimum inter-burn interval, spaced-opportunity, terminal docking, and scenario keep-out checks passed. The 2 m pre-approach clearance and `docks_at_end_not_early` checks failed; the chaser was already docked from step 66. The skill’s diagnosis found that clearance also fails when enforced by itself, suggesting the non-convex keep-out is not being satisfied. I stopped after the prescribed diagnosis without further tuning.

The final run is marked at [final-spacing-docking-adjusted](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min31m_burn_spacing/runs/dock_min31m_burn_spacing__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__min_burn_spacing_sec-1860/final-spacing-docking-adjusted/report.json>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_min31m_burn_spacing-runs-dock_min31m_burn_spacing__default_fin-d8e094910d/dashboard.html>).

Assumption: the 31-minute limit applies between consecutive impulsive burns. I enforced it by limiting possible burn times to spaced grid nodes. The 2 m clearance before final approach was added to avoid early docking after the initial run revealed it, but the solver did not satisfy it.
```

`constraint_candidate_template_dock_min31m_burn_spacing.py`:

```python
"""Docking scenario with a minimum interval between impulsive burns."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def burn_opportunity_indices(tvec_sec, min_spacing_sec):
    """Greedily select the earliest grid nodes separated by at least the requested interval."""
    t = np.asarray(tvec_sec, dtype=float)
    selected = []
    next_allowed_time = -np.inf
    for i, ti in enumerate(t):
        if ti + 1e-9 >= next_allowed_time:
            selected.append(i)
            next_allowed_time = ti + min_spacing_sec
    return selected


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        spacing = float(p.get("min_burn_spacing_sec", 1860.0))
        allowed = set(burn_opportunity_indices(self.tvec_sec, spacing)) - {self.n_time - 3}
        return [{
            "type": "convex",
            "label": "burns_at_least_31_minutes_apart",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [cp.norm(self.a[t], 2) <= 0.0],
        }, {
            "type": "non-convex",
            "label": "stay_clear_until_final_approach",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 2.0 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-4,
        }]

```

`validation_dock_min31m_burn_spacing.py`:

```python
"""Validation for docking and the minimum inter-burn interval."""
import numpy as np
from validation_tools import make_check


def burn_opportunity_indices(tvec_sec, min_spacing_sec):
    selected = []
    next_allowed_time = -np.inf
    for i, ti in enumerate(np.asarray(tvec_sec, dtype=float)):
        if ti + 1e-9 >= next_allowed_time:
            selected.append(i)
            next_allowed_time = ti + min_spacing_sec
    return selected


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    spacing = float(p.get("min_burn_spacing_sec", 1860.0))
    burn_tol = 1e-7  # m/s; fixed before solving to distinguish numerical zero from a burn.
    burn_nodes = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_tol)
    intervals = np.diff(ctx.tvec_sec[burn_nodes]) if len(burn_nodes) > 1 else np.array([], dtype=float)
    min_interval = float(np.min(intervals)) if intervals.size else None
    checks.append(make_check(
        "minimum_inter_burn_interval",
        intervals.size == 0 or bool(np.all(intervals >= spacing - 1e-6)),
        value=min_interval, limit=spacing, tol=1e-6, units="s",
        detail=f"burns are impulses with magnitude above {burn_tol:g} m/s; burn nodes: {burn_nodes.tolist()}",
    ))
    pre_approach_range = np.linalg.norm(ctx.pos[:ctx.n_time - 2], axis=1)
    k_clear = int(np.argmin(pre_approach_range))
    checks.append(make_check(
        "stay_clear_until_final_approach",
        bool(pre_approach_range[k_clear] >= 2.0 - 1e-3),
        value=float(pre_approach_range[k_clear]), limit=2.0, tol=1e-3,
        worst_index=k_clear, units="m",
        detail="minimum target range through node n_time-3; the final approach occupies the last two nodes",
    ))
    opportunities = set(burn_opportunity_indices(ctx.tvec_sec, spacing))
    forbidden_burns = [int(k) for k in burn_nodes if int(k) not in opportunities]
    checks.append(make_check(
        "burns_only_at_spaced_opportunities", not forbidden_burns,
        value=len(forbidden_burns), limit=0, units="burns",
        detail=f"allowed time-grid nodes: {sorted(opportunities)}; forbidden burn nodes: {forbidden_burns}",
    ))
    terminal_range = float(np.linalg.norm(ctx.pos[-1]))
    terminal_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "docks_with_target_at_end", terminal_range <= 1e-2 and terminal_speed <= 1e-4,
        value=terminal_range, limit=1e-2, tol=1e-6, worst_index=ctx.n_time - 1, units="m",
        detail=f"terminal relative position={terminal_range:.6g} m; relative speed={terminal_speed:.6g} m/s (speed limit 1e-4 m/s)",
    ))
    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 1.94 m

Agent's final message:

```
Created the new `dock_from_behind_15m` scenario. It represents “from behind” as \(T \le 0\), with combined radial and cross-track offset \(\sqrt{R^2+N^2}\le1\) m whenever range is at most 15 m. I kept the default initial state and set the terminal state to the target. The SCP constraint uses a 1 cm activation buffer and a 1 cm inward margin; validation checks the requested 15 m and 1 m limits with 1 mm tolerance.

The final run is **FAIL**: SCP stopped as `stopped_unbounded` after 1 iteration. The radial/cross-track corridor check failed at **2.9379 m** (limit 1 m); the behind-side check passed at **−2.79×10⁻⁶ m**. Informational coast checks: corridor failed at 1.9912; behind passed at −2.79×10⁻⁶; scenario keep-out passed at −10.0344. Counted runtime checks: scenario keep-out passed (15.0865 m against 5 m), and `docks_at_end_not_early` passed (0 early-docked nodes).

The prescribed diagnosis found that the unconstrained baseline also fails the corridor and behind-side checks. The corridor alone and both constraints together stop as `stopped_unbounded`; the behind-side constraint alone stops after 11 iterations. The diagnosis points to non-convex solver behavior and a remaining corridor violation; it does not establish feasibility. I stopped without further tuning.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G24/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind_15m/README.md). Final run folder: [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G24/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind_15m/runs/dock_from_behind_15m__params-39865c9adc/1). Dashboard: [final run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G24/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind_15m-runs-dock_from_behind_15m__params-39865c9adc-1/dashboard.html).
```

`constraint_candidate_template_dock_from_behind_15m.py`:

```python
"""Range-triggered RTN docking corridor constraints."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["approach_radius_m"])
        activation_radius = radius + float(p["activation_buffer_m"])
        offset_limit = float(p["radial_cross_track_limit_m"])
        enforced_offset_limit = offset_limit - float(p["corridor_margin_m"])

        def active_residual(component, z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            distance = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            return jnp.minimum(activation_radius - distance, component(rtn))

        components = [
            ("radial_cross_track_corridor",
             lambda rtn: jnp.sqrt(jnp.sum(rtn[jnp.array([0, 2])] ** 2) + 1e-8) - enforced_offset_limit),
            ("behind_along_track", lambda rtn: rtn[1]),
        ]
        return [
            {
                "type": "non-convex",
                "label": label,
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row, component=component: active_residual(
                    component, z_row, psi_row
                ),
                "tol": float(p["constraint_tol_m"]),
            }
            for label, component in components
        ]

```

`validation_dock_from_behind_15m.py`:

```python
"""Node-level validation of the requested 15 m docking corridor."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["approach_radius_m"])
    offset_limit = float(p["radial_cross_track_limit_m"])
    tol = float(p["constraint_tol_m"])
    active = np.linalg.norm(ctx.pos, axis=1) <= radius + tol
    checks = []
    axis_distance = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    checks.append(threshold_check("radial_cross_track_distance_within_15m", axis_distance,
                                  offset_limit, kind="max", tol=tol,
                                  active=active, units="m"))
    if np.any(active):
        values = ctx.pos[active, 1]
        worst = int(np.argmax(values))
        checks.append(make_check("approach_from_behind_within_15m",
                                 bool(np.max(values) <= tol),
                                 value=float(np.max(values)), limit=0.0, tol=tol,
                                 worst_index=int(np.flatnonzero(active)[worst]), units="m",
                                 detail="Along-track T must be nonpositive (behind or at target)."))
    else:
        checks.append(make_check("approach_from_behind_within_15m", False,
                                 detail="No trajectory node entered the 15 m approach region."))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new **tilted_ellipsoid_passby** scenario. Its keep-out is active throughout the trajectory, with the 40 m axis tilted 30° from along-track toward radial. The standard pass-by states were retained because no alternate start or end state was specified.

The scenario’s final run **passed**: solver status `optimal` (17 iterations), and the counted ellipsoid and scenario-wide keep-out checks passed. The informational between-node ellipsoid check reported a small residual of `0.000537634`, within its `0.001` tolerance.

- Scenario files: [scenario README](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/tilted_ellipsoid_passby/README.md>)
- Final run report: [report.json](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/tilted_ellipsoid_passby/runs/tilted_ellipsoid_passby__params-75389eed56/1/report.json>)
- Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tilted_ellipsoid_passby-runs-tilted_ellipsoid_passby__params-75389eed56-1/dashboard.html>)
```

`constraint_candidate_template_tilted_ellipsoid_passby.py`:

```python
"""Ellipsoidal target keep-out for a pass-by."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        a, b, c = (float(p[k]) for k in ("ellipsoid_long_axis_m", "ellipsoid_minor_axis_m", "ellipsoid_cross_axis_m"))
        theta = jnp.deg2rad(float(p["ellipsoid_tilt_deg"]))
        margin = float(p["ellipsoid_squared_radius_margin"])

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r, t, n = rtn[:3]
            along = jnp.sin(theta) * r + jnp.cos(theta) * t
            in_plane = jnp.cos(theta) * r - jnp.sin(theta) * t
            q = (along / a) ** 2 + (in_plane / b) ** 2 + (n / c) ** 2
            return 1.0 + margin - q

        return [{"type": "non-convex", "label": "tilted_ellipsoid_keep_out", "trigger_condition": "always",
                 "row_func": row_func, "tol": 1e-3}]

```

`validation_tilted_ellipsoid_passby.py`:

```python
"""Node validation of the ellipsoidal keep-out boundary."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    angle = np.deg2rad(float(p["ellipsoid_tilt_deg"]))
    r, t, n = ctx.pos.T
    along = np.sin(angle) * r + np.cos(angle) * t
    in_plane = np.cos(angle) * r - np.sin(angle) * t
    q = (along / float(p["ellipsoid_long_axis_m"])) ** 2
    q += (in_plane / float(p["ellipsoid_minor_axis_m"])) ** 2
    q += (n / float(p["ellipsoid_cross_axis_m"])) ** 2
    return [threshold_check("outside_tilted_ellipsoid", q, 1.0, kind="min", tol=1e-3,
                            units="normalized squared radius")]

```

## Run 6

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```
Created and ran `monotone_dock_50m`. The final run **passes validation** with solver status `max_w` after 29 iterations.

The convex condition `||rₖ₊₁|| ≤ [0,−1,0] · rₖ` is enforced at every interval. This is a sufficient, stronger condition than the requested rule: range is nonincreasing throughout the trajectory, using the default −T starting direction. The default initial state is unchanged; the terminal state is set to zero for docking.

Final checks:

- `range_nonincreasing_after_50m`: PASS; first entry at node 7, worst range increase −3.70218e−08 m per step; terminal range 2.11242e−06 m.
- `scenario_keep_out`: PASS; minimum 5.61782 m against the 5 m limit.
- `docks_at_end_not_early`: PASS; 0 early-docked nodes.
- `scenario_keep_out_between_nodes`: informational; reported satisfied.

The first run’s setup error is retained in run history; the corrected second run is marked final.

- [Scenario files](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G02/OCP Gen Results/rpod-constraint-integration/scenarios/monotone_dock_50m/README.md>)
- [Final run report](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G02/OCP Gen Results/rpod-constraint-integration/scenarios/monotone_dock_50m/runs/monotone_dock_50m__params-aeb6c7f2f7/2/report.json>)
- [Dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G02/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/monotone_dock_50m-runs-monotone_dock_50m__params-aeb6c7f2f7-2/dashboard.html>)
```

`constraint_candidate_template_monotone_dock_50m.py`:

```python
"""Convex sufficient condition for monotone range during a target approach."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # The initial position is on -T. A fixed unit direction avoids a
        # non-DCP comparison between two norms and conservatively bounds range.
        approach_direction = np.array([0.0, -1.0, 0.0])

        def nonincreasing_range(t):
            r_now = (self.psi[t] @ self.s[t])[:3]
            r_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
            return [cp.norm(r_next, 2) <= approach_direction @ r_now]

        return [{
            "type": "convex",
            "label": "monotone_range_approach",
            # Each callback references t and t+1, so only interval-start nodes apply.
            "trigger_condition": {
                "type": "time_window_idx", "start": 0,
                "end": self.n_time - 2, "end_inclusive": True,
            },
            "constraint": nonincreasing_range,
        }]

```

`validation_monotone_dock_50m.py`:

```python
"""Validate actual consecutive range after the first 50 m entry."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    threshold = float(ctx.params["activation_range_m"])
    tol = 1e-3
    ranges = np.linalg.norm(ctx.pos, axis=1)
    entries = np.flatnonzero(ranges <= threshold + tol)
    if entries.size == 0:
        return [make_check(
            "range_nonincreasing_after_50m", False,
            value=float(np.min(ranges)), limit=threshold, tol=tol,
            worst_index=int(np.argmin(ranges)), units="m",
            detail="trajectory never reaches the 50 m activation range",
        )]

    first = int(entries[0])
    diffs = np.diff(ranges[first:])
    if diffs.size == 0:
        worst_delta, worst_index = 0.0, first
    else:
        local = int(np.argmax(diffs))
        worst_delta, worst_index = float(diffs[local]), first + local
    contact = ranges[-1] <= 1e-2
    return [make_check(
        "range_nonincreasing_after_50m",
        bool(np.all(diffs <= tol) and contact),
        value=worst_delta, limit=0.0, tol=tol,
        worst_index=worst_index, units="m per step",
        detail=f"first entry at node {first}; terminal range {ranges[-1]:.6g} m (contact <= 0.01 m)",
    )]

```

## Run 7

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

Agent's final message:

```
Created the `create-new` scenario [dock_from_behind](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G38/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/README.md>) and marked its run final.

The constraint uses RTN position \([R,T,N]\): within 10 m, \(|R|,|N|\le0.5\) m and \(T\le0\), interpreting “behind” as \(-T\). I used a 0.01 m outward activation buffer to cover the inclusive range boundary. The initial state remains the default \([0,-100,0,0,0,0]\); the terminal state is zero for docking.

**Final run:** validation **PASS**; solver status `stopped_unbounded` after 11 iterations. Checks:

- `near_range_behind_axis_offsets`: PASS; worst 0 m at step 58; 17 nodes checked.
- `near_range_behind_axis_offsets_between_nodes`: informational; reported 0.00484627, above its 0.001 tolerance. Between-node checks do not count toward PASS under the scenario workflow.
- `scenario_keep_out_between_nodes`: informational PASS; −4.52282.
- `scenario_keep_out`: PASS; worst range 9.52541 m against 5 m at step 59.
- `docks_at_end_not_early`: PASS; 0 early-docking nodes.

Run report: [report.json](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G38/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-edd0c359c6/1/report.json>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-7-batch-G38/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-edd0c359c6-1/dashboard.html>).
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Constraints for docking from behind in the target-centered RTN frame."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["near_radius_m"])
        activation_buffer = float(p["activation_buffer_m"])
        offset_limit = float(p["radial_cross_track_limit_m"])

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]  # [R, T, N]; behind is -T.
            rho = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            offsets_and_direction = jnp.maximum(
                jnp.maximum(jnp.abs(pos[0]) - offset_limit,
                            jnp.abs(pos[2]) - offset_limit),
                pos[1],  # T <= 0 until contact: approach from behind.
            )
            # min(...) <= 0 implements the range implication. The outward buffer
            # protects the inclusive 10 m boundary from the disjunction's equality case.
            return jnp.minimum(radius + activation_buffer - rho,
                               offsets_and_direction)

        return [{
            "type": "non-convex",
            "label": "near_range_behind_axis_offsets",
            "trigger_condition": "always",
            "row_func": row_func,
            "tol": 1e-3,
        }]

```

`validation_dock_from_behind.py`:

```python
"""Node checks for the range-triggered behind-axis corridor."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["near_radius_m"])
    limit = float(p["radial_cross_track_limit_m"])
    tol = 1e-3
    pos = np.asarray(ctx.pos)
    rho = np.linalg.norm(pos, axis=1)
    active = rho <= radius + 1e-9
    # Independent RTN interpretation: radial R and cross-track N stay within
    # ±limit, and T remains nonpositive so the chaser approaches from behind.
    violations = np.maximum.reduce((np.abs(pos[:, 0]) - limit,
                                    np.abs(pos[:, 2]) - limit,
                                    pos[:, 1],
                                    np.zeros(ctx.n_time)))
    if not np.any(active):
        return [make_check("near_range_behind_axis_offsets", False, value=None,
                           limit=0.0, tol=tol, detail="trajectory never entered the requested 10 m region")]
    worst_idx = int(np.argmax(violations[active]))
    idx = np.flatnonzero(active)[worst_idx]
    value = float(violations[idx])
    return [make_check("near_range_behind_axis_offsets", value <= tol,
                       value=value, limit=0.0, tol=tol, worst_index=int(idx), units="m",
                       detail=f"checked {int(active.sum())} nodes with range ≤ {radius:g} m; R,N ≤ ±{limit:g} m and T ≤ 0")]

```

## Run 8

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 12

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pending (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 15

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 19

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: optimal
