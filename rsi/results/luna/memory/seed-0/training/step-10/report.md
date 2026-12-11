# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the **dock_speed_6m** scenario. Its requested speed limit is 0.001 m/s (6 cm/min). The scenario uses a 0.00099 m/s cap from 75% of the horizon to docking, and keeps the chaser at least 6.01 m away before that window. This phase split is sufficient for the requested range-triggered rule, but more restrictive than the rule itself. I kept the default initial state and set the terminal state to `[0,0,0,0,0,0]` to represent docking.

The final solve returned **unbounded** with no trajectory, so no validation checks were produced. The required diagnosis found that each constraint solves alone, but together they return `unbounded`; removing either one makes the solve optimal. This points to a conflict between the late speed cap and the earlier range exclusion. Per the scenario instructions, I stopped after diagnosis rather than retuning the window.

- Final run folder: [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-G09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_speed_6m/runs/dock_speed_6m__params-1dde033166/1)
- Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-G09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_speed_6m-runs-dock_speed_6m__params-1dde033166-1/dashboard.html)
```

`constraint_candidate_template_dock_speed_6m.py`:

```python
"""Range-triggered relative-speed limit for docking."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["activation_radius_m"])
        buffer = float(p["outside_buffer_m"])
        cap = float(p["enforced_speed_cap_mps"])
        start_frac = float(p["speed_window_start_frac"])
        start = int(next(i for i, t in enumerate(self.tvec_sec)
                         if t >= start_frac * self.tvec_sec[-1]))
        speed_window = {"type": "time_window_idx", "start": start,
                        "end": self.n_time - 1, "end_inclusive": True}
        outside_window = {"type": "time_window_idx", "start": 0,
                          "end": start - 1, "end_inclusive": True}
        return [
            {
                "type": "convex",
                "label": "relative_speed_in_docking_window",
                "trigger_condition": speed_window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= cap
                ],
            },
            {
                "type": "non-convex",
                "label": "remain_outside_activation_radius_before_window",
                "trigger_condition": outside_window,
                "row_func": lambda z_row, psi_row: (
                    radius + buffer
                    - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_dock_speed_6m.py`:

```python
"""Node checks for the range-triggered docking speed requirement."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["activation_radius_m"])
    start_frac = float(p["speed_window_start_frac"])
    start = int(np.searchsorted(ctx.tvec_sec, start_frac * ctx.tvec_sec[-1], side="left"))
    speed = np.linalg.norm(ctx.vel, axis=1)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    cap = float(p["requested_speed_cap_mps"])
    tol_speed = float(p["speed_check_tol_mps"])
    triggered = np.flatnonzero(ranges <= radius)
    checks = [
        threshold_check("relative_speed_when_within_6m", speed, cap, kind="max",
                        tol=tol_speed, active=triggered, units="m/s"),
    ]
    covered = bool(np.all(triggered >= start))
    checks.append(make_check(
        "all_within_6m_nodes_in_speed_window", covered,
        value=int(np.sum(triggered < start)), limit=0, tol=0,
        units="nodes", detail=f"speed window starts at node {start}; triggered nodes={triggered.tolist()}"))
    prewindow = np.arange(0, start)
    checks.append(threshold_check("outside_6m_before_speed_window", ranges,
                                  radius + float(p["outside_buffer_m"]), kind="min",
                                  tol=1e-3, active=prewindow, units="m"))
    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 7)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created [dock-31min-burn-spacing](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock-31min-burn-spacing/README.md>) with the standard initial state, a zero terminal state for docking, and burn opportunities scheduled at least 1,860 seconds apart. I chose a 1 m staging point behind the target at `n_time - 3` to prevent early docking and waiting.

**The final run failed.** The solver reported `unbounded`, so it produced no validation checks or trajectory. The diagnostic found that the burn spacing constraint and staging constraint each solve alone, but together are unbounded. The earlier run with a soft radial standoff converged but failed its standoff and early docking checks. I stopped after the diagnostic, as the scenario workflow directs.

The failed final run is recorded at `runs/dock-31min-burn-spacing__params-2eb6529696/2`; its dashboard is [here](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-G13/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock-31min-burn-spacing-runs-dock-31min-burn-spacing__params-2eb6529696-2/dashboard.html>).
```

`constraint_candidate_template_dock_31min_burn_spacing.py`:

```python
"""Docking scenario with a hard minimum interval between eligible burns."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = 60.0 * float(p["min_burn_gap_min"])
        node_times = np.asarray(self.tvec_sec, dtype=float)
        eligible = [0]
        for k in range(1, len(node_times)):
            if node_times[k] - node_times[eligible[-1]] >= min_gap_sec:
                eligible.append(k)
        eligible_set = set(eligible)
        return [{
            "type": "convex",
            "label": "burn_spacing",
            "trigger_condition": lambda time: int(time) not in eligible_set,
            "constraint": lambda t: [self.a[t] == np.zeros(3)],
        }, {
            "type": "convex",
            "label": "final_standoff",
            "trigger_condition": {"type": "indices", "indices": [self.n_time - 3]},
            "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= float(p["final_standoff_m"])],
        }]

```

`validation_dock_31min_burn_spacing.py`:

```python
"""Checks for terminal docking and minimum time between all nonzero burns."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    terminal_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check(
        "terminal_docking", terminal_range <= 0.01, value=terminal_range,
        limit=0.01, tol=0.0, worst_index=ctx.n_time - 1, units="m",
        detail="final chaser position must be within 1 cm of the target",
    ))

    standoff_idx = ctx.n_time - 3
    standoff_range = float(-ctx.pos[standoff_idx, 1])
    standoff_limit = float(p["final_standoff_m"])
    checks.append(make_check(
        "final_approach_standoff", standoff_range >= standoff_limit - 1e-3,
        value=standoff_range, limit=standoff_limit, tol=1e-3,
        worst_index=standoff_idx, units="m",
        detail="remain at least the configured distance behind the target along -T through the node before the final two-node docking approach",
    ))

    burn_floor = float(p["burn_detection_floor_mps"])
    burn_times = ctx.tvec_sec[np.linalg.norm(ctx.a, axis=1) > burn_floor]
    if len(burn_times) >= 2:
        gaps = np.diff(burn_times)
        min_gap = float(np.min(gaps))
        worst = int(np.argmin(gaps)) + 1
    else:
        min_gap = float("inf")
        worst = None
    required_gap = 60.0 * float(p["min_burn_gap_min"])
    checks.append(make_check(
        "minimum_burn_separation", min_gap >= required_gap - 1e-6,
        value=min_gap if np.isfinite(min_gap) else None, limit=required_gap,
        tol=1e-6, worst_index=worst, units="s",
        detail=f"burns are actions above {burn_floor:g} m/s; required separation is {required_gap:g} s",
    ))
    return checks

```

## Run 3

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created and ran the new `monotone_docking_35m` scenario. The run is marked final, but **it failed**: the warm start was infeasible under the convex range constraints, and the solver ended with status `unbounded` before producing a trajectory. Validation therefore returned no checks.

The approximation requires at least 5 mm of range decrease at every node across the whole horizon. I chose that stronger condition because the first node inside 35 m depends on the solved trajectory; it may be too restrictive for this docking setup. The required final run is recorded at [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-G19/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/monotone_docking_35m/runs/monotone_docking_35m__params-7393a45394/1), with its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-G19/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/monotone_docking_35m-runs-monotone_docking_35m__params-7393a45394-1/dashboard.html). The initial state uses the documented default; the terminal state is the target to represent docking.
```

`constraint_candidate_template_monotone_docking_35m.py`:

```python
"""Convex constraints for monotone range docking."""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Build fixed RTN direction vectors from the unforced nominal trajectory.
        # This reference is never normalized when its position is near zero.
        initial = np.asarray(p.get("initial_state_roe", [0.0, -100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
        nominal = initial.copy()
        directions = []
        for k in range(self.n_time):
            position = (self.psi[k] @ nominal)[:3]
            norm = float(np.linalg.norm(position))
            if norm < 1e-8:
                raise ValueError(f"nominal reference position is zero at node {k}")
            directions.append(position / norm)
            if k < self.n_time - 1:
                nominal = self.stm[k] @ nominal

        margin = float(p.get("range_decrease_margin_m", 0.005))
        return [{
            "type": "convex",
            "label": "range_decreases_each_node",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t >= self.n_time - 1 else [
                cp.norm((self.psi[t + 1] @ self.s[t + 1])[:3], 2)
                <= directions[t] @ (self.psi[t] @ self.s[t])[:3] - margin
            ],
        }]

```

`validation_monotone_docking_35m.py`:

```python
"""Validate actual node ranges after first entering the requested threshold."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p.get("activation_range_m", 35.0))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    inside = np.flatnonzero(ranges <= threshold)
    if inside.size == 0:
        return [make_check(
            "enters_35m_and_range_decreases_to_dock", False,
            value=float(np.min(ranges)), limit=threshold, tol=1e-3,
            worst_index=int(np.argmin(ranges)), units="m",
            detail="No node entered the activation range.",
        )]

    first = int(inside[0])
    diffs = np.diff(ranges[first:])
    if diffs.size:
        worst_local = int(np.argmax(diffs))
        worst_delta = float(diffs[worst_local])
        worst_index = first + worst_local + 1
    else:
        worst_delta = 0.0
        worst_index = first
    passed = bool(np.all(diffs <= 1e-4) and ranges[-1] <= 1e-2)
    return [make_check(
        "enters_35m_and_range_decreases_to_dock", passed,
        value=worst_delta, limit=0.0, tol=1e-4, worst_index=worst_index,
        units="m per node",
        detail=(f"First node within {threshold:g} m: {first}; "
                f"terminal range: {ranges[-1]:.6g} m; "
                f"checked {len(diffs)} consecutive range changes through contact."),
    )]

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t create or run the scenario within this repository.

The requested `SKILL.md` is under `.claude`, a path the filesystem policy explicitly denies reading. The repository’s README points to the scenario API, runner, and templates in that same blocked directory, and this checkout contains no scenario or results directory outside it. Without access to those files, I can’t safely create a compatible scenario or run its solver.

I assumed “the last 30%” means the final 30% of trajectory time, with a relative speed limit of 0.004 m/s, and docking at the endpoint. The skill instructions and solver run remain unavailable.
```

## Run 5

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `thermal_n2_orbit_docking` scenario. The final run **passed**.

Each of the five equal duration orbit intervals limits cumulative impulse magnitude to \(I_{sp}g_0\ln(m/(m-m_f))\), about **0.000915288 m/s per orbit**, using 0.0002 kg fuel, 70 s Isp, and 150 kg chaser mass. Actions are assigned to half open orbit intervals so each is counted once; the final interval includes the horizon endpoint.

I kept the default initial state and set the terminal ROE to `[0, 0, 0, 0, 0, 0]` to represent docking. The default scenario wide keep out remains in effect.

Final run checks:

- `orbit_1_propellant_budget`: PASS, 0.000915287 m/s
- `orbit_2_propellant_budget`: PASS, 0.000571465 m/s
- `orbit_3_propellant_budget`: PASS, 3.54576e-10 m/s
- `orbit_4_propellant_budget`: PASS, 0.000580292 m/s
- `orbit_5_propellant_budget`: PASS, 0.000915287 m/s
- `scenario_keep_out_between_nodes`: PASS, −8.55971 (informational)
- `scenario_keep_out`: PASS, minimum 13.6184 m against 5 m
- `docks_at_end_not_early`: PASS, 0 early docking nodes

Scenario files are in [thermal_n2_orbit_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-C07/OCP Gen Results/rpod-constraint-integration/scenarios/thermal_n2_orbit_docking>). Run results are in [run 1](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-C07/OCP Gen Results/rpod-constraint-integration/scenarios/thermal_n2_orbit_docking/runs/thermal_n2_orbit_docking__params-33c155c7aa/1>); dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-C07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thermal_n2_orbit_docking-runs-thermal_n2_orbit_docking__params-33c155c7aa-1/dashboard.html>).
```

`constraint_candidate_template_thermal_n2_orbit_docking.py`:

```python
"""Thermal per-orbit propellant budget and docking scenario constraints."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        fuel = float(p["propellant_mass_per_orbit_kg"])
        isp = float(p["isp_s"])
        mass = float(p["chaser_mass_kg"])
        g0 = 9.80665
        # Rocket equation gives the maximum ideal delta-v for the per-orbit fuel cap.
        dv_limit = isp * g0 * __import__("math").log(mass / (mass - fuel))
        times = self.tvec_sec
        period = float(times[-1] - times[0]) / 5.0
        orbit_bins = []
        representatives = []
        for orbit in range(5):
            lo = float(times[0]) + orbit * period
            hi = float(times[0]) + (orbit + 1) * period
            if orbit < 4:
                indices = [k for k, tk in enumerate(times) if lo <= tk < hi]
            else:
                indices = [k for k, tk in enumerate(times) if lo <= tk <= hi]
            orbit_bins.append(indices)
            representatives.append(indices[0])

        candidates = []
        for orbit, (indices, representative) in enumerate(zip(orbit_bins, representatives)):
            candidates.append({
                "type": "convex",
                "label": f"orbit_{orbit + 1}_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [representative]},
                "constraint": lambda t, ids=tuple(indices): [
                    cp.sum([cp.norm(self.a[k], 2) for k in ids]) <= dv_limit
                ],
            })
        return candidates

```

`validation_thermal_n2_orbit_docking.py`:

```python
"""Independent validation of the five per-orbit impulse budgets."""
import math
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    mass = float(p["chaser_mass_kg"])
    fuel = float(p["propellant_mass_per_orbit_kg"])
    isp = float(p["isp_s"])
    dv_limit = isp * 9.80665 * math.log(mass / (mass - fuel))
    times = np.asarray(ctx.tvec_sec)
    period = float(times[-1] - times[0]) / 5.0
    action_dv = np.linalg.norm(np.asarray(ctx.a), axis=1)
    checks = []
    for orbit in range(5):
        lo = times[0] + orbit * period
        hi = times[0] + (orbit + 1) * period
        active = np.flatnonzero((times >= lo) & ((times < hi) if orbit < 4 else (times <= hi)))
        total = float(np.sum(action_dv[active]))
        checks.append(threshold_check(
            f"orbit_{orbit + 1}_propellant_budget", np.array([total]), dv_limit,
            kind="max", tol=1e-9, units="m/s",
        ))
    return checks

```

## Run 6

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `one_orbit_near_target` scenario. The final run **passes**.

The chaser tracks a 10 m circle in the RT plane, within 1 m of its prescribed path, during one continuous orbit from orbit 2 to orbit 3 of the five-orbit horizon. It finishes 100 m ahead along +T. I kept the skill’s default initial and final states.

All final checks passed: orbit waypoint tracking, range, one full revolution, end position, and the automatic scenario keep-out checks. The between-nodes keep-out check is informational.

- Run: [run 3](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-C11/OCP Gen Results/rpod-constraint-integration/scenarios/one_orbit_near_target/runs/one_orbit_near_target__direction_sign-1__dwell_start_orbit-2__orbit_radius_m-10__waypoint_tolerance_m-1/3>)
- Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-C11/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/one_orbit_near_target-runs-one_orbit_near_target__direction_sign-1-85d087e25e/dashboard.html>)
```

`constraint_candidate_template_one_orbit_near_target.py`:

```python
"""Constraints for a one-orbit circumnavigation near the target."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        period = float(self.tvec_sec[-1]) / 5.0
        t0 = float(p["dwell_start_orbit"]) * period
        t1 = t0 + period
        radius = float(p["orbit_radius_m"])
        tube = float(p["waypoint_tolerance_m"])
        direction = float(p["direction_sign"])
        # Every node whose time is in [t0,t1] tracks the matching point on a
        # 10 m circle in the R-T plane; the endpoint completes one revolution.
        active = np.flatnonzero((self.tvec_sec >= t0 - 1e-7) & (self.tvec_sec <= t1 + 1e-7))
        constraints = []
        for k in active:
            theta = direction * 2.0 * np.pi * (float(self.tvec_sec[k]) - t0) / period
            center = np.array([radius * np.cos(theta), radius * np.sin(theta), 0.0])
            constraints.append({
                "type": "convex",
                "label": f"orbit_waypoint_{int(k):03d}",
                "trigger_condition": {"type": "indices", "indices": [int(k)]},
                "constraint": lambda t, c=center, e=tube: [cp.norm((self.psi[t] @ self.s[t])[:3] - c, 2) <= e],
            })
        # This is one geometric requirement represented by individually
        # addressable convex waypoint constraints.
        return constraints

```

`validation_one_orbit_near_target.py`:

```python
"""Independent checks for the one-orbit near-target pass."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    period = float(ctx.tvec_sec[-1]) / 5.0
    t0 = float(p["dwell_start_orbit"]) * period
    t1 = t0 + period
    mask = (ctx.tvec_sec >= t0 - 1e-7) & (ctx.tvec_sec <= t1 + 1e-7)
    times = ctx.tvec_sec[mask]
    pos = ctx.pos[mask]
    radius = float(p["orbit_radius_m"])
    tube = float(p["waypoint_tolerance_m"])
    sign = float(p["direction_sign"])
    theta = sign * 2.0 * np.pi * (times - t0) / period
    expected = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.zeros_like(theta)))
    errors = np.linalg.norm(pos - expected, axis=1)
    range_values = np.linalg.norm(pos, axis=1)
    orbit_count = int(len(times))
    grid_step = float(np.max(np.diff(ctx.tvec_sec)))
    covered = bool(orbit_count >= 3 and times[0] - t0 <= grid_step and t1 - times[-1] <= grid_step)
    # Check angular winding separately to ensure the path actually circumnavigates.
    angles = np.unwrap(np.arctan2(pos[:, 1], pos[:, 0]))
    winding = float(sign * (angles[-1] - angles[0])) if orbit_count else 0.0
    # The node grid generally does not land exactly on either requested time
    # boundary. Account for the unobserved phase at both boundaries and the
    # maximum angular error allowed by the position tracking tube.
    sampled_phase = 2.0 * np.pi * (times[-1] - times[0]) / period if orbit_count else 0.0
    angular_tube = 2.0 * np.arcsin(min(1.0, tube / radius))
    winding_floor = sign * sampled_phase - angular_tube
    checks = [
        make_check("orbit_waypoint_tracking", bool(np.all(errors <= tube + 1e-3)),
                   value=float(np.max(errors)) if orbit_count else float("inf"), limit=tube,
                   tol=1e-3, worst_index=int(np.argmax(errors)) if orbit_count else None,
                   units="m", detail="Distance from prescribed one-orbit RTN circle; inclusive endpoints."),
        make_check("orbit_range_about_10m", bool(np.all(np.abs(range_values - radius) <= tube + 1e-3)),
                   value=float(np.max(np.abs(range_values - radius))) if orbit_count else float("inf"),
                   limit=tube, tol=1e-3, worst_index=int(np.argmax(np.abs(range_values-radius))) if orbit_count else None,
                   units="m", detail="Range deviation from nominal 10 m during the continuous dwell."),
        make_check("one_full_revolution", bool(covered and winding >= winding_floor - 0.08),
                   value=winding, limit=winding_floor, tol=0.08,
                   units="rad", detail=f"Observed node span={sampled_phase:.3f} rad; boundary gaps and the 1 m tracking tube are accounted for. Requested interval [{t0:.3f}, {t1:.3f}] s."),
    ]
    final = ctx.pos[-1]
    final_ahead = float(final[1])
    checks.append(make_check("end_100m_ahead", abs(final[0]) <= 2.0 and abs(final[1] - 100.0) <= 2.0 and abs(final[2]) <= 2.0,
                             value=float(np.linalg.norm(final - np.array([0.0, 100.0, 0.0]))), limit=2.0, tol=1e-3,
                             worst_index=ctx.n_time - 1, units="m", detail=f"Final RTN position={final.tolist()}; ahead coordinate={final_ahead:.3f} m."))
    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario. **Solve: optimal (10 iterations); validation: PASS.**

The convex per-maneuver constraint is `||a[k]||₂ ≤ 0.0005 m/s` for nodes at or after the trajectory midpoint, including the midpoint. The worst late maneuver was `0.000499652 m/s`. The scenario also passed the built-in keep-out and “no early docking” checks.

I assumed “second half” means the latter half of the actual time horizon and parameterized its start fraction. The initial state uses the documented default; the final state is zero ROE to represent docking.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_late_burn_cap_0p5mms/README.md)

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_late_burn_cap_0p5mms/runs/dock_late_burn_cap_0p5mms__params-9871619a2f/1)

[Dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-10-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_late_burn_cap_0p5mms-runs-dock_late_burn_cap_0p5mms__params-9871619a2f-1/dashboard.html)
```

`constraint_candidate_template_dock_late_burn_cap_0p5mms.py`:

```python
"""SCP constraints for docking with a per-maneuver late-trajectory delta-v cap."""
import cvxpy as cp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cap_mps = float(p["max_late_maneuver_dv_mps"])
        start_frac = float(p["second_half_start_frac"])
        split_time = float(self.tvec_sec[0] + start_frac * (self.tvec_sec[-1] - self.tvec_sec[0]))
        active = {"type": "time_window_sec", "start_sec": split_time,
                  "end_sec": float(self.tvec_sec[-1]), "end_inclusive": True}
        return [{
            "type": "convex",
            "label": "late_maneuver_delta_v_cap",
            "trigger_condition": active,
            "constraint": lambda t: [cp.norm(self.a[t], 2) <= cap_mps],
        }]

```

`validation_dock_late_burn_cap_0p5mms.py`:

```python
"""Node validation for the per-maneuver delta-v cap in the latter trajectory half."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start_frac = float(p["second_half_start_frac"])
    cap = float(p["max_late_maneuver_dv_mps"])
    # Reconstruct the active interval independently from the actual time grid.
    split_time = ctx.tvec_sec[0] + start_frac * (ctx.tvec_sec[-1] - ctx.tvec_sec[0])
    active = np.flatnonzero(ctx.tvec_sec >= split_time - 1e-9)
    maneuver_magnitudes = np.linalg.norm(ctx.a, axis=1)
    return [threshold_check(
        "late_maneuver_delta_v_cap", maneuver_magnitudes, cap,
        kind="max", tol=1e-7, active=active, units="m/s",
    )]

```

## Run 8

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 10

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 12

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal
