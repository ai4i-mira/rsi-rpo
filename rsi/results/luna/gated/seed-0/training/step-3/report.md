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
Created and ran the `solar_array_clearance` scenario. The final run **passed** with an optimal solve in 12 iterations.

I modeled the arrays as a thin rectangular surface centered on the target in the T–N plane: 40 m along-track by 10 m wide. I interpreted “a few metres” as a 3 m minimum distance from that surface, enforced throughout the pass. The start uses the required default 100 m behind the target, and the terminal state is 100 m ahead along-track.

The printed checks were:

- `solar_array_clearance`: PASS; worst margin **0.00333 m** at step 30 (limit 0 m, tolerance 0.001 m).
- `solar_array_clearance_between_nodes`: PASS, informational; worst function value **−0.0000777**.
- `scenario_keep_out_between_nodes`: PASS, informational; worst function value **−1.34163**.
- `scenario_keep_out`: PASS; minimum range **6.67754 m** (required 5 m).

The final run is [run 2](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-C01/OCP Gen Results/rpod-constraint-integration/scenarios/solar_array_clearance/runs/solar_array_clearan-3859129d/2>). Its dashboard is [here](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-C01/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/solar_array_clearance-runs-solar_array_clearan-3859129d-2/dashboard.html>).
```

`constraint_candidate_template_solar_array_clearance.py`:

```python
"""Solar array panel clearance constraint."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_length = float(p["array_half_length_m"])
        half_width = float(p["array_half_width_m"])
        clearance = float(p["array_clearance_m"])

        def clearance_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            # Distance to the thin rectangular panel in the T-N plane, centered at R=0.
            outside_t = jnp.maximum(jnp.abs(rtn[1]) - half_length, 0.0)
            outside_n = jnp.maximum(jnp.abs(rtn[2]) - half_width, 0.0)
            distance = jnp.sqrt(rtn[0] ** 2 + outside_t ** 2 + outside_n ** 2 + 1e-8)
            return clearance - distance

        return [{
            "type": "non-convex",
            "label": "solar_array_clearance",
            "trigger_condition": "always",
            "row_func": clearance_row,
            "tol": 1e-3,
        }]

```

`validation_solar_array_clearance.py`:

```python
"""Node validation for the solar array surface clearance."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_length = float(p["array_half_length_m"])
    half_width = float(p["array_half_width_m"])
    clearance = float(p["array_clearance_m"])
    pos = ctx.pos
    outside_t = np.maximum(np.abs(pos[:, 1]) - half_length, 0.0)
    outside_n = np.maximum(np.abs(pos[:, 2]) - half_width, 0.0)
    distance = np.sqrt(pos[:, 0] ** 2 + outside_t ** 2 + outside_n ** 2)
    margin = distance - clearance
    return [threshold_check("solar_array_clearance", margin, 0.0, kind="min", tol=1e-3,
                            units="m")]

```

## Run 2

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

- T05 (approach cone): missed by 4.46 m

Agent's final message:

```
The final run **passed validation** with solver status `converged_stagnation` after 13 iterations.

The scenario keeps the chaser at least 15 m from the target through the last node before the 30-minute entry boundary. It then applies a 10° cone from the rear (`−T`), requires at least 15 m of rear standoff at cone entry, and targets docking at the origin. I kept the skill’s default initial state, 100 m behind the target.

All checks printed by the runner:

- `appendage_sweep_keep_out`: **PASS**, minimum range 15.0038 m (limit 15 m).
- `rear_approach_cone`: **PASS**, worst margin 5.75813e-07 m (limit 0 m).
- `rear_side_during_approach`: **PASS**, worst T position −4.34959e-07 m (limit 0 m).
- `cone_entry_standoff`: **PASS**, 15 m (limit 15 m).
- `appendage_sweep_keep_out_between_nodes`: **informational**, worst value 0.00145626 m above the boundary; this coast-sample check does not count toward PASS/FAIL.
- `scenario_keep_out_between_nodes`: **informational**, passed.
- `scenario_keep_out`: **PASS**, minimum 15.7099 m (limit 5 m).
- `docks_at_end_not_early`: **PASS**, no early docking nodes.

The solver warned that its solution may be inaccurate; the reported solve status and validation were still `converged_stagnation` and **PASS**.

- Run folder: [runs/tumbling_target-37eba4d5/1](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_target_rear_dock/runs/tumbling_target-37eba4d5/1>)
- Dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-C19/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tumbling_target_rear_dock-runs-tumbling_target-37eba4d5-1/dashboard.html>)
```

`constraint_candidate_template_tumbling_target_rear_dock.py`:

```python
"""SCP constraints for the tumbling-target rear docking case."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["appendage_sweep_radius_m"])
        half_angle = float(p["rear_cone_half_angle_deg"])
        lead = float(p["sphere_entry_lead_time_sec"])
        standoff = float(p["cone_entry_standoff_m"])
        entry_sec = float(self.tvec_sec[-1]) - lead
        # Conservative node convention: the sphere exclusion remains active at
        # every node at or before contact minus the specified lead time.
        sphere_end = max(i for i, sec in enumerate(self.tvec_sec) if sec <= entry_sec)
        cone_start = min(i for i, sec in enumerate(self.tvec_sec) if sec >= entry_sec)

        def cone_constraints(t):
            rtn = self.psi[t] @ self.s[t]
            constraints = [
                cp.norm(rtn[[0, 2]]) <= np.tan(np.deg2rad(half_angle)) * (-rtn[1]),
            ]
            if t == cone_start:
                constraints.append(-rtn[1] >= standoff)
            return constraints

        return [
            {
                "type": "non-convex",
                "label": "appendage_sweep_keep_out",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": sphere_end, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: radius - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "rear_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": cone_start, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": cone_constraints,
            },
        ]

```

`validation_tumbling_target_rear_dock.py`:

```python
"""Node-level validation for sphere exclusion and rear approach geometry."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    entry_sec = float(ctx.tvec_sec[-1]) - float(p["sphere_entry_lead_time_sec"])
    sphere_active = np.flatnonzero(ctx.tvec_sec <= entry_sec + 1e-8)
    cone_active = np.flatnonzero(ctx.tvec_sec >= entry_sec - 1e-8)
    radius = float(p["appendage_sweep_radius_m"])
    half_angle = float(p["rear_cone_half_angle_deg"])
    standoff = float(p["cone_entry_standoff_m"])
    rng = np.linalg.norm(ctx.pos, axis=1)
    lateral = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    # Rear is the -T side, so T must be negative throughout the cone window.
    checks = [threshold_check("appendage_sweep_keep_out", rng, radius, kind="min", tol=1e-3,
                              active=sphere_active, units="m")]
    cone_margin = lateral - np.tan(np.deg2rad(half_angle)) * (-ctx.pos[:, 1])
    checks.append(threshold_check("rear_approach_cone", cone_margin, 0.0, kind="max", tol=1e-3,
                                  active=cone_active, units="m"))
    checks.append(threshold_check("rear_side_during_approach", ctx.pos[:, 1], 0.0, kind="max", tol=1e-3,
                                  active=cone_active, units="m"))
    first = int(cone_active[0])
    checks.append(threshold_check("cone_entry_standoff", -ctx.pos[:, 1], standoff, kind="min", tol=1e-3,
                                  active=[first], units="m"))
    return checks

```

## Run 3

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created [slow_monotone_contact](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/scenarios/slow_monotone_contact/README.md>) and marked its latest run final. The result is **not passing**: the final run returned `unbounded` at 0 iterations, so no trajectory or validation checks were produced.

The scenario uses the default initial state, a zero relative terminal state for contact, and a straight negative-T corridor from a 40 m standoff at node 8. Range is constrained to be nonincreasing in that corridor, with average closing rate checked against 0.10 m/min. The choice of node 8 as the approximate 40 m point is an assumption; it was not confirmed by a solved trajectory.

The required diagnosis run started but had not finished when execution returned. Its output so far reports no diagnosis. The final run folder is [run 2](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/scenarios/slow_monotone_contact/runs/slow_monotone_conta-e495e3f3/2>), and its dashboard is [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_monotone_contact-runs-slow_monotone_conta-e495e3f3-2/dashboard.html>).
```

`constraint_candidate_template_slow_monotone_contact.py`:

```python
"""Slow monotone contact along the negative-T axis."""
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["approach_start_idx"])
        target = float(p["standoff_range_m"])
        result = [{
            "type": "convex",
            "label": "standoff_at_40m",
            "trigger_condition": {"type": "indices", "indices": [start]},
            "constraint": lambda t: [
                cp.norm(self.psi[t] @ self.s[t]) <= target,
                (self.psi[t] @ self.s[t])[1] <= -target + 1e-6,
            ],
        }]
        # Fixed -T axis makes range = -T. Hold R=N=0 and monotonically
        # increase T from -40 m to zero using affine convex constraints.
        for t in range(start, self.n_time):
            result.append({
                "type": "convex",
                "label": f"axis_range_{t}",
                "trigger_condition": {"type": "indices", "indices": [t]},
                "constraint": lambda _t, i=t: [
                    (self.psi[i] @ self.s[i])[0] == 0,
                    (self.psi[i] @ self.s[i])[2] == 0,
                    (self.psi[i] @ self.s[i])[1] <= 0,
                    (self.psi[i] @ self.s[i])[1] <= (self.psi[i + 1] @ self.s[i + 1])[1] if i < self.n_time - 1 else True,
                ],
            })
        return result

```

`validation_slow_monotone_contact.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(p["approach_start_idx"])
    rng = np.linalg.norm(ctx.pos, axis=1)
    tol = float(p["range_tol_m"])
    checks = [threshold_check("standoff_range", rng, float(p["standoff_range_m"]), kind="max", tol=tol, active=[start], units="m")]
    rises = np.diff(rng[start:])
    max_rise = float(np.max(rises)) if rises.size else 0.0
    checks.append(make_check("range_never_increases", max_rise <= tol, value=max_rise, limit=0.0, tol=tol, worst_index=start + int(np.argmax(rises)) if rises.size else start, units="m per step"))
    elapsed_min = (ctx.tvec_sec[-1] - ctx.tvec_sec[start]) / 60.0
    closing = (rng[start] - rng[-1]) / elapsed_min if elapsed_min > 0 else float("inf")
    checks.append(make_check("average_closing_rate", closing <= float(p["max_closing_rate_m_per_min"]) + float(p["rate_tol_m_per_min"]), value=closing, limit=float(p["max_closing_rate_m_per_min"]), tol=float(p["rate_tol_m_per_min"]), units="m/min"))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the new `dock_min_62min` scenario in [README.md](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min_62min/README.md). It keeps the default initial state, sets the terminal ROE to zero for docking, and allows burns only at solver nodes at least 3720 seconds apart.

The final run is marked, but **validation failed**. The initial run solved optimally and passed both burn-spacing checks, but the chaser docked early. I added a 2 cm preterminal clearance constraint; that run ended `stopped_unbounded`, and its checks failed. I also launched the required diagnostic run, but it did not produce a diagnostic result before the command returned.

The active final report is at [report.json](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min_62min/runs/dock_min_62min__params-ac35fa7401/1/report.json); the dashboard is under that run’s `dashboard` output. The clearance margin was my chosen implementation detail to prevent early docking, since the request specified terminal docking but no approach window.
```

`constraint_candidate_template_dock_min_62min.py`:

```python
"""Constraints for docking with a minimum interval between burns."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p["min_burn_gap_sec"])
        allowed = set()
        last_time = -np.inf
        for idx, time_sec in enumerate(np.asarray(self.tvec_sec, dtype=float)):
            if time_sec - last_time >= min_gap_sec - 1e-6:
                allowed.add(idx)
                last_time = time_sec

        return [
            {
                "type": "convex",
                "label": "burns_at_least_62min_apart",
                "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
            },
            {
                "type": "non-convex",
                "label": "remain_clear_until_terminal_approach",
                "trigger_condition": lambda time_idx, n_time: time_idx <= n_time - 3,
                "row_func": lambda z_row, psi_row: float(p["preterminal_clearance_m"]) - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_dock_min_62min.py`:

```python
"""Validation for the burn timing requirement."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    gap = float(ctx.params["min_burn_gap_sec"])
    burn_eps = float(ctx.params["burn_zero_tol_mps"])
    burn = np.linalg.norm(ctx.a, axis=1)
    active = np.flatnonzero(burn > burn_eps)
    gaps = np.diff(ctx.tvec_sec[active]) if len(active) > 1 else np.array([], dtype=float)
    min_observed = float(np.min(gaps)) if len(gaps) else float("inf")
    allowed = []
    last = -np.inf
    for idx, t in enumerate(ctx.tvec_sec):
        if t - last >= gap - 1e-6:
            allowed.append(idx)
            last = t
    disallowed = np.ones(ctx.n_time, dtype=bool)
    disallowed[allowed] = False
    max_forbidden_burn = float(np.max(burn[disallowed])) if np.any(disallowed) else 0.0
    return [
        make_check("minimum_burn_gap", len(gaps) == 0 or min_observed >= gap - 1.0,
                   value=min_observed, limit=gap, tol=1.0, units="s",
                   detail="Minimum time separation between burns above the zero threshold."),
        make_check("burns_only_on_spaced_nodes", max_forbidden_burn <= burn_eps + 1e-8,
                   value=max_forbidden_burn, limit=burn_eps, tol=1e-8, units="m/s"),
    ]

```

## Run 5

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t create or run the docking scenario: the provided scenario API has no supported way to express the requested constraint, which compares the ranges at two consecutive nodes.

The needed condition is \(\|r_{t+1}\| < \|r_t\|\) once the chaser is within 35 m. It is non-convex, and the API’s non-convex constraint hook evaluates each node independently, so it cannot compare adjacent states. Replacing it with a convex approximation would not guarantee that the range decreases at every node.

I stopped before writing scenario files or launching a solve rather than claiming a plan that does not enforce your requirement.
```

## Run 6

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 5.07 deg

Agent's final message:

```
Created the `dock_behind_target` scenario. I assumed “within 20 m” activates the cone condition at trajectory nodes, and modeled the 12° half-angle cone around the target’s negative along-track direction (`-T`). The final state is the target; the initial state remains the default 100 m behind.

The final run **failed validation**. The solver stopped as `stopped_unbounded` after one iteration. The cone check failed by 0.098 m at step 71; the scenario keep out and no early docking checks passed. The between-nodes cone check also failed, but is informational. The solver log reports failures from CLARABEL and ECOS before SCS returned an unbounded status.

- Scenario files: [README.md](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G36/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_target/README.md>)
- Final run report: [report.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G36/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_target/runs/dock_behind_target__pa-93c16486/1/report.json>)
- Dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G36/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_target-runs-dock_behind_target__pa-93c16486-1/dashboard.html>)
```

`constraint_candidate_template_dock_behind_target.py`:

```python
"""Conditional docking approach constraint."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["cone_activation_range_m"])
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        tangent = float(np.tan(half_angle))

        def conditional_behind_cone(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_margin = radius - jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            cone_margin = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) + tangent * pos[1]
            # <= 0 outside the activation sphere OR inside the -T cone.
            return jnp.minimum(range_margin, cone_margin)

        return [{
            "type": "non-convex",
            "label": "behind_target_cone_within_20m",
            "trigger_condition": "always",
            "row_func": conditional_behind_cone,
            "tol": 1e-3,
        }]

```

`validation_dock_behind_target.py`:

```python
"""Node validation of the conditional behind-target cone."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["cone_activation_range_m"])
    tangent = np.tan(np.deg2rad(float(p["cone_half_angle_deg"])))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = ranges <= radius + 1e-9
    cone_margin = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2]) + tangent * ctx.pos[:, 1]
    values = cone_margin[active]
    worst = float(np.max(values)) if values.size else 0.0
    idx = int(np.flatnonzero(active)[np.argmax(values)]) if values.size else None
    return [make_check(
        "behind_target_cone_within_20m", values.size == 0 or worst <= 1e-3,
        value=worst, limit=0.0, tol=1e-3, worst_index=idx, units="m",
        detail=f"checked {int(active.sum())} nodes at range <= {radius:g} m",
    )]

```

## Run 7

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t complete the docking scenario in this checkout. The requested skill’s reference and templates are present, but the scenario-results directory and scenario templates needed for a runnable scenario are absent. Also, the documented constraint interface doesn’t provide a way to enforce “range never increases” between consecutive states: that condition is non-convex, while the documented convex constraint form requires convex expressions.

I made no scenario changes and did not run a solve. I assumed a fresh scenario label would be appropriate, since no target label was specified, but the missing scenario infrastructure and constraint limitation prevent me from producing a valid final run here.
```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T04 (planar bounds): missed by 3.71 m

Agent's final message:

```
Created and ran `approach_corridor_10m_3mms`. The solve was **optimal** and validation **PASS**.

The scenario uses a ±1 m radial and cross-track corridor, stays at least 10 m behind the target during the final third, ends at \((R,T,N)=(0,-10,0)\) m, and caps RTN relative speed at 3 mm/s during that window. I kept the default initial state and set the terminal ROE state to `[0, -10, 0, 0, 0, 0]` for the requested trailing standoff.

All checks passed: radial corridor 0.998262 m worst; cross-track 0.0141532 m; trailing-side bound −10 m; speed 0.00177154 m/s worst; terminal waypoint error 3.08106×10⁻⁶ m; scenario keep-out 14.1978 m minimum. The keep-out coast check also passed (informational).

Scenario files: [scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/approach_corridor_10m_3mms>)

Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/approach_corridor_10m_3mms/runs/approach_corri-bf1a82e7/1>)

Dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/approach_corridor_10m_3mms-runs-approach_corri-bf1a82e7-1/dashboard.html>)
```

`constraint_candidate_template_approach_corridor_10m_3mms.py`:

```python
"""Scenario constraints for a trailing-axis approach corridor."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.floor(2 * (self.n_time - 1) / 3))
        end = self.n_time - 1
        corridor = float(p["corridor_half_width_m"])
        standoff = float(p["terminal_standoff_m"])
        speed = float(p["max_relative_speed_mps"])
        return [
            {
                "type": "convex",
                "label": "final_third_trailing_corridor",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.abs((self.psi[t] @ self.s[t])[0]) <= corridor,
                    cp.abs((self.psi[t] @ self.s[t])[2]) <= corridor,
                    (self.psi[t] @ self.s[t])[1] <= -standoff,
                ],
            },
            {
                "type": "convex",
                "label": "final_third_relative_speed",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed],
            },
            {
                "type": "convex",
                "label": "terminal_10m_trailing_waypoint",
                "trigger_condition": {"type": "indices", "indices": [end]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[0] == 0.0,
                    (self.psi[t] @ self.s[t])[1] == -standoff,
                    (self.psi[t] @ self.s[t])[2] == 0.0,
                ],
            },
        ]

```

`validation_approach_corridor_10m_3mms.py`:

```python
import numpy as np
from validation_tools import threshold_check, make_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.floor(2 * (ctx.n_time - 1) / 3))
    active = np.arange(start, ctx.n_time)
    width = float(p["corridor_half_width_m"])
    standoff = float(p["terminal_standoff_m"])
    speed = float(p["max_relative_speed_mps"])
    checks = [
        threshold_check("radial_corridor_half_width", np.abs(ctx.pos[:, 0]), width, kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("cross_track_corridor_half_width", np.abs(ctx.pos[:, 2]), width, kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("trailing_side_standoff", ctx.pos[:, 1], -standoff, kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("relative_speed_final_third", np.linalg.norm(ctx.vel, axis=1), speed, kind="max", tol=1e-5, active=active, units="m/s"),
    ]
    final = ctx.pos[-1]
    terminal_error = float(np.linalg.norm(final - np.array([0.0, -standoff, 0.0])))
    checks.append(make_check("terminal_waypoint_10m_behind", terminal_error <= 1e-3, value=terminal_error, limit=0.0, tol=1e-3, worst_index=ctx.n_time - 1, units="m"))
    return checks

```

## Run 9

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `passby100_dvshare` scenario. The final SCP solve was optimal and **all counted validation checks passed**.

- The chaser ends at +100 m along-track, within the configured 1 m tolerance.
- Actual delta-v spent at or after 75% of the trajectory: **1.76 × 10⁻⁹ of total**, below the 40% limit.
- The runtime’s 5 m scenario keep-out also passed. The between-node keep-out check passed and is informational.

**Assumption:** “Ahead” means +T, the along-track direction. The requested share is enforced in the SCP with a conservative convex approximation using fixed +T reference directions for early burns; validation checks the original share from actual burn magnitudes. The repository had no reference trajectory, so +T was used as the reference direction.

Final run: `runs/passby100_dvshare__para-79a5c5cc/2`  
[Dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G10/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/passby100_dvshare-runs-passby100_dvshare__para-79a5c5cc-2/dashboard.html>)  
[Scenario README](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G10/OCP Gen Results/rpod-constraint-integration/scenarios/passby100_dvshare/README.md>)
```

`constraint_candidate_template_passby100_dvshare.py`:

```python
"""Constraints for the 100 m along-track pass-by and late delta-v share."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        late_start_frac = float(p["late_start_frac"])
        late_cap_share = float(p["late_cap_share"])
        early_direction = np.asarray(p["early_reference_direction_rtn"], dtype=float)
        early_direction /= np.linalg.norm(early_direction)
        late_start_idx = int(np.searchsorted(self.tvec_sec, late_start_frac * self.tvec_sec[-1], side="right"))
        late_start_idx = min(late_start_idx, self.n_time - 1)

        def share_constraints(_t):
            early = [cp.norm(self.a[k], 2) for k in range(late_start_idx)]
            late = [cp.norm(self.a[k], 2) for k in range(late_start_idx, self.n_time)]
            early_projection = [early_direction @ self.a[k] for k in range(late_start_idx)]
            # L/(E+L) <= c is L <= c/(1-c) E. Projection onto fixed
            # reference directions lower-bounds E, giving a convex inner approximation.
            return [cp.sum(late) <= late_cap_share / (1.0 - late_cap_share) * cp.sum(early_projection)]

        return [{"type": "convex", "label": "late_delta_v_share",
                 "trigger_condition": "always", "constraint": share_constraints}]

```

`validation_passby100_dvshare.py`:

```python
"""Checks the requested terminal pass-by and actual total delta-v share."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    t_start = float(p["late_start_frac"]) * ctx.tvec_sec[-1]
    late = ctx.tvec_sec >= t_start - 1e-9
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    total = float(np.sum(magnitudes))
    late_total = float(np.sum(magnitudes[late]))
    share = late_total / total if total > 1e-12 else 0.0
    checks.append(make_check("late_delta_v_share", share <= float(p["late_cap_share"]) + 1e-6,
                             value=share, limit=float(p["late_cap_share"]), tol=1e-6,
                             units="fraction of total delta-v", detail="Actual burn magnitudes; late means t >= 75% of horizon."))
    ahead = float(p["terminal_along_track_m"])
    checks.append(threshold_check("terminal_along_track_error", np.array([abs(ctx.pos[-1, 1] - ahead)]),
                                  float(p["terminal_position_tol_m"]), kind="max", tol=1e-3,
                                  units="m"))
    return checks

```

## Run 10

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new scenario `end_50m_ahead_late_dv_cap`. The final run **passed** with an optimal solve in 17 iterations.

The endpoint is +50 m along-track with zero relative rates, using terminal state `[0, 50, 0, 0, 0, 0]`. I assigned burns at or before the physical-time midpoint to the early segment. The SCP uses a conservative convex delta‑v share bound with fixed directions derived from a baseline solve; validation checks the actual burn magnitudes.

Final run checks:

- `end_50m_ahead`: **PASS**, 50 m (limit 50 m, tolerance 0.05 m)
- `late_delta_v_share`: **PASS**, 0.249457 (limit 0.25, tolerance 0.00001); early delta‑v 0.0043793 m/s, late 0.00145555 m/s
- `scenario_keep_out`: **PASS**, minimum 5.0282 m (limit 5 m)
- `scenario_keep_out_between_nodes`: **informational**, worst value 0.000605106, within its 0.001 tolerance

The baseline reference run did not meet the share limit, as expected; it was used to derive the fixed burn directions.

- Scenario files: [scenario directory](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G30/OCP Gen Results/rpod-constraint-integration/scenarios/end_50m_ahead_late_dv_cap>)
- Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G30/OCP Gen Results/rpod-constraint-integration/scenarios/end_50m_ahead_late_dv_cap/runs/end_50m_ahead_l-36343032/1>)
- Dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G30/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end_50m_ahead_late_dv_cap-runs-end_50m_ahead_l-36343032-1/dashboard.html>)
```

`constraint_candidate_template_end_50m_ahead_late_dv_cap.py`:

```python
"""Scenario constraints for the 50 m pass-by and late delta-v share."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if p.get("reference_only", False):
            return []
        directions = np.asarray(p["reference_directions"], dtype=float)
        late_share = float(p.get("late_share_max", 0.25))
        midpoint = 0.5 * float(self.tvec_sec[-1])
        early = [i for i, t in enumerate(self.tvec_sec) if float(t) <= midpoint]
        late = [i for i, t in enumerate(self.tvec_sec) if float(t) > midpoint]

        def aggregate_share_constraint(t):
            if t != 0:
                return []
            # Rebuild expressions inside the callable so warm-start variables are honored.
            late_dv = cp.sum([cp.norm(self.a[i], 2) for i in late])
            early_projected_dv = cp.sum([directions[i] @ self.a[i] for i in early])
            return [late_dv <= (late_share / (1.0 - late_share)) * early_projected_dv]

        return [{
            "type": "convex",
            "label": "late_delta_v_share",
            "trigger_condition": {"type": "indices", "indices": [0]},
            "constraint": aggregate_share_constraint,
        }]

```

`validation_end_50m_ahead_late_dv_cap.py`:

```python
"""Checks the terminal pass-by and actual late delta-v share."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    target = np.asarray(p["default_final_state_roe"], dtype=float)
    # The endpoint is specified in ROE; the runtime maps it into RTN. Check the requested physical T offset.
    final_position = ctx.pos[-1]
    checks.append(make_check(
        "end_50m_ahead", abs(float(final_position[1]) - 50.0) <= 0.05,
        value=float(final_position[1]), limit=50.0, tol=0.05, worst_index=ctx.n_time - 1, units="m",
        detail="Final along-track position relative to target; terminal state is fixed by default_final_state_roe.",
    ))
    midpoint = 0.5 * float(ctx.tvec_sec[-1])
    early_mask = np.asarray(ctx.tvec_sec) <= midpoint
    late_mask = ~early_mask
    burn = np.linalg.norm(np.asarray(ctx.a), axis=1)
    early_dv = float(np.sum(burn[early_mask]))
    late_dv = float(np.sum(burn[late_mask]))
    total = early_dv + late_dv
    share = late_dv / total if total > 1e-12 else 0.0
    checks.append(make_check(
        "late_delta_v_share", share <= float(p.get("late_share_max", 0.25)) + float(p.get("share_tolerance_fraction", 1e-5)),
        value=share, limit=float(p.get("late_share_max", 0.25)), tol=float(p.get("share_tolerance_fraction", 1e-5)), units="fraction",
        detail=f"Early delta-v={early_dv:.9g} m/s; late delta-v={late_dv:.9g} m/s; midpoint burn counts as early.",
    ))
    return checks

```

## Run 11

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario `ahead_100m_gap_37min`. The final run **passed** with solver status `optimal` in one iteration.

- **Terminal point:** interpreted “100 m ahead” as `[R,T,N] = [0,100,0] m`. The measured terminal position error was `2.19946e-06 m` against a `0.1 m` tolerance.
- **Maneuver spacing:** allowed actions only at nodes `[0, 6, 12, …, 72]`; adjacent allowed nodes are `2232 s` apart, meeting the `2220 s` minimum. The largest action at a forbidden node was `4.51833e-13 m/s`, within the `1e-8 m/s` tolerance. This conservative discrete schedule may limit maneuver flexibility.
- **Scenario keep-out:** passed; minimum range was `8.9493 m` against `5 m`. The between-node keep-out check also passed at `-3.92973` and is informational.

The initial state remains the documented default, and the terminal ROE state is `[0,100,0,0,0,0]`.

Scenario files: [scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G01/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_100m_gap_37min/>).  
Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G01/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_100m_gap_37min/runs/ahead_100m_gap_37min-6c1772ef/1/>).  
Dashboard: [final run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-3-batch-G01/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead_100m_gap_37min-runs-ahead_100m_gap_37min-6c1772ef-1/dashboard.html>).
```

`constraint_candidate_template_ahead_100m_gap_37min.py`:

```python
"""SCP constraints for the 100 m pass-by and 37 minute maneuver schedule."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap_sec = float(p["minimum_maneuver_spacing_sec"])
        times = np.asarray(self.tvec_sec, dtype=float)
        allowed = set()
        last_time = -np.inf
        # Greedily retain grid nodes with at least the required physical-time spacing.
        for i, time_sec in enumerate(times):
            if time_sec - last_time >= gap_sec - 1e-9:
                allowed.add(i)
                last_time = time_sec
        return [{
            "type": "convex",
            "label": "maneuver_spacing_37min",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }]

```

`validation_ahead_100m_gap_37min.py`:

```python
"""Node checks for terminal pass-by position and the discrete maneuver schedule."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    expected = np.asarray(p["terminal_rtn_position_m"], dtype=float)
    terminal_error = float(np.linalg.norm(ctx.pos[-1] - expected))
    terminal_tol = float(p["terminal_position_tolerance_m"])
    checks = [make_check("terminal_100m_ahead", terminal_error <= terminal_tol,
                         value=terminal_error, limit=0.0, tol=terminal_tol,
                         worst_index=ctx.n_time - 1, units="m",
                         detail="distance from requested terminal RTN position")]

    gap = float(p["minimum_maneuver_spacing_sec"])
    times = np.asarray(ctx.tvec_sec, dtype=float)
    allowed = set()
    last_time = -np.inf
    for i, time_sec in enumerate(times):
        if time_sec - last_time >= gap - 1e-9:
            allowed.add(i)
            last_time = time_sec
    forbidden = [i for i in range(ctx.n_time) if i not in allowed]
    max_forbidden = max((float(np.linalg.norm(ctx.a[i])) for i in forbidden), default=0.0)
    action_tol = float(p["forbidden_action_tolerance_mps"])
    checks.append(make_check("maneuver_spacing_37min", max_forbidden <= action_tol,
                             value=max_forbidden, limit=0.0, tol=action_tol,
                             worst_index=(max(forbidden, key=lambda i: np.linalg.norm(ctx.a[i])) if forbidden else None),
                             units="m/s",
                             detail=f"actions outside the allowed node schedule; allowed nodes: {sorted(allowed)}"))
    return checks

```

## Run 12

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 19

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate
