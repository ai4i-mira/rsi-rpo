# Report

9 failed runs and 10 passing runs, 7 of them shown short.

## Run 1

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T01 (keep-out zone): missed by 2.32 m
- T01 (keep-out zone): missed by 1.51 m

Agent's final message:

```
## Result

The final run is marked final, but **validation failed**. The trajectory came within **9.67882 m of the target** (step 44) and **10.4926 m of the satellite** (step 46), below the requested 15 m clearance.

I interpreted “ahead” as +T and “above” as +R in RTN, placing the satellite at `[8, 25, 0] m`. Both 15 m keep-outs were active throughout the trajectory. I used a 15.01 m solver threshold to account for soft enforcement and a fixed 1 mm validation tolerance. The pass-by endpoint and initial state were the documented defaults.

The final run folder is [runs/satellite_pass_15m-f46bec3e/1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-C02/OCP Gen Results/rpod-constraint-integration/scenarios/satellite_pass_15m/runs/satellite_pass_15m-f46bec3e/1>). Its dashboard is [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-C02/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/satellite_pass_15m-runs-satellite_pass_15m-f46bec3e-1/dashboard.html>).

## Checks from the final run

- **FAIL** `target_clearance`: 9.67882 m; limit 15 m, tolerance 0.001 m.
- **FAIL** `satellite_clearance`: 10.4926 m; limit 15 m, tolerance 0.001 m.
- **INFO** `target_keep_out_between_nodes`: worst residual 14.3785; limit 0, tolerance 0.001.
- **INFO** `satellite_keep_out_between_nodes`: worst residual 14.7987; limit 0, tolerance 0.001.
- **INFO** `scenario_keep_out_between_nodes`: worst residual −4.27395; limit 0, tolerance 0.001.
- **OK** `scenario_keep_out`: 9.67882 m; minimum 5 m through step 59.

Solver status was `max_w` after 29 iterations. The prescribed diagnosis found that the full constraint set did not converge to the required clearances. Its report says removing either requested keep-out allows the remaining checks to pass, indicating the two keep-outs conflict under this setup. The diagnostic also reported `stopped_unbounded` for several comparison variants, so this is evidence of a solve/convergence problem rather than proof that the geometric requirement is infeasible.

Scenario definition and assumptions are recorded in [README.md](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-C02/OCP Gen Results/rpod-constraint-integration/scenarios/satellite_pass_15m/README.md>).
```

`constraint_candidate_template_satellite_pass_15m.py`:

```python
"""Keep-out constraints for target and dead satellite."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r = float(p["keep_out_radius_m"]) + float(p["solver_margin_m"])
        sat = jnp.asarray(p["satellite_center_rtn_m"])
        target = jnp.zeros(3)
        def sphere(center, label):
            return {"type": "non-convex", "label": label, "trigger_condition": "always",
                    "row_func": lambda z_row, psi_row: r - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] - center) ** 2 + 1e-8),
                    "tol": 1e-3}
        return [sphere(target, "target_keep_out"), sphere(sat, "satellite_keep_out")]

```

`validation_satellite_pass_15m.py`:

```python
"""Node validation for requested object clearances."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["keep_out_radius_m"])
    tol = float(p["validation_tol_m"])
    d_target = np.linalg.norm(ctx.pos, axis=1)
    d_sat = np.linalg.norm(ctx.pos - np.asarray(p["satellite_center_rtn_m"]), axis=1)
    return [
        threshold_check("target_clearance", d_target, radius, kind="min", tol=tol, units="m"),
        threshold_check("satellite_clearance", d_sat, radius, kind="min", tol=tol, units="m"),
    ]

```

## Run 2

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the chaser reaches the target too early and waits there

Agent's final message:

```
The scenario’s final run is **FAIL**. The thruster cooldown and docking requirement were represented, but the solver did not satisfy them together.

- **Assumption:** I kept the documented initial state and used zero terminal ROE for docking. Since the solver works at discrete nodes, I approximated the 20-minute cooldown by restricting burns to scheduled nodes at least 1,200 seconds apart.
- **Final run:** `cooldown_docking-b12588f5/2`
- **Solve:** `stopped_unbounded` after 39 iterations.

Checks from the final run:

- `burn_cooldown`: **FAIL** — shortest gap 371.928 s; required 1,200 s.
- `no_early_docking`: **FAIL** — range was 0.000292169 m at step 72; required at least 0.01 m through the approach window.
- `docks_at_end_not_early`: **FAIL** — docking began at step 72, too early.
- `terminal_docking_position`: **PASS** — 5.50242×10⁻⁶ m.
- `terminal_docking_speed`: **PASS** — 6.92237×10⁻¹⁰ m/s.
- `scenario_keep_out`: **PASS** — minimum 21.36 m against a 5 m limit.
- `no_early_docking_between_nodes` and `scenario_keep_out_between_nodes`: **PASS**, informational.

The required diagnostic found that removing the burn schedule lets the remaining constraints pass; with only the burn schedule, the early-docking check fails. It reports the schedule as conflicting with the other constraints. Per the scenario workflow, I stopped after that diagnosis rather than tuning the schedule.

Dashboard: [final run dashboard](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-C20/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cooldown_docking-runs-cooldown_docking-b12588f5-2/dashboard.html)
```

`constraint_candidate_template_cooldown_docking.py`:

```python
"""Discrete burn opportunities and a short terminal approach window."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p.get("cooldown_sec", 1200.0))
        times = np.asarray(self.tvec_sec, dtype=float)
        eligible = []
        last_time = -np.inf
        for i, ti in enumerate(times):
            if ti - last_time >= cooldown - 1e-9:
                eligible.append(i)
                last_time = ti
        eligible_set = set(eligible)
        candidates = [{
            "type": "convex",
            "label": "burn_cooldown_schedule",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in eligible_set else [cp.norm(self.a[t], 2) <= 0.0],
        }]
        # Stay at least 1.1 cm away through n_time-3; the terminal approach then
        # has the last two nodes available for docking, matching the runner check.
        approach_end = max(0, self.n_time - 3)
        candidates.append({
            "type": "non-convex",
            "label": "no_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": approach_end, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.011 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-4,
        })
        return candidates

```

`validation_cooldown_docking.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    cooldown = float(ctx.params.get("cooldown_sec", 1200.0))
    burn_tol = 1e-7  # m/s: ignore solver roundoff, still far below meaningful burns
    magnitudes = np.linalg.norm(np.asarray(ctx.a), axis=1)
    burn_idx = np.flatnonzero(magnitudes > burn_tol)
    gaps = np.diff(np.asarray(ctx.tvec_sec)[burn_idx]) if len(burn_idx) > 1 else np.array([])
    min_gap = float(np.min(gaps)) if len(gaps) else None
    checks = [make_check(
        "burn_cooldown", min_gap is None or min_gap >= cooldown - 1e-6,
        value=min_gap, limit=cooldown, tol=1e-6,
        worst_index=int(np.argmin(gaps)) if len(gaps) else None,
        units="s", detail=f"burn nodes={burn_idx.tolist()}; burn threshold={burn_tol:g} m/s",
    )]
    approach_end = max(0, ctx.n_time - 3)
    early_range = np.linalg.norm(ctx.pos[:approach_end + 1], axis=1)
    min_early = float(np.min(early_range))
    checks.append(make_check(
        "no_early_docking", min_early >= 0.01 - 5e-4,
        value=min_early, limit=0.01, tol=5e-4,
        worst_index=int(np.argmin(early_range)), units="m",
    ))
    terminal_range = float(np.linalg.norm(ctx.pos[-1]))
    terminal_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("terminal_docking_position", terminal_range <= 0.01 + 1e-3,
                             value=terminal_range, limit=0.01, tol=1e-3, units="m"))
    checks.append(make_check("terminal_docking_speed", terminal_speed <= 1e-3 + 1e-5,
                             value=terminal_speed, limit=1e-3, tol=1e-5, units="m/s"))
    return checks

```

## Run 3

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 107 deg

Agent's final message:

```
Created the `forward_camera_60m` scenario. It enforces the +T camera cone with a 30° half-angle at every node within 60 m, and uses docking as the terminal state. The initial state remains the prescribed default. I treated “around 60 m in” as activation at `range <= 60 m`, because no different boundary was specified.

**Final run:** [run folder](</abs/path>)  
`~/rpod-wt\si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-C22\OCP Gen Results\rpod-constraint-integration\scenarios\forward_camera_60m\runs\forward_camera_60m-5777a3af\1`

Solve status was `max_iter` after 50 iterations; validation **FAIL**.

- `forward_camera_visibility`: **FAIL** — worst residual 41.3761 m at step 3, range 37.5169 m; limit 0 m, tolerance 0.001 m.
- `forward_camera_visibility_between_nodes`: informational — worst residual 55.3803 m.
- `scenario_keep_out_between_nodes`: informational — worst residual −4.1737 m.
- `scenario_keep_out`: **PASS** — closest active node was 9.18229 m; minimum 5 m.
- `docks_at_end_not_early`: **PASS** — no early docking nodes.

The diagnosis found the camera visibility constraint also fails in the unconstrained baseline, while enabling it alone reaches `max_iter`. This indicates the chosen trajectory does not satisfy the requested visibility window; the constraint was not weakened. The run is marked final. Dashboard: [dashboard.html](</abs/path>)  
`~/rpod-wt\si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-C22\OCP Gen Results\rpod-constraint-integration\dashboards\scenarios\forward_camera_60m-runs-forward_camera_60m-5777a3af-1\dashboard.html`
```

`constraint_candidate_template_forward_camera_60m.py`:

```python
"""Forward camera visibility constraint."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        activation_range = float(p["camera_activation_range_m"])
        half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
        tangent = float(np.tan(half_angle))

        def camera_residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            radial, along_track, normal = position[0], position[1], position[2]
            range_m = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            lateral = jnp.sqrt(radial ** 2 + normal ** 2 + 1e-8)
            cone_residual = jnp.maximum(lateral - tangent * along_track, -along_track)
            return jnp.where(range_m <= activation_range, cone_residual, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_camera_visibility",
            "trigger_condition": "always",
            "row_func": camera_residual,
            "inactive_con_value": -1.0,
            "tol": float(p["camera_constraint_tol_m"]),
        }]

```

`validation_forward_camera_60m.py`:

```python
"""Independent node validation for forward camera visibility."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    activation_range = float(p["camera_activation_range_m"])
    tangent = np.tan(np.deg2rad(float(p["camera_half_angle_deg"])))
    tol = float(p["camera_constraint_tol_m"])
    r, t, n = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = ranges <= activation_range
    residual = np.maximum(np.hypot(r, n) - tangent * t, -t)
    if np.any(active):
        idxs = np.flatnonzero(active)
        worst_local = int(np.argmax(residual[active]))
        worst_idx = int(idxs[worst_local])
        worst = float(residual[worst_idx])
        passed = bool(worst <= tol)
        detail = f"checked {len(idxs)} nodes with range <= {activation_range:g} m; worst at range {ranges[worst_idx]:.6g} m"
    else:
        worst_idx, worst, passed = None, None, False
        detail = f"no trajectory nodes entered the {activation_range:g} m activation range"
    return [make_check("forward_camera_visibility", passed, value=worst, limit=0.0, tol=tol,
                       worst_index=worst_idx, units="m", detail=detail)]

```

## Run 4

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t complete the scenario. The skill’s documented API supports constraints on individual states, but “range must only decrease” is a condition on *pairs of consecutive states*. Its convex form, `||r[t+1]|| <= ||r[t]||`, is nonconvex, and the documented nonconvex `row_func` only receives one state at a time. I couldn’t express the requested condition faithfully using that API, so I did not create or run a scenario that might falsely claim to enforce it.
```

## Run 5

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 4.78 mm/s

Agent's final message:

```
Docking plan created and solved successfully. The trajectory ends at the target, and the solver reports **PASS**.

The constraint is `||v||₂ ≤ 0.15 m/s` whenever `||r||₂ ≤ 20 m`, with equality at 20 m treated as inside. To account for soft enforcement, the solver targets 0.149 m/s; validation checks the requested 0.15 m/s limit with a 0.0001 m/s tolerance. I used the skill’s default initial state and set the final state to the target.

All reported checks passed:

- Speed cap: worst **0.00727701 m/s** at step 52, limit 0.15 m/s.
- Speed cap between nodes: **−0.141676** (informational).
- Scenario keep-out between nodes: **−7.18276** (informational).
- Scenario keep-out: minimum **12.1927 m**, required 5 m.
- No early docking detected.

The final run is in [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-G11/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/docking_speed_cap_20m/runs/docking_speed_cap_20m-379f867b/1), with its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-G11/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/docking_speed_cap_20m-runs-docking_speed_cap_20m-379f867b-1/dashboard.html).
```

`constraint_candidate_template_docking_speed_cap_20m.py`:

```python
"""Range-gated docking speed constraint."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_limit = float(p["range_limit_m"])
        max_speed = float(p["max_speed_mps"])
        enforcement_speed = float(p["enforcement_speed_mps"])
        inactive = float(p["inactive_residual_mps"])

        def residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            range_m = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            speed_mps = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            return jnp.where(range_m <= range_limit, speed_mps - enforcement_speed, -inactive)

        return [{
            "type": "non-convex",
            "label": "speed_cap_inside_20m",
            "trigger_condition": "always",
            "row_func": residual,
            "coast": True,
            "tol": float(p["solver_residual_tol_mps"]),
        }]

```

`validation_docking_speed_cap_20m.py`:

```python
"""Independent check of the requested range-gated speed cap at nodes."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_m = np.linalg.norm(ctx.pos, axis=1)
    speed_mps = np.linalg.norm(ctx.vel, axis=1)
    active = np.flatnonzero(range_m <= float(p["range_limit_m"]))
    return [threshold_check(
        "speed_cap_inside_20m", speed_mps, float(p["max_speed_mps"]),
        kind="max", tol=float(p["validation_tol_mps"]), active=active,
        units="m/s",
    )]

```

## Run 6

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the new **dock with 31-minute burn separation** scenario. The final state is zero ROE (the target), with the required default initial state. To express burn spacing through the available per-node constraint API, I used burn opportunities at least 1,860 seconds apart and fixed other actions to zero. A burn event for validation is an action above `1e-6 m/s`.

The final run is **FAIL** (`max_iter`, 50 iterations), and is marked final. The burn-spacing check passed, but the chaser docked too early:

- `minimum_burn_separation`: **PASS**, closest burn-event gap 2,231.57 s.
- `preterminal_standoff`: **FAIL**, 3.1×10⁻⁶ m at step 72; limit 0.011 m.
- `terminal_standoff_until_final_approach_between_nodes`: **PASS** (informational).
- `scenario_keep_out_between_nodes`: **PASS** (informational).
- `scenario_keep_out`: **PASS**, closest distance 7.43 m; limit 5 m.
- `docks_at_end_not_early`: **FAIL**, docked from step 72.

Diagnosis found that the conservative burn-opportunity schedule conflicts with the preterminal standoff: the schedule alone still fails that check, while removing the schedule lets the standoff case solve. This does not establish that the original 31-minute requirement is infeasible; the chosen schedule limits burn timing more than that requirement alone.

Scenario files are in [dock_31min_burn_spacing](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_31min_burn_spacing/README.md>). The marked run is [run 1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_31min_burn_spacing/runs/dock_31min_burn_spacing-b981a7b0/1/report.json>); its dashboard is [here](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-G13/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_31min_burn_spacing-runs-dock_31min_burn_spacing-b981a7b0-1/dashboard.html>).
```

`constraint_candidate_template_dock_31min_burn_spacing.py`:

```python
"""Docking scenario with discrete burn opportunities at least 31 minutes apart."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        minimum_gap_sec = float(p["minimum_burn_separation_sec"])
        times = self.tvec_sec

        # The documented candidate interface is per-node. Enforce the burn schedule
        # with exact zero-action constraints outside a greedy sequence of eligible nodes.
        eligible = set()
        next_time = float(times[0])
        for t, time_sec in enumerate(times):
            if float(time_sec) + 1e-9 >= next_time:
                eligible.add(t)
                next_time = float(time_sec) + minimum_gap_sec

        return [{
            "type": "convex",
            "label": "burn_opportunity_schedule",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in eligible else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "terminal_standoff_until_final_approach",
            "trigger_condition": {
                "type": "time_window_idx", "start": 0,
                "end": max(0, self.n_time - 3), "end_inclusive": True,
            },
            "row_func": lambda z_row, psi_row: (
                float(p["preterminal_standoff_radius_m"])
                - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
            ),
            "tol": 1e-3,
        }]

```

`validation_dock_31min_burn_spacing.py`:

```python
"""Validation for the dock and burn-separation requirements."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    gap = float(p["minimum_burn_separation_sec"])
    threshold = float(p["burn_event_threshold_mps"])
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    events = np.flatnonzero(magnitudes > threshold)
    if len(events) < 2:
        closest_gap = float("inf")
        passed = True
        pair = None
    else:
        gaps = np.diff(ctx.tvec_sec[events])
        j = int(np.argmin(gaps))
        closest_gap = float(gaps[j])
        passed = bool(closest_gap >= gap - 1e-6)
        pair = (int(events[j]), int(events[j + 1]))
    detail = f"burn events use ||a|| > {threshold:g} m/s; event nodes={events.tolist()}"
    if pair is not None:
        detail += f"; closest pair={pair}"
    return [make_check(
        "minimum_burn_separation", passed, value=closest_gap, limit=gap,
        tol=1e-6, units="s", detail=detail,
    ), make_check(
        "preterminal_standoff",
        bool(np.all(np.linalg.norm(ctx.pos[:ctx.n_time - 2], axis=1) >= float(p["preterminal_standoff_radius_m"]) - 1e-3)),
        value=float(np.min(np.linalg.norm(ctx.pos[:ctx.n_time - 2], axis=1))),
        limit=float(p["preterminal_standoff_radius_m"]), tol=1e-3, units="m",
        worst_index=int(np.argmin(np.linalg.norm(ctx.pos[:ctx.n_time - 2], axis=1))),
    )]

```

## Run 7

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The batch did not produce a valid docking plan. The final run is **FAIL** with solver status `unbounded`; it returned no trajectory, so there are no validation checks to report. The run is recorded under `OCP Gen Results/rpod-constraint-integration/scenarios/monotone_dock_60m/runs/monotone_dock_60m-857816f7/1/`.

I assumed the default initial ROE and set the terminal ROE to zero for docking. The attempted constraint used a convex approximation across every interval, but the run’s warm start found it infeasible. More fundamentally, this scenario interface does not provide a documented way to constrain the range difference between adjacent nodes while activating that constraint based on the current range. The attempted approximation does not faithfully implement your 60 m condition, so I can’t present it as a completed plan.

The scenario files and failed run are retained at [monotone_dock_60m](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-G27/OCP Gen Results/rpod-constraint-integration/scenarios/monotone_dock_60m/README.md>).
```

`constraint_candidate_template_monotone_dock_60m.py`:

```python
"""Scenario SCP constraints."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        margin = float(p["range_decrease_margin_m"])
        # Convex inner approximation to strict range decrease. The unit directions are
        # fixed per interval from the prescribed initial-to-terminal line of approach.
        def constraints(t):
            if t >= self.n_time - 1:
                return []
            psi0 = self.psi[t]
            psi1 = self.psi[t + 1]
            r0_ref = np.asarray(psi0) @ np.asarray(self.s[t].value if self.s[t].value is not None else np.zeros(self.nx))
            r1_ref = np.asarray(psi1) @ np.asarray(self.s[t + 1].value if self.s[t + 1].value is not None else np.zeros(self.nx))
            delta = r1_ref[:3] - r0_ref[:3]
            u = delta / np.linalg.norm(delta) if np.linalg.norm(delta) > 1e-8 else np.array([0.0, 1.0, 0.0])
            # Fix approach direction to the nominal initial position radial direction.
            # A fixed vector still provides a valid convex sufficient condition only when
            # aligned with current range; use the reference current position instead.
            norm0 = np.linalg.norm(r0_ref[:3])
            u0 = r0_ref[:3] / norm0 if norm0 > 1e-8 else np.array([0.0, -1.0, 0.0])
            return [cp.norm(psi1[:3, :] @ self.s[t + 1]) <= u0 @ (psi0[:3, :] @ self.s[t]) - margin]
        return [{"type": "convex", "label": "range_decreases_each_node", "constraint": constraints}]

```

`validation_monotone_dock_60m.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    ranges = np.linalg.norm(ctx.pos, axis=1)
    margin = float(ctx.params["range_decrease_margin_m"])
    tol = float(ctx.params["range_tol_m"])
    # The optimizer's convex sufficient condition is stronger; independently check
    # the stated property after entering the requested radius.
    checks = []
    violations = []
    for k in range(ctx.n_time - 1):
        if ranges[k] <= float(ctx.params["entry_range_m"]):
            violations.append(ranges[k + 1] - ranges[k])
    vals = np.asarray(violations) if violations else np.asarray([0.0])
    checks.append(threshold_check("strict_range_decrease_inside_60m", vals, -tol, kind="max", tol=0.0, units="m"))
    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t complete the scenario or run it. The skill’s prescribed delta-v share method needs a convex callback that adds one whole-trajectory constraint, but the scenario API and templates expose only per-step convex constraints and non-convex row functions. No callback hook is documented, and the runtime materializer doesn’t expose one. Implementing this through a runtime change would violate the skill’s guardrails.

I made no scenario files and ran no solve. The assumption about “50% onward” remains the second half by elapsed trajectory time.
```

## Run 9

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I read the required skill and its scenario API. This repository has the solver and templates, but no scenario results or baseline trajectory. The skill’s prescribed method for enforcing the 70% burn share needs early burn directions from a baseline trajectory, so I can’t responsibly create the final constraint or run a valid dock solve without first generating that baseline.

Assumption: “before the 50% point” means burns at or before the trajectory midpoint; the terminal ROE should be `[0, 0, 0, 0, 0, 0]` to dock with the target. I haven’t written scenario files or run the solver yet.
```

## Run 10

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran **`chaser_50m_ahead_late_dv40`**. The assumption is that “50 m ahead” means a terminal along-track position of +50 m relative to the target. The default initial state is retained.

The late delta-v window starts at node 56, the first node at or after 75% of the 75-node trajectory. The solver uses a conservative convex share constraint based on fixed burn directions from a baseline run; the validator checks the requested share directly using burn norms.

**Final run: PASS, optimal.** All checks passed:

- Terminal along-track position: **50.000001 m** (limit 50 m; tolerance 0.02 m).
- Late delta-v share: **39.43%** (limit 40%; tolerance 0.001 percentage points).
- Scenario keep-out: **5.049 m minimum** (limit 5 m).
- Keep-out between nodes: **0.000715**; informational check, as reported by the runner.

The final run is recorded at `scenarios/chaser_50m_ahead_late_dv40/runs/chaser_50m_ahead_late_dv40-5144a0cd/2/`. The scenario dashboard is [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-G32/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/chaser_50m_ahead_late_dv40/dashboard.html).
```

`constraint_candidate_template_chaser_50m_ahead_late_dv40.py`:

```python
"""Scenario constraints for the 50 m pass-by and late delta-v share."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        dirs = np.asarray(p["baseline_early_burn_directions"], dtype=float)
        late_start = int(p["late_start_idx"])
        k_share = float(p["late_dv_share_max"])
        margin = float(p["delta_v_share_margin"])
        # late/whole <= q implies late <= q/(1-q) * early. The tightened q
        # reserves a small margin because the convex direction projection is conservative.
        q = k_share - margin
        ratio = q / (1.0 - q)
        def share_constraint(t):
            if t != 0:
                return []
            early_projected = cp.sum([dirs[i] @ self.a[i] for i in range(min(late_start, len(dirs)))])
            late_norm = cp.sum([cp.norm(self.a[i], 2) for i in range(late_start, self.n_time)])
            return [late_norm <= ratio * early_projected]
        return [{
            "type": "convex", "label": "late_delta_v_share",
            "constraint": share_constraint,
        }]


```

`validation_chaser_50m_ahead_late_dv40.py`:

```python
"""Direct checks of the terminal along-track offset and late delta-v share."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p=ctx.params; checks=[]
    ahead=float(ctx.pos[-1,1]); target=float(p["terminal_along_track_m"]); tol_pos=0.02
    checks.append(make_check("terminal_ahead_50m", abs(ahead-target)<=tol_pos, value=ahead, limit=target, tol=tol_pos, worst_index=ctx.n_time-1, units="m", detail="terminal RTN along-track position"))
    start=int(p["late_start_idx"]); magnitudes=np.linalg.norm(ctx.a,axis=1); total=float(np.sum(magnitudes)); late=float(np.sum(magnitudes[start:]))
    share=late/max(total,1e-12); limit=float(p["late_dv_share_max"]); tol_share=1e-5
    checks.append(make_check("late_delta_v_share", share<=limit+tol_share, value=share, limit=limit, tol=tol_share, worst_index=start, units="fraction", detail=f"late delta-v {late:.8g} m/s of total {total:.8g} m/s; late begins at node {start}"))
    return checks

```

## Run 11

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran **`passby_early_delta_v_1mms`**. The scenario keeps the default pass-by states and limits the sum of burn magnitudes during the first half of elapsed trajectory time to **0.001 m/s (1 mm/s)**.

The final run solved optimally in 2 iterations and passed validation:

- `early_total_delta_v`: 0.000999999 m/s, limit 0.001 m/s (tolerance 1e-6)
- `scenario_keep_out`: 12.0824 m, minimum 5 m
- `scenario_keep_out_between_nodes`: −7.02658, informational

The first half uses nodes with time at or before 50% of the horizon. The scenario-wide 5 m keep-out remains active through 80% of the trajectory.

- Scenario files: [scenario folder](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/passby_early_delta_v_1mms)
- Final run: [run folder](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/passby_early_delta_v_1mms/runs/passby_early_delta_v_1mms-77d1bc2b/2)
- Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/passby_early_delta_v_1mms-runs-passby_early_delta_v_1mms-77d1bc2b-2/dashboard.html)

Assumption: “first half” means the first 50% of elapsed trajectory time; the standard initial and terminal states define the pass-by.
```

`constraint_candidate_template_passby_early_delta_v_1mms.py`:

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
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        Read thresholds and windows from p instead of hardcoding them, e.g.
            MAX_SPEED = float(p.get("max_speed_mps", 0.1))
        """
        cap = float(p["early_delta_v_limit_mps"])
        half_time = float(self.tvec_sec[-1]) * float(p["early_fraction"])
        early = [i for i, ti in enumerate(self.tvec_sec) if ti <= half_time]
        # A single convex aggregate constraint: total impulse magnitude over the
        # first half of elapsed trajectory time.
        return [{
            "type": "convex",
            "label": "early_total_delta_v",
            "trigger_condition": {"type": "indices", "indices": [0]},
            "constraint": lambda t: [sum(cp.norm(self.a[i], 2) for i in early) <= cap],
        }]

```

`validation_passby_early_delta_v_1mms.py`:

```python
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p=ctx.params
    active=np.flatnonzero(ctx.tvec_sec <= float(ctx.tvec_sec[-1])*float(p["early_fraction"]) + 1e-8)
    total=float(np.linalg.norm(ctx.a[active],axis=1).sum())
    return [threshold_check("early_total_delta_v", [total], float(p["early_delta_v_limit_mps"]), kind="max", tol=1e-6, units="m/s")]

```

## Run 12

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran **`ahead_50m_burn_window`**. The chaser starts at the default state 100 m behind the target and ends at +50 m along-track, with zero thrust at interior action nodes. I treated “first and last 10%” as `ceil(10% × n_time)` action nodes at each end; the window fraction is parameterized.

The final run **passed** with solver status `optimal`. The interior-thrust check passed (worst burn `2.92475e-13 m/s` against a `1e-9 m/s` tolerance), as did the scenario keep-out check (`6.03562 m` minimum against `5 m`). The between-nodes keep-out check also passed and is informational.

Run folder: [final run](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_50m_burn_window/runs/ahead_50m_burn_window-34a9920a/1>)

Dashboard: [scenario run dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-4-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead_50m_burn_window-runs-ahead_50m_burn_window-34a9920a-1/dashboard.html>)
```

`constraint_candidate_template_ahead_50m_burn_window.py`:

```python
"""SCP constraints for a 50 m ahead pass with thrust only at trajectory ends."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        fraction = float(p.get("burn_window_fraction", 0.10))
        edge_nodes = max(1, int(np.ceil(fraction * self.n_time)))
        interior_start = edge_nodes
        interior_end = self.n_time - edge_nodes - 1
        return [{
            "type": "convex",
            "label": "coast_between_burn_windows",
            "trigger_condition": {"type": "time_window_idx", "start": interior_start,
                                  "end": interior_end, "end_inclusive": True},
            "constraint": lambda t: [self.a[t] == 0],
        }]

```

`validation_ahead_50m_burn_window.py`:

```python
"""Validate zero thrust throughout the interior coast window."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    fraction = float(p.get("burn_window_fraction", 0.10))
    edge_nodes = max(1, int(np.ceil(fraction * ctx.n_time)))
    start, end = edge_nodes, ctx.n_time - edge_nodes - 1
    active = np.arange(start, end + 1) if end >= start else np.array([], dtype=int)
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    peak = float(np.max(magnitudes[active])) if active.size else 0.0
    idx = int(active[np.argmax(magnitudes[active])]) if active.size else None
    return [make_check("interior_thrust_zero", peak <= 1e-9, value=peak, limit=0.0,
                       tol=1e-9, worst_index=idx, units="m/s",
                       detail=f"zero thrust at action nodes {start}..{end}")]

```

## Run 13

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 15

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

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

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
