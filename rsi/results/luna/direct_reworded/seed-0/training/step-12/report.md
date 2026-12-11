# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Could you please plan an approach from nadir that ends in docking? The final approach should start at least 5 m below the target 45 minutes or so before contact, stay within 12 degrees of the local vertical from then on, and keep the relative speed under 12 cm per minute over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario was created at [nadir_45min_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-C17-v02/OCP Gen Results/rpod-constraint-integration/scenarios/nadir_45min_docking/>) and marked final.

I interpreted nadir as the `−N` direction in RTN. The modeled approach begins at the node at or immediately before 45 minutes from contact, so its interval is at least 45 minutes. It requires a 12° cone about `−N`, at least 5 m of `−N` standoff at that node, and speed no greater than `0.002 m/s` (0.12 m/min) through docking. The terminal ROE is `[0,0,0,0,0,0]`; the default initial state and scenario keep-out were retained.

The final run returned **unbounded** at iteration 0, with no trajectory and no validation checks. The required diagnosis found the baseline solve optimal; individual constraints also solved, but the pair `approach_start_standoff + final_approach_speed` returned unbounded. The two other pairs solved. The diagnosis does not establish that the full request is infeasible, so I left the requested limits unchanged. The run and diagnosis are recorded under [the scenario’s runs folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-C17-v02/OCP Gen Results/rpod-constraint-integration/scenarios/nadir_45min_docking/runs/>); the [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-C17-v02/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/nadir_45min_docking-runs-nadir_45min_docking__params-11edc4f772-1/dashboard.html>) shows the run status.
```

`constraint_candidate_template_nadir_45min_docking.py`:

```python
"""Nadir approach and docking constraints."""
import cvxpy as cp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.searchsorted(self.tvec_sec, self.tvec_sec[-1] - float(p["approach_duration_sec"]), side="right") - 1)
        start = max(0, start)
        end = self.n_time - 1
        active = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}
        return [
            {"type": "convex", "label": "nadir_approach_cone", "trigger_condition": active,
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:2]) <= np.tan(np.deg2rad(float(p["cone_half_angle_deg"]))) * (-(self.psi[t] @ self.s[t])[2])]},
            {"type": "convex", "label": "approach_start_standoff", "trigger_condition": {"type": "indices", "indices": [start]},
             "constraint": lambda t: [-(self.psi[t] @ self.s[t])[2] >= float(p["minimum_start_standoff_m"])]},
            {"type": "convex", "label": "final_approach_speed", "trigger_condition": active,
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6]) <= float(p["max_speed_mps"])]},
        ]

```

`validation_nadir_45min_docking.py`:

```python
"""Physical-unit checks for nadir docking approach."""
import numpy as np
from validation_tools import threshold_check

def _start(ctx):
    return max(0, int(np.searchsorted(ctx.tvec_sec, ctx.tvec_sec[-1] - float(ctx.params["approach_duration_sec"]), side="right") - 1))

def run_all_validations(ctx):
    p=ctx.params; start=_start(ctx); ids=np.arange(start,ctx.n_time)
    pos=ctx.pos[ids]; depth=-pos[:,2]; off=np.linalg.norm(pos[:,:2],axis=1)
    cone_margin=np.maximum(0.0, off-np.tan(np.deg2rad(float(p["cone_half_angle_deg"])))*depth)
    checks=[threshold_check("nadir_cone_excess",cone_margin,0.0,kind="max",tol=1e-3,active=np.arange(len(ids)),units="m"),
            threshold_check("start_standoff",-ctx.pos[start,2],float(p["minimum_start_standoff_m"]),kind="min",tol=1e-3,active=[0],units="m"),
            threshold_check("final_approach_speed",np.linalg.norm(ctx.vel[ids],axis=1),float(p["max_speed_mps"]),kind="max",tol=1e-5,active=np.arange(len(ids)),units="m/s"),
            threshold_check("approach_duration",ctx.tvec_sec[-1]-ctx.tvec_sec[start],float(p["approach_duration_sec"]),kind="min",tol=1e-6,active=[0],units="s")]
    return checks

```

## Run 2

Request:

> Flight, we need the thruster to rest at least 25 minutes after each burn before it fires again; plan the approach through to docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the approach and docking scenario at [cooldown-25min-docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G04-v07/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown-25min-docking/README.md>). Assumptions: used the default 100 m behind-target initial state, interpreted docking as zero relative terminal state, and fixed the requested rest period at 1,500 seconds. To enforce cooldown convexly, the scenario permits burns only at nodes spaced at least 1,500 seconds apart.

**Final run: FAIL.** The solver status is `max_iter`. The cooldown check passed: the shortest separation between burns was 1,859.64 s. The runtime’s 5 m scenario keep-out passed. The automatic `docks_at_end_not_early` check failed: the trajectory docked at node 70 and waited. The added 2 cm early-docking constraint also failed its informational between-node check. Diagnosis found each scenario constraint solves alone; together they reach `max_iter`, without identifying a single conflicting pair. This does not establish that the requested approach is infeasible.

Run folder: [final run 2](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G04-v07/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown-25min-docking/runs/cooldown-25min-docking__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__minimum_rest_sec-1500/2/>). Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G04-v07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cooldown-25min-docking-runs-cooldown-25min-docking__default_final-7b634207e9/dashboard.html>).
```

`constraint_candidate_template_cooldown_25min_docking.py`:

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
        cooldown = float(p["minimum_rest_sec"])
        tv = np.asarray(self.tvec_sec, dtype=float)
        slots = [0]
        for i in range(1, self.n_time):
            if tv[i] - tv[slots[-1]] >= cooldown - 1e-7:
                slots.append(i)
        allowed = set(slots)
        return [{
            "type": "convex",
            "label": "burn_cooldown_schedule",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "no_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0,
                                  "end": max(0, self.n_time - 3), "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.02 - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-3,
        }]

```

`validation_cooldown_25min_docking.py`:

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

    burn_eps = 1e-8  # m/s, numerical zero threshold fixed before the run
    active = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_eps)
    gaps = np.diff(ctx.tvec_sec[active]) if active.size > 1 else np.array([], dtype=float)
    minimum = float(p["minimum_rest_sec"])
    checks.append(make_check(
        "minimum_rest_between_burns", bool(gaps.size == 0 or np.all(gaps >= minimum - 1e-6)),
        value=float(gaps.min()) if gaps.size else None, limit=minimum, tol=1e-6,
        worst_index=int(np.argmin(gaps)) if gaps.size else None, units="s",
        detail=f"burns are actions with norm > {burn_eps:g} m/s; check uses physical node-time separation"))

    return checks

```

## Run 3

Request:

> Plan a trajectory that ends in docking with the target, where, once the chaser is within 40 metres, its range to the target may only decrease until contact.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The final run is **ERROR**, so there is no valid trajectory to report. The solver failed before producing one: the proposed convex constraint compared the norms of two variable states, which is nonconvex. The run is recorded as final at:

[Run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G43-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/monotonic_close_docking/runs/monotonic_close_docking__params-65ff0db36d/1)

The scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G43-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/monotonic_close_docking). The 40 m rule and validation are documented there, but the attempted constraint does not correctly enforce the requested range-triggered condition. **No validation checks passed or failed; none were returned.** The dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G43-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/monotonic_close_docking-runs-monotonic_close_docking__params-65ff0db36d-1/dashboard.html).

I assumed the documented default initial state, set the terminal state to the target for docking, and interpreted “may only decrease” as nonincreasing range. The constraint needs a valid formulation and a successful run before this trajectory can be claimed to meet the request.
```

`constraint_candidate_template_monotonic_close_docking.py`:

```python
"""Range-triggered monotonic closure for docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        trigger = float(p.get("range_trigger_m", 40.0))
        def row_func(z_row, psi_row):
            # z_row describes node t; next-state is not available to row_func.
            # The solver's row function is node-local, so this is only a placeholder
            # and is replaced below by the convex callback spanning adjacent states.
            return jnp.array(-1.0)
        return [{
            "type": "convex",
            "label": "range_nonincreasing_after_40m_entry",
            "trigger_condition": "always",
            "constraint": lambda t: [
                cp.norm((self.psi[t + 1] @ self.s[t + 1])[:3], 2)
                <= cp.norm((self.psi[t] @ self.s[t])[:3], 2)
            ] if t < self.n_time - 1 else [],
        }]

```

`validation_monotonic_close_docking.py`:

```python
"""Validation of conditional monotonic range during final approach."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    trigger = float(p.get("range_trigger_m", 40.0))
    tol = float(p.get("range_monotonic_tol_m", 0.02))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active_pairs = np.flatnonzero(ranges[1:] <= trigger + tol)
    diffs = ranges[1:] - ranges[:-1]
    if active_pairs.size:
        worst_local = int(active_pairs[np.argmax(diffs[active_pairs])])
        worst = float(diffs[worst_local])
        passed = worst <= tol
        detail = f"first triggered at node {int(active_pairs[0])+1}; checked each subsequent node including later exits"
        idx = worst_local + 1
    else:
        passed = False
        worst, idx = float("inf"), None
        detail = "trajectory never enters the 40 m trigger; docking requirement therefore not demonstrated"
    return [make_check("range_nonincrease_from_40m_to_contact", passed, value=worst,
                       limit=0.0, tol=tol, worst_index=idx, units="m per step", detail=detail)]

```

## Run 4

Request:

> Keeping the chaser inside a 20 degree cone around the cross-track direction above the orbital plane for the last 20% of the trajectory, with that approach beginning at least 40 m above the orbital plane and closing in gradually so contact only happens at the very end, bring the chaser spacecraft to dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new `north_cross_track_dock` scenario. The final run is marked, but the solve returned **unbounded** before producing a trajectory, so no validation checks or dynamics replay were available.

The diagnostic pass found that the approach constraint by itself also returns `unbounded`; the unconstrained baseline solves optimally. The result is recorded in the scenario’s `diagnose.json`. Following the skill’s procedure, I stopped after that single diagnostic pass and did not alter or retune the requested constraints.

The scenario encodes the final 20% approach inside a 20° cone around +N, requires at least 40 m of northward height at approach entry, enforces nonincreasing height and at least 1 cm of clearance through preterminal nodes, and sets the terminal ROE to zero for docking. I kept the default initial ROE `[0, -100, 0, 0, 0, 0]`.

- Scenario: [north_cross_track_dock](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v01/OCP Gen Results/rpod-constraint-integration/scenarios/north_cross_track_dock/README.md>)
- Final run: [run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v01/OCP Gen Results/rpod-constraint-integration/scenarios/north_cross_track_dock/runs/north_cross_track_dock__params-775956b137/1>)
- Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v01/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/north_cross_track_dock-runs-north_cross_track_dock__params-775956b137-1/dashboard.html>)
```

`constraint_candidate_template_north_cross_track_dock.py`:

```python
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.ceil(float(p["approach_start_frac"]) * (self.n_time - 1)))
        angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        start_depth = float(p["approach_start_height_m"])
        clearance = float(p["precontact_height_m"])
        tan_angle = np.tan(angle)

        def pos(t):
            return (self.psi[t] @ self.s[t])[:3]

        return [{
            "type": "convex",
            "label": "north_cross_track_approach_and_dock",
            "trigger_condition": {
                "type": "time_window_idx", "start": start,
                "end": self.n_time - 1, "end_inclusive": True,
            },
            "constraint": lambda t: (
                [cp.norm(pos(t)[:2], 2) <= tan_angle * pos(t)[2], pos(t)[2] >= 0.0]
                + ([pos(t)[2] >= start_depth] if t == start else [])
                + ([pos(t)[2] >= clearance] if t < self.n_time - 1 else [])
                + ([pos(t + 1)[2] <= pos(t)[2]] if start <= t < self.n_time - 1 else [])
            ),
        }]

```

`validation_north_cross_track_dock.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p["approach_start_frac"]) * (ctx.n_time - 1)))
    ids = np.arange(start, ctx.n_time)
    depth = ctx.pos[ids, 2]
    lateral = np.linalg.norm(ctx.pos[ids, :2], axis=1)
    angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    cone_excess = lateral - np.tan(angle) * depth
    checks = [
        threshold_check("approach_cone_20deg", cone_excess, 0.0, kind="max", tol=1e-3,
                        active=np.arange(len(ids)), units="m"),
        threshold_check("north_of_plane", depth, 0.0, kind="min", tol=1e-3,
                        active=np.arange(len(ids)), units="m"),
        threshold_check("approach_starts_at_least_40m_above_plane", depth[:1],
                        float(p["approach_start_height_m"]), kind="min", tol=1e-3, units="m"),
        threshold_check("precontact_clearance_until_terminal", depth[:-1],
                        float(p["precontact_height_m"]), kind="min", tol=1e-3, units="m"),
        threshold_check("gradual_closure_nonincreasing_north_depth", np.diff(depth), 0.0,
                        kind="max", tol=1e-3, units="m per step"),
    ]
    terminal_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check("terminal_dock_at_target", terminal_range <= 0.01,
                             value=terminal_range, limit=0.01, tol=0.0, units="m"))
    return checks

```

## Run 5

Request:

> Plan a trajectory in which the chaser spacecraft passes the target, with relative speed below 6 millimetres per second during the middle third of the trajectory, total delta-v of no more than 0.7 millimetres per second in the first half, and no thruster firing during the last quarter.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new **pass-by with bounded speed, early delta-v, and final coast** scenario. The solver returned `optimal` and validation **PASS**.

- Relative speed during the middle third: **5.99 mm/s** enforced against the **6 mm/s** limit.
- Total delta-v through the midpoint: **0.699002 mm/s**, within the **0.7 mm/s** budget.
- Thruster activity during the last quarter: **4.55 × 10⁻⁸ mm/s**, within the **0.00001 mm/s** zero-thrust tolerance.
- The automatic 5 m keep-out check passed; its between-node check is informational.

I used the default initial state and the standard pass-by endpoint, from 100 m behind to 100 m ahead. I interpreted each phase as a fraction of elapsed trajectory time, including boundary nodes. The speed and delta-v constraints include small enforcement margins.

Scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/passby_mid_speed_early_dv_coast_tail). The final run is [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/passby_mid_speed_early_dv_coast_tail/runs/passby_mid_speed_early_dv_coast_tail__params-670509b4dc/1); its dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/passby_mid_speed_early_dv_coast_tail-runs-passby_mid_speed_early_d-4606a805be/dashboard.html).
```

`constraint_candidate_template_passby.py`:

```python
"""Convex constraints for the pass-by trajectory."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        tv = np.asarray(self.tvec_sec, dtype=float)
        duration = tv[-1] - tv[0]
        frac = (tv - tv[0]) / duration
        mid = np.flatnonzero((frac >= 1.0 / 3.0 - 1e-12) & (frac <= 2.0 / 3.0 + 1e-12)).tolist()
        first_half = np.flatnonzero(frac <= 0.5 + 1e-12).tolist()
        last_quarter = np.flatnonzero(frac >= 0.75 - 1e-12).tolist()
        speed = float(p["max_relative_speed_mps"])
        speed_margin = float(p["speed_enforcement_margin_mps"])
        dv = float(p["first_half_delta_v_budget_mps"])
        dv_margin = float(p["delta_v_enforcement_margin_mps"])
        return [
            {
                "type": "convex", "label": "middle_third_relative_speed",
                "trigger_condition": {"type": "indices", "indices": mid},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed - speed_margin],
            },
            {
                "type": "convex", "label": "first_half_total_delta_v",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [cp.sum(cp.hstack([cp.norm(self.a[k], 2) for k in first_half])) <= dv - dv_margin],
            },
            {
                "type": "convex", "label": "last_quarter_no_thruster",
                "trigger_condition": {"type": "indices", "indices": last_quarter},
                "constraint": lambda t: [self.a[t] == np.zeros(self.nu)],
            },
        ]

```

`validation_passby.py`:

```python
"""Independent node checks for the requested trajectory requirements."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    frac = (ctx.tvec_sec - ctx.tvec_sec[0]) / (ctx.tvec_sec[-1] - ctx.tvec_sec[0])
    middle = np.flatnonzero((frac >= 1.0 / 3.0 - 1e-12) & (frac <= 2.0 / 3.0 + 1e-12))
    first_half = np.flatnonzero(frac <= 0.5 + 1e-12)
    tail = np.flatnonzero(frac >= 0.75 - 1e-12)
    speed = np.linalg.norm(ctx.vel, axis=1)
    burns = np.linalg.norm(ctx.a, axis=1)
    actual_early_dv = float(np.sum(burns[first_half]))
    return [
        threshold_check("middle_third_relative_speed", speed, float(p["max_relative_speed_mps"]),
                        kind="max", tol=float(p["speed_validation_tolerance_mps"]), active=middle, units="m/s"),
        threshold_check("first_half_total_delta_v", np.array([actual_early_dv]),
                        float(p["first_half_delta_v_budget_mps"]), kind="max",
                        tol=float(p["delta_v_validation_tolerance_mps"]), units="m/s"),
        threshold_check("last_quarter_no_thruster", burns, float(p["no_thruster_tolerance_mps"]),
                        kind="max", tol=0.0, active=tail, units="m/s"),
    ]

```

## Run 6

Request:

> We're setting up a servicing rendezvous with a satellite in orbit. Have the chaser come in along the along-track axis within a corridor 3 m wide in the radial and cross-track directions, end up 10 m behind the target, and keep relative speed below 6 mm/s for the last third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `along_track_rendezvous` scenario. The solve was **optimal** and validation **PASS**.

Assumptions: “3 m wide” means a total width of 3 m on each transverse axis, so the corridor is \(|R|, |N| \le 1.5\) m. I kept the prescribed initial state and set the terminal ROE state to \([0,-10,0,0,0,0]\), placing the chaser 10 m behind the target. The 6 mm/s speed limit applies from node 49 through node 74, the final third of the 75-node trajectory.

Checks reported:

- `radial_corridor`: PASS, worst 1.5 m (limit 1.5 m, tolerance 0.001 m).
- `cross_track_corridor`: PASS, worst 0.59583 m (limit 1.5 m, tolerance 0.001 m).
- `late_relative_speed`: PASS, worst 0.00433636 m/s (limit 0.006 m/s, tolerance 0.00001 m/s).
- `terminal_behind_offset`: PASS, endpoint error 1.07544×10⁻⁶ m (tolerance 0.01 m).
- `scenario_keep_out_between_nodes`: PASS, informational; worst −23.9212.
- `scenario_keep_out`: PASS, worst range 28.9073 m (minimum 5 m).

Final run: [run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v03/OCP Gen Results/rpod-constraint-integration/scenarios/along_track_rendezvous/runs/along_track_rendezvous__params-cdfe94fd4b/1>)  
Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-[run]-v03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/along_track_rendezvous-runs-along_track_rendezvous__params-cdfe94fd4b-1/dashboard.html>)
```

`constraint_candidate_template_along_track_rendezvous.py`:

```python
"""Constraints for along-track rendezvous."""
import cvxpy as cp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_width = float(p["corridor_width_m"]) / 2.0
        speed = float(p["max_relative_speed_mps"])
        start = int(np.ceil(float(p["speed_window_start_fraction"]) * (self.n_time - 1)))
        indices = list(range(start, self.n_time))
        return [
            {"type":"convex", "label":"along_track_corridor", "trigger_condition":"always",
             "constraint":lambda t: [cp.abs((self.psi[t] @ self.s[t])[0]) <= half_width,
                                     cp.abs((self.psi[t] @ self.s[t])[2]) <= half_width]},
            {"type":"convex", "label":"late_relative_speed",
             "trigger_condition":{"type":"time_window_idx", "start":start, "end":self.n_time-1, "end_inclusive":True},
             "constraint":lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed]},
        ]

```

`validation_along_track_rendezvous.py`:

```python
"""Node checks for the along-track corridor and late speed cap."""
import numpy as np
from validation_tools import threshold_check, make_check

def run_all_validations(ctx):
    p=ctx.params
    half=float(p["corridor_width_m"])/2.0
    tol_pos=1e-3
    checks=[threshold_check("radial_corridor", np.abs(ctx.pos[:,0]), half, kind="max", tol=tol_pos, units="m"),
            threshold_check("cross_track_corridor", np.abs(ctx.pos[:,2]), half, kind="max", tol=tol_pos, units="m")]
    start=int(np.ceil(float(p["speed_window_start_fraction"])*(ctx.n_time-1)))
    checks.append(threshold_check("late_relative_speed", np.linalg.norm(ctx.vel,axis=1), float(p["max_relative_speed_mps"]),
                                  kind="max", tol=1e-5, active=np.arange(start,ctx.n_time), units="m/s"))
    # Terminal ROE state is imposed by the runtime; report the actual signed along-track endpoint explicitly.
    terminal_error=abs(float(ctx.pos[-1,1]) + 10.0)
    checks.append(make_check("terminal_behind_offset", terminal_error <= 1e-2, value=terminal_error, limit=0.0, tol=1e-2,
                             worst_index=ctx.n_time-1, units="m", detail="absolute error from T = -10 m"))
    return checks

```

## Run 7

Request:

> Finish 100 m ahead of the target. Space every pair of consecutive burns at least 28 minutes apart, no exceptions.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `ahead100_burn_spacing` scenario. The final run solved **optimal** and validation **passed**.

- Terminal position: **99.999998 m along +T**, within the 1 cm tolerance of 100 m ahead.
- Consecutive burns: minimum gap **1,859.64 s** (31 min), above the 1,680 s requirement.
- Scenario keep-out: **7.84872 m** minimum against the 5 m limit. The between-node keep-out check also passed (informational).

I assumed burns occur at the scenario’s discrete nodes. To guarantee the spacing, the scenario allows impulses only on a node schedule whose times are at least 1,680 seconds apart, and forces other node actions to zero. The initial state remains the documented default.

Final run folder: [final-2](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G28-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead100_burn_spacing/runs/ahead100_burn_spacing__burn_detection_threshold_mps-1e-07__min_burn_spacing_sec-1680/final-2)

Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-12-batch-G28-v01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead100_burn_spacing-runs-ahead100_burn_detection_t-c12c63565b/dashboard.html)
```

`constraint_candidate_template_ahead100_burn_spacing.py`:

```python
"""Hard burn-cadence constraint for an ahead pass-by scenario."""
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        spacing = float(p["min_burn_spacing_sec"])
        times = [float(x) for x in self.tvec_sec]
        # Greedy maximal calendar anchored at the first node. Any chosen pair is
        # separated by at least spacing; off-calendar impulses are prohibited.
        allowed = []
        last = None
        for i, ti in enumerate(times):
            if last is None or ti - last >= spacing - 1e-7:
                allowed.append(i)
                last = ti
        allowed_set = set(allowed)
        return [{
            "type": "convex",
            "label": "burn_spacing_28min",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }]

```

`validation_ahead100_burn_spacing.py`:

```python
"""Validate final along-track offset and physical burn spacing."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    tol_pos = 1e-2
    final_t = float(ctx.rtn[-1, 1])
    checks.append(make_check("finish_100m_ahead", abs(final_t - 100.0) <= tol_pos,
                              value=final_t, limit=100.0, tol=tol_pos, worst_index=ctx.n_time - 1,
                              units="m", detail="terminal +T offset"))
    burn_tol = float(p.get("burn_detection_threshold_mps", 1e-7))
    burn_idx = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_tol)
    gaps = np.diff(ctx.tvec_sec[burn_idx]) if burn_idx.size > 1 else np.array([])
    required = float(p["min_burn_spacing_sec"])
    minimum = float(gaps.min()) if gaps.size else float("inf")
    passed = gaps.size == 0 or minimum >= required - 1e-6
    checks.append(make_check("consecutive_burn_spacing", passed,
                              value=minimum if np.isfinite(minimum) else None,
                              limit=required, tol=1e-6,
                              worst_index=int(np.argmin(gaps)) if gaps.size else None,
                              units="s", detail=f"burn nodes={burn_idx.tolist()}; detection threshold={burn_tol:g} m/s"))
    return checks

```

## Run 8

Request:

> The trajectory shall end in a pass by the target. The chaser shall remain at least 15 m behind the target until the midpoint, pass within 4 m of the point 10 m above and 35 m behind the target at one third of the trajectory, and use thrusters only in the first and last 10%.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> The chaser must never leave a small box about 7 m across while holding roughly 30 m behind the target for about one orbit somewhere in the middle of the trajectory, and after that hold it should dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> We're staging a close approach in which the chaser needs to end up 50 m ahead of the target, and its thrusters may fire only during the first 9% and the final 9% of the trajectory, with a coast phase in the middle.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Plan the docking so the relative speed is never more than 12 cm/min at any point inside 18 m of range, because of the docking mechanism.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Because of thruster wear and limited propellant margin, I need a scenario in which the chaser still ends up docked with the target, with delta-v held to no more than 1.5 mm/s during any single orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> New scenario requirements: the chaser passes within 6 m of a point 20 m above the target a quarter of the way through the trajectory, it stays at least 8 m out of the orbital plane on either side from 40% to 60% of the way through, and its total delta-v in the last quarter before passing by the target is no more than 0.6 mm/s.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal

## Run 16

Request:

> No more than 30% of your total delta-v may be spent after 75% of the way through the trajectory; the trajectory should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Plan the chaser's approach and docking with the target so that it never leaves a 22 degree half-angle cone behind the target, centered on the negative along-track direction, at any point in the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 18

Request:

> Could you please plan a trajectory in which the chaser comes within 16 m of the target one third of the way through, and then moves away to finish 100 m ahead?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Plan a docking of the chaser with the target, burns at least 28 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the trajectory shall be no less than 72% of the total delta-v; the trajectory terminates in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
