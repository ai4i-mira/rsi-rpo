# Report

10 failed runs and 10 passing runs, 7 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 1.64 m

Agent's final message:

```
The final scenario run passed with an optimal solve in 12 iterations.

- **Constraint:** Keep at least 3 m from a rectangular array sheet with half-length 20 m along T and half-width 5 m along N. It is active throughout the pass, including coast segments.
- **Assumptions:** “A few metres” means 3 m. The array is modeled in the T–N plane because its orientation wasn’t specified. The terminal state remains the default 100 m ahead along +T.
- **Checks:** Array clearance passed: worst distance 3.00333 m at step 30, against 3 m. The between-node array check passed (informational; worst residual −0.0000777). Scenario keep-out passed: minimum 6.67754 m against 5 m. Its between-node check also passed (informational; worst residual −1.34163).

Run folder: [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/solar_array_clearance_pass/runs/solar_array_clearance_pass-4f39f28e/1)

Dashboard: [solar_array_clearance_pass](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/solar_array_clearance_pass-runs-solar_array_clearance_pass-4f39f28e-1/dashboard.html)
```

`constraint_candidate_template_solar_array_clearance_pass.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        t_half = float(p['array_half_length_m'])
        n_half = float(p['array_half_width_m'])
        clearance = float(p['clearance_m'])
        def clearance_residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            # Distance to the finite, zero-thickness rectangular array sheet in T-N.
            dt = jnp.maximum(jnp.abs(rtn[1]) - t_half, 0.0)
            dn = jnp.maximum(jnp.abs(rtn[2]) - n_half, 0.0)
            distance = jnp.sqrt(rtn[0]**2 + dt**2 + dn**2 + 1e-8)
            return clearance - distance
        return [{
            'type': 'non-convex',
            'label': 'solar_array_clearance',
            'trigger_condition': 'always',
            'row_func': clearance_residual,
            'tol': 1e-3,
        }]

```

`validation_solar_array_clearance_pass.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    t_half = float(p['array_half_length_m'])
    n_half = float(p['array_half_width_m'])
    clearance = float(p['clearance_m'])
    dt = np.maximum(np.abs(ctx.pos[:, 1]) - t_half, 0.0)
    dn = np.maximum(np.abs(ctx.pos[:, 2]) - n_half, 0.0)
    distance = np.sqrt(ctx.pos[:, 0]**2 + dt**2 + dn**2)
    margin = distance - clearance
    worst = int(np.argmin(margin))
    return [make_check('solar_array_clearance', margin[worst] >= -1e-3,
        value=float(distance[worst]), limit=clearance, tol=1e-3,
        worst_index=worst, units='m', detail='Minimum Euclidean distance to the finite T-N array sheet')]

```

## Run 2

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The requested scenario is implemented in [the scenario folder](<~/rpod-wt\si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-C19\OCP Gen Results\rpod-constraint-integration\scenarios\tumbling_target_15m_behind_approach>).

Assumptions: “behind” means the `-T` side, and “about half an hour” means exactly 1,800 seconds. The scenario keeps the chaser at least 15 m from the target through that cutoff, then requires a 10° `-T` approach cone with a 15 m axial standoff at its first active node. The terminal ROE is zero for docking; the default initial ROE is retained.

The first run failed on a syntax error, which I corrected. A second `--final` run started, but the command had not finished when the execution tool returned, so I can’t report its solve status, checks, or final dashboard as complete. The scenario’s final-run marker was written, but the required final run still needs its result reviewed.
```

`constraint_candidate_template_tumbling_target_15m_behind_approach.py`:

```python
"""SCP constraints for the tumbling-target docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["appendage_sweep_radius_m"])
        lead = float(p["sphere_entry_lead_time_sec"])
        angle = np.deg2rad(float(p["approach_half_angle_deg"]))
        standoff = float(p["cone_start_standoff_m"])
        cutoff = float(self.tvec_sec[-1]) - lead
        start_idx = int(np.searchsorted(self.tvec_sec, cutoff, side="left"))
        start_idx = min(start_idx, self.n_time - 1)
        return [
            {
                "type": "non-convex",
                "label": "appendage_sweep_keep_out",
                "trigger_condition": {"type": "time_window_sec", "start_sec": 0.0, "end_sec": cutoff, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: radius - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_approach_cone",
                "trigger_condition": {"type": "time_window_sec", "start_sec": cutoff, "end_sec": float(self.tvec_sec[-1]), "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 2]]) <= np.tan(angle) * (-(self.psi[t] @ self.s[t])[1]),
                    *([-(self.psi[t] @ self.s[t])[1] >= standoff] if t == start_idx else []),
                ],
            },
        ]

```

`validation_tumbling_target_15m_behind_approach.py`:

```python
"""Node-level checks matching the requested keep-out and approach geometry."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cutoff = float(ctx.tvec_sec[-1]) - float(p["sphere_entry_lead_time_sec"])
    active = ctx.tvec_sec <= cutoff + 1e-7
    ranges = np.linalg.norm(ctx.pos, axis=1)
    min_range = float(np.min(ranges[active])) if np.any(active) else float("nan")
    checks = [make_check("appendage_sweep_keep_out", bool(np.any(active) and min_range >= float(p["appendage_sweep_radius_m"]) - 1e-3), value=min_range, limit=float(p["appendage_sweep_radius_m"]), tol=1e-3, worst_index=int(np.flatnonzero(active)[np.argmin(ranges[active])]) if np.any(active) else None, units="m")]

    cone_active = (ctx.tvec_sec >= cutoff - 1e-7) & (ctx.tvec_sec <= ctx.tvec_sec[-1] + 1e-7)
    pos = ctx.pos
    cone_residual = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2) - np.tan(np.deg2rad(float(p["approach_half_angle_deg"]))) * (-pos[:, 1])
    if np.any(cone_active):
        worst = int(np.flatnonzero(cone_active)[np.argmax(cone_residual[cone_active])])
        checks.append(make_check("behind_approach_cone", bool(np.max(cone_residual[cone_active]) <= 1e-3), value=float(cone_residual[worst]), limit=0.0, tol=1e-3, worst_index=worst, units="m"))
        first = int(np.flatnonzero(cone_active)[0])
        axial = float(-pos[first, 1])
        checks.append(make_check("cone_start_standoff", axial >= float(p["cone_start_standoff_m"]) - 1e-3, value=axial, limit=float(p["cone_start_standoff_m"]), tol=1e-3, worst_index=first, units="m"))
    else:
        checks.extend([make_check("behind_approach_cone", False, detail="No active cone nodes"), make_check("cone_start_standoff", False, detail="No active cone nodes")])
    return checks

```

## Run 3

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 1e+03 mm/s

Agent's final message:

```
The final run is **FAIL**. The solver reported `optimal`, but range increased at one interval, so the requested monotonic approach was not achieved. I ran the prescribed diagnosis and stopped there, as the skill directs when a check still fails.

**Final run checks**

- `range_never_increases`: **FAIL** — worst increase 0.148647 m/min at step 15; limit 0, tolerance 1e-8 m/min.
- `average_closing_rate`: **PASS** — 0.0872008 m/min; limit 0.1 m/min, tolerance 1e-6.
- `radial_corridor`: **PASS** — 3.76e-8 m; limit 0.001 m.
- `normal_corridor`: **PASS** — 2.12e-10 m; limit 0.001 m.
- `scenario_keep_out_between_nodes`: **PASS** — informational.
- `scenario_keep_out`: **PASS** — minimum 5.01005 m; limit 5 m.
- `docks_at_end_not_early`: **PASS**.

I treated “from about 40 m” as an initial state 40 m behind the target along-track, and set the terminal state to docking. The model confines the path to the along-track axis to make range monotonicity expressible as an affine adjacent-node constraint. Diagnosis found no infeasibility; it reported constraint pair “conflicts” despite optimal solves, and all constraints together still failed the monotonicity check. The final run is recorded at [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/scenarios/slow_monotone_contact/runs/slow_monotone_contact-c7ced494/1>) and the [dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_monotone_contact-runs-slow_monotone_contact-c7ced494-1/dashboard.html>).
```

`constraint_candidate_template_slow_monotone_contact.py`:

```python
"""Constraints for a slow, monotone contact approach in an along-track corridor."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        rate = float(p["max_average_closing_rate_m_per_min"])
        corridor_tol = float(p["corridor_half_width_m"])
        duration_min = float(self.tvec_sec[-1]) / 60.0

        def corridor(t):
            rtn = self.psi[t] @ self.s[t]
            return [rtn[0] == 0.0, rtn[2] == 0.0, rtn[1] <= 0.0]

        def monotone(t):
            here = self.psi[t] @ self.s[t]
            nxt = self.psi[t + 1] @ self.s[t + 1]
            return [here[1] <= nxt[1]]

        return [
            {"type": "convex", "label": "along_track_corridor", "constraint": corridor},
            {"type": "convex", "label": "monotone_range_to_contact",
             "trigger_condition": {"type": "time_window_idx", "start": 0,
                                   "end": self.n_time - 2, "end_inclusive": True},
             "constraint": monotone},
            {"type": "convex", "label": "average_closing_rate",
             "constraint": lambda t: [-(self.psi[0] @ self.s[0])[1] <= rate * duration_min]},
        ]

```

`validation_slow_monotone_contact.py`:

```python
"""Independent checks for range monotonicity, corridor, and average closing rate."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    rng = np.linalg.norm(ctx.pos, axis=1)
    dt_min = np.diff(ctx.tvec_sec) / 60.0
    rates = (rng[:-1] - rng[1:]) / dt_min
    checks = [
        threshold_check("range_never_increases", rates, 0.0, kind="max", tol=1e-8,
                        units="m/min"),
        threshold_check("average_closing_rate", [(rng[0] - rng[-1]) /
                        ((ctx.tvec_sec[-1] - ctx.tvec_sec[0]) / 60.0)],
                        float(p["max_average_closing_rate_m_per_min"]), kind="max",
                        tol=1e-6, units="m/min"),
        threshold_check("radial_corridor", np.abs(ctx.pos[:, 0]),
                        float(p["corridor_half_width_m"]), kind="max", tol=1e-6, units="m"),
        threshold_check("normal_corridor", np.abs(ctx.pos[:, 2]),
                        float(p["corridor_half_width_m"]), kind="max", tol=1e-6, units="m"),
    ]
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the scenario at [dock_min_burn_spacing_62min](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G03/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_burn_spacing_62min/README.md>) and marked its latest run final.

Assumptions: I treated burns as nonzero impulsive actions, using a 1e-6 m/s threshold to identify burn epochs. Since the solver interface does not support mixed integer burn scheduling, the scenario restricts burns to a deterministic set of epochs at least 3,720 seconds apart. The starting state remains the prescribed default; the final ROE state is zero to represent docking.

The final run **failed validation** (`max_w`). Checks:

- `minimum_burn_separation`: **PASS**, closest gap 4,091.21 s.
- `pre_docking_standoff`: **FAIL**, minimum range about 0 m versus 2 m.
- `pre_docking_standoff_between_nodes`: **FAIL**, informational.
- `scenario_keep_out_between_nodes`: **PASS**, informational.
- `scenario_keep_out`: **PASS**, minimum 92.50 m versus 5 m.
- `docks_at_end_not_early`: **FAIL**, docked at step 66, seven nodes early.

The diagnostic found the burn schedule alone solves, while the pre-docking standoff remains unsatisfied; together, the solver reaches `max_w`. The final run report is [report.json](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G03/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_burn_spacing_62min/runs/dock_min_burn_spacing_62min-367251fd/1/report.json>), and the dashboard is [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_min_burn_spacing_62min-runs-dock_min_burn_spacing_62min-367251fd-1/dashboard.html>).
```

`constraint_candidate_template_dock_min_burn_spacing_62min.py`:

```python
"""Constraints for a docking scenario with scheduled, separated impulses."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p["min_burn_separation_sec"])
        # Greedy deterministic schedule: each permitted action epoch is at least
        # min_gap_sec after the preceding permitted epoch.
        allowed = set()
        last_sec = -np.inf
        for t, sec in enumerate(self.tvec_sec[:self.n_time - 1]):
            if sec - last_sec >= min_gap_sec - 1e-6:
                allowed.add(t)
                last_sec = sec
        standoff = float(p["pre_docking_standoff_m"])
        return [{
            "type": "convex",
            "label": "minimum_burn_separation_schedule",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "pre_docking_standoff",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: standoff - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-3,
        }]

```

`validation_dock_min_burn_spacing_62min.py`:

```python
"""Validate the minimum time between nonzero impulsive actions."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p.get("burn_epoch_threshold_mps", 1e-6))
    gap = float(p["min_burn_separation_sec"])
    burn_norms = np.linalg.norm(ctx.a, axis=1)
    epochs = np.flatnonzero(burn_norms > threshold)
    times = ctx.tvec_sec[epochs]
    if len(times) < 2:
        min_observed = float("inf")
        worst_pair = None
    else:
        intervals = np.diff(times)
        j = int(np.argmin(intervals))
        min_observed = float(intervals[j])
        worst_pair = (int(epochs[j]), int(epochs[j + 1]))
    passed = len(times) < 2 or min_observed >= gap - 1.0
    standoff = float(p["pre_docking_standoff_m"])
    checked = np.arange(0, ctx.n_time - 2)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    idx = int(checked[np.argmin(ranges[checked])])
    standoff_check = make_check("pre_docking_standoff", ranges[idx] >= standoff - 1e-3, value=float(ranges[idx]), limit=standoff, tol=1e-3, worst_index=idx, units="m")
    return [make_check("minimum_burn_separation", passed, value=min_observed, limit=gap, tol=1.0, units="s", detail=f"burn epochs above {threshold:g} m/s: {epochs.tolist()}; closest pair: {worst_pair}"), standoff_check]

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
I couldn’t create or run this scenario because the requested skill’s required `references/SCENARIO_API.md` file is missing from this repository. The available runner only exposes per-node constraint callbacks; it provides no documented way to compare the range at one node with the next. That comparison is essential to enforcing “range decreases from each node to the next,” so implementing a per-node range limit would not satisfy your request.

I made no scenario files or run. The reasonable interpretation would be to require range to decrease at every node after it first reaches 35 m or less, through docking. The skill also says to use `[0, 0, 0, 0, 0, 0]` as the terminal ROE state for docking.
```

## Run 6

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 138 deg

Agent's final message:

```
Created the `dock_50m_35deg` scenario. The cone is enforced when range is **≤50 m** using the RTN condition `sqrt(R² + N²) − tan(35°)·T ≤ 0`. I kept the default initial state and set the terminal state to zero for docking. The 1 cm tolerance is the chosen validation tolerance.

The final run is **FAIL** (`max_w`, 30 iterations). Its checks were:

- **FAIL** `within_50m_forward_cone`: worst residual 35.4655 m at step 4 (1488 s); 47 nodes were within 50 m.
- **Info** `within_50m_forward_cone_between_nodes`: worst 60.4112.
- **Info** `scenario_keep_out_between_nodes`: worst 3.67209.
- **FAIL** `scenario_keep_out`: closest approach 1.39342 m at step 56, inside the required 5 m distance through step 59.
- **Pass** `docks_at_end_not_early`.

The prescribed diagnosis found that the cone alone also reaches `max_w` and fails validation; without scenario constraints, the baseline trajectory fails the cone check too. The run therefore does not demonstrate a successful dock satisfying the requirement. I left the requested constraint and built-in keep-out unchanged.

- Scenario files: [scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G21/OCP Gen Results/rpod-constraint-integration/scenarios/dock_50m_35deg>)
- Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G21/OCP Gen Results/rpod-constraint-integration/scenarios/dock_50m_35deg/runs/dock_50m_35deg-21ce3df1/1>)
- Dashboard: [final run dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G21/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_50m_35deg-runs-dock_50m_35deg-21ce3df1-1/dashboard.html>)
```

`constraint_candidate_template_dock_50m_35deg.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["cone_activation_radius_m"])
        angle = np.deg2rad(float(p["cone_half_angle_deg"]))

        def residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            outside_cone = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - jnp.tan(angle) * pos[1]
            return jnp.where(range_m <= radius, outside_cone, -1.0)

        return [{
            "type": "non-convex",
            "label": "within_50m_forward_cone",
            "trigger_condition": "always",
            "row_func": residual,
            "tol": 0.01,
        }]

```

`validation_dock_50m_35deg.py`:

```python
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["cone_activation_radius_m"])
    angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    pos = np.asarray(ctx.pos)
    ranges = np.linalg.norm(pos, axis=1)
    active = ranges <= radius
    residual = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2) - np.tan(angle) * pos[:, 1]
    worst = float(np.max(residual[active])) if np.any(active) else None
    worst_index = int(np.flatnonzero(active)[np.argmax(residual[active])]) if np.any(active) else None
    return [make_check(
        "within_50m_forward_cone",
        bool(np.any(active) and worst <= 0.01),
        value=worst,
        limit=0.0,
        tol=0.01,
        worst_index=worst_index,
        units="m",
        detail=f"checked at {int(np.sum(active))} nodes with range <= {radius:g} m",
    )]

```

## Run 7

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t run the scenario. This repository has the skill and templates, but no `OCP Gen Results` directory or existing scenario files. The runner expects that directory to anchor its results, so there’s no baseline trajectory to derive the early burn directions required by the skill’s delta-v constraint. Without those directions, I can’t implement that constraint as specified or mark a valid run final.

My assumption was that “ahead” means along the target’s +T direction. The intended terminal state is therefore `[0, 50, 0, 0, 0, 0]` ROE, with the default initial state preserved. No scenario files were written and no solve was attempted.
```

## Run 8

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the `dock_behind_target_20m_12deg` scenario. It sets the terminal ROE to zero for docking, keeps the default initial state, and enforces the 12° cone around −T whenever range is at most 20 m. I used a 1 mm validation tolerance.

**The run did not complete successfully.** The first attempt produced only a solver log; the required validation summary and report were missing. A foreground `--final` attempt also returned without a summary, and no `final_run.json` was created. So there is no final run or dashboard path to report, and I can’t claim the scenario passes. The scenario is left in the repository for debugging.
```

`constraint_candidate_template_dock_behind_target_20m_12deg.py`:

```python
"""SCP constraints for docking behind the target."""
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["cone_activation_range_m"])
        tan_half = float(np.tan(np.deg2rad(float(p["cone_half_angle_deg"]))))
        inactive = float(p["cone_gate_inactive_residual_m"])

        def cone_when_close(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(pos * pos) + 1e-8)
            cone_residual = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8) + tan_half * rtn[1]
            return jnp.where(range_m <= radius, cone_residual, -inactive)

        return [{
            "type": "non-convex",
            "label": "behind_target_cone_within_20m",
            "trigger_condition": "always",
            "row_func": cone_when_close,
            "inactive_con_value": -inactive,
            "tol": 1e-3,
        }]

```

`validation_dock_behind_target_20m_12deg.py`:

```python
"""Validate the requested range-gated approach cone at trajectory nodes."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["cone_activation_range_m"])
    half_angle = float(np.deg2rad(p["cone_half_angle_deg"]))
    pos = np.asarray(ctx.pos)
    ranges = np.linalg.norm(pos, axis=1)
    active = ranges <= radius
    # Cone inequality: sqrt(R^2 + N^2) <= tan(alpha) * (-T).
    residual = np.sqrt(pos[:, 0]**2 + pos[:, 2]**2) + np.tan(half_angle) * pos[:, 1]
    worst = float(np.max(residual[active])) if np.any(active) else float("nan")
    idx = int(np.flatnonzero(active)[np.argmax(residual[active])]) if np.any(active) else None
    return [make_check("behind_target_cone_within_20m", bool(np.any(active) and worst <= 1e-3), value=worst,
                       limit=0.0, tol=1e-3, worst_index=idx, units="m",
                       detail=f"checked {int(np.sum(active))} nodes with range <= {radius:g} m")]

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T04 (planar bounds): missed by 3.75 m

Agent's final message:

```
Created the `corridor_approach_10m` scenario. It constrains `|R| ≤ 1 m` and `|N| ≤ 1 m` during the final third, limits relative speed to `3 mm/s` over that same window, and ends at `T = -10 m`. I used node 49 as the start of the final third for the default 74-node horizon and kept the API’s default initial state.

The final run **passed** with solver status `optimal` (6 iterations). Checks: radial corridor 0.999947 m (limit 1 m); cross-track corridor 0.00665608 m (limit 1 m); relative speed 0.00180507 m/s (limit 0.003 m/s); terminal along-track position −10 m (limit −10 m); scenario keep-out 15.5664 m (minimum 5 m). The keep-out between-nodes check also passed and is informational.

Files: [scenario README](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/corridor_approach_10m/README.md>)

Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/corridor_approach_10m/runs/corridor_approach_10m-3b4eee81/2>)

Dashboard: [scenario run dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/corridor_approach_10m-runs-corridor_approach_10m-3b4eee81-2/dashboard.html>)
```

`constraint_candidate_template_corridor_approach_10m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["final_third_start_idx"])
        end = self.n_time - 1
        half_width = float(p["corridor_half_width_m"])
        speed_limit = float(p["max_relative_speed_mps"])
        return [
            {"type": "convex", "label": "radial_cross_track_corridor",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
             "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[0]) <= half_width,
                                      cp.abs((self.psi[t] @ self.s[t])[2]) <= half_width]},
            {"type": "convex", "label": "final_third_relative_speed",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6]) <= speed_limit]},
        ]

```

`validation_corridor_approach_10m.py`:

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

    active = np.arange(int(p["final_third_start_idx"]), ctx.n_time)
    half_width = float(p["corridor_half_width_m"])
    speed_limit = float(p["max_relative_speed_mps"])
    checks.append(threshold_check("radial_corridor", np.abs(ctx.pos[:, 0]), half_width,
                                  kind="max", tol=1e-3, active=active, units="m"))
    checks.append(threshold_check("cross_track_corridor", np.abs(ctx.pos[:, 2]), half_width,
                                  kind="max", tol=1e-3, active=active, units="m"))
    checks.append(threshold_check("final_third_relative_speed", np.linalg.norm(ctx.vel, axis=1), speed_limit,
                                  kind="max", tol=1e-5, active=active, units="m/s"))
    checks.append(threshold_check("terminal_along_track_position", ctx.pos[:, 1], -10.0,
                                  kind="max", tol=1e-2, active=[ctx.n_time - 1], units="m"))

    return checks

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T03 (waypoint): missed by 34.9 m
- T09 (thrust schedule): missed by 10.3 mm/s

Agent's final message:

```
Created the new scenario at [midpoint_standoff_waypoint_burns](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_standoff_waypoint_burns/README.md>). Assumptions: “above” means +N, “behind” means −T in RTN, and trajectory fractions map to the nearest node. I kept the API’s default initial and final states.

The final run is recorded at `runs/midpoint_standoff_waypoint_burns-9fd4074c/1`. It ended `stopped_unbounded` with validation **FAIL**:

- `standoff_until_midpoint`: pass
- `one_third_waypoint`: pass (reported worst distance 5 m at step 0)
- `thrusters_off_middle`: fail (0.0103041 m/s; limit 1e-6 m/s)
- `standoff_until_midpoint_between_nodes`: pass, informational
- `scenario_keep_out_between_nodes`: 0.00940132, informational
- `scenario_keep_out`: pass

The required diagnostic identified conflicts among each pair of requested constraints, including the waypoint and standoff, and standoff and restricted-burn window. I stopped after that diagnostic as the skill directs; I did not weaken the requirements. The final run’s dashboard is at [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_standoff_waypoint_burns-runs-midpoint_standoff_waypoint_burn-7c6457a624/dashboard.html>).
```

`constraint_candidate_template_midpoint_standoff_waypoint_burns.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        midpoint = int(round((n - 1) * float(p["midpoint_frac"])))
        waypoint = int(round((n - 1) * float(p["waypoint_frac"])))
        early_end = int(round((n - 1) * float(p["burn_early_end_frac"])))
        late_start = int(round((n - 1) * float(p["burn_late_start_frac"])))
        standoff = float(p["standoff_m"])
        radius = float(p["waypoint_radius_m"])
        burn_tol = float(p["burn_zero_tol_mps"])

        def behind(z, psi):
            pos = psi @ z[:self.nx]
            return standoff + pos[1]

        def zero_burn(z, psi):
            return jnp.linalg.norm(z[self.nx:self.nx + 3]) - burn_tol

        return [
            {"type": "non-convex", "label": "standoff_until_midpoint",
             "trigger_condition": {"type": "time_window_idx", "start": 0, "end": midpoint, "end_inclusive": True},
             "row_func": behind, "tol": 1e-3},
            {"type": "convex", "label": "one_third_waypoint",
             "trigger_condition": {"type": "indices", "indices": [waypoint]},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - np.array([0.0, -float(p["waypoint_behind_m"]), float(p["waypoint_above_m"])])) <= radius]},
            {"type": "non-convex", "label": "thrusters_off_middle",
             "trigger_condition": {"type": "time_window_idx", "start": early_end + 1, "end": late_start - 1, "end_inclusive": True},
             "row_func": zero_burn, "coast": False, "tol": 1e-8},
        ]

```

`validation_midpoint_standoff_waypoint_burns.py`:

```python
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    midpoint = int(round((n - 1) * float(p["midpoint_frac"])))
    waypoint = int(round((n - 1) * float(p["waypoint_frac"])))
    early_end = int(round((n - 1) * float(p["burn_early_end_frac"])))
    late_start = int(round((n - 1) * float(p["burn_late_start_frac"])))
    center = np.array([0.0, -float(p["waypoint_behind_m"]), float(p["waypoint_above_m"])])
    waypoint_dist = np.linalg.norm(ctx.pos[waypoint] - center)
    zero_burn = np.linalg.norm(ctx.a, axis=1)
    middle = np.arange(early_end + 1, late_start)
    return [
        threshold_check("standoff_until_midpoint", -ctx.pos[:midpoint + 1, 1], float(p["standoff_m"]), kind="min", tol=1e-3, units="m"),
        threshold_check("one_third_waypoint", np.array([waypoint_dist]), float(p["waypoint_radius_m"]), kind="max", tol=1e-3, units="m"),
        threshold_check("thrusters_off_middle", zero_burn[middle], float(p["burn_zero_tol_mps"]), kind="max", tol=1e-8, units="m/s"),
    ]

```

## Run 11

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
**Final run passed.** The chaser ends 100 m ahead in the +T direction, with zero relative velocity. The actual delta-v share spent after 75% of the trajectory was **33.68%**, below the 40% limit.

- **Solve:** optimal
- **Checks:** `late_delta_v_share` passed (0.33676 ≤ 0.4); `scenario_keep_out` passed (7.50 m ≥ 5 m); `scenario_keep_out_between_nodes` passed (informational).
- **Assumption:** “ahead” means +T, using the documented terminal state `[0, 100, 0, 0, 0, 0]`. Burns after the 75% elapsed-time boundary count as late.
- **Method:** the SCP constraint uses the skill-prescribed conservative bound based on early burn directions from the unconstrained baseline; validation checks the actual burn-norm share.
- **Final run:** [report.json](/workspace/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead100_dvshare/runs/ahead100_dvshare-08e8fde9/1/report.json)
- **Dashboard:** [dashboard.html](/workspace/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead100_dvshare/dashboard.html)
```

`constraint_candidate_template_ahead100_dvshare.py`:

```python
"""Scenario constraints: conservative convex delta-v share bound."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        frac = np.asarray(self.tvec_sec, dtype=float) / float(self.tvec_sec[-1])
        late = np.flatnonzero(frac > float(p["late_start_frac"]))
        early = np.asarray(p["early_burn_indices"], dtype=int)
        directions = np.asarray(p["baseline_early_directions"], dtype=float)
        ratio = float(p["late_dv_share_max"]) / (1.0 - float(p["late_dv_share_max"]))
        def add_once(t):
            if t != 0:
                return []
            projected_early = cp.sum(cp.hstack([directions[j] @ self.a[int(i)] for j, i in enumerate(early)]))
            late_norm = cp.sum(cp.hstack([cp.norm(self.a[int(i)], 2) for i in late]))
            return [late_norm <= ratio * projected_early]
        return [{"type": "convex", "label": "late_dv_share_sufficient", "constraint": add_once}]

```

`validation_ahead100_dvshare.py`:

```python
"""Independent actual delta-v share validation."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p=ctx.params
    frac=np.asarray(ctx.tvec_sec,dtype=float)/float(ctx.tvec_sec[-1])
    late=frac>float(p["late_start_frac"])
    norms=np.linalg.norm(ctx.a,axis=1)
    total=float(norms.sum()); late_sum=float(norms[late].sum())
    share=late_sum/total if total>1e-12 else 0.0
    limit=float(p["late_dv_share_max"]); tol=1e-5
    return [make_check("late_delta_v_share", share<=limit+tol, value=share, limit=limit, tol=tol, units="fraction", detail=f"late delta-v {late_sum:.9g} m/s / total {total:.9g} m/s; late burns at elapsed fraction > {p['late_start_frac']}")]

```

## Run 12

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```
**Docking scenario passed validation.** The final solve status was `max_iter` (50 iterations), with validation `PASS`.

The close-in constraint enforces \(r\cdot v \le 0\) whenever range is at most 25 m. Since \(\dot{\rho}=(r\cdot v)/\rho\), this makes range nonincreasing until contact. I used the required default initial state and set the terminal state to zero ROE to represent docking.

All reported checks passed:

- Close-in range condition: \(0.000188782\ \mathrm{m^2/s}\), limit \(0\), tolerance \(0.001\).
- Close-in condition between nodes: \(6.38833\times10^{-5}\), informational.
- Scenario keep-out between nodes: \(-21.9052\), informational.
- Scenario keep-out: \(26.8422\) m, minimum \(5\) m.
- `docks_at_end_not_early`: 0 early-docked nodes.

The final run is at [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G43/OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotone_25m/runs/dock_monotone_25m-18df3ba0/2>) and its [dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G43/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_monotone_25m-runs-dock_monotone_25m-18df3ba0-2/dashboard.html>).
```

`constraint_candidate_template_dock_monotone_25m.py`:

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
        gate_m = float(p.get("gate_range_m", 25.0))
        # Range-rate numerator r·v <= 0 means the distance is nonincreasing.
        # The state-dependent gate is recomputed for each SCP linearization.
        return [{
            "type": "non-convex",
            "label": "nonincreasing_range_inside_25m",
            "trigger_condition": "always",
            "row_func": lambda z_row, psi_row: jnp.where(
                jnp.linalg.norm((psi_row @ z_row[:self.nx])[:3]) <= gate_m,
                jnp.dot((psi_row @ z_row[:self.nx])[:3], (psi_row @ z_row[:self.nx])[3:]),
                -1.0,
            ),
            "tol": 1e-3,
        }]

```

`validation_dock_monotone_25m.py`:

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

    gate = float(p.get("gate_range_m", 25.0))
    range_m = np.linalg.norm(ctx.pos, axis=1)
    range_rate_numerator = np.sum(ctx.pos * ctx.vel, axis=1)
    active = np.flatnonzero(range_m <= gate + 1e-9)
    checks.append(threshold_check(
        "nonincreasing_range_inside_25m", range_rate_numerator, 0.0,
        kind="max", tol=1e-3, active=active, units="m^2/s"))

    return checks

```

## Run 13

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran [ahead100m_37min_spacing](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G01/OCP Gen Results/rpod-constraint-integration/scenarios/ahead100m_37min_spacing/README.md>). The final run **passed** with an optimal solve.

Assumptions: “ahead” means +T, matching the API’s default pass-by state. Maneuvers are constrained to opportunities at least 2,220 seconds apart.

- Final along-track position: **100 m**; radial and cross-track offsets are effectively zero.
- Maneuver gap: **4,463.14 s**; burn nodes were 0, 12, 60, and 72.
- Scenario keep-out: **8.9493 m** minimum against a 5 m limit.
- Keep-out between nodes: **passed** (informational).

Final run folder: [run 1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G01/OCP Gen Results/rpod-constraint-integration/scenarios/ahead100m_37min_spacing/runs/ahead100m_37min_spacing-f3c6a27a/1/>). Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-3-batch-G01/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead100m_37min_spacing-runs-ahead100m_37min_spacing-f3c6a27a-1/dashboard.html>).
```

`constraint_candidate_template_ahead100m_37min_spacing.py`:

```python
"""Terminal pass-by and minimum maneuver spacing constraints."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap = float(p["min_maneuver_gap_sec"])
        times = np.asarray(self.tvec_sec, dtype=float)
        # Choose the first grid node at/after each requested 37-minute interval.
        slots = set()
        k = 0
        while k * gap <= times[-1] + 1e-9:
            idx = int(np.searchsorted(times, k * gap, side="left"))
            if idx < len(times):
                slots.add(idx)
            k += 1
        return [{
            "type": "convex",
            "label": "maneuver_spacing",
            "constraint": lambda t: [] if t in slots else [self.a[t] == 0],
        }]

```

`validation_ahead100m_37min_spacing.py`:

```python
"""Checks for terminal position and maneuver separation."""
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    checks = []
    ahead = float(p["terminal_ahead_m"])
    # +T is the stated ahead direction; check final along-track location.
    checks.append(threshold_check("terminal_ahead", ctx.pos[:, 1], ahead, kind="min", tol=1e-2, active=[ctx.n_time-1], units="m"))
    checks.append(threshold_check("terminal_radial_offset", np.abs(ctx.pos[:, 0]), 1e-2, kind="max", tol=1e-3, active=[ctx.n_time-1], units="m"))
    checks.append(threshold_check("terminal_cross_track_offset", np.abs(ctx.pos[:, 2]), 1e-2, kind="max", tol=1e-3, active=[ctx.n_time-1], units="m"))
    burn_eps = float(p.get("maneuver_detection_eps_mps", 1e-7))
    burn_idxs = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_eps)
    gaps = np.diff(ctx.tvec_sec[burn_idxs]) if len(burn_idxs) > 1 else np.array([])
    min_gap = float(p["min_maneuver_gap_sec"])
    checks.append(make_check("maneuver_gap", bool(np.all(gaps >= min_gap - 1e-6)), value=float(np.min(gaps)) if len(gaps) else None, limit=min_gap, tol=1e-6, units="s", detail=f"maneuver nodes {burn_idxs.tolist()}"))
    return checks

```

## Run 14

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 16

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
