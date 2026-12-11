# Report

9 failed runs and 10 passing runs, 7 of them shown short.

## Run 1

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 1.2 mm/s
- T10 (other constraint): missed by 1.16 m

Agent's final message:

```
Created the new `dock_from_behind` scenario. Its marked final run reports **optimal / PASS**, but trajectory inspection shows the constraints start too late to establish the requested behavior: the chaser is already inside 10 m by node 62, while the checks begin at node 65. I can’t claim the requested limits were met throughout the last 10 m.

The final run’s checks were:

- Relative speed: **pass**, 0.000891 m/s vs. 0.0016 m/s solver cap.
- Lateral offset: **pass**, 0.48999 m vs. 0.49 m cap.
- Approach from behind: **pass**, T = −0.009999 m vs. −0.01 m limit.
- Scenario keep-out: **pass**, minimum 5.01005 m vs. 5 m.
- Docked early: **pass**, 0 nodes.
- Informational keep-out between nodes: **pass**, −0.01656.
- No between-node checks were generated for the convex approach constraints.

The prescribed diagnosis found the solve feasible with all constraints, and found each constraint active in the reported checks. It does not resolve the node-window mismatch. Per the skill’s two-fix limit, I stopped after diagnosis rather than changing the window again.

I assumed “from behind” means approaching along +T from negative T, kept the required default initial state, and set the terminal state to the target. The current node-window assumption is not adequate to certify the range-based requirement.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind/README.md)  
Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-96e6605a69/1/report.json)  
Diagnosis: [diagnose.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind/diagnose.json)  
Dashboard: [final run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-96e6605a69-1/dashboard.html)
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Convex node-window constraints for a final approach along +T from behind (-T)."""
import cvxpy as cp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["approach_start_idx"])
        end = self.n_time - 2  # include the penultimate approach node; final node is terminal
        behind_end = self.n_time - 3  # exact docking neighborhood must reach T = 0
        speed_cap = float(p["relative_speed_cap_mps"])
        lateral_cap = float(p["lateral_offset_cap_m"])
        behind_margin = float(p["behind_margin_m"])
        return [
            {
                "type": "convex",
                "label": "final_approach_relative_speed",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed_cap],
            },
            {
                "type": "convex",
                "label": "final_approach_lateral_offset",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[[0, 2]], 2) <= lateral_cap],
            },
            {
                "type": "convex",
                "label": "approach_from_behind",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": behind_end, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -behind_margin],
            },
        ]

```

`validation_dock_from_behind.py`:

```python
"""Node checks for the final approach window."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(p["approach_start_idx"])
    end = ctx.n_time - 2
    active = np.arange(start, end + 1)
    checks = [
        threshold_check("final_approach_relative_speed", np.linalg.norm(ctx.vel, axis=1),
                        float(p["relative_speed_cap_mps"]), kind="max", tol=1e-5,
                        active=active, units="m/s"),
        threshold_check("final_approach_lateral_offset", np.hypot(ctx.pos[:, 0], ctx.pos[:, 2]),
                        float(p["lateral_offset_cap_m"]), kind="max", tol=1e-3,
                        active=active, units="m"),
        threshold_check("approach_from_behind", ctx.pos[:, 1], -float(p["behind_margin_m"]),
                        kind="max", tol=1e-3,
                        active=np.arange(start, ctx.n_time - 2), units="m"),
    ]
    return checks

```

## Run 2

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 2.49 m

Agent's final message:

```
Created the new `rear_dock_radial_limit` scenario. Its constraint is enforced at trajectory nodes: when the chaser is within 20 m, its radial and orbit-normal offset from the along-track axis must be at most 1.5 m. I kept the default initial state and set the terminal state to the target to represent docking. The conditional constraint is non-convex.

The final run **failed validation**. The solver stopped as `stopped_unbounded` after 25 iterations, and the radial-offset check failed at step 66: 3.98727 m, against a 1.5 m limit with 0.001 m tolerance. The between-nodes corridor check passed but is informational. `scenario_keep_out` and `docks_at_end_not_early` passed. The skill’s diagnosis found the same radial check failing both with all constraints and with only the corridor constraint; it did not identify a conflicting pair. I stopped without changing the requested limits.

Scenario files are in [rear_dock_radial_limit](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G05/OCP Gen Results/rpod-constraint-integration/scenarios/rear_dock_radial_limit>). Run output: [run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G05/OCP Gen Results/rpod-constraint-integration/scenarios/rear_dock_radial_limit/runs/rear_dock_radial_limit__params-5f69a036fb/1>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G05/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/rear_dock_radial_limit-runs-rear_dock_radial_limit__params-5f69a036fb-1/dashboard.html>).
```

`constraint_candidate_template_rear_dock_radial_limit.py`:

```python
"""Proximity-conditioned radial corridor for a rear docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        proximity = float(p["proximity_radius_m"])
        radial = float(p["max_radial_offset_m"])

        # The condition is a disjunction: outside the proximity sphere, or
        # inside the radial corridor. This is therefore non-convex.
        def radial_corridor(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            radial_offset_m = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8)
            return jnp.minimum(range_m - proximity, radial_offset_m - radial)

        return [{
            "type": "non-convex",
            "label": "radial_offset_within_proximity",
            "trigger_condition": "always",
            "row_func": radial_corridor,
            "tol": 1e-3,
        }]

```

`validation_rear_dock_radial_limit.py`:

```python
"""Node validation for the proximity-conditioned radial corridor."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    proximity = float(p["proximity_radius_m"])
    radial_limit = float(p["max_radial_offset_m"])
    range_m = np.linalg.norm(ctx.pos, axis=1)
    radial_offset_m = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    active = np.flatnonzero(range_m <= proximity + 1e-9)
    return [threshold_check(
        "radial_offset_within_proximity", radial_offset_m, radial_limit,
        kind="max", tol=1e-3, active=active, units="m",
    )]

```

## Run 3

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.311 deg

Agent's final message:

```
Created the new docking scenario in [forward_docking_40m_25deg](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_docking_40m_25deg/README.md>). The constraint requires the chaser to be outside 40 m **or** inside the forward +T cone, whose half-angle is 25°. I kept the default initial state and set the final state to the target to represent docking.

The final run is marked, but **it fails**. Solve status: `stopped_unbounded` after 25 iterations.

- `forward_cone_within_range`: **FAIL**, worst angle 25.3112° at step 59; limit 25° with 0.1° tolerance.
- `forward_cone_within_range_between_nodes`: **FAIL (informational)**, worst constraint value 0.44215 at step 57.
- `scenario_keep_out_between_nodes`: **PASS (informational)**, worst value −10.2812 at step 58.
- `scenario_keep_out`: **PASS**, minimum distance 14.9548 m against 5 m at step 59.
- `docks_at_end_not_early`: **PASS**, zero early docked nodes.

The one diagnosis found that the cone constraint is active in the failing run; with no scenario constraints the baseline solves optimally, while the cone-only solve also stops unbounded. I stopped after that diagnosis, as required by the workflow. The final run is under `runs/forward_docking_40m_25deg__params-3b7a6b1e2e/2`; its dashboard is [here](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_docking_40m_25deg-runs-forward_docking_40m_25deg__params-3b7a6b1e2e-2/dashboard.html>).
```

`constraint_candidate_template_forward_docking_40m_25deg.py`:

```python
"""Forward docking cone active whenever the chaser is within the specified range."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["active_range_m"])
        half_angle = np.deg2rad(float(p["forward_half_angle_deg"]))

        def forward_cone_when_close(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r, along, n = rtn[0], rtn[1], rtn[2]
            range_m = jnp.sqrt(r * r + along * along + n * n + 1e-8)
            off_axis = jnp.sqrt(r * r + n * n + 1e-8)
            # Feasible outside the range, or inside the forward (+T) cone.
            return jnp.minimum(radius - range_m, off_axis - jnp.tan(half_angle) * along)

        return [{
            "type": "non-convex",
            "label": "forward_cone_within_range",
            "trigger_condition": "always",
            "row_func": forward_cone_when_close,
            "tol": 1e-3,
        }]

```

`validation_forward_docking_40m_25deg.py`:

```python
"""Node check for the forward cone, evaluated only inside the requested range."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["active_range_m"])
    half_angle = float(p["forward_half_angle_deg"])
    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = (range_m <= radius + 1e-6) & (range_m >= 1e-3)
    if not np.any(active):
        return [make_check("forward_cone_within_range", False, value=None, limit=half_angle,
                           tol=0.1, units="deg", detail="No trajectory nodes lie within the active range.")]
    along = ctx.pos[:, 1]
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    angle = np.rad2deg(np.arctan2(off_axis, along))
    values = angle[active]
    worst_local = int(np.argmax(values))
    idx = int(np.flatnonzero(active)[worst_local])
    worst = float(values[worst_local])
    return [make_check("forward_cone_within_range", worst <= half_angle + 0.1,
                       value=worst, limit=half_angle, tol=0.1, worst_index=idx, units="deg",
                       detail=f"Checked {int(np.sum(active))} node(s) with range <= {radius:g} m.")]

```

## Run 4

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 34.6 mm/s

Agent's final message:

```
Created the new `create-new` scenario [dock_with_close_speed_limit](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G09/OCP Gen Results/rpod-constraint-integration/scenarios/dock_with_close_speed_limit/README.md>). I kept the default initial state and set the terminal ROE to `[0, 0, 0, 0, 0, 0]` to represent docking. I interpreted “under 6 cm per minute” as a 0.001 m/s limit and used a 0.00099 m/s enforcement target to account for the soft non-convex constraint.

The final run **failed validation** (`max_w`, 35 iterations). Checks reported:

- **FAIL** `relative_speed_within_6m`: 0.0355692 m/s at step 22; limit 0.001 m/s, tolerance 0.00001 m/s.
- **INFO** `relative_speed_when_within_range_between_nodes`: worst constraint value 14.103; tolerance 0.001.
- **INFO** `scenario_keep_out_between_nodes`: worst value −0.000833511; tolerance 0.001.
- **PASS** `scenario_keep_out`: worst range 5.23243 m; required minimum 5 m.
- **PASS** `docks_at_end_not_early`: 0 early docked nodes.

The prescribed diagnosis found the speed check fails both with all constraints and with only the requested constraint; it also fails in the unconstrained baseline. The scenario is therefore not passing, and I stopped after that diagnosis as directed.

Final run folder: [runs/dock_with_close_speed_limit__params-28198e51f2/1](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G09/OCP Gen Results/rpod-constraint-integration/scenarios/dock_with_close_speed_limit/runs/dock_with_close_speed_limit__params-28198e51f2/1>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G09/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_with_close_speed_limit-runs-dock_with_close_speed_limit__param-a12bb89258/dashboard.html>).
```

`constraint_candidate_template_dock_with_close_speed_limit.py`:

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
        radius = float(p.get("close_range_m", 6.0))
        speed_limit = float(p.get("close_speed_limit_mps", 0.001))
        # Small inner-approximation margin accounts for soft non-convex enforcement.
        enforced_speed = speed_limit - float(p.get("enforcement_margin_mps", 1e-5))
        return [{
            "type": "non-convex",
            "label": "relative_speed_when_within_range",
            "trigger_condition": "always",
            # The implication (range > radius) OR (speed <= limit) is
            # min((range-radius)/radius, (speed-limit)/limit) <= 0.
            "row_func": lambda z_row, psi_row: jnp.minimum(
                (jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - radius) / radius,
                (jnp.linalg.norm((psi_row @ z_row[:self.nx])[3:]) - enforced_speed) / speed_limit,
            ),
            "tol": 1e-5,
        }]

```

`validation_dock_with_close_speed_limit.py`:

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
    radius = float(p.get("close_range_m", 6.0))
    speed_limit = float(p.get("close_speed_limit_mps", 0.001))
    active = np.linalg.norm(ctx.pos, axis=1) <= radius
    checks.append(threshold_check(
        "relative_speed_within_6m", np.linalg.norm(ctx.vel, axis=1), speed_limit,
        kind="max", tol=1e-5, active=np.flatnonzero(active), units="m/s",
    ))

    return checks

```

## Run 5

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 8.23 m

Agent's final message:

```
Created the `dock_from_behind` scenario. It docks at zero ROE from the default starting state, and encodes the approach side as \(T \le 0\) while within 10 m. The near-target corridor requires \(|R|, |N| \le 0.5\) m; the SCP uses a 5 mm inner margin to account for its soft non-convex enforcement.

The final run is marked final, but **validation failed** and the solver stopped unbounded. The diagnosis found the corridor fails even without scenario constraints and is the constraint associated with the failed check. The behind-side condition passed on its own.

Final run checks:

- **FAIL** `near_target_radial_cross_track_corridor`: residual 2.73885 m at step 57; limit 0, tolerance 0.001 m.
- **PASS** `approach_from_behind`: −1.6214 m at step 10; limit 0, tolerance 0.001 m.
- **INFO** corridor between nodes: 5.17594 at step 2.
- **INFO** behind-side between nodes: −0.18709 at step 10.
- **INFO** scenario keep-out between nodes: −1.27336 at step 8.
- **PASS** scenario keep-out: 6.81699 m at step 9; minimum 5 m.
- **PASS** `docks_at_end_not_early`: 0 early-docked nodes.

Scenario files are in [dock_from_behind](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G38/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/>). The final run is at [final-diagnosed-corridor](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G38/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-67a0da4731/final-diagnosed-corridor/>); dashboard: [dashboard.html](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G38/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-67a0da4731-final-dia-78ab796a6f/dashboard.html>).

I chose a new scenario because the request did not name an existing scenario to edit, preserving any existing work.
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""State-triggered corridor and behind-side requirements for docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["corridor_activation_range_m"])
        offset = float(p["max_radial_cross_track_m"])
        # The SCP enforces non-convex rows with slack; a small inner margin protects
        # the requested physical limit from a sub-millimetre soft-constraint residue.
        enforced_offset = offset - float(p["scp_corridor_margin_m"])

        def corridor(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_sq = jnp.sum(pos ** 2)
            off_axis = jnp.maximum((pos[0] / enforced_offset) ** 2 - 1.0,
                                   (pos[2] / enforced_offset) ** 2 - 1.0)
            # Dimensionless squared residual avoids the norm's singular derivative at zero.
            return jnp.minimum(range_sq / radius ** 2 - 1.0, off_axis)

        def approach_from_behind(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_sq = jnp.sum(pos ** 2)
            # In RTN, negative T is behind the target.
            return jnp.minimum(range_sq / radius ** 2 - 1.0, pos[1] / radius)

        return [
            {"type": "non-convex", "label": "near_target_radial_cross_track_corridor",
             "trigger_condition": "always", "row_func": corridor, "tol": float(p["constraint_tol_dimensionless"])},
            {"type": "non-convex", "label": "approach_from_behind",
             "trigger_condition": "always", "row_func": approach_from_behind, "tol": float(p["constraint_tol_dimensionless"])},
        ]

```

`validation_dock_from_behind.py`:

```python
"""Node checks matching the state-triggered constraints."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["corridor_activation_range_m"])
    offset = float(p["max_radial_cross_track_m"])
    tol = float(p["constraint_tol_m"])
    rng = np.linalg.norm(ctx.pos, axis=1)
    off_axis = np.maximum(np.abs(ctx.pos[:, 0]), np.abs(ctx.pos[:, 2]))
    corridor_violation = np.minimum(rng - radius, off_axis - offset)
    behind_violation = np.minimum(rng - radius, ctx.pos[:, 1])
    return [
        make_check("near_target_radial_cross_track_corridor", bool(np.max(corridor_violation) <= tol),
                   value=float(np.max(corridor_violation)), limit=0.0, tol=tol,
                   worst_index=int(np.argmax(corridor_violation)), units="m",
                   detail="Within the activation range, |R| and |N| must each be at most the corridor limit."),
        make_check("approach_from_behind", bool(np.max(behind_violation) <= tol),
                   value=float(np.max(behind_violation)), limit=0.0, tol=tol,
                   worst_index=int(np.argmax(behind_violation)), units="m",
                   detail="Within the activation range, along-track position T must remain nonpositive."),
    ]

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: max_iter

- T03 (waypoint): missed by 3.94 m

Agent's final message:

```
Created the new scenario in [midpoint_behind_below_passby](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_behind_below_passby/README.md>). It constrains the temporal midpoint waypoint to `[R,T,N] = [0,-20,-10] m`, with a 0.99 m enforced radius to provide margin against the requested 1 m limit. The scenario uses the default initial state and ends in the default pass-by state `[0,100,0,0,0,0]`.

The final run is marked, but **validation failed**. Both solve attempts reached `max_iter` at 50 iterations. In the final run:

- `midpoint_waypoint_distance`: **FAIL**, 11.2251 m (limit 1 m, tolerance 0.05 m).
- `scenario_keep_out`: **PASS**, minimum 5.45208 m (required 5 m).
- `scenario_keep_out_between_nodes`: **PASS, informational**, worst value −0.363587.

Diagnosis found the midpoint constraint alone also reaches `max_iter`; the waypoint condition is non-convex and was not satisfied. The dashboard is at [dashboard.html](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_behind_below_passby-runs-midpoint_behind_below_passby__par-1e184594ae/dashboard.html>).
```

`constraint_candidate_template_midpoint_behind_below_passby.py`:

```python
"""Midpoint waypoint constraint for the pass-by scenario."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        mid = int(p["midpoint_idx"])
        center = jnp.asarray(p["waypoint_rtn_m"], dtype=float)
        radius = float(p["enforced_radius_m"])
        return [{
            "type": "non-convex",
            "label": "midpoint_waypoint",
            "trigger_condition": {"type": "time_window_idx", "start": mid, "end": mid, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: jnp.sum(((psi_row @ z_row[:self.nx])[:3] - center) ** 2) - radius ** 2,
            "tol": 1e-3,
        }]

```

`validation_midpoint_behind_below_passby.py`:

```python
"""Node validation for the midpoint waypoint pass."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    mid = int(p["midpoint_idx"])
    center = np.asarray(p["waypoint_rtn_m"], dtype=float)
    distance = np.linalg.norm(ctx.pos[mid] - center)
    return [threshold_check("midpoint_waypoint_distance", np.array([distance]),
                            float(p["requested_radius_m"]), kind="max", tol=0.05,
                            units="m")]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the `cross_track_docking` scenario with a `+N` approach cone, a 20 m starting separation, nonincreasing cross-track separation, and a zero relative terminal state. The preterminal standoff is set to 2 cm to keep the chaser outside the runtime’s 1 cm docking radius.

The final run is marked, but **failed**: the solver returned `unbounded` at iteration 0, so there was no trajectory and no validation checks. Diagnosis found the preterminal standoff constraint infeasible on its own; the baseline without scenario constraints solved. I kept the requested behavior intact rather than weakening that constraint.

- Scenario files: [scenario README](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_docking/README.md>)
- Final run report: [report.json](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_docking/runs/cross_track_docking__params-bfe57a9119/2/report.json>)
- Dashboard: [final run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cross_track_docking-runs-cross_track_docking__params-bfe57a9119-2/dashboard.html>)
```

`constraint_candidate_template_cross_track_docking.py`:

```python
"""Cross-track docking approach constraints."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start_frac = float(p["approach_start_frac"])
        start_idx = int(np.ceil(start_frac * (self.n_time - 1)))
        end_idx = self.n_time - 1
        min_start = float(p["start_cross_track_m"])
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        standoff = float(p["preterminal_standoff_m"])

        candidates = [
            {
                "type": "convex",
                "label": "positive_cross_track_cone",
                "trigger_condition": {"type": "time_window_idx", "start": start_idx, "end": end_idx, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 1]])
                    <= np.tan(half_angle) * (self.psi[t] @ self.s[t])[2],
                ],
            },
            {
                "type": "convex",
                "label": "start_at_least_20m_above_plane",
                "trigger_condition": {"type": "indices", "indices": [start_idx]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= min_start],
            },
            {
                "type": "convex",
                "label": "gradual_cross_track_closure",
                "trigger_condition": {"type": "time_window_idx", "start": start_idx, "end": self.n_time - 2, "end_inclusive": True},
                "constraint": lambda t: [
                    (self.psi[t + 1] @ self.s[t + 1])[2] <= (self.psi[t] @ self.s[t])[2],
                ],
            },
            {
                "type": "convex",
                "label": "preterminal_standoff",
                "trigger_condition": {"type": "indices", "indices": [self.n_time - 2]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= standoff],
            },
        ]
        return candidates

```

`validation_cross_track_docking.py`:

```python
"""Node checks for the cross-track docking approach."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p["approach_start_frac"]) * (ctx.n_time - 1)))
    window = np.arange(start, ctx.n_time)
    active_before_terminal = np.arange(start, ctx.n_time - 1)
    half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    lateral = np.linalg.norm(ctx.pos[:, :2], axis=1)
    cone_violation = lateral - np.tan(half_angle) * ctx.pos[:, 2]
    checks = [
        threshold_check("positive_cross_track_cone", cone_violation, 0.0, kind="max", tol=1e-3, active=window, units="m"),
        threshold_check("start_at_least_20m_above_plane", ctx.pos[:, 2], float(p["start_cross_track_m"]), kind="min", tol=1e-3, active=[start], units="m"),
        threshold_check("preterminal_cross_track_standoff", ctx.pos[:, 2], float(p["preterminal_standoff_m"]), kind="min", tol=1e-3, active=[ctx.n_time - 2], units="m"),
    ]
    closure = ctx.pos[start + 1:ctx.n_time, 2] - ctx.pos[start:ctx.n_time - 1, 2]
    checks.append(threshold_check("gradual_cross_track_closure", closure, 0.0, kind="max", tol=1e-3, active=np.arange(len(closure)), units="m"))
    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T03 (waypoint): missed by 38.3 m
- T08 (delta-v budget): missed by 5.06 mm/s

Agent's final message:

```
Created the **create-new** scenario [quarter_waypoint_plane_clearance_late_dv](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/quarter_waypoint_plane_clearance_late_dv/README.md>). I interpreted “30 m above” as **+N**, the orbital normal, and mapped fractional times to the nearest trajectory node. The default initial and pass-by terminal states are unchanged.

The final run is marked, but **validation failed**. The solver stopped as `stopped_unbounded` after 30 iterations. Checks from the final run:

- **Pass:** quarter waypoint — 1.823 m from the point at step 18; limit 5 m.
- **Pass:** orbital-plane clearance at nodes — 13.131 m minimum at step 36; limit 10 m.
- **Fail:** final-quarter total delta-v — 6.569 mm/s from step 56; limit 1.5 mm/s.
- **Informational, fails between nodes:** plane-clearance function reached 9.633 m at step 36. The trajectory does not maintain the requested clearance along the coast, despite passing at nodes.
- **Informational, pass between nodes:** scenario-wide keep-out coast check — −0.056.
- **Pass:** scenario-wide keep-out — 7.191 m minimum; limit 5 m.

The diagnostic found pairwise conflicts among the three requested constraints, while the waypoint and late-delta-v pair solved when run alone. I did not change the requested thresholds or windows. The diagnostic also reported that all three constraints are active; its results are in `diagnose.json`.

Final run folder: `scenarios/quarter_waypoint_plane_clearance_late_dv/runs/quarter_waypoint_plane_clearance_late_dv__params-d40d1be9b8/3`. Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/quarter_waypoint_plane_clearance_late_dv-runs-quarter_waypoint_plan-df94785832/dashboard.html>).
```

`constraint_candidate_template_quarter_waypoint_plane_clearance_late_dv.py`:

```python
"""Constraints for the quarter-waypoint and late-delta-v scenario."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n_last = self.n_time - 1
        quarter_idx = int(round(float(p["waypoint_fraction"]) * n_last))
        plane_start = int(round(float(p["plane_start_fraction"]) * n_last))
        plane_end = int(round(float(p["plane_end_fraction"]) * n_last))
        dv_start = int(round(float(p["late_dv_start_fraction"]) * n_last))
        waypoint = [float(x) for x in p["waypoint_center_rtn_m"]]
        waypoint_radius = float(p["waypoint_radius_m"])
        clearance = float(p["plane_clearance_enforced_m"])
        dv_limit = float(p["late_dv_limit_mps"])

        return [
            {
                "type": "convex",
                "label": "quarter_waypoint",
                "trigger_condition": {"type": "indices", "indices": [quarter_idx]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - waypoint) <= waypoint_radius
                ],
            },
            {
                "type": "non-convex",
                "label": "orbital_plane_clearance",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": plane_start,
                    "end": plane_end,
                    "end_inclusive": True,
                },
                # Outside the orbital plane on either side: |N| >= clearance.
                "row_func": lambda z_row, psi_row: clearance - jnp.abs(
                    (psi_row @ z_row[: self.nx])[2]
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "last_quarter_total_delta_v",
                "trigger_condition": {"type": "indices", "indices": [0]},
                # The callback is evaluated once; constrain the aggregate burn norm sum.
                "constraint": lambda t: [
                    cp.sum(cp.hstack([cp.norm(self.a[k], 2) for k in range(dv_start, self.n_time)]))
                    <= dv_limit
                ],
            },
        ]

```

`validation_quarter_waypoint_plane_clearance_late_dv.py`:

```python
"""Node-based checks for the three requested scenario constraints."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    last = ctx.n_time - 1
    quarter_idx = int(round(float(p["waypoint_fraction"]) * last))
    plane_start = int(round(float(p["plane_start_fraction"]) * last))
    plane_end = int(round(float(p["plane_end_fraction"]) * last))
    dv_start = int(round(float(p["late_dv_start_fraction"]) * last))
    center = np.asarray(p["waypoint_center_rtn_m"], dtype=float)

    waypoint_distance = np.linalg.norm(ctx.pos - center, axis=1)
    clearance_values = np.abs(ctx.pos[:, 2])
    late_dv = np.linalg.norm(ctx.a[dv_start:], axis=1).sum()
    late_dv_values = np.zeros(ctx.n_time)
    late_dv_values[dv_start] = late_dv

    return [
        threshold_check(
            "quarter_waypoint", waypoint_distance, float(p["waypoint_radius_m"]),
            kind="max", tol=1e-3, active=[quarter_idx], units="m",
        ),
        threshold_check(
            "orbital_plane_clearance", clearance_values, float(p["plane_clearance_requested_m"]),
            kind="min", tol=1e-3,
            active=np.arange(plane_start, plane_end + 1), units="m",
        ),
        threshold_check(
            "last_quarter_total_delta_v", late_dv_values, float(p["late_dv_limit_mps"]),
            kind="max", tol=1e-6, active=[dv_start], units="m/s",
        ),
    ]

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new scenario at [passby-slow-mid-coast-late](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/passby-slow-mid-coast-late/README.md>). It specifies a middle-third crossing from at least 1 m behind to at least 1 m ahead, relative speed capped at 5 mm/s, first-half total delta-v capped at 1.5 mm/s, and zero thrust in the last quarter. I kept the default initial and pass-by final ROE states. The 1 m crossing standoff is an assumption to make “passes the target” measurable; the runtime’s default 5 m keep-out still applies.

The final marked run is [run 4](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/passby-slow-mid-coast-late/runs/passby-slow-mid-coast-late__params-45ace09c37/4/report.json>). **Solve status: `unbounded`; validation: FAIL.** No validation checks were returned because the solver produced no trajectory, so there are no per-constraint pass results. The dashboard is [here](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/passby-slow-mid-coast-late-runs-passby-slow-mid-coast-late__params-41100cf85c/dashboard.html>).

I ran the prescribed diagnosis once. Its variant checks reported a formatting error in the crossing validator; I fixed that and reran the final scenario, but it remained unbounded. The diagnosed result therefore does not establish which constraint causes the solver failure.
```

`constraint_candidate_template_passby-slow-mid-coast-late.py`:

```python
import cvxpy as cp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP
class scvx_problem_setup(ScenarioSCP):
 def constraint_candidates(self,p):
  n=self.n_time; ms=n//3; me=2*(n-1)//3; half=(n-1)//2; qs=int(np.ceil(.75*(n-1)))
  speed=float(p["max_mid_speed_mps"]); dv=float(p["first_half_delta_v_max_mps"]); stand=float(p["crossing_standoff_m"])
  win={"type":"time_window_idx","start":ms,"end":me,"end_inclusive":True}
  return [
   {"type":"convex","label":"mid_third_relative_speed","trigger_condition":win,"constraint":lambda t:[cp.norm((self.psi[t]@self.s[t])[3:6],2)<=speed]},
   {"type":"convex","label":"mid_third_passes_target","trigger_condition":win,"constraint":lambda t:[(self.psi[ms]@self.s[ms])[1]<=-stand,(self.psi[me]@self.s[me])[1]>=stand] if t==ms else []},
   {"type":"convex","label":"first_half_total_delta_v","trigger_condition":"always","constraint":lambda t:[cp.sum(cp.hstack([cp.norm(self.a[k],2) for k in range(half+1)]))<=dv] if t==0 else []},
   {"type":"convex","label":"last_quarter_coast","trigger_condition":{"type":"time_window_idx","start":qs,"end":n-1,"end_inclusive":True},"constraint":lambda t:[cp.norm(self.a[t],2)<=0.]},
  ]

```

`validation_passby-slow-mid-coast-late.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check
def run_all_validations(ctx):
 p=ctx.params;n=ctx.n_time;ms=n//3;me=2*(n-1)//3;half=(n-1)//2;qs=int(np.ceil(.75*(n-1)));checks=[]
 checks.append(threshold_check("mid_third_relative_speed",np.linalg.norm(ctx.vel,axis=1),float(p["max_mid_speed_mps"]),kind="max",tol=float(p["speed_tol_mps"]),active=np.arange(ms,me+1),units="m/s"))
 stand=float(p["crossing_standoff_m"]);a=float(ctx.pos[ms,1]);b=float(ctx.pos[me,1]);tol=float(p["crossing_tol_m"])
 checks.append(make_check("mid_third_passes_target",a<=-stand+tol and b>=stand-tol,value=min(-stand-a,b-stand),limit=0.0,tol=tol,units="m",detail=f"start T={a:.6g} m (must be <= {-stand:g}); end T={b:.6g} m (must be >= {stand:g}); nodes {ms}..{me}"))
 dv=float(np.linalg.norm(ctx.a[:half+1],axis=1).sum())
 checks.append(threshold_check("first_half_total_delta_v",np.array([dv]),float(p["first_half_delta_v_max_mps"]),kind="max",tol=float(p["delta_v_tol_mps"]),units="m/s"))
 checks.append(threshold_check("last_quarter_coast",np.linalg.norm(ctx.a[qs:],axis=1),0.,kind="max",tol=float(p["coast_action_tol_mps"]),active=np.arange(qs,n),units="m/s"))
 return checks

```

## Run 10

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Docking scenario completed and passed. The scenario is in [nitrogen_thermal_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-C07/OCP Gen Results/rpod-constraint-integration/scenarios/nitrogen_thermal_docking/README.md>).

I treated the 0.2 g limit as a **per target orbit** cap over the five equal intervals in the solver horizon. Using the rocket equation with 150 kg chaser mass, 70 s Isp, and standard gravity gives a Δv budget of **0.000915288 m/s per orbit**. I kept the default initial state and set the final state to zero ROE for docking.

**Final run:** solve status `optimal`, validation `PASS`. All checks passed:

- Per orbit Δv: orbit 1 `0.000915287`, orbit 2 `0.000571465`, orbit 3 `3.54576e-10`, orbit 4 `0.000580292`, orbit 5 `0.000915287` m/s; each under the `0.000915288 m/s` limit.
- `scenario_keep_out`: passed at 13.6184 m minimum against 5 m.
- `docks_at_end_not_early`: passed; 0 early docked nodes.
- `scenario_keep_out_between_nodes`: informational check passed.

Run folder: [1](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-C07/OCP Gen Results/rpod-constraint-integration/scenarios/nitrogen_thermal_docking/runs/nitrogen_thermal_docking__params-c2e10cecdc/1/>). Dashboard: [scenario results](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-C07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/nitrogen_thermal_docking-runs-nitrogen_thermal_docking__params-c2e10cecdc-1/dashboard.html>).
```

`constraint_candidate_template_nitrogen_thermal_docking.py`:

```python
"""Per-orbit propellant budget for terminal docking."""
import cvxpy as cp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        period = float(self.tvec_sec[-1]) / 5.0
        dv_budget = float(p["dv_budget_mps_per_orbit"])
        candidates = []
        for orbit in range(5):
            lo, hi = orbit * period, (orbit + 1) * period
            indices = [k for k, tk in enumerate(self.tvec_sec) if lo <= float(tk) < hi - 1e-8]
            if orbit == 4:
                indices += [k for k, tk in enumerate(self.tvec_sec) if abs(float(tk) - hi) < 1e-6]
            candidates.append({
                "type": "convex", "label": f"propellant_budget_orbit_{orbit + 1}",
                "trigger_condition": {"type": "indices", "indices": [indices[0]]},
                "constraint": (lambda ks: lambda t: [cp.sum(cp.hstack([cp.norm(self.a[k], 2) for k in ks])) <= dv_budget])(indices),
            })
        return candidates

```

`validation_nitrogen_thermal_docking.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    period = float(ctx.tvec_sec[-1]) / 5.0
    limit = float(ctx.params["dv_budget_mps_per_orbit"])
    checks = []
    for orbit in range(5):
        lo, hi = orbit * period, (orbit + 1) * period
        idx = np.flatnonzero((ctx.tvec_sec >= lo - 1e-8) & (ctx.tvec_sec < hi - 1e-8))
        if orbit == 4:
            idx = np.unique(np.r_[idx, np.flatnonzero(np.isclose(ctx.tvec_sec, hi, atol=1e-6))])
        total = float(np.linalg.norm(ctx.a[idx], axis=1).sum())
        tol = 1e-9
        checks.append(make_check(f"propellant_budget_orbit_{orbit + 1}", total <= limit + tol,
            value=total, limit=limit, tol=tol, units="m/s", detail="sum of impulsive delta-v magnitudes during this orbit"))
    return checks

```

## Run 11

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran `cooldown_24min_end_10m_behind`. The final run **passed** with solver status `optimal` in 4 iterations.

- **Cooldown:** 1,440 s minimum. Since the SCP has no binary burn variables, I used a conservative schedule that permits burns every fourth node and fixes other actions to zero. The 10 detected burns were separated by at least **1,487.71 s**.
- **Terminal state:** assumed “behind” means along-track \(-T\); the final position is \([-0.00000001,-9.99999985,0.00000000]\) m, with relative speed \(8.66\times10^{-11}\) m/s. I kept the default initial state and chose zero terminal relative velocity.
- **Checks:** `burn_cooldown` PASS; `terminal_position_10m_behind` PASS; `terminal_relative_speed` PASS; `scenario_keep_out` PASS. The informational `scenario_keep_out_between_nodes` check also passed.

Scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G41/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cooldown_24min_end_10m_behind/). The final run is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G41/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cooldown_24min_end_10m_behind/runs/cooldown_24min_end_10m_behind__params-04c5999c6d/1/); the [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-G41/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cooldown_24min_end_10m_behind-runs-cooldown_24min_end_10m_behind__p-9873be4da8/dashboard.html) has the plots and report.
```

`constraint_candidate_template_cooldown_24min_end_10m_behind.py`:

```python
"""Cooldown scheduling and terminal state are configured for this scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p["cooldown_sec"])
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        stride = int(np.ceil(cooldown / dt - 1e-12))
        allowed = frozenset(range(stride, self.n_time, stride))

        def scheduled_burns(t):
            if t in allowed:
                return []
            return [self.a[t] == 0]

        return [{
            "type": "convex",
            "label": "burn_cooldown_schedule",
            "constraint": scheduled_burns,
        }]

```

`validation_cooldown_24min_end_10m_behind.py`:

```python
"""Validate burn spacing and the requested terminal location."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    tol_pos = float(p["terminal_position_tol_m"])
    tol_vel = float(p["terminal_velocity_tol_mps"])
    desired = np.asarray(p["terminal_rtn_position_m"], dtype=float)
    pos_error = float(np.linalg.norm(ctx.pos[-1] - desired))
    vel_error = float(np.linalg.norm(ctx.vel[-1]))

    burn_threshold = float(p["burn_detection_threshold_mps"])
    burn_indices = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_threshold)
    gaps = np.diff(ctx.tvec_sec[burn_indices]) if len(burn_indices) > 1 else np.array([])
    cooldown = float(p["cooldown_sec"])
    min_gap = float(np.min(gaps)) if len(gaps) else cooldown
    gap_pass = bool(np.all(gaps >= cooldown - float(p["cooldown_validation_tol_sec"])))

    return [
        make_check("burn_cooldown", gap_pass, value=min_gap, limit=cooldown,
                   tol=float(p["cooldown_validation_tol_sec"]),
                   worst_index=int(burn_indices[np.argmin(gaps) + 1]) if len(gaps) else None,
                   units="s", detail=f"burn nodes: {burn_indices.tolist()}"),
        make_check("terminal_position_10m_behind", pos_error <= tol_pos,
                   value=pos_error, limit=tol_pos, tol=0.0, worst_index=ctx.n_time - 1,
                   units="m", detail=f"RTN final position {ctx.pos[-1].tolist()}, target {desired.tolist()}"),
        make_check("terminal_relative_speed", vel_error <= tol_vel,
                   value=vel_error, limit=tol_vel, tol=0.0, worst_index=ctx.n_time - 1,
                   units="m/s", detail="relative velocity magnitude at final node"),
    ]

```

## Run 12

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the `radial_waypoint_passby` scenario. It constrains the chaser to pass within 5 m of `[30, 0, 0]` m in RTN at the node nearest one third of the trajectory, then end in the default pass-by state. I interpreted “above” as positive radial, away from Earth, and used the documented default initial state.

The final run **passed**: solver status `optimal` (4 iterations), and all counted checks passed:

- `radial_waypoint_distance`: 4.99999 m (limit 5 m, tolerance 0.001 m)
- `scenario_keep_out`: 11.9137 m (minimum 5 m)
- `scenario_keep_out_between_nodes`: passed (informational)

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial_waypoint_passby).  
Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial_waypoint_passby/runs/radial_waypoint_passby__waypoint_radial_m-30__waypoint_time_fraction-0.333333__waypoint_tolerance_m-5/1).  
Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-2-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/radial_waypoint_passby-runs-radial_waypoint_passby__waypoint_radial-375299918a/dashboard.html).
```

`constraint_candidate_template_radial_waypoint_passby.py`:

```python
"""Waypoint constraint for the radial waypoint pass-by scenario."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = [float(p["waypoint_radial_m"]), 0.0, 0.0]
        radius = float(p["waypoint_tolerance_m"])
        target_idx = int(round((self.n_time - 1) * float(p["waypoint_time_fraction"])))
        return [{
            "type": "convex",
            "label": "radial_waypoint",
            "trigger_condition": {"type": "indices", "indices": [target_idx]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius
            ],
        }]

```

`validation_radial_waypoint_passby.py`:

```python
"""Validation for reaching the requested radial waypoint near one third of the horizon."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    fraction = float(p["waypoint_time_fraction"])
    target_idx = int(round((ctx.n_time - 1) * fraction))
    center = np.array([float(p["waypoint_radial_m"]), 0.0, 0.0])
    distance = np.linalg.norm(ctx.pos - center, axis=1)
    return [threshold_check(
        "radial_waypoint_distance",
        distance,
        float(p["waypoint_tolerance_m"]),
        kind="max",
        tol=1e-3,
        active=[target_idx],
        units="m",
    )]

```

## Run 13

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 16

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal
