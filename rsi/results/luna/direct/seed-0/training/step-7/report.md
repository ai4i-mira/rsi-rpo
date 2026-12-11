# Report

5 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 8.2 deg

Agent's final message:

```
Created the new `dock_behind_camera_10deg` scenario. I assumed “from behind” means the chaser approaches on the \(-T\) side, so the camera’s line of sight to the target is centered on \(+T\). The initial state remains the default 100 m behind; the final state is the target, so the scenario attempts a docking.

For nodes at range \(\le 25\) m, the camera constraint is
\[
\sqrt{R^2+N^2} \le \tan(10^\circ)(-T), \qquad T<0.
\]
The non-convex constraint uses a 20 mm inward margin to account for soft enforcement; validation checks the requested boundary with a 1 mm tolerance. The scenario-wide 5 m keep-out through 80% remains at its default.

**Final run: FAIL.** The solver reported `max_w` after 42 iterations. The camera check failed by **0.212757 m at step 70**. The scenario keep-out, its between-node informational check, and `docks_at_end_not_early` passed. The prescribed diagnosis found the camera constraint binding; with no scenario constraint, the camera validation also fails. I stopped without sweeping the window or geometry.

- Scenario: [scenario README](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-C08/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_camera_10deg/README.md>)
- Final run: [report.json](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-C08/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_camera_10deg/runs/dock_behind_camera_10deg-a71a761f/3/report.json>)
- Diagnosis: [diagnose.json](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-C08/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_camera_10deg/diagnose.json>)
- Dashboard: [final run dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-C08/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_camera_10deg-runs-dock_behind_camera_10deg-a71a761f-3/dashboard.html>)
```

`constraint_candidate_template_dock_behind_camera_10deg.py`:

```python
import jax.numpy as jnp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
  def constraint_candidates(self, p):
    radius = float(p["camera_activation_range_m"])
    tangent = jnp.tan(jnp.deg2rad(float(p["camera_half_angle_deg"])))

    def camera_cone(z_row, psi_row):
        rtn = psi_row @ z_row[:self.nx]
        pos = rtn[:3]
        rng = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
        # Chaser is behind (-T); target's line of sight is therefore +T.
        # A 20 mm inward margin compensates for the runtime's soft non-convex enforcement.
        h = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - tangent * (-pos[1]) + 0.02
        return jnp.where(rng <= radius, h, -1.0)

    return [{
        "type": "non-convex",
        "label": "target_visible_in_10deg_camera_from_25m",
        "trigger_condition": "always",
        "row_func": camera_cone,
        "tol": 1e-3,
        "coast": True,
    }]

```

`validation_dock_behind_camera_10deg.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["camera_activation_range_m"])
    half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
    rng = np.linalg.norm(ctx.pos, axis=1)
    active = rng <= radius
    # For a behind approach, -T must be positive and off-axis distance must
    # fit within the camera cone centered on the target's +T line of sight.
    off_axis = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])
    allowance = np.tan(half_angle) * (-ctx.pos[:, 1])
    residual = off_axis - allowance
    failures = np.flatnonzero(active & (residual > 1e-3))
    worst = int(failures[np.argmax(residual[failures])]) if failures.size else (
        int(np.flatnonzero(active)[np.argmax(residual[active])]) if np.any(active) else None
    )
    value = float(residual[worst]) if worst is not None else None
    passed = (not failures.any()) and (not np.any(active & (ctx.pos[:, 1] >= 0.0)))
    return [make_check(
        "target_visible_in_10deg_camera_from_25m", passed,
        value=value, limit=0.0, tol=1e-3, worst_index=worst, units="m",
        detail=(f"active nodes (range <= {radius:g} m): {int(active.sum())}; "
                "chaser must remain behind (-T) and target LOS within camera half-angle"),
    )]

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
The scenario passed and its final run is marked.

- **Keep-out:** stay at least 15 m from the target through the node cutoff at 1,800 seconds before the horizon endpoint.
- **Approach:** during the final 1,800 seconds, stay within a 10° cone about the −T axis. The first approach node also requires at least 15 m of standoff.
- **Docking:** terminal state is `[0, 0, 0, 0, 0, 0]`.
- **Assumptions:** “behind” means −T, “about half an hour” means 1,800 seconds, and the starting state remains the documented default `[0, -100, 0, 0, 0, 0]`.

**Final run:** `converged_stagnation` (13 iterations), validation **PASS**.

- `appendage_sweep_keep_out`: PASS, worst 15.0038 m (minimum 15 m, tolerance 0.001 m).
- `behind_approach_cone`: PASS, worst residual 5.75813e-07 m (maximum 0 m, tolerance 0.001 m).
- `approach_standoff_at_entry`: PASS, 15 m (minimum 15 m, tolerance 0.001 m).
- `appendage_sweep_keep_out_between_nodes`: informational; worst coast residual 0.00145626, which does not count toward PASS/FAIL.
- `scenario_keep_out_between_nodes`: informational; worst −10.0812.
- `scenario_keep_out`: PASS, worst 15.7099 m (minimum 5 m).
- `docks_at_end_not_early`: PASS, zero early-docked nodes.

Run folder: [final run](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-C19/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/tumbling_target_15m_10deg/runs/tumbling_target_15m_10deg-c43e0776/1)

Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-C19/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/tumbling_target_15m_10deg-runs-tumbling_target_15m_10deg-c43e0776-1/dashboard.html)
```

`constraint_candidate_template_tumbling_target_15m_10deg.py`:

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
        radius = float(p["appendage_sweep_radius_m"])
        half_angle = float(p["approach_half_angle_deg"])
        lead = float(p["entry_lead_time_sec"])
        cutoff = float(self.tvec_sec[-1]) - lead
        cone_start = int(np.searchsorted(self.tvec_sec, cutoff, side="left"))
        cone_start = min(max(cone_start, 0), self.n_time - 1)
        return [
            {
                "type": "non-convex",
                "label": "appendage_sweep_keep_out",
                "trigger_condition": {"type": "time_window_sec", "start_sec": 0.0,
                                      "end_sec": cutoff, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: radius - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": cone_start,
                                      "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: (
                    [cp.norm((self.psi[t] @ self.s[t])[[0, 2]], 2)
                     <= np.tan(np.deg2rad(half_angle)) * (-(self.psi[t] @ self.s[t])[1])]
                    + ([(-(self.psi[t] @ self.s[t])[1]) >= radius] if t == cone_start else [])
                ),
            },
        ]

```

`validation_tumbling_target_15m_10deg.py`:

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
    radius = float(p["appendage_sweep_radius_m"])
    cutoff = float(ctx.tvec_sec[-1]) - float(p["entry_lead_time_sec"])
    active_keepout = np.flatnonzero(ctx.tvec_sec <= cutoff + 1e-9)
    checks.append(threshold_check("appendage_sweep_keep_out", np.linalg.norm(ctx.pos, axis=1), radius,
                                  kind="min", tol=1e-3, active=active_keepout, units="m"))
    start = int(np.searchsorted(ctx.tvec_sec, cutoff, side="left"))
    ids = np.arange(start, ctx.n_time)
    angle = float(p["approach_half_angle_deg"])
    depth = -ctx.pos[ids, 1]
    residual = np.linalg.norm(ctx.pos[ids][:, [0, 2]], axis=1) - np.tan(np.deg2rad(angle)) * depth
    checks.append(threshold_check("behind_approach_cone", residual, 0.0, kind="max", tol=1e-3,
                                  active=np.arange(len(ids)), units="m"))
    checks.append(threshold_check("approach_standoff_at_entry", depth[:1], radius, kind="min",
                                  tol=1e-3, active=np.arange(len(depth[:1])), units="m"))
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the `dock_min_31min` scenario with a zero terminal ROE state for docking and a burn opportunity schedule at least 1,860 seconds apart.

The final run is **not passing**. It reported the early-docking check as failed, and validation also errored because the new validation code references `checks` before initializing it. The diagnostic run then reported an import/validation error (`name 'checks'...`) and did not identify a constraint conflict. I stopped after that diagnosis rather than changing the scenario further.

The final run folder is [run 2](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_31min/runs/dock_min_31min-ea7889d6/2>); its dashboard is [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-G13/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_min_31min-runs-dock_min_31min-ea7889d6-2/dashboard.html>). The first run’s burn spacing check passed with a minimum observed gap of 2,231.57 seconds.
```

`constraint_candidate_template_dock_min_31min.py`:

```python
"""Docking endpoint with impulsive burns separated by at least 31 minutes."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p["min_burn_gap_sec"])
        times = self.tvec_sec
        # Keep only an evenly spaced lattice of burn opportunities. Its spacing is
        # rounded upward to a whole grid interval, so any two opportunities meet
        # the requested physical time separation.
        step_sec = float(times[1] - times[0])
        stride = max(1, int(__import__("math").ceil(min_gap_sec / step_sec)))
        allowed = set(range(0, self.n_time, stride))
        return [{
            "type": "convex",
            "label": "burns_at_least_31_min_apart",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "stay_clear_until_final_approach",
            "trigger_condition": {"type": "time_window_idx", "start": 0,
                                  "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.01 - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "coast": False,
            "tol": 1e-4,
        }]

```

`validation_dock_min_31min.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    gap = float(p["min_burn_gap_sec"])
    burn_eps = float(p["burn_zero_tol_mps"])
    active = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_eps)
    gaps = np.diff(ctx.tvec_sec[active]) if active.size > 1 else np.array([gap])
    worst = float(np.min(gaps))
    idx = int(np.argmin(gaps)) if active.size > 1 else None
    checks.append(make_check("minimum_burn_spacing", worst >= gap - 1.0, value=worst,
                       limit=gap, tol=1.0, worst_index=idx, units="s",
                       detail=f"burn nodes: {active.tolist()}"))
    end = ctx.n_time - 3
    range_m = np.linalg.norm(ctx.pos, axis=1)
    checks.append(make_check("stay_clear_until_final_approach",
                       bool(np.all(range_m[:end + 1] >= 0.01 - 1e-4)),
                       value=float(np.min(range_m[:end + 1])), limit=0.01,
                       tol=1e-4, worst_index=int(np.argmin(range_m[:end + 1])),
                       units="m"))
    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Implemented the new `dock_from_behind_10m_corridor` scenario. It starts at the default 100 m behind the target, ends at the target, and applies the 10 m range gate to the combined radial and cross-track offset, √(R²+N²) ≤ 0.5 m.

The final run was started, but the command wrapper returned after about 30 seconds without the solve summary or a completion handle. I can’t confirm its solve status, validation checks, final marker, or dashboard path, so I can’t report the scenario as passing.
```

`constraint_candidate_template_dock_from_behind_10m_corridor.py`:

```python
"""Scenario SCP constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["alignment_range_m"])
        offset = float(p["alignment_offset_m"])

        def alignment_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            transverse_m = jnp.sqrt(position[0] ** 2 + position[2] ** 2 + 1e-8)
            # Positive means violated; fixed negative residual outside the requested gate.
            return jnp.where(range_m <= radius, transverse_m - (offset - 0.001), -1.0)

        return [{
            "type": "non-convex",
            "label": "near_target_alignment",
            "trigger_condition": "always",
            "row_func": alignment_row,
            "tol": 1e-3,
        }]

```

`validation_dock_from_behind_10m_corridor.py`:

```python
"""Independent node checks for the requested corridor."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_m = np.linalg.norm(ctx.pos, axis=1)
    transverse_m = np.sqrt(ctx.pos[:, 0] ** 2 + ctx.pos[:, 2] ** 2)
    active = np.flatnonzero(range_m <= float(p["alignment_range_m"]) + 1e-9)
    return [threshold_check(
        "near_target_alignment", transverse_m, float(p["alignment_offset_m"]),
        kind="max", tol=1e-3, active=active, units="m"
    )]

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the **`radial_below_docking`** scenario. It constrains the final 25% to a 10° cone around the inward radial axis, starts at least 30 m below the target, and requires the radial standoff to decrease across approach steps. The terminal state is set to zero ROE for docking; the default initial state is unchanged.

**The scenario did not pass.** Its final run is marked at `OCP Gen Results/rpod-constraint-integration/scenarios/radial_below_docking/runs/radial_below_docking-a4d8be32/1`. The solver reported infeasible warm starts, then terminated as `unbounded`; no trajectory or validation checks were produced. The diagnostic run did not yield a diagnosis report, so I can’t determine whether the issue is a constraint conflict or numerical/runtime behavior.

Assumption: “directly below” means the inward `-R` radial direction, and “gradually” means nonincreasing radial standoff at each approach node. The 0.02 m preterminal standoff encodes reaching the target only at the end while allowing for the solver’s terminal docking behavior.
```

`constraint_candidate_template_radial_below_docking.py`:

```python
"""Final radial approach from below with gradual closure."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.floor(float(p["approach_start_frac"]) * (self.n_time - 1)))
        end = self.n_time - 1
        half_angle = np.deg2rad(float(p["approach_half_angle_deg"]))
        standoff = float(p["approach_start_standoff_m"])
        min_preterminal = float(p["minimum_preterminal_standoff_m"])
        cone = {
            "type": "convex", "label": "final_radial_approach_cone",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[1:3], 2)
                <= np.tan(half_angle) * (-(self.psi[t] @ self.s[t])[0]),
                -(self.psi[t] @ self.s[t])[0] >= min_preterminal if t < end else True,
            ],
        }
        # The start condition is kept separate to make its active node explicit.
        start_condition = {
            "type": "convex", "label": "approach_starts_30m_below",
            "trigger_condition": {"type": "indices", "indices": [start]},
            "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= standoff],
        }
        close = {
            "type": "convex", "label": "gradual_radial_closure",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end - 1, "end_inclusive": True},
            "constraint": lambda t: [
                - (self.psi[t + 1] @ self.s[t + 1])[0] <= -(self.psi[t] @ self.s[t])[0],
                -(self.psi[t] @ self.s[t])[0] >= min_preterminal,
            ],
        }
        return [cone, start_condition, close]

```

`validation_radial_below_docking.py`:

```python
import numpy as np
from validation_tools import threshold_check, make_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.floor(float(p["approach_start_frac"]) * (ctx.n_time - 1)))
    active = np.arange(start, ctx.n_time)
    end = ctx.n_time - 1
    ang = np.deg2rad(float(p["approach_half_angle_deg"]))
    axial = -ctx.pos[:, 0]
    off_axis = np.linalg.norm(ctx.pos[:, 1:3], axis=1)
    cone_residual = off_axis - np.tan(ang) * axial
    checks = [
        threshold_check("final_radial_approach_cone", cone_residual, 0.0, kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("approach_starts_30m_below", axial, float(p["approach_start_standoff_m"]), kind="min", tol=1e-3, active=[start], units="m"),
    ]
    diffs = axial[start + 1:] - axial[start:-1]
    if diffs.size:
        i = int(np.argmax(diffs))
        checks.append(make_check("gradual_radial_closure", np.all(diffs <= 1e-3), value=diffs[i], limit=0.0, tol=1e-3, worst_index=start+i, units="m per step"))
    preterminal = np.arange(start, end)
    checks.append(threshold_check("no_early_arrival", axial, float(p["minimum_preterminal_standoff_m"]), kind="min", tol=1e-3, active=preterminal, units="m"))
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `tilted_ellipsoid_passby` scenario. The chaser must remain outside the ellipsoid at every node and along each coast. I interpreted the 40 m axis as tilted 30° from along-track toward radial; both perpendicular semi-axes are 10 m. The standard pass-by start and end states were retained.

The final run **passed**: solver status `optimal` (19 iterations), with the ellipsoid check and scenario-wide keep-out check passing. The informational between-node ellipsoid check also passed.

- [Scenario files](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/tilted_ellipsoid_passby/README.md>)
- [Final run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/tilted_ellipsoid_passby/runs/tilted_ellipsoid_passby-cbe4bb64/1>)
- [Dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tilted_ellipsoid_passby-runs-tilted_ellipsoid_passby-cbe4bb64-1/dashboard.html>)
```

`constraint_candidate_template_tilted_ellipsoid_passby.py`:

```python
"""Scenario SCP constraints for a tilted ellipsoidal keep-out."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        a = float(p["ellipsoid_long_axis_m"])
        b = float(p["ellipsoid_short_axis_m"])
        theta = np.deg2rad(float(p["ellipsoid_tilt_deg"]))
        start = int(p["ellipsoid_activation_start_idx"])
        end = int(p["ellipsoid_activation_end_idx"])

        def outside_ellipsoid(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r, t, n = rtn[0], rtn[1], rtn[2]
            u = np.sin(theta) * r + np.cos(theta) * t
            v = np.cos(theta) * r - np.sin(theta) * t
            return 1.0 - (u / a) ** 2 - (v / b) ** 2 - (n / b) ** 2

        return [{
            "type": "non-convex",
            "label": "tilted_ellipsoid_keep_out",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "row_func": outside_ellipsoid,
            "tol": float(p["ellipsoid_validation_tol"]),
        }]

```

`validation_tilted_ellipsoid_passby.py`:

```python
"""Node validation for the tilted ellipsoidal keep-out."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    a = float(p["ellipsoid_long_axis_m"])
    b = float(p["ellipsoid_short_axis_m"])
    theta = np.deg2rad(float(p["ellipsoid_tilt_deg"]))
    start = int(p["ellipsoid_activation_start_idx"])
    end = min(int(p["ellipsoid_activation_end_idx"]), ctx.n_time - 1)
    active = np.arange(start, end + 1)
    r, t, n = ctx.pos[active].T
    u = np.sin(theta) * r + np.cos(theta) * t
    v = np.cos(theta) * r - np.sin(theta) * t
    normalized_radius_sq = (u / a) ** 2 + (v / b) ** 2 + (n / b) ** 2
    clearance_residual = 1.0 - normalized_radius_sq
    worst_local = int(np.argmax(clearance_residual))
    tol = float(p["ellipsoid_validation_tol"])
    return [make_check(
        "tilted_ellipsoid_keep_out",
        np.all(clearance_residual <= tol),
        value=clearance_residual[worst_local], limit=0.0, tol=tol,
        worst_index=int(active[worst_local]), units="dimensionless",
        detail="1 - normalized ellipsoid radius squared; must be <= 0",
    )]

```

## Run 7

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the `dock_behind_radial_alignment` scenario. It preserves the default initial state (about 100 m behind the target) and sets the terminal state to the target for docking. When target-relative range is at most 20 m, it limits radial offset, `sqrt(R² + N²)`, to 1.5 m. Validation uses a 1 mm tolerance.

The final run **passed**: solver status `optimal` in 18 iterations. The radial offset check passed at 26 in-range nodes, with a worst value of 1.5 m at step 62. The automatic between-node check, scenario keep-out, and `docks_at_end_not_early` checks also passed.

Run folder: [run 2](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-G05/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_radial_alignment/runs/dock_behind_radial_alignment-ba20efb0/2>)

Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-G05/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_radial_alignment-runs-dock_behind_radial_alignment-ba20efb0-2/dashboard.html>)
```

`constraint_candidate_template_dock_behind_radial_alignment.py`:

```python
"""Constraint candidate for docking with radial alignment near the target."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_limit = float(p["alignment_range_m"])
        radial_limit = float(p["max_radial_offset_m"])

        def radial_alignment(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            distance = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            radial_offset = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8)
            return jnp.where(distance <= range_limit, radial_offset - radial_limit, -1.0)

        return [{
            "type": "non-convex",
            "label": "radial_offset_within_20m",
            "trigger_condition": "always",
            "row_func": radial_alignment,
            "inactive_con_value": -1.0,
            "tol": 1e-3,
        }]

```

`validation_dock_behind_radial_alignment.py`:

```python
"""Node validation for the state-gated radial offset constraint."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    range_limit = float(p["alignment_range_m"])
    radial_limit = float(p["max_radial_offset_m"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    radial_offsets = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    active = ranges <= range_limit
    tol = 1e-3
    if not np.any(active):
        return [make_check("radial_offset_within_20m", False, value=None,
                           limit=radial_limit, tol=tol, units="m",
                           detail="No trajectory node entered the 20 m activation range.")]
    values = radial_offsets[active]
    indices = np.flatnonzero(active)
    worst_local = int(np.argmax(values))
    worst = float(values[worst_local])
    return [make_check(
        "radial_offset_within_20m", worst <= radial_limit + tol,
        value=worst, limit=radial_limit, tol=tol,
        worst_index=int(indices[worst_local]), units="m",
        detail=f"Checked {len(indices)} nodes at range <= {range_limit:g} m.",
    )]

```

## Run 8

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario. The final run **passes**: the solver was optimal, actual burns were at least 2,603.5 seconds apart (43 minutes is 2,580 seconds), the final position was approximately 10 m behind the target, and the scenario keep-out check passed. The coast keep-out check also passed and is informational.

I interpreted cooldown as a minimum interval between consecutive burns. Since burns are represented at discrete time nodes, I used a conservative schedule that permits burns only at nodes at least 2,580 seconds apart. The initial state remains the default; the final ROE is `[0, -10, 0, 0, 0, 0]`.

- Scenario: [README.md](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-G35/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cooldown_43min_end_10m_behind/README.md)
- Final run: `runs/cooldown_43min_end_10m_behind-6f8b569e/1`
- Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-7-batch-G35/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cooldown_43min_end_10m_behind-runs-cooldown_43min_end_10m_behind-6f8b569e-1/dashboard.html)
```

`constraint_candidate_template_cooldown_43min_end_10m_behind.py`:

```python
"""Convex constraints for the cooldown_43min_end_10m_behind scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p["cooldown_sec"])
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        spacing = int(np.ceil(cooldown / dt - 1e-12))
        allowed = set(range(0, self.n_time, spacing))
        return [{
            "type": "convex",
            "label": "burn_cooldown_schedule",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [cp.norm(self.a[t], 2) <= 0.0],
        }]

```

`validation_template_cooldown_43min_end_10m_behind.py`:

```python
"""Independent validation of cooldown and terminal standoff."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    tol_dv = float(p["burn_zero_tol_mps"])
    burn_idx = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > tol_dv)
    gaps = np.diff(ctx.tvec_sec[burn_idx]) if burn_idx.size > 1 else np.array([])
    cooldown = float(p["cooldown_sec"])
    cooldown_tol = float(p["cooldown_validation_tol_sec"])
    min_gap = float(np.min(gaps)) if gaps.size else float("inf")
    checks = [make_check("burn_cooldown", bool(np.all(gaps >= cooldown-cooldown_tol)), value=min_gap, limit=cooldown, tol=cooldown_tol, units="s", detail=f"burn nodes={burn_idx.tolist()}; minimum interval={min_gap:g} s") ]
    final_behind = -float(ctx.pos[-1,1])
    standoff = float(p["terminal_position_tol_m"])
    checks.append(make_check("end_10m_behind_target", abs(final_behind-10.0) <= standoff, value=final_behind, limit=10.0, tol=standoff, units="m", detail=f"final RTN position={ctx.pos[-1].tolist()} m; behind distance is -T"))
    return checks

```

## Run 9

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 16

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 18

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 19

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
