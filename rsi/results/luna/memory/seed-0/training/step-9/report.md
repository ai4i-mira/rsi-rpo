# Report

7 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T03 (waypoint): missed by 102 m

Agent's final message:

```
Created and ran the `two_sided_orbit_survey` scenario. The final run is marked **PASS** by validation, with solver status `stopped_unbounded` after 13 iterations.

- At step 30 (2.027 orbits), distance to `[+30, 0, 0]` m: **2.99977 m** (limit 3 m, tolerance 0.02 m) — pass.
- At step 59 (3.986 orbits), distance to `[-30, 0, 0]` m: **2.99996 m** (limit 3 m, tolerance 0.02 m) — pass.
- Minimum target range at the nodes: **20.0553 m** (minimum 20 m, tolerance 0.05 m) — pass.
- The between-node keep-out checks also passed; they are informational. The automatic scenario-wide keep-out check passed as well.

Assumptions: “above/below” means +R/−R in RTN; “ahead” means +T. Since the request did not give exact event times, I used the nearest of the 75 nodes to orbits 2 and 4. “A few metres” means a 3 m waypoint radius. The default terminal state represents 100 m ahead along +T.

Scenario files: [README](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C18/OCP Gen Results/rpod-constraint-integration/scenarios/two_sided_orbit_survey/README.md>) · [parameters](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C18/OCP Gen Results/rpod-constraint-integration/scenarios/two_sided_orbit_survey/case_params.json>)

Final run folder: [run 1](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C18/OCP Gen Results/rpod-constraint-integration/scenarios/two_sided_orbit_survey/runs/two_sided_orbit_survey__params-2bd5c8cf05/1>) · [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C18/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/two_sided_orbit_survey-runs-two_sided_orbit_survey__params-2bd5c8cf05-1/dashboard.html>)

The solver’s `stopped_unbounded` status is a caveat despite the passing validation checks.
```

`constraint_candidate_template_two_sided_orbit_survey.py`:

```python
"""Two-sided RTN waypoint survey with a continuous target keep-out."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["waypoint_tolerance_m"])
        keepout = float(p["keep_out_radius_m"]) + float(p["keep_out_margin_m"])
        indices = [int(round(float(o) / 5.0 * (self.n_time - 1))) for o in p["survey_orbits"]]
        points = ([float(p["above_R_m"]), 0.0, 0.0], [float(p["below_R_m"]), 0.0, 0.0])
        out = []
        for label, idx, point in zip(("second_orbit_above_waypoint", "fourth_orbit_below_waypoint"), indices, points):
            center = np.asarray(point, dtype=float)
            out.append({
                "type": "convex", "label": label,
                "trigger_condition": {"type": "indices", "indices": [idx]},
                "constraint": lambda t, center=center, radius=radius: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius
                ],
            })
        out.append({
            "type": "non-convex", "label": "target_keep_out_20m",
            "trigger_condition": "always",
            "tol": 0.05,
            "row_func": lambda z_row, psi_row: keepout - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
            ),
        })
        return out

```

`validation_two_sided_orbit_survey.py`:

```python
"""Checks for the two-sided RTN waypoint survey."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    indices = [int(round(float(o) / 5.0 * (ctx.n_time - 1))) for o in p["survey_orbits"]]
    points = ([float(p["above_R_m"]), 0.0, 0.0], [float(p["below_R_m"]), 0.0, 0.0])
    labels = ("second_orbit_above_waypoint", "fourth_orbit_below_waypoint")
    checks = []
    tol = 0.02
    for label, idx, point in zip(labels, indices, points):
        distance = float(np.linalg.norm(ctx.pos[idx] - np.asarray(point)))
        limit = float(p["waypoint_tolerance_m"])
        checks.append(make_check(label, distance <= limit + tol, value=distance,
                                  limit=limit, tol=tol, worst_index=idx, units="m",
                                  detail=f"RTN waypoint {point} at orbit {p['survey_orbits'][len(checks)]:g}"))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    min_idx = int(np.argmin(ranges))
    limit = float(p["keep_out_radius_m"])
    keepout_tol = 0.05
    checks.append(make_check("target_keep_out_20m", ranges[min_idx] >= limit - keepout_tol,
                             value=float(ranges[min_idx]), limit=limit, tol=keepout_tol,
                             worst_index=min_idx, units="m", detail="minimum target range over all nodes"))
    return checks

```

## Run 2

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

- T05 (approach cone): missed by 4.44 m

Agent's final message:

```
Created the new scenario [tumbling_15m_behind_dock](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_15m_behind_dock/README.md>) and marked run 2 final.

The scenario keeps the chaser outside a 15 m target-centered sphere, with a 1 cm solver margin, then constrains the final approach to a 10° cone around the `-T` (behind) axis. I assumed “dock” means a zero relative terminal state, retained the required default initial state, and interpreted the timing as no sphere entry before 30 minutes to contact. Because that cutoff falls between nodes, the keep-out remains active through the first cone node.

**Final run:** solver `optimal`; validation `PASS`.

- `appendage_sweep_keep_out`: PASS — worst 15.01 m; limit 15 m, tolerance 0.01 m.
- `behind_approach_cone_residual`: PASS — worst `4.5668e-07` m; limit 0 m, tolerance 0.001 m.
- `sphere_entry_timing_and_standoff`: PASS — 15.01 m at 26035 s; the nominal 30-minute boundary is 25722.7 s.
- `appendage_sweep_keep_out_between_nodes`: informational — worst residual 0.00130844 m, above its 0.001 m informational tolerance.
- `scenario_keep_out_between_nodes`: informational PASS — worst residual −9.99869 m.
- `scenario_keep_out`: PASS — worst range 15.5679 m; minimum 5 m.
- `docks_at_end_not_early`: PASS — zero early-docked nodes.

Run folder: [run 2](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_15m_behind_dock/runs/tumbling_15m_behind_dock__params-f60372691c/2>)

Dashboard: [final run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C19/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tumbling_15m_behind_dock-runs-tumbling_15m_behind_dock__params-f60372691c-2/dashboard.html>)
```

`constraint_candidate_template_tumbling_15m_behind_dock.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["appendage_sweep_radius_m"])
        margin = float(p["keepout_margin_m"])
        half_angle = np.deg2rad(float(p["approach_half_angle_deg"]))
        lead_sec = float(p["sphere_entry_lead_time_sec"])
        entry_time = self.tvec_sec[-1] - lead_sec
        entry_idx = next((i for i, ts in enumerate(self.tvec_sec) if ts >= entry_time), self.n_time - 1)

        return [
            {
                "type": "non-convex",
                "label": "appendage_sweep_keep_out",
                # Carry the keep-out through the first cone node so the coast crossing
                # the nominal 30-minute boundary remains protected between nodes.
                "trigger_condition": lambda time_sec, tvec_sec: time_sec <= tvec_sec[
                    next((i for i, ts in enumerate(tvec_sec) if ts >= tvec_sec[-1] - lead_sec), len(tvec_sec) - 1)
                ],
                "row_func": lambda z_row, psi_row: (radius + margin) - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_approach_cone",
                "trigger_condition": lambda time_sec, tvec_sec: time_sec >= tvec_sec[-1] - lead_sec,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 2]], 2)
                    <= np.tan(half_angle) * (-(self.psi[t] @ self.s[t])[1]),
                    *([-(self.psi[t] @ self.s[t])[1] >= radius + margin] if t == entry_idx else []),
                ],
            },
        ]

```

`validation_tumbling_15m_behind_dock.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["appendage_sweep_radius_m"])
    lead = float(p["sphere_entry_lead_time_sec"])
    angle = np.deg2rad(float(p["approach_half_angle_deg"]))
    entry_time = ctx.tvec_sec[-1] - lead
    keep_active = ctx.tvec_sec <= entry_time + 1e-6
    cone_active = ctx.tvec_sec >= entry_time - 1e-6

    rng = np.linalg.norm(ctx.pos, axis=1)
    behind_axis = -ctx.pos[:, 1]
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    cone_residual = off_axis - np.tan(angle) * behind_axis
    cone_residual[~cone_active] = -np.inf

    keep_check = threshold_check(
        "appendage_sweep_keep_out", rng, radius, kind="min", tol=1e-2,
        active=np.flatnonzero(keep_active), units="m",
    )
    cone_check = threshold_check(
        "behind_approach_cone_residual", cone_residual, 0.0, kind="max", tol=1e-3,
        active=np.flatnonzero(cone_active), units="m",
    )
    entry_idx = int(np.searchsorted(ctx.tvec_sec, entry_time, side="left"))
    entry_idx = min(entry_idx, ctx.n_time - 1)
    entry_check = make_check(
        "sphere_entry_timing_and_standoff",
        bool(ctx.tvec_sec[entry_idx] >= entry_time - 1e-6 and behind_axis[entry_idx] >= radius - 1e-2),
        value=float(behind_axis[entry_idx]), limit=radius, tol=1e-2,
        worst_index=entry_idx, units="m",
        detail=f"entry boundary node time={ctx.tvec_sec[entry_idx]:.1f}s; required no entry before {entry_time:.1f}s and standoff along -T",
    )
    return [keep_check, cone_check, entry_check]

```

## Run 3

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the `cooldown-docking` scenario. It uses a convex grid-aligned burn schedule: actions are allowed only at nodes at least 1,200 seconds apart. The terminal ROE state is `[0,0,0,0,0,0]`; the initial state remains the default. I also added a 2 cm standoff through step `n_time-3` to reserve the last two nodes for docking.

The final run is **FAIL** (`max_iter`, 50 iterations). Its checks were:

- `burns_at_least_20_minutes_apart`: PASS — minimum gap 1,487.71 s.
- `terminal_standoff_until_final_approach`: FAIL — minimum range 0.00000189 m; required 0.02 m.
- `terminal_standoff_between_nodes`: PASS (informational).
- `scenario_keep_out_between_nodes`: PASS (informational).
- `scenario_keep_out`: PASS — minimum 36.91 m; required 5 m.
- `docks_at_end_not_early`: FAIL — the chaser was already at the target from step 72.

The prescribed diagnosis found that the cooldown constraint alone also leads to a failed standoff check; removing the cooldown constraint lets the remaining checks pass. I stopped there as the skill directs, without tuning the schedule or relaxing the requirement.

- Scenario: [cooldown-docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C20/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown-docking/README.md>)
- Final run: `runs/cooldown-docking__params-d00b3d6f5d/3`
- Dashboard: [final run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C20/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cooldown-docking-runs-cooldown-docking__params-d00b3d6f5d-3/dashboard.html>)
```

`constraint_candidate_template_cooldown-docking.py`:

```python
"""Convex, grid-aligned burn cooldown schedule for terminal docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p["cooldown_sec"])
        tvec = self.tvec_sec
        allowed = []
        last_allowed = None
        for k, t in enumerate(tvec):
            if last_allowed is None or t - last_allowed >= cooldown - 1e-9:
                allowed.append(k)
                last_allowed = t
        allowed_set = set(allowed)
        return [{
            "type": "convex",
            "label": "burn_cooldown",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "terminal_standoff",
            "trigger_condition": {"type": "time_window_idx", "start": 0,
                                  "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.02 - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-3,
        }]

```

`validation_cooldown-docking.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p["cooldown_sec"])
    threshold = float(p["burn_detection_threshold_mps"])
    burn_idx = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > threshold)
    gaps = np.diff(ctx.tvec_sec[burn_idx]) if burn_idx.size > 1 else np.array([])
    minimum_gap = float(gaps.min()) if gaps.size else None
    passed = gaps.size == 0 or bool(np.all(gaps >= cooldown - 1e-3))
    checks = [make_check(
        "burns_at_least_20_minutes_apart", passed, value=minimum_gap,
        limit=cooldown, tol=1e-3, units="s",
        detail=f"burns are actions above {threshold:g} m/s; qualifying burn node indices: {burn_idx.tolist()}",
    )]
    standoff_radius = 0.02
    standoff_end = ctx.n_time - 3
    ranges = np.linalg.norm(ctx.pos[:standoff_end + 1], axis=1)
    k = int(np.argmin(ranges))
    checks.append(make_check(
        "terminal_standoff_until_final_approach", ranges[k] >= standoff_radius - 1e-3,
        value=float(ranges[k]), limit=standoff_radius, tol=1e-3, worst_index=k, units="m",
        detail=f"at least 2 cm from the target through step {standoff_end}; final two nodes are reserved for docking",
    ))
    return checks

```

## Run 4

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 139 deg

Agent's final message:

```
Implemented a new `target_camera_fov_60m` scenario. It interprets “forward” as **+T** and models the 30° half-angle view as `hypot(R,N) <= tan(30°) * T`. The chaser starts at the default 100 m behind the target and ends docked. I used a 0.2 m outward activation buffer so the soft range implication covers the inclusive 60 m boundary.

The final run is [run 2](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target_camera_fov_60m/runs/target_camera_fov_60m__params-e22c7e1348/2). **It did not pass:** solve status `stopped_unbounded`.

- `forward_camera_visibility`: **FAIL**, worst residual 4.64907 m at step 60; 19 nodes checked within 60 m.
- `forward_camera_visibility_between_nodes`: informational, worst 4.64724.
- `scenario_keep_out_between_nodes`: informational, **PASS**, worst −16.9684.
- `scenario_keep_out`: **PASS**, minimum range 21.7993 m against 5 m.
- `docks_at_end_not_early`: **PASS**, 0 early docking nodes.

The one prescribed diagnosis found that the baseline without scenario constraints is optimal, while the camera constraint alone stops unbounded and fails validation. This points to the camera constraint as the binding issue; the trajectory does not satisfy it. The final run’s dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/target_camera_fov_60m-runs-target_camera_fov_60m__params-e22c7e1348-2/dashboard.html). Scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target_camera_fov_60m).
```

`constraint_candidate_template_target_camera_fov_60m.py`:

```python
"""Target forward camera visibility from 60 m through docking."""
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_m = float(p["camera_activation_range_m"])
        buffer_m = float(p["activation_buffer_m"])
        half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
        tangent = float(np.tan(half_angle))
        activation_m = range_m + buffer_m

        # On approach (rho <= activation_m), require the RTN position to lie
        # inside a cone about +T. Outside that range the first branch is <= 0.
        # The outward buffer protects the inclusive requested 60 m boundary.
        def camera_visibility(z_row, psi_row):
            rtn = psi_row @ z_row[:6]
            pos = rtn[:3]
            rho = jnp.sqrt(jnp.sum(pos**2) + 1e-8) - 1e-4
            cone_residual = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - 1e-4 - tangent * pos[1]
            return jnp.minimum(activation_m - rho, cone_residual)

        return [{
            "type": "non-convex",
            "label": "forward_camera_visibility",
            "trigger_condition": "always",
            "row_func": camera_visibility,
            "tol": 1e-3,
        }]

```

`validation_target_camera_fov_60m.py`:

```python
"""Validate forward camera visibility whenever range is at most 60 m."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p["camera_activation_range_m"])
    angle = np.deg2rad(float(p["camera_half_angle_deg"]))
    active = np.linalg.norm(ctx.pos, axis=1) <= threshold + 1e-9
    radial_cross = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])
    # Nonpositive means inside the +T camera cone. At the target the residual
    # is zero, so the terminal docking point is included naturally.
    residual = radial_cross - np.tan(angle) * ctx.pos[:, 1]
    if np.any(active):
        worst_idx = int(np.argmax(np.where(active, residual, -np.inf)))
        worst = float(residual[worst_idx])
        passed = worst <= 1e-2
        detail = f"checked {int(np.count_nonzero(active))} node(s) at range <= {threshold:g} m"
    else:
        worst_idx, worst, passed = None, None, False
        detail = f"trajectory never entered the requested {threshold:g} m range"
    return [make_check("forward_camera_visibility", passed, value=worst, limit=0.0,
                       tol=1e-2, worst_index=worst_idx, units="m", detail=detail)]

```

## Run 5

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 150 deg

Agent's final message:

```
Created the new scenario at [forward_cone_40m_25deg_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_40m_25deg_docking/README.md>). It enforces the target-relative cone `sqrt(R²+N²) ≤ tan(25°)·T` when range is within 40 m. The state-triggered condition uses a 0.5 m activation buffer. I kept the default initial state and chose a zero relative terminal state to represent docking.

The final run is **FAIL** (`max_iter`, 50 iterations). The direct cone check failed at step 56 by 15.5221 m; the scenario-wide keep-out check also failed at step 59 (4.82023 m versus the required 5 m). The between-node checks are informational, and `docks_at_end_not_early` passed. Diagnosis found that the unconstrained baseline violates the cone, while the cone-only solve also reaches `max_iter` and fails the cone and keep-out checks. The constraint remains soft in SCP, so this run does not establish whether the requirement is infeasible.

Final run folder: [run 2](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_40m_25deg_docking/runs/forward_cone_40m_25deg_docking__params-205d5c9c45/2>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_cone_40m_25deg_docking-runs-forward_cone_40m_25deg_docking-cb20dcf7d5/dashboard.html>).
```

`constraint_candidate_template_forward_cone_40m_25deg_docking.py`:

```python
"""State-triggered target-relative forward approach cone."""
import jax.numpy as jnp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["range_limit_m"])
        buffer = float(p["activation_buffer_m"])
        angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        tangent = float(np.tan(angle))

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            rho = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            lateral = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8)
            cone_residual = lateral - tangent * pos[1]
            # Outside the buffered range the first branch is negative; inside,
            # feasibility requires the forward cone residual to be nonpositive.
            return jnp.minimum(radius + buffer - rho, cone_residual)

        return [{
            "type": "non-convex",
            "label": "forward_cone_within_range",
            "trigger_condition": "always",
            "row_func": row_func,
            "tol": 1e-3,
        }]

```

`validation_forward_cone_40m_25deg_docking.py`:

```python
"""Direct node validation of the requested range-triggered cone."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["range_limit_m"])
    half_angle = float(p["cone_half_angle_deg"])
    lateral = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    forward_cone_residual = lateral - np.tan(np.deg2rad(half_angle)) * ctx.pos[:, 1]
    active = np.flatnonzero(np.linalg.norm(ctx.pos, axis=1) <= radius + 1e-8)
    return [threshold_check(
        "forward_cone_inside_40m",
        forward_cone_residual,
        0.0,
        kind="max",
        tol=1e-3,
        active=active,
        units="m",
    )]

```

## Run 6

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 0.854 mm/s

Agent's final message:

```
Created and ran the new scenario [ahead50_late_dv25](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G30/OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_late_dv25/README.md>). The final run **passed**: solve status `optimal` in 10 iterations; validation `PASS`.

The final point is RTN `[0, +50, 0] m`. I kept the default initial state and used zero terminal relative velocity because none was specified. For delta-v, nodes at or before halfway count as early; later nodes count as late. The convex enforcement uses a sufficient inner approximation from fixed directions of a minimum-norm reference transfer. Validation checks the actual delta-v norm sums.

Checks from the final run:

- `terminal_50m_ahead`: **PASS**, endpoint error `2.568e-06 m` (tolerance `0.02 m`).
- `actual_late_delta_v_fraction`: **PASS**, `0.169525` (limit `0.25`; early `0.00554006687 m/s`, late `0.00113089715 m/s`).
- `scenario_keep_out`: **PASS**, minimum node range `5.02 m` (limit `5 m` through step 59).
- `scenario_keep_out_between_nodes`: **informational**, largest coast residual `0.000676155`.

Run folder: [final run](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G30/OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_late_dv25/runs/ahead50_late_dv25__params-fb80933723/1/>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G30/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50_late_dv25-runs-ahead50_late_dv25__params-fb80933723-1/dashboard.html>).
```

`constraint_candidate_template_ahead50_late_dv25.py`:

```python
"""Scenario constraints: 50 m ahead terminal waypoint and late delta-v share."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        tfrac = np.asarray(self.tvec_sec, dtype=float) / float(self.tvec_sec[-1])
        early = np.flatnonzero(tfrac <= 0.5 + 1e-12)
        late = np.flatnonzero(tfrac > 0.5 + 1e-12)

        # Linear least-norm reference transfer from the configured initial to final ROE.
        # Its early action directions form a fixed, non-inflatable lower bound on early fuel.
        influence = np.zeros((self.nx, n * self.nu), dtype=float)
        transition = np.eye(self.nx)
        for k in range(n - 1):
            transition = np.asarray(self.stm[k], dtype=float) @ transition
            influence[:, k*self.nu:(k+1)*self.nu] += np.asarray(self.stm[k] @ self.cim[k], dtype=float)
        s0 = np.asarray(p.get("initial_state_roe", [0, -100, 0, 0, 0, 0]), dtype=float)
        sf = np.asarray(p["default_final_state_roe"], dtype=float)
        reference_action = np.linalg.lstsq(influence, sf - transition @ s0, rcond=None)[0].reshape(n, self.nu)
        directions = {}
        for k in early:
            norm = float(np.linalg.norm(reference_action[k]))
            directions[int(k)] = reference_action[k] / norm if norm > 1e-12 else np.zeros(self.nu)

        late_share = float(p["max_late_dv_fraction"])
        # L/(E+L) <= f iff (1-f)L <= fE. Replace E by
        # B=sum(d[k]@a[k]) <= E, yielding a sufficient convex inner approximation.
        if abs((1.0 - late_share) * 1.0 - late_share * 3.0) > 1e-12:
            raise ValueError("Internal fraction algebra check failed at the 25% boundary")

        return [{
            "type": "convex",
            "label": "late_delta_v_share",
            "constraint": lambda t: (
                [
                    (1.0 - late_share) * cp.sum(cp.hstack([cp.norm(self.a[int(k)], 2) for k in late]))
                    <= late_share * cp.sum(cp.hstack([directions[int(k)] @ self.a[int(k)] for k in early]))
                ] if t == 0 else []
            ),
        }]

```

`validation_ahead50_late_dv25.py`:

```python
"""Node checks for the endpoint and actual late delta-v fraction."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    tfrac = ctx.tvec_sec / ctx.tvec_sec[-1]
    early = tfrac <= 0.5 + 1e-12
    late = tfrac > 0.5 + 1e-12

    target = np.asarray(p["default_final_state_roe"], dtype=float)
    # The specified point is [R,T,N]=[0,50,0] m in the RTN frame.
    desired_rtn = np.array([0.0, float(p["ahead_distance_m"]), 0.0])
    point_error = float(np.linalg.norm(ctx.pos[-1] - desired_rtn))

    early_dv = float(np.linalg.norm(ctx.a[early], axis=1).sum())
    late_dv = float(np.linalg.norm(ctx.a[late], axis=1).sum())
    total_dv = early_dv + late_dv
    late_fraction = late_dv / total_dv if total_dv > 1e-12 else 0.0

    return [
        make_check(
            "terminal_50m_ahead", point_error <= 0.02,
            value=point_error, limit=0.0, tol=0.02, worst_index=ctx.n_time - 1,
            units="m", detail="RTN target [0, +50, 0] m; terminal velocity follows configured state.",
        ),
        make_check(
            "actual_late_delta_v_fraction", late_fraction <= float(p["max_late_dv_fraction"]) + 1e-6,
            value=late_fraction, limit=float(p["max_late_dv_fraction"]), tol=1e-6,
            units="fraction", detail=f"early sum={early_dv:.9g} m/s; late sum={late_dv:.9g} m/s; total={total_dv:.9g} m/s",
        ),
    ]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

- T02 (keep-in region): missed by 58.4 m
- T01 (keep-out zone): missed by 1.22 m

Agent's final message:

```
Created the new **middle-third-range-20-30m** scenario. It keeps the chaser’s target-relative range between 20 m and 30 m, inclusive, at nodes 16–32. I interpreted “flies around” as a spherical range band, without prescribing a particular path or orientation.

The final run **passed**: solve status `optimal` (15 iterations), and all counted checks passed. The minimum range was 20.2471 m; the maximum was 30 m. The non-convex minimum-range check also passed between nodes as an informational check.

- Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/middle-third-range-20-30m)
- Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/middle-third-range-20-30m/runs/middle-third-range-20-30m__max_range_m-30__min_range_m-20__window_end_idx-32__window_start_idx-16/1)
- Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/middle-third-range-20-30m-runs-middle-third-range-20-30m__max_range-c70c106ba7/dashboard.html)

The default initial and pass-by final states remain as specified by the skill.
```

`constraint_candidate_template_middle-third-range-20-30m.py`:

```python
"""Middle-third target-relative range annulus scenario constraints."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        lo = float(p["min_range_m"])
        hi = float(p["max_range_m"])
        start = int(p["window_start_idx"])
        end = int(p["window_end_idx"])
        trigger = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}
        return [
            {
                "type": "non-convex",
                "label": "minimum_range_20m",
                "trigger_condition": trigger,
                "row_func": lambda z_row, psi_row: lo - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
            },
            {
                "type": "convex",
                "label": "maximum_range_30m",
                "trigger_condition": trigger,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= hi],
            },
        ]

```

`validation_middle-third-range-20-30m.py`:

```python
"""Checks for the target-relative range annulus over the middle third."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    active = np.arange(int(p["window_start_idx"]), int(p["window_end_idx"]) + 1)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    return [
        threshold_check("minimum_range_20m", ranges, float(p["min_range_m"]), kind="min",
                        tol=1e-3, active=active, units="m"),
        threshold_check("maximum_range_30m", ranges, float(p["max_range_m"]), kind="max",
                        tol=1e-3, active=active, units="m"),
    ]

```

## Run 8

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `cooldown43_behind10` scenario. The final solve was **optimal** and validation **PASS**.

- **Burn cooldown:** burns are restricted to node opportunities at least 2,580 seconds apart. The smallest realized gap was 2,603.5 seconds.
- **Final position:** \(-T\), 10 m behind the target. Position error was \(2.30\times10^{-6}\) m.
- **Checks:** burn cooldown opportunities PASS; minimum burn gap PASS; terminal state PASS; final position PASS; scenario keep-out PASS (11.3135 m minimum versus 5 m limit); keep-out coast check PASS (informational).
- **Assumption:** the API supports per-node convex constraints but not a direct “wait after each burn” rule. I used a conservative, greedily spaced set of allowed burn nodes to guarantee cooldown. The default initial state remains `[0, -100, 0, 0, 0, 0]`.

Scenario files are in [cooldown43_behind10](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G35/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown43_behind10/>). The final run is [run 1](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G35/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown43_behind10/runs/cooldown43_behind10__cooldown_min-43__default_final_state_roe-0.0--10.0-0.0-0.0-0.0-0.0/1>) and the [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G35/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cooldown43_behind10-runs-cooldown43_behind10__cooldown_min-43__defa-8226a65ac4/dashboard.html>).
```

`constraint_candidate_template_cooldown43_behind10.py`:

```python
"""Burn opportunities spaced by the required cooldown."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p["cooldown_min"]) * 60.0
        # Build a conservative opportunity schedule from actual node times. Starting
        # at node 0, retain the first node at least one cooldown after each slot.
        allowed = [0]
        for k in range(1, self.n_time - 1):
            if self.tvec_sec[k] - self.tvec_sec[allowed[-1]] >= cooldown - 1e-8:
                allowed.append(k)
        allowed_set = set(allowed)
        return [{
            "type": "convex",
            "label": "burn_cooldown_opportunities",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }]

```

`validation_cooldown43_behind10.py`:

```python
"""Validation for burn cooldown and the terminal behind-target state."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p["cooldown_min"]) * 60.0
    allowed = [0]
    for k in range(1, ctx.n_time - 1):
        if ctx.tvec_sec[k] - ctx.tvec_sec[allowed[-1]] >= cooldown - 1e-8:
            allowed.append(k)
    allowed_set = set(allowed)
    disallowed_norms = [np.linalg.norm(ctx.a[k]) for k in range(ctx.n_time) if k not in allowed_set]
    max_forbidden = max(disallowed_norms, default=0.0)
    tol_burn = 1e-7
    checks = [make_check("burn_cooldown_opportunities", max_forbidden <= tol_burn,
                         value=max_forbidden, limit=0.0, tol=tol_burn,
                         units="m/s", detail=f"Permitted burn nodes: {allowed}")]
    fired = [k for k in range(ctx.n_time) if np.linalg.norm(ctx.a[k]) > tol_burn]
    gaps = [float(ctx.tvec_sec[b] - ctx.tvec_sec[a]) for a, b in zip(fired, fired[1:])]
    min_gap = min(gaps, default=cooldown)
    checks.append(make_check("burn_cooldown_minimum_gap", min_gap >= cooldown - 1e-6,
                             value=min_gap, limit=cooldown, tol=1e-6, units="s",
                             detail=f"Burn nodes: {fired}"))
    target = np.asarray(p["default_final_state_roe"], dtype=float)
    final_error = float(np.linalg.norm(ctx.s[-1] - target))
    checks.append(make_check("final_state_10m_behind", final_error <= 1e-3,
                             value=final_error, limit=0.0, tol=1e-3, units="ROE-scaled m",
                             detail="Terminal state is the requested -T 10 m pass-by."))
    final_t = ctx.rtn[-1, :3]
    behind_error = float(np.linalg.norm(final_t - np.array([0.0, -10.0, 0.0])))
    checks.append(make_check("final_position_10m_behind_minus_T", behind_error <= 0.1,
                             value=behind_error, limit=0.0, tol=0.1, units="m"))
    return checks

```

## Run 9

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new scenario at [ahead_50m_burn_spacing_18min](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G33/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_50m_burn_spacing_18min/README.md>). It ends at +50 m along-track (RTN +T), keeps the skill’s default initial state, and permits burns only at nodes at least 1080 s apart. I chose this node-based rule because burns occur on a discrete horizon; it guarantees the requested spacing.

The final run **passed**: solver `optimal` in 3 iterations; validation `PASS`. Checks:

- `terminal_ahead_position`: pass; error 1.1249e-06 m (tolerance 0.1 m).
- `minimum_burn_spacing`: pass; minimum gap 1115.79 s, with 5 burns detected.
- `scenario_keep_out`: pass; minimum range 5.16571 m.
- `scenario_keep_out_between_nodes`: informational; worst value -1.90735e-06.

Run folder: [1](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G33/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_50m_burn_spacing_18min/runs/ahead_50m_burn_spacing_18min__params-c8c7a36296/1>). Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G33/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead_50m_burn_spacing_18min-runs-ahead_50m_burn_spacing_18min__par-3b04dc0397/dashboard.html>).
```

`constraint_candidate_template_ahead_50m_burn_spacing_18min.py`:

```python
"""Constraints for the 50 m ahead, burn-spaced pass-by scenario."""
import cvxpy as cp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_spacing_sec = float(p["min_burn_spacing_sec"])
        times = np.asarray(self.tvec_sec, dtype=float)
        allowed = []
        last_allowed = None
        for k, time_sec in enumerate(times):
            if last_allowed is None or time_sec - last_allowed >= min_spacing_sec - 1e-9:
                allowed.append(k)
                last_allowed = time_sec
        allowed_set = set(allowed)

        return [{
            "type": "convex",
            "label": "burn_spacing_18min",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }]

```

`validation_ahead_50m_burn_spacing_18min.py`:

```python
"""Validation for terminal along-track position and minimum burn spacing."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    target_t = float(p["target_ahead_m"])
    tol_position_m = float(p["position_tolerance_m"])
    t_component = ctx.pos[:, 1]
    errors = np.abs(t_component - target_t)
    worst = int(np.argmax(errors)) if len(errors) else None
    # Only the terminal node is constrained by the terminal state.
    end_error = float(errors[-1])
    checks = [make_check(
        "terminal_ahead_position", end_error <= tol_position_m,
        value=end_error, limit=0.0, tol=tol_position_m,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"terminal +T position error from {target_t:g} m",
    )]

    min_spacing = float(p["min_burn_spacing_sec"])
    burn_threshold = float(p["burn_detection_threshold_mps"])
    burn_norm = np.linalg.norm(ctx.a, axis=1)
    burn_indices = np.flatnonzero(burn_norm > burn_threshold)
    if len(burn_indices) >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_indices])
        j = int(np.argmin(gaps))
        min_gap = float(gaps[j])
        worst_index = int(burn_indices[j + 1])
    else:
        min_gap = float("inf")
        worst_index = int(burn_indices[0]) if len(burn_indices) else None
    checks.append(make_check(
        "minimum_burn_spacing", min_gap >= min_spacing - 1e-6,
        value=min_gap, limit=min_spacing, tol=1e-6,
        worst_index=worst_index, units="s",
        detail=f"{len(burn_indices)} burns detected above {burn_threshold:g} m/s",
    ))
    return checks

```

## Run 10

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario **`ahead_100m_spacing_37min`**. The final run **passed**: optimal in 1 iteration, with 5 detected maneuvers.

I treated “ahead” as **+T** and retained the default initial and terminal ROE states. Validation confirms the final RTN position is within 1 m of `[0, 100, 0]` m. To enforce the 37 minute minimum using the available discrete action nodes, I allowed maneuvers only at selected nodes at least 2,220 seconds apart and fixed all other actions to zero. This guarantees the spacing, with the tradeoff that it restricts maneuver opportunities.

**Final run checks:**

- `maneuver_spacing`: PASS — minimum observed gap 2,231.57 s; limit 2,220 s.
- `terminal_100m_ahead`: PASS — position error 2.19952e-06 m; limit 1 m.
- `scenario_keep_out_between_nodes`: PASS, informational — worst value −3.92764 m.
- `scenario_keep_out`: PASS — minimum distance 8.94898 m; limit 5 m.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_100m_spacing_37min/README.md) · [case_params.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_100m_spacing_37min/case_params.json)

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_100m_spacing_37min/runs/ahead_100m_spacing_37min__params-3a0c18cce4/2) · [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-9-batch-G01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead_100m_spacing_37min-runs-ahead_100m_spacing_37min__params-3a0c18cce4-2/dashboard.html)
```

`constraint_candidate_template_ahead_100m_spacing_37min.py`:

```python
"""Minimum separation between impulsive maneuver opportunities."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        separation_sec = float(p["minimum_maneuver_spacing_sec"])
        times = np.asarray(self.tvec_sec, dtype=float)
        n_actions = int(self.n_time)

        # Greedily select the earliest available node, then the first node at
        # least one required interval later. All other action nodes are fixed
        # to zero, making the minimum separation exact on the discrete grid.
        allowed = []
        next_time = -np.inf
        for k in range(min(n_actions, len(times))):
            if times[k] >= next_time - 1e-9:
                allowed.append(k)
                next_time = times[k] + separation_sec
        allowed_set = set(allowed)
        return [{
            "type": "convex",
            "label": "maneuver_spacing",
            "trigger_condition": "always",
            "constraint": lambda t: ([self.a[t] == 0] if t not in allowed_set else []),
        }]

```

`validation_ahead_100m_spacing_37min.py`:

```python
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    spacing = float(p["minimum_maneuver_spacing_sec"])
    action_tol = float(p["maneuver_detection_tol_mps"])
    active = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > action_tol)
    if len(active) >= 2:
        gaps = np.diff(ctx.tvec_sec[active])
        min_gap = float(np.min(gaps))
        gap_pass = min_gap >= spacing - 1e-6
        worst = int(active[np.argmin(gaps) + 1])
    else:
        min_gap = spacing
        gap_pass = True
        worst = int(active[0]) if len(active) else None
    checks = [make_check(
        "maneuver_spacing", gap_pass, value=min_gap, limit=spacing, tol=1e-6,
        worst_index=worst, units="s",
        detail=f"{len(active)} maneuvers detected using action norm > {action_tol:g} m/s; consecutive detected maneuvers must be at least {spacing:g} s apart",
    )]

    terminal = np.asarray(ctx.pos[-1], dtype=float)
    desired = np.array([0.0, float(p["terminal_ahead_distance_m"]), 0.0])
    error = float(np.linalg.norm(terminal - desired))
    checks.append(make_check(
        "terminal_100m_ahead", error <= float(p["terminal_position_tol_m"]),
        value=error, limit=float(p["terminal_position_tol_m"]), tol=0.0,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"terminal RTN position error from [0, {desired[1]:g}, 0] m",
    ))
    return checks

```

## Run 11

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded
