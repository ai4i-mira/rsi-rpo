# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created and marked [thermal-dock-n2](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-C07/OCP Gen Results/rpod-constraint-integration/scenarios/thermal-dock-n2/README.md>) as the final scenario.

I treated “0.2 g per orbit” as a cap on total impulsive propellant consumed in each of five target orbits. With the stated 150 kg mass and 70 s Isp, the rocket equation gives a per-orbit burn budget of about **\(9.14\times10^{-5}\) m/s**. I kept the default initial state and set the terminal ROE to zero to represent docking.

The final run returned **`unbounded` at 0 iterations** and produced no trajectory, so there were no validation checks to report. Diagnosis found the baseline docking solve was `optimal`, while the per-orbit budget by itself returned `unbounded`; the diagnosis also flagged the budget check on the unconstrained baseline. The run therefore **fails** and does not establish that docking is feasible under this cap.

Run folder: [final run](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-C07/OCP Gen Results/rpod-constraint-integration/scenarios/thermal-dock-n2/runs/thermal-dock-n2__params-167b0236c5/1/>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-C07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thermal-dock-n2-runs-thermal-dock-n2__params-167b0236c5-1/dashboard.html>).
```

`constraint_candidate_template_thermal_dock_n2.py`:

```python
"""Per-orbit impulsive propellant budget for the docking scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP

G0_MPS2 = 9.80665


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        prop = float(p["propellant_per_orbit_kg"])
        mass = float(p["chaser_mass_kg"])
        isp = float(p["isp_s"])
        dv_budget = isp * G0_MPS2 * np.log(mass / (mass - prop))
        orbit_count = int(p.get("orbits", 5))

        def budget_at_first_step(t):
            if t != 0:
                return []
            period = float(self.tvec_sec[-1]) / orbit_count
            constraints = []
            for orbit in range(orbit_count):
                lo = orbit * period
                hi = (orbit + 1) * period
                idx = [k for k, sec in enumerate(self.tvec_sec)
                       if lo <= float(sec) < hi or (orbit == orbit_count - 1 and float(sec) <= hi)]
                if idx:
                    constraints.append(cp.sum([cp.norm(self.a[k], 2) for k in idx]) <= dv_budget)
            return constraints

        return [{
            "type": "convex",
            "label": "per_orbit_propellant_budget",
            "trigger_condition": "always",
            "constraint": budget_at_first_step,
        }]

```

`validation_thermal_dock_n2.py`:

```python
"""Node checks for each orbit's total impulse and terminal docking."""
import numpy as np
from validation_tools import make_check

G0_MPS2 = 9.80665


def run_all_validations(ctx):
    p = ctx.params
    n_orbits = int(p.get("orbits", 5))
    prop = float(p["propellant_per_orbit_kg"])
    mass = float(p["chaser_mass_kg"])
    isp = float(p["isp_s"])
    budget = isp * G0_MPS2 * np.log(mass / (mass - prop))
    period = float(ctx.tvec_sec[-1]) / n_orbits
    burns = np.linalg.norm(ctx.a, axis=1)
    checks = []
    tol = float(p.get("budget_tolerance_mps", 1e-8))
    for orbit in range(n_orbits):
        lo, hi = orbit * period, (orbit + 1) * period
        idx = np.flatnonzero((ctx.tvec_sec >= lo) & ((ctx.tvec_sec < hi) | ((orbit == n_orbits - 1) & (ctx.tvec_sec <= hi))))
        used = float(np.sum(burns[idx]))
        checks.append(make_check(f"orbit_{orbit + 1}_delta_v_budget", used <= budget + tol,
                                 value=used, limit=budget, tol=tol, units="m/s",
                                 detail=f"sum of impulsive burn magnitudes in orbit {orbit + 1}"))
    final_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check("terminal_docking_position", final_range <= 0.01,
                             value=final_range, limit=0.01, tol=0.0, units="m"))
    return checks

```

## Run 2

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the `cooldown_docking` scenario. The final run is **FAIL**: the solver reached `max_iter` (50 iterations), and `docks_at_end_not_early` failed because it docks at step 72, before the permitted final approach. The diagnostic found no individual constraint conflict; each constraint solves alone, while the full combination does not converge. I stopped after the prescribed diagnosis.

The scenario allows burns only at nodes spaced at least 1,200 seconds apart, a conservative schedule that guarantees cooldown but limits burn timing. It uses the default initial state and a zero terminal ROE state for docking.

Final run folder: [run 2](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-C20/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cooldown_docking/runs/cooldown_docking__cooldown_sec-1200__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0/2)

Checks: burn nodes only on the cooldown schedule **PASS**; burn cooldown **PASS** (minimum gap 1,487.71 s); terminal docking position **PASS** (1.95×10⁻⁶ m); terminal approach coast check **PASS, informational**; scenario keep-out **PASS** (minimum 15.06 m); keep-out coast check **PASS, informational**; `docks_at_end_not_early` **FAIL** (docked from step 72).

[Dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-C20/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cooldown_docking-runs-cooldown_docking__cooldown_sec-1200__default-f937422b41/dashboard.html)
```

`constraint_candidate_template_cooldown_docking.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p.get("cooldown_sec", 1200.0))
        times = np.asarray(self.tvec_sec, dtype=float)
        eligible = []
        if len(times):
            eligible.append(0)
            last = 0
            for k in range(1, len(times)):
                if times[k] - times[last] >= cooldown - 1e-9:
                    eligible.append(k)
                    last = k
        allowed = set(eligible)
        return [
            {
                "type": "convex",
                "label": "cooldown_spaced_burn_nodes",
                "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
            },
            {
                "type": "non-convex",
                "label": "terminal_approach_sequence",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": max(0, self.n_time - 3), "end_inclusive": True},
                "row_func": lambda z_row, psi_row: 0.01 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-5,
            },
        ]

```

`validation_cooldown_docking.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    cooldown = float(ctx.params.get("cooldown_sec", 1200.0))
    times = np.asarray(ctx.tvec_sec, dtype=float)
    burns = np.linalg.norm(np.asarray(ctx.a), axis=1)
    tol = 1e-8
    eligible=[]
    if len(times):
        eligible.append(0); last=0
        for k in range(1,len(times)):
            if times[k]-times[last] >= cooldown-1e-9:
                eligible.append(k); last=k
    forbidden=np.ones(len(times),dtype=bool); forbidden[eligible]=False
    forbidden_peak=float(np.max(burns[forbidden])) if np.any(forbidden) else 0.0
    checks=[make_check("burns_only_at_cooldown_spaced_nodes", forbidden_peak <= tol, value=forbidden_peak, limit=0.0, tol=tol, units="m/s", detail=f"eligible nodes: {eligible}")]
    active=np.flatnonzero(burns > tol)
    gaps=np.diff(times[active]) if len(active)>1 else np.array([])
    min_gap=float(np.min(gaps)) if len(gaps) else float("inf")
    checks.append(make_check("burn_cooldown", len(gaps)==0 or min_gap >= cooldown-1e-6, value=min_gap, limit=cooldown, tol=1e-6, units="s", detail=f"burn nodes: {active.tolist()}"))
    terminal=float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check("terminal_docking_position", terminal <= 0.01, value=terminal, limit=0.0, tol=0.01, units="m"))
    return checks

```

## Run 3

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 6.03 deg

Agent's final message:

```
Created the `forward_camera_visibility` scenario in create-new mode. The requirement is encoded as

\[
\sqrt{R^2+N^2}\le \tan(30^\circ)\,T
\]

whenever range is at most 60 m, through docking. SCP enforcement uses a 0.5 m outward activation buffer; validation checks nodes at or inside 60 m with a fixed 1 cm tolerance. I kept the default initial state 100 m behind the target and set the final state to the target because the requirement continues through docking.

The final run **failed**. It stopped as `stopped_unbounded` after 7 iterations:

- **FAIL** `forward_camera_visibility`: worst cone violation 0.57275 m at step 58; limit 0 m, tolerance 0.01 m.
- **INFO** `forward_camera_visibility_between_nodes`: worst 0.570085 at step 57.
- **INFO** `scenario_keep_out_between_nodes`: worst 2.10582 at step 58.
- **FAIL** `scenario_keep_out`: 2.87815 m at step 59; required minimum 5 m.
- **PASS** `docks_at_end_not_early`: 0 early-docked nodes.

The diagnostic run found that the camera constraint is active, but did not identify a conflict: with the camera constraint alone it also stopped as `stopped_unbounded`, and the baseline trajectory failed the camera check. The final run remains marked final as required; the results do not pass validation.

- Run: `OCP Gen Results/rpod-constraint-integration/scenarios/forward_camera_visibility/runs/forward_camera_visibility__params-1e22d8d4ba/1`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_visibility-runs-forward_camera_visibility__params-1e22d8d4ba-1/dashboard.html`
- Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/forward_camera_visibility/README.md)
```

`constraint_candidate_template_forward_camera_visibility.py`:

```python
"""Forward-camera visibility constraint for a docking trajectory."""
import jax.numpy as jnp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        activation_range = float(p["camera_activation_range_m"])
        buffer = float(p["activation_buffer_m"])
        half_angle = jnp.deg2rad(float(p["camera_half_angle_deg"]))
        tangent = jnp.tan(half_angle)

        def camera_or_outside(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            radius = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            cone_violation = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - tangent * pos[1]
            # The outside branch is negative beyond the activation range.
            return jnp.minimum(activation_range + buffer - radius, cone_violation)

        return [{
            "type": "non-convex",
            "label": "forward_camera_visibility",
            "trigger_condition": "always",
            "row_func": camera_or_outside,
            "tol": 1e-3,
        }]

```

`validation_forward_camera_visibility.py`:

```python
"""Node checks for forward camera visibility from the 60 m threshold to docking."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = np.linalg.norm(ctx.pos, axis=1)
    active = radius <= float(p["camera_activation_range_m"])
    half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
    cone_margin = np.sqrt(ctx.pos[:, 0] ** 2 + ctx.pos[:, 2] ** 2) - np.tan(half_angle) * ctx.pos[:, 1]
    tol = 1e-2  # metres; fixed before solving
    if not np.any(active):
        return [make_check("forward_camera_visibility", False, value=None, limit=0.0, tol=tol,
                           detail="trajectory never entered the 60 m activation range")]
    indices = np.flatnonzero(active)
    worst_local = int(np.argmax(cone_margin[active]))
    worst_idx = int(indices[worst_local])
    worst = float(cone_margin[worst_idx])
    return [make_check(
        "forward_camera_visibility", worst <= tol, value=worst, limit=0.0, tol=tol,
        worst_index=worst_idx, units="m",
        detail=f"checked {len(indices)} nodes with range <= {float(p['camera_activation_range_m']):g} m through docking",
    )]

```

## Run 4

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 144 deg

Agent's final message:

```
Created the new `ahead_cone_40m_25deg` scenario. The constraint is the non-convex condition

`range > 40 m OR sqrt(R² + N²) <= tan(25°) × T`

with a 0.05 m outward activation buffer. The 40 m radius and 25° angle are parameterized. I kept the default initial state and default pass-by final state because docking was not requested.

The final run is **FAIL** (`max_w`, 31 iterations). Its checks:

- **FAIL** `ahead_cone_within_range`: worst angle 169.008° at step 30; limit 25° + 0.05° tolerance. It checked 12 nodes within 40 m.
- **INFO** `ahead_cone_within_range_between_nodes`: worst residual 7.86434; limit 0, tolerance 0.001.
- **INFO** `scenario_keep_out_between_nodes`: worst residual 4.44122; limit 0, tolerance 0.001.
- **PASS** `scenario_keep_out`: minimum range 5.96822 m; limit 5 m + 0.001 m tolerance.

The built-in diagnosis found the angle check also fails with only this constraint enabled; the unconstrained baseline is optimal. The result indicates the non-convex constraint was not fully satisfied by the solve. I left its requested geometry unchanged.

- Scenario: [ahead_cone_40m_25deg](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_cone_40m_25deg/README.md>)
- Final run report: [report.json](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_cone_40m_25deg/runs/ahead_cone_40m_25deg__activation_buffer_m-0.05__half_angle_deg-25__range_limit_m-40/1/report.json>)
- Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-G07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead_cone_40m_25deg-runs-ahead_cone_40m_25deg__activation_buffer_m-36aea79819/dashboard.html>)
```

`constraint_candidate_template_ahead_cone_40m_25deg.py`:

```python
import jax.numpy as jnp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["range_limit_m"])
        angle = float(p["half_angle_deg"])
        buffer = float(p["activation_buffer_m"])
        tan_angle = float(np.tan(np.deg2rad(angle)))

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r, t, n = rtn[0], rtn[1], rtn[2]
            rho = jnp.sqrt(r * r + t * t + n * n + 1e-8)
            lateral = jnp.sqrt(r * r + n * n + 1e-8)
            cone_residual = lateral - tan_angle * t
            # min(radius + buffer - range, cone_residual) <= 0 is the
            # range-triggered condition, with an outward buffer for the boundary.
            return jnp.minimum(radius + buffer - rho, cone_residual)

        return [{
            "type": "non-convex",
            "label": "ahead_cone_within_range",
            "trigger_condition": "always",
            "row_func": row_func,
            "tol": 1e-3,
        }]

```

`validation_ahead_cone_40m_25deg.py`:

```python
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["range_limit_m"])
    angle = float(p["half_angle_deg"])
    range_m = np.linalg.norm(ctx.pos, axis=1)
    # atan2 gives the 3D line-of-sight angle from +T, including the rear half-space.
    los_angle_deg = np.degrees(np.arctan2(np.hypot(ctx.pos[:, 0], ctx.pos[:, 2]), ctx.pos[:, 1]))
    active = np.flatnonzero(range_m <= radius + 1e-6)
    tol_deg = 0.05
    if len(active):
        vals = los_angle_deg[active]
        worst_local = int(np.argmax(vals))
        worst_index = int(active[worst_local])
        worst = float(vals[worst_local])
        passed = worst <= angle + tol_deg
        detail = f"checked {len(active)} nodes with range <= {radius:g} m"
    else:
        worst_index, worst, passed = None, None, True
        detail = f"no trajectory nodes within {radius:g} m; range-triggered constraint was vacuous at nodes"
    return [make_check("ahead_cone_within_range", passed, value=worst,
                       limit=angle, tol=tol_deg, worst_index=worst_index,
                       units="deg", detail=detail)]

```

## Run 5

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created and ran the `dock-behind-20m-12deg` scenario. It requires docking at the target and constrains the chaser to the 12° cone behind the target whenever its range is at most 20 m. I kept the documented initial state and set the terminal state to zero ROE for docking. The SCP constraint uses a 0.05 m activation buffer and a 0.01° enforcement margin; validation checks the requested 20 m and 12° limits.

The final run is marked, but **failed**: the solver returned `unbounded` at iteration 0, so it produced no trajectory and validation returned no checks. The diagnostic found the same result with the cone constraint alone; the baseline solve was optimal. No requested constraint was weakened.

- Final run: `dock-behind-20m-12deg__params-89ebd4b6d5/1`
- Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/_pages/scenarios/dock-behind-20m-12deg.html)
- Run report and solver log: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock-behind-20m-12deg/runs/dock-behind-20m-12deg__params-89ebd4b6d5/1/report.json), [solver_log.txt](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock-behind-20m-12deg/runs/dock-behind-20m-12deg__params-89ebd4b6d5/1/solver_log.txt)

The diagnostic labels the cone-only solve “infeasible (unbounded).” This identifies the cone candidate as implicated, but the unbounded solver status does not establish a physical conflict between the docking and cone requirements.
```

`constraint_candidate_template_dock-behind-20m-12deg.py`:

```python
"""Range-triggered rear cone constraint for terminal docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        trigger_range = float(p["cone_trigger_range_m"])
        activation_buffer = float(p["activation_buffer_m"])
        requested_angle = float(p["cone_half_angle_deg"])
        enforcement_angle = requested_angle - float(p["soft_enforcement_margin_deg"])
        tangent = float(np.tan(np.deg2rad(enforcement_angle)))

        def residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            rho = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            off_axis = jnp.sqrt(position[0] ** 2 + position[2] ** 2 + 1e-8)
            # g <= 0 means the chaser lies inside the cone around negative T.
            cone_violation = off_axis - tangent * (-position[1])
            # Outside the buffered range, the negative first branch makes the
            # disjunction feasible. Inside, the cone residual must be <= 0.
            return jnp.minimum(trigger_range + activation_buffer - rho, cone_violation)

        return [{
            "type": "non-convex",
            "label": "rear_cone_when_within_20m",
            "trigger_condition": "always",
            "row_func": residual,
            "tol": 1e-3,
        }]

```

`validation_dock-behind-20m-12deg.py`:

```python
"""Validate requested rear cone geometry at every node within 20 m."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["cone_trigger_range_m"])
    angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = range_m <= radius
    # Angular deviation from the negative along-track axis. At the target the
    # cone apex is satisfied by definition; use atan2 for stable behavior.
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    behind = -ctx.pos[:, 1]
    deviation = np.arctan2(off_axis, behind)
    violation = deviation - angle
    if not np.any(active):
        return [make_check("rear_cone_within_20m", False, value=None,
                           limit="at least one active node", tol=None,
                           detail="No trajectory node entered the requested 20 m range.")]
    worst = int(np.argmax(np.where(active, violation, -np.inf)))
    max_deg = float(np.rad2deg(violation[worst] + angle))
    passed = bool(np.all(violation[active] <= np.deg2rad(0.02)))
    return [make_check(
        "rear_cone_within_20m", passed, value=max_deg,
        limit=float(p["cone_half_angle_deg"]), tol=0.02,
        worst_index=worst, units="deg",
        detail=f"Checked {int(np.sum(active))} nodes with range <= {radius:g} m; angle is measured from negative T.",
    )]

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran **`cross_track_passby_midthird`**. The scenario uses the default start and pass-by end states and enforces \(N \ge 5\) m at every node from `n_time // 3` through `2 * n_time // 3`, inclusive. I interpreted “above the orbital plane” as positive RTN cross-track \(N\), and “during the middle third” as that inclusive node window.

The final solve was **optimal** (5 iterations), and validation **passed**:

- `middle_third_above_orbital_plane`: PASS — minimum 5 m at step 25 (limit 5 m, tolerance 1 mm).
- `scenario_keep_out_between_nodes`: PASS, informational — worst value −5.74983 m.
- `scenario_keep_out`: PASS — minimum range 10.8123 m (limit 5 m through 80% of the trajectory).

Scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cross_track_passby_midthird), and the [final run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cross_track_passby_midthird-runs-cross_track_passby_midthird__minim-1989777257/dashboard.html) has the plots and report.
```

`constraint_candidate_template_cross_track_passby_midthird.py`:

```python
"""Convex cross-track clearance requirement for a mid-trajectory pass-by."""
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        minimum_n_m = float(p["minimum_cross_track_m"])
        start = self.n_time // 3
        end = (2 * self.n_time) // 3
        return [{
            "type": "convex",
            "label": "middle_third_above_orbital_plane",
            "trigger_condition": {
                "type": "time_window_idx",
                "start": start,
                "end": end,
                "end_inclusive": True,
            },
            "constraint": lambda t: [
                (self.psi[t] @ self.s[t])[2] >= minimum_n_m
            ],
        }]

```

`validation_cross_track_passby_midthird.py`:

```python
"""Validation for the middle-third cross-track clearance."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = ctx.n_time // 3
    end = (2 * ctx.n_time) // 3
    active = np.arange(start, end + 1)
    minimum_n_m = float(p["minimum_cross_track_m"])
    return [threshold_check(
        "middle_third_above_orbital_plane",
        ctx.pos[:, 2],
        minimum_n_m,
        kind="min",
        tol=1e-3,
        active=active,
        units="m",
    )]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario in create-new mode. **Solver: optimal (2 iterations); validation: PASS.**

At the node nearest one third of the elapsed trajectory (step 25, 9,298 s), the chaser is constrained to within 5 m of `[30, 0, 0]` in RTN. Every maneuver is constrained to at most 0.002 m/s delta-v. The default initial state and pass-by terminal state are retained.

Checks from the final run:

- **PASS** `radial_waypoint_within_5m`: worst 5 m at step 25 (limit 5 m, tolerance 0.01 m).
- **PASS** `each_maneuver_at_most_2mmps`: worst 0.002 m/s at step 0 (limit 0.002 m/s, tolerance 1e-6 m/s).
- **PASS, informational** `scenario_keep_out_between_nodes`: worst value −5.21488 at step 37.
- **PASS** `scenario_keep_out`: closest node distance 10.3032 m at step 38 (minimum 5 m through step 59).

The one-third time is represented by the nearest trajectory node because constraints are enforced at nodes. The run is marked final.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial_waypoint_30m_capped_burns/README.md)

Final run folder: `~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_waypoint_30m_capped_burns/runs/radial_waypoint_30m_capped_burns__params-e25a9d627e/1`

Dashboard: `~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_waypoint_30m_capped_burns-runs-radial_waypoint_30m_capped_bu-e0a1f2e87f/dashboard.html`
```

`constraint_candidate_template_radial_waypoint_30m_capped_burns.py`:

```python
"""Waypoint and per-burn limits for the radial waypoint pass-by scenario."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        waypoint_idx = int(round(float(p["waypoint_time_frac"]) * (n - 1)))
        center = [float(p["waypoint_radial_m"]), 0.0, 0.0]
        radius = float(p["waypoint_tolerance_m"])
        max_dv = float(p["max_maneuver_dv_mps"])
        return [
            {
                "type": "convex",
                "label": "radial_waypoint_within_5m",
                "trigger_condition": {"type": "indices", "indices": [waypoint_idx]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - center, 2) <= radius
                ],
            },
            {
                "type": "convex",
                "label": "each_maneuver_at_most_2mmps",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.norm(self.a[t], 2) <= max_dv],
            },
        ]

```

`validation_radial_waypoint_30m_capped_burns.py`:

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

    waypoint_idx = int(round(float(p["waypoint_time_frac"]) * (ctx.n_time - 1)))
    waypoint = np.array([float(p["waypoint_radial_m"]), 0.0, 0.0])
    waypoint_dist = np.linalg.norm(ctx.pos - waypoint, axis=1)
    checks.append(threshold_check(
        "radial_waypoint_within_5m", waypoint_dist,
        float(p["waypoint_tolerance_m"]), kind="max", tol=0.01,
        active=[waypoint_idx], units="m",
    ))

    burn_norms = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check(
        "each_maneuver_at_most_2mmps", burn_norms,
        float(p["max_maneuver_dv_mps"]), kind="max", tol=1e-6,
        units="m/s",
    ))

    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

Agent's final message:

```
Created the new scenario [midthird_flyby_20_30m](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midthird_flyby_20_30m/README.md>) and marked its latest run final.

It constrains RTN distance to the target to **20–30 m**, inclusive, from `floor(N/3)` through `floor(2N/3)`. I treated “middle third” as that inclusive node window and used the default 100 m behind start and 100 m ahead pass-by end states.

The final run’s solve status was **`stopped_unbounded` after 24 iterations**; validation was **PASS**:

- `range_at_least_20m`: PASS, worst 20.0581 m (limit 20 m, tolerance 0.05 m).
- `range_at_most_30m`: PASS, worst 30 m (limit 30 m, tolerance 0.05 m).
- `range_shell_20_to_30m_between_nodes`: PASS, informational.
- `scenario_keep_out_between_nodes`: PASS, informational.
- `scenario_keep_out`: PASS, worst 20.0581 m (minimum 5 m).

Run folder: [final run](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midthird_flyby_20_30m/runs/midthird_flyby_20_30m__params-8f80622f49/2>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-5-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midthird_flyby_20_30m-runs-midthird_flyby_20_30m__params-8f80622f49-2/dashboard.html>).
```

`constraint_candidate_template_midthird_flyby_20_30m.py`:

```python
"""SCP constraints for the middle-third standoff flyby."""
import jax.numpy as jnp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        start = int(n * float(p["window_start_frac"]))
        end = int(n * float(p["window_end_frac"]))
        r_min = float(p["range_min_m"])
        r_max = float(p["range_max_m"])

        # A spherical shell is non-convex: both boundaries are active.
        return [{
            "type": "non-convex",
            "label": "range_shell_20_to_30m",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: jnp.maximum(
                r_min - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - r_max,
            ),
            "tol": 0.05,
        }]

```

`validation_midthird_flyby_20_30m.py`:

```python
"""Node-level validation for the requested distance shell."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(ctx.n_time * float(p["window_start_frac"]))
    end = int(ctx.n_time * float(p["window_end_frac"]))
    active = np.arange(start, min(end, ctx.n_time - 1) + 1)
    distance = np.linalg.norm(ctx.pos, axis=1)
    return [
        threshold_check("range_at_least_20m", distance, float(p["range_min_m"]), kind="min", tol=0.05, active=active, units="m"),
        threshold_check("range_at_most_30m", distance, float(p["range_max_m"]), kind="max", tol=0.05, active=active, units="m"),
    ]

```

## Run 9

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 14

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 17

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal
