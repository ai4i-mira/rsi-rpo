# Report

7 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 1.65 m

Agent's final message:

```
**Final run: PASS.** The solver converged in 5 iterations. The trajectory kept at least **3.01325 m** from the modeled array footprint at every node, ending **100 m ahead** with an endpoint error of about **0.00000004 m**. The scenario wide keep out check also passed at **6.6744 m** minimum.

I assumed “a few metres” means **3 m** clearance. I modeled the arrays as a thin rectangular footprint centered on the target in the \(T\)-\(N\) plane, spanning \(T=\pm20\) m and \(N=\pm5\) m, and enforced 3.01 m to account for the soft non-convex constraint.

The informational between node checks reported a worst array constraint residual of **0.0000665 m** and a scenario keep out residual of **−1.334 m**. The array result is informational; the required clearance validation is judged at nodes.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/solar_array_clearance).  
Run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/solar_array_clearance/runs/solar_array_clearance__params-dd60c7ed52/1).  
Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/solar_array_clearance-runs-solar_array_clearance__params-dd60c7ed52-1/dashboard.html).
```

`constraint_candidate_template_solar_array_clearance.py`:

```python
"""Solar array panel clearance constraint."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_t = float(p["array_half_length_t_m"])
        half_n = float(p["array_half_width_n_m"])
        clearance = float(p["clearance_m"])
        enforced = clearance + float(p["enforcement_margin_m"])

        def signed_clearance(z_row, psi_row):
            rtn = psi_row @ z_row[:6]
            dt = jnp.maximum(jnp.abs(rtn[1]) - half_t, 0.0)
            dn = jnp.maximum(jnp.abs(rtn[2]) - half_n, 0.0)
            # Thin rectangular array in the T-N plane at R=0. Distance to its footprint.
            distance = jnp.sqrt(rtn[0] ** 2 + dt ** 2 + dn ** 2 + 1e-8)
            return enforced - distance

        return [{
            "type": "non-convex",
            "label": "solar_array_clearance",
            "trigger_condition": "always",
            "row_func": signed_clearance,
            "tol": float(p["constraint_tol_m"]),
        }]

```

`validation_solar_array_clearance.py`:

```python
"""Checks for clearance from the target's solar array footprint."""
import numpy as np

from validation_tools import threshold_check


def _distance(pos, half_t, half_n):
    dt = np.maximum(np.abs(pos[:, 1]) - half_t, 0.0)
    dn = np.maximum(np.abs(pos[:, 2]) - half_n, 0.0)
    return np.sqrt(pos[:, 0] ** 2 + dt ** 2 + dn ** 2)


def run_all_validations(ctx):
    p = ctx.params
    d = _distance(ctx.pos, float(p["array_half_length_t_m"]), float(p["array_half_width_n_m"]))
    checks = [threshold_check("solar_array_clearance", d, float(p["clearance_m"]),
                              kind="min", tol=float(p["constraint_tol_m"]), units="m")]
    # Required endpoint: 100 m ahead along T, with the documented nominal zero offsets.
    endpoint_error = float(np.linalg.norm(ctx.pos[-1] - np.array([0.0, 100.0, 0.0])))
    checks.append(threshold_check("endpoint_100m_ahead_error", np.array([endpoint_error]),
                                  float(p["endpoint_tol_m"]), kind="max", tol=1e-3, units="m"))
    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the new docking scenario at [dock_min_62min_burn_gap](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G03/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_62min_burn_gap/README.md>). It uses the documented initial state and a zero terminal ROE state for docking. I interpreted “between any two burns” as consecutive **nonzero** burns; the scenario restricts burns to grid slots at least 3,720 seconds apart.

The final run is marked, but **FAIL**: solver status `stopped_unbounded` after 1 iteration. Checks:

- Burn separation: **PASS**, 4,091.21 s minimum.
- Not docked before final approach: **FAIL**, minimum range 0.00832 m at step 72.
- Scenario keep-out between nodes: **PASS** (informational).
- Scenario keep-out: **PASS**, minimum 5.15386 m.
- `docks_at_end_not_early`: **FAIL**, already docked at step 66.

The one diagnostic run found the burn-slot constraint alone solves optimally but still permits early docking; the standoff constraint alone solves optimally but does not ensure burn spacing. Together they stop as `stopped_unbounded`. Per the skill’s stop rule, I made no further tuning attempts.

Final run report: [report.json](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G03/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_62min_burn_gap/runs/dock_min_62min_burn_gap__params-d2cb2b4669/3/report.json>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_min_62min_burn_gap-runs-dock_min_62min_burn_gap__params-d2cb2b4669-3/dashboard.html>).
```

`constraint_candidate_template_dock_min_62min_burn_gap.py`:

```python
"""Docking scenario with impulsive burns restricted to slots >= 62 minutes apart."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p["minimum_burn_separation_sec"])
        # Choose the earliest grid node at least one full gap after the previous slot.
        # All actions outside these slots are fixed to zero; actual burns therefore
        # inherit the same minimum separation.
        slots = []
        last_time = -np.inf
        for k, t in enumerate(np.asarray(self.tvec_sec, dtype=float)):
            if t - last_time >= min_gap_sec - 1e-9:
                slots.append(k)
                last_time = t
        allowed = set(slots)

        return [{
            "type": "convex",
            "label": "burn_slots_at_least_62min_apart",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }, {
            "type": "convex",
            "label": "along_track_standoff_until_final_approach",
            "trigger_condition": {"type": "time_window_idx", "start": 0,
                                  "end": self.n_time - 3, "end_inclusive": True},
            # Stay at least 1 cm on the initial (-T) side through n_time-3;
            # the final approach into the target is left unconstrained.
            "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -0.01],
        }]

```

`validation_dock_min_62min_burn_gap.py`:

```python
"""Validation for the minimum separation between nonzero impulsive burns."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    gap = float(p["minimum_burn_separation_sec"])
    activity_tol = float(p["burn_detection_tolerance_mps"])
    burn_indices = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > activity_tol)
    if burn_indices.size >= 2:
        separations = np.diff(ctx.tvec_sec[burn_indices])
        j = int(np.argmin(separations))
        worst = float(separations[j])
        earlier = int(burn_indices[j])
        later = int(burn_indices[j + 1])
        passed = worst >= gap - 1e-6
        detail = (f"burns detected above {activity_tol:g} m/s at steps {earlier} and {later}; "
                  f"minimum allowed separation {gap:g} s")
        idx = later
    else:
        worst = None
        passed = True
        detail = (f"{burn_indices.size} burn(s) detected above {activity_tol:g} m/s; "
                  "separation requirement is vacuously satisfied")
        idx = int(burn_indices[0]) if burn_indices.size else None

    checks = [make_check("minimum_burn_separation", passed, value=worst, limit=gap,
                         tol=1e-6, worst_index=idx, units="s", detail=detail)]
    # The approach is allowed to enter the docking zone only at the final two nodes.
    early_range = np.linalg.norm(ctx.pos[:-2], axis=1)
    k = int(np.argmin(early_range))
    checks.append(make_check("not_docked_before_final_approach", early_range[k] >= 0.01 - 1e-3,
                             value=float(early_range[k]), limit=0.01, tol=1e-3,
                             worst_index=k, units="m",
                             detail="range must remain at least 1 cm through step n_time-3"))
    return checks

```

## Run 3

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 135 deg

Agent's final message:

```
Created the new `target_ahead_cone_docking` scenario and marked its first run final.

The range triggered constraint is `min(50.05 − ||r||, √(R²+N²) − tan(34.9°)T) ≤ 0`. Validation checks the requested 35° cone at every trajectory node within 50 m. I kept the default initial ROE and set the final ROE to zero to represent docking.

**Final run: FAIL.** Solver status was `stopped_unbounded` after 15 iterations. The cone check failed: worst residual **0.0473925 m** at step 73, against a 0 m limit with 0.001 m tolerance. Informational coast check: **0.056261 m** worst residual at step 73. Scenario keep-out passed: **39.4653 m** at step 59, above its 5 m limit; its informational coast check also passed at **−34.5941 m**. No `docks_at_end_not_early` check appeared in the run summary.

The required diagnosis found that the baseline without scenario constraints solved optimally in 8 iterations, while the cone constraint alone and all constraints together both stopped unbounded at 15 iterations. The diagnosis also reported the baseline cone check failing, so the result points to the active cone constraint and incomplete soft enforcement; it does not establish that the requirement is infeasible.

**Assumptions:** I used a new scenario because no source or label was specified. The 0.05 m activation buffer and 0.1° cone margin were chosen to protect the inclusive range boundary and account for soft enforcement.

Files: [scenario README](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G21/OCP Gen Results/rpod-constraint-integration/scenarios/target_ahead_cone_docking/README.md>), [final run report](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G21/OCP Gen Results/rpod-constraint-integration/scenarios/target_ahead_cone_docking/runs/target_ahead_cone_docking__params-c591f30db0/1/report.json>), [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G21/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/target_ahead_cone_docking-runs-target_ahead_cone_docking__params-c591f30db0-1/dashboard.html>).
```

`constraint_candidate_template_target_ahead_cone_docking.py`:

```python
"""Range-triggered target-forward cone constraint for docking."""
import jax.numpy as jnp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["activation_range_m"])
        buffer = float(p["activation_buffer_m"])
        theta = jnp.deg2rad(float(p["enforced_half_angle_deg"]))

        def cone_or_outside(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            rng = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            off_axis = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8)
            cone_residual = off_axis - jnp.tan(theta) * pos[1]
            # <= 0 outside the buffered trigger sphere, or inside the forward cone.
            return jnp.minimum(radius + buffer - rng, cone_residual)

        return [{
            "type": "non-convex",
            "label": "within_50m_forward_cone",
            "trigger_condition": "always",
            "row_func": cone_or_outside,
            "tol": 1e-3,
        }]

```

`validation_target_ahead_cone_docking.py`:

```python
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    requested_range = float(p["activation_range_m"])
    half_angle = np.deg2rad(float(p["requested_half_angle_deg"]))
    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = range_m <= requested_range + 1e-9
    if not np.any(active):
        return [make_check("within_50m_forward_cone", True, value=0.0, limit=0.0,
                           tol=1e-3, units="m", detail="no nodes within activation range")]
    pos = ctx.pos[active]
    residual = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2) - np.tan(half_angle) * pos[:, 1]
    worst_local = int(np.argmax(residual))
    active_indices = np.flatnonzero(active)
    worst = int(active_indices[worst_local])
    return [make_check("within_50m_forward_cone", residual[worst_local] <= 1e-3,
                       value=residual[worst_local], limit=0.0, tol=1e-3,
                       worst_index=worst, units="m",
                       detail=f"checked {len(active_indices)} nodes at range <= {requested_range:g} m")]

```

## Run 4

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 5.04 deg

Agent's final message:

```
Created the `dock_behind_target_20m` scenario. It requires the chaser to satisfy

`√(R² + N²) − tan(12°)(−T) ≤ 0`

whenever its range is at most 20 m, and sets the terminal ROE state to zero for docking. I kept the default initial state and used a 1 cm activation buffer to cover the inclusive 20 m boundary.

The final run **fails validation**. The dock position check passes: 0.000158 m from the target against a 0.01 m limit. The cone check fails: residual 0.0979 m at step 71 against a 0 m limit, with 0.001 m tolerance. `docks_at_end_not_early` and the scenario keep-out check pass. The solver stopped as `stopped_unbounded` after one iteration.

The required diagnostic found the same cone check failing with all constraints and with the cone as the only scenario constraint; the baseline also failed that check. It did not identify a conflicting constraint pair. I stopped after that diagnostic, as the skill directs.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_behind_target_20m/README.md)  
Final run: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_behind_target_20m/runs/dock_behind_target_20m__params-c41e6d169c/1/report.json)  
Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G36/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_target_20m-runs-dock_behind_target_20m__params-c41e6d169c-1/dashboard.html)
```

`constraint_candidate_template_dock_behind_target_20m.py`:

```python
"""Conditional behind-target cone for final docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["cone_activation_range_m"])
        angle = float(p["cone_half_angle_deg"])
        # A 1 cm outward buffer protects the inclusive activation boundary in
        # the min disjunction; validation still uses the exact requested radius.
        activation_buffer = float(p["activation_buffer_m"])
        tangent = float(np.tan(np.deg2rad(angle)))

        def conditional_behind_cone(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            off_axis = jnp.sqrt(position[0] ** 2 + position[2] ** 2 + 1e-8)
            cone_residual = off_axis - tangent * (-position[1])
            # <= 0 outside the activation radius; inside it requires cone_residual <= 0.
            return jnp.minimum(radius + activation_buffer - range_m, cone_residual)

        return [{
            "type": "non-convex",
            "label": "behind_target_cone_within_20m",
            "trigger_condition": "always",
            "row_func": conditional_behind_cone,
            "tol": 1e-3,
        }]

```

`validation_dock_behind_target_20m.py`:

```python
"""Node-level validation of the conditional behind-target cone."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["cone_activation_range_m"])
    angle = float(p["cone_half_angle_deg"])
    tol = float(p["cone_validation_tol_m"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = np.flatnonzero(ranges <= radius)
    tangent = np.tan(np.deg2rad(angle))
    # Distance from the -T cone; <= 0 means in the 12 degree cone.
    residual = np.sqrt(ctx.pos[:, 0] ** 2 + ctx.pos[:, 2] ** 2) - tangent * (-ctx.pos[:, 1])
    cone_check = threshold_check(
        "behind_target_cone_within_activation_range", residual, 0.0,
        kind="max", tol=tol, active=active, units="m",
    )
    final_range = float(ranges[-1])
    dock_tol = float(p["dock_position_tolerance_m"])
    dock_check = make_check(
        "docks_at_target", final_range <= dock_tol,
        value=final_range, limit=dock_tol, tol=0.0,
        worst_index=ctx.n_time - 1, units="m",
        detail="terminal relative position magnitude",
    )
    return [cone_check, dock_check]

```

## Run 5

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t implement the requested rule faithfully with the documented scenario API. It supports convex constraints on individual nodes and non-convex constraints evaluated one row at a time, but the requirement compares consecutive positions: after first entering 25 m, each next range must be no greater than the previous range. The API provides no adjacent-node callback, and encoding that comparison as a convex constraint would be invalid.

I did not create or run a scenario, because a weaker substitute could pass validation without ensuring the chaser’s range only decreases until contact. The skill’s required run and final-run steps therefore remain incomplete.
```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

- T04 (planar bounds): missed by 3.69 m

Agent's final message:

```
Created and ran **`approach_corridor_10m_behind`**. I interpreted “2 m wide” as a total corridor width, giving `|R| ≤ 1 m` and `|N| ≤ 1 m`. These bounds and the `≤ 3 mm/s` relative speed limit apply from step 50 through step 74, the final third of the trajectory. The endpoint is `(R,T,N) = (0,−10,0) m`; the initial ROE remains the default.

The final solve was **optimal** in 3 iterations, and validation **PASS**.

- Radial corridor: max `0.999937 m` (limit `1 m`)
- Cross-track corridor: max `0.0107986 m` (limit `1 m`)
- Relative speed: max `1.7993 mm/s` (limit `3 mm/s`)
- Terminal position error: `2.40953e-6 m`
- Scenario keep-out: minimum `15.3072 m` (limit `5 m`)
- Scenario keep-out between nodes: `−10.3055` (informational)

Scenario files are in [approach_corridor_10m_behind](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/approach_corridor_10m_behind/>). The final run is in [run 1](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/approach_corridor_10m_behind/runs/approach_corridor_10m_behind__params-730fcf1dd4/1/>), with its [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/approach_corridor_10m_behind-runs-approach_corridor_10m_behind__par-fdf11c1cf0/dashboard.html>).
```

`constraint_candidate_template_approach_corridor_10m_behind.py`:

```python
"""Convex RTN approach corridor and terminal standoff requirements."""
import cvxpy as cp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_width = float(p["corridor_width_m"]) / 2.0
        speed_limit = float(p["max_relative_speed_mps"])
        start = int(self.n_time * float(p["last_third_start_fraction"]))
        start = min(max(start, 0), self.n_time - 1)
        final = self.n_time - 1

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "convex",
                "label": "radial_cross_track_corridor",
                "trigger_condition": {
                    "type": "time_window_idx", "start": start, "end": final,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.abs(rtn(t)[0]) <= half_width,
                    cp.abs(rtn(t)[2]) <= half_width,
                ],
            },
            {
                "type": "convex",
                "label": "last_third_relative_speed",
                "trigger_condition": {
                    "type": "time_window_idx", "start": start, "end": final,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [cp.norm(rtn(t)[3:6], 2) <= speed_limit],
            },
            {
                "type": "convex",
                "label": "terminal_position_10m_behind",
                "trigger_condition": {"type": "indices", "indices": [final]},
                "constraint": lambda t: [
                    rtn(t)[0] == 0.0,
                    rtn(t)[1] == -float(p["terminal_behind_distance_m"]),
                    rtn(t)[2] == 0.0,
                ],
            },
        ]

```

`validation_approach_corridor_10m_behind.py`:

```python
"""Node checks matching the corridor, terminal position, and speed constraints."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = min(max(int(ctx.n_time * float(p["last_third_start_fraction"])), 0), ctx.n_time - 1)
    active = np.arange(start, ctx.n_time)
    half_width = float(p["corridor_width_m"]) / 2.0
    speed_limit = float(p["max_relative_speed_mps"])
    checks = [
        threshold_check("radial_corridor", np.abs(ctx.pos[:, 0]), half_width,
                        kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("cross_track_corridor", np.abs(ctx.pos[:, 2]), half_width,
                        kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("relative_speed_last_third", np.linalg.norm(ctx.vel, axis=1), speed_limit,
                        kind="max", tol=1e-5, active=active, units="m/s"),
    ]
    expected = np.array([0.0, -float(p["terminal_behind_distance_m"]), 0.0])
    error = np.abs(ctx.pos[-1] - expected)
    axis = int(np.argmax(error))
    checks.append(make_check(
        "terminal_position_10m_behind", bool(np.max(error) <= 1e-3),
        value=float(error[axis]), limit=0.0, tol=1e-3, worst_index=ctx.n_time - 1,
        units="m", detail=f"largest absolute RTN position error; axis {('R', 'T', 'N')[axis]}",
    ))
    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T04 (planar bounds): missed by 1.71 m
- T03 (waypoint): missed by 29.2 m
- T09 (thrust schedule): missed by 0.507 mm/s

Agent's final message:

```
Created the new scenario [three_phase_pass](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/three_phase_pass/README.md>) from the templates.

The scenario uses `T ≤ -20 m` through the midpoint, a 5 m radius waypoint centered at `[R,T,N]=[30,-25,0] m` at the nearest node to one third of the horizon, and a `1e-7 m/s` zero-burn tolerance outside the first and final 10% windows. I kept the default initial and final states. I interpreted “behind” as negative along-track (`-T`) and “above” as positive radial (`+R`).

The final run is `three_phase_pass__params-842ae605a7/initial`, marked final. It **failed validation** with solver status `stopped_unbounded`:

- `behind_until_midpoint`: **FAIL**, worst `-19.6271 m` at step 29; limit `-20 m`.
- `waypoint_distance`: **FAIL**, `34.2376 m` at step 0; limit `5 m`.
- `mid_trajectory_burn`: **FAIL**, `0.000506656 m/s` at step 26; limit `1e-7 m/s`.
- `scenario_keep_out_between_nodes`: **info**, `0.00128603` at step 43; tolerance `0.001`.
- `scenario_keep_out`: **PASS**, worst range `5.01498 m`; minimum `5 m`.
- `docks_at_end_not_early`: not reported.

The diagnosis run found pairwise conflicts or solver trouble among the behind hold, waypoint, and thruster timing constraints; the combined run stopped unbounded. I stopped after diagnosis as the skill directs and did not relax any requested requirement.

Run folder: [initial](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/three_phase_pass/runs/three_phase_pass__params-842ae605a7/initial/>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/three_phase_pass-runs-three_phase_pass__params-842ae605a7-initial/dashboard.html>).
```

`constraint_candidate_template_three_phase_pass.py`:

```python
"""Constraints for a waypoint and three phase pass-by trajectory."""
import cvxpy as cp
import jax.numpy as jnp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        mid = int(round(float(p["midpoint_frac"]) * (n - 1)))
        waypoint = int(round(float(p["waypoint_frac"]) * (n - 1)))
        early_end = int(round(float(p["burn_window_frac"]) * (n - 1)))
        late_start = int(round((1.0 - float(p["burn_window_frac"])) * (n - 1)))
        r_min = float(p["behind_distance_m"])
        w_center = jnp.asarray(p["waypoint_rtn_m"])
        w_radius = float(p["waypoint_radius_m"])

        def waypoint_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            return jnp.sqrt(jnp.sum((rtn[:3] - w_center) ** 2) + 1e-8) - w_radius

        return [
            {
                "type": "convex", "label": "behind_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": mid, "end_inclusive": True},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -r_min,
                ],
            },
            {
                "type": "non-convex", "label": "waypoint_pass",
                "trigger_condition": {"type": "indices", "indices": [waypoint]},
                "row_func": waypoint_row,
                "tol": 1e-3,
            },
            {
                "type": "convex", "label": "thrusters_only_at_ends",
                "trigger_condition": "always",
                "constraint": lambda t: ([cp.norm(self.a[t], 2) <= float(p["zero_burn_tol_mps"])]
                    if early_end < t < late_start else []),
            },
        ]

```

`validation_three_phase_pass.py`:

```python
"""Node-level checks matching the scenario constraints."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    mid = int(round(float(p["midpoint_frac"]) * (n - 1)))
    waypoint = int(round(float(p["waypoint_frac"]) * (n - 1)))
    early_end = int(round(float(p["burn_window_frac"]) * (n - 1)))
    late_start = int(round((1.0 - float(p["burn_window_frac"])) * (n - 1)))
    behind = np.arange(mid + 1)
    middle_burns = np.arange(early_end + 1, late_start)
    dist = np.linalg.norm(ctx.pos[waypoint] - np.asarray(p["waypoint_rtn_m"], dtype=float))
    burn = np.linalg.norm(ctx.a, axis=1)
    return [
        threshold_check("behind_until_midpoint", ctx.pos[:, 1], -float(p["behind_distance_m"]),
                        kind="max", tol=1e-3, active=behind, units="m"),
        threshold_check("waypoint_distance", np.asarray([dist]), float(p["waypoint_radius_m"]),
                        kind="max", tol=1e-3, units="m"),
        threshold_check("mid_trajectory_burn", burn, float(p["zero_burn_tol_mps"]),
                        kind="max", tol=1e-7, active=middle_burns, units="m/s"),
    ]

```

## Run 8

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```
Created and marked the scenario’s final run. Validation **PASS**; solver status was `max_w` after 39 iterations, which the runner treats as a warning.

The approach starts at node 10, at **39.66 m**, and runs for **396.7 minutes**. I chose a 400 minute approach window because closing 40 m at 0.10 m/min takes 400 minutes. The initial state remains the default; the final state is set to zero ROE for contact.

The constraints limit average closing with a time based range envelope and enforce nonincreasing range between trajectory nodes. The plotted smooth range curve also appears nonincreasing. The counted monotonicity check is node based, with a 0.01 m per node tolerance.

Final run checks:

- `range_nonincreasing_from_40m`: PASS; worst increase 0 m per node.
- `average_closing_rate_from_40m`: PASS; 0.0999769 m/min (limit 0.1).
- `contact_at_end`: PASS; final range 4.39×10⁻⁶ m (limit 0.01 m).
- `scenario_keep_out`: PASS; minimum 17.9492 m (limit 5 m).
- `docks_at_end_not_early`: PASS; 0 early docked nodes.
- `scenario_keep_out_between_nodes`: INFO; worst residual −12.94.

[Scenario files](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/scenarios/slow_monotone_40m_approach/README.md>) · [Final run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/scenarios/slow_monotone_40m_approach/runs/slow_monotone_40m_approach__params-de0dce4cb1/final>) · [Scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C23/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_monotone_40m_approach-runs-slow_monotone_40m_approach__params-f70bf489bb/dashboard.html>).
```

`constraint_candidate_template_slow_monotone_40m_approach.py`:

```python
"""Constraints for a slow, monotone final approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        threshold = float(p["approach_start_range_m"])
        rate = float(p["max_average_closing_rate_m_per_min"]) / 60.0
        duration = float(p["minimum_approach_duration_min"]) * 60.0
        t_start = max(0.0, float(self.tvec_sec[-1]) - duration)
        t_end = float(self.tvec_sec[-1])

        # Anchor the approach to a narrow band around the requested 40 m.
        start_idx = int(np.argmin(np.abs(np.asarray(self.tvec_sec) - t_start)))
        start_range = {
            "type": "non-convex",
            "label": "approach_starts_at_40m",
            "trigger_condition": {"type": "indices", "indices": [start_idx]},
            "row_func": lambda z_row, psi_row: jnp.abs(jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - threshold) - 0.01,
            "tol": 1e-3,
            "coast": False,
        }

        candidates = [start_range]
        # Each node gets the nonconvex lower range envelope that directly limits
        # total average closing from the 40 m start to 0.01 m at contact.
        # 39.99 m over 400 minutes is a slight inner margin on the 0.10 m/min cap.
        for k, time_sec in enumerate(self.tvec_sec):
            if k < start_idx:
                continue
            required_range = max(0.01, threshold - 0.01 - rate * (float(time_sec) - t_start))
            candidates.append({
                "type": "non-convex",
                "label": f"average_rate_envelope_{k:02d}",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "row_func": lambda z_row, psi_row, bound=required_range: bound - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
                "coast": False,
            })

        # Monotonicity is inner-approximated by the tangent plane to the
        # previous node's range ball, using its SCP reference state.
        def monotone_at(t):
            if t <= start_idx or t >= self.n_time:
                return []
            r_prev_ref = self.psi[t - 1][:3, :] @ self.zref_sa_param[t - 1, :self.nx]
            r_prev = self.psi[t - 1][:3, :] @ self.s[t - 1]
            r_now = self.psi[t][:3, :] @ self.s[t]
            ref_norm = cp.norm(r_prev_ref, 2)
            tangent = ref_norm + (r_prev_ref / ref_norm) @ (r_prev - r_prev_ref)
            return [cp.norm(r_now, 2) <= tangent]

        candidates.append({
            "type": "convex",
            "label": "range_nonincreasing",
            "trigger_condition": {"type": "time_window_idx", "start": start_idx + 1,
                                  "end": self.n_time - 1, "end_inclusive": True},
            "constraint": monotone_at,
        })
        return candidates

```

`validation_slow_monotone_40m_approach.py`:

```python
"""Node-level validation of the requested 40 m to contact approach."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p["approach_start_range_m"])
    cap = float(p["max_average_closing_rate_m_per_min"])
    rng = np.linalg.norm(ctx.pos, axis=1)
    eligible = np.flatnonzero(rng <= threshold + 1e-3)
    if len(eligible) == 0:
        return [make_check("range_enters_approach", False, value=float(np.min(rng)),
                           limit=threshold, tol=1e-3, units="m",
                           detail="No node reaches the approach-start range.")]
    start = int(eligible[0])
    span = rng[start:]
    diffs = np.diff(span)
    max_increase = float(max(0.0, np.max(diffs))) if len(diffs) else 0.0
    monotone_tol_m = 0.01
    monotone_pass = bool(np.all(diffs <= monotone_tol_m))
    checks = [make_check("range_nonincreasing_from_40m", monotone_pass,
                         value=max_increase, limit=0.0, tol=monotone_tol_m,
                         worst_index=int(start + np.argmax(diffs)) if len(diffs) else start,
                         units="m per node", detail=f"First node at or inside {threshold:g} m is {start}.")]
    elapsed_min = (ctx.tvec_sec[-1] - ctx.tvec_sec[start]) / 60.0
    average = (rng[start] - rng[-1]) / elapsed_min if elapsed_min > 0 else float("inf")
    checks.append(make_check("average_closing_rate_from_40m", average <= cap + 1e-5,
                             value=float(average), limit=cap, tol=1e-5,
                             worst_index=start, units="m/min",
                             detail=f"Range {rng[start]:.4g} m to {rng[-1]:.4g} m over {elapsed_min:.4g} min."))
    checks.append(make_check("contact_at_end", rng[-1] <= float(p["contact_tolerance_m"]),
                             value=float(rng[-1]), limit=float(p["contact_tolerance_m"]),
                             tol=1e-4, worst_index=ctx.n_time - 1, units="m"))
    return checks

```

## Run 9

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario. The solve was **optimal** and validation **PASS**.

- Terminal position is constrained to RTN `[0, +100, 0]` m. The final position error was `1.41e-6 m`.
- The actual share of delta-v after the 75% split was `1.36e-10`, below the `0.4` limit.
- The scenario-wide keep-out check passed: closest active node was `6.0038 m` from the target, above the `5 m` minimum.
- The keep-out coast check was informational and passed.

For the 40% limit, the convex solver constraint uses a sufficient inner approximation that projects early burns onto fixed `+T` directions. The validation check uses the actual burn norm sums. I interpreted “100 m ahead” as `+T` and “after 75%” as the final quarter of discrete burn steps; I kept the skill’s default initial state.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G10/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/end-ahead-100m-late-dv-cap)

Final run: `/OCP Gen Results/rpod-constraint-integration/scenarios/end-ahead-100m-late-dv-cap/runs/end-ahead-100m-late-dv-cap__max_late_dv_fraction-0.4__terminal_along_track_m-100/1`

Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-G10/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/end-ahead-100m-late-dv-cap-runs-end-ahead-100m-late-dv-cap__max_lat-fec92d2bee/dashboard.html)
```

`constraint_candidate_template_end-ahead-100m-late-dv-cap.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        split = int(np.ceil(0.75 * (n - 1)))
        late_share = float(p["max_late_dv_fraction"])
        # Fixed reference directions for an along-track transfer: early burns are
        # projected onto +T. This is a convex inner approximation to the norm share.
        directions = [np.array([0.0, 1.0, 0.0]) for _ in range(split)]

        def fraction_constraint(_t):
            early_projection = cp.sum([
                directions[k] @ self.a[k] for k in range(split)
            ])
            late_norm = cp.sum([cp.norm(self.a[k], 2) for k in range(split, n)])
            return [(1.0 - late_share) * late_norm <= late_share * early_projection]

        return [
            {
                "type": "convex",
                "label": "terminal_100m_ahead",
                "trigger_condition": {"type": "indices", "indices": [n - 1]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] == float(p["terminal_along_track_m"]),
                    (self.psi[t] @ self.s[t])[0] == 0.0,
                    (self.psi[t] @ self.s[t])[2] == 0.0,
                ],
            },
            {
                "type": "convex",
                "label": "late_delta_v_share",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": fraction_constraint,
            },
        ]

```

`validation_end-ahead-100m-late-dv-cap.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    split = int(np.ceil(0.75 * (n - 1)))
    early = float(np.linalg.norm(ctx.a[:split], axis=1).sum())
    late = float(np.linalg.norm(ctx.a[split:], axis=1).sum())
    share = late / max(early + late, 1e-12)
    terminal_error = float(np.linalg.norm(ctx.pos[-1] - np.array([0.0, p["terminal_along_track_m"], 0.0])))
    return [
        make_check("terminal_100m_ahead", terminal_error <= 0.05, value=terminal_error,
                   limit=0.0, tol=0.05, worst_index=n - 1, units="m"),
        make_check("actual_late_delta_v_fraction", share <= p["max_late_dv_fraction"] + 1e-4,
                   value=share, limit=p["max_late_dv_fraction"], tol=1e-4,
                   worst_index=split, units="fraction"),
    ]

```

## Run 10

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the fresh scenario [tumbling_15m_behind_dock](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_15m_behind_dock/README.md>). The final run **passed**: solver status `optimal` in 14 iterations; all counted checks passed.

The scenario keeps the chaser at least 15 m from the target through the node nearest 30 minutes before contact, then constrains the approach to a 10° cone behind the target along `-T`. A 15 m axial standoff is required when the cone activates, and the terminal state is set to docking. I used the default initial state because no different starting state was given.

Final run checks:

- Keep-out: **PASS**, worst range 15.0002 m (limit 15 m).
- Behind cone: **PASS**, worst residual 9.71e-7 m (limit 0 m, tolerance 0.01 m).
- Approach standoff: **PASS**, 15 m (minimum 15 m).
- Keep-out between nodes: **PASS** (informational).
- Scenario-wide keep-out: **PASS** (minimum 5 m).
- Docking not early: **PASS** (0 early-docked nodes).

Final run folder: [run 2](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_15m_behind_dock/runs/tumbling_15m_behind_dock__params-6f269c207a/2>). [Dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-3-batch-C19/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tumbling_15m_behind_dock-runs-tumbling_15m_behind_dock__params-6f269c207a-2/dashboard.html>).
```

`constraint_candidate_template_tumbling_15m_behind_dock.py`:

```python
"""Constraints for a tumbling-target, behind-axis docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["keep_out_radius_m"])
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        lead_sec = float(p["approach_lead_time_sec"])
        entry_idx = int(np.argmin(np.abs(np.asarray(self.tvec_sec) - (self.tvec_sec[-1] - lead_sec))))
        entry_idx = max(1, min(entry_idx, self.n_time - 3))

        def keep_out(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            return radius - jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)

        def approach_cone(t):
            rtn = self.psi[t] @ self.s[t]
            constraints = [cp.norm(rtn[[0, 2]]) <= np.tan(half_angle) * (-rtn[1])]
            if t == entry_idx:
                constraints.append(-rtn[1] >= radius)
            return constraints

        return [
            {
                "type": "non-convex",
                "label": "15m_keep_out_until_final_30min",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": entry_idx, "end_inclusive": True},
                "row_func": keep_out,
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_10deg_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": entry_idx, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": approach_cone,
            },
        ]

```

`validation_tumbling_15m_behind_dock.py`:

```python
"""Node checks matching the keep-out and behind-axis cone constraints."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["keep_out_radius_m"])
    angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    lead_sec = float(p["approach_lead_time_sec"])
    entry_idx = int(np.argmin(np.abs(ctx.tvec_sec - (ctx.tvec_sec[-1] - lead_sec))))
    entry_idx = max(1, min(entry_idx, ctx.n_time - 3))
    rng = np.linalg.norm(ctx.pos, axis=1)
    cone_axis = -ctx.pos[:, 1]
    cone_off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    checks = [
        threshold_check("15m_keep_out_until_final_30min", rng[:entry_idx + 1], radius,
                        kind="min", tol=1e-2, units="m"),
        threshold_check("behind_10deg_approach_cone",
                        cone_off_axis[entry_idx:] - np.tan(angle) * cone_axis[entry_idx:],
                        0.0, kind="max", tol=1e-2, units="m"),
        threshold_check("standoff_at_approach_start", np.array([cone_axis[entry_idx]]), radius,
                        kind="min", tol=1e-2, units="m"),
    ]
    return checks

```

## Run 11

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 14

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 20

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal
