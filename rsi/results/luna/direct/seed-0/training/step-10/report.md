# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 1.64 m

Agent's final message:

```
**Final run: PASS.** The solver finished optimally in 12 iterations.

I modeled the arrays as a thin panel centered on the target, with 40 m along T (flight direction) and 10 m along N. Since the prompt did not specify the width axis or panel thickness, I assumed N and zero thickness. The trajectory must stay at least 3 m from the panel; the final ROE `[0, 100, 0, 0, 0, 0]` represents 100 m ahead along T. Validation tolerance is 0.05 m.

Checks from the final run:

- `solar_array_clearance`: **PASS**, minimum 3.00333 m at step 30; limit 3 m, tolerance 0.05 m.
- `solar_array_clearance_between_nodes`: **PASS** (informational), worst residual −0.0000777.
- `scenario_keep_out_between_nodes`: **PASS** (informational), worst residual −1.34163.
- `scenario_keep_out`: **PASS**, minimum 6.67754 m; required 5 m through step 59.

Scenario files are in [solar_array_clearance_pass](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C01/OCP Gen Results/rpod-constraint-integration/scenarios/solar_array_clearance_pass>). Run results are in [run 1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C01/OCP Gen Results/rpod-constraint-integration/scenarios/solar_array_clearance_pass/runs/solar_array_clearance_pass-8a97dcd7/1>); the [dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C01/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/solar_array_clearance_pass-runs-solar_array_clearance_pass-8a97dcd7-1/dashboard.html>) contains the figures and report.
```

`constraint_candidate_template_solar_array_clearance_pass.py`:

```python
"""Solar-array panel clearance constraint."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_r = float(p.get("array_halfspan_thickness_m", 0.0))
        half_t = float(p.get("array_halfspan_flight_m", 20.0))
        half_n = float(p.get("array_halfspan_width_m", 5.0))
        clearance = float(p.get("array_clearance_m", 3.0))

        def clearance_residual(z_row, psi_row):
            position = (psi_row @ z_row[:self.nx])[:3]
            # RTN order is R,T,N; distance to the thin rectangular panel.
            outside = jnp.maximum(jnp.abs(position) - jnp.array([half_r, half_t, half_n]), 0.0)
            distance = jnp.sqrt(jnp.sum(outside ** 2) + 1e-12)
            return clearance - distance

        return [{
            "type": "non-convex",
            "label": "solar_array_clearance",
            "trigger_condition": "always",
            "row_func": clearance_residual,
            "tol": float(p.get("clearance_validation_tol_m", 0.05)),
        }]

```

`validation_solar_array_clearance_pass.py`:

```python
"""Independent node check of distance to the solar-array panel envelope."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half = np.array([
        float(p.get("array_halfspan_thickness_m", 0.0)),
        float(p.get("array_halfspan_flight_m", 20.0)),
        float(p.get("array_halfspan_width_m", 5.0)),
    ])
    outside = np.maximum(np.abs(ctx.pos) - half[None, :], 0.0)
    distance = np.linalg.norm(outside, axis=1)
    clearance = float(p.get("array_clearance_m", 3.0))
    return [threshold_check(
        "solar_array_clearance", distance, clearance, kind="min",
        tol=float(p.get("clearance_validation_tol_m", 0.05)),
        units="m",
    )]

```

## Run 2

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new `dock_from_behind_slow` scenario. I interpreted “last 10 m” as the interval from first entering a 10 m range through docking, “relative speed” as total RTN velocity magnitude, and “from behind” as the negative T axis. The terminal state is the target; the default initial state remains 100 m behind.

The constraints use a 0.0016667 m/s speed cap and a 0.5 m lateral offset cap. A baseline trajectory set the approach suffix at node 64 of 75. The final run is recorded at [final_run.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind_slow/final_run.json).

**Result: FAIL.** The solver reported infeasible warm starts, then returned “unbounded” from its fallback solver without producing a trajectory. Consequently, no constraint validation checks could be evaluated. I invoked the prescribed diagnosis, but it produced no diagnosis report. I did not alter the limits or search for a feasible window.

The run and dashboard are under [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C12/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind_slow/).
```

`constraint_candidate_template_dock_from_behind_slow.py`:

```python
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if p.get("baseline_mode", False):
            return []
        rlim = float(p["final_approach_range_m"])
        vmax = float(p["max_relative_speed_mps"])
        lateral = float(p["max_lateral_offset_m"])
        start = int(p["approach_suffix_start_idx"])
        dirs = np.asarray(p["approach_outward_directions"], dtype=float)
        out = []
        if start > 0:
            out.append({
                "type": "convex", "label": "remain_outside_final_10m_before_suffix",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": start - 1, "end_inclusive": True},
                "constraint": lambda t: [dirs[t] @ (self.psi[t] @ self.s[t])[:3] >= rlim + float(p["approach_activation_margin_m"])]
            })
        out.append({
            "type": "convex", "label": "slow_aligned_behind_approach",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 1, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= rlim,
                cp.norm((self.psi[t] @ self.s[t])[3:], 2) <= vmax,
                cp.norm((self.psi[t] @ self.s[t])[[0, 2]], 2) <= lateral,
                (self.psi[t] @ self.s[t])[1] <= 0.0,
            ]
        })
        return out


```

`validation_dock_from_behind_slow.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    if p.get("baseline_mode", False):
        return [make_check("baseline_trajectory_generated", True)]
    start = int(p["approach_suffix_start_idx"])
    active = np.arange(start, ctx.n_time)
    return [
        threshold_check("final_10m_total_relative_speed", np.linalg.norm(ctx.vel, axis=1), float(p["max_relative_speed_mps"]), tol=1e-6, active=active, units="m/s"),
        threshold_check("final_10m_lateral_offset", np.linalg.norm(ctx.pos[:, [0, 2]], axis=1), float(p["max_lateral_offset_m"]), tol=1e-3, active=active, units="m"),
        threshold_check("approach_range_within_10m", np.linalg.norm(ctx.pos, axis=1), float(p["final_approach_range_m"]), tol=1e-3, active=active, units="m"),
        threshold_check("approach_from_behind", ctx.pos[:, 1], 0.0, kind="max", tol=1e-3, active=active, units="m"),
    ]

```

## Run 3

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario files are in [client_satellite_safety_pass](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C25/OCP Gen Results/rpod-constraint-integration/scenarios/client_satellite_safety_pass>), but I could not complete the required final run.

I interpreted “roughly the final orbit” as the last of the five equal-duration orbits, kept the default initial state, and set the terminal state 100 m ahead along-track. The first run failed because the coast constraint used a non-DCP norm equality; I changed it to a vector equality. The retry created a run folder but produced no report or completed summary, so I can’t claim a solve status, checks, or dashboard result. The skill requires a completed run marked final before handoff; despite the retry using `--final`, that requirement remains unmet.
```

`constraint_candidate_template_client_satellite_safety_pass.py`:

```python
"""Safety constraints for the client satellite inspection pass."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        rmin = float(p["keep_out_radius_m"])
        burn_cap = float(p["burn_cap_enforcement_mps"])
        final_orbit_start = float(self.tvec_sec[-1]) * (1.0 - float(p["coast_last_orbits"]) / float(p["coast_horizon_orbits"]))
        active_burns = [t for t in range(self.n_time) if float(self.tvec_sec[t]) >= final_orbit_start]
        return [
            {"type":"non-convex", "label":"keep_out_25m", "trigger_condition":"always",
             "row_func":lambda z_row, psi_row: rmin - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
             "tol":1e-3},
            {"type":"convex", "label":"per_burn_cap_1_5mms", "trigger_condition":"always",
             "constraint":lambda t: [cp.norm(self.a[t],2) <= burn_cap]},
            {"type":"convex", "label":"final_orbit_coast", "trigger_condition":"always",
             "constraint":lambda t: [self.a[t] == 0] if t in active_burns else []},
        ]

```

`validation_client_satellite_safety_pass.py`:

```python
"""Independent node checks for the requested inspection constraints."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p=ctx.params
    checks=[]
    ranges=np.linalg.norm(ctx.pos,axis=1)
    checks.append(threshold_check("keep_out_25m", ranges, float(p["keep_out_radius_m"])-0.01, kind="min", tol=1e-3, units="m"))
    burns=np.linalg.norm(ctx.a,axis=1)
    checks.append(threshold_check("per_burn_cap_1_5mms", burns, float(p["max_burn_mps"]), kind="max", tol=1e-5, units="m/s"))
    start=float(ctx.tvec_sec[-1])*(1-float(p["coast_last_orbits"])/float(p["coast_horizon_orbits"]))
    active=np.flatnonzero(ctx.tvec_sec >= start)
    checks.append(threshold_check("final_orbit_coast", burns, 1e-8, kind="max", tol=1e-8, active=active, units="m/s"))
    end_error=float(np.linalg.norm(ctx.pos[-1]-np.array([0.0,100.0,0.0])))
    from validation_tools import make_check
    checks.append(make_check("terminal_100m_ahead", end_error <= 0.05, value=end_error, limit=0.05, tol=0.0, worst_index=ctx.n_time-1, units="m", detail="RTN terminal position error from [0, 100, 0] m"))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created `dock_min_burn_spacing_31min` from the templates. The final run is **FAIL**: terminal docking and 31-minute burn spacing pass, but the solver reaches the target early at node 72 despite the 2 cm preterminal standoff constraint. The solve ends at `max_iter`.

The one diagnosis run found that removing the burn schedule lets the standoff scenario pass, and removing the standoff lets the burn schedule scenario solve. It reports the 31-minute burn constraint as conflicting with the other constraint. I kept the requested spacing unchanged.

**Final run checks**

- `terminal_docking_position`: PASS — 0.00000319 m
- `terminal_docking_relative_speed`: PASS — 3.48e-11 m/s
- `preterminal_standoff`: FAIL — 0.00000325 m; limit 0.01 m
- `minimum_burn_separation`: PASS — 2,231.57 s; limit 1,860 s; 8 burns detected
- `preterminal_standoff_between_nodes`: PASS (informational)
- `scenario_keep_out_between_nodes`: PASS (informational)
- `scenario_keep_out`: PASS — 23.65 m; minimum 5 m
- `docks_at_end_not_early`: FAIL — docked from node 72

Assumptions: I used the required default initial state, set the terminal ROE state to `[0, 0, 0, 0, 0, 0]` for docking, and used a 1 μm/s burn detection threshold. Eligible burn nodes are scheduled from the actual solver time grid, with at least 1,860 seconds between slots.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-G13/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min_burn_spacing_31min/README.md). Final run report and dashboard: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-G13/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min_burn_spacing_31min/runs/dock_min_burn_spacing_31min-5db5268e/2) and [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-G13/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_min_burn_spacing_31min-runs-dock_min_burn_spacing_31min-5db5268e-2/dashboard.html).
```

`constraint_candidate_template_dock_min_burn_spacing_31min.py`:

```python
"""Scenario SCP constraints: docking, burn schedule, and preterminal standoff."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_sep = float(p["minimum_burn_separation_sec"])
        times = self.tvec_sec
        eligible = []
        for i, ti in enumerate(times):
            if not eligible or ti - times[eligible[-1]] >= min_sep - 1e-9:
                eligible.append(i)
        allowed = set(eligible)

        return [
            {
                "type": "convex",
                "label": "minimum_31min_burn_separation",
                "trigger_condition": "always",
                "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
            },
            {
                "type": "non-convex",
                "label": "preterminal_standoff",
                "trigger_condition": {
                    "type": "time_window_idx", "start": 0,
                    "end": self.n_time - 3, "end_inclusive": True,
                },
                "row_func": lambda z_row, psi_row: (
                    0.02 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_dock_min_burn_spacing_31min.py`:

```python
"""Validation for docking, standoff and minimum time between burns."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    pos_norm = np.linalg.norm(ctx.pos, axis=1)
    checks.append(make_check(
        "terminal_docking_position", bool(pos_norm[-1] <= 0.01),
        value=float(pos_norm[-1]), limit=0.0, tol=0.01,
        worst_index=ctx.n_time - 1, units="m",
        detail="Terminal chaser-target position separation; docking tolerance is 1 cm.",
    ))
    vel_norm = np.linalg.norm(ctx.vel[-1])
    checks.append(make_check(
        "terminal_docking_relative_speed", bool(vel_norm <= 1e-4),
        value=float(vel_norm), limit=0.0, tol=1e-4,
        worst_index=ctx.n_time - 1, units="m/s",
        detail="Terminal relative speed; docking tolerance is 0.1 mm/s.",
    ))
    preterminal = np.arange(0, ctx.n_time - 2)
    idx = int(preterminal[np.argmin(pos_norm[preterminal])])
    min_standoff = float(pos_norm[idx])
    checks.append(make_check(
        "preterminal_standoff", min_standoff >= 0.01,
        value=min_standoff, limit=0.01, tol=0.0,
        worst_index=idx, units="m",
        detail="Actual unsmoothed range stays outside the runtime early-docking distance before the final two nodes; solver constraint requires 2 cm through n_time-3.",
    ))
    burn_magnitudes = np.linalg.norm(ctx.a, axis=1)
    burn_nodes = np.flatnonzero(burn_magnitudes > float(p["burn_detection_threshold_mps"]))
    if len(burn_nodes) >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_nodes])
        j = int(np.argmin(gaps))
        min_gap, idx = float(gaps[j]), int(burn_nodes[j + 1])
        passed = min_gap >= float(p["minimum_burn_separation_sec"]) - 1e-6
    else:
        min_gap, idx, passed = float("inf"), None, True
    checks.append(make_check(
        "minimum_burn_separation", passed, value=min_gap,
        limit=float(p["minimum_burn_separation_sec"]), tol=1e-6,
        worst_index=idx, units="s",
        detail=f"Burns are nodes with ||a|| > {float(p['burn_detection_threshold_mps']):g} m/s; detected {len(burn_nodes)} burns.",
    ))
    return checks

```

## Run 5

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the **`dock_from_behind`** scenario. It docks at the target from the default starting state and enforces a 10° camera cone around the −T axis from 25 m inward.

The cone is active from node 50, the baseline’s first node at or inside 25 m. Before then, fixed baseline directions enforce a 25.01 m standoff. The terminal state is `[0, 0, 0, 0, 0, 0]` to represent docking. These are the assumptions used to translate “from behind” and “about 25 m in.”

**Final run:** `dock_from_behind-142628eb/t-745a0c`  
**Solve:** optimal, 15 iterations. **Validation:** PASS.

- Camera cone residual: PASS; worst `5.54e-7 m` (limit `0 m`, tolerance `0.001 m`).
- Approach from behind: PASS; worst axial position `−1.94e-6 m` (limit `0 m`, tolerance `0.001 m`).
- Scenario keep-out: PASS; closest checked node `8.51 m` (minimum `5 m`).
- Docking not early: PASS; `0` early docking nodes.
- Scenario keep-out between nodes: informational, as reported by the runner.

Scenario files are in [the scenario folder](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C08/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind). Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-C08/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind-142628eb-t-745a0c/dashboard.html).
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario constraints for rear docking with camera visibility."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["camera_branch_start_idx"])
        end = int(p["camera_branch_end_idx"])
        radius = float(p["camera_activation_range_m"])
        margin = float(p["camera_axis_margin_m"])
        angle = np.deg2rad(float(p["camera_half_angle_deg"]))
        dirs = np.asarray(p["camera_outward_directions_rtn"], dtype=float)
        candidates = []
        if start > 0:
            candidates.append({
                "type": "convex", "label": "pre_camera_standoff",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": start - 1, "end_inclusive": True},
                "constraint": lambda t: [dirs[t] @ (self.psi[t] @ self.s[t])[:3] >= radius + margin],
            })
        candidates.append({
            "type": "convex", "label": "rear_camera_cone",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[ [0, 2] ], 2) <= np.tan(angle) * (-(self.psi[t] @ self.s[t])[1]),
                -(self.psi[t] @ self.s[t])[1] >= 0,
            ],
        })
        return candidates

```

`validation_dock_from_behind.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p=ctx.params
    checks=[]
    ranges=np.linalg.norm(ctx.pos,axis=1)
    active=np.flatnonzero(ranges <= float(p["camera_activation_range_m"]) + 1e-9)
    angle=np.deg2rad(float(p["camera_half_angle_deg"]))
    axial=-ctx.pos[:,1]
    offaxis=np.linalg.norm(ctx.pos[:,[0,2]],axis=1)
    residual=offaxis-np.tan(angle)*axial
    if len(active):
        checks.append(threshold_check("camera_cone_residual",residual,0.0,kind="max",tol=1e-3,active=active,units="m"))
        checks.append(make_check("camera_approach_from_behind",bool(np.all(axial[active] >= -1e-3)),value=float(np.min(axial[active]),) if len(active) else None,limit=0.0,tol=1e-3,worst_index=int(active[np.argmin(axial[active])]),units="m"))
    else:
        checks.append(make_check("camera_cone_residual",False,detail="No nodes entered the 25 m camera activation range."))
        checks.append(make_check("camera_approach_from_behind",False,detail="No nodes entered the 25 m camera activation range."))
    return checks

```

## Run 6

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `dock_from_behind_radial_corridor` scenario. **The solve is optimal and validation passes.** The run is marked final.

The constraints use RTN coordinates: within 20 m of the target, radial offset `√(R²+N²) ≤ 1.5 m`, and `T ≤ 0` to encode approaching from behind. The solver enforces a 1.49 m radial limit to allow for soft enforcement; validation checks the requested 1.5 m limit with 0.005 m tolerance. I kept the default initial state and set the terminal state to the target for docking.

All checks passed: radial offset **1.48971 m** worst; approach from behind **−2.95×10⁻⁶ m** worst; terminal position error **2.97×10⁻⁶ m**; scenario keep-out minimum **9.37875 m** against 5 m; and no early docking. All three between-node checks also passed and are informational.

- Final run: [report.json](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-G05/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind_radial_corridor/runs/dock_from_behind_radial_corridor-21721bce/1/report.json)
- Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-G05/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind_radial_corridor-runs-dock_from_behind_radial_corrid-3764015f02/dashboard.html)
```

`constraint_candidate_template_dock_from_behind_radial_corridor.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p["activation_range_m"])
        radial_limit = float(p["radial_offset_limit_m"])
        margin = float(p["enforcement_margin_m"])
        inactive = -1.0
        def in_range(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            return jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8) <= gate
        return [
            {"type": "non-convex", "label": "radial_offset_within_20m", "trigger_condition": "always",
             "row_func": lambda z_row, psi_row: jnp.where(
                 in_range(z_row, psi_row),
                 jnp.sqrt((psi_row @ z_row[:self.nx])[0] ** 2 + (psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8)
                 - (radial_limit - margin), inactive),
             "inactive_con_value": inactive, "tol": 1e-3},
            {"type": "non-convex", "label": "approach_from_behind", "trigger_condition": "always",
             "row_func": lambda z_row, psi_row: jnp.where(
                 in_range(z_row, psi_row), (psi_row @ z_row[:self.nx])[1], inactive),
             "inactive_con_value": inactive, "tol": 1e-3},
        ]

```

`validation_dock_from_behind_radial_corridor.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    active = np.linalg.norm(ctx.pos, axis=1) <= float(p["activation_range_m"]) + 1e-9
    radial = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])
    checks = [
        threshold_check("radial_offset_within_20m", radial, float(p["radial_offset_limit_m"]), kind="max", tol=5e-3, active=np.flatnonzero(active), units="m"),
        threshold_check("approach_from_behind", ctx.pos[:, 1], 0.0, kind="max", tol=1e-2, active=np.flatnonzero(active), units="m"),
        threshold_check("terminal_dock_position", np.linalg.norm(ctx.pos[-1]), 0.0, kind="max", tol=1e-2, units="m"),
    ]
    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new `dock_late_burn_cap_0p5mms` scenario. It sets the terminal state to docking and caps each maneuver from `floor(n_time/2)` through the end at **0.5 mm/s**. I kept the standard initial state and scenario wide keep out.

The final run passed: solver status **optimal**; the largest late maneuver was **0.000499481 m/s**. The scenario keep out and `docks_at_end_not_early` checks also passed. The between nodes keep out check passed and is informational.

- [Scenario files](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock_late_burn_cap_0p5mms/README.md>)
- [Final run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock_late_burn_cap_0p5mms/runs/dock_late_burn_cap_0p5mms-0e4dc507/1>)
- [Dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-10-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_late_burn_cap_0p5mms-runs-dock_late_burn_cap_0p5mms-0e4dc507-1/dashboard.html>)

Assumption: “second half” means maneuver indices from `floor(n_time/2)` onward, inclusive.
```

`constraint_candidate_template_dock_late_burn_cap_0p5mms.py`:

```python
"""Late maneuver cap for docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_burn = float(p.get("max_late_burn_mps", 0.0005))
        start = self.n_time // 2
        return [{
            "type": "convex",
            "label": "late_individual_burn_cap",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 1, "end_inclusive": True},
            "constraint": lambda t: [cp.norm(self.a[t], 2) <= max_burn],
        }]


```

`validation_dock_late_burn_cap_0p5mms.py`:

```python
"""Independent node validation for the late individual burn cap."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cap = float(p.get("max_late_burn_mps", 0.0005))
    start = ctx.n_time // 2
    active = np.arange(start, ctx.n_time)
    burn_norms = np.linalg.norm(ctx.a, axis=1)
    return [threshold_check(
        "late_individual_burn_cap", burn_norms, cap,
        kind="max", tol=1e-7, active=active, units="m/s",
    )]


```

## Run 8

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 9

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 10

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 14

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 16

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
