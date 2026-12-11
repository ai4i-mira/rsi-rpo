# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I created [the new scenario README](<~/rpod-wt\si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-C09\OCP Gen Results\rpod-constraint-integration\scenarios\lidar_monotonic_docking\README.md>) and set docking as the terminal state. The baseline run did not complete successfully: the runner reported `No constraint_candidate_template_*.py` on its first attempt; after correcting the filename, the second attempt started but returned without a solve summary.

The requested monotonic range constraint, validation, and final marked run are therefore **not complete**. I can’t report a pass or provide final-run evidence from this attempt.
```

`constraint_candidate_template_lidar_monotonic_docking.py`:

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
        return []

```

`validation_lidar_monotonic_docking.py`:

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

    # Example: position magnitude stays under a limit inside an index window.
    # limit = float(p.get("max_range_m", 30.0))
    # window = np.arange(int(p.get("window_start_idx", 0)), int(p.get("window_end_idx", ctx.n_time - 1)) + 1)
    # checks.append(threshold_check("max_range", np.linalg.norm(ctx.pos, axis=1), limit,
    #                               kind="max", tol=1e-3, active=window, units="m"))

    return checks

```

## Run 2

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T05 (approach cone): missed by 15.2 m

Agent's final message:

```
Created and ran the `dock_behind_plume_safe` scenario. The solver returned **optimal** and validation **PASS**.

Assumptions: the five orbit horizon has 51 nodes, so I used indices 40–50 for the last orbit. I treated “roughly 30 m” as an inclusive 30 m threshold. The final state is the target state `[0, 0, 0, 0, 0, 0]` to represent docking.

The constraints are:

- From node 40 through docking, the chaser stays inside a 15° cone about the −T axis; at node 40, it must be at least 20 m behind the target.
- At pre-contact nodes within 30 m, the burn’s outward radial component must be nonpositive. The contact burn is exempt.

All checks passed: cone residual `1.52739e-07 m`; entry standoff `33.9663 m` (minimum 20 m); outward burn component `2.68167e-10 m/s` (maximum 0); scenario keep-out `5.01 m` (minimum 5 m); and no early docking. The automatic scenario keep-out coast check also passed and is informational.

Scenario files are in [dock_behind_plume_safe](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-C10/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_plume_safe/>). Final run: `runs/dock_behind_plume_safe-2d68c8bf/1`. Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-C10/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_plume_safe-runs-dock_behind_plume_safe-2d68c8bf-1/dashboard.html>).
```

`constraint_candidate_template_dock_behind_plume_safe.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cone_start = int(p["cone_start_idx"])
        cone_end = self.n_time - 1
        half = np.deg2rad(float(p["cone_half_angle_deg"]))
        entry = float(p["entry_standoff_m"])
        radius = float(p["plume_radius_m"])
        return [
            {"type": "convex", "label": "behind_approach_cone",
             "trigger_condition": {"type": "time_window_idx", "start": cone_start, "end": cone_end, "end_inclusive": True},
             "constraint": lambda t: [
                 cp.norm((self.psi[t] @ self.s[t])[[0, 2]], 2) <= np.tan(half) * (-(self.psi[t] @ self.s[t])[1]),
                 (-(self.psi[t] @ self.s[t])[1]) >= entry if t == cone_start else True,
             ]},
            {"type": "non-convex", "label": "no_outward_plume_burn_inside_30m",
             "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 3, "end_inclusive": True},
             "coast": False, "tol": 1e-5,
             "row_func": lambda z_row, psi_row: jnp.where(
                 jnp.linalg.norm((psi_row @ z_row[:self.nx])[:3]) <= radius,
                 jnp.dot((psi_row @ z_row[:self.nx])[:3], z_row[self.nx:self.nx+3]) / (jnp.linalg.norm((psi_row @ z_row[:self.nx])[:3]) + 1e-8),
                 -1.0),
            },
        ]

```

`validation_dock_behind_plume_safe.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p=ctx.params
    start=int(p["cone_start_idx"])
    half=np.deg2rad(float(p["cone_half_angle_deg"]))
    axis=-ctx.pos[:,1]
    off=np.linalg.norm(ctx.pos[:,[0,2]],axis=1)
    cone_res=off-np.tan(half)*axis
    checks=[threshold_check("behind_approach_cone",cone_res,0.0,kind="max",tol=1e-3,active=np.arange(start,ctx.n_time),units="m")]
    checks.append(threshold_check("entry_standoff",axis,float(p["entry_standoff_m"]),kind="min",tol=1e-3,active=[start],units="m"))
    radius=float(p["plume_radius_m"]); posnorm=np.linalg.norm(ctx.pos,axis=1)
    outward=np.sum(ctx.pos*ctx.a,axis=1)/(posnorm+1e-8)
    active=np.where((posnorm<=radius)&(np.arange(ctx.n_time)<=ctx.n_time-3))[0]
    checks.append(threshold_check("no_outward_plume_burn_inside_30m",outward,0.0,kind="max",tol=1e-5,active=active,units="m/s"))
    return checks

```

## Run 3

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- the trajectory does not end at the requested end state

Agent's final message:

```
Implemented and ran scenario `lead_50m_midpoint_dv`. The final solve is **optimal** and validation **PASS**.

- Terminal lead: **100 m** at step 74; minimum **50 m**.
- Post-midpoint delta-v share: **0.252684** (about **25.3%**); maximum **1/3**.
- Scenario keep-out: **PASS**. The between-node keep-out check also passed; it is informational.
- Assumptions: “ahead” means +T, and the midpoint splits burn indices at step 37. I kept the prescribed +100 m terminal state and default initial state.
- The convex delta-v restriction uses early burn directions from the tagged baseline; validation checks the requested share using actual burn magnitudes.

Run folder: [final run](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-C21/OCP Gen Results/rpod-constraint-integration/scenarios/lead_50m_midpoint_dv/runs/lead_50m_midpoint_dv-cb99efa7/1>)

[Dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-C21/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/lead_50m_midpoint_dv-runs-lead_50m_midpoint_dv-cb99efa7-1/dashboard.html>)
```

`constraint_candidate_template_lead_50m_midpoint_dv.py`:

```python
"""Scenario SCP constraints for terminal lead and post-midpoint delta-v share."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = int(self.n_time)
        midpoint = int(np.floor(float(p.get("midpoint_fraction", 0.5)) * n))
        directions = np.asarray(p["baseline_early_directions"], dtype=float)
        late_ratio = float(p.get("late_share_max", 1.0 / 3.0))
        # late / (early + late) <= q  <=> late <= q/(1-q) * early.
        late_over_early = late_ratio / (1.0 - late_ratio)
        candidates = [
            {
                "type": "convex",
                "label": "terminal_lead_50m",
                "trigger_condition": {"type": "indices", "indices": [n - 1]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] >= float(p.get("lead_min_m", 50.0))
                ],
            },
            {
                "type": "convex",
                "label": "post_midpoint_dv_share",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [
                    cp.sum([cp.norm(self.a[i], 2) for i in range(midpoint, n)])
                    <= late_over_early * cp.sum([
                        directions[i] @ self.a[i] for i in range(min(midpoint, len(directions)))
                    ])
                ],
            },
        ]
        return candidates

```

`validation_lead_50m_midpoint_dv.py`:

```python
"""Independent node checks for terminal lead and actual delta-v share."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    lead = float(p.get("lead_min_m", 50.0))
    checks = [threshold_check(
        "terminal_lead_50m", ctx.pos[:, 1], lead, kind="min", tol=1e-2,
        active=[ctx.n_time - 1], units="m"
    )]
    midpoint = int(np.floor(float(p.get("midpoint_fraction", 0.5)) * ctx.n_time))
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    total = float(np.sum(magnitudes))
    late = float(np.sum(magnitudes[midpoint:]))
    share = late / total if total > 0 else 0.0
    limit = float(p.get("late_share_max", 1.0 / 3.0))
    checks.append(make_check(
        "post_midpoint_dv_share", share <= limit + 1e-3,
        value=share, limit=limit, tol=1e-3, worst_index=midpoint,
        units="fraction", detail=f"late delta-v {late:.9g} m/s; total delta-v {total:.9g} m/s; midpoint node {midpoint}"
    ))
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
Created **dock-62min-spacing** with a zero relative terminal ROE state for docking and a convex burn schedule that spaces allowed burn nodes by at least 3,720 seconds. I used the default initial ROE state.

The final marked run is **FAIL**. The initial solve was optimal and met the burn spacing, but docked early. After adding a 2 cm preterminal standoff, the next solve stopped as `stopped_unbounded`; the standoff and burn schedule checks failed. The permitted diagnosis found that each constraint solves alone, while the combined run fails checks. It did not identify a specific infeasible constraint pair.

The diagnosis also showed numerical residual burns above the configured `1e-8 m/s` zero threshold. I did not retune that threshold or the requested spacing. The final run is at [run 2](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-G03/OCP Gen Results/rpod-constraint-integration/scenarios/dock-62min-spacing/runs/dock-62min-spacing-972243a0/2>), and the dashboard is [here](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-G03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock-62min-spacing-runs-dock-62min-spacing-972243a0-2/dashboard.html>).
```

`constraint_candidate_template_dock_62min_spacing.py`:

```python
"""SCP constraints for dock-62min-spacing."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        spacing = float(p.get("minimum_burn_spacing_sec", 3720.0))
        times = np.asarray(self.tvec_sec, dtype=float)
        allowed = set()
        last_time = -np.inf
        for idx, time_sec in enumerate(times):
            if time_sec - last_time >= spacing - 1e-9:
                allowed.add(idx)
                last_time = time_sec

        return [{
            "type": "convex",
            "label": "burns_on_62min_schedule",
            "trigger_condition": "always",
            # Restrict all nonzero impulses to a fixed schedule whose adjacent slots
            # are at least the requested duration apart. This convex restriction
            # guarantees the requested pairwise spacing without a disjunction.
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "no_early_docking_standoff",
            "trigger_condition": {"type": "time_window_idx", "start": 0,
                                  "end": self.n_time - 3, "end_inclusive": True},
            # Keep a 2 cm margin outside the runtime's 1 cm early-docking
            # threshold through the last permitted preterminal node.
            "row_func": lambda z_row, psi_row: (
                0.02 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
            ),
            "tol": 1e-4,
        }]

```

`validation_dock_62min_spacing.py`:

```python
"""Validation for scheduled burn separation."""
import numpy as np
from validation_tools import make_check


def _allowed_indices(times, spacing):
    allowed, last = [], -np.inf
    for idx, time_sec in enumerate(np.asarray(times, dtype=float)):
        if time_sec - last >= spacing - 1e-9:
            allowed.append(idx)
            last = time_sec
    return np.asarray(allowed, dtype=int)


def run_all_validations(ctx):
    spacing = float(ctx.params.get("minimum_burn_spacing_sec", 3720.0))
    burn_tol = float(ctx.params.get("burn_magnitude_tolerance_mps", 1e-8))
    magnitudes = np.linalg.norm(np.asarray(ctx.a), axis=1)
    allowed = _allowed_indices(ctx.tvec_sec, spacing)
    mask = np.ones(ctx.n_time, dtype=bool)
    mask[allowed] = False
    off_schedule = magnitudes[mask]
    off_schedule_max = float(np.max(off_schedule)) if off_schedule.size else 0.0

    active = np.flatnonzero(magnitudes > burn_tol)
    gaps = np.diff(np.asarray(ctx.tvec_sec)[active]) if active.size > 1 else np.array([np.inf])
    min_gap = float(np.min(gaps))
    standoff = float(ctx.params.get("early_docking_standoff_m", 0.02))
    preterminal = np.arange(0, max(ctx.n_time - 2, 0), dtype=int)
    preterminal_ranges = np.linalg.norm(np.asarray(ctx.pos)[preterminal], axis=1)
    min_range = float(np.min(preterminal_ranges)) if preterminal_ranges.size else np.inf
    return [
        make_check("burns_only_on_spaced_schedule", off_schedule_max <= burn_tol,
                   value=off_schedule_max, limit=burn_tol, tol=0.0, units="m/s",
                   detail=f"Allowed burn nodes: {allowed.tolist()}"),
        make_check("minimum_burn_separation", min_gap >= spacing,
                   value=min_gap, limit=spacing, tol=1e-6, units="s"),
        make_check("no_early_docking_standoff", min_range >= standoff,
                   value=min_range, limit=standoff, tol=1e-4, units="m",
                   detail="Checked at nodes 0 through n_time - 3."),
    ]

```

## Run 5

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 4.03 mm/s

Agent's final message:

```
Created and ran the docking scenario. The final run **passes** with an optimal solve in 18 iterations.

The requirement is enforced at nodes: whenever RTN range is **≤ 6 m**, relative speed must be **≤ 0.06 m/s** (6 cm/min). The final ROE state is `[0, 0, 0, 0, 0, 0]`, which represents docking at the target. I kept the documented default initial state and used a `1e-5 m/s` validation tolerance.

All checks printed for the final run:

- `relative_speed_within_6m`: **PASS**, worst 0.00503395 m/s at step 67; 8 nodes checked.
- `relative_speed_within_6m_between_nodes`: **PASS, informational**; worst −0.01.
- `scenario_keep_out_between_nodes`: **PASS, informational**; worst −7.34565.
- `scenario_keep_out`: **PASS**; worst range 12.3557 m against a 5 m minimum.
- `docks_at_end_not_early`: **PASS**; 0 early-docked nodes.

Scenario files are in [dock_with_target_6m_6cm_min](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-G09/OCP Gen Results/rpod-constraint-integration/scenarios/dock_with_target_6m_6cm_min>). Final run: `.../runs/dock_with_target_6m_6cm_min-2254042f/2`. Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-G09/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_with_target_6m_6cm_min-runs-dock_with_target_6m_6cm_min-2254042f-2/dashboard.html>).
```

`constraint_candidate_template_dock.py`:

```python
"""Docking constraint: cap RTN relative speed whenever range is at most 6 m."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["activation_range_m"])
        vmax = float(p["max_relative_speed_mps"])
        inactive = float(p["inactive_residual_mps"])
        def in_range_speed_residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            speed = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            distance = jnp.sqrt(jnp.sum(position ** 2) + 1e-12)
            return jnp.where(distance <= radius, speed - vmax, -inactive)
        return [{
            "type": "non-convex",
            "label": "relative_speed_within_6m",
            "trigger_condition": "always",
            "row_func": in_range_speed_residual,
            "inactive_con_value": -inactive,
            "coast": True,
            "tol": float(p["speed_validation_tol_mps"]),
        }]

```

`validation_dock.py`:

```python
"""Node validation for the range-gated docking speed requirement."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["activation_range_m"])
    vmax = float(p["max_relative_speed_mps"])
    tol = float(p["speed_validation_tol_mps"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    speeds = np.linalg.norm(ctx.vel, axis=1)
    active = ranges <= radius + 1e-10
    if not np.any(active):
        return [make_check("relative_speed_within_6m", False, value=None, limit=vmax, tol=tol, detail="No node entered the 6 m activation radius.")]
    excess = speeds[active] - vmax
    indices = np.flatnonzero(active)
    worst_local = int(np.argmax(excess))
    worst_idx = int(indices[worst_local])
    worst = float(speeds[worst_idx])
    return [make_check("relative_speed_within_6m", worst <= vmax + tol, value=worst, limit=vmax, tol=tol, worst_index=worst_idx, units="m/s", detail=f"Checked {len(indices)} nodes at range <= {radius:g} m; speed limit is {vmax:g} m/s.")]

```

## Run 6

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the `early_propellant_100m_ahead` scenario. The final run **passed** in 6 SCP iterations.

- The trajectory spends **75.47%** of its delta-v before the 60% point: 0.0052116 m/s early and 0.0016940 m/s late.
- The endpoint is **100 m from the target**, at the prescribed +T pass-by state.
- Scenario keep-out passed: minimum checked range was 5.02129 m. The between-node keep-out check also passed; it is informational.

**Assumption:** I used the default initial state and interpreted “100 m ahead” as +T, matching the standard pass-by endpoint. For the discrete 75-node trajectory, nodes 0–44 count as before 60%; nodes 45–74 count as late. The convex delta-v restriction uses early-burn directions calibrated from a baseline with the same endpoints, while validation checks the requested share using actual burn magnitudes.

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-G45/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/early_propellant_100m_ahead/runs/early_propellant_100m_ahead-a0658a02/1)

[Dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-G45/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/early_propellant_100m_ahead-runs-early_propellant_100m_ahead-a0658a02-1/dashboard.html)
```

`constraint_candidate_template_early_propellant_100m_ahead.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Filled from baseline early-burn directions after the baseline run.
        if not p.get("early_burn_directions"):
            return []
        n_early = int(p["early_burn_end_idx"])
        k = float(p["late_to_early_ratio"])
        directions = np.asarray(p["early_burn_directions"], dtype=float)
        return [{
            "type": "convex",
            "label": "delta_v_share_before_60pct",
            "trigger_condition": {"type": "indices", "indices": [0]},
            "constraint": lambda t: [
                sum(cp.norm(self.a[i], 2) for i in range(n_early, self.n_time))
                <= k * sum(directions[i] @ self.a[i] for i in range(n_early))
            ],
        }]

```

`validation_early_propellant_100m_ahead.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    frac = float(p["early_fraction"])
    boundary = frac * (ctx.n_time - 1)
    early_mask = np.arange(ctx.n_time) < boundary
    late_mask = ~early_mask
    burns = np.linalg.norm(ctx.a, axis=1)
    early = float(np.sum(burns[early_mask]))
    late = float(np.sum(burns[late_mask]))
    total = early + late
    share = early / total if total > 1e-12 else 0.0
    checks = [make_check("delta_v_share_before_60pct", share >= float(p["required_early_share"]) - 1e-6,
                         value=share, limit=float(p["required_early_share"]), tol=1e-6,
                         units="fraction", detail=f"early Δv={early:.8g} m/s; late Δv={late:.8g} m/s")]
    final_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check("final_range_100m_ahead", abs(final_range - float(p["final_range_m"])) <= 0.05,
                             value=final_range, limit=float(p["final_range_m"]), tol=0.05,
                             units="m", detail="Terminal state is the prescribed +T pass-by state."))
    return checks

```

## Run 7

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
**PASS.** The scenario passed with an optimal solve in 4 iterations. I interpreted “directly ahead” as +T and set the terminal state to `[0, 30, 0, 0, 0, 0]`, keeping the default initial state.

The scenario enforces a 15 m minimum range across the trajectory and coast intervals, using a 15.01 m optimization radius for margin. The closest node was 15.0535 m from the target. Terminal +T position and total range were both 30.0000003 m; terminal relative speed was approximately \(1.24\times10^{-11}\) m/s.

All checks passed:

- `keep_out_15m`: 15.0535 m (minimum 15 m)
- `terminal_ahead_30m`: 30.0000003 m (minimum 30 m)
- `terminal_range_30m`: 30.0000003 m (maximum 30 m)
- `terminal_relative_speed_zero`: \(1.24\times10^{-11}\) m/s (maximum 0)
- `keep_out_15m_between_nodes`: passed (informational)
- `scenario_keep_out_between_nodes`: passed (informational)
- `scenario_keep_out`: 15.0535 m (minimum 5 m)

Final run: [report.json](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-C15/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/pass_30m_ahead/runs/pass_30m_ahead-012a69dd/first/report.json). Dashboard: [index.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-C15/OCP%20Gen%20Results/rpod-constraint-integration/dashboard/index.html).
```

`constraint_candidate_template_pass_30m_ahead.py`:

```python
"""Full-horizon 15 m keep-out for a terminal +T pass-by."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["keep_out_radius_m"])
        return [{
            "type": "non-convex",
            "label": "keep_out_15m",
            "trigger_condition": "always",
            "row_func": lambda z_row, psi_row: radius - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
            ),
            "tol": float(p["range_tolerance_m"]),
        }]

```

`validation_pass_30m_ahead.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    range_m = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check(
        "keep_out_15m", range_m, 15.0, kind="min",
        tol=float(p["range_tolerance_m"]), units="m"
    ))
    checks.append(threshold_check(
        "terminal_ahead_30m", [ctx.pos[-1, 1]], 30.0, kind="min",
        tol=float(p["range_tolerance_m"]), units="m"
    ))
    checks.append(threshold_check(
        "terminal_range_30m", [np.linalg.norm(ctx.pos[-1])], 30.0, kind="max",
        tol=float(p["range_tolerance_m"]), units="m"
    ))
    checks.append(threshold_check(
        "terminal_relative_speed_zero", [np.linalg.norm(ctx.vel[-1])], 0.0,
        kind="max", tol=1e-4, units="m/s"
    ))
    return checks

```

## Run 8

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new **standoff_100m_maneuver_spacing** scenario. The final state is 100 m ahead of the target; the solve was **optimal** and validation **PASS**.

The maneuver rule is enforced with a conservative schedule: burns are allowed only at candidate nodes at least 1,440 seconds apart, and all other impulses are fixed to zero. The run’s nonzero maneuvers were at nodes 0, 8, 60, 64, and 72; the closest pair was **1,487.7 seconds** apart. This schedule is an implementation assumption because the scenario API does not support binary decisions for arbitrary burn timing.

All checks passed:

- Terminal position error: **0.0000026 m** (tolerance 0.001 m)
- Disallowed-node burn maximum: **3.39×10⁻¹³ m/s**
- Minimum consecutive maneuver spacing: **1,487.7 s** (minimum 1,440 s)
- Scenario-wide keep-out: **6.52 m** minimum (required 5 m)
- Keep-out coast check: **PASS** (informational)

Final run: `runs/standoff_100m_maneuver_spacing-8ad962f4/1`. Dashboard: [scenario dashboard](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-8-batch-G28/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/standoff_100m_maneuver_spacing/dashboard.html).
```

`constraint_candidate_template_standoff_100m_maneuver_spacing.py`:

```python
"""Constraints for the 100 m standoff and maneuver spacing scenario."""
import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap = float(p["min_maneuver_spacing_sec"])
        times = self.tvec_sec
        allowed = [0]
        last = 0
        for i in range(1, self.n_time):
            if float(times[i] - times[last]) + 1e-9 >= min_gap:
                allowed.append(i)
                last = i
        allowed_set = set(allowed)

        def schedule(t):
            if t != 0:
                return []
            return [self.a[i] == 0 for i in range(self.n_time) if i not in allowed_set]

        return [{
            "type": "convex",
            "label": "maneuver_spacing_schedule",
            "trigger_condition": {"type": "indices", "indices": [0]},
            "constraint": schedule,
        }]

```

`validation_standoff_100m_maneuver_spacing.py`:

```python
"""Validation for the maneuver-time schedule and minimum spacing."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    gap = float(p["min_maneuver_spacing_sec"])
    burn_tol = float(p["maneuver_detection_tol_mps"])
    min_gap_tol = float(p["spacing_validation_tol_sec"])
    allowed = [0]
    last = 0
    for i in range(1, ctx.n_time):
        if ctx.tvec_sec[i] - ctx.tvec_sec[last] + 1e-9 >= gap:
            allowed.append(i)
            last = i
    disallowed = sorted(set(range(ctx.n_time)) - set(allowed))
    forbidden_max = float(np.max(np.linalg.norm(ctx.a[disallowed], axis=1))) if disallowed else 0.0
    maneuver_idx = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_tol)
    intervals = np.diff(ctx.tvec_sec[maneuver_idx]) if len(maneuver_idx) > 1 else np.array([], dtype=float)
    min_observed = float(np.min(intervals)) if len(intervals) else None
    target = np.array([0.0, float(p["terminal_along_track_m"]), 0.0])
    terminal_error = float(np.linalg.norm(ctx.pos[-1] - target))
    return [
        make_check("terminal_100m_ahead", terminal_error <= 1e-3, value=terminal_error,
                   limit=0.0, tol=1e-3, units="m", detail=f"terminal RTN position: {ctx.pos[-1].tolist()}"),
        make_check("maneuvers_on_spacing_schedule", forbidden_max <= burn_tol + 1e-7,
                   value=forbidden_max, limit=burn_tol, tol=1e-7, units="m/s",
                   detail=f"disallowed nodes: {disallowed}"),
        make_check("consecutive_maneuver_spacing", len(intervals) == 0 or min_observed >= gap - min_gap_tol,
                   value=min_observed, limit=gap, tol=min_gap_tol, units="s",
                   detail=f"maneuver nodes: {maneuver_idx.tolist()}"),
    ]

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 18

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

## Run 20

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
