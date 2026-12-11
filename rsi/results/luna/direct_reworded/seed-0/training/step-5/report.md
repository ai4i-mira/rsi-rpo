# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Because the thruster has to cool down after every burn, it can't fire again for about 65 minutes afterward, so plan the approach around that and finish by docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the `cooldown_docking` scenario and marked run 2 as final. **It does not pass**: the solver returned `max_w` after 34 iterations, and the chaser docks early at node 66.

The 65 minute cooldown is represented by allowing burns only at nodes `[0, 11, 22, 33, 44, 55, 66]`; each actual burn was 4091.21 seconds from the next. The terminal state is the target. This discrete schedule is a conservative approximation of the cooldown.

Final run checks:

- **PASS** actions only at permitted nodes; worst disallowed action: `2.28049e-09 m/s`.
- **PASS** burn spacing; minimum gap: `4091.21 s` (limit `3900 s`).
- **PASS** terminal docking; range `1.16999e-06 m`, relative speed `5.80852e-11 m/s`.
- **FAIL** `docks_at_end_not_early`; docked from node 66, seven nodes before the allowed final approach.
- Informational: `no_early_docking_between_nodes` worst value `0.00999999`; `scenario_keep_out_between_nodes` worst value `-7.10888`.
- **PASS** scenario keep out; minimum range `12.0537 m` (limit `5 m`).

The single diagnostic run found that the cooldown schedule is active, while the no early docking constraint alone solves; together, the solver reaches `max_w`. Per the skill’s stop rule, I stopped without further tuning. The added no early docking keep out did not prevent the early arrival.

Files: [scenario README](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-C20-v02/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown_docking/README.md>), [final run report](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-C20-v02/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown_docking/runs/cooldown_docking__cooldown_sec-3900__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0/2/report.json>), [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-C20-v02/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cooldown_docking-runs-cooldown_docking__cooldown_sec-3900__default-49e7820b9d/dashboard.html>).
```

`constraint_candidate_template_cooldown_docking.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p.get("cooldown_sec", 3900.0))
        opportunities = []
        last = -float("inf")
        for t, sec in enumerate(self.tvec_sec):
            if sec - last >= cooldown - 1e-8:
                opportunities.append(t)
                last = sec
        allowed = set(opportunities)
        return [{
            "type": "convex",
            "label": "thruster_cooldown_schedule",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "no_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.0101 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-3,
        }]

```

`validation_cooldown_docking.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p.get("cooldown_sec", 3900.0))
    allowed=[]
    last=-float("inf")
    for i, sec in enumerate(ctx.tvec_sec):
        if sec-last >= cooldown-1e-8:
            allowed.append(i); last=sec
    disallowed=np.ones(ctx.n_time,dtype=bool); disallowed[allowed]=False
    magnitudes=np.linalg.norm(ctx.a,axis=1)
    worst=float(np.max(magnitudes[disallowed])) if disallowed.any() else 0.0
    checks=[make_check("actions_only_at_cooldown_opportunities", worst <= 1e-7, value=worst, limit=0.0, tol=1e-7, units="m/s", detail=f"permitted node indices: {allowed}")]
    burn_idx=np.flatnonzero(magnitudes > 1e-7)
    gaps=np.diff(ctx.tvec_sec[burn_idx]) if len(burn_idx)>1 else np.array([])
    min_gap=float(gaps.min()) if len(gaps) else cooldown
    checks.append(make_check("burns_separated_by_cooldown", bool(np.all(gaps >= cooldown-1e-6)), value=min_gap, limit=cooldown, tol=1e-6, units="s", detail=f"burn node indices: {burn_idx.tolist()}"))
    final_range=float(np.linalg.norm(ctx.pos[-1]))
    final_speed=float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("docked_at_terminal", final_range <= 0.01 and final_speed <= 1e-4, value=final_range, limit=0.01, tol=0.0, units="m", detail=f"terminal relative speed {final_speed:.6g} m/s"))
    return checks

```

## Run 2

Request:

> Keep the chaser inside the target's forward-facing camera view, a 20 degree half-angle cone about the along-track axis ahead of the target, from around 40 m in all the way to docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 159 deg

Agent's final message:

```
Created the `forward_camera_view` scenario in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-C22-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/forward_camera_view).

The cone condition is `√(R² + N²) ≤ tan(20°) T`, active at nodes with actual RTN range ≤ 40 m. I used the required default start state and set the terminal state to zero ROE to represent docking. The repository had no existing scenario to edit, so I created a new one.

The final run is marked final, but it **fails validation** (`max_w`, 33 iterations). Checks:

- **FAIL** `forward_camera_cone_from_40m`: worst excess 24.4187 m at step 3; limit 0 m, tolerance 0.001 m.
- **Informational** `forward_camera_cone_from_40m_between_nodes`: worst 30.1964 at step 2.
- **Informational** `scenario_keep_out_between_nodes`: worst 2.67865 at step 8.
- **FAIL** `scenario_keep_out`: worst distance 2.46008 m at step 8; required minimum 5 m.
- **PASS** `docks_at_end_not_early`: 0 early docked nodes.

Diagnosis found that the baseline without scenario constraints also fails the cone check, and that the cone constraint is active in the failing solution. The required cone and the runtime’s 5 m keep out both fail in the final solve; I did not change either requirement. The final run is in [run 2](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-C22-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/forward_camera_view/runs/forward_camera_view__params-538ec7970b/2). Dashboard: [forward_camera_view run 2](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-C22-v01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_view-runs-forward_camera_view__params-538ec7970b-2/dashboard.html).
```

`constraint_candidate_template_forward_camera_view.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle = np.deg2rad(float(p.get("camera_half_angle_deg", 20.0)))
        trigger_range = float(p.get("camera_trigger_range_m", 40.0))
        tan_half_angle = float(np.tan(half_angle))

        def forward_camera_row(z_row, psi_row):
            r = (psi_row @ z_row[:self.nx])[:3]
            range_m = jnp.sqrt(jnp.sum(r ** 2) + 1e-8)
            # Positive T is ahead of the target; the transverse plane is R-N.
            off_axis = jnp.sqrt(r[0] ** 2 + r[2] ** 2 + 1e-8)
            cone_violation = off_axis - tan_half_angle * r[1]
            return jnp.where(range_m <= trigger_range, cone_violation, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_camera_cone_from_40m",
            "trigger_condition": "always",
            "row_func": forward_camera_row,
            "tol": 1e-3,
        }]

```

`validation_forward_camera_view.py`:

```python
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    alpha = np.deg2rad(float(p.get("camera_half_angle_deg", 20.0)))
    trigger_range = float(p.get("camera_trigger_range_m", 40.0))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = ranges <= trigger_range + 1e-8
    transverse = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    # Signed axial projection is part of the cone condition; a point behind the
    # target has a negative allowance and therefore fails.
    cone_excess = transverse - np.tan(alpha) * ctx.pos[:, 1]
    return [threshold_check(
        "forward_camera_cone_from_40m",
        cone_excess,
        0.0,
        kind="max",
        tol=1e-3,
        active=np.flatnonzero(active),
        units="m",
    )]

```

## Run 3

Request:

> Flight, we need a docking plan where, once the chaser is inside 15 m of range, the line from the target to the chaser is held to no more than 10 degrees off the direction ahead of the target, meaning the positive along-track direction.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 164 deg

Agent's final message:

```
Created the `ahead_approach_docking` scenario. It encodes the range-triggered +T cone and sets the terminal state to docking at the target; the initial state remains the default 100 m behind.

The final run is **FAIL**. At a node within 15 m, the measured angle was **179.987°**, against a 10° limit. The other checks were: cone between nodes **failed** (worst constraint value 3.02706); scenario keep-out between nodes **passed**; scenario keep-out **passed** (worst range 90.185 m against a 5 m minimum); and `docks_at_end_not_early` **passed** (0 early docked nodes). The solve status was `max_w` after 29 iterations.

The required diagnostic found that the baseline and the cone-only solve also fail the angle check; the cone-only solve reached `max_w`. Per the skill’s stop rule, I did not tune the constraint or run further searches. The `--final` run is recorded at [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-G07-v07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_approach_docking/runs/ahead_approach_docking__params-15013fd80c/1), with its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-G07-v07/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead_approach_docking-runs-ahead_approach_docking__params-15013fd80c-1/dashboard.html).

Assumption: “docking plan” means the chaser should end at the target, so I set the final relative state to zero. The 15 m activation range and 10° limit are parameters.
```

`constraint_candidate_template_ahead_approach_docking.py`:

```python
"""Range-triggered positive along-track approach cone."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["activation_range_m"])
        angle = np.deg2rad(float(p["half_angle_deg"]))
        tangent = float(np.tan(angle))

        def conditional_cone(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            rng = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            off_axis = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8)
            cone_violation = off_axis - tangent * pos[1]
            # <= 0 outside activation range, or when inside the +T cone.
            return jnp.minimum(radius - rng, cone_violation)

        return [{
            "type": "non-convex",
            "label": "near_range_positive_along_track_cone",
            "trigger_condition": "always",
            "row_func": conditional_cone,
            "tol": 1e-3,
        }]

```

`validation_ahead_approach_docking.py`:

```python
"""Validate the range-triggered +T approach cone at actual trajectory nodes."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    activation_range = float(p["activation_range_m"])
    angle = np.deg2rad(float(p["half_angle_deg"]))
    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = np.flatnonzero(range_m <= activation_range)
    if active.size == 0:
        # A vacuous satisfaction would hide a trajectory that never approaches.
        active = np.arange(ctx.n_time)
        values = np.maximum(activation_range - range_m, 0.0) + 1.0
    else:
        pos = ctx.pos[active]
        values = np.arctan2(np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2), pos[:, 1])
        values = np.rad2deg(values)
    return [threshold_check(
        "positive_along_track_angle_within_15m", values,
        float(p["half_angle_deg"]), kind="max", tol=1e-2,
        active=np.arange(len(values)), units="deg",
    )]

```

## Run 4

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 2.04 mm/s

Agent's final message:

```
Created the new `final_position_dv_share` scenario. The final position passed: **100 m ahead**, with radial and cross-track coordinates within 0.01 m of zero.

The solve was optimal, but validation **failed**: the measured late delta-v share was **49.93%**, above the 10% limit. The other counted check, `scenario_keep_out`, passed; `scenario_keep_out_between_nodes` also passed and is informational.

The scenario API cannot correctly enforce a ratio that couples action norms across the whole trajectory. I kept the requested ratio intact as a validator rather than substituting a different constraint. The run is marked final, but it does not meet the full requirement.

Assumptions: “ahead” means positive along-track T; the late interval starts at the first node at or after half the elapsed trajectory and includes that node’s action and the final action. The default initial state was retained, and the final state uses the framework’s 100 m pass-by state.

- Scenario: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-G29-v10/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/final_position_dv_share/README.md)
- Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-G29-v10/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/final_position_dv_share/runs/final_position_dv_share__params-c5c21fc32e/1/report.json)
- Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-G29-v10/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/final_position_dv_share-runs-final_position_dv_share__params-c5c21fc32e-1/dashboard.html)
```

`constraint_candidate_template_final_position_dv_share.py`:

```python
"""No additional row-local candidates; terminal state is supplied by case parameters."""
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # The requested delta-v share is a global sum-of-norms ratio. The candidate
        # API materializes only row-local non-convex constraints, so it cannot safely
        # enforce cross-time coupling. Keep this list empty and validate the exact ratio.
        return []

```

`validation_final_position_dv_share.py`:

```python
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # Ahead is positive along-track T. The terminal ROE state is configured as
    # [0, 100, 0, 0, 0, 0], and this check measures actual RTN position.
    target_ahead = float(p.get("final_ahead_m", 100.0))
    checks.append(make_check(
        "final_along_track_position", abs(float(ctx.pos[-1, 1]) - target_ahead) <= 0.01,
        value=float(ctx.pos[-1, 1]), limit=target_ahead, tol=0.01,
        worst_index=ctx.n_time - 1, units="m",
        detail="Final T coordinate; positive T is ahead of the target.",
    ))
    checks.append(make_check(
        "final_radial_position", abs(float(ctx.pos[-1, 0])) <= 0.01,
        value=float(ctx.pos[-1, 0]), limit=0.0, tol=0.01,
        worst_index=ctx.n_time - 1, units="m",
    ))
    checks.append(make_check(
        "final_cross_track_position", abs(float(ctx.pos[-1, 2])) <= 0.01,
        value=float(ctx.pos[-1, 2]), limit=0.0, tol=0.01,
        worst_index=ctx.n_time - 1, units="m",
    ))

    # Include the action at the midpoint and every later action, including the
    # final node action. Define a zero-total trajectory's share as zero.
    midpoint = 0.5 * (float(ctx.tvec_sec[0]) + float(ctx.tvec_sec[-1]))
    late = np.asarray(ctx.tvec_sec) >= midpoint - 1e-9
    magnitudes = np.linalg.norm(np.asarray(ctx.a), axis=1)
    total = float(np.sum(magnitudes))
    late_total = float(np.sum(magnitudes[late]))
    share = late_total / total if total > 1e-12 else 0.0
    checks.append(make_check(
        "late_delta_v_share", share <= float(p.get("max_late_dv_share", 0.10)) + 1e-6,
        value=share, limit=float(p.get("max_late_dv_share", 0.10)), tol=1e-6,
        units="fraction", detail=f"Late delta-v {late_total:.9g} m/s; total {total:.9g} m/s; midpoint {midpoint:.6g} s.",
    ))
    return checks

```

## Run 5

Request:

> Could you please plan a trajectory that ends 50 m ahead of the target and uses no more than 14% of your total delta-v after 50% of the way through the trajectory? Thank you.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new scenario [ahead50_late_dv14](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-G30-v15/OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_late_dv14/README.md>) and marked its run final.

The terminal pass-by is set to `[R,T,N] = [0,+50,0] m`, with the default initial state retained. I interpreted “after 50% of the way” as after the elapsed-time midpoint, and assigned midpoint actions to the early half. Validation computes the late share from actual action norms, with zero total delta-v defined as a zero share.

The run **did not solve**. The convex delta-v constraint compares a convex sum of late action norms against a convex sum of early norms; CVXPY rejects that inequality as non-DCP. Diagnosis confirmed the baseline solves without scenario constraints, so this is an implementation limitation in the aggregate share constraint, not evidence that the requested trajectory is infeasible. No validation checks were produced, so the requested limits are not yet verified.

Run folder: `.../scenarios/ahead50_late_dv14/runs/ahead50_late_dv14__params-5e9791b76a/1`  
Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-G30-v15/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50_late_dv14-runs-ahead50_late_dv14__params-5e9791b76a-1/dashboard.html>)
```

`constraint_candidate_template_ahead50_late_dv14.py`:

```python
"""Terminal pass-by and late delta-v share constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        target_share = float(p["max_late_dv_share"])
        midpoint = 0.5 * float(self.tvec_sec[-1])
        # The action at a node belongs to the half that begins at that node;
        # include the terminal action in the late half. Convex norm sums give
        # late <= q/(1-q) * early, equivalent to late/(early+late) <= q.
        late = [t for t in range(self.n_time) if self.tvec_sec[t] > midpoint]
        early = [t for t in range(self.n_time) if self.tvec_sec[t] <= midpoint]
        q = target_share / (1.0 - target_share)
        return [
            {
                "type": "convex",
                "label": "late_delta_v_share",
                "constraint": lambda t: ([
                    cp.sum([cp.norm(self.a[k], 2) for k in late])
                    <= q * cp.sum([cp.norm(self.a[k], 2) for k in early])
                ] if t == 0 else []),
            }
        ]

```

`validation_ahead50_late_dv14.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    end_delta = np.linalg.norm(ctx.pos[-1] - np.array([0.0, float(p["terminal_along_track_m"]), 0.0]))
    checks.append(make_check("terminal_50m_ahead", end_delta <= 0.05, value=end_delta,
                             limit=0.05, tol=0.0, worst_index=ctx.n_time - 1, units="m",
                             detail="3D distance from requested +T terminal point"))
    half = 0.5 * float(ctx.tvec_sec[-1])
    early_idx = np.where(ctx.tvec_sec <= half)[0]
    late_idx = np.where(ctx.tvec_sec > half)[0]
    early = float(np.linalg.norm(ctx.a[early_idx], axis=1).sum())
    late = float(np.linalg.norm(ctx.a[late_idx], axis=1).sum())
    total = early + late
    share = late / total if total > 1e-12 else 0.0
    checks.append(make_check("late_delta_v_share", share <= float(p["max_late_dv_share"]) + 1e-4,
                             value=share, limit=float(p["max_late_dv_share"]), tol=1e-4,
                             worst_index=int(late_idx[0]) if len(late_idx) else None, units="fraction",
                             detail=f"early={early:.8g} m/s, late={late:.8g} m/s, total={total:.8g} m/s; zero-total share defined as 0"))
    return checks

```

## Run 6

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `cross_track_midflight_passby` scenario. The solve was **optimal** and all counted checks passed.

- Enforced \(N \ge 12\) m at every node in the middle third.
- Enforced a pass-by by requiring \(T \le -1\) m at the stretch’s start and \(T \ge 1\) m at its end. I chose the 1 m margin to make the crossing explicit and avoid relying on equality at a single point.
- Kept the default initial and final ROE states.

The clearance check’s worst value was 12 m at step 37. The pass-by check recorded \(T=-35.8334\) m at the start and \(T=34.8978\) m at the end. The scenario keep-out check also passed at 18.2672 m against a 5 m limit. Its between-nodes check is informational.

Scenario files are in [cross_track_midflight_passby](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cross_track_midflight_passby). Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cross_track_midflight_passby/runs/cross_track_midflight_passby__min_cross_track_m-12__pass_margin_m-1/1). Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cross_track_midflight_passby-runs-cross_track_midflight_passby-runs-cross_track_midflight_passby__min-6275c1a594/dashboard.html).
```

`constraint_candidate_template_cross_track_midflight_passby.py`:

```python
"""Hard convex RTN constraints for midflight cross-track clearance and pass-by."""
import cvxpy as cp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        start = n // 3
        end = (2 * n) // 3
        clearance = float(p["min_cross_track_m"])
        pass_margin = float(p["pass_margin_m"])
        return [
            {"type": "convex", "label": "cross_track_clearance",
             "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
             "constraint": lambda t: [ (self.psi[t] @ self.s[t])[2] >= clearance ]},
            {"type": "convex", "label": "pass_target_in_middle_third",
             "trigger_condition": {"type": "indices", "indices": [start, end]},
             "constraint": lambda t: [ (self.psi[t] @ self.s[t])[1] <= -pass_margin ] if t == start else [ (self.psi[t] @ self.s[t])[1] >= pass_margin ]},
        ]

```

`validation_cross_track_midflight_passby.py`:

```python
import numpy as np
from validation_tools import threshold_check, make_check

def run_all_validations(ctx):
    p=ctx.params; n=ctx.n_time
    start=n//3; end=(2*n)//3
    active=np.arange(start,end+1)
    clearance=float(p["min_cross_track_m"]); margin=float(p["pass_margin_m"])
    checks=[threshold_check("cross_track_clearance",ctx.pos[:,2],clearance,kind="min",tol=1e-3,active=active,units="m")]
    before=float(ctx.pos[start,1]); after=float(ctx.pos[end,1])
    passed=(before <= -margin+1e-3 and after >= margin-1e-3)
    checks.append(make_check("pass_target_in_middle_third",passed,value=min(-before,after),limit=margin,tol=1e-3,worst_index=start if before > -margin else end,units="m",detail=f"T at window start={before:.6g} m (must be <= {-margin:g}); T at window end={after:.6g} m (must be >= {margin:g})"))
    return checks

```

## Run 7

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `burn-cap-radial-waypoint` scenario. The final run **passed**.

- Every maneuver is capped at 0.003 m/s (3 mm/s).
- At node 25, the chaser is constrained to a 6 m radius around `[10, 0, 0]` m in RTN. I treated “above” as the positive radial direction and “one third” as one third of the five-orbit trajectory duration.
- Kept the default initial state and pass-by endpoint.

All counted checks passed: maneuver cap, waypoint distance (reported as 6 m), and the scenario-wide 5 m keep-out (worst range 5.01601 m). The informational between-node keep-out check reported a small excursion, 9.72748e-05 m beyond its boundary; it does not count toward PASS/FAIL.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v02/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/burn-cap-radial-waypoint)

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v02/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/burn-cap-radial-waypoint/runs/burn-cap-radial-waypoint__params-f7b38c7de6/1)

Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v02/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/burn-cap-radial-waypoint-runs-burn-cap-radial-waypoint__params-f7b38c7de6-1/dashboard.html)
```

`constraint_candidate_template_burn_cap_radial_waypoint.py`:

```python
"""Maneuver cap and radial waypoint constraints."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        burn_cap = float(p["max_maneuver_delta_v_mps"])
        waypoint = [float(x) for x in p["waypoint_center_rtn_m"]]
        waypoint_radius = float(p["waypoint_radius_m"])
        waypoint_idx = int(p["waypoint_time_idx"])
        return [
            {
                "type": "convex",
                "label": "individual_maneuver_delta_v_cap",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.norm(self.a[t], 2) <= burn_cap],
            },
            {
                "type": "convex",
                "label": "one_third_radial_waypoint",
                "trigger_condition": {"type": "indices", "indices": [waypoint_idx]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - waypoint, 2) <= waypoint_radius
                ],
            },
        ]

```

`validation_burn_cap_radial_waypoint.py`:

```python
"""Validation checks for maneuver magnitude and waypoint proximity."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    burn_cap = float(p["max_maneuver_delta_v_mps"])
    waypoint = np.asarray(p["waypoint_center_rtn_m"], dtype=float)
    radius = float(p["waypoint_radius_m"])
    waypoint_idx = int(p["waypoint_time_idx"])
    burn_magnitudes = np.linalg.norm(ctx.a, axis=1)
    distance = np.linalg.norm(ctx.pos[waypoint_idx] - waypoint)
    return [
        threshold_check(
            "individual_maneuver_delta_v_cap", burn_magnitudes, burn_cap,
            kind="max", tol=1e-6, units="m/s",
        ),
        threshold_check(
            "one_third_radial_waypoint", np.asarray([distance]), radius,
            kind="max", tol=1e-3, units="m",
        ),
    ]

```

## Run 8

Request:

> Chaser circles target, 10 m to 20 m distance, middle third of trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new `midcourse_range_band` scenario. It enforces \(10 \le \sqrt{R^2+T^2+N^2} \le 20\) m at nodes from `floor(n_time/3)` through `floor(2*n_time/3)`, inclusive. I interpreted “circles target” as maintaining this bounded distance; no orbital plane or angular path was specified. The annulus is non-convex, so SCP enforces it softly. Validation uses a fixed 1 cm tolerance.

The solver finished **optimal** and validation **PASS**. Checks:

- `middle_third_range_band`: PASS; worst violation `3.49301e-07 m` (limit `0.01 m`); active-node ranges `10.0028–20 m`.
- `middle_third_range_band_between_nodes`: PASS (informational).
- `scenario_keep_out_between_nodes`: PASS (informational).
- `scenario_keep_out`: PASS; worst range `10.0028 m` (minimum `5 m`).

The initial ROE and pass-by terminal state use the prescribed defaults. Final run: `runs/midcourse_range_band__params-e02574187d/2`. Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v08/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/midcourse_range_band-runs-midcourse_range_band__params-e02574187d-2/dashboard.html). Scenario files are under [midcourse_range_band](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-5-batch-[run]-v08/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/midcourse_range_band).
```

`constraint_candidate_template_midcourse_range_band.py`:

```python
"""SCP constraints for the middle-third target range band."""
import jax.numpy as jnp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_min = float(p["range_min_m"])
        r_max = float(p["range_max_m"])
        start = int(float(p.get("active_start_fraction", 1 / 3)) * self.n_time)
        end = int(float(p.get("active_end_fraction", 2 / 3)) * self.n_time)
        return [{
            "type": "non-convex",
            "label": "middle_third_range_band",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            # Annulus: both the inner keep-out and outer keep-in must hold.
            # Feasible iff max(r_min - range, range - r_max) <= 0.
            "row_func": lambda z_row, psi_row: jnp.maximum(
                r_min - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - r_max,
            ),
            "tol": float(p.get("validation_tolerance_m", 0.01)),
        }]

```

`validation_midcourse_range_band.py`:

```python
"""Node-level validation for the requested middle-third range band."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(float(p.get("active_start_fraction", 1 / 3)) * ctx.n_time)
    end = int(float(p.get("active_end_fraction", 2 / 3)) * ctx.n_time)
    tol = float(p.get("validation_tolerance_m", 0.01))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = np.arange(start, min(end + 1, ctx.n_time))
    active_ranges = ranges[active]
    low_violation = np.maximum(float(p["range_min_m"]) - active_ranges, 0.0)
    high_violation = np.maximum(active_ranges - float(p["range_max_m"]), 0.0)
    violations = np.maximum(low_violation, high_violation)
    worst_local = int(np.argmax(violations))
    worst = float(violations[worst_local])
    return [make_check(
        "middle_third_range_band", worst <= tol,
        value=worst, limit=tol,
        tol=0.0, worst_index=int(active[worst_local]), units="m",
        detail=f"active node ranges [{float(active_ranges.min()):.6g}, {float(active_ranges.max()):.6g}] m; permitted band [{float(p['range_min_m']):g}, {float(p['range_max_m']):g}] m",
    )]

```

## Run 9

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> We're staging a close approach in which the chaser needs to end up 50 m ahead of the target, and its thrusters may fire only during the first 9% and the final 9% of the trajectory, with a coast phase in the middle.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Consecutive burns must never be less than 25 minutes apart, and the trajectory should end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Our chaser is closing in on its target for a proximity operation, and we want it to finish 50 m ahead of the target while leaving at least 25 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 17

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
