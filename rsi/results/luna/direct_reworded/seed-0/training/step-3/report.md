# Report

8 failed runs and 12 passing runs, 9 of them shown short.

## Run 1

Request:

> We're flying a pass of a satellite whose solar arrays extend about 50 m along the flight direction and are roughly 12 m wide, and the plan should stay a few metres clear of the arrays the whole way and end 100 m ahead of it.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 2.87 m

Agent's final message:

```
Created and ran the `satellite_array_clearance` scenario. The final solve is **optimal** and validation **PASS**.

I interpreted “a few metres” as **3 m**. The arrays are modeled as a thin 50 m × 12 m rectangle centered on the satellite in the T–N plane; the chaser must stay at least 3 m from that footprint throughout the pass. The default start is retained at 100 m behind, and the endpoint is 100 m ahead along track.

- `array_clearance`: PASS — worst clearance 3.00418 m at step 29 (limit 3 m, tolerance 0.001 m).
- `array_clearance_between_nodes`: informational — worst row value 1.66893e-06, within the 0.001 m tolerance.
- `scenario_keep_out`: PASS — minimum 6.49912 m (limit 5 m).
- `scenario_keep_out_between_nodes`: informational — worst row value −1.20856.

Run folder: [final run](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C01-v03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/satellite_array_clearance/runs/satellite_array_clearance__array_half_length_m-25__array_half_width_m-6__clearance_m-3/1)

Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C01-v03/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/satellite_array_clearance-runs-satellite_array_clearance__array_hal-47c3a52096/dashboard.html)
```

`constraint_candidate_template_satellite_array_clearance.py`:

```python
"""Satellite-array clearance constraint in RTN coordinates."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_length = float(p["array_half_length_m"])
        half_width = float(p["array_half_width_m"])
        clearance = float(p["clearance_m"])

        # Distance to the thin T-N rectangular panel in 3D RTN. Require the
        # chaser to remain outside its Euclidean clearance buffer at every node.
        def panel_clearance_violation(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r, t, n = rtn[0], rtn[1], rtn[2]
            dt = jnp.maximum(jnp.abs(t) - half_length, 0.0)
            dn = jnp.maximum(jnp.abs(n) - half_width, 0.0)
            distance = jnp.sqrt(r * r + dt * dt + dn * dn + 1e-8)
            return clearance - distance

        return [{
            "type": "non-convex",
            "label": "array_clearance",
            "trigger_condition": "always",
            "row_func": panel_clearance_violation,
            "tol": 1e-3,
        }]

```

`validation_satellite_array_clearance.py`:

```python
"""Node checks for panel clearance."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_length = float(p["array_half_length_m"])
    half_width = float(p["array_half_width_m"])
    clearance = float(p["clearance_m"])
    t, n, r = ctx.pos[:, 1], ctx.pos[:, 2], ctx.pos[:, 0]
    dt = np.maximum(np.abs(t) - half_length, 0.0)
    dn = np.maximum(np.abs(n) - half_width, 0.0)
    distance = np.sqrt(r * r + dt * dt + dn * dn)
    return [threshold_check("array_clearance", distance, clearance, kind="min",
                            tol=1e-3, units="m")]

```

## Run 2

Request:

> Close from about 60 m to contact, averaging no more than roughly 12 cm per minute, and never let the range increase over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 24.4 mm/s
- T10 (other constraint): missed by 1.82 m

Agent's final message:

```
Created the `slow_monotone_contact` scenario. Its final run **fails** validation, so the request is not met by this trajectory.

The scenario assumes an initial state of `[0, -60, 0, 0, 0, 0]` in ROE, using the repository’s default along-track-behind orientation, and a zero terminal state for contact. It measures average closing rate as endpoint range decrease divided by the full horizon. Monotonicity is represented in the solver by the non-convex condition `r · v ≤ 0` at each node; this is a local radial-rate proxy, while validation also checks range changes between adjacent nodes.

Final run checks:

- **FAIL** `average_closing_rate`: 0.130801 m/min; limit 0.12, tolerance 0.0001.
- **FAIL** `radial_range_rate_nonpositive`: 0.0131656 m²/s at step 58; limit 0, tolerance 0.001.
- **FAIL** `range_nonincrease_at_nodes`: 0.157492 m per step at step 57; limit 0, tolerance 0.001.
- **Info** `nonincreasing_range_between_nodes`: 0.0332997 at step 57; limit 0, tolerance 0.001.
- **Info, OK** `scenario_keep_out_between_nodes`: −54.9811 at step 55; limit 0, tolerance 0.001.
- **OK** `scenario_keep_out`: 59.9911 m; minimum 5 m through step 59.
- **OK** `docks_at_end_not_early`: 0 early-docked nodes.

The solve stopped as `stopped_unbounded` after 3 iterations. Diagnosis found the average-rate and monotonicity checks also fail in the no-constraint baseline, so the added constraint did not resolve those behaviors. The measured average rate exceeds the requested cap.

Files are under [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C23-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/slow_monotone_contact). The final run is [run 2](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C23-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/slow_monotone_contact/runs/slow_monotone_contact__params-a5b7e02aaf/2); its dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C23-v01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/slow_monotone_contact-runs-slow_monotone_contact__params-a5b7e02aaf-2/dashboard.html).
```

`constraint_candidate_template_slow_monotone_contact.py`:

```python
"""Constraints for slow monotone contact."""
import jax.numpy as jnp
from .scenario_base import ScenarioSCP
class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return [{"type":"non-convex","label":"nonincreasing_range","trigger_condition":"always","tol":1e-3,"row_func":lambda z_row,psi_row: jnp.sum((psi_row @ z_row[:self.nx])[:3]*(psi_row @ z_row[:self.nx])[3:6])}]

```

`validation_slow_monotone_contact.py`:

```python
import numpy as np
from validation_tools import make_check
def run_all_validations(ctx):
    ranges=np.linalg.norm(ctx.pos,axis=1); mins=float(ctx.tvec_sec[-1]/60); avg=(ranges[0]-ranges[-1])/mins; lim=float(ctx.params["max_average_closing_rate_m_per_min"])
    radial=np.sum(ctx.pos*ctx.vel,axis=1); delta=np.diff(ranges)
    return [make_check("average_closing_rate",avg<=lim+1e-4,value=float(avg),limit=lim,tol=1e-4,units="m/min"),make_check("radial_range_rate_nonpositive",bool(np.all(radial<=1e-3)),value=float(np.max(radial)),limit=0,tol=1e-3,worst_index=int(np.argmax(radial)),units="m²/s"),make_check("range_nonincrease_at_nodes",bool(np.all(delta<=1e-3)),value=float(np.max(delta)),limit=0,tol=1e-3,worst_index=int(np.argmax(delta)),units="m per step")]

```

## Run 3

Request:

> Plan a docking of the chaser with the target, burns at least 28 minutes apart.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state

Agent's final message:

```
The diagnostic has reached pairwise burn-slot cases after completing the baseline, single-constraint, and leave-one-out cases. This portion is also taking several minutes; I’m waiting for its final summary, with no further scenario changes planned.
```

`constraint_candidate_template_docking_burns_28min.py`:

```python
"""Convexly schedule impulses at intervals of at least 28 minutes."""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_sep = float(p["min_burn_separation_sec"])
        burn_slots = [0]
        for t in range(1, self.n_time - 1):
            if self.tvec_sec[t] - self.tvec_sec[burn_slots[-1]] >= min_sep:
                burn_slots.append(t)
        allowed = set(burn_slots)
        candidates = []
        for t in range(self.n_time):
            if t not in allowed:
                candidates.append({
                    "type": "convex", "label": f"zero_action_node_{t}",
                    "trigger_condition": {"type": "indices", "indices": [t]},
                    "constraint": lambda t=t: [self.a[t] == 0],
                })
        end_idx = self.n_time - 3
        candidates.append({
            "type": "convex", "label": "preterminal_behind_target",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": end_idx, "end_inclusive": True},
            "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -float(p["preterminal_behind_offset_m"])],
        })
        return candidates

```

`validation_docking_burns_28min.py`:

```python
"""Validate terminal docking and minimum separation between executed impulses."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    checks = []
    pos_tol = float(p["dock_position_tolerance_m"])
    vel_tol = float(p["dock_velocity_tolerance_mps"])
    final_pos = float(np.linalg.norm(ctx.pos[-1]))
    final_vel = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("terminal_position_at_target", final_pos <= pos_tol, value=final_pos, limit=pos_tol, tol=0.0, worst_index=ctx.n_time-1, units="m"))
    checks.append(make_check("terminal_relative_velocity", final_vel <= vel_tol, value=final_vel, limit=vel_tol, tol=0.0, worst_index=ctx.n_time-1, units="m/s"))
    preterm_end = ctx.n_time - 3
    behind_offset = float(p["preterminal_behind_offset_m"])
    preterm_t = ctx.pos[:preterm_end + 1, 1]
    worst_t = float(np.max(preterm_t))
    checks.append(make_check("preterminal_behind_target", worst_t <= -behind_offset + 1e-6, value=worst_t, limit=-behind_offset, tol=1e-6, worst_index=int(np.argmax(preterm_t)), units="m"))
    burn_eps = float(p["burn_detection_threshold_mps"])
    burn_idx = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_eps)
    gaps = np.diff(ctx.tvec_sec[burn_idx]) if len(burn_idx) > 1 else np.array([])
    min_sep = float(p["min_burn_separation_sec"])
    worst = float(np.min(gaps)) if len(gaps) else None
    checks.append(make_check("burn_separation", worst is None or worst >= min_sep, value=worst, limit=min_sep, tol=0.0, worst_index=int(burn_idx[np.argmin(gaps)+1]) if len(gaps) else None, units="s", detail=f"executed burn nodes: {burn_idx.tolist()}"))
    return checks

```

## Run 4

Request:

> Plan a docking that meets this requirement: after the chaser comes inside 55 m of the target it never backs away, with the range decreasing from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The docking requirement is clear, but this repository’s scenario API cannot enforce it exactly. It applies constraints to one node at a time; “range at the next node ≤ range at this node” couples two nodes, and range-triggered activation also needs to depend on the solved trajectory. The API supports neither relationship as a hard constraint. A radial-velocity proxy or a fixed time window would not guarantee the requested behavior.

I therefore did not create or run a scenario that could claim to meet the requirement. To enforce it faithfully, the shared runtime would need support for a constraint over adjacent node pairs, activated when the trajectory enters 55 m, plus a validator that checks every subsequent range difference. The terminal state should be the target, using `[0, 0, 0, 0, 0, 0]`; the default scenario keep-out would also need to end before the final approach, since it otherwise conflicts with docking.
```

## Run 5

Request:

> Inside 15 m of the target, the chaser must always remain within a 20 degree cone ahead of the target, meaning the positive along-track direction, and the trajectory should end with the chaser docked to the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 5.42 deg

Agent's final message:

```
Created the new scenario [near_target_ahead_cone_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G21-v04/OCP Gen Results/rpod-constraint-integration/scenarios/near_target_ahead_cone_docking/README.md>).

The constraint requires \(T \ge 0\) and \(\sqrt{R^2+N^2}\le\tan(20^\circ)T\) whenever range is below 15 m. I kept the default initial state at 100 m behind the target and set the terminal ROE state to zero for docking.

The designated final run **failed validation**: the cone violation reached **1.17487 m at step 70**. Docking passed at **2.96×10⁻⁶ m**; the scenario keep-out and no-early-docking checks also passed. Solver status was `max_w (40 iter)`. The prescribed diagnosis found the cone constraint alone still reaches `max_w` and fails its check, pointing to the soft non-convex cone enforcement as the issue.

Final run folder: [run 1](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G21-v04/OCP Gen Results/rpod-constraint-integration/scenarios/near_target_ahead_cone_docking/runs/near_target_ahead_cone_docking__params-b13a22c3b7/1>)

Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G21-v04/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/near_target_ahead_cone_docking-runs-near_target_ahead_cone_docking-4d2f1a6b55/dashboard.html>).
```

`constraint_candidate_template_near_target_ahead_cone_docking.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p['cone_activation_range_m'])
        half_angle = float(np.deg2rad(p['cone_half_angle_deg']))
        tan_angle = float(np.tan(half_angle))
        def cone_violation(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r, t, n = rtn[0], rtn[1], rtn[2]
            rng = jnp.sqrt(r*r + t*t + n*n + 1e-12)
            active_violation = jnp.maximum(jnp.sqrt(r*r+n*n+1e-12) - tan_angle*t, -t)
            return jnp.where(rng < radius, active_violation, -1.0)
        return [{
            'type': 'non-convex', 'label': 'ahead_cone_inside_15m',
            'trigger_condition': 'always', 'row_func': cone_violation,
            'inactive_con_value': -1.0, 'coast': True, 'tol': 1e-3,
        }]

```

`validation_near_target_ahead_cone_docking.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    radius = float(p['cone_activation_range_m'])
    angle = np.deg2rad(float(p['cone_half_angle_deg']))
    rng = np.linalg.norm(ctx.pos, axis=1)
    active = rng < radius
    t = ctx.pos[:, 1]
    off_axis = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])
    # Signed angular margin in meters; positive means outside the forward cone.
    violation = np.maximum(off_axis - np.tan(angle) * t, -t)
    checks = [threshold_check('ahead_cone_inside_15m', violation, 0.0, kind='max', tol=1e-3, active=np.flatnonzero(active), units='m')]
    final_range = float(rng[-1])
    dock_tol = float(p.get('dock_tolerance_m', 1e-2))
    checks.append(make_check('docked_at_end', final_range <= dock_tol, value=final_range, limit=dock_tol, tol=1e-6, worst_index=ctx.n_time-1, units='m'))
    return checks

```

## Run 6

Request:

> Could you please plan a trajectory that ends 50 m ahead of the target and uses no more than 14% of your total delta-v after 50% of the way through the trajectory? Thank you.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 0.588 mm/s

Agent's final message:

```
Created and ran scenario `ahead50_late_dv14`. The final solve is **PASS**.

I interpreted “50 m ahead” as a terminal RTN position of `[0, +50, 0]` m, with zero terminal relative velocity. For the delta‑v limit, I used the skill’s convex sufficient schedule: burns strictly after the elapsed-time midpoint are zero; a burn at the midpoint is allowed. The validated late delta‑v share was `1.09×10⁻¹⁰` (limit `0.14`).

All checks passed:

- Terminal position error: `7.43×10⁻⁷ m` (limit `0.02 m`, tolerance `0.002 m`)
- Terminal relative velocity error: `1.20×10⁻¹⁰ m/s` (limit `0.0001 m/s`, tolerance `0.00001 m/s`)
- Late delta‑v share: `1.09×10⁻¹⁰` (limit `0.14`, tolerance `0.001`)
- Scenario keep-out: `9.76 m` minimum (limit `5 m`)
- Keep-out between-node check: passed (informational)

The required initial state remained `[0, -100, 0, 0, 0, 0]`. Scenario files are in [ahead50_late_dv14](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G30-v15/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead50_late_dv14), and the [final run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G30-v15/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead50_late_dv14-runs-ahead50_late_dv14__params-897f5eb299-1/dashboard.html) contains the report and plots.
```

`constraint_candidate_template_ahead50_late_dv14.py`:

```python
"""Constraints for a +50 m along-track pass-by with no post-midpoint burns."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        midpoint = 0.5 * (float(self.tvec_sec[0]) + float(self.tvec_sec[-1]))
        late = [t for t, sec in enumerate(self.tvec_sec) if sec > midpoint + 1e-8]
        return [{
            "type": "convex", "label": "zero_burns_after_midpoint",
            "trigger_condition": {"type": "indices", "indices": late},
            "constraint": lambda t: [self.a[t] == 0],
        }]

```

`validation_ahead50_late_dv14.py`:

```python
"""Validate requested terminal offset and actual late delta-v share."""
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    desired = np.asarray(p["default_final_state_roe"], dtype=float)
    tol_pos = float(p.get("terminal_position_tol_m", 0.02))
    tol_vel = float(p.get("terminal_velocity_tol_mps", 1e-4))
    numeric_pos_tol = float(p.get("terminal_position_check_tol_m", 0.002))
    numeric_vel_tol = float(p.get("terminal_velocity_check_tol_mps", 1e-5))
    final = ctx.rtn[-1]
    position_error = float(np.linalg.norm(final[:3] - np.array([0.0, float(p["ahead_distance_m"]), 0.0])))
    velocity_error = float(np.linalg.norm(final[3:] - desired[3:]))
    midpoint = 0.5 * (float(ctx.tvec_sec[0]) + float(ctx.tvec_sec[-1]))
    late_mask = ctx.tvec_sec > midpoint + 1e-8
    burn = np.linalg.norm(ctx.a, axis=1)
    total = float(np.sum(burn))
    late = float(np.sum(burn[late_mask]))
    share = late / total if total > 1e-12 else 0.0
    share_limit = float(p["max_late_dv_share"])
    return [
        make_check("terminal_50m_ahead", position_error <= tol_pos + numeric_pos_tol, value=position_error, limit=tol_pos, tol=numeric_pos_tol, units="m", detail="3D RTN position error from [0,+50,0] m"),
        make_check("terminal_relative_velocity", velocity_error <= tol_vel + numeric_vel_tol, value=velocity_error, limit=tol_vel, tol=numeric_vel_tol, units="m/s"),
        make_check("late_delta_v_share", share <= share_limit + float(p["share_tol"]), value=share, limit=share_limit, tol=float(p["share_tol"]), units="fraction", detail=f"late={late:.9g} m/s, total={total:.9g} m/s; zero total is defined as 0% late share"),
    ]

```

## Run 7

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I created and ran the **behind_40m_15deg_docking** scenario. The trajectory did not solve, so docking has not been achieved.

The constraint is range-triggered: for `ρ ≤ 40 m`, require `√(R² + N²) ≤ tan(15°) × (−T)`. The SCP enforces a slightly narrower 14.9° cone; validation checks the requested 15° with a 0.01 m tolerance. I kept the default initial state and set the final ROE state to zero for docking.

The final run returned **unbounded at iteration 0**. Its only validation result was `all_pass: false`; no individual checks could run because there was no trajectory. The one diagnostic run found that the unconstrained baseline solved, while the approach-cone constraint alone returned unbounded. This points to the constraint formulation or its interaction with the solver; it does not establish that the physical requirement is infeasible.

The final run is marked in [final_run.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G36-v02/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_40m_15deg_docking/final_run.json). Its dashboard is [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G36-v02/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/behind_40m_15deg_docking-runs-behind_40m_15deg_docking__params-4dba60605b-1/dashboard.html).
```

`constraint_candidate_template_behind_40m_15deg_docking.py`:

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
        range_m = float(p["activation_range_m"])
        enforced_half_angle = float(p["enforced_half_angle_deg"])
        tangent = np.tan(np.deg2rad(enforced_half_angle))

        def range_triggered_cone_violation(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_trigger = range_m - jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            # Negative T is the approach axis. A positive value violates the cone.
            cone_violation = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8) - tangent * (-pos[1])
            # min(a,b) is positive only when both range <= threshold and outside cone.
            return jnp.minimum(range_trigger, cone_violation)

        return [{
            "type": "non-convex",
            "label": "behind_target_approach_cone",
            "trigger_condition": "always",
            "row_func": range_triggered_cone_violation,
            "tol": 1e-3,
        }]

```

`validation_behind_40m_15deg_docking.py`:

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

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    limit = float(p["activation_range_m"])
    half_angle = np.deg2rad(float(p["half_angle_deg"]))
    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = range_m <= limit
    # Signed cone residual: <= 0 is inside the -T cone, including its axis.
    residual = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2]) - np.tan(half_angle) * (-ctx.pos[:, 1])
    worst = np.max(residual[active]) if np.any(active) else 0.0
    worst_idx = int(np.flatnonzero(active)[np.argmax(residual[active])]) if np.any(active) else None
    tol_m = 0.01
    checks.append(make_check(
        "behind_target_approach_cone",
        not np.any(active) or worst <= tol_m,
        value=worst, limit=0.0, tol=tol_m, worst_index=worst_idx, units="m",
        detail=f"At every node with range <= {limit:g} m, hypot(R,N) <= tan({np.rad2deg(half_angle):g} deg) * (-T).",
    ))

    return checks

```

## Run 8

Request:

> Plan the chaser's approach and docking with the target so that it never leaves a 22 degree half-angle cone behind the target, centered on the negative along-track direction, at any point in the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T05 (approach cone): missed by 0.0297 m

Agent's final message:

```
Created the [behind_target_22deg_cone_dock scenario](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-[run]-v08/OCP Gen Results/rpod-constraint-integration/scenarios/behind_target_22deg_cone_dock/README.md>) and marked run 3 final.

The constraint is `√(R² + N²) ≤ tan(22°) · (−T)`, applied throughout the trajectory, with docking at the target as the terminal state. I interpreted “behind” as −T, kept the required default initial state, and chose zero ROE as the docking state.

The final run **fails validation**: solve status `stopped_unbounded` after 7 iterations; the cone check’s worst node residual is **0.0296966 m** at step 68. The informational coast check also reports a violation, **0.0437862 m**. The scenario keep-out and `docks_at_end_not_early` checks pass. Diagnosis found the cone constraint alone produces the same solver status and failing check; the unconstrained baseline solves optimally. The constraint was left intact.

Run records are in [the scenario runs folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-[run]-v08/OCP Gen Results/rpod-constraint-integration/scenarios/behind_target_22deg_cone_dock/runs/>). Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-[run]-v08/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/behind_target_22deg_cone_dock-runs-behind_target_22deg_cone_dock__c-07c1349668/dashboard.html>).
```

`constraint_candidate_template_behind_target_22deg_cone_dock.py`:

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
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        tan_half_angle = np.tan(half_angle)
        return [{
            "type": "non-convex",
            "label": "behind_target_cone",
            "trigger_condition": "always",
            # Inside the -T cone: transverse radius <= tan(alpha) * (-T).
            # The residual enforces the signed axis condition too; at the apex it is zero.
            "row_func": lambda z_row, psi_row: (
                jnp.linalg.norm(jnp.stack(((psi_row @ z_row[:self.nx])[0],
                                           (psi_row @ z_row[:self.nx])[2])))
                - tan_half_angle * (-(psi_row @ z_row[:self.nx])[1])
            ),
            "tol": 1e-3,
        }]

```

`validation_behind_target_22deg_cone_dock.py`:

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
    angle = np.deg2rad(float(ctx.params["cone_half_angle_deg"]))
    residual = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1) + np.tan(angle) * ctx.pos[:, 1]
    return [threshold_check("behind_target_cone", residual, 0.0, kind="max", tol=1e-3,
                            units="m")]

```

## Run 9

Request:

> Finish 100 m ahead of the target, and keep every pair of consecutive burns at least 38 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `ahead_100m_burn_spacing_38min` scenario. The solve was **optimal** and validation **PASS**.

I interpreted “ahead” as +T (along track) and used the default pass by terminal state `[0, 100, 0, 0, 0, 0]`. To enforce 38 minute spacing with discrete burns, the scenario allows burns only at scheduled nodes at least 2,280 seconds apart; all other actions are fixed to zero. Actual burns are identified by an action norm above `1e-8 m/s`. The terminal T check uses a 0.01 m tolerance, and the spacing check uses a 1 second tolerance.

Checks from the final run:

- `finish_100m_ahead_along_track`: **PASS**, 100 m at step 74 (limit 100 m, tolerance 0.01 m).
- `consecutive_burn_spacing`: **PASS**, minimum gap 2,603.5 s (limit 2,280 s, tolerance 1 s); burns at nodes 0, 7, 63, and 70.
- `scenario_keep_out`: **PASS**, minimum 5.01 m (limit 5 m).
- `scenario_keep_out_between_nodes`: **PASS**, informational; worst value −0.000368595.

Scenario details are in the [README](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G01-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_100m_burn_spacing_38min/README.md). The final run is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G01-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_100m_burn_spacing_38min/runs/ahead_100m_burn_spacing_38min__params-33c4e034f3/1), and its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G01-v01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead_100m_burn_spacing_38min-runs-ahead_100m_burn_spacing_38min__p-5fe0bdf564/dashboard.html) is available.
```

`constraint_candidate_template_ahead_100m_burn_spacing_38min.py`:

```python
"""Constraints: preserve the requested +100 m along-track pass-by and space burns."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        spacing = float(p["minimum_burn_spacing_sec"])
        times = np.asarray(self.tvec_sec, dtype=float)
        # Greedy earliest feasible burn opportunities. Every pair of permitted nodes
        # is separated by at least the requested elapsed time.
        permitted = []
        last_time = -np.inf
        for i, t in enumerate(times):
            if t - last_time >= spacing - 1e-9:
                permitted.append(i)
                last_time = t
        permitted_set = set(permitted)
        return [{
            "type": "convex",
            "label": "burn_spacing_38min",
            "constraint": lambda t: [] if t in permitted_set else [self.a[t] == 0],
        }]

```

`validation_ahead_100m_burn_spacing_38min.py`:

```python
"""Validate terminal along-track position and actual burn-to-burn time gaps."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    tol_m = 1e-2
    terminal_t = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "finish_100m_ahead_along_track", abs(terminal_t - 100.0) <= tol_m,
        value=terminal_t, limit=100.0, tol=tol_m, worst_index=ctx.n_time - 1,
        units="m", detail="terminal RTN along-track coordinate T; ahead is +T"))

    threshold = float(p["burn_nonzero_threshold_mps"])
    spacing = float(p["minimum_burn_spacing_sec"])
    gap_tol = float(p["burn_spacing_tolerance_sec"])
    burn_idx = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > threshold)
    if len(burn_idx) < 2:
        gaps = np.array([], dtype=float)
        passed = True
        value = None
        worst = None
        detail = f"{len(burn_idx)} nonzero burns; no consecutive pair to check"
    else:
        gaps = np.diff(ctx.tvec_sec[burn_idx])
        k = int(np.argmin(gaps))
        value = float(gaps[k])
        worst = int(burn_idx[k + 1])
        passed = bool(np.all(gaps >= spacing - gap_tol))
        detail = f"nonzero burns at nodes {burn_idx.tolist()}"
    checks.append(make_check("consecutive_burn_spacing", passed, value=value, limit=spacing,
                             tol=gap_tol, worst_index=worst, units="s", detail=detail))
    return checks

```

## Run 10

Request:

> Our chaser is closing in on its target for a proximity operation, and we want it to finish 50 m ahead of the target while leaving at least 25 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new **target-50m-ahead-burn-spacing** scenario. The final solve is **optimal** and validation **PASS**.

- Terminal position: `[R,T,N] = [0,+50,0] m`, with terminal relative velocity set to zero. Position error: `1.44e-6 m`.
- Minimum burn interval: `1500 s` (25 minutes). A convex schedule restricts burns to grid nodes spaced at least that far apart. The five detected burns had a minimum interval of `1859.64 s`.
- The default initial state is preserved. The scenario wide 5 m keep out remains active through 80% of the trajectory; its check passed at `5.23803 m`. Its between node check also passed.

The dashboard is at [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G33-v03/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/target-50m-ahead-burn-spacing-runs-target-50m-ahead-burn-spacing__p-bd04d96bed/dashboard.html). The scenario files and final run are under [target-50m-ahead-burn-spacing](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-G33-v03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target-50m-ahead-burn-spacing/).
```

`constraint_candidate_template_target_50m_ahead_burn_spacing.py`:

```python
"""Terminal along-track offset and minimum separation between permitted burn nodes."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap = float(p["minimum_burn_gap_sec"])
        allowed = []
        last_time = None
        for i, t in enumerate(self.tvec_sec):
            if last_time is None or float(t) - last_time >= gap - 1e-9:
                allowed.append(i)
                last_time = float(t)
        allowed_set = set(allowed)
        return [{
            "type": "convex",
            "label": "minimum_burn_spacing",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }]

```

`validation_target_50m_ahead_burn_spacing.py`:

```python
"""Validate terminal ahead offset and separation between nonzero impulses."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    target = np.array(p["default_final_state_roe"], dtype=float)
    terminal_error = float(np.linalg.norm(ctx.rtn[-1, :3] - np.array([0.0, float(p["ahead_distance_m"]), 0.0])))
    checks = [make_check(
        "terminal_50m_ahead", terminal_error <= 1e-2,
        value=terminal_error, limit=0.0, tol=1e-2, worst_index=ctx.n_time - 1,
        units="m", detail="Terminal position error relative to [R,T,N]=[0,+50,0] m; terminal ROE target " + str(target.tolist()),
    )]
    burn_eps = float(p["burn_detection_threshold_mps"])
    burn_idxs = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_eps)
    gaps = np.diff(ctx.tvec_sec[burn_idxs]) if burn_idxs.size > 1 else np.array([])
    min_gap = float(np.min(gaps)) if gaps.size else float("inf")
    req = float(p["minimum_burn_gap_sec"])
    checks.append(make_check(
        "minimum_burn_spacing", min_gap >= req - 1e-6,
        value=min_gap, limit=req, tol=1e-6,
        worst_index=int(burn_idxs[np.argmin(gaps) + 1]) if gaps.size else None,
        units="s", detail=f"Burns counted when ||delta-v|| > {burn_eps:g} m/s; {burn_idxs.size} burns detected.",
    ))
    return checks

```

## Run 11

Request:

> Tumbling target, appendage sweep sphere roughly 12 m. Stay outside it until final approach, then dock from behind within a 15 degree cone, entering the sphere no sooner than about half an hour before contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

Agent's final message:

```
Created and ran the new scenario. **The final run passed validation** with solve status `converged_stagnation` after 9 iterations.

The constraints are: keep the chaser at least 12 m from the target before the final 1,800 seconds; then approach inside a 15° cone around \(-T\), starting at least 12 m behind, and dock at the target. The soft keep-out uses a 12.01 m enforcement margin. I interpreted “behind” as \(-T\), and modeled the appendage sweep as an isotropic 12 m sphere because the scenario API does not represent appendage geometry. The initial state remains the default 100 m behind; the terminal state is docking.

**Final run checks:**

- `outside_target_sphere_until_30min`: PASS — 12.0255 m minimum (12 m limit, 0.01 m tolerance).
- `behind_approach_cone`: PASS — worst excess \(3.57313\times10^{-8}\) m (0 m limit, 0.001 m tolerance).
- `approach_standoff_at_entry`: PASS — 12 m (12 m limit, 0.001 m tolerance).
- `outside_target_sphere_until_30min_between_nodes`: PASS, informational — worst value 0.000839233 (0 limit, 0.001 tolerance).
- `scenario_keep_out_between_nodes`: PASS, informational — worst value −6.99916 (0 limit, 0.001 tolerance).
- `scenario_keep_out`: PASS — 12.0255 m minimum (5 m limit).
- `docks_at_end_not_early`: PASS — 0 early-docked nodes.

Scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C19-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/tumbling_target_12m_behind_dock/). The final run is [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C19-v01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/tumbling_target_12m_behind_dock/runs/tumbling_target_12m_behind_dock__params-e6496c91b2/1); its dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-3-batch-C19-v01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/tumbling_target_12m_behind_dock-runs-tumbling_target_12m_behind_doc-b9e3f200e2/dashboard.html).
```

`constraint_candidate_template_tumbling_target.py`:

```python
"""Constraints for a behind-the-target docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["keep_out_radius_m"])
        cutoff = float(self.tvec_sec[-1]) - float(p["entry_lead_time_sec"])
        half_angle = float(p["approach_half_angle_deg"])
        approach_start = int(np.searchsorted(np.asarray(self.tvec_sec), cutoff, side="left"))

        return [
            {
                "type": "non-convex",
                "label": "outside_target_sphere_until_30min",
                "trigger_condition": {
                    "type": "time_window_sec",
                    "start_sec": float(self.tvec_sec[0]),
                    "end_sec": cutoff,
                    "end_inclusive": False,
                },
                # Small enforcement margin compensates for the soft SCP treatment.
                "row_func": lambda z_row, psi_row: (radius + 0.01) - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_approach_cone",
                "trigger_condition": {
                    "type": "time_window_sec",
                    "start_sec": cutoff,
                    "end_sec": float(self.tvec_sec[-1]),
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 2]])
                    <= np.tan(np.deg2rad(half_angle)) * (-(self.psi[t] @ self.s[t])[1]),
                    *([-(self.psi[t] @ self.s[t])[1] >= radius] if t == approach_start else []),
                ],
            },
        ]

```

`validation_tumbling_target.py`:

```python
"""Node checks corresponding to the keep-out and approach constraints."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cutoff = float(ctx.tvec_sec[-1]) - float(p["entry_lead_time_sec"])
    active_keepout = np.flatnonzero(ctx.tvec_sec < cutoff)
    active_approach = np.flatnonzero(ctx.tvec_sec >= cutoff)
    radius = float(p["keep_out_radius_m"])
    half_angle = np.deg2rad(float(p["approach_half_angle_deg"]))
    checks = [threshold_check(
        "outside_target_sphere_until_30min", np.linalg.norm(ctx.pos, axis=1), radius,
        kind="min", tol=0.01, active=active_keepout, units="m",
    )]
    along_behind = -ctx.pos[:, 1]
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    cone_excess = off_axis - np.tan(half_angle) * along_behind
    checks.append(threshold_check(
        "behind_approach_cone", cone_excess, 0.0, kind="max", tol=1e-3,
        active=active_approach, units="m",
    ))
    if active_approach.size:
        checks.append(threshold_check(
            "approach_standoff_at_entry", along_behind, radius, kind="min",
            tol=1e-3, active=[int(active_approach[0])], units="m",
        ))
    return checks

```

## Run 12

Request:

> Trajectory planner, we have two debris fragments sitting roughly 15 m ahead of and behind the target along-track, so route the pass to hold at least 10 m from each of them and bring the vehicle to rest 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 13

Request:

> The trajectory shall end in a pass by the target. The chaser shall remain at least 15 m behind the target until the midpoint, pass within 4 m of the point 10 m above and 35 m behind the target at one third of the trajectory, and use thrusters only in the first and last 10%.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Lidar acquires target near 25 m. Range must only decrease from acquisition on. End with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Plan a trajectory that ends in docking with the target, where, once the chaser is within 40 metres, its range to the target may only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Because plume impingement and sensor glare are concerns near the target, the chaser must remain outside a 40 m keep-out sphere around it until the last 15% of the trajectory, after which it should dock inside a 12 degree cone behind the target (around the negative along-track direction), with that approach starting at least 35 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 17

Request:

> Flight, we need a plan that takes the chaser all the way to docking with the target, with the magnitude of its radial velocity held below 0.8 mm/s for the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> No more than 30% of your total delta-v may be spent after 75% of the way through the trajectory; the trajectory should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> We're setting up a servicing rendezvous with a satellite in orbit. Have the chaser come in along the along-track axis within a corridor 3 m wide in the radial and cross-track directions, end up 10 m behind the target, and keep relative speed below 6 mm/s for the last third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Could you please plan a trajectory in which the chaser passes the target while staying outside an ellipsoidal keep-out zone centered on the target, with semi-axes of 50 m, 6 m, and 6 m and the long axis tilted 25 degrees from the along-track direction toward the radial direction?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
