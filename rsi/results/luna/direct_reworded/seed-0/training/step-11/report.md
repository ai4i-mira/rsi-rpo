# Report

2 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 1.01 mm/s

Agent's final message:

```
I created and ran the new scenario. It **does not pass**: the final trajectory ends 100 m ahead and satisfies the scenario keep-out, but only **50.2%** of its total delta‑v is spent before the 60% point, below the requested 70%.

The share constraint used a conservative convex bound: later burn norms must be no more than `(0.70 / 0.30)` times projected early burn effort. The early window was defined by physical time, `t < 0.60 × horizon`, covering nodes 0–44; all later actions, including the final action, were counted. I kept the default initial state 100 m behind and the default final pass-by state 100 m ahead.

The diagnosis found that the share check also fails with only that constraint enabled. It could not determine whether the cause is a mismatch between the constraint and validator or incomplete enforcement, so this run does not establish that the requested share is infeasible.

Checks from the marked final run:

- **FAIL** `early_delta_v_share`: 0.502; required 0.700 ± 0.005.
- **PASS** `terminal_100m_ahead`: 100 m; tolerance 0.1 m.
- **PASS** `terminal_radial_offset`: −1.23e−11 m; tolerance 0.1 m.
- **PASS** `terminal_normal_offset`: −1.40e−10 m; tolerance 0.1 m.
- **Informational PASS** `scenario_keep_out_between_nodes`: −3.23784; tolerance 0.001.
- **PASS** `scenario_keep_out`: minimum 8.53756 m; required 5 m.

Solver status was `optimal` (1 iteration); validation status was **FAIL**. The run is marked final at [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-G45-v05/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/early_dv_share_lead100/runs/early_dv_share_lead100__params-647ce776f5/1), with its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-G45-v05/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/early_dv_share_lead100-runs-early_dv_share_lead100__params-647ce776f5-1/dashboard.html).
```

`constraint_candidate_template_early_dv_share_lead100.py`:

```python
"""SCP constraints for an early delta-v share and +100 m along-track pass-by."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        q = float(p["early_share_min"])
        boundary = float(p["early_boundary_frac"])
        dirs = np.asarray(p["early_direction_vectors"], dtype=float)
        idx = [int(i) for i in p["early_direction_indices"]]
        early = np.flatnonzero(np.asarray(self.tvec_sec) < boundary * float(self.tvec_sec[-1]))
        late = np.flatnonzero(np.asarray(self.tvec_sec) >= boundary * float(self.tvec_sec[-1]))
        # Sum late norms <= q/(1-q) times projected early effort.
        # Each unit projection is a lower bound on that early action's true norm.
        return [{
            "type": "convex",
            "label": "early_delta_v_share",
            "trigger_condition": "always",
            "constraint": lambda t: ([
                cp.sum(cp.hstack([cp.norm(self.a[int(k)], 2) for k in late]))
                <= (q / (1.0 - q)) * cp.sum(cp.hstack([dirs[j] @ self.a[int(k)] for j, k in enumerate(idx)]))
            ] if t == 0 else []),
        }]

```

`validation_early_dv_share_lead100.py`:

```python
"""Checks for the requested share and terminal pass-by geometry."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    times = np.asarray(ctx.tvec_sec, dtype=float)
    early = times < float(p["early_boundary_frac"]) * times[-1]
    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    total = float(dv.sum())
    e = float(dv[early].sum())
    share = e / total if total > 1e-12 else 0.0
    checks = [make_check("early_delta_v_share", share >= float(p["early_share_min"]) - float(p["share_tolerance"]),
                         value=share, limit=float(p["early_share_min"]), tol=float(p["share_tolerance"]),
                         units="fraction", detail=f"early={e:.9g} m/s, total={total:.9g} m/s; early nodes {np.flatnonzero(early)[0]}..{np.flatnonzero(early)[-1]}, all later actions included")]
    terminal_t = float(ctx.rtn[-1, 1])
    checks.append(make_check("terminal_100m_ahead", abs(terminal_t - 100.0) <= 0.1, value=terminal_t,
                             limit=100.0, tol=0.1, units="m", detail="along-track RTN position at final node"))
    checks.append(make_check("terminal_radial_offset", abs(float(ctx.rtn[-1, 0])) <= 0.1, value=float(ctx.rtn[-1, 0]),
                             limit=0.0, tol=0.1, units="m", detail="radial RTN position at final node"))
    checks.append(make_check("terminal_normal_offset", abs(float(ctx.rtn[-1, 2])) <= 0.1, value=float(ctx.rtn[-1, 2]),
                             limit=0.0, tol=0.1, units="m", detail="normal RTN position at final node"))
    return checks

```

## Run 2

Request:

> Specification: the chaser spacecraft shall dock with the target via a radial approach from directly below, contained within an 8 degree cone half-angle for the last 25% of the trajectory. The approach shall begin at least 25 m below the target and close in gradually, with the chaser reaching the target only at the end of the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the `radial-below-dock` scenario with an 8° cone around −R during the final 25%, a 25 m standoff at approach start, and nonincreasing radial depth through docking. I treated “gradually” as radial closure that never moves away from the target. The initial state uses the prescribed default; the terminal state is the target.

The final run is **FAIL**: the solver returned `unbounded` without a trajectory, so no validation checks were produced. The solver log says the scenario constraints made the warm start infeasible; its fallback attempts also failed. The diagnostic run did not produce a diagnosis report. I left the failed runs intact and marked run `radial-below-dock__params-657a6edf0d/2` as final.

Scenario: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v10/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial-below-dock/README.md)  
Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v10/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial-below-dock/runs/radial-below-dock__params-657a6edf0d/2/report.json)  
Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v10/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/radial-below-dock-runs-radial-below-dock__params-657a6edf0d-2/dashboard.html)
```

`constraint_candidate_template_radial-below-dock.py`:

```python
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.ceil(float(p["approach_start_frac"]) * (self.n_time - 1)))
        end = self.n_time - 1
        alpha = np.deg2rad(float(p["cone_half_angle_deg"]))
        standoff = float(p["standoff_m"])
        candidates = [{
            "type": "convex",
            "label": "radial_approach_cone",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[1:3]) <= np.tan(alpha) * (-(self.psi[t] @ self.s[t])[0]),
            ],
        }, {
            "type": "convex",
            "label": "gradual_radial_closure",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end - 1, "end_inclusive": True},
            "constraint": lambda t: [-(self.psi[t + 1] @ self.s[t + 1])[0] >= -(self.psi[t] @ self.s[t])[0]],
        }, {
            "type": "convex",
            "label": "approach_standoff",
            "trigger_condition": {"type": "indices", "indices": [start]},
            "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= standoff],
        }]
        return candidates

```

`validation_radial-below-dock.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p["approach_start_frac"]) * (ctx.n_time - 1)))
    pos = ctx.pos
    depth = -pos[:, 0]
    off_axis = np.linalg.norm(pos[:, 1:3], axis=1)
    cone_residual = off_axis - np.tan(np.deg2rad(float(p["cone_half_angle_deg"]))) * depth
    checks = [
        threshold_check("radial_approach_cone", cone_residual[start:], 0.0, kind="max", tol=1e-3, units="m"),
        threshold_check("approach_standoff", np.array([depth[start]]), float(p["standoff_m"]), kind="min", tol=1e-3, units="m"),
        threshold_check("gradual_radial_closure", np.diff(depth[start:]), 0.0, kind="min", tol=1e-3, units="m per step"),
    ]
    return checks

```

## Run 3

Request:

> During a station-keeping and capture exercise, have the chaser stay within 25 m of the target for the second half of the trajectory, dock with it at the end, and keep relative speed below 6 mm/s over the last third.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The final run **passed**. It solved optimally in 41 iterations.

- Range stayed within 25 m on nodes 37–74; worst was **19.9424 m**.
- Relative speed stayed within 6 mm/s on nodes 50–74; worst was **6 mm/s**.
- The automatic 5 m keep-out passed, and the chaser did not dock early.
- Assumptions: the 75-node horizon defines the second half as nodes 37–74 and the final third as nodes 50–74. I set the terminal ROE to `[0,0,0,0,0,0]` for docking and kept the default initial ROE.

Scenario files are in [stationkeeping_capture](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v13/OCP Gen Results/rpod-constraint-integration/scenarios/stationkeeping_capture/>). Final run: [run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v13/OCP Gen Results/rpod-constraint-integration/scenarios/stationkeeping_capture/runs/stationkeeping_capture__params-917c7a7c16/1/>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v13/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/stationkeeping_capture-runs-stationkeeping_capture__params-917c7a7c16-1/dashboard.html>).

One validation limitation: the skill’s independent replay check was not added. The validator context does not expose the dynamics matrices needed to replay burns independently, so the PASS reflects the listed constraint and automatic checks, not an independent dynamics replay.
```

`constraint_candidate_template_stationkeeping_capture.py`:

```python
"""Hard convex station-keeping and terminal capture constraints."""
import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        keep_start = int(p.get("keep_in_start_idx", (n - 1) // 2))
        speed_start = int(p.get("speed_start_idx", (2 * (n - 1) + 2) // 3))
        keep_radius = float(p.get("keep_in_radius_m", 25.0))
        max_speed = float(p.get("max_relative_speed_mps", 0.006))
        return [
            {"type": "convex", "label": "stay_within_25m_second_half",
             "trigger_condition": {"type": "time_window_idx", "start": keep_start, "end": n - 1, "end_inclusive": True},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= keep_radius]},
            {"type": "convex", "label": "relative_speed_under_6mms_last_third",
             "trigger_condition": {"type": "time_window_idx", "start": speed_start, "end": n - 1, "end_inclusive": True},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= max_speed]},
        ]

```

`validation_stationkeeping_capture.py`:

```python
"""Node-wise physical validation of capture requirements."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    keep_start = int(p.get("keep_in_start_idx", (n - 1) // 2))
    speed_start = int(p.get("speed_start_idx", (2 * (n - 1) + 2) // 3))
    keep_radius = float(p.get("keep_in_radius_m", 25.0))
    max_speed = float(p.get("max_relative_speed_mps", 0.006))
    checks = [
        threshold_check("stay_within_25m_second_half", np.linalg.norm(ctx.pos, axis=1), keep_radius,
                        kind="max", tol=1e-3, active=np.arange(keep_start, n), units="m"),
        threshold_check("relative_speed_under_6mms_last_third", np.linalg.norm(ctx.vel, axis=1), max_speed,
                        kind="max", tol=1e-5, active=np.arange(speed_start, n), units="m/s"),
    ]
    return checks

```

## Run 4

Request:

> Plan a trajectory that ends with the chaser docking with the target. Once the chaser is within 40 metres of the target, its range must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the docking scenario and marked its final run. It solves **optimal** and passes all checks.

- From the first node at or inside 40 m, the largest range increase per step was **1.81×10⁻⁹ m** (limit **1 mm**). The chaser docks at the end and does not dock early.
- Burn replay checks passed: maximum state error **2.10×10⁻⁶ ROE m**, position error **2.11×10⁻⁶ m**, and velocity error **1.31×10⁻¹⁰ m/s**.
- The scenario-wide keep-out check passed at **5.010 m** against a 5 m limit. Its between-node check is informational and passed.

I kept the default initial state `[0, -100, 0, 0, 0, 0]` and set the terminal state to `[0, 0, 0, 0, 0, 0]` for docking. The sufficient convex construction uses a 10 mm pre-trigger guard and reference-derived directions; the validator checks the original range condition with a 1 mm tolerance.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-G02-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_monotone_40m/README.md). Final run: `runs/dock_monotone_40m__params-55e24226bf/docking-monotone-validated`. Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-G02-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_monotone_40m-runs-dock_monotone_40m__params-55e24226bf-dockin-036bd995bf/dashboard.html).
```

`constraint_candidate_template_dock_monotone_40m.py`:

```python
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        entry = int(p["reference_entry_node"])
        dirs = np.asarray(p["reference_radial_directions"], dtype=float)
        trigger = float(p["range_trigger_m"])
        margin = float(p["range_guard_margin_m"])
        decrease_margin = float(p["range_decrease_margin_m"])

        def at_node(t):
            r_now = (self.psi[t] @ self.s[t])[:3]
            if t < entry:
                return [dirs[t] @ r_now >= trigger + margin]
            r_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
            return [cp.norm(r_next, 2) <= dirs[t] @ r_now - decrease_margin]

        return [{"type": "convex", "label": "triggered_range_nonincrease",
                 "trigger_condition": {"type": "indices", "indices": list(range(self.n_time - 1))},
                 "constraint": at_node}]

```

`validation_dock_monotone_40m.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check
from Dynamics import dynamics as dyn
from Optimization.SCP import parameters as scp_parameters


def run_all_validations(ctx):
    p = ctx.params
    ranges = np.linalg.norm(ctx.pos, axis=1)
    trigger = float(p["range_trigger_m"])
    tol = float(p["range_validation_tol_m"])
    hits = np.flatnonzero(ranges <= trigger)
    checks = []
    if hits.size:
        entry = int(hits[0])
        # Validate every subsequent transition through the final node, including any later exits.
        increases = np.diff(ranges)[entry:]
        checks.append(threshold_check("actual_range_nonincreasing_after_40m_entry", increases, 0.0,
                                      kind="max", tol=tol, units="m per step"))
    else:
        checks.append(make_check("actual_range_nonincreasing_after_40m_entry", False,
                                 value=float(np.min(ranges)), limit=trigger, tol=tol,
                                 units="m", detail="trajectory never enters the 40 m trigger"))

    # Independent replay using the same linear ROE STM/CIM model and impulse convention.
    oe0 = np.asarray(scp_parameters.oec0, dtype=float)
    oe = dyn.propagate_oe(oe0, ctx.tvec_sec, J2=dyn.J2)
    replay = np.empty_like(ctx.s)
    replay[0] = np.asarray(p["initial_state_roe"], dtype=float)
    for k in range(ctx.n_time - 1):
        dt = float(ctx.tvec_sec[k + 1] - ctx.tvec_sec[k])
        replay[k + 1] = dyn.stm_roe(oe[k], dt, J2=dyn.J2) @ (
            replay[k] + dyn.cim_roe(oe[k]) @ ctx.a[k])
    replay_rtn = np.stack([dyn.mtx_roe_to_rtn(oe[k]) @ replay[k] for k in range(ctx.n_time)])
    state_err = np.linalg.norm(replay - ctx.s, axis=1)
    pos_err = np.linalg.norm(replay_rtn[:, :3] - ctx.rtn[:, :3], axis=1)
    vel_err = np.linalg.norm(replay_rtn[:, 3:] - ctx.rtn[:, 3:], axis=1)
    state_tol, pos_tol, vel_tol = 1e-5, 0.05, 1e-4
    checks.append(make_check("burn_replay_state_consistency", bool(np.max(state_err) <= state_tol),
                             value=float(np.max(state_err)), limit=state_tol, tol=0.0,
                             worst_index=int(np.argmax(state_err)), units="ROE m",
                             detail="continuous replay from prescribed initial state using saved burns"))
    checks.append(make_check("burn_replay_position_consistency", bool(np.max(pos_err) <= pos_tol),
                             value=float(np.max(pos_err)), limit=pos_tol, tol=0.0,
                             worst_index=int(np.argmax(pos_err)), units="m"))
    checks.append(make_check("burn_replay_velocity_consistency", bool(np.max(vel_err) <= vel_tol),
                             value=float(np.max(vel_err)), limit=vel_tol, tol=0.0,
                             worst_index=int(np.argmax(vel_err)), units="m/s"))
    return checks

```

## Run 5

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran **`overtake_midplane_22m`**. The solver status is `optimal` (9 iterations), and validation is **PASS**.

The constraint enforces `N ≥ 22 m` at every node from `floor((n−1)/3)` through `ceil(2(n−1)/3)`, inclusive. I chose the `+N` side because the request allows either side. The chaser starts 100 m behind and ends 100 m ahead along-track, representing the overtake.

Checks:

- `middle_third_positive_N_offset`: PASS; worst value 22 m at step 24.
- `terminal_ahead_along_track`: PASS; 100 m at the terminal step.
- `scenario_keep_out`: PASS; closest checked node is 23.6135 m from the target.
- `scenario_keep_out_between_nodes`: informational; passes.

Scenario parameters and constraints are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v06/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/overtake_midplane_22m). The final run is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v06/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/overtake_midplane_22m/runs/overtake_midplane_22m__out_of_plane_min_m-22/1), with its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-11-batch-[run]-v06/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/overtake_midplane_22m-runs-overtake_midplane_22m__out_of_plane_min_m-22-1/dashboard.html).
```

`constraint_candidate_template_overtake_midplane_22m.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        margin = float(p.get("out_of_plane_min_m", 22.0))
        start = int(np.floor((self.n_time - 1) / 3))
        end = int(np.ceil(2 * (self.n_time - 1) / 3))
        # Select +N as the requested side; this is a hard convex halfspace at each node.
        return [{
            "type": "convex",
            "label": "middle_third_positive_N_offset",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= margin],
        }]

```

`validation_overtake_midplane_22m.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.floor((ctx.n_time - 1) / 3))
    end = int(np.ceil(2 * (ctx.n_time - 1) / 3))
    active = np.arange(start, end + 1)
    checks = [threshold_check(
        "middle_third_positive_N_offset", ctx.pos[:, 2],
        float(p.get("out_of_plane_min_m", 22.0)), kind="min", tol=1e-3,
        active=active, units="m")]
    # Overtake is represented by the prescribed pass-by terminal state (+T).
    checks.append(threshold_check(
        "terminal_ahead_along_track", ctx.pos[:, 1], 99.0, kind="min", tol=1e-3,
        active=[ctx.n_time - 1], units="m"))
    return checks

```

## Run 6

Request:

> Because plume impingement and sensor glare are concerns near the target, the chaser must remain outside a 40 m keep-out sphere around it until the last 15% of the trajectory, after which it should dock inside a 12 degree cone behind the target (around the negative along-track direction), with that approach starting at least 35 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 7

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Keep the radial and cross-track offsets within 0.75 m of the along-track axis whenever the chaser is within 20 m of the target, and bring the chaser in to dock with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Flight, we need a plan where the chaser holds at least 25 m behind the target until the midpoint of the trajectory, and after that the chaser goes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Could you please plan a docking in which the chaser never backs away after it comes inside 55 m of the target, so that the range decreases from each node to the next?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 11

Request:

> Trajectory planner, we have two debris fragments sitting roughly 15 m ahead of and behind the target along-track, so route the pass to hold at least 10 m from each of them and bring the vehicle to rest 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Flight, we need the plan to hold a minimum of 38 minutes between burns so the thruster can cool, and to end up 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 15

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Could you please plan a trajectory in which the chaser passes the target while staying outside an ellipsoidal keep-out zone centered on the target, with semi-axes of 50 m, 6 m, and 6 m and the long axis tilted 25 degrees from the along-track direction toward the radial direction?

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal
