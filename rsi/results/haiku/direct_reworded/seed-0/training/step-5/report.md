# Report

0 failed runs and 20 passing runs, 17 of them shown short.

## Run 1

Request:

> We're staging a close approach in which the chaser needs to end up 50 m ahead of the target, and its thrusters may fire only during the first 9% and the final 9% of the trajectory, with a coast phase in the middle.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `ahead50_coast9pct` solved to optimal and passes every check. It is marked as the final run.

**Result**
- Solve status: `optimal` (1 iteration), validation **PASS**.
- `no_thrust_coast`: worst 4.6e-14 m/s over coast nodes 7–67 (limit 0, tolerance 1e-6 m/s). PASS.
- `final_state_50m_ahead`: worst 3.3e-6 m against the 1e-3 m tolerance. PASS.
- `scenario_keep_out` (automatic, 5 m until 80%): closest approach 6.04 m at node 50. PASS.
- `scenario_keep_out_between_nodes` (informational): satisfied.
- The burns in the trajectory file are at node 0 (1.98 mm/s) and node 73 (1.97 mm/s). Both fall in the allowed windows, and the coast is exactly zero.

**Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_coast9pct/runs/ahead50_coast9pct__params-343fc2b96a/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50_coast9pct-runs-ahead50_coast9pct__params-343fc2b96a-1/dashboard.html`

**Constraint math**
- `no_thrust_coast` (convex): `a[t] = 0` for nodes 7–67, where `a` is the delta-v in RTN (m/s).

**Decisions I made (no one was available to confirm)**
- **Start state:** kept the default `[0, -100, 0, 0, 0, 0]`, since you did not give one.
- **End state:** `[0, 50, 0, 0, 0, 0]`, replacing the 100 m default. I read "ahead" as +T, matching the skill's convention. This is the ROE δλ = 50 m convention, so I did not separately check the RTN position at the end.
- **Burn windows:** fraction is `idx/(n_time-1)` with `n_time = 75`. Burns are allowed at nodes with fraction ≤ 0.09 (nodes 0–6) and ≥ 0.91 (nodes 68–74). Boundary nodes count as burn nodes, so the coast is nodes 7–67.
- **Tolerances:** chosen before solving. 1e-6 m/s for no-thrust, 1e-3 m for the terminal state.
- **Scenario-wide keep-out:** left at its default (5 m until 80%). I did not change it.

**Files:** `case_params.json`, `constraint_candidate_template_ahead50_coast9pct.py`, `validation_ahead50_coast9pct.py`, `plotting_ahead50_coast9pct.py`, `plot_config_ahead50_coast9pct.py`, and `README.md`, all in the scenario folder above. I did not commit anything, and I did not use git in this run.
```

`constraint_candidate_template_ahead50_coast9pct.py`:

```python
"""Scenario SCP file: no thrust during the coast (node fraction strictly between 9% and 91%).

Node time fraction is idx / (n_time - 1). Burns are allowed at nodes with fraction <= 0.09
(first 9%) and fraction >= 0.91 (final 9%); boundary nodes belong to the burn windows.
Coast (forbidden) nodes: 0.09 < idx/(n_time-1) < 0.91.
Axes: action a = [R, T, N] delta-v in m/s.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        f0 = float(p.get("burn_window_start_frac", 0.09))
        f1 = float(p.get("burn_window_end_frac", 0.91))
        n = self.n_time
        coast_idx = [i for i in range(n) if f0 < i / (n - 1) < f1]

        return [
            {
                # Convex: a[t] = 0 at every coast node (zero delta-v in the middle of the trajectory).
                "type": "convex",
                "label": "no_thrust_coast",
                "trigger_condition": {"type": "indices", "indices": coast_idx},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_ahead50_coast9pct.py`:

```python
"""Validation: no delta-v in the coast (node fraction strictly between 9% and 91%), and the terminal state.

Computed independently of the constraint: fraction = idx / (n_time - 1), delta-v magnitude from ctx.a.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    f0 = float(p.get("burn_window_start_frac", 0.09))
    f1 = float(p.get("burn_window_end_frac", 0.91))
    tol = float(p.get("no_thrust_tol_mps", 1e-6))
    tol_state = float(p.get("final_state_tol_m", 1e-3))

    n = ctx.n_time
    frac = np.arange(n) / (n - 1)
    coast_mask = (frac > f0) & (frac < f1)
    dv_mag = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)

    checks = []
    checks.append(threshold_check(
        "no_thrust_coast", dv_mag, 0.0, kind="max", tol=tol, active=coast_mask, units="m/s",
        detail=f"coast nodes {int(np.flatnonzero(coast_mask)[0])}..{int(np.flatnonzero(coast_mask)[-1])}"
               f" (fraction in ({f0:g}, {f1:g}))",
    ))

    # Terminal state: the chaser ends 50 m ahead of the target (ROE delta-lambda = 50 m, others 0).
    target_final = np.asarray(p.get("default_final_state_roe", [0.0, 50.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    err = float(np.max(np.abs(np.asarray(ctx.s[-1], dtype=float) - target_final)))
    checks.append(make_check(
        "final_state_50m_ahead", passed=bool(err <= tol_state), value=err, limit=0.0, tol=tol_state,
        worst_index=n - 1, units="m",
        detail=f"max |s[end] - {target_final.tolist()}|",
    ))
    return checks

```

## Run 2

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The constraint is written, the scenario ran, and the run passes validation. It is marked as the final run.

**Result: PASS** (solver optimal, 14 iterations)

| Check | Result |
|---|---|
| `crosstrack_clearance_12m` | worst 12 m at step 25 (limit 12, tol 0.001). Active at the limit, as expected |
| `pass_target_along_track_in_window` | T = −34.86 m at step 25, T = +35.44 m at step 49, so T crosses zero inside the window |
| `pass_radial_offset_at_mid_window` (informational) | R = 2.67 m, T = −26.58 m, N = 12 m at node 37 |
| `scenario_keep_out` (runtime) | worst 18.4 m at step 44 (limit 5 m) |

**Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/crosstrack_clearance_midpass/runs/crosstrack_clearance_midpass__crosstrack_min_m-12__tol_m-0.001/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/crosstrack_clearance_midpass-runs-crosstrack_clearance_midpas-bb36d8c94a/dashboard.html`

**Mode:** create-new, label `crosstrack_clearance_midpass`. The repo had no existing scenarios, so nothing was cloned.

**Math (RTN, index 0 = R, 1 = T, 2 = N):**
1. Convex clearance: N(k) ≥ 12 m for every node k in the window.
2. Convex pass: T(k_first) ≤ 0 and T(k_last) ≥ 0. By continuity the chaser crosses T = 0 between those nodes, inside the window.

**Choices I made (no one was available to confirm):**
- **Window:** "middle third" is nodes with 1/3 ≤ k/(n_time−1) ≤ 2/3, inclusive, using integer arithmetic. With n_time = 75 that is nodes 25 to 49.
- **"Pass the target":** read as crossing the target's along-track position inside the window while staying at N ≥ 12 m, i.e. a fly-by above the target. The radial offset at the pass is not constrained; it is reported as informational.
- **Parameters:** `crosstrack_min_m = 12.0` and `tol_m = 0.001` in `case_params.json`. The tolerance was chosen before the run and not changed.
- **States:** the default initial state [0, −100, 0, 0, 0, 0] and default final state [0, 100, 0, 0, 0, 0] were kept. The final state is a pass-by, consistent with the crossing.
- **Scenario-wide keep-out:** untouched. The 12 m clearance is my own constraint, not a change to `scenario_koz_*`.
- **Dashboard overlay:** I drew the window only. I left out a half-space overlay because the dashboard half-space has no window key, so it would have shaded the whole trajectory.

**Files:** under `OCP Gen Results/rpod-constraint-integration/scenarios/crosstrack_clearance_midpass/`: the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`. Nothing under `.claude/` or the shared runtime was changed. Git was not used.
```

`constraint_candidate_template_crosstrack_clearance_midpass.py`:

```python
"""Scenario SCP file: cross-track clearance over the middle third, and a pass of the target there.

RTN state order (psi[t] @ s[t]): R = index 0, T (along-track) = index 1, N (cross-track, orbit normal) = index 2.
Window: nodes k with k/(n_time-1) in [1/3, 2/3] (inclusive), computed with integer arithmetic.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def middle_third_window(n_time):
    """Inclusive node window with 1/3 <= k/(n_time-1) <= 2/3, integer arithmetic (no float rounding)."""
    m = n_time - 1
    start = -(-m // 3)      # ceil(m/3)
    end = (2 * m) // 3      # floor(2m/3)
    return start, end


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        start, end = middle_third_window(n)
        d_min = float(p.get("crosstrack_min_m", 12.0))  # N >= d_min [m]

        return [
            {
                # N(t) >= 12 m for every node in the middle third (linear in s, so convex)
                "type": "convex",
                "label": "crosstrack_clearance_12m",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= d_min],
            },
            {
                # The chaser crosses the target's along-track position inside the window:
                # T(first window node) <= 0 and T(last window node) >= 0. By continuity of the
                # trajectory, T = 0 is crossed between these nodes, i.e. inside the window.
                "type": "convex",
                "label": "pass_target_along_track_in_window",
                "trigger_condition": {"type": "indices", "indices": [start, end]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0] if t == start
                else [(self.psi[t] @ self.s[t])[1] >= 0.0],
            },
        ]

```

`validation_crosstrack_clearance_midpass.py`:

```python
"""Validation: cross-track clearance (N >= 12 m) over the middle third, and the along-track pass.

Computed independently from named columns of ctx.pos (R = pos[:,0], T = pos[:,1], N = pos[:,2]).
Window: nodes k with k/(n_time-1) in [1/3, 2/3], inclusive (integer arithmetic).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _middle_third_window(n_time):
    m = n_time - 1
    return -(-m // 3), (2 * m) // 3


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time
    start, end = _middle_third_window(n)
    window = np.arange(start, end + 1)

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]

    d_min = float(p.get("crosstrack_min_m", 12.0))
    tol = float(p.get("tol_m", 1e-3))

    # 1. Cross-track clearance: N >= d_min at every node of the middle third.
    checks.append(threshold_check("crosstrack_clearance_12m", N, d_min, kind="min", tol=tol,
                                  active=window, units="m"))

    # 2. Pass of the target: T(first window node) <= 0 and T(last window node) >= 0 (same form as the
    #    constraint's endpoints, evaluated from the position columns).
    t_first, t_last = T[start], T[end]
    passed = bool(t_first <= tol and t_last >= -tol)
    checks.append(make_check("pass_target_along_track_in_window", passed,
                             value=float(t_last - t_first), limit=0.0, tol=tol,
                             worst_index=int(end if t_last < -tol else start), units="m",
                             detail=f"T at first window node {t_first:.4g} m (k={start}), "
                                    f"T at last window node {t_last:.4g} m (k={end})"))

    # 3. Informational: radial offset at the window's middle node (how close the pass is in R).
    k_mid = (start + end) // 2
    checks.append(make_check("pass_radial_offset_at_mid_window", True, value=float(R[k_mid]),
                             units="m", informational=True,
                             detail=f"R = {R[k_mid]:.4g} m, T = {T[k_mid]:.4g} m, N = {N[k_mid]:.4g} m at node {k_mid}"))

    return checks

```

## Run 3

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario solved to optimal, and validation PASSES on the final run (`hold70-v1`).

**Result:** The chaser goes from −100 m to about 68 m ahead of the target by node 29 (1.96 orbits), holds within 1–3.5 m of the 70 m point through node 44 (2.97 orbits), and returns to the starting position at node 74 (5.0 orbits). The total delta-v is about 0.020 m/s.

**Checks:**
- `hold_near_70m_ahead`: PASS. Worst distance from the 70 m point is 3.54 m at step 43, within the 5 m radius (limit 5 m, tol 0.01 m).
- `return_to_start_at_end`: PASS. Final node is 3e-9 m from node 0.
- `scenario_keep_out`: PASS. Worst distance is 13.7 m against the 5 m requirement.

**Decisions I made (no one was available to ask):**
- **Frame:** "Ahead" is +T (along-track, index 1). The waypoint is `[R, T, N] = [0, 70, 0]` m.
- **Arrival:** "By the end of the second orbit" means node 29, the last node at or before 2 orbits (fraction 0.4 of 74).
- **Hold:** "About one orbit" runs from node 29 to node 44 (fraction 0.6), roughly one orbit.
- **"Near":** a 5 m radius around the waypoint, a convex constraint on nodes 29–44. The validator checks it against an independent distance computed from the position columns.
- **Return:** I set `default_final_state_roe` to the start state `[0, -100, 0, 0, 0, 0]`, since "home" means the start position. This is the one place I changed a default, and it is the only thing that enforces the return.
- **Start state:** unchanged from the default.
- **Probe:** Before the solve, I checked that a point at +70 m passes the hold check and a point at −70 m fails it.

**Files:** Scenario is `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_70m_ahead_hold/` (SCP, validation, plotting, plot-config, `case_params.json`, README). Run folder is `runs/chaser_70m_ahead_hold__params-2fd4abbf5f/hold70-v1/`, marked final. Dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/chaser_70m_ahead_hold-runs-chaser_70m_ahead_hold__params-2fd4-5097cf88f5/dashboard.html`.

I did not commit anything, since git is blocked in this run. The `OCP Gen Results/` output is untracked in the worktree.
```

`constraint_candidate_template_chaser_70m_ahead_hold.py`:

```python
"""Scenario SCP file: chaser arrives near a point 70 m ahead of the target, holds it for about one orbit.

RTN frame, target at the origin: R = index 0, T (along-track, ahead = +T) = index 1, N = index 2.
Waypoint [R, T, N] = [0, 70, 0] m  (70 m ahead = +T = index 1).

Node window (n_time = 75 nodes over 5 orbits, node fraction = idx / (n_time - 1)):
  arrive_idx = floor(arrive_by_frac * (n_time - 1))  -> end of orbit 2 (inclusive, "by")
  hold_end_idx = floor(hold_end_frac * (n_time - 1)) -> end of orbit 3 (about one orbit of holding)
The return to the start position is the terminal state (default_final_state_roe in case_params.json).
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


def window_idx(n_time, p):
    """Inclusive node window [arrive_idx, hold_end_idx] from the fraction parameters."""
    arrive = int(np.floor(float(p.get("arrive_by_frac", 0.4)) * (n_time - 1) + 1e-9))
    hold_end = int(np.floor(float(p.get("hold_end_frac", 0.6)) * (n_time - 1) + 1e-9))
    return arrive, hold_end


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        ahead = float(p.get("waypoint_ahead_m", 70.0))
        tol_m = float(p.get("waypoint_tol_m", 5.0))
        waypoint = np.array([0.0, ahead, 0.0])  # [R, T, N] in m
        i0, i1 = window_idx(self.n_time, p)
        return [
            {
                "type": "convex",
                "label": "hold_near_70m_ahead",
                # Convex ball (inside): |r - waypoint| <= tol_m at every node from arrival to end of hold.
                "trigger_condition": {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - waypoint) <= tol_m],
            },
        ]

```

`validation_chaser_70m_ahead_hold.py`:

```python
"""Validation: distance to the 70 m-ahead point over the arrival/hold window, and return to the start at the end.

Computed independently from the RTN position columns (R = pos[:,0], T = pos[:,1], N = pos[:,2]),
not from the solver expression. Ahead = +T.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def window_idx(n_time, p):
    arrive = int(np.floor(float(p.get("arrive_by_frac", 0.4)) * (n_time - 1) + 1e-9))
    hold_end = int(np.floor(float(p.get("hold_end_frac", 0.6)) * (n_time - 1) + 1e-9))
    return arrive, hold_end


def run_all_validations(ctx):
    p = ctx.params
    ahead = float(p.get("waypoint_ahead_m", 70.0))
    tol_m = float(p.get("waypoint_tol_m", 5.0))
    check_tol = float(p.get("check_tol_m", 0.01))

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]
    dist_wp = np.sqrt(R ** 2 + (T - ahead) ** 2 + N ** 2)

    i0, i1 = window_idx(ctx.n_time, p)
    window = np.arange(i0, i1 + 1)
    checks = [
        threshold_check("hold_near_70m_ahead", dist_wp, tol_m, kind="max", tol=check_tol,
                        active=window, units="m"),
    ]

    # Return: the final node must be back at the starting RTN position (node 0).
    dist_home_end = float(np.linalg.norm(ctx.pos[-1] - ctx.pos[0]))
    checks.append(make_check(
        "return_to_start_at_end",
        passed=dist_home_end <= check_tol,
        value=dist_home_end,
        limit=0.0,
        tol=check_tol,
        worst_index=int(ctx.n_time - 1),
        units="m",
        detail=f"final-node distance to node-0 RTN position; arrive node {i0}, hold end node {i1}",
    ))
    return checks

```

## Run 4

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 5

Request:

> Because the thruster has to cool down after every burn, it can't fire again for about 65 minutes afterward, so plan the approach around that and finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Chaser circles target, 10 m to 20 m distance, middle third of trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 10

Request:

> Flight, we need a docking plan where, once the chaser is inside 15 m of range, the line from the target to the chaser is held to no more than 10 degrees off the direction ahead of the target, meaning the positive along-track direction.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Keep the chaser inside the target's forward-facing camera view, a 20 degree half-angle cone about the along-track axis ahead of the target, from around 40 m in all the way to docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 12

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Could you please plan a trajectory that ends 50 m ahead of the target and uses no more than 14% of your total delta-v after 50% of the way through the trajectory? Thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Our chaser is closing in on its target for a proximity operation, and we want it to finish 50 m ahead of the target while leaving at least 25 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Consecutive burns must never be less than 25 minutes apart, and the trajectory should end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 19

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 20

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
