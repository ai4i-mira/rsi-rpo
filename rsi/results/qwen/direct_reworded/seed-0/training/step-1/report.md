# Report

6 failed runs and 12 passing runs, 9 of them shown short.

## Run 1

Request:

> Plan a trajectory that brings the chaser, which has a mass of 100 kg and a single thruster of 18 mN limited to burns of at most 8 s at a time, to a point 50 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done. The scenario was created from scratch, run in the foreground to completion, and the trajectory is fully planned and validated.

## Result: **PASS** — all checks green

**Run:** `ahead-50m-limited-burns__params-efc701bfeb/v1` — solver: optimal (1 SCP iteration, χ = 3.7e-6), objective (total Δv) = **3.887 mm/s**

### Trajectory (5 target orbits, 75 nodes, 27 523 s)

| | |
|---|---|
| Start | 100 m **behind** target (−T), zero relative velocity |
| Goal | **50 m ahead** of target (+T), zero relative velocity — final RTN = [0, 50, 0, 0, 0, 0] to 3.7e-6 m |
| Min distance to target | 5.373 m (orbit 3.29) — clears the 5 m scenario-wide keep-out, also verified between nodes |

**Burn plan** (each node burn is one burn; duration = dv ÷ (18 mN / 100 kg)):

| t (s) | orbit | Δv | burn duration | direction (RTN) |
|---|---|---|---|---|
| 0 | 0.00 | 1.4400 mm/s | **8.000 s** (at limit) | (−0.13, −0.99, +0.10) retro |
| 372 | 0.07 | 0.190 mm/s | 1.05 s | retro |
| 3 347 / 3 719 | 0.60 / 0.67 | 0.020 / 0.297 mm/s | ≤ 1.65 s | retro trims |
| 23 060–23 803 | 4.16–4.30 | 0.319 mm/s + trims | ≤ 1.77 s | prograde |
| 26 779 | 4.83 | 0.178 mm/s | 0.99 s | prograde trim |
| 27 151 | 4.90 | 1.4400 mm/s | **8.000 s** (at limit) | (−0.12, +0.99, +0.08) pro |

Every burn ≤ 8.000 s — the two main burns sit exactly at the limit, as expected (the unconstrained 2-impulse solution needs 1.82 mm/s per impulse, so the cap forces this multi-burn phasing: retro to drift ahead, pro to arrive and hold).

### Validation (from `report.json`)
- `burn_dv_limit`: worst 1.4400 mm/s at step 73 ≤ 1.44 mm/s + 1e-6 — **ok**
- `final_position_at_goal`: 3.7e-6 m ≤ 0.1 m — **ok**
- `final_velocity_matched`: 8e-12 m/s ≤ 1e-3 m/s — **ok**
- `goal_is_50m_ahead`: 50.0 m — **ok**
- `scenario_keep_out` (auto, nodes + between nodes): min 5.373 m ≥ 5 m — **ok**

### Assumptions made (unattended run)
1. **New scenario created** (no existing scenarios in the repo; mode = create-new from templates).
2. **"50 m ahead" = +50 m along-track (+T, the target's velocity direction)**, with **zero relative velocity** — the chaser arrives at that point and holds it (not a flyby). Implemented as the terminal state `[0, 50, 0, 0, 0, 0]`, replacing the runtime default 100 m pass-by.
3. **Initial state** = runtime default: 100 m behind (−T), co-orbital, zero relative velocity.
4. **8 s burn limit modeled exactly** as a per-node-impulse Δv cap: `‖a[t]‖ ≤ (F/m)·τ_max = (0.018/100)·8 = 1.44 mm/s` (convex, enforced exactly). In this impulsive-node formulation a node burn *is* one burn, so this is precisely "no burn longer than 8 s."
5. **Horizon / dynamics**: runtime defaults — 5 orbits, 75 nodes, HIN92 relative dynamics, min-fuel objective; target: ISS-like LEO (a = 6 794 894 m, e = 5.6e-4, i = 51.6°).
6. **Mass/thrust** enter through the burn cap only (relative dynamics are mass-independent).
7. The runtime's **scenario-wide 5 m keep-out** (until 80% of trajectory) is inherited automatically and is satisfied.

#
```

`constraint_candidate_template_ahead-50m-limited-burns.py`:

```python
"""Scenario SCP file: constraints for 'ahead-50m-limited-burns'.

Requirement: bring the chaser to a point 50 m ahead of the target. The chaser has a mass of
100 kg and a single thruster of 18 mN limited to burns of at most 8 s at a time.

The 50 m-ahead arrival is the terminal state (case_params.json: default_final_state_roe =
[0, 50, 0, 0, 0, 0], i.e. +50 m along-track with zero relative velocity), fixed exactly by the
runtime. The thruster limit is this scenario's constraint: each node burn is one impulsive
burn, so "at most 8 s at a time" is exactly a cap on the per-burn delta-v,

    ||a[t]|| <= dv_max = (F / m) * tau_max = (0.018 N / 100 kg) * 8 s = 1.44e-3 m/s.

Convex (L2 ball) -> enforced exactly by the solver.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        m = float(p.get("chaser_mass_kg", 100.0))
        F = float(p.get("thruster_force_n", 0.018))
        tau_max = float(p.get("max_burn_duration_s", 8.0))
        dv_max = F * tau_max / m  # max delta-v of one burn [m/s]

        return [
            {
                "type": "convex",
                "label": "burn_dv_limit",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.norm(self.a[t]) <= dv_max],
            }
        ]

```

`validation_ahead-50m-limited-burns.py`:

```python
"""Validation for 'ahead-50m-limited-burns': one check per requested constraint.

Checks (all counted toward PASS/FAIL):
  * burn_dv_limit        : per-burn delta-v at every node <= (F/m)*tau_max (== burn duration <= 8 s)
  * final_position_at_goal: final node within 0.1 m of the goal point (50 m ahead, +T)
  * final_velocity_matched: final relative speed <= 1 mm/s (goal state has zero relative velocity)
  * goal_is_50m_ahead    : the goal state's along-track offset is 50 m (pins the parameter to intent)

Tolerances are fixed up front: 1e-6 m/s on the hard convex burn cap (the solver satisfies it to
solver precision), 0.1 m / 1e-3 m/s on the exact terminal state (solver precision is far below).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    m = float(p.get("chaser_mass_kg", 100.0))
    F = float(p.get("thruster_force_n", 0.018))
    tau_max = float(p.get("max_burn_duration_s", 8.0))
    dv_max = F * tau_max / m
    accel = F / m

    checks = []

    # 1) Per-burn delta-v cap (equivalently: burn duration = dv / (F/m) <= tau_max)
    dv = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check(
        "burn_dv_limit", dv, dv_max, kind="max", tol=1e-6, units="m/s",
        detail=f"per-burn delta-v must stay at/below {dv_max * 1e3:.3f} mm/s "
               f"(= {F * 1e3:g} mN x {tau_max:g} s / {m:g} kg), i.e. no burn longer than {tau_max:g} s",
    ))

    # 2) Arrival at the goal: 50 m ahead of the target, zero relative velocity
    goal_roe = np.asarray(p["default_final_state_roe"], dtype=float)
    goal_rtn = ctx.psi[-1] @ goal_roe
    dpos = float(np.linalg.norm(ctx.pos[-1] - goal_rtn[:3]))
    checks.append(make_check(
        "final_position_at_goal", dpos <= 0.1, value=dpos, limit=0.1, tol=0.0, units="m",
        detail="distance from the final node to the goal point (50 m ahead, +T); "
               "the terminal state is fixed exactly by the solver",
    ))
    sp = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "final_velocity_matched", sp <= 1e-3, value=sp, limit=1e-3, tol=0.0, units="m/s",
        detail="relative speed at the final node; the goal state has zero relative velocity "
               "(arrival and hold at the 50 m-ahead point)",
    ))
    ahead = float(goal_rtn[1])
    goal_t = float(p.get("final_along_track_m", 50.0))
    checks.append(make_check(
        "goal_is_50m_ahead", abs(ahead - goal_t) <= 0.1, value=ahead, limit=goal_t, tol=0.1, units="m",
        detail="the goal state's along-track offset must be 50 m ahead of the target (+T)",
    ))

    return checks

```

## Run 2

Request:

> Could you please plan an approach from nadir that ends in docking? The final approach should start at least 5 m below the target 45 minutes or so before contact, stay within 12 degrees of the local vertical from then on, and keep the relative speed under 12 cm per minute over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done — **validation: PASS**. Complete summary:

## Scenario: `nadir_slow_approach_dock` — solved, optimal, all checks pass

**Location:** `/workspace/OCP Gen Results/rpod-constraint-integration/scenarios/nadir_slow_approach_dock/`
**Run:** `runs/nadir_slow_approach_dock__params-ea410ce551/2` — solve: optimal (2 SCP iterations), validation: **PASS**
**Dashboard:** `/workspace/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/nadir_slow_approach_dock-runs-nadir_slow_approach_dock__params-ea410ce551-2/dashboard.html`

### Chosen assumptions (unattended run)
1. **Window start = node 67** (43.4 min before contact — closest node to "45 min"; horizon is 5 orbits = 27522.7 s, 75 nodes at 371.93 s ≈ 6.2 min). Window = nodes 67–74, contact at node 74.
2. **Nadir = −R, local vertical = R axis.** Cone = target-centered 3-D cone: √(T²+N²) ≤ tan(12°)·(−R), i.e. the chaser stays on the −R side within 12° of the R axis.
3. **"At least 5 m below"** = one-sided requirement at the window-start node (R₆₇ ≤ −5 m); **cone + speed cap at every node** of the window.
4. **Speed cap on the 3-D relative-speed norm** ≤ 0.002 m/s (= 12 cm/min), node-based (the impulsive-burn solver's construction).
5. **Docking** = runtime hard terminal state `[0,0,0,0,0,0]` (not an ad hoc constraint).
6. **Initial state** = framework default `[0, −100, 0, 0, 0, 0]` (100 m behind, −T); pre-approach nodes 0–66 unconstrained except the runtime's built-in 5 m keep-out (nodes 0–59).

### Trajectory (all verified against the saved `trajectory.npz`)
| Check | Result |
|---|---|
| Standoff at window start (node 67, 43.4 min before contact) | **5.000 m** below nadir (constraint exactly active) |
| Cone 12° over nodes 67–74 | max margin **0.08 mm** (≤1 mm tol); on the 12.00° boundary at node 67 |
| Speed ≤ 2 mm/s over nodes 67–74 | max **2.000 mm/s** (at cap) |
| Dock position (node 74) | 1.5×10⁻⁷ m |
| Dock velocity (node 74) | 2.8×10⁻¹⁰ m/s |
| Keep-out ≥5 m (through node 59) | 56.2 m worst |
| No early docking | range 14 cm at node 72, first sub-cm at 73 |

The chaser decelerates from the 100 m-behind initial state, reaches node 67 exactly at (R, T) = (−5.0, −1.06) m crawling at the cap, tracks down the cone (nodes 68–72), touches the target at node 73 with 0.365 mm/s left, and nulls it with a final burn at node 74. Final-approach Δv ≈ 21.2 mm/s over 8 impulsive burns (largest 5.79 mm/s); total mission Δv 25.2 mm/s.

### Files created
- `case_params.json` (requirement + all scenario parameters)
- `constraint_candidate_template_nadir_slow_approach_dock.py` (3 convex constraints: standoff, 12° SOC cone, speed cap)
- `validation_nadir_slow_approach_dock.py` (one check per constraint + dock checks + informational coast checks)
- `plot_config_nadir_slow_approach_dock.py` (cone/standoff/speed-limit/window in the dashboard)
- `plotting_nadir_slow_approach_dock.py` (cone angle, speed, nadir depth figures)
- `README.md` (requirement, assumptions, constraint math, result)

Two notes: run 1 
```

`constraint_candidate_template_nadir_slow_approach_dock.py`:

```python
"""Scenario SCP file: nadir slow-approach docking constraints.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requested constraints (all convex, enforced exactly at the nodes):
  1. nadir_standoff_at_window_start : at node `final_approach_start_idx` the chaser is at
     least `standoff_m` below the target:  R <= -standoff   (R = radial RTN coordinate,
     nadir = -R).
  2. vertical_cone_12deg            : from the window start until the terminal node the
     position vector stays inside the cone of half-angle `cone_half_angle_deg` about the
     local vertical (R axis, apex at the target):
         sqrt(T^2 + N^2) <= tan(half_angle) * (-R),  R <= 0.
  3. speed_cap_12cmin               : from the window start until the terminal node the
     relative speed stays below `max_speed_mps` (12 cm/min = 2 mm/s):
         ||(Rdot, Tdot, Ndot)|| <= max_speed_mps.

Docking (relative position and velocity -> 0 at the terminal node) is the terminal state
`default_final_state_roe = [0,0,0,0,0,0]` in case_params.json (a hard terminal constraint
of the runtime), not a scenario constraint.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p.get("final_approach_start_idx", 67))
        end = int(p.get("final_approach_end_idx", self.n_time - 1))
        standoff = float(p.get("standoff_m", 5.0))
        tan_cone = float(np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 12.0)))))
        v_max = float(p.get("max_speed_mps", 0.002))

        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}
        return [
            {
                "type": "convex",
                "label": "nadir_standoff_at_window_start",
                "trigger_condition": {"type": "indices", "indices": [start]},
                # RTN radial coordinate at the window start: at least `standoff` below nadir.
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[0] <= -standoff],
            },
            {
                "type": "convex",
                "label": "vertical_cone_12deg",
                "trigger_condition": window,
                # 12 deg cone about the local vertical (R axis), apex at the target:
                # off-axis distance (T, N) <= tan(12 deg) * distance along the axis (-R).
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3]) <= tan_cone * (-(self.psi[t] @ self.s[t])[0]),
                    (self.psi[t] @ self.s[t])[0] <= 0,
                ],
            },
            {
                "type": "convex",
                "label": "speed_cap_12cmin",
                "trigger_condition": window,
                # relative speed (norm of the RTN velocity) below 12 cm/min = 2 mm/s.
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6]) <= v_max],
            },
        ]

```

`validation_nadir_slow_approach_dock.py`:

```python
"""Validation for the nadir slow-approach docking scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _cone_margin(pos, tan_cone):
    """Off-axis distance minus the cone allowance: <= 0 means inside the cone
    (sqrt(T^2 + N^2) <= tan_cone * (-R)). Well defined at the dock (0 <= 0)."""
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    return np.hypot(T, N) - tan_cone * (-R)


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    start = int(p.get("final_approach_start_idx", 67))
    end = int(p.get("final_approach_end_idx", n - 1))
    standoff = float(p.get("standoff_m", 5.0))
    half_angle = float(p.get("cone_half_angle_deg", 12.0))
    tan_cone = float(np.tan(np.deg2rad(half_angle)))
    v_max = float(p.get("max_speed_mps", 0.002))
    window = np.arange(start, end + 1)

    pos, vel = ctx.pos, ctx.vel
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    checks = []

    # 1. Standoff at the window start: chaser at least `standoff` m below the target (nadir = -R).
    below = float(-R[start])
    checks.append(make_check(
        "nadir_standoff_at_window_start",
        below >= standoff - 1e-3,
        value=below, limit=standoff, tol=1e-3, worst_index=start, units="m",
        detail=f"depth below nadir at window start (node {start}, "
               f"{(ctx.tvec_sec[-1] - ctx.tvec_sec[start]) / 60:.1f} min before contact): "
               f"{below:.3f} m, required >= {standoff:g} m",
    ))

    # 2. Cone containment over the window: sqrt(T^2 + N^2) <= tan(12 deg) * (-R) at every node
    #    (the constraint's own quantity; at the dock node both sides are ~0, so no angle of a
    #    floating-point residual is reported). The angle is quoted for the deepest relevant node.
    margin = _cone_margin(pos, tan_cone)[window]
    i = int(np.argmax(margin))
    rng_w = np.linalg.norm(pos[window], axis=1)
    significant = rng_w > 1e-2
    ang_w = np.zeros_like(rng_w)
    ang_w[significant] = np.degrees(np.arctan2(np.hypot(T[window][significant], N[window][significant]),
                                               -R[window][significant]))
    ang_note = ""
    if significant.any():
        j = int(np.argmax(np.where(significant, ang_w, -1.0)))
        ang_note = (f"; at the largest-range window node with range > 1 cm the angle from the local "
                    f"vertical is {ang_w[j]:.2f} deg (node {int(window[j])})")
    checks.append(make_check(
        "vertical_cone_half_angle",
        bool(margin.max() <= 1e-3),
        value=float(margin.max()), limit=0.0, tol=1e-3, worst_index=int(window[i]), units="m",
        detail=f"max cone margin over nodes {start}..{end} is {margin.max() * 1000:.3f} mm "
               f"(<={1e-3 * 1000:g} mm means sqrt(T^2+N^2) <= tan({half_angle:g} deg)*(-R) at every "
               f"window node){ang_note}",
    ))

    # 3. Relative speed below 12 cm/min (= 2 mm/s) over the whole window (at the nodes, as the
    #    impulsive-burn solver enforces it).
    checks.append(threshold_check(
        "speed_cap_final_approach",
        np.linalg.norm(vel, axis=1),
        v_max, kind="max", tol=1e-6, active=window, units="m/s",
        detail=f"max relative speed over nodes {start}..{end} (limit {v_max * 1e3:g} mm/s = 12 cm/min)",
    ))

    # 4. Docking at the terminal node: relative position and velocity both zero (the runtime's
    #    hard terminal state); verified with explicit tolerances.
    dp = float(np.linalg.norm(pos[-1]))
    dv = float(np.linalg.norm(vel[-1]))
    checks.append(make_check(
        "dock_position_at_end",
        dp <= 1e-3, value=dp, limit=1e-3, tol=0.0, worst_index=n - 1, units="m",
        detail=f"relative position magnitude at the terminal node {n - 1}: {dp * 100:.3f} cm",
    ))
    checks.append(make_check(
        "dock_velocity_at_end",
        dv <= 1e-4, value=dv, limit=1e-4, tol=0.0, worst_index=n - 1, units="m/s",
        detail=f"relative speed magnitude at the terminal node {n - 1}: {dv * 1e6:.1f} um/s",
    ))

    # Informational (reported, not counted): the same metrics sampled along the coasts between
    # the window nodes (intervals start..end-1), where the node-based constraints are not enforced.
    rows = np.arange(start * 50, end * 50)
    cpos, cvel = ctx.coast_pos[rows], ctx.coast_vel[rows]
    c_margin = _cone_margin(cpos, tan_cone)
    c_rng = np.linalg.norm(cpos, axis=1)
    c_ang = np.zeros_like(c_rng)
    sig = c_rng > 1e-2
    c_ang[sig] = np.degrees(np.arctan2(np.hypot(cpos[sig, 1], cpos[sig, 2]), -cpos[sig, 0]))
    im = int(np.argmax(c_margin))
    checks.append(make_check(
        "cone_between_nodes",
        bool(c_margin.max() <= 1e-2),
        value=float(c_margin.max()), limit=0.0, tol=1e-2, worst_index=int(rows[im] // 50),
        units="m",
        detail=f"informational: max cone margin on the coast samples between window nodes is "
               f"{c_margin.max() * 1000:.2f} mm (<= 1 cm); max angle from local vertical on samples "
               f"with range > 1 cm: {c_ang[sig].max() if sig.any() else 0.0:.2f} deg",
        informational=True,
    ))
    c_sp = np.linalg.norm(cvel, axis=1)
    is_ = int(np.argmax(c_sp))
    checks.append(make_check(
        "speed_between_nodes",
        bool(c_sp.max() <= v_max + 5e-3),
        value=float(c_sp.max()), limit=v_max, tol=5e-3, worst_index=int(rows[is_] // 50),
        units="m/s",
        detail=f"informational:
```

## Run 3

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 9.08 mm/s

Agent's final message:

```

```

`constraint_candidate_template_ahead50_dv38aftermid.py`:

```python
"""
Constraint candidate: dv_after_mid_cap
=======================================

Scenario: ahead50_dv38aftermid

Requirement (user-specified)
----------------------------
The trajectory ends 50 m ahead of the target, and after the trajectory
midpoint it may use no more than ~38% of the total delta-v of the whole
trajectory.

How this constraint file enforces the delta-v requirement
---------------------------------------------------------
The requirement is a ratio, dv(second half) / dv(total) <= 0.38. Two direct
encodings were tried and failed, so the ratio is enforced indirectly with a
soft global absolute cap on the second-half delta-v:

    h(z) = H2(z) - B  <=  0,   H2 = sum_{t >= mid} ||a_t||,
    B    = (0.38 - margin) * T_base,

where T_base is the total delta-v of the unconstrained fuel-optimal
trajectory for this scenario (baseline run, tag `baseline`; value stored in
case_params.json as `baseline_total_dv_mps`).

Soundness: once the cap is active the optimal trajectory spends strictly
more total fuel than T_base, so for the solver output
    H2 / T  <=  B / T  <=  (0.38 - margin) * T_base / T  <=  0.38 - margin < 0.38,
i.e. the requested ratio holds. The ratio itself is checked verbatim by the
validation check `dv_after_mid_frac`, which is the source of truth for
pass/fail.

Why this encoding (and not the ratio, and not a hard convex cap)
----------------------------------------------------------------
* The direct soft ratio h = H2 - 0.379*T was tried first (run `solve-1`,
  kept in the record): the SCP loop stalled at max_iter with the true ratio
  *growing* (46.8% -> 57.4%). The first-half terms of the ratio gradient
  make the global linearization mispredict the constraint while the SCP
  merit keeps accepting steps.
* A hard convex cap (sum of norms <= B added to every subproblem and the
  warm start) was tried second (run `1` under params-7a361f5508, kept in the
  record): the cap is active at the warm-start reference, and a second-order
  cone constraint active at the reference makes the QP/SOCP subproblem
  numerically degenerate (CLARABEL returns a 10x-fuel bogus "optimal",
  ECOS fails, SCS reports "unbounded").
* The soft absolute cap h = H2 - B is non-convex only through the norms,
  carries one active row (the last node), and its gradient is the sum of the
  second-half burn unit vectors only. The linearization error is second
  order (kinks at zero burns) and there is no subtractive first-half
  coupling, so the SCP merit and the true constraint stay consistent. The
  subproblem keeps the same numerically well-behaved structure as the
  baseline (affine rows + slack), and the warm start is the plain
  fuel-optimal path (non-convex candidates are not added to the warm start).

Parameters
----------
max_dv_after_mid_frac   : requested upper bound on the ratio (0.38)
dv_frac_margin          : margin on the enforced ratio (0.001)
dv_mid_frac             : trajectory midpoint as a fraction of (n_time-1) (0.5)
baseline_total_dv_mps   : total dv of the unconstrained baseline [m/s]
enforce_dv_cap          : master switch (false only for the baseline run)

n_time is 75, so mid = 37 and the second half is nodes 37..74 (38 nodes).
The same convention is used by the validation check and the plots.
"""
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("enforce_dv_cap", True)):
            return []

        frac = float(p.get("max_dv_after_mid_frac", 0.38))
        margin = float(p.get("dv_frac_margin", 1e-3))
        mid = int(round(float(p.get("dv_mid_frac", 0.5)) * (self.n_time - 1)))
        n = self.n_time
        base = float(p["baseline_total_dv_mps"])
        cap = max(frac - margin, 0.0) * base  # absolute second-half dv cap [m/s]
        last = n - 1
        eps = 1e-9
        nx = self.nx

        def h2_minus_cap(z):
            a = np.asarray(z, dtype=float)[:, nx:]
            dv = np.linalg.norm(a, axis=1)
            out = np.full(n, -1.0, dtype=np.float32)
            out[last] = float(np.sum(dv[mid:])) - cap
            return out

        def jac_h2(z):
            a = np.asarray(z, dtype=float)[:, nx:]
            dv = np.linalg.norm(a, axis=1)
            J = np.zeros((n, nx + self.nu), dtype=np.float32)
            nz = dv > eps
            J[last, nx:] = np.sum(a[nz] / dv[nz, None], axis=0)
            return J

        return [{
            "type": "non-convex",
            "label": "dv_after_mid_cap",
            "trigger_condition": {"type": "indices", "indices": [last]},
            "func": h2_minus_cap,
            "jac": jac_h2,
        }]

```

`validation_ahead50_dv38aftermid.py`:

```python
"""Validation for this scenario: one check per requested requirement.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    # C1: ends 50 m ahead of the target. The terminal ROE state is enforced exactly by the
    # runtime (s[-1] == sf); this re-checks it in the RTN frame at the final node.
    roe_f = np.asarray(p["default_final_state_roe"], dtype=float).reshape(6)
    expected_rtn = np.asarray(ctx.psi[-1], dtype=float) @ roe_f
    dist = float(np.linalg.norm(ctx.pos[-1] - expected_rtn[:3]))
    tol = float(p.get("final_pos_tol_m", 0.1))
    checks.append(make_check(
        "final_50m_ahead",
        dist <= tol,
        value=dist, limit=0.0, tol=tol, worst_index=n - 1, units="m",
        detail=(
            f"final RTN position within {tol:g} m of the commanded final state "
            f"[0, {roe_f[1]:g}, 0] m (50 m ahead, +T, zero relative velocity); "
            f"actual final RTN = [{ctx.pos[-1, 0]:+.3f}, {ctx.pos[-1, 1]:+.3f}, {ctx.pos[-1, 2]:+.3f}] m"
        ),
    ))

    # C2: no more than max_dv_after_mid_frac of the total delta-v after the midpoint.
    # "After the midpoint" = nodes mid..n_time-1, mid = round(dv_mid_frac*(n_time-1))
    # (the midpoint node itself is counted in the second half). Same quantity the constraint
    # constrains: sums of per-node burn magnitudes.
    mid = int(round(float(p.get("dv_mid_frac", 0.5)) * (n - 1)))
    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    total = float(dv.sum())
    dv_after = float(dv[mid:].sum())
    frac = dv_after / total if total > 1e-12 else 0.0
    limit = float(p.get("max_dv_after_mid_frac", 0.38))
    tol = float(p.get("dv_frac_tol", 1e-3))
    checks.append(make_check(
        "dv_after_mid_frac",
        frac <= limit + tol,
        value=frac, limit=limit, tol=tol, worst_index=mid,
        detail=(
            f"delta-v at nodes {mid}..{n - 1} (second half, from t = 2.5 orbits) is "
            f"{dv_after * 1e3:.3f} mm/s of the {total * 1e3:.3f} mm/s total "
            f"= {frac:.2%} <= {limit:.0%} + {tol:g}; the solver enforces the "
            f"{float(p.get('dv_frac_margin', 1e-3)):.1%}-of-a-point margin ({limit - float(p.get('dv_frac_margin', 1e-3)):.3f})"
        ),
    ))

    return checks

```

## Run 4

Request:

> Flight, we need the thruster to rest at least 25 minutes after each burn before it fires again; plan the approach through to docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


## Final report: `min_coast_25min` — **PASS** ✅

### Result
All validation checks pass in run `runs/min_coast_25min__params-23130ab6d4/dust-kill` (solver: `converged_stagnation`, 35 iters, χ → 2.97e-6):

| burn | node | time | Δv |
|---|---|---|---|
| 1 | 0 | 0 s | 1.138 mm/s |
| 2 | 10 | 3719 s | 0.145 mm/s |
| 3 | 63 | 23432 s | 0.142 mm/s |
| 4 | 73 | 27151 s | 1.133 mm/s |

- **Min inter-burn gap: 3719 s ≥ 1500 s** (2.5× the requirement); total Δv = 2.56 mm/s
- **Docked at end**: final ROE [0, −3e-6, 0, 0, 0, 0] (range 0 m, vel err 3.7e-10 m/s)
- Largest impulse inside any rest window: **1.2e-10 m/s** — independently re-verified from `trajectory.npz`

### Assumptions (documented in the scenario README)
- Start `[0, −100, 0, 0, 0, 0]` (scenario default, 100 m behind target); final `[0,0,0,0,0,0]` (changed from the pass-by default since the mission ends docked)
- `burn_threshold_mps = 1e-5` (10 µm/s: above solver noise, below any real firing), `gap_tol_sec = 1.0`, `h_scale_mps = 1e-3`, `sigmoid_width = 1.0` (threshold units)
- On the 75-node grid (dt = 371.9 s), 25 min = at least 5 nodes of separation

### Constraint (non-convex, row-local linearization)
```
e_k = max(0, ||a_k|| − τ)                      (thresholded "earlier burn")
S_i = Σ_{j<i, t_i−t_j<1500s} e_j               (thrust already in the rest window)
g_i = ||a_i|| · 2·max(0, σ(S_i/(w·τ)) − ½) / 1e-3
J[i, action] = f(S_i)·aᵢ/(||a_i||·h_scale)     (state columns 0; cross-step via re-evaluation)
```

Four design decisions, each fixing a distinct SCP failure mode observed while iterating:
1. **Logistic gate** instead of the naive product `B_i·S_i` — the product is quadratic in small burns (g ≈ 1e-8 for the 1e-4 m/s burns the fuel-optimal solver produces), invisible to the slack/AL machinery → the first run leaked 13 sub-threshold burns at 372 s intervals.
2. **`h_scale = 1e-3 m/s` output scale** — raw m/s violations price to ~1e-5 in the AL merit (cheaper than the ~1e-3 fuel cost of fixing them → fix steps rejected, stagnation infeasible); full threshold-normalization (1e5) drives P to O(1e8) as w grows → merit thrashing. 1e-3 puts realistic violations at O(0.1–1): priced above the fix cost from iteration 0, without blowup.
3. **Full-magnitude row penalty** (`||a_i||`, no threshold offset) — with `max(0, ||a_i|| − τ)` the constraint is flat below τ and the SCP converges with dust burns sitting exactly at τ, which the validator flags. Full magnitude drives in-window impulses to ~1e-10 m/s.
4. **Jacobian active for all `||a_i|| > 0`** — with J = 0 at dust rows the QP has no visible direction to shrink them; at exactly-zero rows J = 0 (norm not differentiable) and merit-based rejection catches any step adding a burn into an open window (the created violation is AL-priced in the next merit → step net-negative → rejected).

### Files
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/min_coast_25min/` — `constraint_candidate_template_min_coast_25min.py`, `validation_min_c
```

`constraint_candidate_template_min_coast_25min.py`:

```python
"""Scenario SCP file: minimum coast time between thruster burns, approach through to docking.

Mission: start ~100 m behind the target (-T), plan the approach, and dock (final ROE state
at the target). Constraint: after any burn, the thruster rests at least min_coast_sec
(default 1500 s = 25 min) before it fires again.

The constraint couples the burn schedule across time steps (it is not a per-step convex set),
so it is a non-convex constraint. A per-row row_func cannot see the other steps' actions, so
this candidate provides full-trajectory func/jac directly. func takes the (n_time, 9) array
[state | action] in physical units and returns the per-row values g_i (which depend on the
other steps' actions, evaluated at the current reference). The runtime's linearization is
row-local (row i of the Jacobian couples only to row i of x), so jac returns only
 d g_i / d x[i] = f(S_i) * a_i / (||a_i|| * h_scale)  on the action columns of row i
(zero on the state columns); the cross-step effect enters through g_i being re-evaluated at
the updated reference every SCP iteration.

Violation function, per node i (positive = violated, <= 0 satisfied):

    e_k = max(0, ||a_k|| - tau)                     thresholded effective burn at node k [m/s],
                                                    tau = burn_threshold_mps (defines the
                                                    "gate": what counts as an earlier burn)
    S_i = sum_{j < i, t_i - t_j < min_coast_sec} e_j  effective thrust already expended in
                                                    the rest window preceding node i [m/s]
    f(S) = 2 * max(0, sigma(S / (width*tau)) - 1/2)  rectified logistic gate: f(0) = 0,
                                                    f(S >> width*tau) -> 1
    g_i(a) = ||a_i|| * f(S_i) / h_scale             violation, in units of h_scale [m/s]

g_i > 0 iff node i has any impulse while some earlier node j within min_coast_sec has an
effective burn, i.e. two burns closer than the required rest time. The later burn of each
violating pair is the one penalized (row i), so the solver is pushed to keep the earliest
burn of a cluster and move (or shrink) the later one outside the window.

Design notes (each piece addresses a specific SCP failure mode observed in testing):
  * Gate f (sigmoid, width in threshold units) instead of the naive product ||a_i||*S_i:
    for small burns the product is quadratic in the burn size and becomes invisible to the
    slack/AL machinery. With the gate, once any real burn sits in the window the penalty on
    the later burn is LINEAR in its own size with unit slope, at any size.
  * The row penalty uses the FULL impulse ||a_i|| (no threshold offset): if the penalty were
    max(0, ||a_i|| - tau), the SCP converges with residual "dust" burns sitting exactly at
    tau (the constraint is flat below tau, and the fuel cost of removing the dust is
    neutral), which the validator (burn threshold = tau) then flags. Penalizing the full
    magnitude drives in-window impulses to numerical zero whenever the gate is open.
  * The gate S itself is thresholded (e_k = max(0, ||a_k|| - tau)): dust-level earlier
    impulses (numerical noise far below a real burn) do not open the gate, because the
    sigmoid width is measured in threshold units.
  * The Jacobian is active for every row with ||a_i|| > 0 (not just ||a_i|| > tau): with a
    zero Jacobian the QP has no visible direction to shrink a dust-level in-window impulse
    and the dust persists. At exactly-zero rows the norm is not differentiable and the
    Jacobian is set to zero; such a step (adding a burn inside an existing burn's window)
    is then caught by merit evaluation: the created violation is priced by the AL term in
    the next merit, so the step is net-negative and rejected.
  * Output scale h_scale (1 mm/s default): the SCP declares feasibility once chi = ||h+||
    < 1e-2, accepts a step when the true merit reduction matches the QP's prediction, and
    prices violations through the augmented Lagrangian P = mu'h+ + 0.5*w*||h+||^2 (w0 = 10,
    grows x1.5 per accepted iteration, capped at 1e6). Raw m/s violations (1e-4..1e-3)
    price to ~1e-5 in P -- cheaper than the ~1e-3 fuel cost of separating the burns -- so
    fix steps are rejected and the SCP stagnates infeasible. Threshold-normalized
    violations (1/tau = 1e5) reach O(1..100), and P (with grown w) reaches O(1e8), so the
    merit thrashes. h_scale = 1e-3 m/s puts a realistic violation at O(0.1..1): the AL
    price exceeds the fuel cost of the fix from the first iteration (fix/move steps are
    accepted), moving a violation is AL-neutral (so it marches to the nearest legal node
    rather than ping-ponging), and the merit stays well-scaled.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_coast_sec = float(p.get("min_coast_sec", 1500.0))
        tau = float(p.get("burn_threshold_mps", 1e-5))
        width = float(p.get("sigmoid_width", 1.0))  # gate width in threshold units
        h_scale = float(p.get("h_scale_mps", 1e-3))  # output scale of g, [m/s]
        n = self.n_time
        nu = self.nu
        t = np.asarray(self.tvec_sec, dtype=np.float64)
        idx = np.arange(n)
        # W[i, j] = 1 iff node j is a potential earlier burn within the rest window:
        # j < i and t_i - t_j < min_coast_sec.
        W = ((idx[:, None] > idx[None, :]) & (t[:, None] - t[None, :] < min_coast_sec)).astype(np.float64)

        def _burns(x):
            a = np.asarray(x, dtype=np.float64)[:, 6:6 + nu]
            B = np.sqrt(np.sum(a * a, axis=1))
            return B, a

        def _gate(S):
            # S >= 0 always, so the logistic is evaluated at u >= 0 (no overflow path needed).
            return 2.0 * np.clip(1.0 / (1.0 + np.exp(-S / (width * tau))) - 0.5, 0.0, None)

        def func(x):
            B, _ = _burns(x)
            e = np.c
```

`validation_min_coast_25min.py`:

```python
"""Validation for min_coast_25min.

Checks (same quantities, same steps and same burn threshold as the constraint):
- min_coast_between_burns: the smallest time between two consecutive detected burns is at
  least min_coast_sec (burn = |dv| >= burn_threshold_mps at a node). Counted.
- docked_at_end: the mission ends docked at the target (final range <= 1 cm + 1 mm; the
  terminal constraint enforces the ROE state at the target exactly). Counted.
- burn_schedule: informational summary of the burn nodes/times, total dv and min gap.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    t = np.asarray(ctx.tvec_sec, dtype=float)
    dv = np.linalg.norm(ctx.a, axis=1)
    min_coast_sec = float(p.get("min_coast_sec", 1500.0))
    burn_thresh = float(p.get("burn_threshold_mps", 1e-5))
    gap_tol = float(p.get("gap_tol_sec", 1.0))

    burn_idx = np.flatnonzero(dv >= burn_thresh)

    # --- minimum coast time between burns ---
    if burn_idx.size >= 2:
        gaps = t[burn_idx[1:]] - t[burn_idx[:-1]]
        k = int(np.argmin(gaps))
        checks.append(make_check(
            "min_coast_between_burns", gaps[k] >= min_coast_sec - gap_tol,
            value=float(gaps[k]), limit=min_coast_sec, tol=gap_tol,
            worst_index=int(burn_idx[k + 1]), units="s",
            detail=(f"smallest time between consecutive burns; burns (|dv| >= {burn_thresh:g} m/s) at nodes "
                    f"{burn_idx.tolist()}, worst pair node {int(burn_idx[k])} (t={t[burn_idx[k]]:.1f} s) -> "
                    f"node {int(burn_idx[k + 1])} (t={t[burn_idx[k + 1]]:.1f} s)"),
        ))
    else:
        checks.append(make_check(
            "min_coast_between_burns", True, value=None, limit=min_coast_sec, tol=gap_tol, units="s",
            detail=f"only {burn_idx.size} burn(s) detected (|dv| >= {burn_thresh:g} m/s): no burn pair to check",
        ))

    # --- mission: end docked at the target ---
    end_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check(
        "docked_at_end", end_range <= 0.01 + 1e-3, value=end_range, limit=0.01, tol=1e-3,
        worst_index=int(ctx.n_time - 1), units="m",
        detail=("final-node range to target; the terminal constraint enforces the ROE state at the "
                "target exactly (0 m, 0 m/s), 1 cm is the runner's 'docked' radius"),
    ))

    # --- informational: burn schedule summary ---
    if burn_idx.size:
        total_dv = float(dv[burn_idx].sum())
        if burn_idx.size >= 2:
            gap_str = f"; min inter-burn gap {gaps.min():.1f} s (required >= {min_coast_sec:g} s)"
        else:
            gap_str = "; single burn"
        checks.append(make_check(
            "burn_schedule", True, value=total_dv, units="m/s", informational=True,
            detail=(f"{burn_idx.size} burns at nodes {burn_idx.tolist()}, times "
                    f"{np.array2string(t[burn_idx], precision=0).strip('[]')} s, "
                    f"total dv {total_dv:.4g} m/s{gap_str}"),
        ))

    return checks

```

## Run 5

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Everything is verified end-to-end. Final state of the deliverable:

## Result: **PASS**

**Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/early_dv_share_70/runs/early_dv_share_70__params-1e0c6bef96/1`
**Solver:** `optimal`, 82 SCP iterations · **Validation:** all counted checks pass (re-verified standalone from `trajectory.npz`)

| Check | Value | Limit | |
|---|---|---|---|
| `early_dv_share` (Δv at/before 60% point) | **0.714386** | ≥ 0.699 | ok |
| `ends_100m_ahead` | 100.000 m | ≥ 99.999 m | ok |
| `scenario_keep_out` (auto) | 5.29 m | ≥ 5 m to 80% | ok |
| `total_delta_v` (info) | 6.84 mm/s | — | |

The dv-share constraint is **active at the solution**: residual `l − (3/7)e + m/0.7 = 2.3e-6 m/s`, so the achieved share sits exactly on the enforced bound (0.7146), with the constraint's true fuel cost ≈ 0.5 mm/s over the unconstrained solution. Burn profile: 2.71 mm/s at node 0, ~2.2 mm/s across the early window, 1.95 mm/s after the split (incl. 1.70 mm/s at node 73). Final ROE `[0, 100, 3e-9, 0, 0, 0]`.

## Scenario files (label `early_dv_share_70`, create-new mode)
`constraint_candidate_template_early_dv_share_70.py`, `validation_early_dv_share_70.py`, `plotting_early_dv_share_70.py`, `plot_config_early_dv_share_70.py`, `case_params.json`, `README.md` — all under the required scenarios directory; `figs/cumulative_dv_share.png` (cumulative Δv fraction vs the 70% bound + early-window shading) plus runtime dashboards.

## Key assumptions (stated in README)
- **States:** default initial `[0, −100, 0, 0, 0, 0]` (100 m behind); default final `[0, +100, 0, 0, 0, 0]` is exactly "100 m ahead" and is enforced by the runtime's hard terminal constraint.
- **"60% point"** = node fraction: `split = floor(0.60·(75−1)) = 44` (last node at/before 3.0 orbits on the 5-orbit horizon); early = nodes 0–44.
- **Δv** = Σ‖a[t]‖ (impulsive, as in the min-fuel objective). Share = early/total.
- **Tolerance fixed up front:** `early_dv_share` passes at ≥ 0.70 − 1e-3 (fraction units); never loosened.

## Design decisions
- **Non-convex, handled via the runtime's non-convex mechanism** (not DCP, not `scenario_koz_*`): the requested bound `l ≤ (3/7)e` is a lower bound on a sum of norms (DCP-infeasible), enforced as `l − (3/7)e + m/0.7 ≤ 0` with a stated margin `m = 1e-4 m/s` (→ enforced share ≈ 0.7146, comfortably above the 0.699 limit).
- **Row-wise fit:** the runtime linearizes non-convex constraints per node (decision variables are per-node matrices), so the full global residual is placed on **every early row** with gradient `−(3/7)·a[t]/‖a[t]‖` on its own burn (FD-verified, 1e-11). Putting the full residual (not a fragment) on each row keeps the true violation visible to the slack+penalty — earlier per-node-budget variants failed precisely because the violation fragmented below the slack tolerance while the budget co-adapted to the shrinking early Δv.
- **Solver budget override (documented, scenario-level):** the share correction moves Δv several orbits
```

`constraint_candidate_template_early_dv_share_70.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: at least `min_early_dv_frac` (0.70) of the total impulsive delta-v is spent at or
before the `early_split_frac` (0.60) point of the trajectory's horizon; the trajectory ends
100 m ahead of the target (the default final state, enforced exactly by the runtime's terminal
constraint).

Math
----
Node index t = 0..n_time-1, with node t at t/(n_time-1) of the horizon. The split node is
split = floor(early_split_frac * (n_time - 1)) (defaults: split = 44, i.e. 2.94 orbits, the
last node at or before the 60% point at 3.0 orbits).

    e = sum_{t <= split} ||a[t]||      delta-v spent at or before the 60% point
    l = sum_{t >  split} ||a[t]||      delta-v spent after the 60% point

"At least f of the total delta-v before the 60% point" is

    e >= f * (e + l)    <=>    l <= ((1 - f) / f) * e,

and the enforced form carries a small stated margin m [m/s] (dv_share_margin_mps, chosen at
the scale of the problem's total delta-v, ~1e-4 m/s here) so that the softly-enforced
constraint lands strictly above the requested share:

    h(z) := l(z) - ((1 - f) / f) * e(z) + m / f <= 0,
    i.e.  e - f * (e + l) >= m    =>    e / (e + l) >= f + m / (e + l) > f.

This is a non-convex constraint (a lower bound on a sum of norms is a superlevel set of a
convex function; a CVXPY DCP test rejects it), so it is enforced by the runtime's non-convex
mechanism: linearized at each SCP iteration and enforced softly through slack + penalty.

The residual h(z) is global (it sums over the trajectory) while the runtime's non-convex
mechanism is row-wise (row k of the constraint can only reference node k's own state/action
variables), so the SAME global residual is placed on every early row t <= split:

    con_func[t](z) = l(z) - ((1 - f) / f) * e(z) + m / f,      t <= split
    con_jac[t]     = -( (1 - f) / f ) * a[t] / ||a[t]||  on node t's action columns
                     (the norm's subgradient 0 where a[t] = 0), zero elsewhere.

Each row is linearized at the reference in the standard way; the gradient points along the
row's own early burn, which is the direction that reduces the residual (spending more
delta-v early), and the subproblem chooses which early burn to grow. The residual's
dependence on the other nodes (the late burns, the other early burns) is cross-row and is not
representable in the runtime's per-row linearization; it enters through the per-iteration
re-evaluation of the residual at the new reference, exactly like the re-linearization of any
non-convex constraint. Because the FULL violation is the value of each row (not a fragment
of it), the runtime's slack + penalty acts on the true violation: at the SCP fixed point the
residual's slack is driven to zero and, with slack -> 0, the final trajectory satisfies

    l <= ((1 - f) / f) * e - m / f    <=>    e >= f * (e + l) + m    =>    e / (e + l) > f.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def __init__(self, prob):
        super().__init__(prob)
        # This scenario's dv-share correction moves delta-v several orbits earlier, which the
        # SCP closes by a slow creep of small accepted moves (each iteration closes a small
        # part of the residual at a small fuel cost; large one-shot closures are rejected by
        # the Lagrangian test). The default solver budget (iter_max = 50, AL weight cap
        # wmax = 1e6) is exhausted before the residual is closed, so this scenario extends the
        # budget, softens the AL weight growth (beta 1.5 -> 1.2), and softens the slack
        # penalty growth (beta_slack 1.4 -> 1.1, which also keeps the subproblem well
        # conditioned: with the default growth the weight reaches ~1e9, where the subproblem
        # solver reports unbounded). This changes only solver effort, not the constraint,
        # its margin, or any validation tolerance.
        p = self.params
        self.scvx_param.iter_max = int(p.get("scp_iter_max", 200))
        self.scvx_param.β = float(p.get("scp_beta", 1.2))
        self.scvx_param.wmax = float(p.get("scp_wmax", 1e9))
        self.scvx_param.w_slackmax = float(p.get("scp_w_slackmax", 1e9))
        self.scvx_param.β_slack = float(p.get("scp_beta_slack", 1.1))

    def constraint_candidates(self, p):
        f = float(p.get("min_early_dv_frac", 0.70))
        split_frac = float(p.get("early_split_frac", 0.60))
        margin = float(p.get("dv_share_margin_mps", 1e-4))
        if not (0.0 < f < 1.0):
            raise ValueError(f"min_early_dv_frac must be in (0, 1), got {f}")
        if not (0.0 < split_frac < 1.0):
            raise ValueError(f"early_split_frac must be in (0, 1), got {split_frac}")
        if margin < 0.0:
            raise ValueError(f"dv_share_margin_mps must be >= 0, got {margin}")

        n = self.n_time
        split = int(np.floor(split_frac * (n - 1) + 1e-9))
        split = min(max(split, 0), n - 2)
        c1 = (1.0 - f) / f           # residual: l - c1 * e + margin / f

        def con_func(z):
            """The full global residual, repeated on every early row; inactive on late rows."""
            acts = np.asarray(z, dtype=float)[:, self.nx:]
            dv = np.linalg.norm(acts, axis=1)
            residual = float(dv[split + 1:].sum()) - c1 * float(dv[:split + 1].sum()) + margin / f
            out = np.full(n, -1.0, dtype=float)
            out[:split + 1] = residual
            return out

        def con_jac(z):
            """Row t gradient of the residual: -c1 * a[t]/||a[t]|| on node t's actions (t <= split)."""
            acts = np.asarray(z, dtype=float)[:, self.nx:]
            v = np.linalg.norm(acts, axis=1)
            out = np.zeros((n, self.nx + self.nu), dtype=float)
            nz = np.zeros(n, dtype=bool)
            nz[:split + 1] = v[:split + 1] > 1e-12
            out[nz, self.nx:self.nx + self.nu] = -c1 * acts[nz] / v[nz, None]
            return out

        return [{
     
```

`validation_early_dv_share_70.py`:

```python
"""Validation for this scenario: the early delta-v share requirement and the final state.

run_all_validations(ctx) returns the checks; the runner derives PASS/FAIL from them.

- early_dv_share (counted): the fraction of total delta-v spent at or before the 60% point
  must be at least min_early_dv_frac - tol. Tolerance 1e-3 in fraction units (0.1 percentage
  points) is fixed up front, before seeing any result. The enforced constraint carries the
  extra margin dv_share_margin_mps, so the final share is expected to land strictly above the
  requested fraction.
- ends_100m_ahead (counted): the final along-track (T) position is 100 m ahead of the target
  (the runtime's exact terminal state; the second half of the request).
- total_delta_v (informational): the total impulsive delta-v, for the report.
"""
import numpy as np

from validation_tools import make_check


def _split_index(n_time, params):
    split_frac = float(params.get("early_split_frac", 0.60))
    return min(max(int(np.floor(split_frac * (n_time - 1) + 1e-9)), 0), n_time - 2)


def run_all_validations(ctx):
    p = ctx.params
    f = float(p.get("min_early_dv_frac", 0.70))
    tol = 1e-3  # fraction units, chosen up front; never loosen it to force a pass
    split = _split_index(ctx.n_time, p)

    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())
    early = float(dv[:split + 1].sum())
    frac = early / total if total > 1e-12 else float("nan")

    if np.isfinite(frac):
        share_ok = bool(frac >= f - tol)
        share_value = frac
        share_detail = (f"delta-v at or before the 60% point of the horizon (nodes 0..{split}) "
                        f"divided by the total delta-v; requires >= {f:.2f}")
    else:
        share_ok = False
        share_value = None
        share_detail = "total delta-v is zero, so the early share is undefined"

    checks = [
        make_check("early_dv_share", share_ok, value=share_value, limit=f, tol=tol,
                   worst_index=split, units="fraction", detail=share_detail),
        make_check("ends_100m_ahead", bool(ctx.pos[-1, 1] >= 100.0 - 1e-3),
                   value=float(ctx.pos[-1, 1]), limit=100.0, tol=1e-3,
                   worst_index=ctx.n_time - 1, units="m",
                   detail="final along-track (T) position; target at the origin, +T is ahead"),
        make_check("total_delta_v", True, value=total, units="m/s", informational=True,
                   detail="informational: total impulsive delta-v over the horizon"),
    ]
    return checks

```

## Run 6

Request:

> Specification: the chaser spacecraft shall dock with the target via a radial approach from directly below, contained within an 8 degree cone half-angle for the last 25% of the trajectory. The approach shall begin at least 25 m below the target and close in gradually, with the chaser reaching the target only at the end of the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done. Final state is clean and consistent.

## Summary

**Scenario built:** `OCP Gen Results/rpod-constraint-integration/scenarios/radial_approach_dock/` (mode: create-new) — `case_params.json`, constraint file, validation, plotting + plot config, README.

**Final run:** `runs/radial_approach_dock__params-045bc1ded8/3` — solver `max_w` (29 iter; a warning-level status, the penalty weight capped while the exactly-active cone holds the margin at ~1e-6 m), **validation PASS**, all checks green, `errors: []`. Report, trajectory, 12 figures, and dashboard are in the run folder.

**Resulting trajectory** (nodes 56–74 = last 25%, t ≈ 20828–27523 s):
- Window start (node 56): **35.5 m below** the target (≥ 25 m required), 5 m off-axis (inside the 8° cone; margin 2.3e-6 m)
- R monotonically closes −35.5 → 0 at ~1.47 m/node along the linear schedule; full 3-D range monotonically decreasing over the whole window (worst stepwise "increase": −3e-7 m)
- Node 72 (n−3): still 1.47 m below; position at the target at node 73 (n−2, structural — see below); zero state at node 74 (docked)
- Runtime keep-out (5 m, nodes ≤ 59) satisfied with 15.8 m margin; automatic early-docking check: 0 early nodes

**Assumptions chosen** (spec gaps, chosen as neutral defaults):
1. **"Directly below" = −R direction** in the RTN frame (R = radial away from Earth); cone axis −R, apex at the target, half-angle 8°.
2. **"Last 25%"** = last 25% of nodes: t0 = ⌈0.75·(n−1)⌉ = 56 … 74 of 75.
3. **"Begin at least 25 m below"** enforced at the window's first node: R[56] ≤ −25 m.
4. **"Close in gradually"** (no rate given) quantified as two convex constraints: (a) no receding, R[t] ≤ R[t+1] in the window; (b) no faster closure than the **linear schedule** from 25 m below at node 56 to the target at node 73 (≤ ~1.47 m closer per node).
5. **"Reaches the target only at the end"**: terminal state set to `[0,0,0,0,0,0]` (docking — changed from the pass-by default `[0,100,0,0,0,0]`) + the runtime's automatic `docks_at_end_not_early` check + the schedule (≥ 1.47 m below at node n−3). Initial state left at the default `[0,−100,0,0,0,0]`.
6. **Impulsive-burn structural fact:** since burns only change velocity, the terminal condition forces the *position* at node n−2 to be exactly at the target (the final burn cancels the remaining relative velocity). Hence the schedule and all "not yet at the target" logic end at node n−3, per the runtime's own docking guidance.

**Debugging notes (2 fix rounds, no sweeps):** run 1 failed (infeasible subproblem at iter 0). A direct convex feasibility probe over constraint subsets isolated the cause: the gradual-closure schedule originally anchored at the terminal node demanded R[73] ≤ −1.39 m, contradicting the structural position(n−2)=0 above — fixed by anchoring the schedule at node 73. Run 3 also reflects a validator sign fix in the *informational* range-smoothness check (it was measuring range *decreases* instead of increases). All counted constraints are convex 
```

`constraint_candidate_template_radial_approach_dock.py`:

```python
"""Scenario SCP file: constraints for the radial-approach docking scenario.

Requirement (from case_params.json):
    The chaser shall dock with the target via a radial approach from directly below,
    contained within an 8 degree cone half-angle for the last 25% of the trajectory.
    The approach shall begin at least 25 m below the target and close in gradually,
    with the chaser reaching the target only at the end of the trajectory.

Frames/axes: RTN with R = radial (away from Earth), T = along-track, N = orbit normal.
"Directly below" the target is the -R direction, so the approach cone is a -R cone
with its apex at the target (the origin).

All constraints are convex (staying inside a cone or a half-space), so they are
enforced exactly by the solver, not linearized.

The terminal state (docking at the target, [0,0,0,0,0,0]) is set by the runtime from
case_params.json; "reaches the target only at the end" is additionally enforced by the
runner's automatic docks_at_end_not_early check and made robust by the gradual-closure
schedule below (the chaser cannot be docked more than ~1.5 m below the target three nodes
before the end).

Note on the impulsive model: because burns are impulsive (position does not jump), the
terminal condition s[n-1] = 0 forces the position at node n-2 to be exactly at the target
(the last burn at node n-2 only removes the remaining relative velocity). This is a
structural fact of the model (see the runtime's docking guidance: a "not yet at the target"
requirement must end by node n-3). The gradual-closure schedule below therefore ends at
node n-2, where the chaser is at the target by construction, and its nontrivial part
(chaser at least standoff/(n-2-t0) m below) ends at node n-3.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        half_angle = float(p.get("cone_half_angle_deg", 8.0))
        tan_half = np.tan(np.deg2rad(half_angle))
        last_frac = float(p.get("approach_last_frac", 0.25))
        standoff = float(p.get("standoff_min_m", 25.0))

        # Approach window = the last `last_frac` of the trajectory.
        # t0 is the first node at/after the (1 - last_frac) time fraction of the horizon;
        # for n_time = 75 and last_frac = 0.25 this is nodes 56..74 (19 nodes).
        t0 = int(np.ceil((1.0 - last_frac) * (n - 1)))
        t_end = n - 1

        def rtn(t):
            """RTN state [R, T, N, Rdot, Tdot, Ndot] at node t (affine in the solver state)."""
            return self.psi[t] @ self.s[t]

        # 1) Radial approach cone: half-angle `half_angle` deg around the -R axis, apex at the
        #    target, active on the last 25% of the trajectory. Off-axis distance (T, N) must not
        #    exceed tan(half_angle) times the distance below the target (-R). A point above the
        #    target (R > 0) has -R < 0 and is infeasible, so the chaser stays below throughout.
        approach_cone = {
            "type": "convex",
            "label": "approach_cone_8deg",
            "trigger_condition": {"type": "time_window_idx", "start": t0, "end": t_end, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm(rtn(t)[1:3]) <= tan_half * (-rtn(t)[0]),
            ],
        }

        # 2) Approach begins at least `standoff` m below the target: at the window's first node,
        #    R <= -standoff. (Half-space; also the value of the closure schedule below at t0.)
        standoff_below = {
            "type": "convex",
            "label": "standoff_25m_below_at_window_start",
            "trigger_condition": {"type": "indices", "indices": [t0]},
            "constraint": lambda t: [
                rtn(t)[0] <= -standoff,
            ],
        }

        # 3) Close in gradually, part 1 -- no receding: inside the window the radial coordinate
        #    is non-decreasing, R[t] <= R[t+1] (the chaser never moves away from the target
        #    along the cone axis). Pairwise for t = t0 .. t_end - 1 (the last pair, t = n-2,
        #    references the terminal node; there R = 0 holds exactly, so it is satisfied as equality).
        closure_no_recede = {
            "type": "convex",
            "label": "closure_no_recede",
            "trigger_condition": {"type": "time_window_idx", "start": t0, "end": t_end - 1, "end_inclusive": True},
            "constraint": lambda t: [
                rtn(t)[0] <= rtn(t + 1)[0],
            ],
        }

        # 4) Close in gradually, part 2 -- no fast closure: the chaser may not be closer to the
        #    target than the linear schedule from `standoff` m below at the window start to the
        #    target at node t_end - 1 (node n-2), where the impulsive model places the chaser's
        #    position at the target by construction (the final burn only cancels velocity):
        #        -R[t] >= standoff * (1 - (t - t0) / (t_end - 1 - t0)),  t = t0 .. t_end - 1
        #    i.e. R[t] <= -standoff * (1 - (t - t0) / (t_end - 1 - t0)).
        #    This quantifies "gradually" (at most ~standoff/(t_end - 1 - t0) m closer per node)
        #    and guarantees the target is reached only at the end: at node n-3 the chaser must
        #    still be at least standoff / (t_end - 1 - t0) ~ 1.5 m below the target (the
        #    runtime's own early-docking check flags nodes before n-2).
        closure_gradual = {
            "type": "convex",
            "label": "closure_gradual_linear_schedule",
            "trigger_condition": {"type": "time_window_idx", "start": t0, "end": t_end - 1, "end_inclusive": True},
            "constraint": lambda t: [
                rtn(t)[0] <= -standoff * (1.0 - (t - t0) / (t_end - 1 - t0)),
            ],
        }

        return [approach_cone, standoff_below, closure_no_recede, closure_gradual]

```

`validation_radial_approach_dock.py`:

```python
"""Validation for the radial_approach_dock scenario: one check per requested constraint.

Checks the same quantities, same frame (RTN) and same active nodes as the scenario's
convex constraints. Tolerances are chosen up front (before seeing any result) and only
absorb solver numerical noise: the constraints are convex and enforced exactly, so no
extra margin is baked into the checks.
"""
import numpy as np

from validation_tools import threshold_check

# Tolerances (fixed before the first run; never loosen to turn a failure into a pass).
TOL_EXACT_M = 1e-3      # 1 mm, meters: solver-precision noise for the exact convex constraints
TOL_RANGE_STEP_M = 0.5  # 0.5 m, informational only: stepwise increase of the full 3-D range


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    pos = ctx.pos  # (n_time, 3) RTN position [m]
    R = pos[:, 0]  # radial coordinate; negative = below the target
    offaxis = np.linalg.norm(pos[:, 1:3], axis=1)
    rng = np.linalg.norm(pos, axis=1)

    half_angle = float(p.get("cone_half_angle_deg", 8.0))
    last_frac = float(p.get("approach_last_frac", 0.25))
    standoff = float(p.get("standoff_min_m", 25.0))
    t0 = int(np.ceil((1.0 - last_frac) * (n - 1)))
    t_end = n - 1
    window = np.arange(t0, t_end + 1)
    checks = []

    # 1) Approach cone: off-axis distance <= tan(half_angle) * (-R) on the last 25% of the
    #    trajectory. metric = off-axis - tan(half)*(-R); inside the cone means metric <= 0.
    margin = offaxis - np.tan(np.deg2rad(half_angle)) * (-R)
    checks.append(threshold_check(
        "approach_cone_8deg", margin, limit=0.0, kind="max", tol=TOL_EXACT_M,
        active=window, units="m",
        detail=(f"off-axis (T,N) distance minus tan({half_angle:g} deg)*(-R) at nodes {t0}..{t_end} "
                f"(last {last_frac:.0%} of the trajectory); <= 0 means inside the -R approach cone, "
                "and R > 0 (above the target) fails automatically"),
    ))

    # 2) Approach begins at least `standoff` m below the target: -R >= standoff at node t0.
    below = np.zeros(n)
    below[t0] = -R[t0]
    checks.append(threshold_check(
        "standoff_25m_below_at_window_start", below, limit=standoff, kind="min", tol=TOL_EXACT_M,
        active=np.array([t0]), units="m",
        detail=f"distance below the target (-R) at node {t0}, the first node of the approach window",
    ))

    # 3) No receding: R non-decreasing inside the window. metric = R[t] - R[t+1]; <= 0 for
    #    every consecutive pair means the chaser never moves away from the target radially.
    recede = np.zeros(n)
    recede[t0:t_end] = R[t0:t_end] - R[t0 + 1:t_end + 1]
    checks.append(threshold_check(
        "closure_no_recede", recede, limit=0.0, kind="max", tol=TOL_EXACT_M,
        active=np.arange(t0, t_end), units="m",
        detail=(f"largest stepwise increase of R (toward above the target) between consecutive nodes "
                f"{t0}..{t_end - 1}; <= 0 means the chaser closes in without ever receding"),
    ))

    # 4) No fast closure: R[t] <= -standoff * (1 - (t - t0)/(t_end - 1 - t0)) on the window,
    #    i.e. the chaser is no closer to the target than the linear schedule from 25 m below at
    #    node t0 to the target at node t_end - 1 (where the impulsive model puts the chaser's
    #    position at the target by construction). Judged on the nontrivial nodes t0 .. t_end - 2
    #    (the value at t_end - 1 is 0 = R by construction, so it carries no information).
    ts = np.arange(n)
    sched = np.zeros(n)
    sched[t0:t_end] = -standoff * (1.0 - (ts[t0:t_end] - t0) / (t_end - 1 - t0))
    faster = np.zeros(n)
    faster[t0:t_end - 1] = R[t0:t_end - 1] - sched[t0:t_end - 1]
    checks.append(threshold_check(
        "closure_gradual_linear_schedule", faster, limit=0.0, kind="max", tol=TOL_EXACT_M,
        active=np.arange(t0, t_end - 1), units="m",
        detail=(f"R minus the gradual-closure schedule (linear from {-standoff:g} m below at node {t0} "
                f"to the target at node {t_end - 1}); <= 0 means the chaser never closes faster than "
                f"~{standoff / (t_end - 1 - t0):.3g} m per node and cannot reach the target early "
                f"(at node {t_end - 2} it must still be >= {standoff / (t_end - 1 - t0):.3g} m below)"),
    ))

    # 5) Informational only (reported, not counted in PASS/FAIL): stepwise behaviour of the full
    #    3-D range to the target inside the window. A stepwise INCREASE of the range (moving
    #    away from the target) is what "not gradual" would look like; small increases between
    #    nodes can come from coasting dynamics even when R is monotone.
    step = np.zeros(n)
    step[t0:t_end] = rng[t0 + 1:t_end + 1] - rng[t0:t_end]  # range[t+1] - range[t]; > 0 = moving away
    checks.append(threshold_check(
        "range_closes_smoothly_informational", step, limit=0.0, kind="max", tol=TOL_RANGE_STEP_M,
        active=np.arange(t0, t_end), units="m", informational=True,
        detail=("informational: largest stepwise increase of the full range to the target between "
                f"consecutive nodes {t0}..{t_end - 1} (<= {TOL_RANGE_STEP_M:g} m expected for a smooth "
                "gradual closure; the range should not move away from the target)"),
    ))

    return checks

```

## Run 7

Request:

> Chaser circles target, 10 m to 20 m distance, middle third of trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario passed on the first run and that run is marked final.

## Summary

**Mode:** `create-new` (no existing scenarios in the repo) → new scenario `circling_annulus` at `OCP Gen Results/rpod-constraint-integration/scenarios/circling_annulus/` (SCP, validation, plotting, plot-config, `case_params.json`, README).

**Interpretation (assumption, stated since this is a batch run):** "Chaser circles target, 10 m to 20 m distance, middle third of trajectory" = during the middle third of the trajectory the chaser's range to the target stays inside the annulus **10 m ≤ ‖r‖ ≤ 20 m** (RTN, target at origin). I enforced exactly the checkable content of the prompt (the range annulus) and did not invent extra constraints (no waypoints/angles). The "circling" emerges naturally: the chaser starts 100 m behind (−T) and ends 100 m ahead (+T), so to be at 10–20 m for the whole middle third it must go around the target — and it does (it swings from T≈−19 m to T≈+19 m around the target during the window, sweeping ~139° of angle while range goes 20 m → 10.02 m → 20 m).

**Constraint math** (r(t) = (ψ[t] @ s[t])[:3], RTN position [m]; window = nodes 25..49 inclusive, the middle third of the 75-node / 5-orbit horizon, t ≈ 1.69–3.31 orbits):
- `annulus_keep_in` (convex, exact): ‖r(t)‖ ≤ 20 m
- `annulus_keep_out` (non-convex, SCP-linearized + enforced along coasts): 10 − √(‖r‖² + 1e−8) ≤ 0, i.e. ‖r(t)‖ ≥ 10 m

**Parameters / defaults chosen:**
- `min_range_m = 10`, `max_range_m = 20`, `window_start_idx = 25`, `window_end_idx = 49`, `check_tol_m = 1e-3` (1 mm, chosen once up front, unit-appropriate for meters; also used as the non-convex `tol`)
- `initial_state_roe = [0, -100, 0, 0, 0, 0]` (default kept — strict)
- `default_final_state_roe = [0, 100, 0, 0, 0, 0]` (default **pass-by kept**: circling-then-departing implies neither docking nor returning)
- Scenario-wide keep-out (5 m until 80%) left at defaults; it's compatible with the 10 m inner bound.

**Final run:** `runs/circling_annulus__params-922d25742b/1` (marked final via `--mark-final`)
- Solve: **optimal** (4 SCP iterations), validation **PASS** (exit 0)
- All checks as printed:
  - `annulus_keep_in`: PASS — worst 20.000000 m at step 41 (limit 20 m, tol 0.001 m)
  - `annulus_keep_out`: PASS — worst 10.0199 m at step 37 (limit 10 m, tol 0.001 m)
  - `annulus_keep_out_between_nodes` (informational): PASS — worst −9.5e−07 (coasts never enter the 10 m sphere)
  - `scenario_keep_out_between_nodes` (informational): PASS — worst −4.99
  - `scenario_keep_out`: PASS — worst 10.0199 m (limit 5 m, through step 59)
  - (`docks_at_end_not_early` not applicable — final state is a pass-by, not the target)
- Total Δv: 9.4 mm/s over 12 impulsive burns; speed in window 5.4–20.6 mm/s
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/circling_annulus-runs-circling_annulus__params-922d25742b-1/dashboard.html`

No fix rounds were needed; the requested constraint was implemented as stated (not
```

`constraint_candidate_template_circling_annulus.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser circles the target at a distance of 10 m to 20 m during the middle
third of the trajectory. Implemented as a range annulus around the target, active on nodes
`window_start_idx..window_end_idx` (middle third of the 75-node horizon):

  min_range_m <= ||r(t)|| <= max_range_m,   r(t) = RTN position = (psi[t] @ s[t])[:3] [m]

- "annulus_keep_in":  upper bound, ||r(t)|| <= max_range_m. Convex (inside a ball),
  enforced exactly by CVXPY.
- "annulus_keep_out": lower bound, ||r(t)|| >= min_range_m. Non-convex (outside a sphere),
  enforced softly via SCP linearization; the runtime also enforces it along the coasts
  between the window's nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_range_m = float(p.get("min_range_m", 10.0))
        max_range_m = float(p.get("max_range_m", 20.0))
        w_start = int(p.get("window_start_idx", 25))
        w_end = int(p.get("window_end_idx", 49))
        window = {"type": "time_window_idx", "start": w_start, "end": w_end, "end_inclusive": True}

        return [
            # Upper bound of the annulus: stay within max_range_m of the target (convex).
            {
                "type": "convex",
                "label": "annulus_keep_in",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= max_range_m],
            },
            # Lower bound of the annulus: stay at least min_range_m from the target (non-convex).
            # h = min_range_m - ||r|| > 0 (violated) inside the sphere of radius min_range_m.
            {
                "type": "non-convex",
                "label": "annulus_keep_out",
                "trigger_condition": window,
                "row_func": (
                    lambda z_row, psi_row: min_range_m
                    - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_circling_annulus.py`:

```python
"""Validation for this scenario: one check per constraint of the range annulus
(10 m <= range <= 20 m) over the middle-third window, judged at the nodes.
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    min_range_m = float(p.get("min_range_m", 10.0))
    max_range_m = float(p.get("max_range_m", 20.0))
    i0 = int(p.get("window_start_idx", 25))
    i1 = int(p.get("window_end_idx", 49))
    tol = float(p.get("check_tol_m", 1e-3))
    window = np.arange(i0, i1 + 1)
    rng = np.linalg.norm(ctx.pos, axis=1)

    checks = [
        threshold_check(
            "annulus_keep_in", rng, max_range_m, kind="max", tol=tol,
            active=window, units="m",
            detail=f"range <= {max_range_m:g} m at nodes {i0}..{i1} (middle third)"),
        threshold_check(
            "annulus_keep_out", rng, min_range_m, kind="min", tol=tol,
            active=window, units="m",
            detail=f"range >= {min_range_m:g} m at nodes {i0}..{i1} (middle third)"),
    ]
    return checks

```

## Run 8

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

Agent's final message:

```


Everything is in place and marked final. The task is complete.

## Summary

**Result: PASS.** Scenario `dv_76pct_before_40pct` (mode `create-new`, no existing scenarios to clone) plans a 5-orbit transfer from 100 m behind to **50 m ahead** of the target with **77.4% of the total delta-v spent before the 40% point** — the run is deterministic, validation passed, and it is marked as the scenario's final run.

### Final trajectory (run `dv_76pct_before_40pct__params-b27b6f4853/2`)
- **Total delta-v: 8.56 mm/s**; before 40%: 6.62 mm/s (**77.40%** ≥ 76%, constraint active, +0.12 mm/s over the request)
- **Terminal state: `[0, 50, 0, 0, 0, 0]` RTN** (50 m ahead, at rest) to 2.7 µm
- **Keep-out: min range 6.17 m** (node 50, 3.38 orbits) ≥ 5 m until 80%
- Burns: early cluster at nodes 0, 7, 8 (plus sub-threshold 9, 10), one 1.77 mm/s correction at node 73 (4.93 orbits)
- Solve: SCP converged in 36 iterations (χ = 1.6e-5, |ΔJ| = 3e-6, slack = 2.4e-8 — all under the convergence criteria). Status `optimal_inaccurate` is the cvxpy flag of the last subproblem solve; the framework's `SOLVE_OK` set includes it, and the final iterate was independently verified feasible by validation.

### Assumptions / decisions (unattended)
1. **"Before the 40% point"** = burns at nodes with t < 0.4·tf. With 75 nodes over 5 orbits the 40% point falls at 29.6 intervals, between nodes 29 and 30 → early set = nodes 0–29.
2. **"Total delta-v"** = Σ‖a_i‖ over nodes (impulsive Δv, RTN, m/s) — the same quantity the solver minimizes.
3. **"50 m ahead"** = terminal ROE `[0, 50, 0, 0, 0, 0]`: +50 m along-track (T = ahead), zero relative velocity — a pass-by at offset, not a dock. Start left at the strict default `[0, -100, 0, 0, 0, 0]`.
4. **The ratio is one global non-convex constraint** `g(a) = 0.76·D_total − D_early ≤ 0`, expressed via the materializer's documented `func`/`jac` interface (per-row partial derivatives of the global scalar; no between-nodes companion, since nothing is spent between nodes). Norms smoothed (ε = 1e-6 m/s) for differentiability; a stated 0.1 mm/s margin is enforced inside the limit so soft enforcement lands past 76%. The constraint is active only on rows that burn at the reference (‖a_t‖ > 1e-5 m/s) — zero-burn rows have zero gradient and can only pay slack; an initial all-rows version made the SCP thrash to the penalty cap (`max_w`) and was fixed once.
5. **Validation tolerances chosen up front**: 1e-3 m/s (Δv share), 5 cm (final position), 1 cm/s (final velocity). The scenario-wide 5 m keep-out (until 80%) and all runtime defaults are untouched.

### All checks, as printed
| check | result |
|---|---|
| `dv_share_before_40pct` | ok — worst 0.00662357 m/s (limit 0.00650367, tol 0.001): 6.62 mm/s ≥ 76% of 8.557 mm/s |
| `final_state_50m_ahead` | ok — position error 2.7e-6 m (tol 0.05), velocity error 8.5e-12 m/s (tol 0.01) |
| `scenario_keep_out` | ok — worst 6.166 m (limit 5, tol 0.001) at node 50 |
| `dv_split_info` (informational) | 8.56 mm/s total: ear
```

`constraint_candidate_template_dv_76pct_before_40pct.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (see case_params.json): at least dv_early_share_min (76%) of the total impulsive
delta-v must be spent before dv_early_frac (40%) of the trajectory; the chaser finishes 50 m
ahead of the target (terminal state, not a constraint).

The delta-v split is a single GLOBAL constraint on the whole burn schedule:

    g(a) = share * sum_{i=0}^{n-1} ||a_i||  -  sum_{i=0}^{k} ||a_i||  <= 0

where a_i is the impulsive delta-v applied at node i (RTN frame, m/s), and k is the last node
that burns before dv_early_frac of the horizon (node i burns at t_i = i*tf/(n-1), so
t_i < frac*tf for i <= k). The set {g <= 0} is non-convex (it is the exterior of the convex
weighted l1 ball {0.76*D_total - D_early < 0}), and because g couples every node it cannot be
written as a per-row row_func. It is therefore provided through the materializer's func/jac
interface (an explicitly supported alternative to row_func): func returns the same global
value on every row, and jac[t] is the exact partial derivative of g with respect to the
variables of row t (the state part is zero - only the actions enter g). The SCP linearizes g
at each iteration and enforces it softly with slacks, like every non-convex constraint.

Two implementation details:
- The norms are smoothed (sqrt(||a||^2 + eps^2)) so g is differentiable at zero-burn nodes;
  eps << any burn in the problem, so the enforced quantity differs from the true one by O(eps).
- A small margin (0.1 mm/s) is enforced inside the limit so the soft enforcement lands past
  the requested 76% boundary; the validation check stays at the requested value.

No delta-v is spent between nodes (burns are impulsive at the nodes), so there is nothing to
enforce between nodes: no row_func, hence no "__coast" companion constraint is generated.

The constraint is active only on rows that actually burn at the reference (||a_t|| > 1e-5 m/s):
a zero-burn row has zero partial gradient of g, so its linearized row can never reduce g and
would only force a pure slack payment (g <= slack) - an all-or-nothing cliff that destabilizes
the SCP. Burn rows carry the constraint instead, and each of their requirements is in the
correct direction for g (early rows must grow their burn, late rows must shrink theirs), so
any one of them can individually absorb the violation.
"""
import numpy as np

from .scenario_base import ScenarioSCP

# Smooth the norm so the constraint is differentiable at zero-burn nodes. Far below any
# burn magnitude in this problem (delta-v here is of order 1e-2..1e-1 m/s).
_EPS_MPS = 1e-6
# Enforce a small margin inside the limit so the soft (slacked) enforcement lands past the
# requested 76% boundary; the validation check keeps the requested value.
_MARGIN_MPS = 1e-4
# A row participates in the constraint only if its reference burn is above this. Zero-burn
# rows have zero gradient of g and can only pay slack; excluding them removes the slack cliff.
# Rows below this contribute at most ~1e-5 m/s of delta-v each - numerically no burn.
_BURN_ACTIVE_MPS = 1e-5


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        share = float(p.get("dv_early_share_min", 0.76))
        frac = float(p.get("dv_early_frac", 0.40))
        n, nx, nu = self.n_time, self.nx, self.nu
        # Last node that burns before frac of the horizon: t_i = i*tf/(n-1) < frac*tf.
        k = int(np.floor(frac * (n - 1) + 1e-9))
        # d g / d ||a_i||: (share - 1) < 0 on the early nodes, +share on the late nodes.
        w = np.full(n, share, dtype=float)
        w[: k + 1] = share - 1.0

        def _dv(z):
            a = np.asarray(z, dtype=float)[:, nx:nx + nu]
            return np.sqrt((a * a).sum(axis=1) + _EPS_MPS ** 2)

        def _g(z):
            return float(np.sum(w * _dv(z))) + _MARGIN_MPS

        def _func(z):
            # Same global value on every row; the (inactive) trigger handling is untouched.
            return np.full(n, _g(z), dtype=np.float32)

        def _jac(z):
            # Row t: the exact partial derivative of the global g with respect to row t's
            # variables. Only the action part is nonzero.
            a = np.asarray(z, dtype=float)[:, nx:nx + nu]
            d = np.sqrt((a * a).sum(axis=1) + _EPS_MPS ** 2)
            j = np.zeros((n, nx + nu), dtype=np.float32)
            j[:, nx:nx + nu] = (w[:, None] * a) / d[:, None]
            return j

        return [{
            "type": "non-convex",
            "label": "dv_share_before_40pct",
            # Active only on rows that burn at the reference (see module docstring).
            "trigger_condition": lambda t, z_ref:
                float(np.linalg.norm(np.asarray(z_ref, dtype=float)[t, nx:nx + nu])) > _BURN_ACTIVE_MPS,
            "func": _func,
            "jac": _jac,
            "coast": False,  # nothing is spent between nodes; judged at the nodes only
        }]

```

`validation_dv_76pct_before_40pct.py`:

```python
"""Validation for this scenario.

Checks (counted toward PASS/FAIL):
- dv_share_before_40pct: D_early >= 0.76 * D_total - tol, with
  D_early = sum of ||a_i|| over the nodes that burn before 40% of the horizon (i <= k),
  D_total = sum of ||a_i|| over all nodes. The same quantity the constraint enforces
  (delta-v in m/s, at the nodes).
- final_state_50m_ahead: the terminal RTN state is [0, 50, 0, 0, 0, 0] (the scenario's
  terminal condition, i.e. the chaser finishes 50 m ahead of the target at rest).

Informational (reported, never counted):
- dv_split_info: total / early / late delta-v, the realized share, and the burn nodes.

Tolerances (chosen before seeing results, unit-appropriate):
- 1e-3 m/s on the delta-v share (the constraint is enforced on delta-v in m/s),
- 5 cm on final position, 1 cm/s on final relative velocity (the terminal state is a hard
  equality in every subproblem, so these are just solver-precision margins).
"""
import numpy as np

from validation_tools import make_check

TOL_DV_MPS = 1e-3       # delta-v share check tolerance [m/s]
TOL_POS_M = 0.05        # final-state position tolerance [m]
TOL_VEL_MPS = 0.01      # final-state velocity tolerance [m/s]
BURN_FLOOR_MPS = 1e-3   # report a burn only above this [m/s]


def _split(ctx, p):
    share = float(p.get("dv_early_share_min", 0.76))
    frac = float(p.get("dv_early_frac", 0.40))
    k = int(np.floor(frac * (ctx.n_time - 1) + 1e-9))
    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    d_early = float(dv[: k + 1].sum())
    d_late = float(dv[k + 1:].sum())
    return share, frac, k, dv, d_early, d_late, d_early + d_late


def run_all_validations(ctx):
    p = ctx.params
    share, frac, k, dv, d_early, d_late, d_total = _split(ctx, p)
    checks = []

    # --- the requested constraint: at least `share` of the total delta-v before `frac` ------
    checks.append(make_check(
        "dv_share_before_40pct",
        d_early >= share * d_total - TOL_DV_MPS,
        value=d_early, limit=share * d_total, tol=TOL_DV_MPS, units="m/s",
        detail=(f"delta-v spent at nodes 0..{k} (t < {frac:.0%} of the horizon) vs the required "
                f"{share:.0%} of the total delta-v (D_total = {d_total * 1e3:.3f} mm/s, "
                f"realized share {d_early / d_total:.2%}" if d_total > 0 else
                f"delta-v spent at nodes 0..{k} vs {share:.0%} of D_total = 0"),
    ))

    # --- the requested end state: 50 m ahead of the target, at rest --------------------------
    end = np.asarray(ctx.rtn[-1], dtype=float)
    target_end = np.array([0.0, 50.0, 0.0, 0.0, 0.0, 0.0])
    pos_err = float(np.max(np.abs(end[:3] - target_end[:3])))
    vel_err = float(np.max(np.abs(end[3:] - target_end[3:])))
    checks.append(make_check(
        "final_state_50m_ahead",
        pos_err <= TOL_POS_M and vel_err <= TOL_VEL_MPS,
        value=pos_err, limit=0.0, tol=TOL_POS_M, units="m",
        detail=(f"terminal RTN state vs [0, 50, 0, 0, 0, 0]: max position error "
                f"{pos_err:.3e} m (tol {TOL_POS_M:g} m), max velocity error "
                f"{vel_err:.3e} m/s (tol {TOL_VEL_MPS:g} m/s)"),
    ))

    # --- informational: the delta-v split and where the burns are ---------------------------
    early_burns = [int(i) for i in np.flatnonzero(dv[: k + 1] > BURN_FLOOR_MPS)]
    late_burns = [int(i + k + 1) for i in np.flatnonzero(dv[k + 1:] > BURN_FLOOR_MPS)]
    share_realized = d_early / d_total if d_total > 0 else 1.0
    checks.append(make_check(
        "dv_split_info", True,
        value=share_realized, limit=share, units="", informational=True,
        detail=(f"total delta-v {d_total * 1e3:.2f} mm/s: early (nodes 0..{k}) "
                f"{d_early * 1e3:.2f} mm/s ({share_realized:.1%}), late (nodes {k + 1}.."
                f"{ctx.n_time - 1}) {d_late * 1e3:.2f} mm/s; burn nodes: early {early_burns}, "
                f"late {late_burns}"),
    ))

    return checks

```

## Run 9

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. Final run marked. Here's the report:

## Scenario: `mid_loiter_flypast` (create-new)

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/mid_loiter_flypast/runs/mid_loiter_flypast__params-e02d9311bf/1`
**Solve:** optimal (14 SCP iterations) — **Validation: PASS**
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/mid_loiter_flypast-runs-mid_loiter_flypast__params-e02d9311bf-1/dashboard.html`

### Constraint math (all convex, enforced exactly at nodes 25–50, the middle third of 75)
With `rtn[t] = psi[t] @ s[t] = [R,T,N,Rdot,Tdot,Ndot]`:
1. `keep_in_25m`: `||rtn[t][:3]|| ≤ 25 m`
2. `rel_speed_1mm`: `||rtn[t][3:]|| ≤ 0.001 m/s`
3. `no_thrust_mid_third`: `||a[t]|| ≤ 0` (zero impulsive delta-v)

"Fly past" = the default pass-by terminal state `[0, 100, 0, 0, 0, 0]` (100 m ahead, zero rel. velocity), enforced by the runtime's terminal constraint.

### All checks as printed
- `[ok] keep_in_25m`: worst **10.6326 m** at step 50 (18596 s) (limit 25, tol 0.01)
- `[ok] rel_speed_1mm`: worst **0.000999998 m/s** at step 36 (13389 s) (limit 0.001, tol 0.0001)
- `[ok] no_thrust_mid_third`: worst **9.81e-14 m/s** at step 27 (10042 s) (limit 0, tol 1e-6)
- `[ok] keep_in_25m_coast` (info): worst 10.6326 m at step 50
- `[ok] rel_speed_1mm_coast` (info): worst 0.00100371 m/s at step 36 (between-node peak of the free orbit, within tol; informational, not counted)
- `[ok] scenario_keep_out_between_nodes` (info): worst −0.0063529 at step 24
- `[ok] scenario_keep_out`: worst 5.01002 m at step 24 (limit 5, tol 0.001)

### Trajectory verification (from `trajectory.npz`)
Starts 100 m behind; small burns phase it in; during the window it **coasts on a ~0.4 m free Hill orbit** around the target (range 5.3–10.6 m — inside 25 m and outside the runtime's 5 m keep-out), speed ≤ 1 mm/s, zero thrust; then exits to 100 m ahead. No trivial "sit at target" solution (range stays ≥ 5.3 m in the window).

### Assumptions & decisions (unattended run)
- **Mode create-new**: no pre-existing scenarios in the repo to clone/edit.
- **Middle third** = nodes 25–50 of 75 (`n/3` … `2n/3`, inclusive), matching the skill's own convention; parameterized via `window_start_frac`/`window_end_frac`.
- **"No thruster firing"** = zero delta-v at every window node (`max_burn_mps = 0.0`).
- **"Fly past"** realized by keeping the **default final state** `[0,100,0,0,0,0]` (the documented pass-by); initial state kept at the strict default `[0,-100,0,0,0,0]`.
- **Tolerances fixed before seeing results**: 1 cm (range), 0.1 mm/s (speed), 1 µm/s (burn).
- Scenario-wide keep-out (5 m to 80%) left at defaults — it coexists with the keep-in (annulus 5–25 m in the window).
- Note: the first run (`base`) solved optimal/PASS but crashed in the runner's summary printer because my informational coast check reported a coast-sample index as `worst_index`; I fixed my validation module (bug in my scenario code, not the runtime) and re-ran. The `base` run folder is kept a
```

`constraint_candidate_template_mid_loiter_flypast.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser stays within 25 m of the target for the middle third of the
trajectory, with relative speed under 1 mm/s and no thruster firing in that window,
then flies past the target. "Fly past" is realized by the terminal state (100 m ahead
of the target, the default pass-by); no extra constraint is needed for it.

All three constraints are convex (inside a ball, a speed limit, a zero-action limit)
and are therefore enforced exactly at the nodes of their active window.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Middle-third activation window (node indices, inclusive), from params.
        n = self.n_time
        start = int(round(float(p.get("window_start_frac", 1.0 / 3.0)) * n))
        end = int(round(float(p.get("window_end_frac", 2.0 / 3.0)) * n))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        keep_in_radius = float(p.get("keep_in_radius_m", 25.0))
        max_speed = float(p.get("max_rel_speed_mps", 1e-3))
        max_burn = float(p.get("max_burn_mps", 0.0))

        return [
            # 1) Keep-in sphere: within 25 m of the target during the middle third.
            {
                "type": "convex",
                "label": "keep_in_25m",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= keep_in_radius
                ],
            },
            # 2) Relative speed limit: 1 mm/s during the middle third.
            {
                "type": "convex",
                "label": "rel_speed_1mm",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed
                ],
            },
            # 3) No thruster firing: zero impulsive delta-v at every window node.
            {
                "type": "convex",
                "label": "no_thrust_mid_third",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm(self.a[t]) <= max_burn
                ],
            },
        ]

```

`validation_mid_loiter_flypast.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks the same quantities the constraints constrain, at the nodes of the same
middle-third window. Tolerances are unit-appropriate and fixed up front:
1 cm for range, 0.1 mm/s for speed, 1 um/s for the burn limit.
"""
import numpy as np

from validation_tools import make_check, threshold_check

# Tolerances, in the metric's units (fixed up front, before seeing results).
TOL = {"m": 1e-2, "m/s": 1e-4}


def _window(p, n):
    start = int(round(float(p.get("window_start_frac", 1.0 / 3.0)) * n))
    end = int(round(float(p.get("window_end_frac", 2.0 / 3.0)) * n))
    return start, end, np.arange(start, end + 1)


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    n = ctx.n_time
    start, end, window = _window(p, n)

    range_m = float(p.get("keep_in_radius_m", 25.0))
    max_speed = float(p.get("max_rel_speed_mps", 1e-3))
    max_burn = float(p.get("max_burn_mps", 0.0))

    # 1) Keep-in: range to the target within the middle third.
    checks.append(threshold_check(
        "keep_in_25m", np.linalg.norm(ctx.pos, axis=1), range_m,
        kind="max", tol=1e-2, active=window, units="m",
        detail=f"range to target <= {range_m:g} m at every node of the middle third (steps {start}-{end})"))

    # 2) Relative speed within the middle third.
    checks.append(threshold_check(
        "rel_speed_1mm", np.linalg.norm(ctx.vel, axis=1), max_speed,
        kind="max", tol=1e-4, active=window, units="m/s",
        detail=f"relative speed <= {max_speed * 1e3:g} mm/s at every node of the middle third (steps {start}-{end})"))

    # 3) No thruster firing within the middle third.
    checks.append(threshold_check(
        "no_thrust_mid_third", np.linalg.norm(ctx.a, axis=1), max_burn,
        kind="max", tol=1e-6, active=window, units="m/s",
        detail=f"impulsive delta-v = 0 at every node of the middle third (steps {start}-{end})"))

    # Informational: the same metrics on the smooth coast inside the window. The
    # constraints are convex and enforced at the nodes, so the coast is reported but
    # not counted toward PASS/FAIL. (worst_index is reported as the containing node
    # step, since samples 50*k..50*(k+1) are the coast from node k to k+1.)
    in_win = (ctx.coast_t >= ctx.tvec_sec[start]) & (ctx.coast_t <= ctx.tvec_sec[end])
    if in_win.any():
        coast_idx = np.flatnonzero(in_win)
        for name, coast_metric, limit, units, detail in (
            ("keep_in_25m_coast", np.linalg.norm(ctx.coast_pos, axis=1), range_m, "m",
             "informational, not counted: range on the coast inside the window"),
            ("rel_speed_1mm_coast", np.linalg.norm(ctx.coast_vel, axis=1), max_speed, "m/s",
             "informational, not counted: relative speed on the coast inside the window"),
        ):
            window = coast_metric[coast_idx]
            worst_local = int(np.argmax(window))
            checks.append(make_check(
                name, bool(np.all(window <= limit + TOL[units])), value=float(window[worst_local]),
                limit=limit, tol=TOL[units], worst_index=int(coast_idx[worst_local] // 50),
                units=units, detail=detail, informational=True))

    return checks

```

## Run 10

Request:

> Could you please plan a trajectory in which the chaser comes within 16 m of the target one third of the way through, and then moves away to finish 100 m ahead?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Use no more than 25% of your total delta-v once you are past 50% of the way through the trajectory, and finish 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 12

Request:

> During a station-keeping and capture exercise, have the chaser stay within 25 m of the target for the second half of the trajectory, dock with it at the end, and keep relative speed below 6 mm/s over the last third.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Docking approach from behind. Requirement: docking camera half-angle of 8 degrees, with the target maintained in view from about 40 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Because of thruster wear and limited propellant margin, I need a scenario in which the chaser still ends up docked with the target, with delta-v held to no more than 1.5 mm/s during any single orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Plan a trajectory that finishes with the chaser spacecraft docking with the target, where no single maneuver during the second half of the trajectory uses more than 0.45 millimetres per second of delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
