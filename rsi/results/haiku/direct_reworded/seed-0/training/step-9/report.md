# Report

3 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> Because the thruster has to cool down after every burn, it can't fire again for about 65 minutes afterward, so plan the approach around that and finish by docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 7 nodes

Agent's final message:

```
**Stuck:** the scenario does not pass. The final run fails validation with solver status `stopped_unbounded`, so this is not a docking result I can report as achieved.

**What was built** (`OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_dock/`, create-new mode from the templates):

- **Cooldown:** the run is 75 nodes over five orbits, about 372 s per node. A 65-minute cooldown needs 11 nodes, so burns are allowed only at nodes 0, 11, 22, 33, 44, 55, 66. Any two burns are then at least 68 minutes apart. Off-grid burns are forced to zero.
- **Docking:** terminal state set to zero (`default_final_state_roe = [0,0,0,0,0,0]`), start left at the default `[0,-100,0,0,0,0]`.
- **Approach standoff (my own addition, not in your request):** keep the chaser at least 5 m from the target for nodes 0–72, with a 0.05 m solver margin. Without it, the first run docked at node 66 and waited, which the runner rejects.

**Results**

| Run | Solve | Result |
|---|---|---|
| `params-4242c27553/1` (no standoff) | optimal, 2 iter | FAIL: `docks_at_end_not_early`. Burns at nodes 0 and 44 (272 min apart), docked at node 66. The cooldown check passed. |
| `params-e6ad3e86ec/standoff-5m` (**final**) | `stopped_unbounded`, 26 iter | FAIL: `approach_standoff` (4.19 m vs 5 m), `docked_at_end_position` (1.35 m vs 0.01 m). Cooldown and velocity checks pass. |

**Diagnosis** (`--diagnose`): each constraint alone solves cleanly, but cooldown plus standoff together do not. Under the skill's protocol I stopped after one fix round and did not sweep parameters. Two readings are open:
1. The combination is infeasible with burns restricted to the 11-node grid (the final approach to a zero state at node 74 may not fit within the standoff).
2. It is a solver problem, since `stopped_unbounded` on a convex-plus-non-convex problem looks suspicious.

I did not tell which is true.

**Assumptions I made**
- "About 65 minutes" is a minimum gap between burns, measured from the start of a burn.
- Burns on a fixed 11-node grid are a restriction. It guarantees the cooldown but may cost feasibility or fuel versus free timing.
- The 5 m standoff is my choice, to stop early docking.
- `ctx.a` is in m/s, as the runner reports it.

**Next options:** (a) allow more burn nodes by using a finer grid, or drop the standoff to check whether the cooldown alone is the blocker; (b) keep the standoff but relax its window, which is a design choice you should make; (c) check the solver log for `stopped_unbounded` to rule out a numerical fault.

Nothing was committed, and git was not used. The dashboard for the final run is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_dock-runs-thruster_cooldown_dock__params-e6-43cc0b0eb0/dashboard.html`.
```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: thruster cooldown for the thruster_cooldown_dock scenario.

Requirement: after each burn the thruster cannot fire again for about 65 minutes.

Encoding (convex, exact at the nodes):
  Burns are only allowed on a fixed grid of nodes k = 0, K, 2K, ... where K is the smallest node
  spacing whose duration is at least the cooldown. Every node off the grid has a[t] = 0. Any two
  burns on the grid are then K nodes apart, i.e. at least the cooldown apart.
  Axis convention: a[t] is the RTN delta-v vector [R, T, N] (indices 0, 1, 2).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def burn_grid_nodes(tvec_sec, n_time, cooldown_s):
    """Burn-allowed nodes: every K-th node, K = smallest spacing whose duration covers the cooldown."""
    dt = float(tvec_sec[1] - tvec_sec[0])
    k = int(np.ceil(cooldown_s / dt - 1e-9))
    return list(range(0, n_time - 1, k))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = 60.0 * float(p.get("thruster_cooldown_min", 65.0))
        grid = set(burn_grid_nodes(self.tvec_sec, self.n_time, cooldown_s))
        off_grid = [t for t in range(self.n_time) if t not in grid]
        # Standoff (own choice, not from the request): keep the chaser at least standoff_radius_m
        # (plus a small solver margin) from the target up to standoff_last_idx, so the chaser
        # cannot dock early and wait. Position is RTN [R, T, N] = indices 0, 1, 2 of psi @ s.
        standoff_r = float(p.get("standoff_radius_m", 5.0)) + float(p.get("standoff_margin_m", 0.05))
        standoff_end = int(p.get("standoff_last_idx", self.n_time - 3))
        return [
            {
                "type": "convex",
                "label": "thruster_cooldown",
                "trigger_condition": {"type": "indices", "indices": off_grid},
                "constraint": lambda t: [self.a[t] == np.zeros(3)],
            },
            {
                "type": "non-convex",
                "label": "approach_standoff",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": standoff_end, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: standoff_r - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_thruster_cooldown_dock.py`:

```python
"""Validation for the thruster_cooldown_dock scenario.

Checks, computed from the solved actions and states (not from the constraint's own variables):
  1. no_burn_between_grid_nodes: |a| is zero (<= 1e-6 m/s) at every node off the burn grid.
  2. thruster_cooldown_min_gap: the time between consecutive burns (|a| > burn_threshold_mps)
     is at least the cooldown (65 min), with a 1 s tolerance.
  3. docked_at_end_position / docked_at_end_velocity: the final node is at the target
     (RTN position and velocity within the docking limits).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    n = ctx.n_time
    cooldown_s = 60.0 * float(p.get("thruster_cooldown_min", 65.0))
    burn_thr = float(p.get("burn_threshold_mps", 1e-3))
    dt = float(ctx.tvec_sec[1] - ctx.tvec_sec[0])
    k = int(np.ceil(cooldown_s / dt - 1e-9))
    grid = set(range(0, n - 1, k))  # same burn-allowed nodes as the constraint

    norms = np.linalg.norm(ctx.a, axis=1)  # m/s

    # 1. Burns only on the grid
    off_grid = np.array([t for t in range(n) if t not in grid], dtype=int)
    checks.append(threshold_check("no_burn_between_grid_nodes", norms, 0.0, kind="max", tol=1e-6,
                                  active=off_grid, units="m/s",
                                  detail=f"burn grid nodes {sorted(grid)}"))

    # 2. Cooldown between actual burns
    burn_idx = np.flatnonzero(norms > burn_thr)
    tol_s = 1.0
    if burn_idx.size >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_idx])
        worst = int(np.argmin(gaps))
        min_gap = float(gaps[worst])
        passed = bool(min_gap >= cooldown_s - tol_s)
        worst_idx = int(burn_idx[worst + 1])
    else:
        min_gap, passed, worst_idx = None, True, None
    checks.append(make_check("thruster_cooldown_min_gap", passed, value=min_gap, limit=cooldown_s, tol=tol_s,
                             worst_index=worst_idx, units="s",
                             detail=f"burn nodes {burn_idx.tolist()} (|a| > {burn_thr:g} m/s); "
                                    f"gaps in minutes {[round(g / 60.0, 2) for g in np.diff(ctx.tvec_sec[burn_idx]).tolist()]}"))

    # 3. Standoff from the target until the final approach (position norm, RTN; independent of the constraint)
    standoff_r = float(p.get("standoff_radius_m", 5.0))
    standoff_end = int(p.get("standoff_last_idx", n - 3))
    standoff_window = np.arange(0, standoff_end + 1)
    checks.append(threshold_check("approach_standoff", np.linalg.norm(ctx.pos, axis=1), standoff_r, kind="min", tol=1e-3,
                                  active=standoff_window, units="m",
                                  detail=f"nodes 0..{standoff_end} (position norm from the target)"))

    # 4. Docked at the final node
    last = np.array([n - 1], dtype=int)
    pos_norm = np.linalg.norm(ctx.pos, axis=1)
    vel_norm = np.linalg.norm(ctx.vel, axis=1)
    checks.append(threshold_check("docked_at_end_position", pos_norm, float(p.get("docking_pos_limit_m", 0.01)),
                                  kind="max", tol=1e-3, active=last, units="m"))
    checks.append(threshold_check("docked_at_end_velocity", vel_norm, float(p.get("docking_vel_limit_mps", 0.001)),
                                  kind="max", tol=1e-4, active=last, units="m/s"))

    return checks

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
- T10 (other constraint): missed by 6.7 mm/s
- T10 (other constraint): missed by 0.0224 m

Agent's final message:

```
The scenario is built and run, and it **fails**. The 12 cm/min pace can't be met with this runtime's fixed horizon, so I left the requirement as stated and did not loosen anything.

**Why the pace fails:** the chaser needs 60 m ÷ 0.002 m/s = 500 min to reach contact at 12 cm/min. The horizon is 5 chief orbits. The period is about 5,505 s (from the runtime's 6738.14 km orbit), so the horizon is about 27,523 s (459 min). The best possible average is therefore 60 m ÷ 459 min ≈ **13.08 cm/min**, for any trajectory. The average depends only on the start range, the contact time and the horizon, so no solver setting changes it.

**Final run** (`approach_60m_pace_12cmmin__params-4a99fe8b76/probe-scaled-rate`):
- Solve: `stopped_unbounded` after 24 iterations. Validation: **FAIL**.
- `avg_closing_pace`: FAIL. Measured 2.21 mm/s (13.25 cm/min) against the 0.2 cm/min... i.e. 12 cm/min (0.002 m/s) limit.
- `range_nonincreasing_rate`: FAIL. Worst 8.1e-4 m²/s at step 4 against a 1e-4 tolerance.
- `range_increase_node`: FAIL. Range rises 38.5 mm at step 4 against a 1 mm tolerance.
- `reaches_contact`: pass (2.6e-7 m at the final step).
- `scenario_keep_out` and `docks_at_end_not_early`: pass.

The `range_nonincreasing_rate` and `range_increase_node` failures come from the solve, which did not converge. The diagnosis (`diagnose.json`) shows the monotone-range row alone triggers `stopped_unbounded`. With no scenario constraints the solve is optimal, but the pace check still fails. I did not find the cause of the solver failure, and I stopped after one fix round as the skill requires.

**Decisions I made (unattended run):**
- Start at 60 m along −T: `initial_state_roe = [0, -60, 0, 0, 0, 0]`, since the prompt gives the start range.
- End at contact: `default_final_state_roe = [0, 0, 0, 0, 0, 0]`, since the prompt asks to reach contact.
- "Never increase" is enforced as R·Ṙ + T·Ṫ + N·Ṅ ≤ 0 (range times range rate) at each node and along the coasts, with the row scaled by 1e3 to mm·m/s.
- The 12 cm/min limit is exact (0.002 m/s), with a 1e-6 m/s validation tolerance. I did not add the "roughly" slack.
- The pace is validated only, not added as a solver constraint, because it is fixed by the endpoints and horizon.

**Options for you to decide:**
1. Accept a pace of about 13.1 cm/min (≈ 0.00218 m/s) for this horizon.
2. Start closer: the horizon allows a 12 cm/min pace from at most about 55 m.
3. Extend the horizon to at least 500 min (about 5.4 orbits). That is a runtime change, which I did not make.

Also, the monotone-range row makes the solver fail, so that needs a fix before any approach result can be trusted.

Files are in `OCP Gen Results/rpod-constraint-integration/scenarios/approach_60m_pace_12cmmin/`. The dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/approach_60m_pace_12cmmin-runs-approach_60m_pace_12cmmin__par-4acffe0776/dashboard.html`. Earlier runs (`baseline-60m-12cmmin`, `probe-scaled-rate`) are kept as the run histor
```

`constraint_candidate_template_approach_60m_pace_12cmmin.py`:

```python
"""Scenario SCP file: constraints for approach_60m_pace_12cmmin.

Requirement: close from about 60 m to contact, never let the range increase.

Mapping (RTN, state order from SCENARIO_API): R = index 0, T = index 1, N = index 2.
Range to target is |[R, T, N]|. Its rate has the sign of R*Rdot + T*Tdot + N*Ndot
(= range * range_rate), so requiring that product <= 0 means the range never increases.

The 12 cm/min average closing pace depends only on the start range, the contact range and
the fixed horizon, so it is checked in validation, not added as a solver constraint.
"""
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # row is scaled by 1e3: units mm*m/s, so the solver sees values of order 1 instead of 1e-4
        rate_tol = float(p.get("rate_tol_m2ps", 1e-4)) * 1e3  # m^2/s -> mm*m/s

        def range_times_rate(z_row, psi_row):
            # rtn = [R, T, N, Rdot, Tdot, Ndot]; feasible when <= 0 (range not increasing)
            rtn = psi_row @ z_row[:self.nx]
            return 1e3 * jnp.dot(rtn[:3], rtn[3:6])

        return [
            {
                "type": "non-convex",
                "label": "range_nonincreasing",
                "trigger_condition": {"type": "always"},
                "row_func": range_times_rate,
                "tol": rate_tol,
            },
        ]

```

`validation_approach_60m_pace_12cmmin.py`:

```python
"""Validation for approach_60m_pace_12cmmin.

Checks:
  range_nonincreasing_rate   R*Rdot + T*Tdot + N*Ndot <= tol at every row (the solver constraint, same quantity)
  range_increase_node        range(k+1) - range(k) <= tol at every step (independent: from the position norm)
  reaches_contact            final range below the contact radius
  avg_closing_pace           (range_start - range_contact) / elapsed time <= 12 cm/min
Coast-sample rate is reported as informational.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    rate_tol = float(p.get("rate_tol_m2ps", 1e-4))
    inc_tol = float(p.get("range_increase_tol_m", 1e-3))
    pace_limit = float(p.get("max_avg_closing_mps", 0.002))
    pace_tol = float(p.get("pace_tol_mps", 1e-6))
    contact_m = float(p.get("contact_radius_m", 0.01))

    # Named columns, computed independently of the solver expression
    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]
    Rd = ctx.vel[:, 0]
    Td = ctx.vel[:, 1]
    Nd = ctx.vel[:, 2]
    rng = np.sqrt(R ** 2 + T ** 2 + N ** 2)
    rows = np.arange(ctx.n_time - 1)

    rate = R * Rd + T * Td + N * Nd
    checks.append(threshold_check("range_nonincreasing_rate", rate, 0.0, kind="max", tol=rate_tol,
                                  active=rows, units="m^2/s"))

    # Coast samples are 50 per interval; report the worst one as a node index (sample // 50)
    coast_rate = np.sum(ctx.coast_pos * ctx.coast_vel, axis=1)
    worst_sample = int(np.argmax(coast_rate))
    checks.append(make_check("range_nonincreasing_coast", bool(coast_rate.max() <= rate_tol),
                             value=float(coast_rate.max()), limit=0.0, tol=rate_tol,
                             worst_index=min(worst_sample // 50, ctx.n_time - 1), units="m^2/s",
                             detail="coast samples between nodes (informational)", informational=True))

    step_increase = np.diff(rng)
    checks.append(threshold_check("range_increase_node", step_increase, 0.0, kind="max", tol=inc_tol,
                                  units="m"))

    checks.append(make_check("reaches_contact", bool(rng[-1] < contact_m), value=float(rng[-1]),
                             limit=contact_m, units="m", worst_index=int(ctx.n_time - 1)))

    idx = np.flatnonzero(rng < contact_m)
    c = int(idx[0]) if idx.size else ctx.n_time - 1
    elapsed = float(ctx.tvec_sec[c] - ctx.tvec_sec[0])
    avg = float((rng[0] - rng[c]) / elapsed) if elapsed > 0 else float("nan")
    horizon = float(ctx.tvec_sec[-1] - ctx.tvec_sec[0])
    min_possible = float(rng[0] / horizon) if horizon > 0 else float("nan")
    detail = (f"start range {rng[0]:.3f} m, contact at step {c} (t = {ctx.tvec_sec[c]:.0f} s), "
              f"elapsed {elapsed:.0f} s; limit 12 cm/min = {pace_limit * 60 * 100:g} cm/min. "
              f"Fixed horizon {horizon:.0f} s allows at best {min_possible * 60 * 100:.2f} cm/min "
              f"for this start range")
    checks.append(make_check("avg_closing_pace", bool(avg <= pace_limit + pace_tol), value=avg,
                             limit=pace_limit, tol=pace_tol, worst_index=c, units="m/s", detail=detail))

    return checks

```

## Run 3

Request:

> Trajectory specification: the chaser shall pass within 2 m of a waypoint located 40 m behind and 15 m below the target at the midpoint of the trajectory, and shall subsequently pass by the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 34.7 m

Agent's final message:

```
The scenario solved to optimal in one iteration and passes validation. Its run is marked final.

**Requirement:** pass within 2 m of a waypoint 40 m behind and 15 m below the target at the midpoint, then pass by the target.

**Result: PASS** (`waypoint_midpoint_behind40_below15`, run `main`)

| Check | Result | Limit |
|---|---|---|
| `waypoint_midpoint_distance` | 1.90 m at node 37 (t* = 13761.3 s) | ≤ 2 m |
| `waypoint_closest_approach_at_midpoint` | closest node is 37 | must be 37 |
| `passes_target_after_waypoint` | T = −39.98 m at midpoint, T ≥ 0 from node 50, T = +100 m at end | sign change after midpoint |
| `waypoint_coast_min_distance` (informational) | 1.896 m | ≤ 2 m |
| `scenario_keep_out` (runner) | 10.8 m worst | ≥ 5 m to 80% |

The midpoint distance sits at 1.9 m because the solver puts the trajectory on the tightened constraint boundary, which is expected. The distance-vs-time figure shows the chaser reaching the waypoint at 2.5 orbits, and the R–T plot shows it passing the target and ending 100 m ahead.

**Decisions I made without asking (unattended run):**
- **Mode:** create-new, with no source scenario.
- **Mapping:** below = −R (R = −15 m), behind = −T (T = −40 m), N = 0 because the spec gives no lateral offset.
- **Midpoint:** t* = 0.5 × (t_end − t_0) + t_0, the node nearest t*, which is node 37 of 75.
- **Margin:** the convex constraint uses a 1.9 m radius, 0.1 m tighter than 2 m. The check stays at 2 m.
- **Pass-by:** I kept the default terminal state [0, 100, 0, 0, 0, 0] m, which is a pass-by, and added a validation check for the T sign change after the waypoint.
- **Initial state:** default [0, −100, 0, 0, 0, 0] m.
- **Closest approach:** the check requires the nearest node to the waypoint over the whole trajectory to be the midpoint node. This is stricter than the 2 m check and is the reading I chose for "passes at the midpoint".

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/waypoint_midpoint_behind40_below15/` (constraint, validation, plotting, plot config, `case_params.json`, README). Run folder: `.../runs/waypoint_midpoint_behind40_below15__params-b76b142203/main/`. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/waypoint_midpoint_behind40_below15-runs-waypoint_midpoint_beh-454e4ffe5a/dashboard.html`.

I did not commit anything, and git was not used in this run.
```

`constraint_candidate_template_waypoint_midpoint_behind40_below15.py`:

```python
"""Scenario SCP: the chaser passes within 2 m of a waypoint at the trajectory midpoint.

RTN mapping (state order [R, T, N] = indices 0, 1, 2):
    below  = -R  ->  R = -15 m   (index 0)
    behind = -T  ->  T = -40 m   (index 1)
    N            ->  N =   0 m   (index 2; the request gives no lateral offset)
Waypoint W = [R, T, N] = [-15, -40, 0] m.

Midpoint: t* = frac * (tvec[-1] - tvec[0]) + tvec[0] with frac = 0.5; the node nearest t* is the
active node k* (n_time = 75, so k* = 37). The constraint is convex: a ball of radius r_con about W at
node k*, enforced exactly. r_con = 1.9 m is tighter than the requested 2 m by a 0.1 m margin.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p.get("waypoint_time_frac", 0.5))
        behind_m = float(p.get("waypoint_behind_m", 40.0))
        below_m = float(p.get("waypoint_below_m", 15.0))
        r_con = float(p.get("waypoint_constraint_radius_m", 1.9))

        tvec = np.asarray(self.tvec_sec, dtype=float)
        t_star = frac * (tvec[-1] - tvec[0]) + tvec[0]
        k_star = int(np.argmin(np.abs(tvec - t_star)))

        # [R, T, N] of the waypoint: R = -below (index 0), T = -behind (index 1), N = 0 (index 2)
        wp = np.array([-below_m, -behind_m, 0.0])

        return [
            {
                "type": "convex",
                "label": "waypoint_midpoint",
                "trigger_condition": {"type": "indices", "indices": [k_star]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= r_con],
            },
        ]

```

`validation_waypoint_midpoint_behind40_below15.py`:

```python
"""Validation: the chaser passes within 2 m of the midpoint waypoint, then passes by the target.

Recomputed independently of the constraint file:
    W = [R, T, N] = [-below, -behind, 0] from the request words (below = -R, behind = -T).
    t* = frac * (tvec[-1] - tvec[0]) + tvec[0]; the node nearest t* is checked.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    frac = float(p.get("waypoint_time_frac", 0.5))
    behind_m = float(p.get("waypoint_behind_m", 40.0))
    below_m = float(p.get("waypoint_below_m", 15.0))
    tol_m = float(p.get("waypoint_tol_m", 2.0))
    num_tol = 1e-3

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    pos = np.asarray(ctx.pos, dtype=float)  # (n, 3) RTN [m]
    W = np.array([-below_m, -behind_m, 0.0])

    t_star = frac * (tvec[-1] - tvec[0]) + tvec[0]
    k = int(np.argmin(np.abs(tvec - t_star)))
    d_nodes = np.linalg.norm(pos - W, axis=1)
    checks = []

    # 1. Distance at the node nearest the midpoint (counted).
    d_mid = float(d_nodes[k])
    checks.append(make_check(
        "waypoint_midpoint_distance",
        passed=d_mid <= tol_m + num_tol,
        value=d_mid, limit=tol_m, tol=num_tol, worst_index=k, units="m",
        detail=f"t*={t_star:.1f} s, node {k} at {tvec[k]:.1f} s, W=[R,T,N]={W.tolist()} m",
    ))

    # 2. The closest node to W over the whole trajectory must be the midpoint node (counted).
    k_min = int(np.argmin(d_nodes))
    checks.append(make_check(
        "waypoint_closest_approach_at_midpoint",
        passed=(k_min == k),
        value=float(d_nodes[k_min]), limit=None, tol=None, worst_index=k_min, units="m",
        detail=f"closest node {k_min} at {tvec[k_min]:.1f} s (distance {d_nodes[k_min]:.3f} m); expected node {k}",
    ))

    # 3. Pass by the target after the waypoint (counted): behind it at t*, ahead of it at the end,
    #    and the along-track coordinate T crosses zero at some node after the midpoint.
    T = pos[:, 1]
    after = np.nonzero(T[k + 1:] >= 0.0)[0]
    j_cross = int(k + 1 + after[0]) if after.size else -1
    pass_ok = (T[k] < 0.0) and (j_cross > 0) and (T[-1] > 0.0)
    checks.append(make_check(
        "passes_target_after_waypoint",
        passed=bool(pass_ok),
        value=float(T[j_cross]) if j_cross >= 0 else None, limit=0.0, tol=None,
        worst_index=j_cross if j_cross >= 0 else None, units="m",
        detail=f"T at midpoint {T[k]:.2f} m; first node with T>=0 after midpoint: {j_cross}; "
               f"terminal T {T[-1]:.2f} m",
    ))

    # 4. Informational: closest approach to W along the coast between nodes.
    coast_pos = getattr(ctx, "coast_pos", None)
    coast_t = getattr(ctx, "coast_t", None)
    if coast_pos is not None and coast_t is not None:
        d_coast = np.linalg.norm(np.asarray(coast_pos, dtype=float) - W, axis=1)
        m = int(np.argmin(d_coast))
        checks.append(make_check(
            "waypoint_coast_min_distance",
            passed=bool(d_coast[m] <= tol_m + num_tol),
            value=float(d_coast[m]), limit=tol_m, tol=num_tol, worst_index=None, units="m",
            detail=f"minimum over coast samples at {float(np.asarray(coast_t)[m]):.1f} s",
            informational=True,
        ))

    return checks

```

## Run 4

Request:

> Plan a docking with the target from behind, with the requirement that whenever the chaser is within 8 m of the target, its radial and cross-track offsets stay within 0.75 m of the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

Agent's final message:

```
The docking scenario is written and its final run passes validation, but the solver did not converge. The returned trajectory should not be treated as a certified optimum.

**Solve status:** `stopped_unbounded` after 13 SCvx iterations. The log shows repeated iteration rejections, CLARABEL and ECOS solver errors, and the solver returning the last accepted iterate. The runner's validation is PASS on that iterate, and the skill's "max_iter" warning exemption doesn't cover this status, so I did not change any solver settings to force a clean solve.

**Validation on the returned trajectory:**
- `zone_offset_band`: worst max(|R|,|N|) = 0.749997 m at node 66, limit 0.75 m (tol 1e-3). Pass.
- `zone_entry_keep_out`: worst range 8.000 m at node 65, limit 8 m. Pass.
- `zone_keep_in`: worst range 7.32 m at node 66, limit 8 m. Pass.
- Automatic checks: `scenario_keep_out` 9.17 m vs. 5 m, pass; `docks_at_end_not_early`, pass (docked at node 73).

**Assumptions and choices:**
- **Band reading:** "radial and cross-track offsets stay within 0.75 m" is read per component, |R| ≤ 0.75 and |N| ≤ 0.75 m (a square band). A cylinder of radius 0.75 m would be stricter.
- **Zone:** "within 8 m of the target" is the full range ‖(R,T,N)‖ ≤ 8 m.
- **Entry node:** `zone_start_idx = 66`, the first node within 8 m of the no-constraint baseline (6.49 m at node 66; 8.31 m at node 65). Taken from a tagged baseline run, which is kept in the run history.
- **Split:** following the skill's rule r2, the requirement is encoded as a non-convex keep-out (range ≥ 8 m on nodes 0–65), a convex band (|R|, |N| ≤ 0.75 m on nodes 66–74), and a convex keep-in (range ≤ 8 m on nodes 66–74). The keep-in and keep-out rows are my mechanism, not requested limits, and are reported as their own checks.
- **Terminal state:** set to the target, `[0,0,0,0,0,0]`, rather than the default pass-by, because the request is to dock.
- **Initial state:** unchanged, `[0,-100,0,0,0,0]` (100 m behind the target, along −T).

**Probe check:** before the solve, the band validator classified hand-picked points correctly: an inside-band point passed, a point 2 m radially off inside 8 m failed, and a point straight radially above failed.

**Files and runs:**
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_8m_band/`
- Final run (marked with `--final`): `runs/dock_behind_8m_band__params-6f56cd24c7/1/`
- Baseline run, no constraints: `runs/dock_behind_8m_band__params-dedff0eebe/baseline/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_8m_band-runs-dock_behind_8m_band__params-6f56cd24c7-1/dashboard.html`

**What's needed:** the converged result. The next step would be to diagnose the solver failure, for example by re-running with `--diagnose` to see whether a constraint is driving the iterations into the unbounded region, or by reporting it as a runtime issue. I stopped here: the skill's guardrails don't allow solver tuning to force a solve, and the di
```

`constraint_candidate_template_dock_behind_8m_band.py`:

```python
"""Docking from behind: inside 8 m of the target, |R| and |N| stay within 0.75 m of the along-track axis.

Axis mapping (state order in RTN is [R, T, N] = indices 0, 1, 2):
    radial R = index 0, along-track T = index 1 (the approach axis), cross-track N = index 2.
    rtn = psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot]; range to target = ||rtn[:3]||.

Split of "whenever within R_zone, offsets hold" (k0 = zone_start_idx, first node within R_zone in the
baseline approach, read from the tagged no-constraint run):
    (1) non-convex keep-out  ||r|| >= R_zone on nodes 0..k0-1  (outside the zone before entry)
    (2) convex  |R| <= L, |N| <= L  on nodes k0..end           (offset band once inside)
    (3) convex  ||r|| <= R_zone     on nodes k0..end           (stays inside once entered)
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R_zone = float(p.get("zone_radius_m", 8.0))
        L = float(p.get("offset_limit_m", 0.75))
        k0 = int(p.get("zone_start_idx", 66))
        last = self.n_time - 1
        zone_from_entry = {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True}

        return [
            {
                "type": "non-convex",
                "label": "zone_entry_keep_out",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True},
                # feasible when <= 0: R_zone - ||r|| <= 0, i.e. ||r|| >= R_zone (outside the zone before entry)
                "row_func": lambda z_row, psi_row: R_zone - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "zone_offset_band",
                "trigger_condition": zone_from_entry,
                # |R| <= L and |N| <= L (along-track T unconstrained)
                "constraint": lambda t: [
                    cp.abs((self.psi[t] @ self.s[t])[0]) <= L,
                    cp.abs((self.psi[t] @ self.s[t])[2]) <= L,
                ],
            },
            {
                "type": "convex",
                "label": "zone_keep_in",
                "trigger_condition": zone_from_entry,
                # stays within R_zone of the target once entered
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= R_zone],
            },
        ]

```

`validation_dock_behind_8m_band.py`:

```python
"""Validation for dock_behind_8m_band.

Computed independently from named position columns (R = pos[:, 0], T = pos[:, 1], N = pos[:, 2]),
not from the constraint's expression or indices.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R_zone = float(p.get("zone_radius_m", 8.0))
    L = float(p.get("offset_limit_m", 0.75))
    k0 = int(p.get("zone_start_idx", 66))
    tol = 1e-3  # m
    n = ctx.n_time

    pos = np.asarray(ctx.pos, dtype=float)
    R = pos[:, 0]
    N = pos[:, 2]
    rng = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + pos[:, 2] ** 2)
    offset = np.maximum(np.abs(R), np.abs(N))  # worst of radial and cross-track offset from the T axis

    checks = []

    # Requested: whenever within R_zone, |R| <= L and |N| <= L, judged at nodes with actual range <= R_zone.
    inside = np.flatnonzero(rng <= R_zone)
    checks.append(threshold_check(
        "zone_offset_band", offset, L, kind="max", tol=tol, active=inside, units="m",
        detail=f"max(|R|,|N|) at nodes with range <= {R_zone:g} m (requested band |R|,|N| <= {L:g} m)"))

    # Own split: outside the zone before the entry node k0 (not a requested limit).
    before = np.arange(0, k0)
    checks.append(threshold_check(
        "zone_entry_keep_out", rng, R_zone, kind="min", tol=tol, active=before, units="m",
        detail=f"range >= {R_zone:g} m on nodes 0..{k0 - 1} (split of the implication)"))

    # Own split: stays within R_zone from the entry node onward (not a requested limit).
    after = np.arange(k0, n)
    checks.append(threshold_check(
        "zone_keep_in", rng, R_zone, kind="max", tol=tol, active=after, units="m",
        detail=f"range <= {R_zone:g} m on nodes {k0}..{n - 1} (split of the implication)"))

    return checks

```

## Run 5

Request:

> Chaser circles target, 10 m to 20 m distance, middle third of trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes and is marked as the final run. The chaser holds its range to the target between 10 m and 20 m over the middle third of the trajectory.

**Mode:** create-new. No source scenario was named, and the `scenarios/` folder did not exist yet.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_circle_range_10_20m_mid/`, with the SCP, validation, plotting, plot-config, `case_params.json` and `README.md`.

**Constraints (RTN, target at origin, `||r||` = range over R, T, N):**
1. Upper bound, convex: `||r|| <= 19.95 m` on the window. The 0.05 m margin is a stated tightening, so the requested 20 m is checked with a 1 mm tolerance.
2. Lower bound, non-convex keep-out sphere: `||r|| >= 10.05 m` on the window. Same 0.05 m margin, same 1 mm check at 10 m.

**Window:** nodes with `idx/(n_time-1)` in [1/3, 2/3], inclusive. That is nodes 25 to 49 of 75 nodes (0 to 74). The constraint, validation and plots all use this node set.

**Assumptions and choices:**
- "Circles" is read as the chaser keeping a 10 to 20 m range band. The constraints bound range only and do not force a circular path. If you want actual circling, that needs an additional constraint.
- Initial state is the default `[0, -100, 0, 0, 0, 0]`. Final state is the default pass-by `[0, 100, 0, 0, 0, 0]`, because nothing in the request implies docking.
- The scenario-wide 5 m keep-out is untouched. The 10 m lower bound is my own constraint.

**Run:** `chaser_circle_range_10_20m_mid__params-70a5e3f247/1`, marked final with `--final`.
- Solve: optimal, 4 iterations.
- Validation: **PASS**.

| Check | Result | Limit | Status |
|---|---|---|---|
| `range_max_20m_middle_third` | worst 19.95 m at step 41 | 20 m (tol 1 mm) | ok |
| `range_min_10m_middle_third` | worst 10.073 m at step 37 | 10 m (tol 1 mm) | ok |
| `coast_range_min_m` | 10.05 m | 10 m | ok (informational) |
| `coast_range_max_m` | 20.133 m | 20 m | info, not judged |
| `range_lower_10m_between_nodes` | -1.9e-6 | ≤ 0 | ok (informational) |
| `scenario_keep_out_between_nodes` | -5.04 | ≤ 0 | ok (informational) |
| `scenario_keep_out` | 10.073 m at step 37 | 5 m until 80% | ok |

The between-node range peaks at 20.13 m, about 0.13 m above the 20 m bound. Nothing enforces the upper bound between nodes, and the check is informational only, so it is not counted in PASS/FAIL. The dashboard path is `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/chaser_circle_range_10_20m_mid-runs-chaser_circle_range_10_20-c9ce6fec54/dashboard.html`. I did not open the figures to inspect them by eye.
```

`constraint_candidate_template_chaser_circle_range_10_20m_mid.py`:

```python
"""Scenario SCP file: chaser holds a 10 m to 20 m range band around the target over the middle third.

Math (RTN, target at origin, r = [R, T, N] = psi[t] @ s[t] indices 0..2):
    10 m <= ||r_pos|| <= 20 m    for every node t with window_start <= t <= window_end

Window: node fraction idx/(n_time-1) in [window_start_frac, window_end_frac] (inclusive, see
case_params.json); the same node set is used in the constraint, validation and plots.

Rows:
  - upper bound ||r|| <= max - margin : convex (ball), enforced exactly at the nodes.
  - lower bound ||r|| >= min + margin : non-convex keep-out sphere (row_func), enforced softly and
    along the coasts between nodes by the runtime. The margin is a stated tightening so the soft
    row lands on the requested 10 m.
"""
import math

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def middle_window_idx(n_time, f0, f1):
    """Inclusive node window for the fraction range [f0, f1] (idx/(n_time-1) in [f0, f1])."""
    i0 = math.ceil(f0 * (n_time - 1) - 1e-9)
    i1 = math.floor(f1 * (n_time - 1) + 1e-9)
    return i0, i1


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_min = float(p.get("min_range_m", 10.0))
        r_max = float(p.get("max_range_m", 20.0))
        margin = float(p.get("constraint_margin_m", 0.05))
        f0 = float(p.get("window_start_frac", 1.0 / 3.0))
        f1 = float(p.get("window_end_frac", 2.0 / 3.0))
        i0, i1 = middle_window_idx(self.n_time, f0, f1)
        trig_nodes = {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True}
        # Rows are over n_time-1 steps for non-convex; i1 < n_time-1 so the same window applies.
        return [
            {
                # RTN position = indices 0..2 of psi @ s (R, T, N)
                "type": "convex",
                "label": "range_upper_20m",
                "trigger_condition": trig_nodes,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_max - margin
                ],
            },
            {
                # Keep-out sphere of radius r_min: positive (violated) when inside it
                "type": "non-convex",
                "label": "range_lower_10m",
                "trigger_condition": trig_nodes,
                "row_func": lambda z_row, psi_row: (r_min + margin)
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_chaser_circle_range_10_20m_mid.py`:

```python
"""Validation: chaser range to target stays in [10 m, 20 m] at every node of the middle third.

Range is computed independently from the named RTN columns (R = pos[:,0], T = pos[:,1], N = pos[:,2]),
not from the constraint's expression. Window is the same inclusive node set as the constraint
(node fraction idx/(n_time-1) in [window_start_frac, window_end_frac]).
"""
import math

import numpy as np

from validation_tools import make_check, threshold_check


def _window_idx(n_time, f0, f1):
    i0 = math.ceil(f0 * (n_time - 1) - 1e-9)
    i1 = math.floor(f1 * (n_time - 1) + 1e-9)
    return i0, i1


def run_all_validations(ctx):
    p = ctx.params
    r_min = float(p.get("min_range_m", 10.0))
    r_max = float(p.get("max_range_m", 20.0))
    tol = float(p.get("validation_tol_m", 1e-3))
    f0 = float(p.get("window_start_frac", 1.0 / 3.0))
    f1 = float(p.get("window_end_frac", 2.0 / 3.0))
    i0, i1 = _window_idx(ctx.n_time, f0, f1)
    active = np.arange(i0, i1 + 1)

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]
    rng = np.sqrt(R ** 2 + T ** 2 + N ** 2)

    checks = []
    checks.append(threshold_check("range_max_20m_middle_third", rng, r_max, kind="max", tol=tol,
                                  active=active, units="m"))
    checks.append(threshold_check("range_min_10m_middle_third", rng, r_min, kind="min", tol=tol,
                                  active=active, units="m"))

    # Informational: range between nodes (coast samples 50*k .. 50*(k+1) belong to node k -> k+1).
    c_R = ctx.coast_pos[:, 0]
    c_T = ctx.coast_pos[:, 1]
    c_N = ctx.coast_pos[:, 2]
    c_rng = np.sqrt(c_R ** 2 + c_T ** 2 + c_N ** 2)
    s0, s1 = 50 * i0, 50 * i1  # samples from node i0 through node i1 inclusive
    c_win = c_rng[s0:s1 + 1]
    if c_win.size:
        checks.append(make_check("coast_range_min_m", bool(c_win.min() >= r_min - tol), value=float(c_win.min()),
                                 limit=r_min, tol=tol, units="m", informational=True,
                                 detail="between-node samples, middle third (not judged)"))
        checks.append(make_check("coast_range_max_m", bool(c_win.max() <= r_max + tol), value=float(c_win.max()),
                                 limit=r_max, tol=tol, units="m", informational=True,
                                 detail="between-node samples, middle third (not judged)"))

    return checks

```

## Run 6

Request:

> Consecutive burns must never be less than 25 minutes apart, and the trajectory should end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes on the first solve and is marked as the final run.

**Result:** `burn_gap25min_end50m_ahead`, solve optimal in 2 iterations, validation PASS.

| Check | Result | Limit |
|---|---|---|
| `burn_gap_min` | 3719 s (62 min) between the closest burns (nodes 60 and 70) | ≥ 1500 s |
| `burns_off_slot` | 3.7e-13 m/s | ≤ 1e-6 m/s |
| `terminal_ahead_T` | final RTN = [-0.0, 50.0, -0.0] m | 50 m ± 0.5 m |
| `scenario_keep_out` (runtime, not mine) | 5.24 m minimum | ≥ 5 m |

Four burns were used, at nodes 0, 10, 60 and 70.

**Decisions I made without asking:**
- **Burn spacing is enforced by a slot grid.** "Never less than 25 min apart" is an either-or between every pair of burns, which the convex solver cannot enforce exactly. The 1500 s rule with dt = 371.9 s gives a minimum of 5 nodes (1860 s); 4 nodes is 1488 s and too short. So burns are allowed only at nodes 0, 5, …, 70 and forced to zero elsewhere. This is a stronger restriction than the requirement strictly states: it rules out burns off this grid, even ones that would respect the 25 min spacing. The validator checks the actual burn times independently.
- **Terminal state changed to 50 m ahead.** `default_final_state_roe` is now `[0, 50, 0, 0, 0, 0]`, down from the default 100 m. "Ahead" is +T. The initial state stays at the default `[0, -100, 0, 0, 0, 0]`.
- **Tolerances:** burn active above 0.1 mm/s; terminal ±0.5 m.

**Files:** the scenario is in `OCP Gen Results/rpod-constraint-integration/scenarios/burn_gap25min_end50m_ahead/`. The run is in `runs/burn_gap25min_end50m_ahead__params-f22db7c17f/1/`, and the dashboard is at `dashboards/scenarios/burn_gap25min_end50m_ahead-runs-burn_gap25min_end50m_ahead__p-bc7ece9f36/dashboard.html`.

I did not run `--diagnose` or any fix rounds, since nothing failed. I did not commit anything, because git is blocked in this run and you didn't ask for a commit. The `Segoe UI` font warnings in the output are harmless.
```

`constraint_candidate_template_burn_gap25min_end50m_ahead.py`:

```python
"""Scenario SCP file: burn spacing for burn_gap25min_end50m_ahead.

Requirement: consecutive burns are never less than 25 min apart.
Mapping: burns are impulsive actions self.a[t] (RTN delta-v, m/s).

Encoding: a "burns at least G seconds apart" rule is a disjunction between every pair of nodes
closer than G, which the convex solver cannot enforce exactly. It is enforced exactly by
restricting burns to a slot grid: burns are allowed only at nodes t = 0, step, 2*step, ...,
where step = ceil(G / dt) is the smallest node count whose time span is at least G. Any two
burns are then at least step*dt apart. Every other node is forced to zero delta-v.
"""
import math

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_s = float(p.get("min_burn_gap_s", 1500.0))
        dt_s = float(self.tvec_sec[1] - self.tvec_sec[0])
        step = int(math.ceil(min_gap_s / dt_s))  # slot spacing in nodes (5 for 25 min at dt = 371.9 s)
        self.burn_slot_step = step
        blocked = [t for t in range(self.n_time) if t % step != 0]

        return [
            {
                "type": "convex",
                "label": "burn_slot_grid_min_gap",
                # off-slot nodes: no burn (RTN delta-v equals zero)
                "trigger_condition": {"type": "indices", "indices": blocked},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_burn_gap25min_end50m_ahead.py`:

```python
"""Validation for burn_gap25min_end50m_ahead.

Checks, evaluated on the solved trajectory (not on the solver's variables):
  1. burn_gap_min: the smallest time between successive active burns is >= min_burn_gap_s.
     Active burn = ||a[t]|| above burn_active_mps. Computed from tvec_sec of the burn nodes.
  2. burns_off_slot: no burn on a node that is off the slot grid (grid is every step nodes,
     step = ceil(min_burn_gap_s / dt), computed here from the time grid).
  3. terminal_ahead_T: the final chaser position is terminal_ahead_m ahead of the target along +T
     (RTN index 1), within terminal_tol_m.
"""
import math

import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    min_gap = float(p.get("min_burn_gap_s", 1500.0))
    active_mps = float(p.get("burn_active_mps", 1e-4))
    target_T = float(p.get("terminal_ahead_m", 50.0))
    tol_m = float(p.get("terminal_tol_m", 0.5))
    tol_s = 1e-3

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    dt = tvec[1] - tvec[0]
    step = int(math.ceil(min_gap / dt))
    mag = np.linalg.norm(ctx.a, axis=1)  # m/s per node
    active = np.where(mag > active_mps)[0]
    off_slot = np.array([t for t in range(ctx.n_time) if t % step != 0], dtype=int)

    checks = []

    # 1. Successive active burns at least min_gap apart (time-based, on the solved trajectory).
    if len(active) >= 2:
        gaps = np.diff(tvec[active])
        k = int(np.argmin(gaps))
        gap_val = float(gaps[k])
        worst = int(active[k])
        detail = f"{len(active)} active burns at nodes {active.tolist()}; closest pair starts at node {worst}"
    else:
        gap_val = float(tvec[-1] - tvec[0])  # no pair: report the full horizon (no spacing to violate)
        worst = None
        detail = f"fewer than two active burns ({active.tolist()})"
    checks.append(make_check(
        "burn_gap_min", gap_val >= min_gap - tol_s, value=gap_val, limit=min_gap, tol=tol_s,
        worst_index=worst, units="s", detail=detail,
    ))

    # 2. Burns only on the slot grid (the mechanism that guarantees check 1).
    if len(off_slot):
        checks.append(threshold_check(
            "burns_off_slot", mag, 0.0, kind="max", tol=1e-6, active=off_slot, units="m/s",
        ))

    # 3. Terminal position: ahead of the target by target_T along +T (RTN index 1).
    T_end = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "terminal_ahead_T", abs(T_end - target_T) <= tol_m, value=T_end, limit=target_T, tol=tol_m,
        worst_index=int(ctx.n_time - 1), units="m",
        detail=f"final RTN position = {np.round(ctx.pos[-1], 3).tolist()} m (ahead = +T)",
    ))

    return checks

```

## Run 7

Request:

> Use no more than 25% of your total delta-v once you are past 50% of the way through the trajectory, and finish 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Keep the chaser inside the target's forward-facing camera view, a 20 degree half-angle cone about the along-track axis ahead of the target, from around 40 m in all the way to docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 9

Request:

> Could you please plan a trajectory in which the thruster gets at least 28 minutes to cool after each burn before it fires again? I'd like it to end 10 m behind the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> The vehicle must never come within about 22 m of the target at any time, yet it should pass within a few metres of a point about 25 m above the target during the second orbit and of a point about 25 m below it during the fourth orbit, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Inside 15 m of the target, the chaser must always remain within a 20 degree cone ahead of the target, meaning the positive along-track direction, and the trajectory should end with the chaser docked to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Never let the delta-v spent from 75% of the trajectory onward go beyond 35% of the delta-v of the whole trajectory, and have the chaser finish 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Flight, we need a docking plan where, once the chaser is inside 15 m of range, the line from the target to the chaser is held to no more than 10 degrees off the direction ahead of the target, meaning the positive along-track direction.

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

> Finish 100 m ahead of the target, and keep every pair of consecutive burns at least 38 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Could you please plan a trajectory that docks with the target and never fires the thrusters while in eclipse? The eclipse lasts 40 minutes and is centred 45 minutes into each orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Plan a trajectory that brings the chaser, which has a mass of 100 kg and a single thruster of 18 mN limited to burns of at most 8 s at a time, to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Never fire a braking burn, meaning thrust with a component directed away from the target, once within roughly 40 m of it, except for the contact burn at the target itself. Dock from behind, never leaving a 10 degree half-angle cone over the last orbit, and never entering that cone closer than 30 m back.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Could you please plan a trajectory that ends 50 m ahead of the target and uses no more than 14% of your total delta-v after 50% of the way through the trajectory? Thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Tumbling target, appendage sweep sphere roughly 12 m. Stay outside it until final approach, then dock from behind within a 15 degree cone, entering the sphere no sooner than about half an hour before contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation
