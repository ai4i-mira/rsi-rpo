# Report

3 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> Because the thruster has to cool down after every burn, it can't fire again for about 65 minutes afterward, so plan the approach around that and finish by docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 7 nodes

Agent's final message:

```

```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Constraint: thruster cooldown between burns (non-convex)
--------------------------------------------------------
The thruster needs `cooldown_sec` (65 min = 3900 s) of cooldown after every burn, so no
two firings may be closer together. On the node grid (n_time nodes over the 5-orbit
horizon, uniform step dt ~ 371.9 s) the requirement is discretized, rounding up so the
gap is never shorter than requested on the grid, as a minimum index gap between any
two firing nodes:

    G = ceil(cooldown_sec / dt)   (65 min -> G = 11 nodes = 68.19 min >= 65 min;
                                   10 nodes = 61.99 min < 65 min, hence 11)

Equivalent sliding-window form ("at most one impulse per spacing window"):

    b[t] = ||a[t]||_2                      impulse magnitude [m/s]
    h[t] = sum_{k in W_t} b[k] - max_{k in W_t} b[k]
    W_t  = {t, ..., t + G - 1},  t = 0 ... n_time - G   (rows beyond: value 0)

    h[t] <= 0 for all t   <=>   every G-node window holds at most one nonzero impulse
    <=>   consecutive firings are G nodes apart (>= 65 min). The floor is deliberately
    not relaxed: any firing, however small, starts the cooldown.

h is a difference of two convex functions of the actions (sum of norms minus max of
norms) -> non-convex (a union of boxes), and the conic subproblem solvers have no
binary variables, so each candidate is given through explicit func/jac over the full
(n_time, nx+nu) matrix Z = [state | action] per node; the runtime linearizes h at the
current reference every SCP iteration and enforces it through a penalized slack.

Why six labels (directional subgradient ensemble)
-------------------------------------------------
The subdifferential of h at a node k that is not the window's argmax burn is
    sum term:  { a_k/b_k } if b[k] > 0,  the whole unit ball if b[k] = 0
    max term:  0 (k is not the argmax)
so any unit vector is a valid subgradient direction at a zero-action node. The plain
choice "0 at zero nodes" makes the linearized row blind to impulses newly added inside
a cooldown window: the subproblem then re-places its trajectory corrections on the
cheapest (zero-gradient) nodes, which are exactly the nodes inside existing burns'
windows, and the SCP sweeps those impulses from node to node forever (fuel and
violation grow each round). To close that loophole, the same window function is
materialized once per direction u in {+/-R, +/-T, +/-N}: at zero-action nodes of a
window that contains a burn, the label u charges u dot delta_a (a valid subgradient,
norm 1). Any nonzero new impulse aligns with at least one of the six directions, so
adding a firing inside another burn's cooldown window is charged by some label's row,
while:
  * the window's own (argmax) burn keeps zero gradient and may shrink or move freely;
  * an equal-magnitude relocation (shrink the old node, add at the new node) balances
    in every window row it crosses and costs nothing;
  * empty windows (no burn in the reference) keep zero gradient everywhere.
The six labels therefore enforce the same physical set (each row set is a valid
first-order model of h) while making smuggled in-window impulses uneconomical in the
subproblem, so the SCP converges to a spaced-burn trajectory instead of sweeping.

Burns are impulsive node actions, so the constraint lives at the nodes only
("coast": False; there is no row_func, hence no automatic between-nodes enforcement).
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        nx, nu = self.nx, self.nu
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        cooldown_sec = float(p.get("cooldown_sec", 65.0 * 60.0))
        G = max(1, int(np.ceil(cooldown_sec / dt)))  # minimum node gap, rounded up

        def _norms(Z):
            a = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            b = np.linalg.norm(a, axis=1)
            return a, b

        def func(Z):
            _, b = _norms(Z)
            h = np.zeros(n)
            for t in range(n - G + 1):
                w = b[t:t + G]
                h[t] = w.sum() - w.max()
            return h.astype(np.float32)

        def make_jac(u):
            def jac(Z):
                a, b = _norms(Z)
                J = np.zeros((n, nx + nu))
                for t in range(n - G + 1):
                    idx = np.arange(t, t + G)
                    k_max = int(t + np.argmax(b[idx]))
                    if b[k_max] <= 0.0:
                        # empty window: zero subgradient everywhere (valid: u - u*)
                        continue
                    for k in idx:
                        if k == k_max:
                            continue  # sum term and max term cancel at the argmax
                        if b[k] > 0.0:
                            J[t, nx:nx + nu] += a[k] / b[k]  # exact subgradient
                        else:
                            J[t, nx:nx + nu] += u  # unit-ball subgradient choice
                return J.astype(np.float32)

            return jac

        directions = (
            ("R+", np.array([1.0, 0.0, 0.0])),
            ("R-", np.array([-1.0, 0.0, 0.0])),
            ("T+", np.array([0.0, 1.0, 0.0])),
            ("T-", np.array([0.0, -1.0, 0.0])),
            ("N+", np.array([0.0, 0.0, 1.0])),
            ("N-", np.array([0.0, 0.0, -1.0])),
        )

        return [
            {
                "type": "non-convex",
                "label": f"thruster_cooldown_{name}",
                "trigger_condition": "always",
                "func": func,
                "jac": make_jac(u),
                "inactive_con_value": 0.0,
                "coast": False,
 
```

`validation_thruster_cooldown_dock.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)

Checks:
  thruster_cooldown_gap  every impulse >= burn_floor_mps (1e-6 m/s) is a firing; the minimum
                         time gap between consecutive firings (measured on the node times)
                         must be at least cooldown_sec (65 min). Tolerance 1e-3 s, chosen
                         before seeing results (solver-noise scale; the node step is ~372 s,
                         and the constraint enforces a gap of >= 11 nodes = 4091 s).
  docked_at_end_pos/vel  the requested end state is docking with the target: the final
                         relative position / velocity must be at docking scale. Tolerances
                         (0.05 m, 0.05 m/s + 1e-3) chosen before seeing results; the terminal
                         state is a hard equality in the solver.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    a = np.asarray(ctx.a, dtype=float)

    # --- Constraint: thruster cooldown between burns -------------------------------------
    floor = float(p.get("burn_floor_mps", 1e-6))
    cooldown_sec = float(p.get("cooldown_sec", 65.0 * 60.0))
    tol_gap = 1e-3  # s

    b = np.linalg.norm(a, axis=1)
    burns = np.flatnonzero(b >= floor)
    if burns.size >= 2:
        gaps = np.diff(tvec[burns])
        i = int(np.argmin(gaps))
        checks.append(make_check(
            "thruster_cooldown_gap", bool(gaps[i] >= cooldown_sec - tol_gap),
            value=float(gaps[i]), limit=cooldown_sec, tol=tol_gap, worst_index=int(burns[i + 1]),
            units="s",
            detail=(f"minimum time between consecutive firings (impulse >= {floor:g} m/s) over "
                    f"{burns.size} firings at nodes {burns.tolist()}")),
        )
    else:
        checks.append(make_check(
            "thruster_cooldown_gap", True, value=None, limit=cooldown_sec, tol=tol_gap, units="s",
            detail=f"only {burns.size} firing(s) >= {floor:g} m/s; no pair to be spaced"),
        )

    # --- Requested end state: docked at the target -----------------------------------------
    tol_pos = float(p.get("docked_pos_tol_m", 0.05))
    tol_vel = float(p.get("docked_vel_tol_mps", 0.05))
    pos_end = float(np.linalg.norm(np.asarray(ctx.pos, dtype=float)[-1]))
    vel_end = float(np.linalg.norm(np.asarray(ctx.vel, dtype=float)[-1]))
    checks.append(make_check(
        "docked_at_end_pos", bool(pos_end <= tol_pos + 1e-3),
        value=pos_end, limit=tol_pos, tol=1e-3, units="m",
        detail="relative position at the final node (target: 0)"),
    )
    checks.append(make_check(
        "docked_at_end_vel", bool(vel_end <= tol_vel + 1e-3),
        value=vel_end, limit=tol_vel, tol=1e-3, units="m/s",
        detail="relative speed at the final node (target: 0)"),
    )

    return checks

```

## Run 2

Request:

> Close from about 60 m to contact, averaging no more than roughly 12 cm per minute, and never let the range increase over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 11.5 mm/s
- T10 (other constraint): missed by 3.74 m

Agent's final message:

```


The final-run marker is verified (`slow_approach_60m__params-8cc82ae625/1`, final flag true in the report). All evidence is in hand; per the skill's workflow I now stop and report rather than tuning parameters or relaxing the requested limit.

## Final report

**Mode / scenario**: create-new, label `slow_approach_60m` (no existing scenarios in this repo).

**Final run**: `OCP Gen Results/rpod-constraint-integration/scenarios/slow_approach_60m/runs/slow_approach_60m__params-8cc82ae625/1` (marked final)
**Dashboard**: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_approach_60m-runs-slow_approach_60m__params-8cc82ae625-1/dashboard.html`
**Solve status**: `max_w` (29 SCP iterations — a warning, not a failure) · **Validation: FAIL**

### Constraints (RTN: r = relative position, v = relative velocity; range rate = (r·v)/‖r‖)
1. **`range_never_increases`** (non-convex, nodes + coasts): `r·v + κ‖r‖ ≤ 0`, κ = 1e-6 s⁻¹ — exact "never increase" (`r·v ≤ 0`) plus a small safe-direction margin that vanishes at contact (a fixed per-step decrease margin is impossible where range = 0).
2. **`max_closure_rate`** (non-convex, nodes + coasts): `−(r·v) − c‖r‖ ≤ 0`, c = 12 cm/min = 2 mm/s **exactly, no margin** — the solver-actionable form of "averaging no more than roughly 12 cm per minute": under the never-increase condition the interval average can only stay ≤ 12 cm/min if the closure rate stays at/below it.

### Checks (as printed)
| Check | Result | Value vs limit |
|---|---|---|
| `range_never_increases` | **ok** | −2.27e-07 m (never increased; tol 1 mm) |
| `max_closure_rate` | **FAIL** | −14.05 mm/s at step 72 vs limit −2 mm/s |
| `avg_closure_rate_60m_to_contact` | **FAIL** | 13.26 cm/min (60.00 m over nodes 0..73, 27 151 s) vs 12 cm/min |
| `range_never_increases_between_nodes` | ok (info) | 1.0e-10 |
| `max_closure_rate_between_nodes` | FAIL (info) | 0.058 (m²/s) |
| `scenario_keep_out` | ok | 15.46 m ≥ 5 m at step 59 |
| `docks_at_end_not_early` | ok | 0 early nodes |

### Verdict: the requirement is infeasible as stated (not a solver or code failure)
Independently re-verified from the saved trajectory: the range falls perfectly monotonically (60.000 → 52.5 → 44.9 → … → 6.90 → 5.23 → 0.000 m at node 73), so the "never increase" half of the request **is** satisfied. The pace half is not, and cannot be:
- Horizon = 5 orbits × 91.74 min = **458.7 min**; closing 60 m at 12 cm/min requires **500 min**.
- The average over the 60 m→contact stretch is fixed by the endpoints for any trajectory ending in contact within the horizon: best possible = 60 m / 458.7 min = **13.08 cm/min** (13.44 if contact must occur by node 72). Measured best: 13.26.
- Under a strict 2 mm/s cap the maximum closable distance over the whole horizon is **55.05 m < 60 m** — contact would be unreachable.
- `--diagnose`: the unconstrained baseline (optimal, 4 iters) already fails the average check (endpoints fix it); with all constraints the solve exists but only the 
```

`constraint_candidate_template_slow_approach_60m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: close from about 60 m to contact, averaging no more than roughly
12 cm per minute, and never let the range increase over that stretch.

RTN math (target at the origin; r = relative position [m], v = relative velocity [m/s]):
    range rate   d/dt ||r|| = (r . v) / ||r||
    closure rate -d/dt ||r|| = -(r . v) / ||r||

The approach stretch (from 60 m to contact) is the whole trajectory here: the
chaser starts 60 m out and reaches contact (the target) at the final node, and
the never-increase condition keeps the range inside [0, 60] m throughout.

Constraint 1 "range_never_increases" (non-convex, soft):
    r . v <= 0, with a small safe-direction margin that vanishes at contact:
        r . v + kappa * ||r|| <= 0,   kappa = 1e-6 1/s.
    (A fixed per-step decrease margin is impossible: at contact the range is 0
    and cannot decrease further.)

Constraint 2 "max_closure_rate" (non-convex, soft):
    closure rate <= 12 cm/min = 2 mm/s everywhere on the stretch:
        -(r . v) - c * ||r|| <= 0,   c = 2e-3 m/s.
    This is the solver-actionable form of "averaging no more than roughly
    12 cm per minute": under the never-increase condition the interval average
    can only stay at/below that pace if the closure rate stays at/below it
    (any sustained faster closure raises the average). Enforced at the exact
    requested limit, with no margin: if the solve cannot meet it, that is the
    infeasibility to report, not something to relax.

Both constraints act at the nodes and (as non-convex row_funcs) also along the
coast between nodes (worst of 49 post-burn samples per interval), so burns and
coasts cannot push the range up or close it too fast between steps.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # 12 cm/min = 0.12 m / 60 s = 2e-3 m/s (the requested pace, exact)
        c_mps = float(p.get("max_closure_rate_cpm", 12.0)) * 0.01 / 60.0
        # safe-direction margin for the never-increase condition (1/s), vanishes at contact
        kappa = float(p.get("monotonicity_margin_per_s", 1e-6))

        candidates = [
            {
                "type": "non-convex",
                "label": "range_never_increases",
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row: (
                    jnp.dot((psi_row @ z_row[:self.nx])[:3], (psi_row @ z_row[:self.nx])[3:])
                    + kappa * jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
                ),
                "tol": 1e-3,  # between-nodes check tolerance, row_func units (m^2/s)
            },
            {
                "type": "non-convex",
                "label": "max_closure_rate",
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row: (
                    -jnp.dot((psi_row @ z_row[:self.nx])[:3], (psi_row @ z_row[:self.nx])[3:])
                    - c_mps * jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
                ),
                "tol": 1e-3,  # between-nodes check tolerance, row_func units (m^2/s)
            },
        ]
        return candidates

```

`validation_slow_approach_60m.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (all on the approach stretch = the whole trajectory, judged at the nodes):
  1. range_never_increases        per-step range increase <= 0 m      (tol 1 mm)
  2. max_closure_rate             per-step range rate >= -12 cm/min   (tol 0.01 mm/s)
  3. avg_closure_rate_60m_to_contact
                                  average closure over the 60 m -> contact stretch
                                  <= 12 cm/min                        (tol 0.01 mm/s)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    pos = np.asarray(ctx.pos)
    rng = np.linalg.norm(pos, axis=1)
    t = np.asarray(ctx.tvec_sec)
    n = ctx.n_time
    dt = float(np.mean(np.diff(t)))

    c_cpm = float(p.get("max_closure_rate_cpm", 12.0))
    c_mps = c_cpm * 0.01 / 60.0
    start_range_m = float(p.get("approach_range_m", 60.0))
    contact_tol_m = float(p.get("contact_threshold_m", 0.01))

    # --- 1) range never increases over the stretch (at the nodes) -------------------
    inc = np.diff(rng)  # positive = range increased, m per step
    checks.append(threshold_check(
        "range_never_increases", inc, 0.0, kind="max", tol=1e-3, units="m",
        detail=f"max per-step range increase over {n - 1} steps (limit 0 m, tol 1 mm)",
    ))

    # --- 2) closure rate at/below the requested 12 cm/min pace ----------------------
    rate = np.diff(rng) / dt  # m/s per step, positive = range increasing
    checks.append(threshold_check(
        "max_closure_rate", rate, -c_mps, kind="min", tol=1e-5, units="m/s",
        detail=f"worst per-step range rate vs closure limit {c_mps * 1e3:g} mm/s = {c_cpm:g} cm/min",
    ))

    # --- 3) average closure rate over the 60 m -> contact stretch ---------------------
    below_start = np.flatnonzero(rng <= start_range_m + 1e-3)
    contact = np.flatnonzero(rng < contact_tol_m)
    if below_start.size and contact.size:
        i0 = int(below_start[0])
        i1 = int(contact[0])
        if i1 > i0 and t[i1] > t[i0]:
            avg_mps = (rng[i0] - rng[i1]) / (t[i1] - t[i0])
            checks.append(make_check(
                "avg_closure_rate_60m_to_contact", bool(avg_mps <= c_mps + 1e-5),
                value=float(avg_mps), limit=c_mps, tol=1e-5, worst_index=i1, units="m/s",
                detail=(f"average closure {rng[i0] - rng[i1]:.2f} m over nodes {i0}..{i1} "
                        f"({t[i1] - t[i0]:.0f} s) vs limit {c_mps * 1e3:g} mm/s = {c_cpm:g} cm/min"),
            ))
        else:
            checks.append(make_check(
                "avg_closure_rate_60m_to_contact", False, limit=c_mps, tol=1e-5, units="m/s",
                detail=f"contact node {i1} not after start node {i0}; stretch not well defined",
            ))
    else:
        checks.append(make_check(
            "avg_closure_rate_60m_to_contact", False, limit=c_mps, tol=1e-5, units="m/s",
            detail="contact (range < 1 cm) not reached within the horizon; average undefined",
        ))

    return checks

```

## Run 3

Request:

> Trajectory specification: the chaser shall pass within 2 m of a waypoint located 40 m behind and 15 m below the target at the midpoint of the trajectory, and shall subsequently pass by the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 34.8 m

Agent's final message:

```


Done. The scenario passes all checks and the trajectory does what the spec asks.

## Summary

**Mode:** create-new, label `midpoint_waypoint`, files at `OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_waypoint/`.

**Constraint math (RTN):**
- Word→axis mapping: "behind" = −T (40 m → T = −40), "below" = −R (15 m → R = −15), no cross-track word → N = 0. Waypoint recomputed from the request text: `wp = [R,T,N] = [−15, −40, 0]` m (42.7 m from target) — matches the coded constraint.
- `midpoint_waypoint_gate` (**convex**, exact): at the midpoint node `t_mid = round(0.5·(n_time−1))` = 37 of 75, `‖(psi[37]·s[37])[:3] − wp‖₂ ≤ 2.0 m`. A ball constraint at one node is convex, so it's enforced exactly (no slack).
- "Subsequently pass by the target": realized by the scenario's terminal state — kept at the default pass-by `[0, 100, 0, 0, 0, 0]` (≈100 m ahead, zero relative velocity), which is the API's own definition of a pass-by; the request explicitly ends with a pass-by, so no change was needed. No extra candidate.

**Parameters/defaults:** `waypoint_rtn_m=[−15,−40,0]`, `gate_radius_m=2.0`, `waypoint_time_frac=0.5`, `gate_tol_m=1e-3` (1 mm — chosen once, before results, ≈ solver noise for meters); `initial_state_roe` kept at the strict default `[0,−100,0,0,0,0]`; scenario-wide keep-out left at runtime defaults (5 m until 80%) — no conflict with the 42.7 m waypoint.

**Assumptions (stated per the no-questions rule):**
1. "At the midpoint" = the node nearest 50 % of the horizon (node 37 of 75, t = 13761 s = 2.5 orbits), not a time window around it.
2. "Pass within 2 m" = the state at that node lies inside the 2 m ball around the waypoint (a gate), enforced as `distance ≤ 2 m`.
3. "Pass by the target" = the default pass-by terminal state (100 m ahead, zero relative velocity); no pass distance was specified, so none was added.

**Result** — final run `midpoint_waypoint__params-87307b0b8f/2`, solve **optimal** (1 SCP iteration), validation **PASS** (marked final; `final_run.json` verified to point to this folder):

| Check | Result |
|---|---|
| `midpoint_waypoint_gate` | **ok** — dist to waypoint at node 37 = 1.9999995 m ≤ 2.0 + 0.001 |
| `passby_after_midpoint` | **ok** — T(final) = +100.00 m (ahead of target) |
| `closest_approach_after_midpoint` (info) | **ok** — min range 10.84 m at node 49 (orbit 3.31) |
| `scenario_keep_out` | **ok** — worst 10.84 m ≥ 5 m (up to step 59) |
| `scenario_keep_out_between_nodes` (info) | **ok** — worst −5.83 (coasts never enter the zone) |

Trajectory sanity check (from `trajectory.npz`): starts 100 m behind → at the midpoint sits at (−13.0, −39.98, −0.02), 2.0 m from the waypoint → swings around the target to a 10.84 m closest approach at orbit 3.31 → ends 100 m ahead with zero relative velocity. Total Δv ≈ 7.7 mm/s. The gate lands exactly on the 2 m boundary, which is expected for an exact convex ≤ constraint; the check keeps the requested 2 m with 1 mm tolerance.

**Run folder:** `OCP Gen Results/rpod-co
```

`constraint_candidate_template_midpoint_waypoint.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Constraint (midpoint waypoint gate):
    At node t_mid = round(waypoint_time_frac * (n_time - 1)) the chaser's RTN position
    must lie inside the ball of radius gate_radius_m around the waypoint
    waypoint_rtn_m = [R, T, N] = [-15, -40, 0] m (40 m behind = -T, 15 m below = -R):
        || (psi[t_mid] @ s[t_mid])[:3] - wp ||_2 <= gate_radius_m
    Staying inside a ball is convex, so this is a "convex" candidate, enforced exactly
    at the midpoint node. The subsequent pass-by of the target is the scenario's
    terminal state (default_final_state_roe = [0, 100, 0, 0, 0, 0], ~100 m ahead with
    zero relative velocity), which the runtime applies as the terminal constraint.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        GATE_R = float(p.get("gate_radius_m", 2.0))
        WP = np.asarray(p.get("waypoint_rtn_m", [-15.0, -40.0, 0.0]), dtype=float)  # [R, T, N] m
        FRAC = float(p.get("waypoint_time_frac", 0.5))
        t_mid = int(round(FRAC * (self.n_time - 1)))

        return [
            {
                "type": "convex",
                "label": "midpoint_waypoint_gate",
                "trigger_condition": {"type": "indices", "indices": [t_mid]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - WP) <= GATE_R
                ],
            }
        ]

```

`validation_midpoint_waypoint.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

Checks:
  1. midpoint_waypoint_gate (counted): distance to the waypoint at the midpoint node
     t_mid = round(waypoint_time_frac * (n_time - 1)) is <= gate_radius_m + tol.
  2. passby_after_midpoint (counted): the chaser ends ahead of the target (T > 0 at the
     final node), i.e. the subsequent pass-by of the target (the default terminal state
     [0, 100, 0, 0, 0, 0]) is actually achieved after the midpoint.
  3. closest_approach_after_midpoint (informational): where and how close the trajectory
     gets to the target at/after the midpoint, so the pass-by is visible in the report.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    wp = np.asarray(p.get("waypoint_rtn_m", [-15.0, -40.0, 0.0]), dtype=float)
    gate = float(p.get("gate_radius_m", 2.0))
    tol = float(p.get("gate_tol_m", 1e-3))
    frac = float(p.get("waypoint_time_frac", 0.5))
    t_mid = int(round(frac * (n - 1)))

    checks = []
    dist_wp = np.linalg.norm(ctx.pos - wp, axis=1)

    # 1. waypoint gate at the midpoint node (the requested 2 m pass)
    checks.append(threshold_check(
        "midpoint_waypoint_gate", dist_wp, gate, kind="max", tol=tol,
        active=np.array([t_mid]), units="m",
        detail=f"distance to waypoint {wp.tolist()} m at midpoint node {t_mid}"))

    # 2. subsequent pass-by of the target: ends ahead of the target (+T)
    t_end = float(ctx.pos[n - 1, 1])
    checks.append(make_check(
        "passby_after_midpoint", passed=bool(t_end > 0.0), value=t_end,
        tol=0.0, units="m", worst_index=n - 1,
        detail=f"along-track position at final node: {t_end:+.2f} m (ahead of target)"))

    # 3. informational: closest approach to the target at/after the midpoint
    after = np.arange(t_mid, n)
    range_after = np.linalg.norm(ctx.pos, axis=1)[after]
    k_local = int(np.argmin(range_after))
    k = int(after[k_local])
    checks.append(make_check(
        "closest_approach_after_midpoint", passed=True, value=float(range_after[k_local]),
        units="m", worst_index=k, informational=True,
        detail=f"min range {range_after[k_local]:.2f} m at node {k} (t={ctx.tvec_sec[k]:.1f} s), "
               f"orbit {ctx.tvec_sec[k] / (ctx.tvec_sec[-1] / 5.0):.2f} of 5"))

    return checks

```

## Run 4

Request:

> Plan a docking with the target from behind, with the requirement that whenever the chaser is within 8 m of the target, its radial and cross-track offsets stay within 0.75 m of the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario is built, solved, passing, and marked final.

## Summary — `dock_from_behind_8m`

**Requirement.** Dock with the target from behind; whenever the chaser is within 8 m of the target, its radial and cross-track offsets stay within 0.75 m of the along-track axis.

**Mode:** create-new (no existing scenarios in the repo). Label: `dock_from_behind_8m`.

### Constraints (RTN, target at origin)

1. **`stays_behind`** — convex, all nodes: `T(t) ≤ 0`. The chaser starts 100 m behind (−T) and ends at the target; it never crosses to the front, so the docking genuinely comes from behind.
2. **`final_approach_corridor`** — non-convex row_func, state-gated: `‖r‖ ≤ 8 m ⟹ √(R²+N²) ≤ 0.75 m` (0.75 m cylinder around the T axis inside the 8 m sphere). Row function `h = where(‖r‖ ≤ 8, √(R²+N²) − 0.75, −1)`, feasible at h ≤ 0; the runtime also enforces it along the coast between nodes.

**Word-to-axis mapping (r4):** behind = −T; radial = R; cross-track = N; along-track axis = T.

### States & parameters
- `initial_state_roe = [0, -100, 0, 0, 0, 0]` — kept at default; it *is* the "from behind" start (100 m along −T).
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — changed from the default pass-by because the requested maneuver is a **docking** (end state at the target).
- Parameterized (the two requested thresholds): `corridor_gate_range_m = 8.0`, `corridor_radius_m = 0.75`. Check tolerance fixed at 1 mm before seeing results. Scenario-wide keep-out (5 m until 80 %) left at runtime defaults — compatible with the corridor and not used to implement the request.

### Final run (marked final; `final_run.json` verified to point at it)
- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind_8m/runs/dock_from_behind_8m__params-7adac9a9ff/1`
- **Solve:** optimal (11 SCP iterations) — **validation: PASS**
- **Checks (all as printed):**
  - `final_approach_corridor`: **ok** — worst 0.749995 m at step 63 (limit 0.75, tol 0.001); 22 nodes with range ≤ 8 m. Worst violation of the requested inequality: 0 (5 µm inside the 0.75 m bound).
  - `stays_behind`: **ok** — worst −2.147e-06 m at step 73 (limit 0, tol 0.001).
  - `final_approach_corridor_coast`: **ok** (info) — worst 0.749998 m over 1066 coast samples in the gate.
  - `final_approach_corridor_between_nodes`: **ok** (info) — worst −2.09e-06 (satisfied along coasts).
  - `scenario_keep_out`: **ok** — worst 5.01001 m at step 59 (limit 5, tol 0.001).
  - `scenario_keep_out_between_nodes`: **ok** (info) — worst −0.00944.
  - `docks_at_end_not_early`: **ok** — 0 early-docked nodes.
- **Trajectory (verified from `trajectory.npz`):** start (R,T,N) = (0, −100, 0) m; monotonic approach along −T (T never positive, max −2.1 µm); enters the 8 m gate at node 53 (range 7.85 m) with R ≈ −0.7497 m and |N| ≤ 0.021 m; docked (range 2.1 µm) at nodes 73–74. Total Δv 3.72 mm/s (burns at nodes 0, 5, 6, 30, 44, 45, 65, 66, 71, 72, 73).
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration
```

`constraint_candidate_template_dock_from_behind_8m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target from behind. The chaser starts 100 m behind the
target (default initial state, -T side) and ends docked at the target.

Word-to-axis mapping (orbital convention; used identically in the validator and plots):
    behind          = -T   (along-track, downtrack)
    radial offset   = R    (away from Earth)
    cross-track     = N    (out of the orbital plane)
    along-track axis = T axis (target at the origin)

Constraints:
1. stays_behind (convex): T <= 0 at every node, so the chaser never crosses to the
   front side of the target and the docking happens from behind.
2. final_approach_corridor (non-convex): whenever the chaser is within
   corridor_gate_range_m (8 m) of the target, its off-axis distance from the
   along-track (T) axis, sqrt(R^2 + N^2), stays within corridor_radius_m (0.75 m).
   The gate is state-triggered (range <= 8 m), so the constraint is written as a
   row_func: h > 0 (violated) inside the gate and off the axis, -1 (inactive)
   outside the gate. The runtime also enforces it along the coast between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p.get("corridor_gate_range_m", 8.0))
        radius = float(p.get("corridor_radius_m", 0.75))

        candidates = []

        # 1) Convex: the chaser stays on the behind (-T) side of the target at every
        #    node. Start (T = -100 m) and end (T = 0, the target) both satisfy it.
        candidates.append({
            "type": "convex",
            "label": "stays_behind",
            "trigger_condition": "always",
            "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
        })

        # 2) Non-convex: final-approach corridor around the along-track axis.
        #    Inside the gate (range <= gate): off-axis distance sqrt(R^2 + N^2) <= radius.
        #    Feasible when h <= 0; inactive value -1.0 outside the gate.
        def corridor_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            range_ = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            off_axis = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2)
            return jnp.where(range_ <= gate, off_axis - radius, -1.0)

        candidates.append({
            "type": "non-convex",
            "label": "final_approach_corridor",
            "trigger_condition": "always",
            "row_func": corridor_row,
            "tol": 1e-3,
        })

        return candidates

```

`validation_dock_from_behind_8m.py`:

```python
"""Validation for the dock_from_behind_8m scenario: one check per requested constraint.

Run the same quantity the constraint constrains, over the same (state-triggered)
gate, with an explicit unit-appropriate tolerance fixed before seeing results:
1 mm (1e-3 m) for metre-scale quantities.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("corridor_gate_range_m", 8.0))
    radius = float(p.get("corridor_radius_m", 0.75))
    tol = 1e-3  # 1 mm, chosen before seeing results

    pos = ctx.pos  # (n_time, 3) RTN position [m]
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    range_ = np.linalg.norm(pos, axis=1)
    off_axis = np.hypot(R, N)  # distance from the along-track (T) axis

    checks = []

    # final_approach_corridor: at every node with range <= gate, off-axis <= radius.
    active = range_ <= gate  # closed gate, same as the constraint
    checks.append(threshold_check(
        "final_approach_corridor", off_axis, radius, kind="max", tol=tol,
        active=active, units="m",
        detail=f"{int(active.sum())} nodes with range <= {gate:g} m"))

    # stays_behind: T <= 0 at every node (docking comes from the behind side).
    checks.append(threshold_check("stays_behind", T, 0.0, kind="max", tol=tol, units="m"))

    # Informational: the same corridor on the coast between nodes (the runtime
    # enforces it there softly; pass/fail is judged at the nodes).
    cpos = ctx.coast_pos
    crange = np.linalg.norm(cpos, axis=1)
    coff = np.hypot(cpos[:, 0], cpos[:, 2])
    cactive = crange <= gate
    if cactive.any():
        worst_val = float(np.max(coff[cactive]))
        checks.append(make_check(
            "final_approach_corridor_coast", worst_val <= radius + tol,
            value=worst_val, limit=radius, tol=tol, units="m",
            detail=f"{int(cactive.sum())} coast samples with range <= {gate:g} m",
            informational=True))
    else:
        checks.append(make_check(
            "final_approach_corridor_coast", True, limit=radius, tol=tol, units="m",
            detail="no coast samples with range <= gate", informational=True))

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


Verified: `final_run.json` points to exactly the quoted run, and its `report.json` carries `final: true` with validation PASS. The task is complete.

---

## Summary

**Task:** "Chaser circles target, 10 m to 20 m distance, middle third of trajectory"

### Decisions & assumptions (unattended run)
- **Mode: `create-new`** — the repository contains no existing scenarios (`OCP Gen Results/` did not exist), so a fresh scenario was built from the templates. **Label: `chaser_range_band_10_20`**.
- **Interpretation:** during the middle third of the trajectory, the chaser's range to the target stays in the annular band **10 m ≤ range ≤ 20 m**. "Circles the target" is realized as flying through that 10–20 m shell while crossing the target's vicinity mid-mission (the trajectory actually passes through the shell, crossing the target plane at orbit 2.5). A literal full 360° circumnavigation is not a separately checkable requirement given the fixed start/end states; the quantitative band is the enforced constraint.
- **Window:** the canonical closed middle third of the 75-node grid: steps **25..50 inclusive** (`n_time//3` .. `2*n_time//3`), exposed as `window_start_frac=1/3`, `window_end_frac=2/3`.
- **States:** strict default initial state `[0, -100, 0, 0, 0, 0]` (100 m behind, −T); default pass-by final state `[0, 100, 0, 0, 0, 0]` (100 m ahead, +T) — no docking was requested, so the pass-by default is kept.
- **Tolerances** (chosen before seeing results): 1 mm (1e-3 m) on both checks, solver-noise level.
- **No scenario-wide keep-out change** (runtime default 5 m until 80%); it's weaker than the 10 m lower bound inside the window, so no conflict.

### Constraint math (RTN, `r = psi[t] @ s[t]` position, `rho = ||r||`)
| Label | Type | Form | Active steps |
|---|---|---|---|
| `range_band_upper` | convex (exact) | `rho[t] <= 20 m` | 25..50 |
| `range_band_lower` | non-convex (soft, + automatic coast enforcement) | `10 m - sqrt(R²+T²+N²) <= 0`, i.e. `rho[t] >= 10 m` | 25..50 |

### Final run: **PASS** (solve `optimal`, 7 SCP iterations)
Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_range_band_10_20/runs/chaser_range_band_10_20__params-57c7c019ea/1` (marked final)

Every check as printed by the runner:
- `[ok] range_band_upper`: worst 20 m at step 42 (limit 20, tol 0.001) — the 20 m bound is active (chaser glides on it at the window edges)
- `[ok] range_band_lower`: worst 10.0047 m at step 47 (limit 10, tol 0.001) — 4.7 mm inside the requested bound in the safe direction, so the check passes at the exact requested value with no margin added
- `[ok] range_band_lower_between_nodes` (info): worst 0 at step 37 — coast between nodes never enters the 10 m keep-out
- `[ok] scenario_keep_out`: worst 10.0047 m at step 47 (limit 5, tol 0.001)
- `[ok] scenario_keep_out_between_nodes` (info): worst −4.99 at step 37
- (No early-docking check applies — the end state is 100 m ahead, not the target.)

Trajectory sanity (from `trajectory.npz`): ra
```

`constraint_candidate_template_chaser_range_band_10_20.py`:

```python
"""Scenario SCP file: chaser_range_band_10_20.

Requirement: the chaser stays between 10 m and 20 m from the target (range band 10-20 m)
during the middle third of the trajectory.

Two constraint candidates:
  - range_band_upper: range <= range_max_m. Staying inside a sphere centred on the target is
    convex -> CVXPY constraint, enforced exactly at the nodes of the window.
  - range_band_lower: range >= range_min_m. Staying outside a sphere is non-convex ->
    row_func, linearized each SCP iteration and enforced softly (with slack) at the nodes of
    the window, and automatically along the coasts between the window's nodes.

Window: closed middle third of the node grid, [n_time//3, 2*n_time//3] inclusive
(75 nodes -> steps 25..50). Derived from window_start_frac / window_end_frac in p.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_min = float(p.get("range_min_m", 10.0))
        r_max = float(p.get("range_max_m", 20.0))
        start = int(round(self.n_time * float(p.get("window_start_frac", 1.0 / 3.0))))
        end = int(round(self.n_time * float(p.get("window_end_frac", 2.0 / 3.0))))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        # Upper bound of the band: stay within r_max of the target (convex keep-in sphere).
        # RTN position at step t: (psi[t] @ s[t])[:3] = [R, T, N].
        upper = {
            "type": "convex",
            "label": "range_band_upper",
            "trigger_condition": window,
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_max],
        }

        # Lower bound of the band: stay at least r_min from the target (non-convex keep-out).
        # Feasible (<= 0) when sqrt(R^2+T^2+N^2) >= r_min.
        lower = {
            "type": "non-convex",
            "label": "range_band_lower",
            "trigger_condition": window,
            "row_func": (
                lambda z_row, psi_row, r=r_min: r
                - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
            ),
        }

        return [upper, lower]

```

`validation_chaser_range_band_10_20.py`:

```python
"""Validation for scenario chaser_range_band_10_20.

Requirement: during the middle third of the trajectory, the range (distance) from the chaser
to the target stays between 10 m and 20 m.

Checks (at the nodes, same window as the constraints):
  - range_band_upper: max range over the window <= range_max_m + tol
  - range_band_lower: min range over the window >= range_min_m - tol

Tolerance: 1e-3 m (1 mm), solver-noise level, chosen before seeing results.
"""
import numpy as np

from validation_tools import threshold_check


def _window(p, n_time):
    start = int(round(n_time * float(p.get("window_start_frac", 1.0 / 3.0))))
    end = int(round(n_time * float(p.get("window_end_frac", 2.0 / 3.0))))
    return start, end, np.arange(start, end + 1)


def run_all_validations(ctx):
    p = ctx.params
    r_min = float(p.get("range_min_m", 10.0))
    r_max = float(p.get("range_max_m", 20.0))
    tol = 1e-3  # m

    start, end, active = _window(p, ctx.n_time)
    rng = np.linalg.norm(ctx.pos, axis=1)  # range to target [m] at the nodes

    checks = []
    checks.append(threshold_check(
        "range_band_upper", rng, r_max, kind="max", tol=tol, active=active, units="m",
        detail=f"range to target <= {r_max:g} m at every node of the middle third "
               f"(steps {start}..{end} inclusive)",
    ))
    checks.append(threshold_check(
        "range_band_lower", rng, r_min, kind="min", tol=tol, active=active, units="m",
        detail=f"range to target >= {r_min:g} m at every node of the middle third "
               f"(steps {start}..{end} inclusive)",
    ))
    return checks

```

## Run 6

Request:

> Consecutive burns must never be less than 25 minutes apart, and the trajectory should end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

Agent's final message:

```


All done. The image tool can't render PNGs in this session, but both constraint-specific figures were generated (verified by file listing, house-style plotting code).

# Final Summary

## Task
RPOD constraint scenario: (1) consecutive burns ≥ 25 min apart, (2) trajectory ends 50 m ahead of the target. Created as a new scenario `min_burn_gap_25min_end_50m_ahead` under `OCP Gen Results/rpod-constraint-integration/scenarios/` following the skill (no scenario folders existed).

## Assumptions (stated defaults)
- **"50 m ahead" = +T (along-track) in RTN**, the runtime's default terminal-state convention → enforced by `default_final_state_roe = [0, 50, 0, 0, 0, 0]` (runtime terminal equality; no extra constraint). Final relative velocity = 0 (default convention).
- Initial state kept at base default (100 m behind target).
- **Counted burn**: impulse magnitude ≥ `burn_floor_mps = 1e-6 m/s` (solver-noise floor). The constraint uses threshold `1e-6 − 5e-7 = 5e-7 m/s` (margin in the safe direction, so solver noise can't create a counted pair).
- Gap enforced at node resolution: `gap_nodes = ceil(1500/371.93) = 5` (1859.6 s ≥ 1500 s; 4 steps would be 1487.7 s < 1500 s).
- No scenario-wide keep-out parameters used; runtime default keep-out (5 m until 80%) left untouched.

## Implementation choices
- **Burn-gap** = full-trajectory non-convex `func`/`jac` candidate (couples nodes; `row_func` insufficient). Row k, with `y_k = ||a_k|| − thr`, `M_k = max` of `y_m` over `1 ≤ |m−k| < gap_nodes`:
  `F_k = y_k/τ` if `0 < y_k ≤ M_k`, else 0 (`τ = 1e-5 m/s`) — the *smaller* member of a pair reports its excess; zero set = "no two threshold-exceeding actions within 5 nodes".
  - The **1/τ normalization** is essential: raw product form was ~1e-8, below SCP AL tolerances → the first run converged with a violating adjacent pair.
  - **Row-local Jacobian** (materializer contract: `jac` is `(n_time, nx+nu)`, each cut sees only its own node): `∂F_k/∂a_k = (1/τ)·a_k/||a_k||` for `0 ≤ y_k ≤ M_k` (incl. the threshold kink, which blocks in-place regrowth), else 0. The smaller member's cut erodes it fully to the threshold; the larger member survives/absorbs.
  - Two design failures found and fixed empirically: (a) a constant "indicator" row on the larger member drove the non-convex slack penalty to its cap (`max_w`, 33 iters, ~36× fuel inflation) → removed (smaller row already detects/erodes/keeps the loop running); (b) rebirth blind spots are bounded by the χ-gate (recreated smaller member ≤ 6e-7 m/s < 1e-6 floor) and rejected by the merit test (ρk ≪ 0.25).
  - Module carries a 60-trial finite-difference + structural self-test (incl. subdifferential checks at kinks) — **PASS**.
- **Validation** (`run_all_validations`): `min_burn_gap` (min gap between counted burns ≥ 1500 s, tol 1e-3 s) and `ends_50m_ahead_of_target` (final RTN within 1 mm of (0, +50, 0)).
- **Plotting**: house-style constraint figures `burn_gaps_vs_25min.png` (gaps vs 25-min line) and `action_magnitude.png` (imp
```

`constraint_candidate_template_min_burn_gap_25min_end_50m_ahead.py`:

```python
"""
Scenario: min_burn_gap_25min_end_50m_ahead
Requirements:
  1) Consecutive burns must be at least 25 minutes apart (1500 s).
  2) The trajectory must end 50 m ahead of the target
     (handled via `default_final_state_roe` in case_params.json:
      [0, +50, 0, 0, 0, 0] -> RTN T = +50 m at the final node).

Constraint implementation notes:
  * The burn-gap requirement couples different nodes' actions, so it is a
    full-trajectory non-convex candidate (func/jac over the whole z),
    not a node-local row_func.
  * A node is a "counted burn" when ||a_k|| >= burn_floor_mps (1e-6 m/s,
    the floor used by the validator). To keep the optimization strictly
    more conservative than the validator, the constraint uses
    thr = burn_floor_mps - burn_spacing_margin_mps (5e-7 m/s) as its
    burn threshold: any pair of validator-counted burns is also a
    constraint violation.
  * Minimum gap: gap_nodes = ceil(1500 s / dt) node steps. On the base
    grid (dt = 371.93 s) this is 5 steps = 1859.6 s >= 1500 s, so any
    two burns >= gap_nodes apart satisfy the 25-minute requirement.
    The window is two-sided: a burn at k forbids burns at k-4..k+4.
  * Per-row function (row k), with y_k = ||a_k|| - thr and
    M_k = max(y_m) over neighboring nodes m with 1 <= |m-k| < gap_nodes:

        F_k = y_k / tau   if 0 < y_k <= M_k
              0           otherwise

    (i.e. the smaller burning member of a within-window pair reports its
    excess; the larger member's row stays zero).
    Zero set: F_k > 0  <=>  0 < y_k <= M_k
              <=>  node k is burning AND a burning neighbor within the
                  forbidden window is at least as large.
    Every violating pair has a smaller (or tied) member, at whose row
    F > 0; conversely F_k > 0 implies a burning neighbor m with
    y_m >= M_k > 0, i.e. a violating pair. The max-over-rows is
    therefore <= 0  <=>  no two threshold-exceeding actions exist within
    gap_nodes of each other  <=>  any two counted burns are >= gap_nodes
    steps (>= 1859.6 s >= 1500 s) apart.
    (The requirement is enforced conservatively at node resolution.)
    Only the smaller member's row is active because the subproblem's
    linearization is row-local (each cut sees only its own node's
    variables): the smaller member's cut both detects the pair and
    erodes it, while the larger member survives. A constant "indicator"
    row on the larger member was found to destabilize the SCP loop
    (transient slack cost at every erosion step drove the non-convex
    slack penalty to its cap); the smaller member's row already keeps
    the loop running (F > 0, and the slack gate, until the pair is
    resolved).

  * Why the 1/tau normalization (tau = 1e-5 m/s)?
    - The raw product form y_k*M_k has magnitude ~1e-8 (m/s)^2 for
      realistic burn pairs, far below the SCP augmented-Lagrangian
      tolerances (feasibility chi <= 1e-2, slack <= 1e-6), so the SCP
      loop could declare convergence while a violating pair persists.
      Dividing by tau rescales violations to O(1) without changing the
      zero set (any positive scaling of a constraint keeps the same
      feasible set; here the min-form also keeps it exactly).
    - The subproblem linearizes each constraint row against the SAME
      node's variables only (the materializer's jac parameter is
      (n_time, nx+nu)), so the usable Jacobian is row-local.
    - Subgradient rule dF_k/da_k = (1/tau) * a_k/||a_k|| when
      0 <= y_k <= M_k (and M_k > 0), else 0:
        * 0 < y_k < M_k: exact gradient of F_k = y_k/tau; the linearized
          cut requires ||a_k|| to drop to the threshold, eroding the
          smaller member of a violating pair while the larger member
          survives and can absorb the relocated delta-V. In a cluster,
          the unique maximum survives and the smaller neighbors erode.
        * y_k == M_k: valid subgradient at the tie.
        * y_k == 0 (threshold kink): valid subgradient; the cut
          0 + (1/tau) dy_k <= slack charges any regrowth of node k above
          the threshold with slack (weight 1e5, i.e. 1e10 per m/s),
          blocking the subproblem from regrowing an eroded node
          (the "rebirth" blind spot).
        * y_k > M_k > 0 (k is the larger member): F_k = 0 (the row is
          inactive); the pair is still detected and eroded through the
          smaller member's own row, and a constant indicator row here
          was found to destabilize the SCP slack-penalty growth.
        * y_k < 0: F_k = 0 flat; free at the reference, but the chi gate
          at the iterate level then bounds any recreated pair below the
          validator's counting floor (see below).
    - SCP blind spot control: a subproblem linearized at a reference
      where row k is clean cannot see a new burn born at k. The chi gate
      at the final iterate bounds such a recreated pair: convergence
      requires F_k <= ~1e-2 for every row, i.e. the smaller member of
      any recreated pair has excess <= tau*1e-2 = 1e-7 m/s, so its
      action is <= 6e-7 m/s, strictly below the validator's 1e-6 m/s
      counting floor. A recreated pair can therefore never consist of
      two counted burns. If a regrowth step is nevertheless attempted
      from a blind reference, the acceptance test rejects it: the merit
      at the solution includes the augmented-Lagrangian penalty on the
      true (O(1)) constraint violation while the linearized model saw
      none, so rho_k << 0.25 and the trust region shrinks until the
      iterate converges at the feasible reference.

Parameters (from case_params.json / scenario params):
  min_burn_gap_sec:        required gap (1500 s)
  burn_floor_mps:          validator counting floor (1e-6 m/s)
  burn_spacing_margin_mps: threshold margin (5e-7 m/s)
  pair_scale_mps:          normalization scale tau (1e-5 m/s)

Outputs (per constraint row k, one per node):
  F_k as above; the constraint value is max_k F_k <= 0.
"""

import numpy as np


```

`validation_min_burn_gap_25min_end_50m_ahead.py`:

```python
"""Validation for the scenario: one check per requested constraint.

Checks (judged at the nodes, with explicit unit-appropriate tolerances):
  min_burn_gap                  - the time gap between every pair of consecutive
                                  counted burns (impulse >= burn_floor_mps) is
                                  >= min_burn_gap_sec.
  ends_50m_ahead_of_target      - the final RTN position is 50 m ahead of the
                                  target, i.e. within 1 mm of [0, +50, 0] m.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    a = np.asarray(ctx.a, dtype=float)
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    n = ctx.n_time

    # --- 1) consecutive burns at least min_burn_gap_sec apart -------------------
    gap_req = float(p.get("min_burn_gap_sec", 1500.0))
    floor = float(p.get("burn_floor_mps", 1e-6))
    tol_gap = 1e-3  # s; node times are a fixed grid (differences exact to ~1e-9 s)

    mag = np.linalg.norm(a, axis=1)
    burns = np.flatnonzero(mag >= floor)

    if burns.size >= 2:
        gaps = np.diff(tvec[burns])
        i_min = int(np.argmin(gaps))
        min_gap = float(gaps[i_min])
        k0, k1 = int(burns[i_min]), int(burns[i_min + 1])
        dt = float(tvec[1] - tvec[0])
        checks.append(make_check(
            "min_burn_gap",
            min_gap >= gap_req - tol_gap,
            value=min_gap, limit=gap_req, tol=tol_gap, worst_index=k1, units="s",
            detail=(f"{burns.size} counted burns (impulse >= {floor:g} m/s); smallest gap "
                    f"between consecutive burns = {min_gap:.2f} s (steps {k0} -> {k1}), "
                    f"required >= {gap_req:g} s; one node step = {dt:.2f} s")),
        )
    else:
        checks.append(make_check(
            "min_burn_gap", True,
            value=None, limit=gap_req, tol=tol_gap, units="s",
            detail=f"only {burns.size} counted burn(s) (impulse >= {floor:g} m/s); "
                   f"no consecutive pair to space",
        ))

    # --- 2) trajectory ends 50 m ahead of the target ----------------------------
    pos = np.asarray(ctx.pos, dtype=float)  # RTN [R, T, N], m
    vel = np.asarray(ctx.vel, dtype=float)  # RTN, m/s
    ahead_point = np.array([0.0, 50.0, 0.0])
    dist = float(np.linalg.norm(pos[-1] - ahead_point))
    tol_m = 1e-3  # 1 mm, far below the 50 m scale
    checks.append(make_check(
        "ends_50m_ahead_of_target",
        dist <= tol_m,
        value=dist, limit=tol_m, tol=tol_m, worst_index=n - 1, units="m",
        detail=(f"final RTN position = ({pos[-1][0]:.3f}, {pos[-1][1]:.3f}, {pos[-1][2]:.3f}) m; "
                f"distance to the 50 m ahead point (0, +50, 0) = {dist:.2e} m "
                f"(required <= {tol_m:g} m); final relative speed = "
                f"{float(np.linalg.norm(vel[-1])):.2e} m/s"),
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
Solver status: stopped_unbounded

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
Solver status: optimal_inaccurate

## Run 11

Request:

> Inside 15 m of the target, the chaser must always remain within a 20 degree cone ahead of the target, meaning the positive along-track direction, and the trajectory should end with the chaser docked to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> Never let the delta-v spent from 75% of the trajectory onward go beyond 35% of the delta-v of the whole trajectory, and have the chaser finish 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 13

Request:

> Flight, we need a docking plan where, once the chaser is inside 15 m of range, the line from the target to the chaser is held to no more than 10 degrees off the direction ahead of the target, meaning the positive along-track direction.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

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
Solver status: stopped_unbounded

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
