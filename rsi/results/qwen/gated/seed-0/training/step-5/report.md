# Report

6 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Everything is complete and consistent. Final summary:

## Result: PASSING scenario run

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_dock/`
**Run:** `runs/thruster_cooldown_dock__params-437c01102f/2` — `solve: optimal (3 iter)`, **validation: PASS**, all checks green:

| Check | Result |
|---|---|
| `thruster_cooldown_gap` | 6 burns at steps {4, 12, 20, 28, 68, 73}; min gap **1859.6 s (31 min)** ≥ 1200 s |
| `docked_at_end_position` | 4.1e-07 m at step 74 |
| `docked_at_end_velocity` | 2.4e-10 m/s at step 74 |
| `scenario_keep_out` | worst 11.34 m at step 59 (limit 5 m) |
| `docks_at_end_not_early` | 0 early-docked nodes |

Total Δv: 3.78 cm/s. Trajectory: approaches from −T, holds a 5 m along-track standoff at nodes 60–72 (constraint active at 60/61/72, position 8.5 m from target at 72), final burn at 73 (22 mm/s) inside the arrival window, docked exactly at 74.

## How it was solved

Two convex, hard constraints (both documented in `README.md`):

1. **`thruster_cooldown_burn_schedule`** — burns restricted to the candidate set `{0, 4, 8, …, 68, 73}` (`||a[i]|| ≤ 0` everywhere else), the largest 4-node-spaced grid subset (1487.7 s > 1200 s cooldown), so any two burns are automatically ≥ ~25 min apart. This is the price of a hard convex guarantee for a disjunctive "at most one burn per window" requirement (per-star convex conjunctions were proven infeasible; soft non-convex SCP-linearized encodings failed — the row-local linearization lets new burns grow orthogonally, smearing 11–75 micro-burns).
2. **`terminal_approach_standoff`** — the key fix for the lingering `docks_at_end_not_early` failure. The check flags nodes 0..72 within 1 cm, but the terminal condition structurally forces the position at the *last burn node* to the target (a trailing impulse can only cancel velocity). With the last slot at 72, **every** feasible solution sat at the target at 72 — unsatisfiable. Moving the last slot to 73 (dropping 72, which would violate the cooldown) puts the forced zero-position inside the arrival window, and the convex one-sided half-space `T_t = (ψ_t s_t)[1] ≤ −5 m` for t = 60..72 keeps the approach out of the target until the final window — hard in every SCP subproblem *and* in the warm-start reference, so it converges in 3 iterations (extending the non-convex keep-out window instead blew up the penalty mechanism).

Documented assumptions: "about 20 minutes" → 1200 s; docking → terminal ROE exactly `[0,0,0,0,0,0]`; initial state strict default `[0,−100,0,0,0,0]`; keep-out left at runtime default (5 m to step 59); burn times restricted to the candidate grid (mild inner approximation, plain min-fuel solution is at most 1 node off it).
```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: thruster cooldown between burns + docking at the target.

Requirement: after each burn the thruster needs about 20 minutes to cool down before it
can fire again; the chaser must dock with the target.

Docking: the terminal ROE state is the target itself, set via
`default_final_state_roe = [0, 0, 0, 0, 0, 0]` in case_params.json (the runtime pins the
final state exactly).

Cooldown (convex, node-based, exact guarantee). A burn at node i is a nonzero impulsive
action a[i]. On the node grid (dt = 371.93 s), the gap between two distinct burn nodes
is an integer multiple of dt, and the smallest multiple that meets the 1200 s cooldown
is 4 nodes = 1487.7 s. The requirement "no two burns less than 1200 s apart" is
guaranteed by restricting burns to the 4-spaced candidate set

    {0, 4, 8, ..., 68, 73}      (19 candidate times)

which is the largest subset of the grid whose nodes are pairwise at least one cooldown
apart and which contains the first arrival-window node (73): any two burns the solver
picks are automatically at least 1487.7 s apart (~24.8 min > the required ~20 min).
The constraint is a hard convex constraint `||a[i]|| <= 0` for every node outside the
candidate set.

This is a mild inner approximation of the requirement (burn times are restricted to the
candidate grid instead of being any grid node); it is the price of a hard convex
guarantee. The plain min-fuel solution of this boundary-value problem uses burns at
steps {0, 10, 63, 73}, i.e. at most 1 node off the candidate set {0, 4, ..., 68, 73},
so the fuel impact is small. (An exact "at most one burn per window" encoding is
disjunctive and cannot be represented as a convex constraint; a soft non-convex
SCP-linearized encoding was tried and is not robust here: the row-local linearization
cannot block a new burn growing in a direction orthogonal to the reference action, and
the solver smears small burns across many nodes instead.)

Terminal approach standoff (convex). The automatic `docks_at_end_not_early` check flags
any of nodes 0..n-3 that sits within 1 cm of the target (only the last two nodes count
as the arrival). The scenario-wide keep-out (5 m) covers only nodes 0..59 (80% of the
trajectory), so without extra work the fuel-optimal path docks at the target around
node 72 and sits there, failing the check. Extending the (non-convex) keep-out window
into the terminal region destabilizes the SCP: the warm-start reference is built from
the convex constraints only and violates an extended keep-out window by several meters,
and the penalty mechanism then blows up to its cap. Instead, the approach is enforced
with a convex one-sided standoff: the chaser starts 100 m behind the target along -T
and the fuel-optimal path approaches from -T, so requiring the along-track (T) component
of the RTN position, `T_t = (psi_t @ s_t)[1]`, to stay at or below `-terminal_standoff_m`
for the approach nodes (60..72) keeps every one of them at least 5 m from the target
(a one-sided component bound lower-bounds the distance) and forces the crossing into the
target to happen inside the final two-node arrival window. Being convex, the standoff is
hard in every SCP subproblem and is included in the warm-start reference, so SCP
converges cleanly.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return [self._burn_schedule(p), self._terminal_standoff(p)]

    def _burn_schedule(self, p):
        """Hard convex restriction of burn times to a stride-spaced candidate set.

        The set is `{0, stride, 2*stride, ...}` plus the first arrival-window node
        (n_time - 2), with any stride-conflicting neighbor of that node removed. The
        terminal addition matters: the terminal condition pins s[n_time-1] exactly, and
        the last impulse before it can only cancel the velocity component at its own
        node, so the position at the last burn node is forced to the target. With the
        last slot at n_time - 3 the chaser would sit at the target one node before the
        arrival window (failing `docks_at_end_not_early`); with the last slot at
        n_time - 2 the forced zero position falls inside the arrival window, and the
        node just before it stays free for the approach standoff.
        """
        stride = int(p.get("burn_stride", 4))
        t_arrival = self.n_time - 2  # first node of the two-node arrival window

        # Candidate burn nodes: the largest grid subset with pairwise gaps of at least
        # one cooldown (4 nodes = 1487.7 s >= 1200 s), plus the arrival-window node.
        allowed = set(range(0, self.n_time, stride))
        allowed = {i for i in allowed if not (0 < t_arrival - i < stride)}
        allowed.add(t_arrival)

        def constraint(t):
            if t in allowed:
                return None
            return [cp.norm(self.a[t]) <= 0.0]

        return {
            "type": "convex",
            "label": "thruster_cooldown_burn_schedule",
            "trigger_condition": "always",
            "constraint": constraint,
        }

    def _terminal_standoff(self, p):
        """Convex one-sided standoff at the terminal approach window.

        Keeps the along-track position T_t <= -standoff for nodes t0..(n_time-3), so the
        chaser crosses into the target only during the final two-node arrival window.
        """
        standoff = float(p.get("terminal_standoff_m", 5.0))
        t0 = int(p.get("terminal_standoff_start", 60))
        t1 = self.n_time - 3  # last node before the two-node arrival window

        def constraint(t):
            if not (t0 <= t <= t1):
                return None
            # RTN position [R, T, N] at node t: self.s is the state in ROE elements and
            # self.psi the static ROE -> RTN map, so this is affine in the variables.
            rtn_t = np.asarray(self.psi[t], dtype=float) @ self.s[t]
            return 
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
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    tvec = ctx.tvec_sec
    n = ctx.n_time
    dv = np.linalg.norm(ctx.a, axis=1)  # impulsive delta-v magnitude per node [m/s]

    # --- Constraint: thruster cooldown (>= cooldown_sec between any two burns) --------
    cooldown = float(p.get("cooldown_sec", 1200.0))
    deadband = float(p.get("burn_deadband_mps", 1e-4))
    tol_gap = float(p.get("cooldown_check_tol_sec", 1.0))

    burns = np.flatnonzero(dv > deadband)
    if burns.size < 2:
        checks.append(make_check(
            "thruster_cooldown_gap", True,
            value=None, limit=cooldown, tol=tol_gap, units="s",
            detail=f"only {burns.size} burn(s) above the {deadband * 1e3:g} mm/s deadband, "
                   "so there is no burn pair that needs a gap",
        ))
    else:
        gaps = tvec[burns[1:]] - tvec[burns[:-1]]
        k = int(np.argmin(gaps))
        i0, i1 = int(burns[k]), int(burns[k + 1])
        checks.append(make_check(
            "thruster_cooldown_gap", bool(gaps[k] >= cooldown - tol_gap),
            value=float(gaps[k]), limit=cooldown, tol=tol_gap,
            worst_index=i1, units="s",
            detail=f"minimum time between consecutive burns; {burns.size} burns detected "
                   f"(steps {', '.join(str(int(b)) for b in burns)}), tightest pair "
                   f"steps {i0} -> {i1}",
        ))

    # --- Requirement: dock with the target (terminal state pinned to the target) ------
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    dp_lim = float(p.get("dock_pos_limit_m", 0.01))
    dp_tol = float(p.get("dock_pos_tol_m", 1e-3))
    dv_lim = float(p.get("dock_vel_limit_mps", 0.01))
    dv_tol = float(p.get("dock_vel_tol_mps", 1e-3))

    checks.append(make_check(
        "docked_at_end_position", pos_end <= dp_lim + dp_tol,
        value=pos_end, limit=dp_lim, tol=dp_tol, worst_index=n - 1, units="m",
        detail="distance to the target at the final node (the runtime pins the terminal "
               "ROE state to the target)",
    ))
    checks.append(make_check(
        "docked_at_end_velocity", vel_end <= dv_lim + dv_tol,
        value=vel_end, limit=dv_lim, tol=dv_tol, worst_index=n - 1, units="m/s",
        detail="relative speed to the target at the final node",
    ))

    return checks

```

## Run 2

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 1.18 deg

Agent's final message:

```


Done. Final report:

# Scenario: `docking_fwd_cone` — created, solved, **validation: FAIL** (diagnosed as a runtime numerical/convergence issue)

## Files (mode: create-new)
`OCP Gen Results/rpod-constraint-integration/scenarios/docking_fwd_cone/` — `constraint_candidate_template_docking_fwd_cone.py` (SCP), `validation_docking_fwd_cone.py`, `plotting_docking_fwd_cone.py`, `plot_config_docking_fwd_cone.py`, `case_params.json`, `README.md`

## Constraint math (RTN frame, target at origin)
Chaser position `r = [R, T, N] = ψ[t]·s[t]`. Requested condition: **if** `|r| ≤ 40 m` **then** angle between target→chaser and `+T` ≤ 25°, i.e. `√(R²+N²) ≤ tan(25°)·T`. Encoded as the (exact, verified) non-convex row function, positive = violated:

```
h(r) = max(0, √(R²+N²) − tan(25°−margin)·T) · max(0, (40 − |r|)/40)
h(r) ≤ 0  ⇔  in the cone  OR  outside the 40 m sphere
```

Verified: 100% agreement with the brute-force interpretation over 300,000 random points; JAX-differentiable; identically zero in all feasible regions. Enforced at the nodes and along the coasts (runtime default, 49 samples/coast).

## Assumptions / defaults chosen (unattended)
| Choice | Value | Why |
|---|---|---|
| `initial_state_roe` | `[0, -100, 0, 0, 0, 0]` | Skill-mandated strict default: 100 m behind the target on-axis — the natural "docking" approach start |
| `default_final_state_roe` | `[0, 0, 0, 0, 0, 0]` | The request is a docking scenario; terminal state = the target (dock) |
| Scenario-wide keep-out | runtime defaults (5 m until 80% of trajectory) | Not asked to change; not used to implement the requested constraint |
| `cone_range_limit_m` / `cone_half_angle_deg` | 40.0 / 25.0 | As stated |
| `cone_angle_margin_deg` | 0.5 | Non-convex constraints are enforced softly; skill-prescribed small stated tightening (24.5° enforced) so the soft landing satisfies the requested 25° |
| `cone_check_tol_m`, `cone_check_min_range_m`, `dock_check_tol_m` | 0.001 m / 0.05 m / 0.01 m | Chosen once before seeing results; the 0.05 m minimum range excludes the target point where the angle is undefined |

## Final run (marked final)
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/docking_fwd_cone/runs/docking_fwd_cone__params-cdd15389a3/run2`
- Solve: **stopped_unbounded (21 iter)**, Δv ≈ 0.117 m/s, docks at 3 µm
- **All checks as printed:**
  - `[FAIL] fwd_cone_40m`: worst **0.152446 m** at step 70 (26035 s) (limit 0, tol 0.001)
  - `[info] fwd_cone_40m_angle`: worst **26.1782 deg** at step 70 (26035 s) (limit 25, tol 0.01)
  - `[ok] docks_at_end`: worst 2.96e-06 m at step 74 (limit 0.01)
  - `[info] fwd_cone_40m_between_nodes`: worst **0.66352** at step 59 (21944 s) (limit 0, tol 0.001)
  - `[ok] scenario_keep_out_between_nodes`: worst −38.6241 at step 58 (limit 0, tol 0.001)
  - `[ok] scenario_keep_out`: worst 43.3362 m at step 59 (limit 5, tol 0.001)
  - `[ok] docks_at_end_not_early`: 0 nodes (limit 0)
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scena
```

`constraint_candidate_template_docking_fwd_cone.py`:

```python
"""Scenario SCP file: docking-from-the-forward-cone constraints only.

Requirement: while within `cone_range_limit_m` (40 m) of range of the target, the line from the
target to the chaser must stay within `cone_half_angle_deg` (25 deg) of the target's forward
direction, the positive along-track (+T) axis. The chaser docks with the target at the end
(terminal state = the target, set via case_params.json).

Convex or non-convex: the condition "inside the 40 m sphere -> inside the 25 deg cone about +T"
is a spatial implication; its feasible set (cone  UNION  outside-the-sphere) is not convex, so it
is a non-convex row_func, linearized and enforced softly at the nodes and along the coasts.

Math (RTN position r = [R, T, N] = psi[t] @ s[t], target at the origin):

    gate(r)        = max(0, (R_lim - |r|) / R_lim)      0 outside the sphere, 1 at the target
    cone_excess(r) = sqrt(R^2 + N^2) - tan(half) * T    > 0 when the line target->chaser is
                                                            more than `half` from +T
    h(r)           = max(0, cone_excess) * gate

    h(r) <= 0  <=>  in the cone  OR  outside the 40 m sphere  (exactly the requested condition).

h is in meters (positive = violated). The formulation is a single (a.e. smooth) expression, zero
outside the sphere and zero inside the cone, active only inside-the-sphere-and-outside-the-cone,
where its gradient always guides the chaser toward the cone (no branch of the disjunction that
pushes it out of the sphere); run 1 used the equivalent min(cone_excess, gate) disjunction, whose
branch switching oscillated the SCP iteration and whose O(R_lim)-sized rows lost the subproblem at
high slack penalties. The feasible set is identical in both forms.

The `cone_angle_margin_deg` parameter tightens the *enforced* half-angle by a small stated margin
(non-convex constraints are enforced softly; the margin is the skill-prescribed tightening so the
soft landing satisfies the requested angle); the validation check always keeps the requested
`cone_half_angle_deg` as its limit.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R_lim = float(p.get("cone_range_limit_m", 40.0))
        half_deg = float(p.get("cone_half_angle_deg", 25.0)) - float(p.get("cone_angle_margin_deg", 0.0))
        k = float(np.tan(np.deg2rad(half_deg)))
        # sqrt(1e-8) keeps the cone apex (the target itself) exactly feasible: h(target) = 0.
        apex_eps = float(np.sqrt(1e-8))

        def row_func(z_row, psi_row):
            r = psi_row @ z_row[:self.nx]
            R, T, N = r[0], r[1], r[2]
            rng = jnp.sqrt(R * R + T * T + N * N + 1e-8)
            gate = jnp.maximum(0.0, (R_lim - rng) / R_lim)
            cone_excess = jnp.sqrt(R * R + N * N + 1e-8) - apex_eps - k * T
            return jnp.maximum(0.0, cone_excess) * gate

        return [
            {
                "type": "non-convex",
                "label": "fwd_cone_40m",
                "trigger_condition": "always",
                "row_func": row_func,
                # Tolerance of the automatic between-nodes check, in the row_func's units (meters).
                "tol": float(p.get("cone_check_tol_m", 1e-3)),
            }
        ]

```

`validation_docking_fwd_cone.py`:

```python
"""Validation for the docking-from-the-forward-cone scenario.

One counted check per requested condition, plus one informational (readable, degrees) companion
to the cone check. The checked quantity is the same one the constraint enforces:
the cone margin  off = sqrt(R^2 + N^2) - tan(half)*T  (<= 0 means within `half` of +T),
evaluated at the nodes whose range is inside the 40 m gate.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R_lim = float(p.get("cone_range_limit_m", 40.0))
    half_deg = float(p.get("cone_half_angle_deg", 25.0))
    k = float(np.tan(np.deg2rad(half_deg)))
    min_range = float(p.get("cone_check_min_range_m", 0.05))
    tol = float(p.get("cone_check_tol_m", 1e-3))

    pos = np.asarray(ctx.pos, dtype=float)
    rng = np.linalg.norm(pos, axis=1)
    off = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2) - k * pos[:, 1]

    # Nodes inside the 40 m gate. The docked final node (range ~ 0) is degenerate (the line
    # target->chaser is undefined at the target, which the cone contains as its apex), so the
    # angle is judged only where range >= min_range.
    active = (rng <= R_lim) & (rng >= min_range)

    checks = []
    checks.append(threshold_check(
        "fwd_cone_40m", off, 0.0, kind="max", tol=tol, active=active, units="m",
        detail=(f"cone margin sqrt(R^2+N^2) - tan({half_deg:g} deg)*T at the nodes with "
                f"{min_range:g} m <= range <= {R_lim:g} m; <= 0 means the line target->chaser is "
                f"within {half_deg:g} deg of +T (forward)"),
    ))

    # Informational companion in degrees, same active nodes (reported, not counted).
    if np.any(active):
        ang = np.degrees(np.arctan2(np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2), pos[:, 1]))
        idx = np.flatnonzero(active)
        worst = int(idx[int(np.argmax(ang[active]))])
        checks.append(make_check(
            "fwd_cone_40m_angle", ang[worst] <= half_deg + 0.01, value=float(ang[worst]),
            limit=half_deg, tol=0.01, worst_index=worst, units="deg",
            detail=f"same check as fwd_cone_40m expressed as the angle from +T at the gated nodes "
                   f"({int(np.sum(active))} nodes active); informational",
            informational=True,
        ))
    else:
        checks.append(make_check(
            "fwd_cone_40m_angle", True, value=None, limit=half_deg, tol=0.01, units="deg",
            detail="no node with range inside the 40 m gate (excluding the docked final node); "
                   "see the between-nodes check and figures for the coasts",
            informational=True,
        ))

    # Docking scenario: the chaser must actually be at the target at the end.
    dock_tol = float(p.get("dock_check_tol_m", 0.01))
    checks.append(make_check(
        "docks_at_end", rng[-1] <= dock_tol, value=float(rng[-1]), limit=dock_tol,
        worst_index=len(rng) - 1, units="m",
        detail="range at the final node; the scenario's terminal state is the target (docking)",
    ))

    return checks

```

## Run 3

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 5 nodes

Agent's final message:

```


Everything checks out independently. The task is complete — here's the summary.

## Result: **PASS** — final run marked

```
ahead50_minsep37min  run ahead50_minsep37min__params-04f7542cbb/2
  solve: optimal (1 iter)   validation: PASS
  [ok] end_ahead_50m           final RTN (0, 50.0000, 0) m — error 2.7e-6 m
  [ok] min_maneuver_separation smallest gap 61.99 min >= 37 min required
  [ok] maneuver_summary        4 maneuvers (nodes [0, 10, 62, 73]), total dV 3.841 mm/s
```

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_minsep37min/` (constraint template, validation, plotting, plot config, `case_params.json`, `README.md`); final run in `runs/ahead50_minsep37min__params-04f7542cbb/2/` with `report.json`, `solver_log.txt`, `trajectory.npz`, 12 `figs/` (incl. `maneuver_separation.png`, `end_ahead_50m.png`) and a rebuilt HTML dashboard; `final_run.json` points at it.

## How each requirement was implemented

1. **"End 50 m ahead of the target"** — terminal ROE `[0, 50, 0, 0, 0, 0]` (hard equality of the runtime). The ROE→RTN map sends this to exactly (0, +50, 0) m with zero relative velocity at the final node, so the chaser ends 50 m ahead and coasts with the target. Verified by a validation check (1 cm tolerance) and independently from `trajectory.npz`.
2. **"Two consecutive maneuvers never closer than 37 min"** — with dt = 371.93 s (6.199 min/node), this is **K = ceil(2220 s/dt) = 6 node steps** (37.19 min). Since "no second non-zero action within K steps" is a combinatorial property a QP can't express directly, it uses the runtime's **non-convex `row_func`** mechanism: the trigger forbids any node within K−1 steps after a maneuver (burn > 1e-4 m/s) of the current SCP reference, and `row_func = ‖a_t‖ − threshold` is pushed to ≤ 0 by the slack/penalty machinery each iteration. I verified the enforcement path with a synthetic reference containing a 4-step-apart pair: the trigger marked the right rows, the later burn read violated with a correct linearization (it gets pushed out).
3. The fuel-optimal solution naturally places its 4 burns at t = 0, 62.0, 391.4, 455.6 min — gaps **61.99 / 322.34 / 68.19 min**, all ≥ 37 min — so the constraint acts as an active guard (non-convex slack 0) and SCP converged in 1 iteration. The scenario-wide keep-out (5 m until 80 %) was also satisfied at nodes and between nodes.

## Assumptions made (unattended run)

- **Mode: create-new** — the repo contained no existing scenarios to clone or edit, and the request referenced none.
- **"Ahead" = +T (along-track, prograde)** direction of the relative RTN frame; ending *at* the offset means zero relative velocity. Pure +T is the λ component of the ROE parametrization.
- **Initial state left at the runtime default** `[0, −100, 0, 0, 0, 0]` (≈ 100 m behind) — the request only changed the end state.
- **"Maneuver" = impulsive ΔV above 1e-4 m/s** (solver dust is ~1e-9 m/s), parameterized as `maneuver_threshold_mps`; the 37-min value is parameterize
```

`constraint_candidate_template_ahead50_minsep37min.py`:

```python
"""Scenario constraints for: "End 50 m ahead of the target. Two consecutive
maneuvers can never be closer than 37 minutes apart."

Mode: create-new (standalone scenario; no source scenario).

Requirement 1 -- "End 50 m ahead of the target":
    Implemented by the terminal state, not by a candidate constraint.
    case_params.json sets default_final_state_roe = [0, 50, 0, 0, 0, 0]:
    zero radial (R) and normal (N) offsets, +50 m along-track (T) offset, and
    zero relative velocity.  "Ahead" is interpreted as the +T (along-track,
    prograde) direction of the relative RTN frame; in the ROE parametrization a
    pure +T offset is the lambda (along-track phase) component, and at the final
    node the ROE->RTN map sends [0, 50, 0, 0, 0, 0] to exactly (0, 50, 0) m in
    RTN position with zero relative velocity, i.e. the chaser ends 50 m ahead of
    the target and coasts with it.  The terminal state is a hard equality
    constraint of the runtime, so no candidate is needed here.

Requirement 2 -- "Two consecutive maneuvers can never be closer than 37 minutes
apart":
    The horizon has n_time = 75 nodes with uniform spacing dt = T_f/74 ~= 371.9 s
    (6.20 min).  Define
        K = ceil(37 min / dt) = 6     (6 steps = 37.19 min >= 37 min)
    and call a node a "maneuver" if its impulsive delta-v magnitude exceeds
    maneuver_threshold_mps (1e-4 m/s; solver dust is ~1e-9 m/s).  The requirement
    is: if b is a maneuver node, then nodes b+1 ... b+K-1 must carry no maneuver,
    i.e. their action must be (numerically) zero.

    This is a non-convex (combinatorial) sequencing constraint: a QP cannot
    directly forbid "a second non-zero action within K steps".  It is implemented
    with the runtime's non-convex row_func mechanism, which the SCP loop
    re-linearizes and re-penalizes at every iteration:

        * trigger_condition: row t is active ("forbidden") when it lies within
          K-1 node steps after a maneuver node of the *current SCP reference
          trajectory* (the last accepted iterate).
        * row_func(t) = ||a_t|| - threshold: violated when the forbidden node
          t carries more delta-v than the threshold.

    Each iteration therefore pushes the reference's maneuvers out of the K-step
    window that follows any other maneuver; the SCP fixed point is a trajectory
    whose maneuvers are pairwise at least K node steps (37.19 min) apart.  The
    constraint is enforced through the runtime's slack/penalty machinery
    (non-convex penalty, initially 1e5), so it is very strong but not
    algebraically hard.
"""

import numpy as np

import jax.numpy as jnp

from . import parameters as param  # noqa: F401  (runtime constants, kept for reference)
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        sep_min_sec = float(p.get("min_maneuver_sep_min", 37.0)) * 60.0
        maneuver_thr = float(p.get("maneuver_threshold_mps", 1e-4))
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        # minimum number of node steps whose duration is at least the required separation
        min_steps = int(np.ceil(sep_min_sec / dt - 1e-9))
        nx = self.nx

        def forbidden_row(row_idx, z_ref, n_rows, n_time, tvec_sec):
            """True when node row_idx must not carry a maneuver: it lies within
            (min_steps - 1) steps after a maneuver node of the current reference."""
            try:
                if z_ref is None or min_steps <= 0:
                    return False
                a_ref = np.asarray(z_ref, dtype=float)[:, nx:nx + 3]
                burns = np.flatnonzero(np.linalg.norm(a_ref, axis=1) > maneuver_thr)
                if burns.size == 0:
                    return False
                r = int(row_idx)
                return bool(np.any((burns < r) & (r - burns < min_steps)))
            except Exception:
                return False

        return [
            {
                "type": "non-convex",
                "label": "min_maneuver_separation",
                "trigger_condition": forbidden_row,
                # positive (violated) when this node carries more delta-v than
                # the maneuver threshold; +1e-12 keeps the norm differentiable at a = 0
                "row_func": lambda z_row, psi_row: (
                    jnp.sqrt(jnp.sum(z_row[nx:nx + 3] ** 2) + 1e-12) - maneuver_thr
                ),
                "coast": False,  # node-based sequencing constraint: no coast meaning
                "tol": 1e-3,  # m/s (informational between-nodes machinery only)
            },
        ]

```

`validation_ahead50_minsep37min.py`:

```python
"""Validation for the scenario:
  1. "End 50 m ahead of the target"  -> final RTN position (0, +50, 0) m.
  2. "Two consecutive maneuvers can never be closer than 37 minutes apart"
     -> smallest time gap between consecutive maneuvers (burns above the
        maneuver threshold) is at least 37 minutes.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    pos = ctx.pos  # smooth (coast-propagated) RTN position, shape (n_coast, 3)
    a = ctx.a      # node actions, shape (n_time, 3)
    tvec = ctx.tvec_sec
    n = ctx.n_time
    dt = float(tvec[1] - tvec[0])

    # --- 1. "End 50 m ahead of the target" ------------------------------------------
    # Ahead = +T (along-track).  The requested end state is ROE [0, 50, 0, 0, 0, 0],
    # which maps to RTN position (0, 50, 0) m with zero relative velocity at the
    # final node.  Tolerance: 1 cm (the terminal state is a hard equality of the
    # solver; this tolerance only guards against floating-point rounding).
    end_tol = 1e-2  # m
    end_pos = np.asarray(pos[-1], dtype=float)
    end_err = float(np.linalg.norm(end_pos - np.array([0.0, 50.0, 0.0])))
    checks.append(make_check(
        "end_ahead_50m",
        end_err <= end_tol,
        value=end_err,
        limit=0.0,
        tol=end_tol,
        worst_index=n - 1,
        units="m",
        detail=(
            f"final RTN position ({end_pos[0]:.4f}, {end_pos[1]:.4f}, {end_pos[2]:.4f}) m vs "
            "requested (0, 50, 0) m: 50 m ahead of the target (+T), zero relative velocity"
        ),
    ))

    # --- 2. "Two consecutive maneuvers can never be closer than 37 minutes apart" ----
    sep_min_sec = float(p.get("min_maneuver_sep_min", 37.0)) * 60.0
    thr = float(p.get("maneuver_threshold_mps", 1e-4))
    dv = np.linalg.norm(np.asarray(a, dtype=float), axis=1)
    mnodes = np.flatnonzero(dv > thr)
    if mnodes.size >= 2:
        gaps_sec = np.diff(mnodes).astype(float) * dt
        k = int(np.argmin(gaps_sec))
        gap_min_sec = float(gaps_sec[k])
        # The constraint enforces whole node steps: 6 steps = 37.19 min >= 37 min,
        # so a 0.1 s tolerance (<< dt) is more than enough for the time comparison.
        gap_tol = 0.1  # s
        checks.append(make_check(
            "min_maneuver_separation",
            gap_min_sec >= sep_min_sec - gap_tol,
            value=gap_min_sec,
            limit=sep_min_sec,
            tol=gap_tol,
            worst_index=int(mnodes[k]),
            units="s",
            detail=(
                f"smallest time gap between consecutive maneuvers = {gap_min_sec / 60.0:.2f} min "
                f"(nodes {int(mnodes[k])} -> {int(mnodes[k + 1])}); "
                f"required >= {sep_min_sec / 60.0:.1f} min"
            ),
        ))
    else:
        checks.append(make_check(
            "min_maneuver_separation",
            True,
            detail=(
                f"only {int(mnodes.size)} maneuver above the {thr:g} m/s threshold; "
                "the separation requirement is vacuously satisfied"
            ),
        ))

    # --- informational: maneuver summary ---------------------------------------------
    if mnodes.size:
        summary = (
            f"{mnodes.size} maneuvers (nodes {list(map(int, mnodes))}), "
            f"total dV = {dv.sum() * 1e3:.3f} mm/s"
        )
    else:
        summary = "no maneuvers above the threshold"
    checks.append(make_check("maneuver_summary", True, informational=True, detail=summary))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```

```

`constraint_candidate_template_late_dv_budget.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Scenario: the chaser starts 100 m behind the target and must end 100 m ahead of it
(that end state is the runtime terminal constraint, not a candidate below). The scenario
constraint: the delta-v used from 50% of the trajectory onward may be at most 30% of
the delta-v of the whole trajectory.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Late delta-v budget:  S_late(a) <= cap * S_total(a),

        S_late = sum_{i >= i0} ||a_i||,  S_total = sum_i ||a_i||  (impulsive delta-v at the nodes).

        The feasible set is NOT convex: it is a "double wedge" in delta-v space (two budget-
        satisfying profiles that burn in opposite phases average to one that burns in both
        phases and violates the budget), so no equivalent DCP form exists - e.g. the epigraph
        "x <= S_total, S_late <= cap*x" is rejected by DCP, and the other direction makes the
        constraint vacuous. It is therefore registered as a non-convex candidate, enforced by
        the same SCP mechanism as the scenario keep-out: every subproblem solves a first-order
        (linearized) version of h = S_late - cap*S_total around the current reference with a
        penalized slack, and the outer loop drives the true violation h(z) to zero (it is part
        of the feasibility measure chi, which must reach 1e-2 in the constraint's units).

        The constraint is global in time, so func/jac return per-row arrays with a single
        active row (the final node; trigger 'indices'); there is no row_func, so no
        between-nodes extension is generated (thrust acts only at nodes, so the coast
        delta-v is zero and the node sums are the whole-trajectory delta-v).

        The value is scaled by 1/dv_h_scale_mps so that SCP's fixed feasibility tolerance
        (1e-2) means at most 1e-2 * dv_h_scale_mps m/s of physical overage at convergence.
        """
        n = self.n_time
        start_frac = float(p.get("late_window_start_frac", 0.5))
        cap_frac = float(p.get("late_dv_cap_frac", 0.3))
        h_scale = float(p.get("dv_h_scale_mps", 1e-6))
        # First node at or after start_frac of the trajectory (inclusive). With n_time = 75
        # and start_frac = 0.5 this is node 37, exactly at t = 50% of the horizon.
        i0 = min(max(int(round(start_frac * (n - 1))), 1), n - 1)
        nx, nu = self.nx, self.nu
        eps = 1e-12

        def _dv(z):
            a = np.asarray(z, dtype=float)[:, nx:nx + nu]
            return np.linalg.norm(a, axis=1)

        def _h(z):
            dv = _dv(z)
            h_val = (dv[i0:].sum() - cap_frac * dv.sum()) / h_scale
            out = np.full(n, -1.0, dtype=np.float32)
            out[-1] = float(h_val)
            return out

        def _jac(z):
            # d h / d x with x = [s_0..s_{n-1}, a_0..a_{n-1}]: the budget depends only on the
            # actions. d||a_i||/d a_i = a_i/||a_i|| (zero subgradient at a_i = 0); late nodes
            # enter with +(1-cap)/scale, early nodes with -cap/scale.
            a = np.asarray(z, dtype=float)[:, nx:nx + nu]
            dv = _dv(z)
            g = np.zeros_like(a)
            m = dv > eps
            g[m] = a[m] / dv[m, None]
            coeff = np.where(np.arange(n)[:, None] >= i0, 1.0 - cap_frac, -cap_frac) / h_scale
            J = np.zeros((n, nx + nu), dtype=np.float32)
            J[-1, nx:nx + nu] = (coeff * g).sum(axis=0)
            return J

        return [{
            "type": "non-convex",
            "label": "late_delta_v_budget",
            "trigger_condition": {"type": "indices", "indices": [n - 1]},
            "func": _h,
            "jac": _jac,
        }]

```

`validation_late_dv_budget.py`:

```python
"""Validation for this scenario: one check per requested constraint.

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


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time
    start_frac = float(p.get("late_window_start_frac", 0.5))
    cap_frac = float(p.get("late_dv_cap_frac", 0.3))
    dv_tol = float(p.get("dv_budget_tol_mps", 1e-6))
    end_tol = float(p.get("end_state_tol_m", 1e-3))
    i0 = min(max(int(round(start_frac * (n - 1))), 1), n - 1)

    # --- late delta-v budget: sum_{i >= i0} ||a_i|| <= cap_frac * sum_i ||a_i|| ---
    # Checked on the same quantity and window as the constraint (impulsive delta-v at the
    # nodes). The constraint is non-convex and is enforced by the SCP linearized-constraint +
    # slack mechanism with the constraint value scaled by 1/dv_h_scale_mps, so at convergence
    # the overage is <= 1e-2 * dv_h_scale_mps = 1e-8 m/s; the absolute tolerance below is
    # 100x above that, far above solver precision and far below a meaningful share of the
    # trajectory's delta-v.
    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())
    late = float(dv[i0:].sum())
    overage = late - cap_frac * total
    checks.append(threshold_check(
        "late_delta_v_budget",
        np.array([overage]),
        limit=0.0,
        kind="max",
        tol=dv_tol,
        units="m/s",
        detail=(f"delta-v from {start_frac:.0%} of the trajectory (nodes {i0}..{n - 1}) is "
                f"{late * 1e3:.3f} mm/s out of {total * 1e3:.3f} mm/s total ({100 * late / total if total > 0 else 0:.1f}% "
                f"of the total); it must be <= {cap_frac:.0%} of the total (cap {cap_frac * total * 1e3:.3f} mm/s)"),
    ))

    # --- end state: 100 m ahead of the target ---
    # Enforced exactly by the runtime terminal constraint (s[-1] == [0, 100, 0, 0, 0, 0] ROE);
    # checked here on the final RTN position: T = +100 m (ahead, along the target's velocity),
    # R = N = 0.
    pos_f = ctx.pos[-1]
    t_err = abs(float(pos_f[1]) - 100.0)
    lat_err = float(np.hypot(pos_f[0], pos_f[2]))
    checks.append(make_check(
        "ends_100m_ahead",
        t_err <= end_tol and lat_err <= end_tol,
        value=max(t_err, lat_err),
        limit=end_tol,
        worst_index=n - 1,
        units="m",
        detail=(f"final RTN position [R, T, N] = [{pos_f[0]:.6f}, {pos_f[1]:.6f}, {pos_f[2]:.6f}] m; "
                "the mission must end 100 m ahead of the target (T = +100 m, R = N = 0)"),
    ))

    return checks

```

## Run 5

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


The scenario is complete and passing. Final summary:

## Result: **PASS** — `solve: optimal (9 iter)`

**Requirement:** "End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory."

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/end_50m_ahead_dv_budget/`
**Run:** `.../runs/end_50m_ahead_dv_budget__params-deeadcbb11/1` (report.json, solver_log.txt, trajectory.npz, figs/; dashboard at `.../dashboards/scenarios/end_50m_ahead_dv_budget-runs-end_50m_ahead_dv_budget__params-deeadcbb11-1/dashboard.html`)

### Validation (all counted checks green)
| Check | Value | Limit |
|---|---|---|
| final_position_ahead_50m | 1.4e-6 m | 0.01 m |
| final_stopped | 2.2e-10 m/s | 0.001 m/s |
| **dv_second_half_budget** | **11.6%** of total Δv | 25% |
| scenario_keep_out (5 m, to 80%) | 5.109 m min | 5 m |

Total Δv = 6.696 mm/s; only 0.777 mm/s (one small burn, node 73) spent after the split. Burn pattern is a front-loaded phasing maneuver: −T burns at nodes 0/6, +T match burns at nodes 31/37, correction at 73.

### Assumptions (chosen for the one-shot run)
- **"50 m ahead"** = ROE `[0, +50, 0, 0, 0, 0]`: 50 m in +T (along-track, target's velocity direction); **"stopped"** = zero relative drift (same orbit, 50 m phase offset), enforced exactly by the runtime terminal state.
- **Start:** framework's strict default initial state `[0, −100, 0, 0, 0, 0]` (100 m behind, zero drift).
- **"50% of the way"** = 50% of the 5-orbit horizon in time: node 37 of 75; **"after"** = nodes 38..74.
- **Total Δv** = Σ‖a_t‖ (actions are m/s impulses).
- Enforced with a stated 3e-4 m/s absolute margin (robustness against solver numerics); validation tolerance is the fractional 0.25 + 1e-3.

### How the constraint is integrated
- `dv_after ≤ 0.25·dv_total` is **global and non-convex** (difference of norm sums), so it is supplied as a `func`/`jac` non-convex candidate on one active row (JAX gradient, finite-difference verified).
- Two scenario-side levers were needed for the SCP to converge (both documented in the README):
  1. **Convex warm-start surrogate** (`warm_start_constraints`): caps second-half Δv at 0.75 mm/s in the warm-start problem only, so SCP starts front-loaded with informative constraint gradients (the plain min-fuel start splits Δv 50/50 and its linearization can't see the fix — zero-burn nodes have zero norm gradient).
  2. **Margin 3e-4 m/s** (not 1e-3): keeps the warm start strictly feasible (initial slack = 0); a nonzero initial slack makes the subproblem QP ill-conditioned at w_slack = 1e5 and the penalty weights run away (first attempt hit `max_w` at 5e7).

### Caveats
- SCP converged via its optimality test (|ΔJ| < 1e-5) after 9 iterations; the final iterate is the refined warm start (χ ≈ 2.9e-3, non-convex slack ≈ 1e-13) — compliant with wide margin on the Δv split, so the short of full tightness doesn't affect compliance.
- Informational (non-counted) between-nodes keep-out chec
```

`constraint_candidate_template_end_50m_ahead_dv_budget.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requirement: end 50 m ahead of the target, stopped (zero relative drift), and spend no
more than 25% of the total delta-v after 50% of the way through the trajectory.

"End 50 m ahead, stopped" is the terminal state: default_final_state_roe = [0, 50, 0, 0, 0, 0]
in case_params.json (ROE: 50 m along +T, zero drift), enforced exactly by the runtime.

This file adds the delta-v split constraint:
    dv_total = sum_{t=0}^{n-1} ||a_t||      (total impulsive delta-v, m/s)
    dv_after = sum_{t>split}   ||a_t||      (delta-v spent after 50% of the way, m/s)
    require: dv_after <= dv_after_max_frac * dv_total
It is a global constraint (it sums the burns over all nodes) and its feasible set is
non-convex (a difference of convex norm sums), so it cannot be written as a CVXPY
"convex" constraint or as a per-row "row_func". It is therefore supplied in the
non-convex candidate's func/jac form (accepted by the constraint materializer and
enforced with the same slack-penalized SCP linearization as a row_func): one row
carries the scalar residual, all other rows are inactive. No "row_func" means the
runtime adds no between-nodes coast rows, which is correct here: delta-v is only
spent at the nodes, so there is nothing to constrain on the coasts.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        split = int(round(float(p.get("dv_split_frac", 0.5)) * (n - 1)))  # node at 50% of the way
        frac = float(p.get("dv_after_max_frac", 0.25))
        margin = float(p.get("dv_split_enforce_margin_mps", 3.0e-4))
        active_row = n - 1
        eps = 1e-12  # keeps the norm differentiable at a zero burn (bias ~1e-12 m/s)

        # Weights so that w . norms = dv_after - frac * dv_total.
        w = np.full(n, -frac, dtype=np.float32)
        w[split + 1:] = 1.0 - frac
        w = jnp.asarray(w, dtype=jnp.float32)

        def residual(z):
            a = z[:, self.nx:]
            norms = jnp.sqrt(jnp.sum(a * a, axis=1) + eps)
            return jnp.dot(w, norms) + margin  # <= 0  <=>  dv_after <= frac * dv_total - margin

        def func(z):
            out = np.full(n, -1.0, dtype=np.float32)
            out[active_row] = float(residual(jnp.asarray(z, dtype=jnp.float32)))
            return out

        def jac(z):
            g = jax.grad(residual)(jnp.asarray(z, dtype=jnp.float32))  # (n, nx + nu), state part is 0
            out = np.zeros((n, self.nx + self.nu), dtype=np.float32)
            out[active_row, :] = np.asarray(g[active_row], dtype=np.float32)
            return out

        return [{
            "type": "non-convex",
            "label": "dv_second_half_budget",
            "trigger_condition": {"type": "indices", "indices": [active_row]},
            "func": func,
            "jac": jac,
            "inactive_con_value": -1.0,
        }]

    def warm_start_constraints(self, s, a):
        """Convex warm-start surrogate for the delta-v split (warm-start problem only).

        The plain min-fuel warm start splits its delta-v ~50/50 between the two halves and
        leaves the second-half budget violated by ~2e-3 m/s. From that reference the SCP
        linearization of the (non-convex) ratio constraint cannot see the fix: satisfying it
        requires a NEW early match burn, and the norm's gradient is zero at a zero burn, so
        the linearized residual stays violated and the slack penalty weights run away.

        Adding this convex cap to the (convex) warm-start problem makes the warm start already
        front-loaded (the early match burn is present and nonzero, so the constraint's gradient
        is informative in the first SCP subproblem). The cap is 25% of a nominal total delta-v
        of 3 m/s, the order of the min-fuel delta-v for this problem (the plain min-fuel warm
        start uses 3.8e-3 m/s total). It exists only in the warm-start problem: the enforced
        requirement in the SCP remains the exact ratio constraint, and the cap is tighter than
        the enforced boundary at the warm start (the warm start is then strictly feasible,
        initial slack = 0), while the constrained optimum (~1.4e-3 m/s after the split) still
        satisfies it with room.
        """
        import cvxpy as cp

        out = super().warm_start_constraints(s, a) or []
        n = self.n_time
        p = self.params
        split = int(round(float(p.get("dv_split_frac", 0.5)) * (n - 1)))
        frac = float(p.get("dv_after_max_frac", 0.25))
        nominal_total = float(p.get("dv_nominal_total_mps", 3.0e-3))
        cap = frac * nominal_total
        out.append(cp.sum(cp.norm(a[split + 1:], 2, axis=1)) <= cap)
        return out

```

`validation_end_50m_ahead_dv_budget.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

Tolerances (chosen before running): 1 cm on the final position, 1 mm/s on the final
relative speed, 1e-3 on the delta-v fraction (the constraint itself is enforced a further
1 mm/s inside the requested limit, see the SCP file).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    ahead = float(p.get("end_ahead_m", 50.0))

    # --- "End 50 m ahead of the target" (final node, RTN: R = 0, T = +50 m, N = 0) ---
    pos_f = ctx.pos[-1]
    worst_pos = float(np.max(np.abs(np.array([pos_f[0], pos_f[1] - ahead, pos_f[2]]))))
    checks.append(make_check(
        "final_position_ahead_50m", worst_pos <= 0.0 + 0.01,
        value=worst_pos, limit=0.0, tol=0.01, worst_index=n - 1, units="m",
        detail=f"final RTN position must be [0, {ahead:g}, 0] m: worst of |R|, |T - {ahead:g}|, |N| "
               f"at the final node",
    ))

    # --- "stopped": zero relative drift at the end (final relative speed ~ 0) ---
    speed_f = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "final_stopped", speed_f <= 0.0 + 1e-3,
        value=speed_f, limit=0.0, tol=1e-3, worst_index=n - 1, units="m/s",
        detail="final relative speed (chaser stopped relative to the target)",
    ))

    # --- "no more than 25% of total delta-v after 50% of the way" ---
    dv = np.linalg.norm(ctx.a, axis=1)
    split = int(round(float(p.get("dv_split_frac", 0.5)) * (n - 1)))
    frac = float(p.get("dv_after_max_frac", 0.25))
    dv_total = float(dv.sum())
    dv_after = float(dv[split + 1:].sum())  # nodes strictly after the 50% point
    ratio = dv_after / dv_total if dv_total > 1e-9 else 0.0
    checks.append(make_check(
        "dv_second_half_budget", ratio <= frac + 1e-3,
        value=ratio, limit=frac, tol=1e-3, worst_index=None, units="fraction of total delta-v",
        detail=f"delta-v spent after node {split} (t = {float(p.get('dv_split_frac', 0.5)):.0%} of the "
               f"way): {dv_after:.4g} m/s of {dv_total:.4g} m/s total",
    ))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 9.37 m

Agent's final message:

```


The work is complete: the scenario is written, three runs plus a diagnosis are on record, and run 3 is marked final by the runner (`final_run.json` confirms it). Here is the full report.

# Scenario: `overtake_mid_third_out_of_plane` — **FAIL (solver did not converge)**

## Requirement
The chaser overtakes the target (starts 100 m behind, ends 100 m ahead) and, during the middle third of the trajectory, stays at least 15 m from the orbital plane on either side.

## Constraint math (RTN frame, target at origin; N = orbit normal)
Middle third = nodes 25..50 inclusive of 75 (`n_time//3 .. 2*n_time//3`, ≈ orbits 1.69..3.38 of the 5-orbit horizon).

1. **`overtake_still_behind_at_mid_start`** (convex, node 25): `T(25) ≤ −0.5 m`
2. **`overtake_ahead_at_mid_end`** (convex, node 50): `T(50) ≥ +0.5 m` — together with (1) forces the T = 0 crossing (the overtake) strictly inside the middle third
3. **`out_of_plane_15m_mid_third`** (non-convex, nodes 25..50): `|N(t)| ≥ 15 m`. Enforced via row function `h(N) ≤ 0` with `h = 15.05 − N` for `N ≥ −15.05`, else `h = N + 15.05` — zero set exactly `N ≥ 15.05` or `N ≤ −15.05` (0.05 m margin, since non-convex constraints are soft; the asymmetric form is required because the symmetric `15.05 − |N|` has a zero/sign-flipping gradient at N = 0 and stalled the SCP on the in-plane warm start — runs 1–2). Also enforced between nodes by the runtime.

## Parameters & defaults
- `initial_state_roe = [0, −100, 0, 0, 0, 0]` (default, kept — 100 m behind)
- `default_final_state_roe = [0, 100, 0, 0, 0, 0]` (default pass-by, kept — an overtake ends **ahead** of the target, so the pass-by is the natural end state; docking was not implied)
- `out_of_plane_min_m = 15.0` (requested), `out_of_plane_margin_m = 0.05` (soft-constraint margin, chosen once), `crossing_margin_m = 0.5 m` (chosen once, keeps the crossing off the window boundary)
- Scenario-wide keep-out left at defaults (5 m until 80%) — no conflict (range ≥ 15 m in the window)

## Assumptions made (unattended run)
- "Overtakes … during the middle third" read strictly: the T = 0 crossing must occur *inside* the middle third, enforced by (1)+(2). This also satisfies the looser reading (overtake overall, out-of-plane in the middle third).
- "Orbital plane" = the R–T plane of the target; "15 m out on either side" = `|N| ≥ 15 m`, both sides allowed.

## Final run (marked by the runner)
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/overtake_mid_third_out_of_plane/runs/overtake_mid_third_out_of_plane__crossing_margin_m-0.5__out_of_plane_margin_m-0.05__out_of_plane_min_m-15/3`
- **Solve status: `max_w` (29 iter) — validation: FAIL** (`final_run.json`: `{run: .../3, validation: FAIL, solve: max_w}`)
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/overtake_mid_third_out_of_plane-runs-overtake_mid_third_out_of_plane__crossing_margin_m-0-5__out_of_plane_margin_m-0-05__out_of_plane_min_m-15-3/dashboard.html`

### All checks (as printed)
| 
```

`constraint_candidate_template_overtake_mid_third_out_of_plane.py`:

```python
"""Scenario SCP file for overtake_mid_third_out_of_plane: this scenario's constraints only.

The chaser starts 100 m behind the target (default initial ROE) and ends 100 m ahead
(default final ROE). The overtake -- the along-track crossing of the target, T = 0 --
must happen during the middle third of the trajectory, and during that same middle
third the chaser must stay at least 15 m from the orbital plane on either side,
i.e. |N| >= 15 m (the orbital plane is the R-T plane; N is its normal).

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
        """
        n = self.n_time
        # Middle third of the trajectory (same convention as the API examples):
        # nodes n // 3 .. 2 * n // 3 inclusive (nodes 25..50 for n_time = 75).
        t_mid_start = n // 3
        t_mid_end = 2 * n // 3

        min_n_m = float(p.get("out_of_plane_min_m", 15.0))
        n_margin_m = float(p.get("out_of_plane_margin_m", 0.05))
        cross_margin_m = float(p.get("crossing_margin_m", 0.5))

        # 1) Still behind the target at the start of the middle third: T <= -margin.
        #    Convex (affine in the state).
        c_still_behind = {
            "type": "convex",
            "label": "overtake_still_behind_at_mid_start",
            "trigger_condition": {"type": "indices", "indices": [t_mid_start]},
            "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -cross_margin_m],
        }

        # 2) Ahead of the target at the end of the middle third: T >= +margin.
        #    Convex (affine in the state). Together with (1) this forces the T = 0
        #    crossing (the overtake) to occur strictly inside the middle third.
        c_ahead = {
            "type": "convex",
            "label": "overtake_ahead_at_mid_end",
            "trigger_condition": {"type": "indices", "indices": [t_mid_end]},
            "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] <= -cross_margin_m],
        }

        # 3) At least 15 m from the orbital plane during the whole middle third, on
        #    either side: |N(t)| >= min_n_m for t in [t_mid_start, t_mid_end].
        #    Staying outside the slab |N| < limit is non-convex; the row function
        #    below is <= 0 exactly on the requested feasible set (N >= limit or
        #    N <= -limit) and > 0 (violated) inside the slab. The small margin
        #    keeps the softly enforced constraint clear of the requested 15 m limit.
        #
        # The violation measure is written asymmetrically (a - N above the -limit
        # boundary, N + a below it) instead of the symmetric a - |N|, which
        # would be mathematically identical in its zero set. The symmetric form
        #    has a zero / sign-flipping gradient at N = 0, where the exactly
        #    in-plane warm start sits, so the SCP linearizations pushed alternately
        #    toward +N and -N and the trajectory oscillated through the plane
        #    (observed: +/-40 m wobble, solver terminated at the penalty cap).
        #    The asymmetric form gives a nonzero, consistently signed gradient for
        #    every N > -limit, so the solver commits to one side of the plane.
        limit_n_m = min_n_m + n_margin_m

        def _row_out_of_plane(z_row, psi_row):
            n_rel = (psi_row @ z_row[:self.nx])[2]
            return jnp.where(n_rel >= -limit_n_m, limit_n_m - n_rel, n_rel + limit_n_m)

        c_out_of_plane = {
            "type": "non-convex",
            "label": "out_of_plane_15m_mid_third",
            "trigger_condition": {
                "type": "time_window_idx",
                "start": t_mid_start,
                "end": t_mid_end,
                "end_inclusive": True,
            },
            "row_func": _row_out_of_plane,
        }

        return [c_still_behind, c_ahead, c_out_of_plane]

```

`validation_overtake_mid_third_out_of_plane.py`:

```python
"""Validation for overtake_mid_third_out_of_plane: one check per requested constraint.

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


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    t0 = n // 3          # first node of the middle third (25 for n_time = 75)
    t1 = 2 * n // 3      # last node of the middle third (50 for n_time = 75)
    window = np.arange(t0, t1 + 1)

    min_n_m = float(p.get("out_of_plane_min_m", 15.0))
    TOL_M = 1e-2  # 1 cm; fixed once, unit-appropriate for meters

    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]

    checks = []

    # Out-of-plane keep-out: |N| >= 15 m at the nodes of the middle third (requested value).
    checks.append(threshold_check(
        "out_of_plane_min_absN", np.abs(N), min_n_m, kind="min",
        tol=TOL_M, active=window, units="m"))

    # Same quantity on the coast samples between nodes inside the window (informational):
    # samples 50*k .. 50*(k+1) are the coast from node k to k+1. The worst sample is
    # reported at its containing node index so the summary can place it on the node grid.
    coast_absN = np.abs(ctx.coast_pos[:, 2])
    coast_mask = np.zeros(len(ctx.coast_t), dtype=bool)
    for k in range(t0, t1):
        coast_mask[50 * k:50 * (k + 1)] = True
    coast_idx = np.flatnonzero(coast_mask)
    if coast_idx.size > 0:
        worst_sample = int(coast_idx[np.argmin(coast_absN[coast_idx])])
        checks.append(make_check(
            "out_of_plane_min_absN_coast", bool(coast_absN[coast_idx].min() >= min_n_m - TOL_M),
            value=float(coast_absN[coast_idx].min()), limit=min_n_m, tol=TOL_M,
            worst_index=worst_sample // 50, units="m", informational=True,
            detail=("min |N| on coast samples between nodes inside the middle third "
                    f"(worst sample {worst_sample} on the node {worst_sample // 50} coast)")))

    # Overtake geometry at the window boundaries (requested value: still behind at the
    # window start, already ahead at the window end).
    checks.append(threshold_check(
        "T_behind_at_mid_start", T, 0.0, kind="max", tol=TOL_M,
        active=np.array([t0]), units="m"))
    checks.append(threshold_check(
        "T_ahead_at_mid_end", T, 0.0, kind="min", tol=TOL_M,
        active=np.array([t1]), units="m"))

    # The T = 0 crossing (first node where T goes from negative to non-negative) must
    # occur inside the middle third.
    cross_idx = 0 if T[0] >= 0.0 else None
    for i in range(1, n):
        if T[i - 1] < 0.0 and T[i] >= 0.0:
            cross_idx = i
            break
    passed = cross_idx is not None and t0 <= cross_idx <= t1
    checks.append(make_check(
        "overtake_crossing_in_mid_third", passed,
        value=float(cross_idx) if cross_idx is not None else None,
        worst_index=cross_idx,
        units="node index",
        detail=(f"first node with T >= 0 after T < 0 is {cross_idx}; "
                f"middle third is nodes {t0}..{t1} inclusive")))

    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. Final summary:

## Scenario `coast_mid_trajectory` — PASS, final run marked

**Mode**: create-new (from `templates/`, no existing scenarios were touched).

### Requirement
Chaser moves from 100 m behind the target to a point 50 m ahead of the target; thrusters may only fire during the first and last 10% of the trajectory, coasting in between.

### Constraint math
- **`thrust_off_during_coast`** (convex, enforced exactly, no slack): with node time fraction $f_k = k/(n_{time}-1)$, $n_{time}=75$:
  - thrust allowed: $f_k \le 0.10$ (nodes 0–7) or $f_k \ge 0.90$ (nodes 67–74)
  - **‖a_k‖ ≤ 0** for coast nodes $k = 8 \dots 66$ (the middle 80%)
- **Terminal point**: enforced by the problem's terminal-state constraint, $s_{N-1} = [0, 50, 0, 0, 0, 0]$ (ROE) = 50 m along +T with zero relative rate.

### Parameters & defaults
| parameter | value | note |
|---|---|---|
| `initial_state_roe` | `[0, -100, 0, 0, 0, 0]` | strict default start, unchanged |
| `default_final_state_roe` | **`[0, 50, 0, 0, 0, 0]`** | changed from the 100 m pass-by default because the requirement fixes the final point at 50 m ahead of the target |
| `coast_start_frac` / `coast_end_frac` | 0.10 / 0.90 | the "first/last 10%" windows, parameterized |
| `final_t_offset_m` | 50.0 | geometry, parameterized |
| `coast_action_tol_mps` / `final_pos_tol_m` | 1e-5 m/s / 1e-3 m | check tolerances, chosen once up front (unit-appropriate; API precedent for m/s) |
| `scenario_koz_*` | defaults (5 m until 80%) | untouched — the prompt does not ask to change the scenario-wide keep-out |

### Assumptions (unattended run)
- "First/last 10% of the trajectory" interpreted as **node time fractions** (node k at $k/(n_{time}-1)$ of the horizon): burnable nodes are those with fraction ≤ 0.10 or ≥ 0.90; every node strictly between is a zero-thrust node. With 75 nodes that is 8 + 8 burnable nodes and 59 coast nodes.
- Scenario label chosen as `coast_mid_trajectory` (user did not specify one).
- "Moves to a point 50 m ahead" implemented as the exact terminal state (position 50 m along +T, zero relative rate), consistent with how this problem's end states work.

### Final run
- **Folder**: `OCP Gen Results/rpod-constraint-integration/scenarios/coast_mid_trajectory/runs/coast_mid_trajectory__params-01a5fe817f/1`
- **Solve status**: `optimal` (1 SCP iteration)
- **Checks** (as printed):
  - `[ok] coast_action_zero`: worst 6.57e-13 m/s at step 22 (limit 0, tol 1e-5) — thrust truly zero in the middle window
  - `[ok] final_point_50m_ahead`: worst 4.43e-07 m at step 74 (limit 0.001) — ends at [0, +50.0000, 0] m
  - `[ok] scenario_keep_out`: worst 6.04 m at step 50 (limit 5, tol 0.001) — keep-out respected through 80%
  - `[ok, info] scenario_keep_out_between_nodes`: worst −1.02 (informational, not counted)
- **Trajectory sanity** (from `trajectory.npz`): burns only at nodes 0, 7 (t-frac 0.000, 0.095) and 73 (t-frac 0.987); pure coast from node 7 to 73; total Δv ≈ 3.9 mm/s; closest approach 6.04 m at t-frac 0.6
```

`constraint_candidate_template_coast_mid_trajectory.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Constraint: the chaser's thrusters may only fire during the first and last 10% of the
trajectory. The action (impulsive delta-v) must therefore be zero at every node strictly
between those two windows - a long coast in the middle. The final point 50 m ahead of the
target is the problem's terminal state (default_final_state_roe in case_params.json), not
a candidate here.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        n = self.n_time
        coast_start_frac = float(p.get("coast_start_frac", 0.10))
        coast_end_frac = float(p.get("coast_end_frac", 0.90))

        # Node k sits at time fraction k / (n - 1) of the trajectory.
        #   thrust allowed: f_k <= coast_start_frac  (first window, nodes 0..first_window_end)
        #                   f_k >= coast_end_frac    (last window,  nodes last_window_start..n-1)
        #   coast (no thrust): the nodes strictly between the two windows.
        first_window_end = int(np.floor(coast_start_frac * (n - 1)))
        last_window_start = int(np.ceil(coast_end_frac * (n - 1)))
        coast_start = first_window_end + 1
        coast_end = last_window_start - 1

        return [
            {
                # Zero thrust at every coast node: ||a[t]|| <= 0. Staying inside a (zero)
                # ball is convex, so this is enforced exactly, with no slack.
                "type": "convex",
                "label": "thrust_off_during_coast",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": coast_start,
                    "end": coast_end,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [cp.norm(self.a[t]) <= 0.0],
            },
        ]

```

`validation_coast_mid_trajectory.py`:

```python
"""Validation for this scenario: one check per requested requirement.

Checks:
  * coast_action_zero     - ||a[k]|| == 0 at every node strictly between the first and
                            last 10% windows (the requested middle coast).
  * final_point_50m_ahead - the final RTN position is [0, final_t_offset_m, 0] within tol
                            (the terminal state the problem must reach).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _coast_window(p, n):
    """(first, last) node index of the no-thrust coast window, inclusive."""
    cs = float(p.get("coast_start_frac", 0.10))
    ce = float(p.get("coast_end_frac", 0.90))
    first_window_end = int(np.floor(cs * (n - 1)))
    last_window_start = int(np.ceil(ce * (n - 1)))
    return first_window_end + 1, last_window_start - 1


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    # 1) No thrust during the middle coast (the requested constraint).
    coast_start, coast_end = _coast_window(p, n)
    tol = float(p.get("coast_action_tol_mps", 1e-5))
    dv = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check(
        "coast_action_zero", dv, limit=0.0, kind="max", tol=tol,
        active=np.arange(coast_start, coast_end + 1), units="m/s",
        detail=(f"||a[k]|| <= {tol:g} m/s at every node strictly between the first and last "
                f"{float(p.get('coast_start_frac', 0.10)):g} of the trajectory "
                f"(nodes {coast_start}..{coast_end})"),
    ))

    # 2) Final point: 50 m ahead of the target (+T), as reached by the terminal state.
    final_t = float(p.get("final_t_offset_m", 50.0))
    fp_tol = float(p.get("final_pos_tol_m", 1e-3))
    err = float(np.linalg.norm(ctx.pos[-1] - np.array([0.0, final_t, 0.0])))
    checks.append(make_check(
        "final_point_50m_ahead",
        passed=bool(err <= fp_tol),
        value=err, limit=fp_tol, worst_index=n - 1, units="m",
        detail=(f"final RTN position within {fp_tol:g} m of [0, {final_t:g}, 0] m "
                f"(got [{ctx.pos[-1, 0]:+.4f}, {ctx.pos[-1, 1]:+.4f}, {ctx.pos[-1, 2]:+.4f}])"),
    ))

    return checks

```

## Run 8

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario solves, passes, and is marked final.

## Summary — `thermal_n2_dock` (mode: create-new)

**Requirement:** at most 0.2 g of nitrogen per orbit, Isp 70 s, chaser 150 kg; dock with the target.

### Constraint math
The 0.2 g/orbit propellant limit was converted to a delta-v limit via Tsiolkovsky (constant mass; propellant is 1.3 ppm of chaser mass):
- `dv_max = ve·ln(m/(m−dm)) = 70·9.80665·ln(150/149.9998) ≈ 9.1529e-4 m/s ≈ 0.9153 mm/s per orbit`
- Enforced as one **convex** constraint per node: `Σᵢ₌ₗₒ₍ₜ₎ᵗ ‖aᵢ‖ ≤ dv_max`, where the window is the trailing one-orbit span `[t(t)−P, t(t)]` (P = target period). Since propellant spent on window ΔV `D` is `m(1−e^(−D/ve))` and equals exactly 0.2 g at `D = dv_max`, the ΔV form implies the mass form.

### Assumptions/decisions (no user to ask)
- **"Per orbit" = any one-orbit time span** (sliding window), the strictest faithful reading — it also covers spans crossing orbit boundaries.
- **Final state `[0,0,0,0,0,0]`** (at the target) instead of the default pass-by, because the requirement says "dock". Start state kept at the strict default `[0,−100,0,0,0,0]` (100 m behind along −T).
- g₀ = 9.80665 m/s²; 150 kg treated as constant mass; check tolerance fixed at 1e-6 m/s before seeing results.
- Scenario-wide keep-out (5 m until 80%) left at defaults — the prompt didn't ask to change it.

### Result — first run passed
- **Solve:** `optimal` (1 SCP iteration, warm start already satisfied the budget)
- **Checks (as printed):**
  - `[ok] per_orbit_nitrogen_budget`: worst 0.000915285 m/s at step 73 (limit 0.000915288, tol 1e-06) — the solver used the full budget in the final orbit
  - `[ok] per_orbit_propellant_worst_window`: 0.199999 g (limit 0.2 g) — informational
  - `[ok] total_propellant`: 0.6798 g over 5 orbits — informational
  - `[ok] scenario_keep_out_between_nodes`: −9.458 (satisfied) — informational
  - `[ok] scenario_keep_out`: worst 14.49 m at step 57 (limit 5 m) — counted
  - `[ok] docks_at_end_not_early`: 0 early-docked nodes — counted
- **Trajectory sanity:** staged retrograde burns (0.909 mm/s at t=0, 0.450 at 1.01 orbit, 0.436 at 3.92 orbit, 0.915 at 4.93 orbit + small corrections; 3.11 mm/s total), range closing 100 → 85 → 63 → 37 → 15 m → 0, docking at the final step with zero relative position and velocity.

### Final run (marked via `--mark-final`, runner confirmed)
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/thermal_n2_dock/runs/thermal_n2_dock__params-bb9b7c1945/1`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thermal_n2_dock-runs-thermal_n2_dock__params-bb9b7c1945-1/dashboard.html`

One cosmetic note: the runner's matplotlib prints `findfont: 'Segoe UI' not found` warnings (font not installed in this environment); figures render fine with a fallback font.
```

`constraint_candidate_template_thermal_n2_dock.py`:

```python
"""Scenario SCP file: thermal nitrogen budget (0.2 g per orbit) + dock with the target.

The 0.2 g-per-orbit propellant limit is converted to a delta-v limit with the Tsiolkovsky
rocket equation (constant mass; dm << m):

    dv_max = ve * ln(m / (m - dm)),   ve = Isp * g0

It is enforced exactly (convex) as: for every node t, the sum of the impulsive delta-v
magnitudes applied over the trailing one-orbit time window [t(t) - P, t(t)] is <= dv_max,
where P is the target orbital period. The horizon is 5 target orbits, so this bounds the
propellant spent in any one-orbit span (including spans that cross orbit boundaries).

Because propellant spent on a window delta-v D is m * (1 - exp(-D / ve)) and this is
increasing and concave in D, D <= dv_max  =>  propellant <= dm exactly at D = dv_max
(m * (1 - exp(-ln(m/(m-dm)))) = dm), so the delta-v form implies the mass form.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        m = float(p.get("chaser_mass_kg", 150.0))
        dm = float(p.get("propellant_per_orbit_g", 0.2)) * 1e-3  # kg
        ve = float(p.get("isp_s", 70.0)) * float(p.get("g0_mps2", 9.80665))
        dv_max = float(ve * np.log(m / (m - dm)))  # m/s of delta-v per one-orbit window
        tvec = np.asarray(self.tvec_sec, dtype=float)
        period = tvec[-1] / float(p.get("n_orbits", 5))
        # first node index inside the trailing one-orbit window [t(t) - P, t(t)]
        lo = np.searchsorted(tvec, tvec - period, side="left")

        def budget(t):
            # sum of impulsive delta-v magnitudes applied at nodes lo[t] .. t (all burns
            # whose times fall in [tvec[t] - P, tvec[t]]); one convex constraint per node.
            return [sum(cp.norm(self.a[i]) for i in range(int(lo[t]), t + 1)) <= dv_max]

        return [{
            "type": "convex",
            "label": "per_orbit_nitrogen_budget",
            "trigger_condition": "always",
            "constraint": budget,
        }]

```

`validation_thermal_n2_dock.py`:

```python
"""Validation for thermal_n2_dock: one check per requested constraint.

Requested constraint: at most 0.2 g of nitrogen per orbit (Isp 70 s, chaser 150 kg).
The constraint enforces, at every node t,
    sum_{i : t(i) >= t(t) - P} ||a[i]||  <=  dv_max = ve * ln(m / (m - dm)),
so the check evaluates the same window sums of impulsive delta-v magnitudes, with a
fixed tolerance of 1e-6 m/s (chosen before seeing results; the convex constraint is
enforced exactly, well within solver precision).
"""
import numpy as np

from validation_tools import make_check, threshold_check

# fixed check tolerance, in m/s, chosen before seeing results
TOL_DV = 1e-6


def _budget_from_params(p):
    m = float(p.get("chaser_mass_kg", 150.0))
    dm_max_g = float(p.get("propellant_per_orbit_g", 0.2))
    ve = float(p.get("isp_s", 70.0)) * float(p.get("g0_mps2", 9.80665))
    dm_max = dm_max_g * 1e-3  # kg
    dv_max = float(ve * np.log(m / (m - dm_max)))  # m/s
    return m, dm_max_g, ve, dv_max


def run_all_validations(ctx):
    p = ctx.params
    m, dm_max_g, ve, dv_max = _budget_from_params(p)
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    period = tvec[-1] / float(p.get("n_orbits", 5))

    dv = np.linalg.norm(ctx.a, axis=1)  # impulsive delta-v magnitude at each node [m/s]
    lo = np.searchsorted(tvec, tvec - period, side="left")
    csum = np.concatenate([[0.0], np.cumsum(dv)])
    window = csum[np.arange(ctx.n_time) + 1] - csum[lo]  # delta-v in trailing 1-orbit window
    k = int(np.argmax(window))
    # propellant mass behind the window delta-v (Tsiolkovsky), in grams
    dm_window_g = m * (1.0 - np.exp(-window / ve)) * 1e3
    total_g = float(m * (1.0 - np.exp(-dv.sum() / ve)) * 1e3)

    checks = [
        threshold_check(
            "per_orbit_nitrogen_budget",
            window,
            dv_max,
            kind="max",
            tol=TOL_DV,
            units="m/s",
            detail=(
                f"sum of impulsive delta-v magnitudes over the trailing one-orbit window "
                f"(any 1-orbit span) must be <= {dv_max * 1e3:.4f} mm/s, the delta-v that "
                f"spends {dm_max_g:g} g of N2 at Isp {p.get('isp_s', 70.0):g} s with a "
                f"{m:g} kg chaser (dv_max = ve*ln(m/(m-dm)))"
            ),
        ),
        make_check(
            "per_orbit_propellant_worst_window",
            bool(dm_window_g[k] <= dm_max_g + TOL_DV * m / ve * 1e3),
            value=float(dm_window_g[k]),
            limit=dm_max_g,
            tol=TOL_DV * m / ve * 1e3,
            worst_index=k,
            units="g",
            detail=(
                f"propellant mass (Tsiolkovsky) behind the worst 1-orbit window; "
                f"informational mirror of per_orbit_nitrogen_budget"
            ),
            informational=True,
        ),
        make_check(
            "total_propellant",
            True,
            value=total_g,
            units="g",
            detail="total N2 spent over the whole 5-orbit trajectory; informational",
            informational=True,
        ),
    ]
    return checks

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


Done. Final summary:

## Scenario: `mid_third_slow_coast` (create-new, from templates)

**Location:** `OCP Gen Results/rpod-constraint-integration/scenarios/mid_third_slow_coast/`

### Constraint math (RTN, target at origin; `rtn = psi[t] @ s[t] = [R, T, N, Ṙ, Ṫ, Ṅ]`)
All three are **convex**, enforced exactly at the nodes, active on the middle-third window (nodes **25..50** of 75, endpoints inclusive — the API's canonical middle-third window; 33.8%–67.6% of the 5-orbit horizon):
1. **`keep_in_20m_mid`**: `‖(R,T,N)(t)‖ ≤ 20 m`
2. **`speed_6mms_mid`**: `‖(Ṙ,Ṫ,Ṅ)(t)‖ ≤ 0.006 m/s`
3. **`no_burn_mid`**: `‖a(t)‖ = 0` — burns are impulsive (act at nodes only), so zero delta-v at every window node makes the middle third a pure coast

### Parameters and defaults (`case_params.json`)
- `keep_in_radius_m = 20.0`, `max_speed_mps = 0.006`, `window_start_frac = 1/3`, `window_end_frac = 2/3` (parameterized; all derived in code from `p`)
- `initial_state_roe = [0, -100, 0, 0, 0, 0]` — strict default, kept
- `default_final_state_roe = [0, 100, 0, 0, 0, 0]` — **kept the default pass-by**, since "then passes by the target" is exactly a pass-by end state (100 m ahead, no docking)
- Runtime scenario-wide keep-out (≥ 5 m until node 59) left untouched; it coexists with the keep-in, forcing the window trajectory into the 5–20 m shell (a small drift-free relative orbit ~10 m out is feasible — which is what the solver found)

### Assumptions (no human to ask)
- "Middle third" = nodes 25..50 per the API's own example; label chosen as `mid_third_slow_coast`
- "Relative speed" = full RTN velocity norm; "within 20 m" = full position norm
- Tolerances fixed before seeing results: range 1 mm, speed 0.1 mm/s, no-burn 1 μm/s delta-v

### Final run: `mid_third_slow_coast__params-a4335d296a/1` — **marked final** (confirmed: `final_run.json`, runner printed "final run of mid_third_slow_coast … (validation PASS, solve max_iter)")
- **Solve status:** `max_iter` (50 iters) — a warning per the skill, not a failure; the checks decide → **validation PASS**
- **All checks as printed:**
  - `[ok] keep_in_20m_mid`: worst 18.0438 m at step 25 (limit 20, tol 0.001)
  - `[ok] speed_6mms_mid`: worst 0.006 m/s at step 37 (limit 0.006, tol 0.0001)
  - `[ok] no_burn_mid`: worst 9.02e-13 m/s at step 43 (limit 0, tol 1e-06)
  - `[ok] keep_in_20m_mid_coast` (informational): worst 18.0438 m
  - `[ok] speed_6mms_mid_coast` (informational): worst 0.00605 m/s — 0.05 mm/s between-node excursion, within the stated 0.1 mm/s tolerance; constraints are judged at the nodes
  - `[info] scenario_keep_out_between_nodes` (informational): worst 0.00149 (limit 0, tol 0.001)
  - `[ok] scenario_keep_out`: worst 5.01356 m at step 40 (limit 5, tol 0.001)
- **Trajectory verified numerically:** approach burns (~10 mm/s) → pure coast around the target during the window (range 5.01–18.04 m, speed ≤ 6.0 mm/s, zero burns, genuinely orbiting — T sweeps −17 → +10 m) → departure burns (~11 mm/s) → ends at T = +100 m, relativ
```

`constraint_candidate_template_mid_third_slow_coast.py`:

```python
"""Scenario SCP file for mid_third_slow_coast: this scenario's constraints only.

Requirement (see README.md / case_params.json):
  During the middle third of the trajectory the chaser
    * stays within keep_in_radius_m (20 m) of the target,
    * keeps its relative speed below max_speed_mps (6 mm/s),
    * does not fire its thrusters (zero impulsive delta-v at every window node),
  and afterwards passes by the target (the scenario ends at the default pass-by state).

All three constraints are convex, so they are enforced exactly at the nodes (no slack):
  * staying inside a ball around the target:  ||(psi[t] @ s[t])[:3]|| <= r
  * a speed bound on the RTN velocity:         ||(psi[t] @ s[t])[3:]|| <= v
  * a linear equality on the action:           ||a[t]|| == 0
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Middle third of the trajectory, in node indices (both endpoints inclusive).
        start = int(round(self.n_time * float(p.get("window_start_frac", 1.0 / 3.0))))
        end = int(round(self.n_time * float(p.get("window_end_frac", 2.0 / 3.0))))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        keep_in_radius_m = float(p.get("keep_in_radius_m", 20.0))
        max_speed_mps = float(p.get("max_speed_mps", 0.006))

        return [
            # Keep-in ball: stay within keep_in_radius_m of the target (RTN position norm).
            {
                "type": "convex",
                "label": f"keep_in_{keep_in_radius_m:g}m_mid",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= keep_in_radius_m,
                ],
            },
            # Relative speed (RTN velocity norm) below max_speed_mps.
            {
                "type": "convex",
                "label": f"speed_{max_speed_mps * 1e3:g}mms_mid",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed_mps,
                ],
            },
            # No thruster firing: zero impulsive delta-v at every node of the window.
            # Burns are impulsive (they act at nodes only), so this makes the window a pure coast.
            {
                "type": "convex",
                "label": "no_burn_mid",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm(self.a[t]) <= 0.0,
                ],
            },
        ]

```

`validation_mid_third_slow_coast.py`:

```python
"""Validation for mid_third_slow_coast: one check per requested constraint, judged at the nodes.

Checks (counted):
  keep_in_20m_mid   range at window nodes <= keep_in_radius_m + tol
  speed_6mms_mid    relative speed at window nodes <= max_speed_mps + tol
  no_burn_mid       impulsive delta-v at window nodes <= 0 + tol (no thruster firing)
Informational (reported, not counted):
  *_coast           the same two metrics on the coast between the window nodes
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _window(p, n_time):
    start = int(round(n_time * float(p.get("window_start_frac", 1.0 / 3.0))))
    end = int(round(n_time * float(p.get("window_end_frac", 2.0 / 3.0))))
    return start, end


def run_all_validations(ctx):
    p = ctx.params
    start, end = _window(p, ctx.n_time)
    window = np.arange(start, end + 1)

    keep_in_radius_m = float(p.get("keep_in_radius_m", 20.0))
    max_speed_mps = float(p.get("max_speed_mps", 0.006))
    range_tol = 1e-3    # m
    speed_tol = 1e-4    # m/s (0.1 mm/s)
    burn_tol = 1e-6     # m/s (1 um/s of delta-v still counts as "no burn")

    range_m = np.linalg.norm(ctx.pos, axis=1)
    speed_mps = np.linalg.norm(ctx.vel, axis=1)
    burn_mps = np.linalg.norm(ctx.a, axis=1)

    checks = [
        threshold_check(
            f"keep_in_{keep_in_radius_m:g}m_mid", range_m, keep_in_radius_m,
            kind="max", tol=range_tol, active=window, units="m",
            detail=f"range at nodes {start}..{end} (middle third)",
        ),
        threshold_check(
            f"speed_{max_speed_mps * 1e3:g}mms_mid", speed_mps, max_speed_mps,
            kind="max", tol=speed_tol, active=window, units="m/s",
            detail=f"relative speed at nodes {start}..{end} (middle third)",
        ),
        threshold_check(
            "no_burn_mid", burn_mps, 0.0,
            kind="max", tol=burn_tol, active=window, units="m/s",
            detail=f"impulsive delta-v at nodes {start}..{end} must be zero",
        ),
    ]

    # Informational: no burns are allowed at the window nodes, so the trajectory inside the
    # window is a pure coast; report the worst between-node values of the same two metrics.
    t0, t1 = float(ctx.tvec_sec[start]), float(ctx.tvec_sec[end])
    coast_mask = (ctx.coast_t >= t0 - 1e-9) & (ctx.coast_t <= t1 + 1e-9)
    if np.any(coast_mask):
        c_range = np.linalg.norm(ctx.coast_pos[coast_mask], axis=1)
        c_speed = np.linalg.norm(ctx.coast_vel[coast_mask], axis=1)
        checks.append(make_check(
            f"keep_in_{keep_in_radius_m:g}m_mid_coast",
            passed=bool(np.all(c_range <= keep_in_radius_m + range_tol)),
            value=float(np.max(c_range)), limit=keep_in_radius_m, tol=range_tol, units="m",
            detail="range on the coast between window nodes (informational)",
            informational=True,
        ))
        checks.append(make_check(
            f"speed_{max_speed_mps * 1e3:g}mms_mid_coast",
            passed=bool(np.all(c_speed <= max_speed_mps + speed_tol)),
            value=float(np.max(c_speed)), limit=max_speed_mps, tol=speed_tol, units="m/s",
            detail="relative speed on the coast between window nodes (informational)",
            informational=True,
        ))
    return checks

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 15

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 17

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 18

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 20

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
