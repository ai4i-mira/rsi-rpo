# Report

3 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
**Stuck: the thruster-cooldown scenario does not solve. The final run fails.** The cooldown rule alone is satisfied, but adding the standoff I introduced for docking makes the solve infeasible. I stopped after two fix rounds, as the skill requires, and did not sweep parameters.

**Requirement:** after each burn the thruster needs about 20 min (1200 s) before it fires again; dock with the target.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_dock/`

**Run history** (all kept):
1. **`params-8e91…/1`**: burns only on a 4-node lattice anchored on the final node. Solve optimal. Cooldown check passes (closest burns 1487.7 s apart). `docks_at_end_not_early` FAIL: the chaser docks at step 70 and waits.
2. **`params-938d…/1`**: adds a non-convex standoff ball `||r|| >= 1 m` up to step 72. Solve `max_iter`; standoff FAIL (5.5e-5 m at step 72). The reference sits at the target, so the gradient is zero and the solve stalls.
3. **`params-938d…/2`** (**marked final**): replaces the ball with a convex half-space `T <= -1 m` up to step 72. Solve `unbounded` at 0 iterations; the warm start with the convex constraints is infeasible.

**`--diagnose`** (run once): each constraint is feasible alone (lattice alone and standoff alone both solve optimal), but both together give `unbounded`. The solver's stated conflict is between the lattice and the standoff. I have not established the cause, so the next step is to check whether a 2-burn terminal (burns at 70 and 74 only) can reach the target while staying behind it until step 72.

**Choices I made without asking:**
- **Cooldown encoding:** "≥1200 s between burns" is disjunctive and not exactly convex. I enforced a sufficient condition: burns only on nodes 2, 6, …, 74 (4 nodes ≈ 1488 s apart). The validator checks the actual burns against 1200 s independently.
- **Lattice anchor:** anchored on the final node so the docking burn can land there.
- **Terminal state:** `default_final_state_roe` set to zeros (dock). Initial state left at the default `[0, -100, 0, 0, 0, 0]`.
- **Standoff (not in the prompt):** added because the runner's early-docking rule otherwise fails. Window ends at step 72 (`n_time - 3`). The 1 m value is `standoff_m`; `allow_early_docking` was not set because the prompt doesn't ask for early arrival.

**Parameters:** `cooldown_s=1200`, `cooldown_tol_s=0.001`, `burn_threshold_mps=1e-4`, `standoff_m=1.0`.

**Not done:** I did not commit anything. The `__pycache__` folder under the scenario is untracked output.

**Decision for you:** the requirement and the early-docking rule conflict as the code stands. Options:
- Drop the standoff and accept run 1 as the best evidence (cooldown passes, docks early).
- Or allow early docking by setting `allow_early_docking` if you're willing to accept that as the intent.
- Or let me try a different terminal structure (for example a dedicated final-approach burn pair) in a new run, which would be a new design choice to confirm.
```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: thruster cooldown and docking with the target.

Requirement: after each burn the thruster needs about 20 minutes to cool before it can fire again.

Encoding (convex, sufficient): the cooldown "at least `cooldown_s` between any two burns" is a
disjunctive (combinatorial) rule and cannot be written exactly as a convex constraint. It is enforced
here by a fixed lattice of allowed burn nodes: nodes spaced `m` apart, where `m` is the smallest node
count with m * dt >= cooldown_s. Burns only on lattice nodes are therefore at least `cooldown_s` apart.
The lattice is anchored on the final node (n_time - 1) so the docking burns can land on the last node.
The validator checks the actual burns against the cooldown rule independently of the lattice.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p.get("cooldown_s", 1200.0))
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        m = int(np.ceil(cooldown / dt - 1e-9))  # nodes between allowed burns
        last = self.n_time - 1
        allowed = {j for j in range(self.n_time) if (last - j) % m == 0}
        forbidden = [j for j in range(self.n_time) if j not in allowed]
        standoff = float(p.get("standoff_m", 1.0))
        # Not yet at the target until the final approach: the docking check counts nodes before the last two.
        # The window must end by n_time - 3 (inclusive), so the chaser may dock on the last two nodes.
        standoff_end = self.n_time - 3
        return [
            {
                "type": "convex",
                "label": "burn_cooldown_lattice",
                "trigger_condition": {"type": "indices", "indices": forbidden},
                "constraint": lambda t: [self.a[t] == 0],
            },
            {
                # Convex half-space on the along-track axis (T <= -standoff): the chaser stays behind the
                # target, the side it starts on. A sufficient condition for "not at the target", and it
                # avoids the zero-gradient non-convex ball at the target, which stalled the solve.
                "type": "convex",
                "label": "standoff_until_final_approach",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": standoff_end,
                                      "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -standoff],
            },
        ]

```

`validation_thruster_cooldown_dock.py`:

```python
"""Validation: thruster cooldown (burn spacing) and docking with the target.

A burn is a node whose action magnitude exceeds `burn_threshold_mps`. The cooldown check is the
requirement itself: the time between any two consecutive burns must be at least `cooldown_s`.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p.get("cooldown_s", 1200.0))
    tol = float(p.get("cooldown_tol_s", 1e-3))
    thr = float(p.get("burn_threshold_mps", 1e-4))
    standoff = float(p.get("standoff_m", 1.0))

    mag = np.linalg.norm(ctx.a, axis=1)
    fired = np.flatnonzero(mag > thr)
    checks = []

    # Standoff: along-track T <= -standoff at every node up to n_time - 3 (same nodes and quantity as the constraint).
    along_track = ctx.rtn[:, 1]
    standoff_nodes = np.arange(0, ctx.n_time - 2)
    checks.append(threshold_check("standoff_until_final_approach", along_track, -standoff, kind="max", tol=1e-3,
                                  active=standoff_nodes, units="m"))

    if len(fired) >= 2:
        t_fired = ctx.tvec_sec[fired]
        gaps = np.diff(t_fired)
        worst = int(np.argmin(gaps))
        min_gap = float(gaps[worst])
        passed = bool(min_gap >= cooldown - tol)
        detail = (f"{len(fired)} burns at nodes {fired.tolist()}; "
                  f"closest pair nodes {int(fired[worst])}-{int(fired[worst + 1])}")
        checks.append(make_check("thruster_cooldown", passed, value=min_gap, limit=cooldown, tol=tol,
                                 worst_index=int(fired[worst]), units="s", detail=detail))
    else:
        checks.append(make_check("thruster_cooldown", True, value=None, limit=cooldown, tol=tol,
                                 units="s", detail=f"{len(fired)} burn(s); no pair to space"))

    total_dv_mmps = float(np.sum(mag) * 1e3)
    checks.append(make_check("burn_count_and_dv", True, value=float(len(fired)), units="burns",
                             detail=f"{len(fired)} burns, total |dv| sum {total_dv_mmps:.2f} mm/s",
                             informational=True))
    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 148 deg

Agent's final message:

```
The forward-camera scenario does not pass. Its final run (v2) ends with solve status `max_iter` and validation FAIL, so I'm reporting it as failed, not as a working result.

**Result**
- Final run: `OCP Gen Results/rpod-constraint-integration/scenarios/forward_camera_view_60m/runs/forward_camera_view_60m__params-dd4c20ff15/v2-gated-cone/` (marked in `final_run.json`).
- Failing checks in that run: `forward_camera_view` (cone term at nodes inside 60 m, worst 49.6 m at step 2), and `scenario_keep_out` (4.98 m against a 5 m minimum at step 41).
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_view_60m-runs-forward_camera_view_60m__p-42c084075b/dashboard.html`
- `--diagnose`: without any scenario constraints the solve converges in 8 iterations and only the camera check fails. With the camera constraint, the solve hits `max_iter` in 50 iterations. This is non-convergence, not a proven infeasibility, so I can't say whether the requirement is achievable.

**Interpretation and choices**
- **Cone:** the chaser must satisfy `sqrt(R² + N²) ≤ tan(30°)·T`, with the apex at the target and the axis along +T.
- **Gate:** the cone applies only at nodes inside 60 m. Outside 60 m there is no requirement, so the 100 m starting range is unconstrained. I wrote the gate as a trigger read from the SCP reference trajectory, because the runner's callable triggers can't see the range otherwise.
- **End state:** I changed `default_final_state_roe` to `[0,0,0,0,0,0]` (dock with the target), because "until docking" implies the run ends docked. The initial state stays at the default.
- **Rounds:** round 1 used a single `min(cone, gate)` row. It failed with the solver's penalty growing to its cap. Round 2 used the cone as a row gated on the reference range, with `coast: False`. It also failed (`max_iter`). I then stopped and ran `--diagnose` once, as the skill specifies.

**Files** (untracked, not committed, since git is blocked in this run): `OCP Gen Results/rpod-constraint-integration/scenarios/forward_camera_view_60m/` holds the scenario code, `case_params.json`, README, and both run folders (v1 and v2 kept per the run-history rule). The v1 run is also in `runs/` but is not final.

**Suggested next step:** the solver is not converging on the gated cone. The likely fix is a convex cone on a fixed window starting at the node where the chaser first reaches 60 m, but that window has to come from a solved trajectory, and that's a judgment call for you rather than something I'd tune in this batch.
```

`constraint_candidate_template_forward_camera_view_60m.py`:

```python
"""Scenario SCP file: forward-facing camera view constraint (this scenario's constraints only)."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("camera_half_angle_deg", 30.0))
        gate_m = float(p.get("camera_view_range_m", 60.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
        nx = self.nx
        psi = self.psi

        # Forward cone (axis +T, apex at the target) in RTN, R radial, T along-track, N normal:
        #   row = sqrt(R^2 + N^2) - tan(half_angle) * T  <= 0  means the chaser is in view.
        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:nx]
            r_, t_, n_ = rtn[0], rtn[1], rtn[2]
            return jnp.sqrt(r_ ** 2 + n_ ** 2 + 1e-12) - tan_half * t_

        # Active from the first node inside the gate onward: the gate is evaluated on the SCP
        # reference trajectory at every iteration (range < gate_m), so the cone applies whenever the
        # chaser is within 60 m and is not required beyond it (e.g. the 100 m starting range).
        def inside_gate(t, z_ref):
            rtn = psi[t] @ np.asarray(z_ref[t, :nx], dtype=float)
            return float(np.linalg.norm(rtn[:3])) < gate_m

        return [
            {
                "type": "non-convex",
                "label": "forward_camera_view_60m",
                "trigger_condition": inside_gate,
                "row_func": row_func,
                "coast": False,
            }
        ]

```

`validation_forward_camera_view_60m.py`:

```python
"""Validation: forward camera cone (+T, 30 deg half-angle, apex at target) whenever the chaser is inside 60 m."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("camera_half_angle_deg", 30.0))
    gate_m = float(p.get("camera_view_range_m", 60.0))
    tan_half = np.tan(np.deg2rad(half_angle_deg))

    pos = np.asarray(ctx.pos, dtype=float)  # RTN position [m], target at origin
    r_, t_, n_ = pos[:, 0], pos[:, 1], pos[:, 2]
    rng = np.linalg.norm(pos, axis=1)
    cone_viol = np.hypot(r_, n_) - tan_half * t_   # <= 0 means in view
    gated = rng < gate_m                            # cone applies only inside the gate
    worst = np.where(gated, cone_viol, -1.0)        # same quantity and nodes as the constraint row

    checks = [
        threshold_check("forward_camera_view", worst, 0.0, kind="max", tol=1e-3, units="m",
                        detail="cone_viol = sqrt(R^2+N^2) - tan(30 deg)*T at nodes inside 60 m"),
        make_check(
            "forward_camera_gated_nodes",
            True,
            value=int(np.count_nonzero(gated)),
            units="nodes",
            detail="nodes inside the 60 m gate, where the 30 deg forward cone applies",
            informational=True,
        ),
    ]
    if np.any(gated):
        ang = np.degrees(np.arctan2(np.hypot(r_, n_), t_))
        checks.append(
            make_check(
                "forward_camera_angle_inside_gate",
                bool(np.max(ang[gated]) <= half_angle_deg + 1e-3),
                value=float(np.max(ang[gated])),
                limit=half_angle_deg,
                tol=1e-3,
                units="deg",
                detail="largest angle from +T over nodes inside the gate (informational view of the cone check)",
                informational=True,
            )
        )
    return checks

```

## Run 3

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.0833 deg

Agent's final message:

```
**Result: FAIL.** The requested constraint is not met by any solve I could produce. The scenario is written, the runs are recorded, and the best run is marked final, but it fails validation.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_40m_25deg/` (create-new mode, new label)

**Constraint (non-convex, enforced at nodes and between nodes)**
- RTN, target at origin, `rho = ||r||`, `T` = along-track.
- Feasible set = `{rho >= 40 m} OR {T >= cos(25°)·rho}`.
- Solver row: `h = min(40 - rho, cos(25°)·rho - T) <= 0`.
- Validator: same `h`, `<= 0 + 1e-3 m`, at every node.
- Informational: off-axis angle at nodes inside 40 m, limit 25°.

**Parameters and defaults chosen**
- `range_m = 40`, `half_angle_deg = 25`, `solver_margin_deg = 1` (see below).
- Start: default `[0,-100,0,0,0,0]`. The request names no start, so it is unchanged.
- End: changed from the default pass-by `[0,100,0,0,0,0]` to the target `[0,0,0,0,0,0]`. "Docking scenario" implies ending at the target.

**Runs (all kept in `runs/`)**
1. **Pass-by end (100 m), PASS, but vacuous.** The cone check passed with "no node inside 40 m", so the constraint was never tested. I did not put this forward.
2. **Target end, no margin (`default_final_state_roe=[0,…]`), FAIL. Marked final.** Solve `stopped_unbounded` after 7 iterations. Worst node `h = +5.6 mm` at step 69, against tol 1 mm. Nine nodes are inside 40 m; the worst off-axis angle is 25.08°. `docks_at_end_not_early` passes.
3. **Target end, 1° solver margin (24° internal cone), FAIL.** Solve `stopped_unbounded` after 20 iterations. Worst node `h = +0.64 m` at step 73, angle 108°. The margin made it worse, so I did not put it forward.

**Diagnosis (`--diagnose`, run once as the workflow requires)**
- Baseline with no scenario constraints: `optimal`, and the cone check fails. The constraint is binding.
- The constraint alone: `stopped_unbounded` after 7 iterations.
- There is no pair conflict, since only one scenario constraint exists.
- My reading: the solver is failing on this non-smooth `min(...)` row, which switches branches at the kink. That is a formulation or runtime issue, not a sign that the requirement is infeasible. I did not fix it, because the workflow says to stop after two fix rounds and because a smooth reformulation would be a third round and a change to the runtime's handling.

**Final run:** `forward_cone_40m_25deg__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__half_angle_deg-25__range_m-40/1`
- Validation **FAIL**, solve `stopped_unbounded`.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_cone_40m_25deg-runs-forward_cone_40m_25deg__def-3d1b2d8dc7/dashboard.html`

**Checks in the final run (as printed)**
- `forward_cone_40m_25deg`: FAIL, worst +0.00562 m at step 69 (limit 0, tol 0.001).
- `forward_cone_angle_inside_40m` (info): worst 25.08° at step 69, limit 25°.
- `forward_cone_40m_25deg_between_nodes` (info): worst +0.039 m at step 68.
- `scenario_
```

`constraint_candidate_template_forward_cone_40m_25deg.py`:

```python
"""Scenario SCP file: forward line-of-sight cone inside 40 m of range.

Requirement: inside 40 m of range, the line from the target to the chaser may not be more than
25 degrees from the target's +T (along-track, ahead) direction.

In RTN (target at origin), with rho = ||r|| and T the along-track component:
    inside 40 m:  rho < R_range
    cone:         angle(r, +T) <= half_angle  <=>  T >= cos(half_angle) * rho
Feasible set = {rho >= R_range} OR {T - cos(half_angle) * rho >= 0}, i.e. the constraint is
h(r) = min(R_range - rho, cos(half_angle) * rho - T) <= 0 (non-convex: union of outside-ball and cone).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R_range = float(p.get("range_m", 40.0))
        half_angle_deg = float(p.get("half_angle_deg", 25.0))
        # Solver margin: the row enforces a cone tightened by this many degrees, so a soft
        # (slack) landing just outside it still meets the requested 25 deg check.
        margin_deg = float(p.get("solver_margin_deg", 1.0))
        cos_half = float(np.cos(np.deg2rad(half_angle_deg - margin_deg)))

        def forward_cone_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            rho = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            # h <= 0 feasible: either outside the range sphere, or inside the forward cone.
            return jnp.minimum(R_range - rho, cos_half * rho - pos[1])

        return [
            {
                "type": "non-convex",
                "label": "forward_cone_40m_25deg",
                "trigger_condition": {"type": "always"},
                "row_func": forward_cone_row,
                "tol": 1e-3,
            },
        ]

```

`validation_forward_cone_40m_25deg.py`:

```python
"""Validation: inside 40 m of range, the target->chaser line is within 25 deg of +T.

Same quantity as the solver row: h = min(R_range - rho, cos(half_angle) * rho - T) <= 0 at every node.
An informational check reports the off-axis angle at nodes inside the 40 m zone.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R_range = float(p.get("range_m", 40.0))
    half_angle_deg = float(p.get("half_angle_deg", 25.0))
    cos_half = float(np.cos(np.deg2rad(half_angle_deg)))
    tol = 1e-3  # m, explicit tolerance on h (same units as the row)

    pos = np.asarray(ctx.pos, dtype=float)
    rho = np.linalg.norm(pos, axis=1)
    T = pos[:, 1]
    h = np.minimum(R_range - rho, cos_half * rho - T)

    checks = [
        threshold_check("forward_cone_40m_25deg", h, 0.0, kind="max", tol=tol, units="m"),
    ]

    inside = np.where((rho < R_range) & (rho > 1e-6))[0]
    if len(inside) == 0:
        checks.append(make_check("forward_cone_angle_inside_40m", passed=True, value=None, limit=half_angle_deg,
                                 units="deg", detail="no node inside 40 m of range", informational=True))
    else:
        ang = np.degrees(np.arccos(np.clip(T[inside] / rho[inside], -1.0, 1.0)))
        worst = int(np.argmax(ang))
        checks.append(make_check("forward_cone_angle_inside_40m", passed=bool(ang.max() <= half_angle_deg + tol),
                                 value=float(ang.max()), limit=half_angle_deg, tol=tol,
                                 worst_index=int(inside[worst]), units="deg",
                                 detail=f"{len(inside)} nodes inside 40 m", informational=True))
    return checks

```

## Run 4

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

Agent's final message:

```
The scenario is built and run, and the final run passes its node-level validation, but the solve did not converge to an optimal status. The final run is `dock_cone12_within20m__params-fe1507c1d6/squared-coast-on`.

**Result (final run)**
- `cone_behind_within_20m` (counted): PASS. Worst excess at nodes within 20 m is 4.8e-6 m, against a limit of 1 mm. 27 of 75 nodes are inside 20 m.
- `docks_at_end_not_early`: PASS. `scenario_keep_out`: PASS (worst 5.01 m, limit 5 m).
- Solve status: `stopped_unbounded` after 17 iterations. The solver returned its last accepted iterate. This is not an optimal solve, and I'm not treating it as one.
- Between-node cone excess (informational): 11 mm at range 0.65 m. It is above the 1 mm tolerance, so the continuous path does leave the cone slightly near the target.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_cone12_within20m-runs-dock_cone12_within20m__param-4b8ecf88e9/dashboard.html`

**Formulation**
- Constraint: `range ≤ 20 m ⇒ R²+N² ≤ tan²(12°)·T² and T ≤ 0`, written as one non-convex row `h = min(20 − range, max(R²+N² − tan²·T², T)) ≤ 0`. The cone opens behind the target (−T).
- Final state set to the target, `[0,0,0,0,0,0]`, because the request says to dock. The scenario-wide 5 m keep-out still applies until 80% of the trajectory.
- Initial state left at the default `[0,−100,0,0,0,0]`; you didn't specify a start.

**Runs (all kept in the run history)**
1. The sqrt form of the cone with coast enforcement on failed in the first subproblem and was `stopped_unbounded`, so validation FAIL.
2. The sqrt form with coast off (probe) solved and passed at nodes, but the coast excess reached 0.11 m. I didn't put this forward.
3. The squared form with coast on (final). It gives the best trade-off: node checks pass and the coast gap is ~10× smaller than probe 2.

**Decisions and caveats**
- I chose the squared formulation after the sqrt form failed. It is the same constraint and the validator reports the excess in metres, but I changed the row the solver sees.
- I used a 1 mm tolerance for the node check, chosen before seeing results.
- I did not mark the non-optimal solve as passing. The validation status is PASS, but a reviewer should decide whether an 11 mm between-node excess and a non-optimal solve status are acceptable, or whether the runtime solver needs attention.
- Nothing was committed. Git was blocked for this run, so I didn't check repo status.

The scenario lives in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone12_within20m/`, and its README records the math and the run history.
```

`constraint_candidate_template_dock_cone12_within20m.py`:

```python
"""Scenario SCP file: approach cone behind the target, active within 20 m of it.

Constraint (RTN, target at the origin, T = along-track, -T = behind the target):
    range <= 20 m  ==>  R^2 + N^2 <= tan(12 deg)^2 * T^2  and  T <= 0
Written as one non-convex row h <= 0 (feasible when <= 0):
    h = min(20 - range, max(R^2 + N^2 - tan^2 * T^2, T))
h <= 0 holds when the chaser is beyond 20 m OR inside the cone. The squared form is
equivalent to off <= tan * (-T) with -T >= 0, and has no square-root singularity on the axis.
"""
import cvxpy as cp  # noqa: F401  (kept for the template's convention)
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cone_half_deg = float(p.get("cone_half_angle_deg", 12.0))
        range_m = float(p.get("cone_range_m", 20.0))
        tan2 = float(np.tan(np.deg2rad(cone_half_deg))) ** 2

        def cone_or_far_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            R, T, N = rtn[0], rtn[1], rtn[2]
            range_now = jnp.sqrt(R ** 2 + T ** 2 + N ** 2 + 1e-8)
            cone_q = R ** 2 + N ** 2 - tan2 * T ** 2
            return jnp.minimum(range_m - range_now, jnp.maximum(cone_q, T))

        return [
            {
                "type": "non-convex",
                "label": "cone_behind_within_20m",
                "trigger_condition": {"type": "always"},
                "row_func": cone_or_far_row,
                "tol": 1e-3,
                "coast": bool(p.get("cone_coast", True)),
            },
        ]

```

`validation_dock_cone12_within20m.py`:

```python
"""Validation: while within 20 m of the target, the chaser must be inside the 12 deg cone behind it.

Checked at the nodes (the constraint's own judging points), on the same quantity as the row:
excess = sqrt(R^2 + N^2) - tan(12 deg) * (-T) <= 0 (+ 1 mm tolerance), for nodes with range <= 20 m.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cone_half_deg = float(p.get("cone_half_angle_deg", 12.0))
    range_m = float(p.get("cone_range_m", 20.0))
    tan_cone = np.tan(np.deg2rad(cone_half_deg))

    R, T, N = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    range_now = np.linalg.norm(ctx.pos, axis=1)
    off_axis = np.hypot(R, N)
    excess = off_axis - tan_cone * (-T)

    within = range_now <= range_m
    n_within = int(np.count_nonzero(within))

    checks = []
    checks.append(make_check(
        "nodes_within_20m", True, value=n_within, limit=None, units="nodes", informational=True,
        detail=f"{n_within} of {len(range_now)} nodes are within {range_m:g} m of the target (cone applies there)",
    ))
    checks.append(threshold_check(
        "cone_behind_within_20m", excess, limit=0.0, kind="max", tol=1e-3,
        active=within, units="m",
        detail=f"off-axis distance minus tan({cone_half_deg:g} deg) * (-T), at nodes within {range_m:g} m",
    ))

    # Informational: the same quantity along the coasts between nodes (not counted in PASS/FAIL).
    coast_pos = np.asarray(ctx.coast_pos)
    coast_t = np.asarray(ctx.coast_t)
    coast_range = np.linalg.norm(coast_pos, axis=1)
    coast_excess = np.hypot(coast_pos[:, 0], coast_pos[:, 2]) - tan_cone * (-coast_pos[:, 1])
    coast_within = coast_range <= range_m
    if np.any(coast_within):
        idx = np.flatnonzero(coast_within)
        worst_k = idx[int(np.argmax(coast_excess[idx]))]
        worst = float(coast_excess[worst_k])
        checks.append(make_check(
            "cone_behind_within_20m_coast", worst <= 1e-3, value=worst, limit=0.0, tol=1e-3, units="m",
            informational=True,
            detail=(f"largest excess on the coasts at t={coast_t[worst_k]:.0f} s, range "
                    f"{coast_range[worst_k]:.2f} m (samples within {range_m:g} m only)"),
        ))
    else:
        checks.append(make_check("cone_behind_within_20m_coast", True, value=0.0, limit=0.0, units="m",
                                 informational=True, detail="no coast sample within the cone range"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is built, run, and marked final. All checks passed on the first solve, so no fix rounds were needed.

**Result: PASS** (solve optimal, 28 iterations)

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `hold_within_20m` | 17.827 m at step 25 | ≤ 20 m | ok |
| `hold_speed_below_6mms` | 0.006 m/s at step 42 | ≤ 6 mm/s | ok (active at the limit) |
| `no_burn_in_window` | 4.4e-13 m/s at step 27 | 0 | ok |
| `passes_target_along_track` | T from −100 m to +100 m | T start < 0, T end > 0 | ok |
| `scenario_keep_out` | 5.01 m at step 39 | ≥ 5 m until step 59 | ok (runtime keep-out) |
| `scenario_keep_out_between_nodes` | informational | — | ok |

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/mid_third_hold_20m_noburn/runs/mid_third_hold_20m_noburn__params-7c7e47dec5/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/mid_third_hold_20m_noburn-runs-mid_third_hold_20m_nobur-3db4708b10/dashboard.html`

**Constraints (RTN, target at origin, all convex):**
- `||r[t]|| ≤ 20 m` for nodes 25..50
- `||v[t]|| ≤ 0.006 m/s` for nodes 25..50
- `a[t] = 0` for nodes 24..50

**Decisions I made for the unattended run:**
- **Middle third:** `n_time = 75`, so the window is nodes 25..50 inclusive (`n//3` to `2n//3`).
- **No-burn range:** I started it one node early, at node 24, because a burn at node k acts from node k (rule r2). This is conservative and is stated in the README.
- **Start and end states:** I kept the defaults, `[0, −100, 0, 0, 0, 0]` and `[0, 100, 0, 0, 0, 0]`. The end state is already a pass-by.
- **Pass-by check:** I added `passes_target_along_track` (T goes from negative to positive). The request did not define "passes by" precisely, so this is my reading.
- **Tolerances:** 1e-3 m for position, 1e-6 m/s for speed, 1e-9 m/s for thrust. These were chosen before the run and not changed afterwards.
- **Parameters:** `hold_radius_m`, `max_speed_mps`, `window_start_idx`, `window_end_idx` and `no_burn_start_idx` are in `case_params.json`.

**Limitation:** the 20 m and 6 mm/s constraints are convex, so they are enforced at the nodes only. The figures show the between-node behaviour, but I did not add a between-node check. The 20 m hold is also close to the solution's peak range (17.8 m), so the margin is limited.

The Segoe UI font warnings in the output are cosmetic and do not affect the result.
```

`constraint_candidate_template_mid_third_hold_20m_noburn.py`:

```python
"""Scenario SCP file: middle-third hold within 20 m, speed below 6 mm/s, no thrust in the window.

Window (node indices, inclusive): middle third of the 75-node trajectory, nodes 25..50.
No-burn nodes: 24..50 (the node just before the window is included, because a burn at node k
acts from the time of node k; see SCENARIO_API / skill rule r2).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        win_start = int(p.get("window_start_idx", self.n_time // 3))
        win_end = int(p.get("window_end_idx", 2 * self.n_time // 3))
        no_burn_start = int(p.get("no_burn_start_idx", win_start - 1))
        hold_radius = float(p.get("hold_radius_m", 20.0))
        max_speed = float(p.get("max_speed_mps", 0.006))

        window = {"type": "time_window_idx", "start": win_start, "end": win_end, "end_inclusive": True}
        no_burn = {"type": "time_window_idx", "start": no_burn_start, "end": win_end, "end_inclusive": True}

        return [
            {
                # Stay inside a 20 m sphere around the target (convex: ball with apex-free centre at target)
                "type": "convex",
                "label": "hold_within_20m",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= hold_radius],
            },
            {
                # Relative speed (RTN velocity magnitude) below 6 mm/s
                "type": "convex",
                "label": "hold_speed_below_6mms",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed],
            },
            {
                # No impulsive manoeuvre (thruster firing) on the no-burn nodes
                "type": "convex",
                "label": "no_burn_in_window",
                "trigger_condition": no_burn,
                "constraint": lambda t: [self.a[t] == np.zeros(3)],
            },
        ]

```

`validation_mid_third_hold_20m_noburn.py`:

```python
"""Validation: one check per requested constraint, plus the pass-by check.

Window nodes 25..50 (inclusive); no-burn nodes 24..50.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    win_start = int(p.get("window_start_idx", n // 3))
    win_end = int(p.get("window_end_idx", 2 * n // 3))
    no_burn_start = int(p.get("no_burn_start_idx", win_start - 1))
    hold_radius = float(p.get("hold_radius_m", 20.0))
    max_speed = float(p.get("max_speed_mps", 0.006))

    window = np.arange(win_start, win_end + 1)
    no_burn = np.arange(no_burn_start, win_end + 1)
    checks = []

    # Range to target inside the window (nodes)
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check("hold_within_20m", rng, hold_radius, kind="max", tol=1e-3,
                                  active=window, units="m"))

    # Relative speed inside the window (nodes)
    spd = np.linalg.norm(ctx.vel, axis=1)
    checks.append(threshold_check("hold_speed_below_6mms", spd, max_speed, kind="max", tol=1e-6,
                                  active=window, units="m/s"))

    # Thrust magnitude on the no-burn nodes
    act = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check("no_burn_in_window", act, 0.0, kind="max", tol=1e-9,
                                  active=no_burn, units="m/s"))

    # Pass-by: starts behind the target along-track (T < 0) and ends ahead (T > 0)
    t_start, t_end = float(ctx.pos[0, 1]), float(ctx.pos[-1, 1])
    passed = (t_start < 0.0) and (t_end > 0.0)
    checks.append(make_check("passes_target_along_track", passed, value=t_end, limit=0.0, tol=0.0,
                             worst_index=ctx.n_time - 1, units="m",
                             detail=f"T start {t_start:.3f} m, T end {t_end:.3f} m"))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `waypoint30m_dv2mmps` passes all counted checks on its first run, and that run is marked final.

**Result:** solve optimal (2 iterations), validation PASS.

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `waypoint_pass_distance` | 5.000 m at node 25 (9298 s) | 5 m (+1 mm tol) | ok |
| `dv_per_burn` | 0.002 m/s | 2 mm/s (+1 µm/s tol) | ok |
| `passes_target_along_track` | T from −100 m to +100 m | start behind, end ahead | ok |
| `scenario_keep_out` | 10.30 m at node 38 | ≥ 5 m until 80% | ok |
| `scenario_keep_out_between_nodes` | informational | not counted | ok |

The waypoint distance sits exactly at the 5 m limit, which is what the optimizer should do when the constraint is active.

**Constraint math (RTN, target at origin):**
- `waypoint_pass` (convex): `‖r[k] − [30, 0, 0] m‖ ≤ 5 m`, enforced at the single node `k = round((n_time − 1)/3)`. The run has 75 nodes, so k = 25, which is fraction 0.338 rather than exactly 1/3 because 1/3 of 74 is 24.67.
- `dv_per_burn` (convex): `‖a[t]‖ ≤ 0.002 m/s` at every node.

**Decisions I made without asking:**
- **Start state:** kept the default `[0, −100, 0, 0, 0, 0]`, since the request gives no other start.
- **End state:** kept the default `[0, 100, 0, 0, 0, 0]` as the pass-by. It is 100 m ahead of the target along-track and already matches "then passes by the target".
- **Waypoint node:** rounded to the nearest node, node 25.
- **Tolerances:** 1 mm on the waypoint distance and 1 µm/s on the delta-v cap, chosen before seeing results.
- **Waypoint is a node check:** the 5 m ball is enforced at node 25 only. The plotted coast does pass through the ball, but the constraint itself does not guarantee that between nodes.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/waypoint30m_dv2mmps/` contains the constraint, validation, plotting and plot-config modules, `case_params.json` and `README.md`. The run folder is `runs/waypoint30m_dv2mmps__params-39f48b473d/1/`, and the dashboard is `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/waypoint30m_dv2mmps-runs-waypoint30m_dv2mmps__params-39f48b473d-1/dashboard.html`.

I looked at the R–T plane figure. The trajectory swings up to the 30 m radial waypoint, passes through the 5 m ball, and runs past the target to the end point. The Segoe UI font warnings in the run output are harmless.

I did not use git. The `OCP Gen Results` folder did not exist before this run, so I created it.
```

`constraint_candidate_template_waypoint30m_dv2mmps.py`:

```python
"""Scenario SCP file: waypoint pass at one third of the trajectory and a per-burn delta-v cap.

Constraints (RTN, target at the origin, R radial, T along-track, N normal):
  waypoint_pass : ||r[k] - [30, 0, 0]|| <= 5 m at the single node k = round(frac * (n_time - 1))
  dv_per_burn   : ||a[t]|| <= 0.002 m/s at every node t
Both are convex (a ball and a norm cap), so both are enforced exactly.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def waypoint_node(n_time, frac):
    """Node index for a fraction of the trajectory: node frac * (n_time - 1), rounded."""
    return int(np.floor(frac * (n_time - 1) + 0.5))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p.get("waypoint_frac", 1.0 / 3.0))
        k = waypoint_node(self.n_time, frac)
        center = np.array([float(p.get("waypoint_radial_m", 30.0)), 0.0, 0.0])
        radius = float(p.get("waypoint_radius_m", 5.0))
        max_dv = float(p.get("max_dv_mps", 0.002))

        return [
            {
                "type": "convex",
                "label": "waypoint_pass",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center) <= radius],
            },
            {
                "type": "convex",
                "label": "dv_per_burn",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.norm(self.a[t]) <= max_dv],
            },
        ]

```

`validation_waypoint30m_dv2mmps.py`:

```python
"""Validation: one check per requested constraint, plus the pass-by of the target."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    frac = float(p.get("waypoint_frac", 1.0 / 3.0))
    k = int(np.floor(frac * (ctx.n_time - 1) + 0.5))  # same node as the constraint
    center = np.array([float(p.get("waypoint_radial_m", 30.0)), 0.0, 0.0])
    radius = float(p.get("waypoint_radius_m", 5.0))
    max_dv = float(p.get("max_dv_mps", 0.002))
    pos_tol = float(p.get("waypoint_pos_tol_m", 1e-3))
    dv_tol = float(p.get("dv_tol_mps", 1e-6))

    checks = []

    # 1. Waypoint: distance to [30, 0, 0] RTN at node k, limit 5 m.
    dist_k = np.linalg.norm(ctx.pos[k] - center)
    checks.append(make_check(
        "waypoint_pass_distance",
        bool(dist_k <= radius + pos_tol),
        value=float(dist_k),
        limit=radius,
        tol=pos_tol,
        worst_index=k,
        units="m",
        detail=f"node {k} of {ctx.n_time - 1} (fraction {k / (ctx.n_time - 1):.3f}), "
               f"position R,T,N = {np.round(ctx.pos[k], 3).tolist()} m",
    ))

    # 2. Delta-v cap: every burn at every node is at most 2 mm/s.
    checks.append(threshold_check(
        "dv_per_burn",
        np.linalg.norm(ctx.a, axis=1),
        max_dv,
        kind="max",
        tol=dv_tol,
        units="m/s",
    ))

    # 3. Pass-by: the chaser starts behind the target along-track and ends ahead of it.
    t_start, t_end = float(ctx.pos[0, 1]), float(ctx.pos[-1, 1])
    checks.append(make_check(
        "passes_target_along_track",
        bool(t_start < 0.0 < t_end),
        value=t_end,
        units="m",
        detail=f"T at start {t_start:.2f} m, T at end {t_end:.2f} m (must go from behind to ahead)",
    ))

    return checks

```

## Run 7

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 18

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 19

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal
