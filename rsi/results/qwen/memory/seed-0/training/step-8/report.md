# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 2.81 mm/s

Agent's final message:

```


Done — per the skill I stop here after two fix rounds + one `--diagnose`, and report. The scenario **fails**, and the root cause is a numerical solver wall, not an infeasible requirement.

## Final report: `docking_6m_6cm_per_min`

**`final run of docking_6m_6cm_per_min: docking_6m_6cm_per_min__params-d33730f251/2 (validation FAIL, solve stopped_unbounded)`**

### Requirement & assumptions (stated defaults, unattended run)
- "6 cm/min" = 0.06 m / 60 s = **0.001 m/s = 1 mm/s** (exact); "within 6 m" = range `||RTN position|| < 6 m`.
- Start: default `[0, −100, 0, 0, 0, 0]` (100 m behind, −T, zero relative velocity). End: **`[0, 0, 0, 0, 0, 0]`** — the task is to dock, so the terminal state is the target (skill: docking implies final state at target).
- Speed = ROE relative speed in RTN (`||RTN velocity||`); requirement is axis-symmetric, no axis mapping.
- Scenario-wide keep-out (5 m until 80%) left at defaults — the prompt doesn't ask to change it.

### Constraint math (non-convex, event-based, enforced at nodes + 49 coast samples/interval)
`r < 6 m ⟹ v ≤ 0.99 mm/s`, encoded as `h = min((R−r)/R, (v−v_enf)/V_ref) ≤ 0` with `v_enf = 1 mm/s − 1e-5 m/s` (soft-enforcement margin; the check stays at 1 mm/s). For any `V_ref > 0`, `h ≤ 0 ⟺ r ≥ R or v ≤ v_enf` — **exactly the requested rule**. `V_ref = 0.5 m/s` is a conditioning scale (chosen before results, documented): with the speed branch normalized by the 1 mm/s limit, the `min` subgradient was position-only everywhere and run 1 stalled (`max_w`, 29 iters, slack 3.24→1.75, penalty caps). Run 2 also fixed a real validator bug: my informational coast check passed a coast-*sample* index as `worst_index`, crashing the runner's summary printer.

### Final run checks (all, as printed)
| Check | Counted | Result |
|---|---|---|
| `docking_speed_within_6m` | yes | **FAIL** — worst 0.00380875 m/s at step 70 (26035 s), limit 0.001, tol 1e-5; active at 7 nodes |
| `docks_at_target` | yes | ok — 2.96e-06 m at step 74 (≤ 1 cm) |
| `docks_at_end_not_early` (auto) | yes | ok — 0 nodes |
| `scenario_keep_out` (auto) | yes | ok — min 31.95 m at step 59 (≥ 5 m) |
| `scenario_keep_out_between_nodes` (auto) | info | ok — −27.02 at step 58 |
| `slow_approach_speed_within_6m_between_nodes` (auto) | info | worst 0.00716 at step 69 |
| `docking_speed_within_6m_coast` | info | worst 4.57 mm/s on coast 69→70 |

- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/docking_6m_6cm_per_min/runs/docking_6m_6cm_per_min__params-d33730f251/2`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_6m_6cm_per_min-runs-docking_6m_6cm_per_min__params-d33730f251-2/dashboard.html`
- History kept: runs `…1f62c7dd78/1` (max_w, 202.7 mm/s), `…d33730f251/1` and `/2` (stopped_unbounded, 3.81 mm/s).

### Diagnosis (`--diagnose` once → `diagnose.json`)
- **Baseline without the constraint: `optimal` (8 iters)**; adding the slow-approach constraint reproduces `stopped_unbounded` at iteration 2, deter
```

`constraint_candidate_template_docking_6m_6cm_per_min.py`:

```python
"""Scenario SCP file: docking with a slow final approach.

Requirement: dock with the target; whenever the chaser is within 6 m of the target its
relative speed must stay under 6 cm/min (= 1 mm/s).

The requested rule is the conditional "within proximity_radius_m of the target => relative
speed <= docking_speed_limit_m_s".  The feasible set {r >= R} U {v <= v} is the union of a
keep-out sphere and a speed ball: convex neither as a whole, so it is written as a
non-convex row_func, enforced softly by the runtime at every node and along the coasts
between nodes (trigger: always).

row_func (dimensionless, <= 0 = satisfied, exactly equivalent to the requested rule):
    r     = ||RTN position||                       [m]
    v     = ||RTN velocity||                       [m/s]
    v_enf = docking_speed_limit_m_s - docking_speed_margin_m_s
    V_ref = speed_norm_ref_m_s                     [m/s, conditioning scale only]
    h     = min( (R - r) / R, (v - v_enf) / V_ref )
    h <= 0  <=>  (r >= R)  or  (v <= v_enf)   for ANY V_ref > 0

The margin (1e-5 m/s = 0.01 mm/s, 1% of the limit) is kept because non-convex constraints
are enforced softly with slack; the validation check stays at the requested 1 mm/s.

Why V_ref (and not v_enf) normalizes the speed branch: the subgradient of min() points
along whichever branch is smaller. Normalizing by v_enf = 1e-3 m/s makes the speed branch
100-200x larger than the range branch for any realistic approach speed (cm/s .. 0.2 m/s),
so the subgradient is the position-only branch everywhere and the linearized subproblem is
never told to decelerate — run 1 stalled exactly this way (slack crept 3.24 -> 1.75 over 29
iterations until the runtime's penalty caps terminated the solve, max_w). With
V_ref = 0.5 m/s (>= the fastest speed the chaser is expected to have inside the 6 m sphere)
the speed branch is the smaller one throughout the operating region, so the subproblem gets
a genuine deceleration gradient; the range branch still gives the "stay out until the slow
crawl is established" push near the sphere boundary. V_ref does not change the feasible set.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R = float(p.get("proximity_radius_m", 6.0))
        v_limit = float(p.get("docking_speed_limit_m_s", 0.001))
        margin = float(p.get("docking_speed_margin_m_s", 1e-5))
        v_enf = v_limit - margin
        V_ref = float(p.get("speed_norm_ref_m_s", 0.5))

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            dist = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)    # m
            speed = jnp.sqrt(jnp.sum(rtn[3:] ** 2) + 1e-8)   # m/s
            inside = (R - dist) / R          # > 0 inside the 6 m sphere
            fast = (speed - v_enf) / V_ref   # > 0 above the enforced speed limit (conditioned)
            return jnp.minimum(inside, fast)

        return [{
            "type": "non-convex",
            "label": "slow_approach_speed_within_6m",
            "trigger_condition": "always",
            "row_func": row_func,
        }]

```

`validation_docking_6m_6cm_per_min.py`:

```python
"""Validation for docking_6m_6cm_per_min: one check per requested constraint.

Requirement: dock with the target; whenever the chaser is within 6 m of the target its
relative speed stays under 6 cm/min (= 1 mm/s).

Checks (same quantities, same frame and same steps as the constraint):
  - docking_speed_within_6m   (counted): node relative speed <= 1 mm/s + tol at every node
                                       with range < 6 m.
  - docks_at_target           (counted): range at the final node <= 1 cm (the terminal
                                       state is the target itself).
  - docking_speed_within_6m_coast (informational): same speed metric on the 50-per-interval
                                       coast samples inside 6 m (coast behaviour is reported,
                                       not counted; pass/fail is judged at the nodes). Its
                                       worst_index is the coast interval (node k -> k+1) holding
                                       the worst sample, so it is a valid node index.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R = float(p.get("proximity_radius_m", 6.0))
    v_limit = float(p.get("docking_speed_limit_m_s", 0.001))
    tol_v = float(p.get("speed_check_tol_m_s", 1e-5))
    tol_dock = float(p.get("dock_check_tol_m", 0.01))

    rng = np.linalg.norm(ctx.pos, axis=1)     # m
    speed = np.linalg.norm(ctx.vel, axis=1)   # m/s
    checks = []

    # 1) Relative speed under the limit while within R of the target (at the nodes).
    inside = rng < R
    checks.append(threshold_check(
        "docking_speed_within_6m", speed, v_limit, kind="max", tol=tol_v, active=inside,
        units="m/s",
        detail=(f"relative speed at nodes within {R:g} m of the target must stay under "
                f"{v_limit * 1e3:g} mm/s (= {v_limit * 60 * 100:g} cm/min); "
                f"active at {int(inside.sum())} node(s)"),
    ))

    # 2) Docking: the chaser ends at the target (terminal state [0,0,0,0,0,0]).
    checks.append(make_check(
        "docks_at_target", rng[-1] <= tol_dock, value=float(rng[-1]), limit=tol_dock, tol=0.0,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"terminal state is the target; range at the final node must be within {tol_dock * 100:g} cm",
    ))

    # 3) Informational: same speed metric on the coast samples inside R.
    crng = np.linalg.norm(ctx.coast_pos, axis=1)
    cspeed = np.linalg.norm(ctx.coast_vel, axis=1)
    cinside = crng < R
    if cinside.any():
        idx = np.flatnonzero(cinside)
        worst = int(idx[int(np.argmax(cspeed[idx]))])
        per = max((ctx.coast_t.shape[0] - 1) // (ctx.n_time - 1), 1)  # samples per interval
        worst_interval = int(worst // per)  # coast from node k to k+1 (a valid node index)
        checks.append(make_check(
            "docking_speed_within_6m_coast", float(cspeed[worst]) <= v_limit + tol_v,
            value=float(cspeed[worst]), limit=v_limit, tol=tol_v, worst_index=worst_interval, units="m/s",
            detail=("informational, not counted in PASS/FAIL: relative speed on the 50-per-interval "
                    f"coast samples within {R:g} m of the target; worst_index is the coast interval "
                    f"(node {worst_interval} -> {worst_interval + 1}) holding the worst sample"),
            informational=True,
        ))

    return checks

```

## Run 2

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.0743 m

Agent's final message:

```


# Report: `dock_behind_corridor` — dock from behind, 8 m / 0.4 m corridor

**Final line (quoted from the runner):**
`final run of dock_behind_corridor: dock_behind_corridor__params-118c4b70c9/1 (validation FAIL, solve stopped_unbounded)`

## Requirement & constraint math
RTN at the target, `r(t) = psi[t] @ s[t] = [R, T, N, …]`, `range = |r|`. Axis mapping (per skill r2): R = radial, T = along-track (+T ahead / −T behind), N = orbit normal (cross-track).

1. **corridor_radial** (non-convex, range-gated, all nodes + coast): `range ≤ 8 m ⇒ |R| ≤ 0.4 m`, `row_func = where(range ≤ 8, |R| − 0.4, −1) ≤ 0`
2. **corridor_cross** (non-convex, range-gated): `range ≤ 8 m ⇒ |N| ≤ 0.4 m` (same form, N axis)
3. **stay_behind** (convex): `T(t) ≤ 0` at every node — encodes "from behind" (chaser never crosses in front before docking)

## Parameters & assumptions (no user input available; defaults chosen and stated)
- `initial_state_roe = [0, −100, 0, 0, 0, 0]` (strict default: 100 m behind — consistent with "from behind")
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — changed from the pass-by default because the task says **dock**, so the terminal state is the target itself
- Parameterized (in `case_params.json`, read from `p`): `corridor_gate_range_m = 8.0`, `corridor_offset_limit_m = 0.4`, `corridor_enforce_margin_m = 0.0` (unused); everything else left fixed; scenario-wide keep-out left at defaults (5 m until 80 %) — the prompt doesn't ask to change it
- Interpretations: the two offsets are **each** limited to 0.4 m (box corridor around the T axis, the literal reading, not a 0.4 m cylinder); the gate is part of the requirement, so it lives in the row_func (trigger "always"), enforced between nodes by the runtime
- Tolerances fixed before seeing results: 1 mm on offset checks; 1 cm for "docked"

## Final run
- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_corridor/runs/dock_behind_corridor__params-118c4b70c9/1` (marked final; also contains `case_params.json`, `report.json`, `solver_log.txt`, `trajectory.npz`, `figs/`)
- **Solve:** `stopped_unbounded` (11 iterations) — solver warning class, not an infeasibility verdict; the last accepted iterate was validated
- **Validation: FAIL.** All checks as printed:

| Check | Result |
|---|---|
| `docks_at_target` | ok — 2.15e−06 m (limit 0.01 m) |
| `corridor_radial_offset` | **FAIL** — worst 0.474324 m at step 44 (16365 s), limit 0.4 m, tol 0.001 |
| `corridor_cross_offset` | ok — worst 0.0183482 m at step 44 |
| `stay_behind_T_le_0` | ok — worst −2.15e−06 m at step 74 |
| `corridor_offsets_coast` (info) | worst 0.746692 m (limit 0.4 m) — |R|=0.7467, |N|=0.0213 on coast samples within 8 m |
| `corridor_radial_between_nodes` (info) | worst 0.346693 at step 43 |
| `corridor_cross_between_nodes` (info) | ok — worst −0.378721 |
| `scenario_keep_out_between_nodes` (info) | ok — worst −0.00461864 at step 58 |
| `scenario_keep_out` | ok — worst 5.01002 m at step 59 (limit 5 m) |
| `doc
```

`constraint_candidate_template_dock_behind_corridor.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target from behind; whenever the chaser is within
`corridor_gate_range_m` (8 m) of the target, its radial (R) and cross-track (N)
offsets from the along-track (T) axis are limited to `corridor_offset_limit_m`
(0.4 m).

Constraints (RTN at the target; r(t) = psi[t] @ s[t] = [R, T, N, ...]):
  corridor_radial (non-convex, range-gated):
      range(t) = |r(t)| <= gate  =>  |R(t)| <= limit
      row_func = where(range <= gate, |R| - enforced, -1.0)  (feasible when <= 0)
  corridor_cross  (non-convex, range-gated):
      range(t) <= gate  =>  |N(t)| <= limit   (same form, axis N)
  stay_behind     (convex):
      T(t) <= 0 at every node: the chaser never crosses in front of the target
      before docking (encodes the "from behind" approach direction).

The gate is part of the requirement ("whenever within 8 m"), so it is written in
the row_func itself; the trigger is "always" and the runtime also enforces the
row_func along the coast between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p.get("corridor_gate_range_m", 8.0))
        limit = float(p.get("corridor_offset_limit_m", 0.4))
        margin = float(p.get("corridor_enforce_margin_m", 0.0))
        enforced = limit - margin  # non-convex constraints are soft; keep a small margin if needed

        def corridor_row(axis):
            def row(z_row, psi_row):
                pos = (psi_row @ z_row[:self.nx])[:3]
                range_ = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
                # Inside the gate: offset - limit (positive = violated); outside: inactive (-1).
                return jnp.where(range_ <= gate, jnp.abs(pos[axis]) - enforced, -1.0)
            return row

        return [
            {
                "type": "non-convex",
                "label": "corridor_radial",
                "trigger_condition": "always",
                "row_func": corridor_row(0),
            },
            {
                "type": "non-convex",
                "label": "corridor_cross",
                "trigger_condition": "always",
                "row_func": corridor_row(2),
            },
            {
                "type": "convex",
                "label": "stay_behind",
                "trigger_condition": "always",
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
        ]

```

`validation_dock_behind_corridor.py`:

```python
"""Validation for the dock-from-behind corridor scenario: one check per constraint.

Quantities checked (RTN at the target), judged at the nodes:
  docks_at_target        : range(final node) <= 1 cm            (terminal state is the target)
  corridor_radial_offset : |R| <= 0.4 m + tol at every node with range <= 8 m
  corridor_cross_offset  : |N| <= 0.4 m + tol at every node with range <= 8 m
  stay_behind            : T <= 0 m at every node
  corridor_offsets_coast : informational, worst |R|/|N| on coast samples with range <= 8 m

Tolerances chosen once before seeing results: 1 mm on the offset limits (unit-
appropriate for a 0.4 m limit); 1 cm for "docked" (matches the runner's definition).
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_M = 1e-3      # 1 mm on offset checks
TOL_DOCK_M = 1e-2  # docked = within 1 cm of the target


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("corridor_gate_range_m", 8.0))
    limit = float(p.get("corridor_offset_limit_m", 0.4))

    pos = ctx.pos
    rng = np.linalg.norm(pos, axis=1)
    inside = rng <= gate  # the gate is range-based, not a time window

    checks = []

    # Docked at the final node (terminal state is equality-constrained to the target).
    checks.append(make_check(
        "docks_at_target", bool(rng[-1] <= TOL_DOCK_M),
        value=float(rng[-1]), limit=TOL_DOCK_M, units="m",
        detail="range at the final node; the task requires docking with the target"))

    # Corridor offsets at every node inside the gate.
    for name, axis in (("corridor_radial_offset", 0), ("corridor_cross_offset", 2)):
        offset = np.abs(pos[:, axis])
        if inside.any():
            checks.append(threshold_check(
                name, offset, limit, kind="max", tol=TOL_M, active=inside, units="m",
                detail=f"worst offset of axis {('R' if axis == 0 else 'N')} at nodes with range <= "
                       f"{gate:g} m (requirement: <= {limit:g} m whenever within {gate:g} m)"))
        else:
            checks.append(make_check(
                name, False, value=float(np.max(offset)), limit=limit, tol=TOL_M, units="m",
                detail="chaser never at a node within the gate; a docking run must enter it"))

    # "From behind": along-track coordinate never positive before docking.
    checks.append(threshold_check(
        "stay_behind_T_le_0", pos[:, 1], 0.0, kind="max", tol=TOL_M, units="m",
        detail="T <= 0 at every node: the chaser approaches from behind (-T) and never crosses "
               "in front of the target before docking"))

    # Informational: the corridor along the coast between nodes (judged at the nodes).
    coast_pos = ctx.coast_pos
    coast_rng = np.linalg.norm(coast_pos, axis=1)
    cinside = coast_rng <= gate
    if cinside.any():
        worst_r = float(np.max(np.abs(coast_pos[:, 0])[cinside]))
        worst_n = float(np.max(np.abs(coast_pos[:, 2])[cinside]))
        checks.append(make_check(
            "corridor_offsets_coast",
            bool(worst_r <= limit + TOL_M and worst_n <= limit + TOL_M),
            value=max(worst_r, worst_n), limit=limit, tol=TOL_M, units="m",
            detail=f"informational, not counted in PASS/FAIL: worst offset among coast samples "
                   f"within {gate:g} m (|R|={worst_r:.4f} m, |N|={worst_n:.4f} m); the requirement "
                   "is judged at the nodes",
            informational=True))

    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario is created, solved, validated, and marked final.

## Summary

**Mode:** create-new (no source scenario) → **`OCP Gen Results/rpod-constraint-integration/scenarios/stay_behind_20m_until_mid/`**

### Constraint math (axis mapping: behind = −T, ahead = +T, outward = +R)
- **`stay_behind_until_mid`** (convex half-space, enforced exactly at nodes): `T(t) = (psi[t] @ s[t])[1] ≤ −20 m` for steps `0..37` (midpoint of the 75-node, 5-orbit horizon, inclusive).
- **Pass-by (overtaking)**: encoded by the terminal state `[0, +100, 0, 0, 0, 0]` (100 m ahead, +T), with a validation check that the first node with `T > 0` occurs after the midpoint.

### Parameters
`behind_separation_m = 20.0`, `behind_until_frac = 0.5` (→ step 37), initial state kept at the strict default `[0, −100, 0, 0, 0, 0]` (100 m behind). Final state kept at the **default pass-by** `[0, +100, 0, 0, 0, 0]` — the request is a pass-by, not a dock. Scenario-wide keep-out left at runtime defaults (5 m until 80 %). Tolerance `1e-3 m` chosen once up front.

### Assumptions (unattended run)
1. "At least 20 m behind" read as the along-track coordinate `T ≤ −20 m` (half-space), per the skill's behind = −T mapping — not a 3-D distance from (0, −20, 0).
2. "Until the midpoint" includes the midpoint step (step 37 of 0..74).
3. "Passes by the target" = the default +100 m ahead end state; no extra geometry was requested for the overtake.

### Final run
Quoted line: **`final run of stay_behind_20m_until_mid: stay_behind_20m_until_mid__behind_separation_m-20__behind_until_frac-0.5/2 (validation PASS, solve optimal)`**
- Solve: **optimal (5 iter)**; total ΔV ≈ 6.6 mm/s. Trajectory: starts 100 m behind, max T in the first half = −20.000 m (hugs the limit at the midpoint), first T > 0 at step 44 (59.5 % of horizon), closest approach 5.05 m at step 43 (respects the runtime 5 m keep-out), ends 100 m ahead.
- Checks, as printed:
  - `[ok] behind_until_mid`: worst −20 m at step 37 (13761 s) (limit −20, tol 0.001)
  - `[ok] overtakes_after_mid`: worst 44 steps at step 44 (16365 s) (limit 37)
  - `[ok] behind_until_mid_coast` (info): worst −20 m
  - `[ok] scenario_keep_out_between_nodes` (info): worst −0.0339069 at step 43
  - `[ok] scenario_keep_out`: worst 5.04554 m at step 43 (limit 5, tol 0.001)
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/stay_behind_20m_until_mid/runs/stay_behind_20m_until_mid__behind_separation_m-20__behind_until_frac-0.5/2`
- Dashboard: `/workspace/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/stay_behind_20m_until_mid-runs-stay_behind_20m_until_mid__behind_separation_m-20__behind_until_frac-0-5-2/dashboard.html`

Note: the first run (`.../1`) solved and passed too, but the runner's summary display crashed on a bug in my validator (a coast-sample index reported as a node index). I fixed the validator — not the runtime — and re-ran; run 1 is preserved in the history, run 2 is the final run.
```

`constraint_candidate_template_stay_behind_20m_until_mid.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser stays at least 20 m behind the target (along the trailing
direction, -T) until the midpoint of the trajectory, and then passes by the target
(terminal state: 100 m ahead, +T).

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
        """Stay at least `behind_separation_m` behind the target (-T) until the midpoint.

        Axis mapping: behind/trailing = -T (along-track). "At least 20 m behind" is the
        half-space T <= -20 m, which is convex, so it is enforced exactly at the nodes.
        The pass-by (overtaking the target) comes from the scenario terminal state
        (default_final_state_roe = [0, 100, 0, 0, 0, 0], i.e. 100 m ahead, +T).
        """
        behind = float(p.get("behind_separation_m", 20.0))
        frac = float(p.get("behind_until_frac", 0.5))
        mid = int(round(frac * (self.n_time - 1)))
        return [
            {
                "type": "convex",
                "label": "stay_behind_until_mid",
                "trigger_condition": {
                    "type": "time_window_idx", "start": 0, "end": mid, "end_inclusive": True,
                },
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -behind
                ],
            },
        ]

```

`validation_stay_behind_20m_until_mid.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Requirement: the chaser stays at least 20 m behind the target (T <= -20 m) until the
midpoint (step 37 of nodes 0..74) and then passes by the target (ends 100 m ahead, +T).

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_M = 1e-3  # chosen once up front, before seeing results: 1 mm on a meter-scale quantity


def _mid(p, n_time):
    frac = float(p.get("behind_until_frac", 0.5))
    return int(round(frac * (n_time - 1)))


def run_all_validations(ctx):
    p = ctx.params
    behind = float(p.get("behind_separation_m", 20.0))
    mid = _mid(p, ctx.n_time)
    T = ctx.rtn[:, 1]  # along-track position [m]; behind = -T
    checks = []

    # 1) At least `behind` m behind (-T) at every node up to and including the midpoint.
    window = np.arange(0, mid + 1)
    checks.append(threshold_check(
        "behind_until_mid", T, limit=-behind, kind="max", tol=TOL_M, active=window, units="m",
        detail=f"T (along-track, behind = -T) stays <= -{behind:g} m at every node of steps "
               f"0..{mid} (midpoint of the {ctx.n_time}-node trajectory)",
    ))

    # 2) Pass-by: the chaser first gets ahead of the target (T > 0) only after the midpoint,
    #    and ends ahead (the terminal state puts it 100 m ahead of the target).
    ahead = np.flatnonzero(T > 0.0)
    first_ahead = int(ahead[0]) if ahead.size else None
    checks.append(make_check(
        "overtakes_after_mid",
        first_ahead is not None and first_ahead > mid,
        value=first_ahead, limit=mid, units="steps", worst_index=first_ahead,
        detail=f"first node with T > 0 m (ahead of the target) is after the midpoint (step {mid}); "
               f"final T = {T[-1]:.3f} m (pass-by end state, 100 m ahead)",
    ))

    # 3) Informational: the same quantity between nodes (coast samples) inside the window.
    #    Reported by value and time only: coast-sample indices are not node indices, so no
    #    worst_index is given (the summary prints node times from worst_index).
    in_window = ctx.coast_t <= ctx.tvec_sec[mid] + 1e-9
    T_coast = ctx.coast_pos[:, 1][in_window]
    worst_k = int(np.argmax(T_coast))
    checks.append(make_check(
        "behind_until_mid_coast", float(T_coast[worst_k]) <= -behind + TOL_M,
        value=float(T_coast[worst_k]), limit=-behind, tol=TOL_M, units="m", informational=True,
        detail="informational, not counted in PASS/FAIL: worst T along the coast (50 samples per "
               f"interval) from t = 0 to the midpoint node, at t = {float(ctx.coast_t[in_window][worst_k]):.0f} s",
    ))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```


Done. Final report:

## Scenario: `behind_approach_cone` (create-new)

**Runner's line:** `final run of behind_approach_cone: behind_approach_cone__params-884a430c73/2 (validation PASS, solve max_w)`

### Constraint math
Cone of half-angle α = 20° about the -T axis (behind the target), apex at the target, active at every node (0..74). For RTN position r = [R, T, N], "inside the cone" means the angle between r and −T̂ is ≤ α:

```
|| r − (r·u)u || ≤ tan(α)·(r·u),  u = −T̂   →   sqrt(R² + N²) ≤ tan(20°)·(−T)
```

Convex (second-order cone), enforced exactly at all nodes — same quantity, frame and steps in the constraint, validator and plots. Axis mapping: behind/trailing = −T.

### Parameters & defaults chosen
- `cone_half_angle_deg=20.0`, `cone_axis="-T"`, `window_start_idx=0`, `window_end_idx=74`, `cone_plot_extent_m=120.0` (geometry/window parameterized per the skill).
- `initial_state_roe=[0,-100,0,0,0,0]` (skill default — conveniently exactly on the cone axis, 100 m behind).
- `default_final_state_roe=[0,0,0,0,0,0]` — changed from the default pass-by because the scenario's intent is **docking**.
- Validation tolerances fixed before seeing results: angle 0.01°, dock range 0.05 m + 1e-3 m, dock speed 0.05 m/s + 1e-3 m/s, coast check 1e-3 m (informational).

### Assumptions (unattended run)
- Mode = create-new with new label `behind_approach_cone` (no existing scenarios).
- "Inside the cone" interpreted as the **position** cone (angle of relative position to −T), not a velocity cone.
- Early-docking prevention uses the runtime's automatic `docks_at_end_not_early` check; no extra standoff constraint needed since the window starts at step 0 where the initial condition is a 100 m on-axis standoff.
- Scenario-wide keep-out left at runtime defaults (5 m until 80% of the trajectory) — the prompt didn't ask to change it.
- Run 1 (kept in history) had a complete, passing report but its summary print crashed due to a bug in **my** validation module (coast-sample index printed against node times); I fixed the module (uses `make_check` without a node index for the informational coast check) and re-ran. No runtime code was touched.

### Final run
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/behind_approach_cone/runs/behind_approach_cone__params-884a430c73/2`
- Solve: `max_w` (29 iter) — a warning, not a failure; checks decide → **PASS**
- Checks (all as printed):
  - `cone_max_angle`: ok — worst **19.9998 deg** at step 61 (limit 20, tol 0.01)
  - `docked_at_end`: ok — worst 2.2e-06 m (limit 0.05, tol 0.001)
  - `docked_speed_at_end`: ok — worst 2.3e-10 m/s (limit 0.05, tol 0.001)
  - `cone_between_nodes` (info): worst 0.0115 m off-axis excursion along the coasts (≤ 1.2 cm, nodes judged)
  - `scenario_keep_out_between_nodes` (info, auto): worst −0.023 m
  - `scenario_keep_out` (auto): ok — worst 5.0117 m at step 59 (limit 5, tol 0.001)
  - `docks_at_end_not_early` (auto): ok — 0 nodes docked early
- Trajectory behavior verified from `tra
```

`constraint_candidate_template_behind_approach_cone.py`:

```python
"""Scenario SCP file: constraints for the behind-cone approach-and-dock scenario.

Requirement: the chaser approaches and docks with the target while staying inside a cone
of half-angle `cone_half_angle_deg` (20 deg) about `cone_axis` (default "-T", behind the
target) at every node of the trajectory.

Cone math (apex at the target, axis u = +/- one RTN unit axis, half-angle alpha,
position r = [R, T, N] in the target RTN frame at each node):

    inside the cone  <=>  || r - (r.u) u || <= tan(alpha) * (r.u)

For u = -T this is

    sqrt(R^2 + N^2) <= tan(alpha) * (-T)

with (-T) >= 0, i.e. the position is on the trailing side of the target. Staying inside
a cone whose apex is at the target is convex (a second-order cone), so it is enforced
exactly (no slack) at every active node.

The cone contains the target itself, so the docked final state (final state fixed exactly
at the target by the runtime) satisfies it. The runner's automatic `docks_at_end_not_early`
check prevents the cheap solution of reaching the target early and waiting; the initial
condition is a 100 m on-axis standoff at step 0, so the approach uses the whole cone.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

_AXIS_INDEX = {"R": 0, "T": 1, "N": 2}


def _cone_axes(axis):
    """(on_axis_index, sign, off_axis_indices) for a '+X' / '-X' RTN axis string."""
    axis = str(axis)
    sign = 1.0 if axis[0] == "+" else -1.0
    idx = _AXIS_INDEX[axis[-1]]
    off = [j for j in range(3) if j != idx]
    return idx, sign, off


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """The 20-degree approach cone behind the target, active on the whole trajectory."""
        half_angle_deg = float(p.get("cone_half_angle_deg", 20.0))
        idx, sign, off = _cone_axes(p.get("cone_axis", "-T"))
        start = int(p.get("window_start_idx", 0))
        end = min(int(p.get("window_end_idx", self.n_time - 1)), self.n_time - 1)
        tan_half = np.tan(np.deg2rad(half_angle_deg))

        def cone_con(t):
            rtn = self.psi[t] @ self.s[t]  # [R, T, N, Rdot, Tdot, Ndot]
            off_axis = cp.norm(cp.hstack([rtn[off[0]], rtn[off[1]]]))
            on_axis = sign * rtn[idx]
            return [off_axis <= tan_half * on_axis]

        return [{
            "type": "convex",
            "label": "behind_approach_cone",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": cone_con,
        }]

```

`validation_behind_approach_cone.py`:

```python
"""Validation for the behind-cone approach-and-dock scenario: one check per constraint.

Checks (same quantity, frame and steps as the constraint):
  cone_max_angle      max angle between the chaser position and the cone axis (RTN, deg)
                      at the active nodes <= cone_half_angle_deg + 0.01 deg        [counted]
  docked_at_end       range at the final node <= 0.05 m + 1e-3 m                   [counted]
  docked_speed_at_end relative speed at the final node <= 0.05 m/s + 1e-3 m/s      [counted]
  cone_between_nodes  worst off-axis cone violation along the ballistic coast
                      between nodes <= 1e-3 m                                      [informational]

Tolerances were fixed before seeing any result: the cone is a convex constraint enforced
exactly, so the node angle should sit far inside 0.01 deg of the limit; the docking checks
use a 5 cm / 5 cm-per-s contact scale (the terminal state is fixed exactly at the target);
the coast check uses the runtime's default between-nodes tolerance (1e-3 m for a
meter-unit metric) and is informational because convex constraints are judged at nodes.
"""
import numpy as np

from validation_tools import make_check, threshold_check

_AXIS_INDEX = {"R": 0, "T": 1, "N": 2}
ANGLE_TOL_DEG = 0.01
DOCK_RANGE_M = 0.05
DOCK_SPEED_MPS = 0.05
COAST_TOL_M = 1e-3


def _cone_axes(axis):
    axis = str(axis)
    sign = 1.0 if axis[0] == "+" else -1.0
    idx = _AXIS_INDEX[axis[-1]]
    off = [j for j in range(3) if j != idx]
    return idx, sign, off


def _cone_metrics(pos, idx, sign, off, tan_half):
    """Per-sample cone angle (deg) and off-axis violation (m; <= 0 inside the cone)."""
    on = sign * pos[:, idx]
    off_mag = np.sqrt(pos[:, off[0]] ** 2 + pos[:, off[1]] ** 2)
    angle = np.rad2deg(np.arctan2(off_mag, on))
    return angle, off_mag - tan_half * on


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("cone_half_angle_deg", 20.0))
    axis = str(p.get("cone_axis", "-T"))
    start = int(p.get("window_start_idx", 0))
    end = min(int(p.get("window_end_idx", ctx.n_time - 1)), ctx.n_time - 1)
    tan_half = np.tan(np.deg2rad(half_angle_deg))
    idx, sign, off = _cone_axes(axis)

    angle, _ = _cone_metrics(ctx.pos, idx, sign, off, tan_half)
    window = np.arange(start, end + 1)

    checks = [
        threshold_check(
            "cone_max_angle", angle, half_angle_deg, kind="max", tol=ANGLE_TOL_DEG, active=window, units="deg",
            detail=f"angle between the chaser position and the {axis} axis at the active nodes "
                   f"({start}..{end}); inside the {half_angle_deg:g}-deg cone about {axis}"),
        threshold_check(
            "docked_at_end", np.array([np.linalg.norm(ctx.pos[-1])]), DOCK_RANGE_M, kind="max", tol=1e-3, units="m",
            detail="range to the target at the final node (the scenario docks)"),
        threshold_check(
            "docked_speed_at_end", np.array([np.linalg.norm(ctx.vel[-1])]), DOCK_SPEED_MPS, kind="max", tol=1e-3,
            units="m/s", detail="relative speed at the final node (the scenario docks)"),
    ]

    # make_check (not threshold_check) so no worst_index is reported: this metric lives on the
    # coast samples (50 per interval), whose indices do not map to node times.
    _, c_violation = _cone_metrics(ctx.coast_pos, idx, sign, off, tan_half)
    worst = int(np.argmax(c_violation))
    checks.append(make_check(
        "cone_between_nodes", bool(c_violation[worst] <= 0.0 + COAST_TOL_M),
        value=float(c_violation[worst]), limit=0.0, tol=COAST_TOL_M, units="m", informational=True,
        detail="informational, not counted in PASS/FAIL: worst off-axis cone violation (m) along the "
               f"ballistic coast between nodes (worst coast sample at t = {ctx.coast_t[worst]:.0f} s); "
               "<= 0 means the coast stays inside the cone"))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario is created, solved, validated, and marked final.

## Summary

**Mode:** `create-new` from `templates/` (no existing scenario in the repo; nothing cloned).

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_pass_20behind_10below/` — SCP, validation, plotting, plot-config, `case_params.json`, `README.md`.

### Constraint math (RTN about the target)
Axis mapping (used consistently in constraint, validator, and plots): **behind = −T**, **below = −R** (toward Earth), N unused.
- Waypoint: W = (R, T, N) = (−10, −20, 0) m — 20 m behind, 10 m below the target.
- `midpoint_pass_within_1m` (convex — inside a ball, enforced exactly, no slack), active at the single midpoint node k\* = round(0.5·(n_time−1)) = **37** of 75:
  ‖(ψ s)(k\*)[:3] − W‖₂ ≤ 1 m

### Assumptions / decisions (unattended run)
- **"at the midpoint"** = the single node at 50% of the 5-orbit horizon (node 37). A multi-node window would force the chaser to linger inside the 1 m ball for ~13 min, changing the requested pass; the single node is the faithful reading.
- **"then passes by the target"** = the framework's standard pass-by final state, kept at its default `default_final_state_roe = [0, 100, 0, 0, 0, 0]` (~100 m ahead, zero relative velocity). No pass-by distance was specified; the closest approach to the target (5.02 m at ~62% of the horizon) is set by the runtime's scenario-wide 5 m keep-out, which the prompt did not ask to change.
- `initial_state_roe` kept at the strict default `[0, -100, 0, 0, 0, 0]`.
- Parameterized (all read from `p`): `waypoint_behind_m=20`, `waypoint_below_m=10`, `pass_within_m=1`, `midpoint_frac=0.5`.
- Validation tolerance chosen up front: **1 mm** (hard convex constraint, meters).
- Waypoint is 22.4 m from the target, outside the 5 m scenario-wide keep-out → no conflict.

### Final run
`final run of midpoint_pass_20behind_10below: midpoint_pass_20behind_10below__midpoint_frac-0.5__pass_within_m-1__waypoint_behind_m-20__waypoint_below_m-10/1 (validation PASS, solve optimal)`

- **Solve:** optimal (13 iterations) — **Validation: PASS**
- **Checks (as printed):**
  - `[ok] midpoint_pass_within`: worst 1 m at step 37 (13761 s) — limit 1, tol 0.001
  - `[ok] scenario_keep_out`: worst 5.02121 m at step 45 (16737 s) — limit 5, tol 0.001
  - `[ok] scenario_keep_out_between_nodes`: worst −3.14713e-05 at step 44 — informational
- **Trajectory sanity:** at the midpoint the chaser is at (−9.66, −19.06, 0.03) m, 1.000 m from the waypoint, moving ~19 mm/s (a genuine pass, not a loiter); it then crosses from behind to ahead, passing the target at 5.02 m (~62%) and ending ~100 m ahead — pass order matches the request. Total Δv ≈ 6.3 mm/s in 17 small burns.
- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_pass_20behind_10below/runs/midpoint_pass_20behind_10below__midpoint_frac-0.5__pass_within_m-1__waypoint_behind_m-20__waypoint_below_m-10/1/`
- **Dashboard:** `OCP Gen Results/rpod-constrain
```

`constraint_candidate_template_midpoint_pass_20behind_10below.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The chaser must pass within 1 m of a point 20 m behind (-T) and 10 m below (-R) the target
at the midpoint of the trajectory (one node), and then pass by the target (default pass-by
final state, ~100 m ahead). The optimization problem itself (variables, dynamics, control
limit, terminal state, trust regions, penalties) is built by ScenarioSCP; see
references/SCENARIO_API.md for what is available here and the constraint candidate format.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """One constraint: within pass_within_m of the waypoint at the midpoint node.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        behind_m = float(p.get("waypoint_behind_m", 20.0))
        below_m = float(p.get("waypoint_below_m", 10.0))
        pass_m = float(p.get("pass_within_m", 1.0))
        mid = int(round(float(p.get("midpoint_frac", 0.5)) * (self.n_time - 1)))

        # RTN about the target: R = radial (away from Earth), T = along-track, N = orbit normal.
        # Axis mapping: 'behind' = -T, 'below' = -R (toward Earth).
        # Waypoint: 20 m behind, 10 m below the target -> (R, T, N) = (-below, -behind, 0) m.
        waypoint_rtn = np.array([-below_m, -behind_m, 0.0])

        # Inside a ball is convex -> enforced exactly at the node (no slack).
        return [
            {
                "type": "convex",
                "label": "midpoint_pass_within_1m",
                "trigger_condition": {"type": "indices", "indices": [mid]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - waypoint_rtn) <= pass_m
                ],
            }
        ]

```

`validation_midpoint_pass_20behind_10below.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks the same quantity the constraint constrains (RTN distance from the waypoint),
at the same active step (the midpoint node), with the same parameters.
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    behind_m = float(p.get("waypoint_behind_m", 20.0))
    below_m = float(p.get("waypoint_below_m", 10.0))
    limit = float(p.get("pass_within_m", 1.0))
    mid = int(round(float(p.get("midpoint_frac", 0.5)) * (ctx.n_time - 1)))

    # Waypoint RTN: 'behind' = -T, 'below' = -R (toward Earth); N = 0.
    waypoint = np.array([-below_m, -behind_m, 0.0])
    dist = np.linalg.norm(ctx.pos - waypoint, axis=1)

    checks = [
        threshold_check(
            "midpoint_pass_within",
            dist,
            limit,
            kind="max",
            tol=1e-3,  # 1 mm, chosen up front: hard convex constraint, unit m
            active=np.array([mid]),
            units="m",
            detail=(
                f"distance from the waypoint ({behind_m:g} m behind, {below_m:g} m below the "
                f"target; RTN [{-below_m:g}, {-behind_m:g}, 0] m) at the midpoint node "
                f"(step {mid}); the constraint requires <= {limit:g} m there"
            ),
        )
    ]
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 7

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 10

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 14

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 20

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: max_w
