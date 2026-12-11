# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 195 mm/s

Agent's final message:

```
The scenario does not pass. The solve ends with slack still active (`max_w`), and the docking step violates the speed limit: 0.197 m/s at step 73 against a 1.67 mm/s limit. I did not weaken the requirement or change its window to get a solve through. I'm reporting this as a failed run, not a pass.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/` (create-new mode, since no scenario existed).

**Final run (marked with `--final`):** `runs/dock_from_behind-91bbc711/v2-validator-fix/`
- Solve status: `max_w` after 29 iterations. Validation: FAIL.
- Checks as printed:
  - `dock_last_10m_entered`: ok. Two nodes within 10 m (steps 73 and 74).
  - `dock_last_10m_rel_speed`: **FAIL**. Worst 0.196859 m/s at step 73 against 0.00166667 m/s (+1e-5 tolerance).
  - `dock_last_10m_lateral_offset`: ok. Worst 4e-7 m against 0.5 m.
  - `dock_last_10m_behind_target`: ok. Worst −2.8e-6 m against 0 (+1e-3 tolerance).
  - Informational, not counted: the between-node speed and lateral samples both exceed their limits (speed 0.197 m/s and lateral 2.74 m at the worst coast sample), and the constraint's between-node value is 0.85 at step 72.
  - `scenario_keep_out`: ok. Minimum 91 m at step 1, limit 5 m.
  - `docks_at_end_not_early`: ok.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind-91bbc711-v2-validator-fix/dashboard.html`

**Diagnosis (`--diagnose`):** The constraint alone causes the failure. Without scenario constraints the solve is optimal in 6 iterations, but the three approach checks fail. With the constraint, the solve does not converge. The validator and constraint measure the same quantity over the same nodes, so this is not a validator mismatch.

**Why I think it may be infeasible as stated:** This is my analysis, not something the solver confirmed. Inside 10 m, the chaser must stay within 1.67 mm/s at every node. Radial offsets grow naturally under the 3n² term, and the speed limit caps how much burns can correct between nodes. Under that limit, the chaser may not be able to make net progress inward from 10 m. I did not verify this numerically. The diagnosis only shows that the constraint, as written, does not converge.

**Choices I made (the user should check these):**
- "Last 10 m of range" means every node with range ≤ 10 m, with no time window. Encoded as one non-convex `row_func`: `min(1 − r/10, max(v/vmax − 1, lat/0.5 − 1, T/10))` ≤ 0. Each term is dimensionless.
- "From behind" means T ≤ 0 inside the 10 m zone. This is an added term, not something the request states outright.
- `default_final_state_roe` is set to zeros (docking). Initial state is the default `[0, −100, 0, 0, 0, 0]`.
- Speed limit: 10 cm/min = 1/600 m/s. Tolerances fixed before any solve: 1e-5 m/s, 1e-3 m, 1e-3 m.
- No `--set` overrides and no tag beyond `v2-validator-fix`.

**Bug fixed during the run:** My first validator produced informational coast checks with coast-sample indi
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario SCP file: dock from behind.

Over the last 10 m of range (range <= last_range_m) the chaser must have
  - relative speed <= max_rel_speed_cm_per_min (10 cm/min),
  - lateral offset from the along-track axis (sqrt(R^2 + N^2)) <= max_lateral_m (0.5 m),
  - and sit on the behind side of the target (T <= 0), i.e. approach from -T.

The condition "inside 10 m implies the speed/lateral/behind limits hold" is not convex, so it is one
non-convex row_func, feasible when <= 0:
    g = min( 1 - r / R10 ,  max( v / vmax - 1 ,  lat / lat_max - 1 ,  T / R10 ) )
The first term is <= 0 outside the 10 m sphere; the second is <= 0 only when all three inside-terms
hold. Every term is dimensionless (scaled by its own limit), so the row is well conditioned.
"""
import jax.numpy as jnp
import numpy as np  # noqa: F401  (kept for parity with the scenario template)

from . import parameters as param  # noqa: F401
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r10 = float(p.get("last_range_m", 10.0))
        vmax = float(p.get("max_rel_speed_cm_per_min", 10.0)) / 100.0 / 60.0  # cm/min -> m/s
        lat_max = float(p.get("max_lateral_m", 0.5))
        nx = self.nx

        def last_10m_row(z_row, psi_row):
            rtn = psi_row @ z_row[:nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            speed = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            lat = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8)
            outside = 1.0 - r / r10
            inside = jnp.maximum(
                jnp.maximum(speed / vmax - 1.0, lat / lat_max - 1.0),
                rtn[1] / r10,
            )
            return jnp.minimum(outside, inside)

        return [
            {
                "type": "non-convex",
                "label": "dock_last_10m_speed_lateral_behind",
                "trigger_condition": {"type": "always"},
                "row_func": last_10m_row,
            }
        ]

```

`validation_dock_from_behind.py`:

```python
"""Validation for dock_from_behind: exact requirement checks on the nodes inside the last 10 m.

The active set is data-driven: every node whose range to the target is <= last_range_m.
Tolerances are fixed before the first solve:
    speed   1e-5 m/s   (0.06 cm/min on a 10 cm/min limit)
    lateral 1e-3 m     (1 mm on a 0.5 m limit)
    behind  1e-3 m     (1 mm on T = 0)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r10 = float(p.get("last_range_m", 10.0))
    vmax = float(p.get("max_rel_speed_cm_per_min", 10.0)) / 100.0 / 60.0  # m/s
    lat_max = float(p.get("max_lateral_m", 0.5))

    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    rng = np.linalg.norm(pos, axis=1)
    speed = np.linalg.norm(vel, axis=1)
    lat = np.hypot(pos[:, 0], pos[:, 2])  # sqrt(R^2 + N^2): offset from the along-track (T) axis
    active = np.flatnonzero(rng <= r10)

    checks = []
    checks.append(make_check(
        "dock_last_10m_entered", active.size > 0,
        value=float(rng.min()), limit=r10, units="m",
        worst_index=int(np.argmin(rng)),
        detail=f"{active.size} node(s) within {r10:g} m of the target"
        if active.size else f"no node within {r10:g} m of the target",
    ))
    checks.append(threshold_check(
        "dock_last_10m_rel_speed", speed, vmax, kind="max", tol=1e-5, active=active, units="m/s",
        detail=f"limit {vmax * 6000:g} cm/min"
    ))
    checks.append(threshold_check(
        "dock_last_10m_lateral_offset", lat, lat_max, kind="max", tol=1e-3, active=active, units="m",
        detail="sqrt(R^2+N^2) from the along-track axis",
    ))
    checks.append(threshold_check(
        "dock_last_10m_behind_target", pos[:, 1], 0.0, kind="max", tol=1e-3, active=active, units="m",
        detail="along-track T <= 0 (approach from behind)",
    ))

    # Informational: the same limits sampled on the coast between nodes (not counted in PASS/FAIL).
    # Coast samples are not nodes, so worst_index is left unset (the runner indexes it into node times).
    coast_pos = getattr(ctx, "coast_pos", None)
    coast_vel = getattr(ctx, "coast_vel", None)
    if coast_pos is not None and coast_vel is not None and len(coast_pos) > 0:
        cp_arr = np.asarray(coast_pos, dtype=float)
        cv_arr = np.asarray(coast_vel, dtype=float)
        c_rng = np.linalg.norm(cp_arr, axis=1)
        c_in = c_rng <= r10
        if np.any(c_in):
            c_speed_max = float(np.max(np.linalg.norm(cv_arr[c_in], axis=1)))
            c_lat_max = float(np.max(np.hypot(cp_arr[c_in, 0], cp_arr[c_in, 2])))
        else:
            c_speed_max = 0.0
            c_lat_max = 0.0
        checks.append(make_check(
            "dock_last_10m_rel_speed_between_nodes", c_speed_max <= vmax + 1e-5, value=c_speed_max,
            limit=vmax, tol=1e-5, units="m/s", informational=True,
            detail=f"max coast speed inside {r10:g} m (samples)",
        ))
        checks.append(make_check(
            "dock_last_10m_lateral_between_nodes", c_lat_max <= lat_max + 1e-3, value=c_lat_max,
            limit=lat_max, tol=1e-3, units="m", informational=True,
            detail=f"max coast lateral offset inside {r10:g} m (samples)",
        ))

    return checks

```

## Run 2

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 201 mm/s

Agent's final message:

```
The docking scenario does not pass. The final run fails the dock-zone speed check, and the solver ends in a warning state (`max_w`). I did not change the requirement to get a pass.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/dock_within_6m_speed_cap/`, create-new mode, no source scenario)
- **Constraint:** at every node, `range ≥ 6 m OR relative speed ≤ 6 cm/min (1 mm/s)`. It is non-convex, since "inside 6 m implies slow" is not a convex set, so the runtime enforces it softly and along each coast.
- **Docking:** `default_final_state_roe = [0,0,0,0,0,0]`, the target itself. The request says "dock with the target", so I read it as a docking end state.
- **Validation:** the exact limit at every node within 6 m, with tolerance 1e-6 m/s, fixed before any run.
- **Speed definition:** the chaser's RTN velocity relative to the target (`rtn[3:6]`).

**Runs** (history kept, nothing deleted)
1. `runs/.../1`: the first formulation used a hard `min(...)`. Status `stopped_unbounded`, FAIL. At step 70 the speed was 5.79 mm/s at 4.5 m range.
2. `runs/.../t-db800a` (**final**): the same constraint as a smooth soft-min, to ease the solver. Status `max_w`, FAIL.
   - `dock_zone_speed_cap`: FAIL, worst 0.20238 m/s at step 73 (range 0.000 m, limit 0.001 m/s, tol 1e-6)
   - `dock_zone_speed_cap_between_nodes`: informational, worst 0.7485
   - `scenario_keep_out`: OK, min 90.35 m (limit 5 m)
   - `docks_at_end_not_early`: OK
3. `--diagnose`: the baseline with no scenario constraints solves in 6 iterations. The dock-zone constraint alone reaches `max_w` in 29 iterations and fails. So this constraint is the cause, not the other automatic checks.

**Why I think it is hard rather than a bug**
- Node spacing is about 372 s. A relative speed of 1 mm/s moves the chaser about 0.37 m per interval, so crossing 6 m at that speed takes roughly 16 intervals.
- The first run's trajectory entered the zone with a few intervals left and then burned hard at the end.
- This is a rough bound, not a proof of infeasibility. The solver has not shown the discretized problem is feasible, nor has it shown it is infeasible.

**Assumptions and choices you may want to revisit**
- Mode: create-new, label `dock_within_6m_speed_cap`.
- Docking end state zero; the 1 mm/s limit is from 6 cm/min.
- Soft-min smoothing `tau = 1e-3` (dimensionless); its relaxation stays under the 1e-6 m/s check tolerance.

**Options** (not applied)
- Widen the search window: the runtime's node spacing and horizon are fixed here, so a finer time grid or longer horizon would need a runtime change.
- Restrict the zone check to a late trigger window (for example the last ~20 nodes), if you confirm that the chaser is never within 6 m earlier. This is a change in scope, so it needs your approval.
- Relax the 6 cm/min cap or the 6 m radius to a value the solver can meet.

I did not commit anything, and I did not use git.
```

`constraint_candidate_template_dock_within_6m_speed_cap.py`:

```python
"""Scenario SCP file: docking speed cap inside 6 m of the target.

Requirement: whenever the chaser is within R_lim of the target, its relative speed |v| stays
under v_lim (6 cm/min = 1 mm/s). It is a disjunction that must hold at every node:
    (range >= R_lim) OR (|v| <= v_lim)
Normalise both terms to be dimensionless:
    a = (R_lim - range) / R_lim,   b = (|v| - v_lim) / v_lim
    feasible  <=>  min(a, b) <= 0
The exact min has a kink where the two branches switch, which the SCP linearisation handles
poorly, so the row uses a smooth soft-min:
    h = -tau * log(exp(-a/tau) + exp(-b/tau))
Soft-min <= min(a, b) - tau*log(2), so h <= 0 can only be wrongly satisfied where |v| exceeds
v_lim by at most v_lim*tau*log(2) (about 7e-7 m/s for tau = 1e-3, inside the 1e-6 m/s check
tolerance). The validator checks the exact speed limit at the nodes.
Non-convex, so it is enforced softly, and along each coast between nodes by the runtime.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

SOFTMIN_TAU = 1e-3  # dimensionless smoothing of the two normalised terms


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_lim = float(p.get("dock_zone_radius_m", 6.0))
        v_lim = float(p.get("dock_speed_limit_cm_per_min", 6.0)) / 100.0 / 60.0  # cm/min -> m/s
        tau = SOFTMIN_TAU

        def dock_zone_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            rng = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            spd = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            a = (r_lim - rng) / r_lim           # > 0 inside the dock zone
            b = (spd - v_lim) / v_lim           # > 0 when too fast
            return -tau * jnp.logaddexp(-a / tau, -b / tau)  # soft min(a, b); feasible when <= 0

        return [
            {
                "type": "non-convex",
                "label": "dock_zone_speed_cap",
                "trigger_condition": {"type": "always"},
                "row_func": dock_zone_row,
                "tol": 1e-3,
            }
        ]

```

`validation_dock_within_6m_speed_cap.py`:

```python
"""Validation: at every node inside the 6 m dock zone, relative speed is under 6 cm/min."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    r_lim = float(p.get("dock_zone_radius_m", 6.0))
    v_lim = float(p.get("dock_speed_limit_cm_per_min", 6.0)) / 100.0 / 60.0  # m/s
    tol = float(p.get("speed_check_tol_mps", 1e-6))

    rng = np.linalg.norm(ctx.pos, axis=1)
    spd = np.linalg.norm(ctx.vel, axis=1)
    inside = np.flatnonzero(rng <= r_lim)
    if inside.size == 0:
        return [make_check(
            "dock_zone_speed_cap", False, value=None, limit=v_lim, tol=tol, units="m/s",
            detail=f"chaser never reaches the {r_lim:g} m dock zone at a node, so the docking requirement is not met",
        )]

    worst_local = int(np.argmax(spd[inside]))
    worst = int(inside[worst_local])
    worst_speed = float(spd[worst])
    passed = worst_speed <= v_lim + tol
    return [make_check(
        "dock_zone_speed_cap", passed, value=worst_speed, limit=v_lim, tol=tol, worst_index=worst, units="m/s",
        detail=(f"max relative speed over {inside.size} nodes inside {r_lim:g} m (limit 6 cm/min = "
                f"{v_lim * 1e3:g} mm/s); worst at range {rng[worst]:.3f} m"),
    )]

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is created, solved, and marked final. All checks pass.

**Result:** `chaser_behind_20m_then_pass`, run `chaser_behind_20m_then_pass-dd4fbeb0/1` (marked final)
- Solve: optimal (5 iterations). Validation: **PASS**.
- `behind_target_until_midpoint`: worst T = -20 m at step 37 (limit -20 m, tol 1 mm). Passes, and the constraint is active at the midpoint.
- `passes_target_after_midpoint`: T reaches +100.6 m at step 71. Passes.
- `scenario_keep_out`: minimum range 5.04 m at step 43 (limit 5 m). Passes. This is the runtime's scenario-wide keep-out, not a constraint I wrote.
- `scenario_keep_out_between_nodes` (informational): -0.031, so the coast stays outside the keep-out.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/chaser_behind_20m_then_pass-runs-chaser_behind_20m_then_pass-dd4fbeb0-1/dashboard.html`

The along-track plot shows the chaser below -20 m through the midpoint (2.5 orbits), then crossing the target and ending about 100 m ahead.

**Math (RTN, target at origin):**
- Convex half-space on nodes `t = 0 … mid`: `T(t) <= -20 m`, with `mid = round(0.5 * (n_time - 1))` (inclusive).
- No constraint after the midpoint.

**Parameters (`case_params.json`):**
- `behind_min_m = 20.0`
- `midpoint_frac = 0.5`
- `initial_state_roe = [0, -100, 0, 0, 0, 0]` (the default, unchanged)
- `default_final_state_roe = [0, 100, 0, 0, 0, 0]` (the default pass-by, unchanged)

**Assumptions and choices:**
- "Behind" means the along-track side (-T), with "at least 20 m" as a bound on T. I did not use a range (distance) bound.
- "Until the midpoint" includes the midpoint node.
- The pass-by comes from the default terminal state, so there is no extra constraint for it.
- The constraint is convex and is enforced at the nodes only. The between-node figure shows the coast, and I did not add a between-node check.
- Tolerance is 1 mm on the 20 m limit.

**Files:** in `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_behind_20m_then_pass/`: the SCP constraint file, validation, plotting, plot config, `case_params.json`, and `README.md`. I did not commit anything.
```

`constraint_candidate_template_chaser_behind_20m_then_pass.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Constraint: the chaser stays at least `behind_min_m` behind the target (along-track, -T side)
at every node from step 0 up to and including the trajectory midpoint node. After the midpoint
there is no keep-behind requirement; the terminal state (default [0, 100, 0, 0, 0, 0] m) puts
the chaser ahead of the target, i.e. a pass-by.

RTN form (target at origin): T <= -behind_min_m for t in [0, mid], mid = round(midpoint_frac * (n_time - 1)).
Convex (a half-space), enforced exactly at the nodes.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        behind_m = float(p.get("behind_min_m", 20.0))
        mid = int(round(float(p.get("midpoint_frac", 0.5)) * (self.n_time - 1)))
        return [
            {
                "type": "convex",
                "label": "behind_target_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": mid, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -behind_m],
            },
        ]

```

`validation_chaser_behind_20m_then_pass.py`:

```python
"""Validation: one check per constraint, on the same nodes and quantity as the constraint.

- behind_target_until_midpoint: along-track T <= -behind_min_m at nodes 0..mid (inclusive).
- passes_target_after_midpoint: after mid, the chaser reaches T > 0 (ahead of the target) at some node.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    behind_m = float(p.get("behind_min_m", 20.0))
    mid = int(round(float(p.get("midpoint_frac", 0.5)) * (ctx.n_time - 1)))
    checks = []

    along = ctx.pos[:, 1]  # RTN T component [m]
    window = np.arange(0, mid + 1)
    checks.append(threshold_check("behind_target_until_midpoint", along, -behind_m, kind="max",
                                  tol=1e-3, active=window, units="m"))

    after = np.arange(mid + 1, ctx.n_time)
    if after.size:
        worst_local = int(np.argmax(along[after]))
        best = float(along[after][worst_local])
        checks.append(make_check("passes_target_after_midpoint", passed=bool(best > 0.0), value=best,
                                 limit=0.0, tol=1e-3, worst_index=int(after[worst_local]), units="m",
                                 detail="max along-track T after midpoint must exceed 0 (passed ahead of target)"))
    else:
        checks.append(make_check("passes_target_after_midpoint", passed=False,
                                 detail="no steps after midpoint"))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I created the `cone20_behind_dock` scenario in create-new mode. Its final run passes every check, and the chaser approaches from 100 m behind and docks with the target.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/cone20_behind_dock/runs/cone20_behind_do-232cb1b9/2/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cone20_behind_dock-runs-cone20_behind_do-232cb1b9-2/dashboard.html`
**Solve:** optimal, 5 SCP iterations. **Validation: PASS.**

**Checks as printed**
- `behind_cone_excess`: worst −6.5e-07 m at step 73 (limit 0, tol 1e-3 m): **ok**
- `behind_cone_excess_between_nodes`: 0.0133 m max on coast samples (informational, not counted): the convex constraint is only enforced at nodes, so the coasts drift slightly outside the cone
- `scenario_keep_out`: worst 5.01 m at step 59 (limit 5 m): **ok**
- `docks_at_end_not_early`: 0 early-docked nodes: **ok**
- `scenario_keep_out_between_nodes` (runner's informational check): ok

**Constraint math (RTN, target at origin, every node t = 0..n_time−1)**

sqrt(R² + N²) ≤ tan(20°) · (−T)

This is a second-order cone with apex at the target and axis −T, so it is convex and enforced exactly at the nodes.

**Parameters and assumptions**
- `cone_half_angle_deg` = 20 is the only parameter; the cone is active over the whole trajectory (trigger `always`).
- `initial_state_roe` kept at the default [0, −100, 0, 0, 0, 0] (about 100 m behind the target along −T), which lies inside the cone.
- `default_final_state_roe` changed from the pass-by [0, 100, 0, 0, 0, 0] to the target [0, 0, 0, 0, 0, 0], because the requirement says the chaser docks.
- The cone is enforced only at nodes; coast excursions are reported informationally rather than constrained, since I chose the convex form.

**What the trajectory does:** the chaser moves along −T and its off-axis angle stays at or below 20°. From about step 62 onward (about 2.6 m from the target) the cone is binding, and the angle sits at exactly 20° until the chaser reaches the target at step 73. The chaser does not dock early.

**Run history:** the first `--final` run (folder `1`) passed validation but crashed while printing the summary. The cause was my informational between-nodes check, which reported a coast-sample index that the runner read as a node index. I changed that check to report only the worst value and re-ran; run `2` is the final run. Run `1` is kept as the record.

**Files** (all in `OCP Gen Results/rpod-constraint-integration/scenarios/cone20_behind_dock/`): `constraint_candidate_template_cone20_behind_dock.py`, `validation_cone20_behind_dock.py`, `plotting_cone20_behind_dock.py`, `plot_config_cone20_behind_dock.py`, `case_params.json`, `README.md`, and `final_run.json`. No git commands were run, and nothing was committed.
```

`constraint_candidate_template_cone20_behind_dock.py`:

```python
"""Scenario SCP file: the chaser stays inside a 20 deg cone behind the target for the whole trajectory.

Cone: apex at the target, axis along -T (behind the target, opposite the velocity direction),
half-angle 20 deg. In RTN (position r = [R, T, N], target at origin):
    sqrt(R^2 + N^2) <= tan(20 deg) * (-T)     for every node t
This is a second-order cone (convex), enforced exactly at the nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 20.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))

        return [
            {
                "type": "convex",
                "label": "behind_cone",
                "trigger_condition": {"type": "always"},
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]]))
                    <= tan_half * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
        ]

```

`validation_cone20_behind_dock.py`:

```python
"""Validation: the behind-cone requirement, checked on the same quantity as the constraint.

excess = hypot(R, N) - tan(half_angle) * (-T)   [m]; inside the cone when excess <= 0.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("cone_half_angle_deg", 20.0))
    tan_half = float(np.tan(np.deg2rad(half_angle_deg)))

    def excess(pos):
        return np.hypot(pos[:, 0], pos[:, 2]) - tan_half * (-pos[:, 1])

    checks = []
    # Node check over the whole trajectory (the constraint is active at every node).
    checks.append(threshold_check("behind_cone_excess", excess(ctx.pos), 0.0, kind="max", tol=1e-3,
                                  units="m"))

    # Informational: the cone between nodes (the convex constraint does not enforce it there).
    # Coast samples are 50 per interval, so their index is not a node index: report the worst value only.
    coast_pos = getattr(ctx, "coast_pos", None)
    if coast_pos is not None and len(coast_pos) > 0:
        worst = float(np.max(excess(coast_pos)))
        checks.append(make_check("behind_cone_excess_between_nodes", worst <= 1e-3, value=worst, limit=0.0,
                                 tol=1e-3, units="m", informational=True,
                                 detail="max over coast samples (not node-indexed)"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `midpoint_waypoint_behind_below` passes all checks, and its run is marked final.

**Result:** solve optimal (9 iterations), validation PASS.
- `midpoint_waypoint_within_1m`: worst 0.999993 m at step 37 (13761 s), limit 1 m, tol 1e-3. The constraint is active at the limit, as expected.
- `passes_target_after_midpoint`: T at the waypoint is −19.075 m, and the first node with T ≥ 0 after it is step 41 (T = 2.394 m).
- `scenario_keep_out`: worst 5.035 m at step 45, limit 5 m. This is the runtime's scenario-wide check and passes.
- `scenario_keep_out_between_nodes` (informational, not counted): 0.00127 at step 44. This is a 1.3 mm positive value on the coast, inside the runtime's own keep-out; I left it as the runtime reports it.

**Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_waypoint_behind_below/runs/midpoint_waypoint_behind_below-e6a14d06/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_waypoint_behind_below-runs-midpoint_waypoint_behind_below-e6a14d06-1/dashboard.html`

The R–T plot shows the chaser passing through the waypoint marker at (T, R) = (−20, −10) and then crossing the target.

**Files written** (in `scenarios/midpoint_waypoint_behind_below/`): the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`.

**Assumptions I made:**
- **"Below"** is −R (toward Earth), and **"behind"** is −T (trailing along-track). The waypoint centre is therefore [R, T, N] = [−10, −20, 0] m. If you meant a different axis, change `waypoint_R_m`, `waypoint_T_m` and `waypoint_N_m`.
- **"Midpoint of the trajectory"** is node `round(0.5·(n_time−1))`, which is step 37 here.
- **"Within 1 m"** is a convex ball constraint on that single node. It is enforced exactly at the node and is not enforced along the coast between nodes.
- **"Passes by the target"** is checked as the along-track coordinate crossing zero at some node after the waypoint. The terminal state is the default pass-by `[0, 100, 0, 0, 0, 0]`, which I kept unchanged.
- **Tolerance** is 1 mm, chosen before running.
- **Initial state** is the default `[0, −100, 0, 0, 0, 0]`.
- **Scenario-wide keep-out** is unchanged at 5 m until 80% of the trajectory. The waypoint is about 22.4 m from the target, so it does not conflict with that keep-out.

I did not use git in this run.
```

`constraint_candidate_template_midpoint_waypoint_behind_below.py`:

```python
"""Scenario SCP file: midpoint waypoint 1 m around a point 20 m behind and 10 m below the target.

RTN frame, target at the origin: R radial (away from Earth), T along-track, N orbit normal.
"Below" is -R and "behind" is -T, so the waypoint centre is [R, T, N] = [-10, -20, 0] m.
The chaser must be within `waypoint_radius_m` of that point at the midpoint node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _waypoint_index(n_time, p):
    return int(round(float(p.get("waypoint_frac", 0.5)) * (n_time - 1)))


def _waypoint_center(p):
    return np.array([
        float(p.get("waypoint_R_m", -10.0)),
        float(p.get("waypoint_T_m", -20.0)),
        float(p.get("waypoint_N_m", 0.0)),
    ])


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        mid = _waypoint_index(self.n_time, p)
        center = _waypoint_center(p)
        radius = float(p.get("waypoint_radius_m", 1.0))
        return [
            {
                # Staying inside a ball is convex: enforced exactly at the midpoint node.
                "type": "convex",
                "label": "midpoint_waypoint_within_1m",
                "trigger_condition": {"type": "indices", "indices": [mid]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center) <= radius],
            },
        ]

```

`validation_midpoint_waypoint_behind_below.py`:

```python
"""Validation: midpoint waypoint within 1 m, and the chaser passes the target after it."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    mid = int(round(float(p.get("waypoint_frac", 0.5)) * (ctx.n_time - 1)))
    center = np.array([
        float(p.get("waypoint_R_m", -10.0)),
        float(p.get("waypoint_T_m", -20.0)),
        float(p.get("waypoint_N_m", 0.0)),
    ])
    radius = float(p.get("waypoint_radius_m", 1.0))
    tol = float(p.get("waypoint_tol_m", 1e-3))

    checks = []

    dist = np.linalg.norm(ctx.pos - center, axis=1)
    checks.append(threshold_check(
        "midpoint_waypoint_within_1m", dist, radius, kind="max", tol=tol,
        active=np.array([mid]), units="m"))

    # Pass-by: before the waypoint the chaser is behind the target (T < 0); after it, the
    # along-track coordinate crosses the target (T >= 0) at some node.
    T = ctx.pos[:, 1]
    after = np.arange(mid + 1, ctx.n_time)
    crosses = bool(T[mid] < 0.0 and np.any(T[after] >= 0.0))
    if crosses:
        k = int(after[np.argmax(T[after] >= 0.0)])
        detail = f"T[{mid}]={T[mid]:.3f} m, first node with T>=0 after waypoint is {k} (T={T[k]:.3f} m)"
    else:
        detail = f"T[{mid}]={T[mid]:.3f} m; no node after the waypoint reaches T>=0"
    checks.append(make_check("passes_target_after_midpoint", crosses, detail=detail))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
