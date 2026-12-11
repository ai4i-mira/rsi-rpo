# Report

4 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

- T05 (approach cone): missed by 3.89 m

Agent's final message:

```
The scenario passes. The final run is `tumbling_sphere15_cone10_dock-6bfb89c4/t-0e2ef4`, solve `optimal_inaccurate`, validation PASS. It is marked final and its dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tumbling_sphere15_cone10_dock-runs-tumbling_sphere15_cone10_dock-6bfb89c4-t-0e2ef4/dashboard.html`.

**Final run checks**
- Outside the 15 m sphere at every node up to the entry node: min 15.008 m. Along the coasts too, the minimum is 15.001 m (informational).
- Final approach inside the 10° cone from behind: max excess 6e-7 m (tolerance 1e-3).
- Entry: the first node inside 15 m is node 71, 18.6 min before contact (requirement: no earlier than 30 min).
- Docking: the chaser reaches the target at node 73 and does not dock early.
- Scenario-wide keep-out: passes.

**What I built**
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_sphere15_cone10_dock/`, mode create-new.
- Time grid: 75 nodes over five orbits, contact at the last node (27523 s). The entry node is node 70, the first node at or after contact − 30 min.
- Keep-out: non-convex, |r| ≥ 15 m on nodes 0–70. Including node 70 also keeps the coast into it outside the sphere.
- Cone: convex, applied from node 70 to the dock. The axis is −T (behind the target along-track), half-angle 10°.
- Dock: the terminal state is `[0,0,0,0,0,0]`, changed from the default pass-by per the skill's guidance.
- Initial state: default, 100 m behind the target.

**Decisions you should check**
1. **Added constraint, not requested.** `entry_node_standoff_on_axis` requires −T ≥ 15 m at node 70. With the keep-out and cone both active, the solver ended with the chaser inside the sphere at node 70 and never converged. A diagnose run showed that each constraint is feasible alone, and only the pair failed. The standoff is a conservative convex restriction, which the skill allows. It is stricter than requested, so it is the one place where the solved trajectory is more constrained than the requirement. If you want the bare requirement, this needs a different solver setup, which is out of scope here.
2. **Appendage sphere** is modelled as a 15 m keep-out around the target's centre. The tumbling itself is not modelled, since the dynamics are relative-motion only.
3. **"From behind"** means the −T side, and "contact" means the final node.

**Runs and fixes along the way**
- `cone10-entry30` and `validator-cone-form` failed with the keep-out violated at node 70. The first also crashed the summary printer because my coast check passed sample indices as node indices. I fixed that check.
- The cone check was rewritten in constraint form (metres), since an arctan at the dock is meaningless.
- `--diagnose` was run once. Its output is in `diagnose.json` in the scenario folder.
- Failed runs are kept in `runs/`, as the skill requires.

Nothing is committed, and git was not used in this run.
```

`constraint_candidate_template_tumbling_sphere15_cone10_dock.py`:

```python
"""Scenario SCP file: tumbling-target docking with a 15 m appendage sphere and a 10 deg approach cone.

Constraints:
  1. keep_out_sphere_before_final_approach (non-convex): the chaser stays at least `keep_out_radius_m`
     from the target at every node up to and including k_enter, the first node at or after
     contact - entry_lead_sec. Including k_enter also covers the coast k_enter-1 -> k_enter, so the
     sphere cannot be entered before contact - entry_lead_sec, even between nodes.
  2. final_approach_cone_from_behind (convex): from k_enter to the dock, the chaser lies inside a cone
     with apex at the target, axis -T (behind the target along-track), half-angle `cone_half_angle_deg`.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def final_approach_start(tvec_sec, entry_lead_sec):
    """First node at or after contact - entry_lead_sec (contact = last node)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    return int(np.flatnonzero(tvec >= tvec[-1] - entry_lead_sec)[0])


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_ko = float(p.get("keep_out_radius_m", 15.0))
        half_angle = float(p.get("cone_half_angle_deg", 10.0))
        lead = float(p.get("entry_lead_sec", 1800.0))

        k_enter = final_approach_start(self.tvec_sec, lead)
        outside = list(range(0, k_enter + 1))
        approach = list(range(k_enter, self.n_time))
        tan_half = np.tan(np.deg2rad(half_angle))

        return [
            {
                "type": "non-convex",
                "label": "keep_out_sphere_before_final_approach",
                "trigger_condition": {"type": "indices", "indices": outside},
                # feasible when <= 0: r_ko - |r| <= 0 means the chaser is at least r_ko away
                "row_func": lambda z_row, psi_row: r_ko - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "final_approach_cone_from_behind",
                "trigger_condition": {"type": "indices", "indices": approach},
                # off-axis (R, N) distance <= tan(half) * distance behind the target (-T)
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]]))
                    <= tan_half * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
            {
                # Conservative convex restriction at the entry node: on the cone axis at least r_ko behind
                # the target. It implies |r| >= r_ko at node k, so the sphere is cleared at the entry node
                # without the non-convex solve having to find it. Added by the scenario, not requested.
                "type": "convex",
                "label": "entry_node_standoff_on_axis",
                "trigger_condition": {"type": "indices", "indices": [k_enter]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= r_ko],
            },
        ]

```

`validation_tumbling_sphere15_cone10_dock.py`:

```python
"""Validation: one check per requested constraint, plus the entry-time requirement checked on the coasts."""
import numpy as np

from validation_tools import make_check, threshold_check


def final_approach_start(tvec_sec, entry_lead_sec):
    tvec = np.asarray(tvec_sec, dtype=float)
    return int(np.flatnonzero(tvec >= tvec[-1] - entry_lead_sec)[0])


def run_all_validations(ctx):
    p = ctx.params
    r_ko = float(p.get("keep_out_radius_m", 15.0))
    half_angle = float(p.get("cone_half_angle_deg", 10.0))
    lead = float(p.get("entry_lead_sec", 1800.0))
    contact = float(ctx.tvec_sec[-1])
    k_enter = final_approach_start(ctx.tvec_sec, lead)

    pos = ctx.pos
    rng = np.linalg.norm(pos, axis=1)
    checks = []

    # 1. Outside the 15 m sphere at every node up to the final-approach start (matches the constraint).
    outside_nodes = np.arange(0, k_enter + 1)
    checks.append(threshold_check("range_outside_15m_before_final_approach", rng, r_ko, kind="min",
                                  tol=1e-3, active=outside_nodes, units="m"))

    # 2. Same keep-out on the coast samples before contact - lead: the sphere is not entered early between nodes.
    coast_t = np.asarray(ctx.coast_t, dtype=float)
    coast_rng = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    early_coast = coast_t < contact - lead
    worst_coast = float(coast_rng[early_coast].min()) if early_coast.any() else None
    checks.append(make_check("range_outside_15m_coast_before_entry_window",
                             worst_coast is None or worst_coast >= r_ko - 1e-3,
                             value=worst_coast, limit=r_ko, tol=1e-3, units="m", informational=True,
                             detail="minimum range over coast samples before contact - lead (samples, not nodes)"))

    # 3. Final approach inside the cone from behind, in the constraint's own form:
    #    off-axis (R, N) distance - tan(half) * distance behind the target (-T) <= 0 [m].
    #    An angle is ill-defined at the dock (both terms ~0), so the check uses the constraint form.
    off_axis = np.hypot(pos[:, 0], pos[:, 2])
    behind = -pos[:, 1]
    cone_excess = off_axis - np.tan(np.deg2rad(half_angle)) * behind
    approach_nodes = np.arange(k_enter, ctx.n_time)
    checks.append(threshold_check("final_approach_cone_excess", cone_excess, 0.0, kind="max",
                                  tol=1e-3, active=approach_nodes, units="m",
                                  ))

    # 3b. Entry-node standoff on the cone axis (added restriction): -T >= r_ko at node k_enter.
    checks.append(threshold_check("entry_node_standoff_on_axis", -pos[:, 1], r_ko, kind="min",
                                  tol=1e-3, active=np.array([k_enter]), units="m"))

    # 4. Report when the chaser first enters the sphere (the entry-time requirement, as realised).
    inside = np.flatnonzero(rng < r_ko)
    if inside.size:
        first = int(inside[0])
        t_first = float(ctx.tvec_sec[first])
        entry_ok = t_first >= contact - lead - 1e-6
        detail = f"first node inside {r_ko:g} m is {first} at {t_first:.0f} s; contact at {contact:.0f} s"
    else:
        first, t_first = None, None
        entry_ok = True
        detail = "chaser never enters the sphere"
    checks.append(make_check("sphere_entry_not_earlier_than_lead", entry_ok,
                             value=(contact - t_first) / 60.0 if t_first is not None else None,
                             limit=lead / 60.0, tol=1e-6, worst_index=first, units="min before contact",
                             detail=detail))
    return checks

```

## Run 2

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 64.6 mm/s

Agent's final message:

```
The docking plan is not feasible as specified. The speed limit fails in the final run, and the diagnosis points to a conflict in the requirement, not a bug in my scenario code.

**What I built.** The scenario `docking_speed_limit_20m` is in `OCP Gen Results/rpod-constraint-integration/scenarios/`. It has create-new mode, since no source scenario was given.

- **Constraint:** inside 20 m of the target, the relative speed (RTN velocity magnitude) must not exceed 2.5 mm/s (15 cm/min). I wrote it as a non-convex row, enforced at the nodes and along the coasts between burns, with a 0.05 mm/s enforcement margin.
- **Docking:** the final state is set to zero (dock with the target), and the initial state stays at the default 100 m behind.

**Result.** The final run is `runs/docking_speed_limit_20m-429c5b02/2`, marked final, and its validation is FAIL.
- The solver stops with `max_w` after 35 iterations, with the non-convex slack stuck near 1.6.
- The speed check fails with a worst value of 67 mm/s at step 69, against the 2.5 mm/s limit.
- `--diagnose` shows the speed constraint alone fails the same way, and the baseline without it fails the same check. So the constraint is binding and cannot be met.
- `scenario_keep_out` and `docks_at_end_not_early` pass.

**Likely cause (my reasoning, not tested).** At 20 m the gravity gradient gives roughly 7×10⁻⁵ m/s² of relative acceleration. Over a burn interval of about 370 s, that builds up to about 2.6 cm/s, which is far above the cap. Thrust only happens at burn nodes, so the speed cannot stay under 2.5 mm/s along the coasts. A node-only version of the cap might be feasible, but I did not test it.

**Decisions I made.**
- Relative speed is the RTN velocity magnitude.
- "Plan the docking" means the trajectory ends docked.
- I kept coast enforcement. Turning it off would weaken the requirement, so I did not.

**Options, not applied.** I need you to choose which physical meaning you want:
1. Enforce the cap at the burn nodes only (`"coast": False`). I'd suggest this if the mechanism only sees speed at burn instants.
2. Enforce the cap only over the final approach window.
3. Keep the continuous cap and change the runtime or burn grid, which is outside this scenario.

**Other notes.**
- My first run crashed in the summary on a coast-check index bug in my validator. I fixed it, re-ran, and the crashed run stays in the run history.
- The dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_speed_limit_20m-runs-docking_speed_limit_20m-429c5b02-2/dashboard.html`.
- I did not use git, and nothing is committed.
```

`constraint_candidate_template_docking_speed_limit_20m.py`:

```python
"""Scenario SCP file: docking speed limit inside the docking range.

Requirement: inside dock_range_m (20 m) of the target, the relative speed (RTN velocity
magnitude) must not exceed max_speed_inside_mps (2.5 mm/s = 15 cm/min).

Feasible set = { ||r|| >= R  or  ||v|| <= v_max }, which is not convex, so it is a row_func.
Dimensionless form (positive = violated, feasible when <= 0):
    h = min( ||v|| / v_enf - 1 , (R - ||r||) / R )
h > 0 only when the chaser is inside R AND faster than v_enf. v_enf is the requested limit
minus a small margin (enforce_margin_mps), because non-convex constraints are enforced softly.
The runtime also enforces this along every coast between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_dock = float(p.get("dock_range_m", 20.0))
        v_req = float(p.get("max_speed_inside_mps", 0.0025))
        v_enf = v_req - float(p.get("enforce_margin_mps", 5e-5))

        def docking_speed_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            rng = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            spd = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-8)
            return jnp.minimum(spd / v_enf - 1.0, (r_dock - rng) / r_dock)

        return [{
            "type": "non-convex",
            "label": "docking_speed_limit_20m",
            "trigger_condition": {"type": "always"},
            "row_func": docking_speed_row,
            "tol": 1e-3,  # dimensionless row: 0.1 % of the speed limit
        }]

```

`validation_docking_speed_limit_20m.py`:

```python
"""Validation: relative speed inside the docking range, judged at the nodes.

Same quantity and same condition as the constraint: speed = |RTN velocity|, active where
range = |RTN position| < dock_range_m. The coast samples are reported for information only.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_dock = float(p.get("dock_range_m", 20.0))
    v_req = float(p.get("max_speed_inside_mps", 0.0025))
    tol = 1e-6  # m/s

    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    inside = np.flatnonzero(rng < r_dock)

    checks = [
        threshold_check("docking_speed_inside_20m", speed, v_req, kind="max", tol=tol,
                        active=inside, units="m/s",
                        detail=f"nodes with range < {r_dock:g} m: {inside.size}"),
    ]

    if hasattr(ctx, "coast_pos") and hasattr(ctx, "coast_vel"):
        c_rng = np.linalg.norm(ctx.coast_pos, axis=1)
        c_spd = np.linalg.norm(ctx.coast_vel, axis=1)
        c_inside = c_rng < r_dock
        # Coast samples are not nodes, so the runner cannot map their index to a time: report the worst value only.
        worst_c = float(np.max(c_spd[c_inside])) if np.any(c_inside) else 0.0
        checks.append(make_check("docking_speed_inside_20m_coast", worst_c <= v_req + tol, value=worst_c,
                                 limit=v_req, tol=tol, units="m/s", informational=True,
                                 detail=f"coast samples between nodes inside {r_dock:g} m: {int(np.sum(c_inside))} (informational)"))

    return checks

```

## Run 3

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.285 deg

Agent's final message:

```
The scenario does not pass. The solver stops with `stopped_unbounded`, and the cone check fails by 6.4 cm at step 63. The docking check passes.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_ahead_cone_50m/runs/dock_ahead_cone-44876abf/validator-fix/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_ahead_cone_50m-runs-dock_ahead_cone-44876abf-validator-fix/dashboard.html`

**Checks, as printed for the final run:**
- `[FAIL] ahead_cone_within_50m`: worst 0.0642 m at step 63 (limit 0, tol 0.001 m). 17 nodes are within 50 m.
- `[ok] docked_at_end`: worst 8.2e-5 m (limit 0.001 m).
- `[ok] scenario_keep_out`: worst 32.5 m (limit 5 m).
- `[ok] docks_at_end_not_early`: 0 early-docking nodes.
- `[info] ahead_cone_within_50m_between_nodes`: worst 0.117 m. Informational only.
- `[info] scenario_keep_out_between_nodes`: worst -27.8. Informational only.

**Diagnosis (`diagnose.json`):** The cone constraint alone causes the failure. Solving with the cone only gives `stopped_unbounded`. Solving with no scenario constraints is `optimal`, but that trajectory fails the cone check. The solver log shows slack that stays large and CLARABEL and ECOS both erroring by iteration 7. I did not find a conflict with another constraint. The likely cause is that the cone is a non-convex `min(50 − r, cone excess)` row, which the SCP struggles to converge on. I did not change the formulation or the solver settings, because the guardrails say not to change the requirement's meaning or the runtime to force a solve. Next step is for you to decide whether to change the formulation, for example by smoothing the union or relaxing its coast enforcement.

**What I built:**
- **Constraint:** within 50 m of the target, `sqrt(R²+N²) − tan(35°)·T ≤ 0`, the cone with apex at the target and axis +T. It is written as one non-convex row, `min(50 − r, cone excess)`, which means "outside 50 m or inside the cone". It is enforced at nodes and between nodes.
- **Docking:** the final state is set to the target, `[0,0,0,0,0,0]`, instead of the pass-by default.

**Assumptions I chose:**
- Initial state is the default `[0, −100, 0, 0, 0, 0]`, because the request gives no other start.
- "Within 50 m" is strict (`r < 50 m`).
- Validation tolerance is 1 mm.
- The dock is only at the final node, so early docking is not allowed. The 5 m scenario-wide keep-out is unchanged.

**Run history:** There are two runs. Run `1` came first and crashed in the summary printer because my informational coast check passed coast-sample indices. I removed that check (the runner already reports between-node behaviour), then re-ran as `validator-fix`, which is marked final. Run `1` is kept as the history, and `diagnose.json` is alongside them. I did not commit anything.
```

`constraint_candidate_template_dock_ahead_cone_50m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Constraint: within 50 m of the target, the chaser must lie inside a 35 degree cone whose apex is
the target and whose axis is the +T (along-track) direction.

Math (RTN, target at origin, r = |[R, T, N]|):
    feasible  <=>  r >= 50 m   OR   sqrt(R^2 + N^2) - tan(35 deg) * T <= 0
    row_func  = min(50 - r, sqrt(R^2 + N^2) - tan(35 deg) * T)     (feasible when <= 0)

"Inside the cone or outside the 50 m sphere" is a union of sets, so the constraint is
non-convex and is enforced through a row_func (also between nodes, on the coasts).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cone_deg = float(p.get("cone_half_angle_deg", 35.0))
        range_m = float(p.get("cone_range_m", 50.0))
        tan_a = float(np.tan(np.deg2rad(cone_deg)))
        nx = self.nx

        def ahead_cone_or_far(z_row, psi_row):
            rtn = (psi_row @ z_row[:nx])[:3]
            r = jnp.sqrt(jnp.sum(rtn ** 2) + 1e-8)
            off_axis = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8)
            cone_excess = off_axis - tan_a * rtn[1]  # <= 0 inside the +T cone
            return jnp.minimum(range_m - r, cone_excess)

        return [
            {
                "type": "non-convex",
                "label": "ahead_cone_within_50m",
                "trigger_condition": {"type": "always"},
                "row_func": ahead_cone_or_far,
            }
        ]

```

`validation_dock_ahead_cone_50m.py`:

```python
"""Validation for dock_ahead_cone_50m: one check per requested constraint, plus the docking outcome.

Check: at every node within 50 m of the target, sqrt(R^2 + N^2) - tan(35 deg) * T <= tol [m].
A coast-sample version (informational) reports the same rule between nodes.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cone_deg = float(p.get("cone_half_angle_deg", 35.0))
    range_m = float(p.get("cone_range_m", 50.0))
    tol = float(p.get("cone_tol_m", 1e-3))
    tan_a = np.tan(np.deg2rad(cone_deg))

    checks = []

    pos = np.asarray(ctx.pos)
    rng = np.linalg.norm(pos, axis=1)
    excess = np.hypot(pos[:, 0], pos[:, 2]) - tan_a * pos[:, 1]  # <= 0 inside the +T cone
    active = np.flatnonzero(rng < range_m)
    checks.append(threshold_check(
        "ahead_cone_within_50m", excess, 0.0, kind="max", tol=tol,
        active=active, units="m",
        detail=f"nodes within {range_m:g} m of target: {active.size}; cone half-angle {cone_deg:g} deg, +T axis",
    ))

    # Between-node behaviour is reported by the runner's automatic informational check
    # (ahead_cone_within_50m_between_nodes); coast samples are not indexed as nodes here.

    final_range = float(rng[-1])
    checks.append(make_check(
        "docked_at_end", passed=bool(final_range <= tol), value=final_range, limit=tol, tol=0.0, units="m",
        detail="final node is at the target (docking)",
    ))

    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.0298 m

Agent's final message:

```
The scenario ran but **FAILS**. The solver stopped as `stopped_unbounded` and the near-target axis-offset check was violated, so I did not reach a passing result.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_cylinder_10m/`)
- **Final state:** the target, `[0,0,0,0,0,0]`, so the chaser docks. The start stays the default `[0,-100,0,0,0,0]`, about 100 m behind along -T.
- **Constraint 1, `near_axis_offset_limit`:** inside 10 m, √(R²+N²) ≤ 0.5 m. Written as the non-convex row `min(10 − ‖r‖, √(R²+N²) − 0.5) ≤ 0`.
- **Constraint 2, `near_approach_from_behind`:** inside 10 m, T ≤ 0, so the chaser stays on the behind side. Written as `min(10 − ‖r‖, T) ≤ 0`.
- Parameters are in `case_params.json`: 10 m range, 0.5 m limit, 1 mm validation tolerance.

**Assumptions I made, since no one was available to ask**
- I read "radial and cross-track offsets limited to 0.5 m from the along-track axis" as one combined distance, a cylinder around the T axis, not two separate box limits.
- I read "from behind" as T ≤ 0 while within 10 m. This is an addition beyond the literal cylinder rule, so it is the easiest thing to drop if you disagree.

**Result of the final run** (`runs/dock_behind_cylinder_10m-524f2c2e/1`, marked final)
- Solve status: `stopped_unbounded` after 9 iterations. CLARABEL and ECOS both returned solver errors in most iterations.
- `near_axis_offset_limit`: **FAIL**, worst 0.540 m at step 62 against the 0.5 m limit.
- `near_approach_from_behind`: pass.
- `scenario_keep_out`: pass (minimum 9.68 m, limit 5 m).
- `docks_at_end_not_early`: pass.

**Diagnosis** (`diagnose.json`)
- No scenario constraints: optimal, both near-target checks fail, as expected.
- Only the axis-offset constraint: hits max iterations, but its check passes.
- Only the from-behind constraint: optimal.
- Both together: unstable and stops as unbounded. The failure comes from the pair, not from either constraint alone.
- I did not change the requirement, its window, the tolerance, or the runtime to force a pass. The skill's rules allow at most two fix rounds on my own code, and the failure is a solver stability problem rather than a small miss a margin would fix.

**Options for whoever picks this up**
- Drop or relax "from behind" and see whether the axis-offset rule alone solves cleanly with the other checks.
- Set `"coast": false` on the two constraints to test whether between-node enforcement is the cause. This changes what is enforced, so it needs your approval.
- Treat the `stopped_unbounded` pattern as a runtime issue to investigate.

**Mistake:** while creating the files, one write landed outside the repository at `<worktrees>/siw/placeholder`. I deleted that file and its folder. Nothing else outside the repository was touched.

Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_cylinder_10m-runs-dock_behind_cylinder_10m-524f2c2e-1/dashboard.html`

I did not commit anything, since git was b
```

`constraint_candidate_template_dock_behind_cylinder_10m.py`:

```python
"""Scenario SCP file: docking from behind with a near-target axis-offset limit.

Requirement: dock with the target from behind. Whenever the chaser is within 10 m of the
target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Both constraints are non-convex: they only apply inside the 10 m sphere, so each is written
as a row_func that is feasible when <= 0:
    feasible  <=>  outside the near sphere  OR  the condition holds
    h = min(near_range - ||r||, condition_value)     (h <= 0 is feasible)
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
        NEAR_RANGE_M = float(p.get("near_range_m", 10.0))
        AXIS_OFFSET_M = float(p.get("axis_offset_limit_m", 0.5))

        def near_margin(z_row, psi_row):
            # Positive when the chaser is farther than NEAR_RANGE_M from the target.
            return NEAR_RANGE_M - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)

        def axis_offset_excess(z_row, psi_row):
            # Radial/cross-track distance from the along-track axis, minus the limit.
            rtn = psi_row @ z_row[:self.nx]
            return jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8) - AXIS_OFFSET_M

        def along_track_excess(z_row, psi_row):
            # Along-track coordinate T; positive means ahead of the target (not from behind).
            rtn = psi_row @ z_row[:self.nx]
            return rtn[1]

        return [
            {
                "type": "non-convex",
                "label": "near_axis_offset_limit",
                "trigger_condition": {"type": "always"},
                # Feasible when outside 10 m, or when the off-axis offset is <= 0.5 m.
                "row_func": lambda z_row, psi_row: jnp.minimum(
                    near_margin(z_row, psi_row), axis_offset_excess(z_row, psi_row)
                ),
            },
            {
                "type": "non-convex",
                "label": "near_approach_from_behind",
                "trigger_condition": {"type": "always"},
                # Feasible when outside 10 m, or when the chaser is on the behind side (T <= 0).
                "row_func": lambda z_row, psi_row: jnp.minimum(
                    near_margin(z_row, psi_row), along_track_excess(z_row, psi_row)
                ),
            },
        ]

```

`validation_dock_behind_cylinder_10m.py`:

```python
"""Validation for dock_behind_cylinder_10m: one check per requested constraint.

Judged at the nodes, on the same steps the constraints use (node range <= near_range_m).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    near_range = float(p.get("near_range_m", 10.0))
    axis_limit = float(p.get("axis_offset_limit_m", 0.5))
    tol = float(p.get("check_tol_m", 1e-3))

    rng = np.linalg.norm(ctx.pos, axis=1)
    near = np.flatnonzero(rng <= near_range)

    radial, along, cross = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    axis_offset = np.sqrt(radial ** 2 + cross ** 2)

    checks = []
    checks.append(threshold_check(
        "near_axis_offset_limit", axis_offset, axis_limit, kind="max", tol=tol,
        active=near, units="m"))
    checks.append(threshold_check(
        "near_approach_from_behind", along, 0.0, kind="max", tol=tol,
        active=near, units="m"))

    if near.size == 0:
        checks.append(make_check("near_window_reached", False, value=0, limit=None,
                                 detail="the chaser never came within the near range"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `ellipsoid_keepout_pass_by` is created, run, and marked final. Validation passes, and the solve is optimal in 24 iterations.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/ellipsoid_keepout_pass_by/runs/ellipsoid_keepout_pass_by-7292e2cf/3/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ellipsoid_keepout_pass_by-runs-ellipsoid_keepout_pass_by-7292e2cf-3/dashboard.html`

**Checks (run 3):**
- `ellipsoid_keep_out`: PASS. Worst −0.667 m at step 34 (limit 0, tol 0.001 m). The chaser is outside at every node.
- `ellipsoid_keep_out_coast`: PASS (informational). Worst +0.0001 m between nodes, within tol.
- `passes_target_along_track`: PASS. T goes from −100 m to +100 m.
- `ellipsoid_keep_out_between_nodes`: ok (informational), −/+0.0001 m.
- `scenario_keep_out_between_nodes`: ok (informational).
- `scenario_keep_out`: PASS. Minimum 17.6 m against the 5 m limit.
- `docks_at_end_not_early`: not triggered, since the chaser never docks.

The R-T section figure shows the chaser passing below the ellipse at about R = −20 m, outside it.

**Constraint math (RTN, target at origin, non-convex, active every node):**
- u = sin30°·R + cos30°·T (long axis, a = 40 m), v = cos30°·R − sin30°·T (b = 10 m), N (c = 10 m).
- Outside the ellipsoid: ‖M·r‖ ≥ 1, with M = [u/40; v/10; N/10].
- Row function: `10·(1 − ‖M·r‖)`, feasible when ≤ 0. It is also enforced along the coast between nodes.

**Parameters (`case_params.json`):** semi-axes 40/10/10 m, tilt 30°, validation tolerance 1 mm. The start and end states are the defaults, `[0,−100,0,0,0,0]` and `[0,100,0,0,0,0]`, so the pass is a full pass-by.

**Assumptions I chose (no user to ask):**
- The ellipsoid keep-out is active for the whole trajectory, not a window.
- The "passes the target" requirement is enforced by the default start and end states, plus the `passes_target_along_track` check. It is not a separate convex constraint.
- The runtime's dashboard cannot draw an ellipsoid, so `plot_config` has no region. The ellipse is drawn by `plot_constraint_visuals` as a clearance plot and an R-T section.

**Run history:**
- Run 1 (`runs/.../1`) failed validation because my validator had the sign flipped. The solve was fine. This was my bug, fixed in the validator and plot.
- Run 2 (`runs/.../2`) passed the node check but crashed while printing the summary, caused by my informational coast check.
- Run 3 is the final run. I kept runs 1 and 2 as history and did not delete them.

**Runtime issue (not patched, per the guardrails):** `run_scenario.py` `print_summary` (line 494) indexes node times with `worst_index`. Any check whose `worst_index` is a coast-sample index (such as the automatic `*_between_nodes` checks or a coast check) will crash the printer with an IndexError. The final marker and dashboards are written before that print, so the run record stays intact. My workaround was to report the coast worst time in `detail` instead of `worst_index`.
```

`constraint_candidate_template_ellipsoid_keepout_pass_by.py`:

```python
"""Scenario SCP file: keep-out ellipsoid around the target, chaser passes the target.

Keep-out ellipsoid centred on the target (RTN, target at origin):
    long semi-axis a along u = sin(tilt) R + cos(tilt) T   (tilted from along-track toward radial)
    semi-axis b along v = cos(tilt) R - sin(tilt) T        (in the R-T plane, perpendicular to u)
    semi-axis c along N
Outside the ellipsoid:  ||M r|| >= 1,  M = [u/a; v/b; N/c].
row_func (feasible when <= 0) is written as the clearance  scale * (1 - ||M r||)  with
scale = min(a, b, c) so its value is in metres (positive = violated, i.e. inside).
"""
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


def ellipsoid_matrix(p):
    """Rows of M in RTN: q = M @ r, with ||q|| = 1 on the ellipsoid surface."""
    a = float(p.get("ellipsoid_long_semi_axis_m", 40.0))
    b = float(p.get("ellipsoid_short_semi_axis_m", 10.0))
    c = float(p.get("ellipsoid_normal_semi_axis_m", 10.0))
    tilt = np.deg2rad(float(p.get("ellipsoid_tilt_deg", 30.0)))
    u = np.array([np.sin(tilt), np.cos(tilt), 0.0])   # (R, T, N)
    v = np.array([np.cos(tilt), -np.sin(tilt), 0.0])
    w = np.array([0.0, 0.0, 1.0])
    M = np.vstack([u / a, v / b, w / c])
    scale = min(a, b, c)
    return M, scale


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        M, scale = ellipsoid_matrix(p)
        M_j = jnp.asarray(M)

        def outside_ellipsoid(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            q = M_j @ rtn[:3]
            return scale * (1.0 - jnp.sqrt(jnp.sum(q ** 2) + 1e-8))

        return [
            {
                "type": "non-convex",
                "label": "ellipsoid_keep_out",
                "trigger_condition": {"type": "always"},
                "row_func": outside_ellipsoid,
            },
        ]

```

`validation_ellipsoid_keepout_pass_by.py`:

```python
"""Validation: chaser stays outside the tilted keep-out ellipsoid and passes the target.

Same geometry as constraint_candidate_template_ellipsoid_keepout_pass_by.py (ellipsoid_matrix).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _ellipsoid_matrix(p):
    a = float(p.get("ellipsoid_long_semi_axis_m", 40.0))
    b = float(p.get("ellipsoid_short_semi_axis_m", 10.0))
    c = float(p.get("ellipsoid_normal_semi_axis_m", 10.0))
    tilt = np.deg2rad(float(p.get("ellipsoid_tilt_deg", 30.0)))
    u = np.array([np.sin(tilt), np.cos(tilt), 0.0])
    v = np.array([np.cos(tilt), -np.sin(tilt), 0.0])
    w = np.array([0.0, 0.0, 1.0])
    return np.vstack([u / a, v / b, w / c]), min(a, b, c)


def _violation(points, M, scale):
    """The constraint's row value, scale * (1 - ||M r||): positive inside the ellipsoid (violated),
    negative outside (feasible). Same quantity as row_func in the constraint file."""
    q = points @ M.T
    return scale * (1.0 - np.linalg.norm(q, axis=1))


def run_all_validations(ctx):
    p = ctx.params
    M, scale = _ellipsoid_matrix(p)
    tol = float(p.get("ellipsoid_check_tol_m", 1e-3))
    checks = []

    # Keep-out at the nodes: the row value must be <= 0 (+ tol).
    checks.append(threshold_check("ellipsoid_keep_out", _violation(ctx.pos, M, scale), 0.0, kind="max",
                                  tol=tol, units="m"))

    # Same keep-out along the coast between nodes (informational; pass/fail is at the nodes).
    # Coast samples are not node indices, so the worst time is reported in the detail text instead
    # of worst_index (the runner maps worst_index onto node times).
    coast_vals = _violation(ctx.coast_pos, M, scale)
    k = int(np.argmax(coast_vals))
    worst_coast = float(coast_vals[k])
    checks.append(make_check("ellipsoid_keep_out_coast", worst_coast <= tol, value=worst_coast, limit=0.0,
                             tol=tol, units="m", informational=True,
                             detail=f"worst coast sample at {float(ctx.coast_t[k]):.0f} s"))

    # The chaser passes the target: along-track T goes from behind (<0) to ahead (>0).
    t_start, t_end = float(ctx.pos[0, 1]), float(ctx.pos[-1, 1])
    passed = bool(t_start < 0.0 < t_end)
    checks.append(make_check("passes_target_along_track", passed, value=t_end, limit=0.0, tol=0.0,
                             worst_index=int(ctx.n_time - 1), units="m",
                             detail=f"T start {t_start:.2f} m, T end {t_end:.2f} m (need start < 0 < end)"))
    return checks

```

## Run 6

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `dock_range_monotone_50m` is written and run. The final run (`runs/dock_range_monotone_50m-37088f61/2`) is marked final and **PASSES**: solve optimal in 3 iterations, every counted check PASS.

**Checks (all counted, all PASS)**
- `range_rate_product_inside_gate`: worst r·v = 2.7e-9 m²/s (limit 0, tol 1e-3).
- `range_step_inside_gate`: worst node-to-node range increase = 6.5e-10 m (tol 1e-3 m).
- `scenario_keep_out`: minimum 18.2 m (limit 5 m).
- `docks_at_end_not_early`: 0 early-docked nodes.
- Informational: `range_nonincreasing_inside_gate_between_nodes` worst -1.3e-16 (satisfied along the coasts).

**Trajectory check:** the chaser enters the 50 m gate at node 37, its range falls monotonically from about 51 m to 0 at node 73, and it docks at the end.

**Decisions I made (no one was available to ask)**
- **Mode:** `create-new`, label `dock_range_monotone_50m`. Scenario files are under `OCP Gen Results/rpod-constraint-integration/scenarios/dock_range_monotone_50m/`.
- **Constraint:** non-convex, one row per node: `min(r·v, 50 − ||r||) ≤ 0`. Inside 50 m this forces r·v ≤ 0, which is exactly "range non-increasing". Outside 50 m it is inactive. The runtime also enforces it along the coasts between nodes.
- **End state:** changed `default_final_state_roe` from the pass-by `[0,100,0,0,0,0]` to `[0,0,0,0,0,0]`, because the requirement says dock. Start stays at the default `[0,-100,0,0,0,0]`.
- **Parameters:** `entry_range_m` = 50, `range_rate_tol_m2ps` = 1e-3, `range_step_tol_m` = 1e-3. I chose the tolerances before seeing results and did not change them.
- **Mark-final:** the first run (`/1`) crashed in the runner's summary printer (details below). I fixed my scenario code and reran as `/2`, which is the final run.

**Runtime issue (not fixed, shared code):** an informational check whose `worst_index` refers to coast samples crashes `print_summary` in `run_scenario.py` (`IndexError: index 3699 ... size 75`). It indexes coast-sample positions into the 75 node times. I removed my coast-sample check from the scenario rather than patch `code/`. The crashed run `/1` stays on disk as the record.

**Not done:** nothing has been committed or pushed. Git is blocked in this run and you didn't ask for a commit.
```

`constraint_candidate_template_dock_range_monotone_50m.py`:

```python
"""Scenario SCP file: dock with the target; inside the entry gate the range never increases.

Requirement: once the chaser is within 50 m of the target, its range to the target must only
decrease until contact.

Math (RTN, target at origin, r = position, v = velocity):
    range = ||r||,  d(range^2)/dt = 2 r.v  ->  range non-increasing  <=>  r.v <= 0
    inside the gate (||r|| < 50 m) at node t:  r_t . v_t <= 0
    outside the gate: no requirement
Both cases in one non-convex row:  h = min(r.v, gate - ||r||) <= 0  (feasible when <= 0).
h > 0 only when ||r|| < gate AND r.v > 0, which is exactly the violation.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p.get("entry_range_m", 50.0))
        nx = self.nx

        def gated_range_rate(z_row, psi_row):
            rtn = psi_row @ z_row[:nx]
            pos = rtn[:3]
            vel = rtn[3:6]
            rng = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            return jnp.minimum(jnp.dot(pos, vel), gate - rng)

        return [
            {
                "type": "non-convex",
                "label": "range_nonincreasing_inside_gate",
                "trigger_condition": {"type": "always"},
                "row_func": gated_range_rate,
                "tol": float(p.get("range_rate_tol_m2ps", 1e-3)),
            },
        ]

```

`validation_dock_range_monotone_50m.py`:

```python
"""Validation: dock_range_monotone_50m.

Checks, over the nodes where the chaser is inside the entry gate (||r|| < gate):
  1. range_rate_product_inside_gate: r.v <= tol at each node (the constrained quantity).
  2. range_step_inside_gate: ||r|| at the next node <= ||r|| at this node + tol (node-to-node).
Every node t in 0..n_time-2 is a constraint row, matching the solver's rows. The between-node
(coast) behaviour is enforced and reported by the runtime (range_nonincreasing_inside_gate_between_nodes).
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("entry_range_m", 50.0))
    tol_rv = float(p.get("range_rate_tol_m2ps", 1e-3))
    tol_step = float(p.get("range_step_tol_m", 1e-3))

    rng = np.linalg.norm(ctx.pos, axis=1)
    rv = np.sum(ctx.pos * ctx.vel, axis=1)

    active = np.where(rng[:-1] < gate)[0]  # rows 0..n_time-2 inside the gate

    checks = []
    checks.append(threshold_check(
        "range_rate_product_inside_gate", rv[:-1], 0.0, kind="max", tol=tol_rv,
        active=active, units="m^2/s"))
    checks.append(threshold_check(
        "range_step_inside_gate", rng[1:] - rng[:-1], 0.0, kind="max", tol=tol_step,
        active=active, units="m"))

    return checks

```

## Run 7

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario solved to optimal in 5 iterations, and all checks pass. The run is marked final.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/burn_cooldown_43min_end_10m_behind/runs/burn_cooldown_43min_end_10m_behind-635e664b/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/burn_cooldown_43min_end_10m_behind-runs-burn_cooldown_43min_end_10m_behind-635e664b-1/dashboard.html`

**Checks, as printed by the runner:**
- `burn_cooldown_min_gap`: PASS. Minimum gap between burns is 2603.5 s at step 66, against a limit of 2580 s (43 min) with 1 s tolerance.
- `burn_off_slot_grid`: PASS. Worst off-grid action is 4.6e-14 m/s, against a limit of 0 with 1e-6 tolerance.
- `final_position_behind_target`: PASS. Final T is -10 m, against a target of -10 m with 0.1 m tolerance.
- `scenario_keep_out`: PASS. Closest approach at a node up to 80% of the trajectory is 19.76 m, against the 5 m limit.
- `scenario_keep_out_between_nodes`: informational only.
- `docks_at_end_not_early`: not triggered, since the chaser never docks.

The solution has six burns, at nodes 3, 10, 45, 59, 66 and 73 (0.82, 0.60, 0.18, 0.21, 0.72 and 0.31 mm/s). Consecutive gaps are 2603.5, 13017.5, 5207.0, 2603.5 and 2603.5 s, so every gap meets the 43-minute cooldown.

**Choices I made (no one was available to ask):**
- **Cooldown as a slot grid.** The cooldown is non-convex as stated, so I enforced it as a convex restriction. Burns are allowed only on nodes 3, 10, …, 73, spaced 7 nodes apart. At 371.9 s per node that is 43.4 minutes. The grid is anchored back from node n_time-2, following the skill's rule for slot grids. This is conservative: every schedule it allows meets the cooldown, but it excludes some schedules that would also meet it. If you wanted free burn timing, this constraint would need to be reformulated.
- **Cooldown reading.** I read "43 minutes to cool" as the gap between the start of one burn and the start of the next, measured at nodes.
- **Terminal state.** I set `default_final_state_roe` to `[0, -10, 0, 0, 0, 0]`. This follows the request's "10 m behind" and the -T convention used for the -100 m start. The run's terminal check confirms T = -10 m.
- **Tolerances.** Cooldown tolerance is 1 s. Terminal tolerance is 0.1 m. Burn-count threshold is 1e-4 m/s, and off-grid tolerance is 1e-6 m/s.

**Files:** the scenario folder contains the constraint file, validation, plotting, plot config, `case_params.json` and a README with the math. The solver's per-run files are under `runs/`.

I did not run `--diagnose`, because the first run passed. Nothing was committed, and git was not used.
```

`constraint_candidate_template_burn_cooldown_43min_end_10m_behind.py`:

```python
"""Scenario SCP file: burn cooldown of 43 minutes, terminal state 10 m behind the target.

Cooldown is enforced by restricting impulsive burns to a slot grid whose stride is the
smallest whole number of nodes spanning at least the cooldown. Any two burns on the grid are
therefore at least the cooldown apart. The grid is anchored backwards from node n_time-2.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def burn_slot_nodes(tvec_sec, n_time, cooldown_sec):
    """Burn slots: n_time-2, n_time-2-stride, ... down to 0 (ascending)."""
    dt = float(tvec_sec[1] - tvec_sec[0])
    stride = int(np.ceil(cooldown_sec / dt - 1e-9))
    return sorted(range(n_time - 2, -1, -stride))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_sec = 60.0 * float(p.get("burn_cooldown_min", 43.0))
        slots = burn_slot_nodes(self.tvec_sec, self.n_time, cooldown_sec)
        slot_set = set(slots)
        off_slots = [t for t in range(self.n_time) if t not in slot_set]

        return [
            {
                # Impulsive burns are allowed only on the slot grid, so consecutive burns
                # are at least `burn_cooldown_min` apart. Convex: zero action off the grid.
                "type": "convex",
                "label": "burn_cooldown_slot_grid",
                "trigger_condition": {"type": "indices", "indices": off_slots},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_burn_cooldown_43min_end_10m_behind.py`:

```python
"""Validation: burn cooldown (43 min between burns) and terminal position 10 m behind the target."""
import numpy as np

from validation_tools import make_check, threshold_check


def _slot_nodes(tvec_sec, n_time, cooldown_sec):
    dt = float(tvec_sec[1] - tvec_sec[0])
    stride = int(np.ceil(cooldown_sec / dt - 1e-9))
    return sorted(range(n_time - 2, -1, -stride))


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    cooldown_sec = 60.0 * float(p.get("burn_cooldown_min", 43.0))
    cooldown_tol = float(p.get("cooldown_tol_s", 1.0))
    burn_thr = float(p.get("burn_threshold_mps", 1e-4))
    offslot_tol = float(p.get("offslot_tol_mps", 1e-6))
    behind_m = float(p.get("final_behind_m", 10.0))
    terminal_tol = float(p.get("terminal_tol_m", 0.1))

    norms = np.linalg.norm(ctx.a, axis=1)

    # 1) Cooldown: every pair of consecutive burns is at least the cooldown apart.
    burn_nodes = np.flatnonzero(norms > burn_thr)
    if burn_nodes.size >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_nodes])
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        passed = min_gap >= cooldown_sec - cooldown_tol
        checks.append(make_check(
            "burn_cooldown_min_gap", passed, value=min_gap, limit=cooldown_sec, tol=cooldown_tol,
            worst_index=int(burn_nodes[k]), units="s",
            detail=f"minimum time between consecutive burns (burns counted above {burn_thr:g} m/s); "
                   f"requirement >= {cooldown_sec / 60:g} min after each burn",
        ))
    else:
        checks.append(make_check(
            "burn_cooldown_min_gap", True, value=None, limit=cooldown_sec, tol=cooldown_tol, units="s",
            detail=f"fewer than two burns above {burn_thr:g} m/s; no pair to space",
        ))

    # 2) Burns only on the slot grid (the constraint's own form, same index set).
    slots = _slot_nodes(ctx.tvec_sec, ctx.n_time, cooldown_sec)
    off = np.setdiff1d(np.arange(ctx.n_time), np.asarray(slots))
    checks.append(threshold_check(
        "burn_off_slot_grid", norms, 0.0, kind="max", tol=offslot_tol, active=off, units="m/s",
        detail=f"action must be zero off the slot grid (stride {slots[1] - slots[0]} nodes, "
               f"slots {slots[0]}..{slots[-1]})",
    ))

    # 3) Terminal position: T = -10 m (behind the target, along -T).
    t_final = float(ctx.rtn[-1, 1])
    checks.append(make_check(
        "final_position_behind_target", abs(t_final + behind_m) <= terminal_tol,
        value=t_final, limit=-behind_m, tol=terminal_tol, worst_index=int(ctx.n_time - 1), units="m",
        detail=f"along-track T at the last node should be -{behind_m:g} m (behind the target)",
    ))

    return checks

```

## Run 8

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
