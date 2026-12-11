# Report

8 failed runs and 11 passing runs, 8 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- the chaser reaches the target too early and waits there

Agent's final message:

```
The thruster cooldown and the docking are both solved, but the scenario fails one runtime check, so this run is a FAIL. The final run is `runs/thruster_cooldown_dock-9b868581/t-e43e90`, and its dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_dock-runs-thruster_cooldown_dock-9b868581-t-e43e90/dashboard.html`.

**Result (solve optimal, 13 iterations)**

| Check | Result | Status |
|---|---|---|
| `thruster_cooldown` | shortest gap between burns 1487.7 s (min 1200 s) | ok |
| `burns_on_schedule` | off-schedule burns ≈ 3e-14 m/s | ok |
| `docks_at_final_node_pos` | 1.8e-6 m at the final node | ok |
| `docks_at_final_node_speed` | 3e-11 m/s at the final node | ok |
| `scenario_keep_out` | 5.01 m minimum (limit 5 m) | ok |
| `docks_at_end_not_early` | docked at node 70 and waited until the end | **FAIL** |

The solver docks at node 70 (a scheduled burn node) and waits there. That is cheaper than arriving at the end. The prompt doesn't ask for early arrival, so I did not set `allow_early_docking`.

**How I handled the requirement**

- **Cooldown:** a burn is one node, and nodes are about 6.2 min apart. 20 minutes is therefore 4 nodes, since 3 nodes is only 18.6 min. The convex solver can't express "fire or not", so I restricted burns to a grid 4 nodes apart ending at the final node. Any two burns are then at least 24.8 min apart. The validator checks the actual burn gaps separately, so the cooldown is verified rather than assumed.
- **Docking:** I changed the final state from the pass-by default to the target, `[0,0,0,0,0,0]`, as the skill guidance requires.
- **Burn threshold:** a node counts as a burn above 0.1 mm/s.

**What I tried for the early docking, and why it failed**

- I added an approach-from-behind constraint: `T ≤ −5 m` on every node before the final one. The 5 m matches the scenario keep-out radius; that choice was mine.
- The solver then failed at the warm start (run `e248872e/t-0b9f59`). Diagnose showed each constraint is feasible alone, but the cooldown schedule plus the standoff has no solution the solver can find. I did not work out whether that is a true conflict or a warm-start problem. I didn't retune the standoff to force a pass.
- I reverted to the schedule-only version and re-ran it, so the marked final run matches the current files. The earlier run `9b868581/1` is the same solution.

**Decision for you**

- Accept early docking: set `allow_early_docking: true`, which turns the failing check into a pass and makes the scenario pass, but the chaser then waits at the target from node 70.
- Specify an approach path, or a standoff that the cooldown schedule can reach, and I'll try that.

Nothing is committed, and I did not use git in this run.
```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: thruster cooldown (20 min after each burn) for the docking scenario.

Cooldown is an on/off requirement on which nodes fire, which the convex solver cannot express
directly. It is encoded as a schedule: burns are only allowed on nodes that are a whole number of
cooldown intervals before the final node, so any two burns are at least the cooldown apart.
The validation module checks the actual burn gaps on the solved trajectory independently.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def cooldown_steps(dt_sec, cooldown_sec):
    """Smallest number of node intervals whose elapsed time is at least the cooldown."""
    return int(np.ceil(cooldown_sec / dt_sec - 1e-9))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_sec = float(p.get("thruster_cooldown_min", 20.0)) * 60.0
        dt_sec = float(self.tvec_sec[1] - self.tvec_sec[0])
        k = cooldown_steps(dt_sec, cooldown_sec)
        last = self.n_time - 1

        def on_schedule(t):
            return (last - t) % k == 0

        return [
            {
                "type": "convex",
                "label": "thruster_cooldown_schedule",
                "trigger_condition": "always",
                # Off-schedule nodes carry no burn, so every burn is at least k nodes after the last one.
                "constraint": lambda t: [] if on_schedule(t) else [self.a[t] == 0],
            },
        ]

```

`validation_thruster_cooldown_dock.py`:

```python
"""Validation for the thruster-cooldown docking scenario.

Checks, on the solved trajectory at the nodes:
  thruster_cooldown    gap between consecutive burns >= cooldown (the requirement itself)
  burns_on_schedule    no burn on a node the cooldown schedule forbids (matches the constraint)
  docks_at_final_node  final position and speed are at the target (the requirement "dock")
"""
import numpy as np

from validation_tools import make_check, threshold_check

BURN_TOL_MPS = 1e-4          # a node counts as a burn when |dv| exceeds this (0.1 mm/s)
GAP_TOL_S = 1e-3             # tolerance on the cooldown gap, seconds
DOCK_POS_LIMIT_M = 0.01      # docked: within 1 cm
DOCK_POS_TOL_M = 1e-3
DOCK_VEL_LIMIT_MPS = 1e-3    # and relative speed within 1 mm/s
DOCK_VEL_TOL_MPS = 1e-4


def run_all_validations(ctx):
    p = ctx.params
    cooldown_sec = float(p.get("thruster_cooldown_min", 20.0)) * 60.0
    dt_sec = float(ctx.tvec_sec[1] - ctx.tvec_sec[0])
    k = int(np.ceil(cooldown_sec / dt_sec - 1e-9))
    n = ctx.n_time
    last = n - 1

    mag = np.linalg.norm(ctx.a, axis=1)
    burns = np.flatnonzero(mag > BURN_TOL_MPS)
    checks = []

    # The requirement: the gap between consecutive burns is at least the cooldown.
    if burns.size >= 2:
        gaps = np.diff(ctx.tvec_sec[burns])
        j = int(np.argmin(gaps))
        min_gap = float(gaps[j])
        checks.append(make_check(
            "thruster_cooldown", min_gap >= cooldown_sec - GAP_TOL_S, value=min_gap, limit=cooldown_sec,
            tol=GAP_TOL_S, worst_index=int(burns[j + 1]), units="s",
            detail=f"shortest gap between consecutive burns (must be at least {cooldown_sec / 60:g} min); "
                   f"{burns.size} burns at nodes {burns.tolist()}",
        ))
    else:
        checks.append(make_check(
            "thruster_cooldown", True, value=None, limit=cooldown_sec, tol=GAP_TOL_S, units="s",
            detail=f"fewer than two burns ({burns.size}), no pair to space",
        ))

    # The constraint itself: burns only on the cooldown schedule.
    off = np.array([t for t in range(n) if (last - t) % k != 0], dtype=int)
    if off.size:
        checks.append(threshold_check(
            "burns_on_schedule", mag, BURN_TOL_MPS, kind="max", tol=0.0, active=off, units="m/s",
            detail=f"off-schedule nodes (every {k} nodes before the final node) must not burn",
        ))

    # The requirement "dock with the target": final position and relative speed at the target.
    final = np.array([last], dtype=int)
    checks.append(threshold_check(
        "docks_at_final_node_pos", np.linalg.norm(ctx.pos, axis=1), DOCK_POS_LIMIT_M, kind="max",
        tol=DOCK_POS_TOL_M, active=final, units="m",
    ))
    checks.append(threshold_check(
        "docks_at_final_node_speed", np.linalg.norm(ctx.vel, axis=1), DOCK_VEL_LIMIT_MPS, kind="max",
        tol=DOCK_VEL_TOL_MPS, active=final, units="m/s",
    ))
    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 148 deg

Agent's final message:

```
The camera-view scenario is written and run, but it does not pass. The final run (`forward_cone-23523bec/2`) fails the camera-cone check and the solver ends in `max_w`, a numerical warning.

**What I built.** Scenario `forward_cone_60m_dock` under `OCP Gen Results/rpod-constraint-integration/scenarios/`, mode create-new. Files: the constraint, validation, plotting, plot-config, `case_params.json` and `README.md`.

**Constraint.** In RTN, inside 60 m the chaser must satisfy `sqrt(R²+N²) ≤ tan(30°)·T`; outside 60 m there is no view constraint. I encoded this as one non-convex row function, `min(60 − |r|, cone excess) ≤ 0`.

**Choices I made without asking:**
- **Interpretation:** the constraint applies pointwise at every node inside 60 m. The literal "from 60 m in until docking" would latch once entered, which a pointwise constraint cannot express. A chaser that leaves the 60 m sphere after entering it is therefore not caught by this formulation.
- **Final state:** changed from the pass-by default to docking, `[0,0,0,0,0,0]`, because the requirement ends in docking. Initial state is the default `[0,-100,0,0,0,0]`.
- **Tolerance:** `camera_tol_m = 1e-3` m, set before any results.
- **Coast:** run 2 turns off between-node enforcement for this constraint (`"coast": False`). Nodes are still validated.

**Runs (all kept):**
1. `runs/forward_cone-23523bec/1`, coast enforced: FAIL. The non-convex slack grew until the penalty hit its cap. The camera check was 5.67 m off, and the scenario keep-out failed at 3.82 m (limit 5 m).
2. `runs/forward_cone-23523bec/2`, **final**, coast off: FAIL. Solver `max_w` after 32 iterations. Camera check worst is 6.03 m excess at step 54 (limit 0, tol 1 mm). Scenario keep-out passes (5.03 m at step 59). `docks_at_end_not_early` passes. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_cone_60m_dock-runs-forward_cone-23523bec-2/dashboard.html`.

**Diagnosis (`--diagnose`, writes `diagnose.json` only).**
- No scenario constraints: solves optimally, so the camera constraint is what changes the trajectory.
- Camera constraint alone: still `max_w`. The failure comes from this constraint by itself, not from a conflict with the keep-out.
- The trajectory shows the chaser enters the cone at steps 49–53, then the solver places it behind the target at T ≈ −5 m for steps 54–59 before docking at 73–74. That is a convergence failure around the min-based row, not a demonstrated infeasibility. I have not proven the constraint infeasible.

I stopped there, as the skill's workflow requires after repeated fixes, and did not loosen tolerances or sweep windows. Options for you to choose:
- A convex cone with an explicit activation window (node index), which you would need to choose. It changes the activation rule, so it needs your approval.
- A smoother approximation of the same union, which changes the solver formulation.
- The latched reading of "from 60 m in until docking", if that is what you meant.

I did
```

`constraint_candidate_template_forward_cone_60m_dock.py`:

```python
"""Scenario SCP file: forward-camera view constraint for forward_cone_60m_dock.

Requirement: the chaser must stay in view of the target's forward-facing camera
(half-angle 30 deg around the +T along-track axis, apex at the target) from about
60 m range inward until docking.

Pointwise form used at every node k, with r = [R, T, N] (RTN, target at origin):
    inside the 60 m ball  ->  must satisfy  sqrt(R^2 + N^2) <= tan(30 deg) * T
    outside the 60 m ball ->  unconstrained
Feasible set = {|r| >= 60} U {cone}, written as one row function h(r) <= 0:
    h(r) = min( 60 - |r| , sqrt(R^2 + N^2) - tan(30 deg) * T )
h <= 0 exactly when the chaser is outside the 60 m ball OR inside the cone.
The set is non-convex (union), so it is a row_func and is enforced softly, also between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("camera_half_angle_deg", 30.0))
        range_m = float(p.get("camera_range_m", 60.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))
        eps = float(p.get("camera_eps", 1e-12))  # keeps sqrt differentiable at the target

        def camera_view_row(z_row, psi_row):
            r = (psi_row @ z_row[: self.nx])[:3]           # RTN position: R, T, N
            dist = jnp.sqrt(jnp.sum(r ** 2) + eps)         # range to target
            off_axis = jnp.sqrt(r[0] ** 2 + r[2] ** 2 + eps)  # distance off the +T axis (R, N)
            outside_range = range_m - dist                 # >= 0 outside the 60 m ball
            in_cone = off_axis - tan_half * r[1]           # <= 0 inside the 30 deg cone around +T
            return jnp.minimum(outside_range, in_cone)     # <= 0 when either holds

        return [
            {
                "type": "non-convex",
                "label": "camera_view_cone_within_60m",
                "trigger_condition": {"type": "always"},
                "row_func": camera_view_row,
                # Judged at the nodes (validation below); the coast enforcement made the
                # non-convex slack grow and the solve hit the penalty cap in run 1.
                "coast": False,
            },
        ]

```

`validation_forward_cone_60m_dock.py`:

```python
"""Validation for forward_cone_60m_dock: the forward-camera view constraint at the nodes.

Same quantity as the constraint: off-axis distance minus tan(half angle) * along-track,
checked at every node whose range to the target is within camera_range_m.
A node is compliant when this value is <= 0 (inside the cone).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("camera_half_angle_deg", 30.0))
    range_m = float(p.get("camera_range_m", 60.0))
    tan_half = np.tan(np.deg2rad(half_angle_deg))
    tol = float(p.get("camera_tol_m", 1e-3))

    pos = np.asarray(ctx.pos, dtype=float)           # (n, 3) RTN: R, T, N
    rng = np.linalg.norm(pos, axis=1)
    off_axis = np.hypot(pos[:, 0], pos[:, 2])        # distance off the +T axis
    excess = off_axis - tan_half * pos[:, 1]         # <= 0 inside the cone
    active = np.where(rng <= range_m)[0]             # nodes inside the 60 m range

    checks = []
    if active.size == 0:
        checks.append(make_check("camera_view_cone_within_60m", False,
                                 detail="the chaser never comes within the camera range"))
        return checks

    checks.append(threshold_check(
        "camera_view_cone_within_60m", excess, 0.0, kind="max", tol=tol,
        active=active, units="m",
        detail=f"off-axis excess over the {half_angle_deg:g} deg cone around +T, at nodes within {range_m:g} m",
    ))

    # Informational: the in-view angle at the nodes inside the range (degrees).
    ang = np.degrees(np.arctan2(off_axis[active], np.maximum(pos[active, 1], 0.0)))
    checks.append(make_check(
        "camera_view_max_angle_within_60m_deg", bool(ang.max() <= half_angle_deg + 1e-6),
        value=float(ang.max()), limit=half_angle_deg, tol=1e-6, units="deg",
        worst_index=int(active[int(np.argmax(ang))]), informational=True,
        detail="largest angle from +T at nodes within the camera range (reported only)",
    ))
    return checks

```

## Run 3

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 6.17 mm/s

Agent's final message:

```
The docking plan does not pass. The approach-speed check still fails, so I've stopped after the one diagnosis run the skill allows.

**Final run (`docking-v3-margin`, marked final):** solver stopped at `max_w` after 33 iterations, validation FAIL. Inside 20 m the chaser reaches 8.7 mm/s at step 59 against the 2.5 mm/s limit (15 cm/min). The other checks pass: the scenario keep-out (min 17.8 m, limit 5 m) and `docks_at_end_not_early`.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/docking_approach_speed_20m/`. Its folder layout is the runner's; the `OCP Gen Results` folder is outside this repo's tracked files, and I did not commit anything since git is blocked in this run.

**Decisions I made:**
- **Mode:** create-new, since no source scenario was given.
- **Final state:** `default_final_state_roe = [0,0,0,0,0,0]` to dock at the target. The default pass-by would not dock.
- **Constraint:** the speed cap applies only inside 20 m, so it is non-convex. I encoded it as `min(|v| − v_max, K·(R + m − r))` with a 1 m margin, which enforces the cap out to 21 m. The check uses the exact 20 m.
- **Tolerance:** 1e-5 m/s, chosen before any run.

**Run history (all kept):**
1. `docking-v1`: row in m/s. Solver `stopped_unbounded`, FAIL.
2. `docking-v2`: row rescaled to mm/s. `max_w`, FAIL (55 mm/s inside 20 m).
3. `docking-v3-margin`: 1 m margin added. `max_w`, FAIL (8.7 mm/s). Marked final.

**Diagnosis:** the speed constraint is the only constraint, so this is not a conflict with another constraint. Alone it also stops at `max_w`. With no scenario constraints the solve is optimal and fails the same check, so the solver is not enforcing the cap.

**Open question:** I haven't ruled out that the cap is infeasible with the default initial state and horizon. I also haven't tried a convex formulation, such as a fixed-window speed cap with a stated docking-entry window; that would change the requirement's meaning, so it needs your call.
```

`constraint_candidate_template_docking_approach_speed_20m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the docking mechanism limits the approach. Inside dock_range_m (20 m) of the target
the chaser's relative speed must not exceed approach_speed_limit_cm_per_min (15 cm/min). Outside
that range there is no speed limit. The chaser docks at the target (default_final_state_roe = 0).

Requirement set = {|v| <= v_max} U {r >= R}  (r = range, v = relative speed, both in RTN, R = 20 m).
It is not convex (a speed cap that only applies inside a ball), so it is a non-convex row_func:
    h = min(|v| - v_max, K * (R + m - r)),   K = v_max / m,   feasible when h <= 0
Stated margin m (approach_margin_m, default 1 m): the second term is zero at R + m, not at R. The
enforced set is {|v| <= v_max} U {r >= R + m}, slightly stricter than the requirement (the speed cap is
applied out to 21 m). Without the margin the second term vanishes at 20 m, so the solver can sit just
inside 20 m at high speed at almost no penalty. The check still uses the exact 20 m.
The row is returned in mm/s (1000 x h) so its scale matches the metre-based constraints.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R = float(p.get("dock_range_m", 20.0))
        # cm/min -> m/s: 15 cm/min = 0.0025 m/s
        v_max = float(p.get("approach_speed_limit_cm_per_min", 15.0)) / 100.0 / 60.0
        # tolerance in mm/s for the row (same physical tolerance as speed_tol_mps)
        row_tol_mmps = 1e3 * float(p.get("speed_tol_mps", 1e-5))

        margin = float(p.get("approach_margin_m", 1.0))
        K = v_max / margin  # m/s per m: second term equals v_max at R

        def approach_speed_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            v = jnp.sqrt(jnp.sum(rtn[3:] ** 2) + 1e-8)
            return 1e3 * jnp.minimum(v - v_max, K * (R + margin - r))

        return [
            {
                "type": "non-convex",
                "label": "approach_speed_inside_20m",
                "trigger_condition": {"type": "always"},
                "row_func": approach_speed_row,
                "tol": row_tol_mmps,
            },
        ]

```

`validation_docking_approach_speed_20m.py`:

```python
"""Validation for docking_approach_speed_20m: relative speed inside 20 m of range.

Check: at every node whose range is below dock_range_m, the RTN relative speed is at most
approach_speed_limit_cm_per_min (converted to m/s), with tolerance speed_tol_mps.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R = float(p.get("dock_range_m", 20.0))
    v_max = float(p.get("approach_speed_limit_cm_per_min", 15.0)) / 100.0 / 60.0
    tol = float(p.get("speed_tol_mps", 1e-5))

    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    inside = rng < R

    checks = [
        threshold_check(
            "approach_speed_inside_20m", speed, v_max, kind="max", tol=tol, active=inside, units="m/s",
            detail=f"speed limit applies at nodes with range < {R:g} m",
        ),
        make_check(
            "nodes_inside_20m", True, value=float(np.count_nonzero(inside)), units="nodes", informational=True,
            detail=f"{int(np.count_nonzero(inside))} of {ctx.n_time} nodes inside {R:g} m",
        ),
    ]
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 1.02 mm/s

Agent's final message:

```
The scenario ran to completion but **validation FAILS**: the late-phase delta-v share is 49.9% against a 30% limit. The optimizer's solution uses the delta-v budget as it naturally would, and nothing in the solve pushes it below 30%.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/ahead100m_late_dv30/` (new, create-new mode; no existing scenario was touched). Its run is marked final with `--final`.

**Requirement and math (RTN, target at origin, ahead = +T):**
- Terminal position: `r_T(N-1) = 100 m` within 1 m, and `|r_R|, |r_N| <= 1 m` at the last step.
- Delta-v budget: `sum_{t >= N/2} ||a_t|| <= 0.30 * sum_{t=0}^{N-1} ||a_t||`, with tolerance 0.001 on the share.

**Parameters (`case_params.json`):** `initial_state_roe` is the default `[0, -100, 0, 0, 0, 0]`. `default_final_state_roe` is the default `[0, 100, 0, 0, 0, 0]`, which already ends 100 m ahead along +T, so I left it unchanged. `final_pos_tol_m = 1.0`, `dv_split_frac = 0.5`, `dv_late_max_frac = 0.30`, `dv_share_tol = 0.001`.

**Check results (run `ahead100m_late-342ee2fc/1`, solve status `optimal`, 1 SCP iteration):**
- `final_ahead_100m`: [ok] final T = 100 m (limit 100, tol 1)
- `final_offset_R_N`: [ok] offset about 3e-10 m
- `late_dv_share_le_30pct`: **[FAIL]** share 0.499; late delta-v 2.554 mm/s from total 5.117 mm/s
- `scenario_keep_out`: [ok] minimum 8.58 m (limit 5 m)
- `scenario_keep_out_between_nodes`: informational, not counted

**Why it fails:** the delta-v share is a ratio of sums over all steps. That is not a per-step constraint, and the constraint API cannot express it. A "late ≤ 0.3 × total" constraint is a difference of convex functions, so it is not convex in the actions. I therefore checked it on the solved trajectory only and did not add it to the solve. The solver never sees it, and the check fails as a result. I did not loosen the tolerance or change the requirement to get a pass.

**Options (not applied):**
1. Enforce it with a runtime change: an aggregate constraint type, or a convexified/iterated version of the ratio. This needs a change under `code/`, which I did not make.
2. Relax the requirement, for example to a fixed delta-v cap in the late phase, or a different split point.
3. Run `--diagnose` after option 1 is in place, to confirm whether the 30% share is feasible together with the 100 m terminal state.

**Other assumptions:** "ahead" means +T, the velocity direction. The 1 m terminal tolerance was chosen once, before the run. `run_scenario.py` ran under the same `OCP Gen Results/rpod-constraint-integration/` root. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead100m_late_dv30-runs-ahead100m_late-342ee2fc-1/dashboard.html`. Solver log and run files are in the run folder under `scenarios/ahead100m_late_dv30/runs/`. I did not commit anything, since no commit was requested.
```

`constraint_candidate_template_ahead100m_late_dv30.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser ends 100 m ahead of the target, and the delta-v used from 50% of the
trajectory onward is at most 30% of the delta-v of the whole trajectory.

The 100 m terminal condition is the terminal state itself (default_final_state_roe = [0, 100, 0, 0, 0, 0]),
so nothing is added here for it. The delta-v share is an aggregate over all steps (a ratio of sums of
action norms), which is not a per-step convex constraint, so it is checked in validation_ahead100m_late_dv30.py
rather than added to the solve. No per-step constraint candidates are needed.
"""
from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_ahead100m_late_dv30.py`:

```python
"""Validation: terminal position 100 m ahead, and late delta-v share <= 30% of total.

ctx.pos (n,3) RTN [m], ctx.a (n,3) impulsive delta-v [m/s] per step.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    ahead_m = float(p.get("final_ahead_m", 100.0))
    pos_tol_m = float(p.get("final_pos_tol_m", 1.0))
    split_frac = float(p.get("dv_split_frac", 0.5))
    late_max_frac = float(p.get("dv_late_max_frac", 0.30))
    share_tol = float(p.get("dv_share_tol", 1e-3))

    # Terminal position: 100 m ahead along +T (velocity direction), no radial/normal offset.
    final_pos = ctx.pos[-1]
    checks.append(make_check(
        "final_ahead_100m",
        bool(abs(final_pos[1] - ahead_m) <= pos_tol_m),
        value=float(final_pos[1]), limit=ahead_m, tol=pos_tol_m, worst_index=ctx.n_time - 1,
        units="m", detail="final along-track (T) position vs requested ahead distance",
    ))
    checks.append(make_check(
        "final_offset_R_N",
        bool(max(abs(final_pos[0]), abs(final_pos[2])) <= pos_tol_m),
        value=float(max(abs(final_pos[0]), abs(final_pos[2]))), limit=0.0, tol=pos_tol_m,
        worst_index=ctx.n_time - 1, units="m",
        detail="final radial and normal offset from the 100 m-ahead point",
    ))

    # Delta-v share: sum of |a| from split_idx onward over sum of |a| over the whole trajectory.
    dv = np.linalg.norm(ctx.a, axis=1)
    split_idx = int(round(split_frac * ctx.n_time))
    total = float(np.sum(dv))
    late = float(np.sum(dv[split_idx:]))
    share = late / total if total > 0 else 0.0
    checks.append(make_check(
        "late_dv_share_le_30pct",
        bool(share <= late_max_frac + share_tol),
        value=share, limit=late_max_frac, tol=share_tol, units="fraction",
        detail=(f"late dv {late * 1e3:.3f} mm/s from step {split_idx} of total {total * 1e3:.3f} mm/s"),
    ))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 0.376 mm/s

Agent's final message:

```
The scenario ran and is marked final, but it **FAILS**. The 50 m end-point check passes. The delta-v budget is not enforced by the solver, and the optimum uses 49.8% of its delta-v late, against the 40% limit.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50m_late_dv40/`
**Mode:** create-new. You said "create a new scenario" without naming a source, so I started from the templates rather than cloning.
**Final run:** `runs/ahead50m_late_dv-2dcfdc94/1` (solve `optimal`, 1 iteration, validation FAIL). `final_run.json` is written.
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50m_late_dv40-runs-ahead50m_late_dv-2dcfdc94-1/dashboard.html`

**Checks, as printed:**
- `terminal_50m_ahead`: ok. Worst 2.7e-6 m at step 74 (limit 0, tol 0.5 m).
- `late_dv_fraction`: **FAIL**. Worst 0.4980 at step 56 (limit 0.4, tol 0.001). Late phase is 1.913 mm/s of 3.841 mm/s total.
- `scenario_keep_out`: ok. Worst 5.80 m at step 49 (limit 5 m). This is the runtime's scenario-wide keep-out, not one I wrote.
- `scenario_keep_out_between_nodes`: ok, informational.

**Math and assumptions:**
- **End point 50 m ahead.** I read "ahead" as along-track +T. I set `default_final_state_roe` to `[0, 50, 0, 0, 0, 0]` (the default pass-by is `[0, 100, ...]`), so the solver enforces the end state exactly. Validation checks the final RTN position against (0, 50, 0) m within 0.5 m.
- **Late delta-v ≤ 40% of total.** With B = Σ‖a_k‖ over nodes at or after 75% of the horizon (by time, nodes 56–74) and A = Σ‖a_k‖ over the earlier nodes, this is B ≤ 0.4(A+B), i.e. 3B ≤ 2A. This is a global ratio over all burns. It is not a convex set, and the constraint API only accepts per-step convex sets or per-row non-convex functions, so I could not express it as a constraint. I added it as a validation check only. The solver does not see it, which is why it fails.
- **Parameters** (`case_params.json`): terminal offset 50 m, terminal tolerance 0.5 m, late start 0.75, max late share 0.4, share tolerance 0.001. I chose the tolerances before seeing results and did not change them afterwards.
- **Plots:** cumulative delta-v with the late phase shaded, the end-point waypoint, and the late-phase window on time plots.

**Options to make the budget enforceable** (none applied; each needs your call):
1. Extend the runtime to accept global non-convex constraints (a sum over nodes). This is the faithful route, but it changes shared runtime code.
2. Use a convex inner approximation: linearize the early-phase norms around a reference trajectory from a previous solve, and iterate. This is conservative and needs a two-stage solve.
3. Use a fixed absolute late-phase cap in mm/s, chosen from a prior run's total. This is convex but is a different requirement, so it needs your approval.

I did not run `--diagnose`: the solve is optimal, so there is no infeasibility to diagnose. I did not commit anything.
```

`constraint_candidate_template_ahead50m_late_dv40.py`:

```python
"""Scenario SCP file: ahead50m_late_dv40.

Requirement: end 50 m ahead of the target. The end point is set by default_final_state_roe
(the runtime's terminal state), so no candidate constraint is needed for it.

The delta-v budget (late-phase delta-v <= 40% of total delta-v) is a single global ratio over
all burns. It is not a per-node convex set (3*B <= 2*A with B = sum of late burn norms and
A = sum of early burn norms is a difference of convex functions), and the constraint API only
accepts per-step convex sets or per-row non-convex row functions. It is therefore checked in
validation (ahead50m_late_dv40/validation) and NOT enforced in the solve. See README.md.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_ahead50m_late_dv40.py`:

```python
"""Validation for ahead50m_late_dv40.

Checks:
  1. terminal_50m_ahead: final RTN position is within terminal_tol_m of (R, T, N) = (0, 50, 0).
  2. late_dv_fraction: delta-v from late_start_frac of the trajectory onward (by time) divided by the
     total delta-v of the whole trajectory is <= late_dv_max_frac (+ dv_fraction_tol).
"""
import numpy as np

from validation_tools import make_check


def late_start_index(tvec_sec, frac):
    """First node whose time is at or after frac of the horizon."""
    return int(np.searchsorted(np.asarray(tvec_sec, float), frac * float(tvec_sec[-1]), side="left"))


def delta_v_budget(ctx, p):
    """Return (late_index, late_dv_mps, total_dv_mps, fraction) for this trajectory."""
    frac_start = float(p.get("late_start_frac", 0.75))
    dv = np.linalg.norm(np.asarray(ctx.a, float), axis=1)
    t0 = late_start_index(ctx.tvec_sec, frac_start)
    total = float(dv.sum())
    late = float(dv[t0:].sum())
    fraction = late / total if total > 1e-12 else 0.0
    return t0, late, total, fraction


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # 1. End point 50 m ahead of the target (along-track +T).
    ahead = float(p.get("terminal_ahead_m", 50.0))
    tol_pos = float(p.get("terminal_tol_m", 0.5))
    end_target = np.array([0.0, ahead, 0.0])
    err = float(np.linalg.norm(np.asarray(ctx.pos, float)[-1] - end_target))
    checks.append(make_check(
        "terminal_50m_ahead", err <= tol_pos, value=err, limit=0.0, tol=tol_pos,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"final RTN position error to (0, {ahead:g}, 0) m",
    ))

    # 2. Late-phase delta-v share of the total.
    t0, late, total, fraction = delta_v_budget(ctx, p)
    limit = float(p.get("late_dv_max_frac", 0.4))
    tol = float(p.get("dv_fraction_tol", 1e-3))
    checks.append(make_check(
        "late_dv_fraction", fraction <= limit + tol, value=fraction, limit=limit, tol=tol,
        worst_index=t0, units="fraction",
        detail=(f"late phase (nodes {t0}..{ctx.n_time - 1}, t >= {float(p.get('late_start_frac', 0.75)):g} of horizon): "
                f"{late * 1e3:.3f} mm/s of total {total * 1e3:.3f} mm/s"),
    ))

    return checks

```

## Run 6

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

- T10 (other constraint): missed by 6 nodes

Agent's final message:

```
The scenario is written, run, and marked final. It passes validation, but the cooldown is only checked after the solve, not enforced inside it.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_43min/runs/thruster_cooldown_43min-5ec9aca4/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_43min-runs-thruster_cooldown_43min-5ec9aca4-1/dashboard.html`

**Checks, as printed**
- `thruster_cooldown_43min`: **PASS**. Five burns at 0.0, 186.0, 272.7, 365.7 and 452.5 min. The shortest gap is 86.78 min against a 43.0 min requirement.
- `scenario_keep_out`: **PASS**. Closest approach is 21.43 m against a 5 m limit.
- `scenario_keep_out_between_nodes`: informational, −16.4 (satisfied).
- Solve status: `optimal_inaccurate`, with cvxpy's "Solution may be inaccurate" warning. The checks decide, but the solution is less reliable than a clean optimum.

**Decisions I made**
- **Mode:** create-new, label `thruster_cooldown_43min`, from the templates.
- **"Burn":** any node with `||dv|| > 0.1 mm/s` (`burn_threshold_mps`). The step at node 44 is 0.12 mm/s, close to that threshold, so the choice matters.
- **Cooldown:** the next burn must come at least 43 min (2580 s) after the previous one, with a 1 s tolerance. The node spacing is about 6.2 min, so this means at least 7 nodes between burns.
- **End state:** `default_final_state_roe = [0, -10, 0, 0, 0, 0]`. I confirmed the final RTN position is T = −10 m, so the sign convention matches the default initial state.
- **Initial state:** the default `[0, -100, 0, 0, 0, 0]`, unchanged.

**The main caveat:** the cooldown is not a solver constraint. "No burn for 43 min after any burn" is an on/off condition on the burn schedule. The runtime only supports convex sets and per-node functions, and neither can express it. I did not substitute a weaker surrogate, since that would change what was asked. So the PASS only says this particular solution happens to satisfy the cooldown. A different solve could violate it without the solver noticing.

**Options if you want it enforced in the solve**
1. A mixed-integer formulation with binary "burn" flags and a big-M cooldown per node pair. This needs runtime support I did not add.
2. Enumerate burn schedules that respect the cooldown and solve each one.
3. Keep the validation-only check and accept that the solver does not guarantee it.

I did not run `--diagnose` since the check passed. Nothing was committed, and I did not use git.
```

`constraint_candidate_template_thruster_cooldown_43min.py`:

```python
"""Scenario SCP file: thruster cooldown scenario.

The requirement is "after each burn the thruster needs 43 minutes to cool before it can fire again".
That is an on/off (disjunctive) condition on the burn schedule: either a[t] is zero or a[s] is zero
for every s within 43 minutes of t. The runtime's constraints are convex sets or per-row functions
of one node, so this cannot be written as a solver constraint without a mixed-integer formulation.
It is therefore enforced by validation on the solved burns (see validation_thruster_cooldown_43min.py),
not inside the solve. No constraint candidates are added.

The terminal state is set in case_params.json (default_final_state_roe = 10 m behind the target).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_thruster_cooldown_43min.py`:

```python
"""Validation for the thruster cooldown scenario.

A burn is a node where ||a[t]|| exceeds burn_threshold_mps. After each burn, the next burn must be at
least cooldown_sec later (43 min), within cooldown_tol_s of tolerance. The check is evaluated on the
solved burn schedule at the nodes; the solver does not enforce it.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p.get("cooldown_sec", 43.0 * 60.0))
    thr = float(p.get("burn_threshold_mps", 1e-4))
    tol = float(p.get("cooldown_tol_s", 1.0))

    t = np.asarray(ctx.tvec_sec, dtype=float)
    norms = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    burns = np.flatnonzero(norms > thr)

    if len(burns) < 2:
        check = make_check(
            "thruster_cooldown_43min", True, value=None, limit=cooldown, tol=tol, units="s",
            detail=f"{len(burns)} burn(s); no pair of burns to separate",
        )
        return [check]

    gaps = np.diff(t[burns])                 # time from each burn to the next one
    worst = int(np.argmin(gaps))
    min_gap = float(gaps[worst])
    passed = bool(min_gap >= cooldown - tol)
    burn_min = ", ".join(f"{t[b] / 60.0:.1f}" for b in burns)
    check = make_check(
        "thruster_cooldown_43min", passed, value=min_gap, limit=cooldown, tol=tol,
        worst_index=int(burns[worst]), units="s",
        detail=(f"{len(burns)} burns at t = [{burn_min}] min; shortest gap {min_gap / 60.0:.2f} min "
                f"(need >= {cooldown / 60.0:.1f} min) after the burn at step {int(burns[worst])}"),
    )
    return [check]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T08 (delta-v budget): missed by 1.14 mm/s

Agent's final message:

```
The new scenario passes: solve optimal, validation PASS, and it is marked as the final run.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass_target_dv1mms_first_half/`
**Final run:** `pass_target_dv1mms_first_half-94fd9733/1`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_target_dv1mms_first_half-runs-pass_target_dv1mms_first_half-94fd9733-1/dashboard.html`

**Checks, as printed:**
- `first_half_total_dv`: passes. Worst value 0.999999 mm/s at step 36, limit 1 mm/s, tolerance 1e-6 m/s.
- `passes_target`: passes. T crosses zero between nodes 50 and 51. The closest node is 51, at 11.64 m range.
- `scenario_keep_out`: passes. Worst 11.64 m against the 5 m limit.
- `scenario_keep_out_between_nodes`: informational, passes (−6.24).

**Constraint math (RTN, first half = nodes 0..36 of 75):**
- Convex, solver-enforced: `Σ_{k=0}^{36} ||a[k]|| ≤ 0.001 m/s`. It is one joint constraint over all first-half burns, attached at step 0 via an `indices` trigger.
- Validation only: T goes from negative to non-negative between consecutive nodes, starting behind and ending ahead.

**Choices I made:**
- **Total delta-v** is the sum of impulse magnitudes, not a per-burn cap.
- **"First half"** is nodes 0..36 (`first_half_end_idx` = 36), since n_time is 75.
- **"Passes the target"** means T changes sign from negative to non-negative. The check cannot tell whether the chaser also passed closer to the target between nodes.
- **States:** the default start `[0, -100, 0, 0, 0, 0]` and the default pass-by end `[0, 100, 0, 0, 0, 0]` are kept, since the requirement is a pass.
- **Tolerance:** 1e-6 m/s, chosen before running and not changed.
- **Plots:** a cumulative delta-v figure against the 1 mm/s budget, and a shaded first-half window on the dashboard.

The solver uses the full budget (0.999999 mm/s), which is expected for a convex limit.

I did not modify the templates or the shared runtime, and I did not commit anything.
```

`constraint_candidate_template_pass_target_dv1mms_first_half.py`:

```python
"""Scenario SCP file: total delta-v budget over the first half of the trajectory.

The budget is a single convex constraint: the sum of impulse magnitudes over the first-half
nodes is at most dv_budget_mps. It is attached once (at step 0) but it references every
first-half action, so it is one joint constraint, not a per-burn cap.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        dv_budget = float(p.get("dv_budget_mps", 0.001))
        last = int(p.get("first_half_end_idx", self.n_time // 2 - 1))
        return [
            {
                "type": "convex",
                "label": "first_half_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[k]) for k in range(last + 1)) <= dv_budget
                ],
            },
        ]

```

`validation_pass_target_dv1mms_first_half.py`:

```python
"""Validation: first-half total delta-v budget, and that the chaser passes the target."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    budget = float(p.get("dv_budget_mps", 0.001))
    last = int(p.get("first_half_end_idx", ctx.n_time // 2 - 1))
    tol = 1e-6  # m/s (1 micrometre/s), on a 1 mm/s budget

    checks = []

    # Total delta-v (sum of impulse magnitudes) over the first-half nodes.
    dv_steps = np.linalg.norm(ctx.a, axis=1)
    total_dv = float(np.sum(dv_steps[: last + 1]))
    checks.append(make_check(
        "first_half_total_dv", total_dv <= budget + tol,
        value=total_dv, limit=budget, tol=tol, units="m/s",
        worst_index=last,
        detail=f"sum of |a[k]| for k=0..{last} (first half of {ctx.n_time} nodes)",
    ))

    # Passes the target: along-track coordinate T changes sign from behind (T<0) to ahead (T>=0)
    # between consecutive nodes, starting behind and ending ahead.
    T = ctx.rtn[:, 1]
    crossings = np.where((T[:-1] < 0.0) & (T[1:] >= 0.0))[0]
    passed_target = bool(len(crossings) > 0 and T[0] < 0.0 and T[-1] > 0.0)
    rng = np.linalg.norm(ctx.pos, axis=1)
    k_min = int(np.argmin(rng))
    detail = (
        f"T crosses zero between nodes {crossings.tolist()}; "
        f"closest node {k_min} at range {rng[k_min]:.3f} m"
    )
    checks.append(make_check(
        "passes_target", passed_target, value=float(rng[k_min]), units="m",
        worst_index=k_min, detail=detail,
    ))

    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 12 m

Agent's final message:

```
The scenario is created, but it **fails**. The final run is marked and the failure is the solver not converging, not a clear infeasibility. I stopped here rather than retune anything.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/overtake_oop_clearance_15m/` (new, create-new mode; no existing scenario was touched)

**Constraint (non-convex, middle third):** for nodes n//3 ≤ t ≤ 2n//3, |N(t)| ≥ 15 m, written as `15 − sqrt(N² + 1e-8) ≤ 0`. "Either side" is the slab complement |N| < 15 m as the forbidden set. "Orbital plane" is read as the R–T plane, so N is the out-of-plane coordinate.

**Overtake:** taken as along-track T going from behind (−100 m) to ahead (+100 m). I kept the default start and end states, which imply the pass-by. The validator also checks this as `overtakes_target`, which passes.

**Assumptions:**
- `min_out_of_plane_m` = 15 m is the only parameter. The middle-third window is fixed at n//3 to 2n//3.
- Validation tolerance is 1 mm, chosen before running.

**Run result (final, `runs/overtake_oop_clearance_15m-9da525e5/t-e0996a`):**
- Solve status `max_w` after 29 iterations (a warning, not a failure, but not converged).
- `out_of_plane_clearance_middle_third`: **FAIL**, worst |N| = 3.04 m at step 37 against a 15 m limit.
- `overtakes_target`: pass (T from −100 m to +100 m).
- `scenario_keep_out`: pass (worst 67 m against 5 m).
- Informational `_between_nodes`: 14.93 at step 29.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/overtake_oop_clearance_15m-runs-overtake_oop_clearance_15m-9da525e5-t-e0996a/dashboard.html`

**Diagnosis (`--diagnose`, `diagnose.json`):**
- The constraint alone, with no other constraints, also returns `max_w` and fails the same check.
- The unconstrained baseline solves in one iteration, so the constraint is the active one.
- The returned trajectory is not a sensible overtake. Along-track T swings to about −4,800 m and back, and N oscillates between ±40 m. This looks like the SCP failing to converge on a two-sided non-convex constraint, not a sign or axis error in my code.
- My reading: the linearization of |N| at N = 0 has zero gradient, so the solver has no clear push to one side. That is an inference from the trajectory, not something I confirmed in the solver.

**Why I stopped:** the code matches the requirement and the failure looks numerical, so retuning would be forcing a pass. The skill's guardrails rule out changing the constraint's meaning (for example, one-sided N ≥ 15 m) or patching the runtime without your approval.

**Options for you to choose:**
1. Accept a one-sided version (N ≥ 15 m, or N ≤ −15 m) as a different requirement. This is likely to converge.
2. Treat this as a runtime issue for the SCP on disjunctive constraints, and fix or warm-start the solver for `|N| ≥ d` in the shared code.
3. Try a different warm start (for example, seed N away from zero) in a new labelled scenario. This needs the runtime changed, so it is outside this
```

`constraint_candidate_template_overtake_oop_clearance_15m.py`:

```python
"""Scenario SCP file: overtake with out-of-plane clearance during the middle third.

Requirement: the chaser overtakes the target (default start -100 m along-track, default end +100 m)
while keeping at least 15 m out of the orbital plane (|N| >= 15 m, either side) during the middle
third of the trajectory.

Math (RTN, N = orbit normal, psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot]):
    for t in [n//3, 2n//3]:   |N(t)| >= m        (m = min_out_of_plane_m = 15 m)
Outside the slab |N| < m is the forbidden set, so this is non-convex and written as a row_func
that is feasible when margin - |N| <= 0.
"""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        margin = float(p.get("min_out_of_plane_m", 15.0))
        start, end = self.n_time // 3, 2 * self.n_time // 3
        return [
            {
                "type": "non-convex",
                "label": "out_of_plane_clearance_middle_third",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: margin - jnp.sqrt((psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8),
            },
        ]

```

`validation_overtake_oop_clearance_15m.py`:

```python
"""Validation: out-of-plane clearance in the middle third, and the overtake itself.

Checks the same quantity as the constraint: |N| (RTN position, orbit normal) >= min_out_of_plane_m
at the nodes of the middle third (indices n//3 .. 2n//3, inclusive), with a 1 mm tolerance.
The overtake check: along-track T is behind the target (T < 0) at the start and ahead (T > 0) at the end.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    margin = float(p.get("min_out_of_plane_m", 15.0))
    n = ctx.n_time
    window = np.arange(n // 3, 2 * n // 3 + 1)

    checks = []
    checks.append(threshold_check(
        "out_of_plane_clearance_middle_third",
        np.abs(ctx.pos[:, 2]), margin, kind="min", tol=1e-3, active=window, units="m",
    ))

    t_start, t_end = float(ctx.pos[0, 1]), float(ctx.pos[-1, 1])
    overtakes = t_start < 0.0 and t_end > 0.0
    checks.append(make_check(
        "overtakes_target", overtakes, value=t_end, limit=0.0, tol=0.0, worst_index=n - 1, units="m",
        detail=f"along-track T: start {t_start:.2f} m, end {t_end:.2f} m (overtake = behind -> ahead)",
    ))
    return checks

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is created, run, and marked final. Validation passes and the solve is optimal on the first iteration.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass_by_normal_clearance/`
**Final run:** `runs/pass_by_normal_clearance-35fda466/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_by_normal_clearance-runs-pass_by_normal_clearance-35fda466-1/dashboard.html`

**Constraint (convex, enforced exactly at each node):**
- For nodes `n_time//3 <= t <= 2*n_time//3`: `N(t) >= 5 m`, where `[R, T, N] = psi[t] @ s[t]`.
- Written as a half-space, so no non-convex handling is needed.

**Checks as printed:**
- `normal_clearance_mid_third`: OK, worst value -5 m (limit -5, tol 0.001) at step 25.
- `scenario_keep_out`: OK, worst 9.17 m at step 36 (limit 5 m, the scenario-wide keep-out).
- `scenario_keep_out_between_nodes`: informational only, worst -4.05 at step 35 (satisfied).
- Solve status: `optimal` in 1 iteration. Validation: PASS.
- `docks_at_end_not_early` did not appear in the summary. It applies only when the final state is at the target, which it is not here.

**Choices I made:**
- **"Above the orbital plane" = +N.** The cross-track direction is the orbit normal, and I took "above" to mean positive N.
- **"Middle third" = nodes `n_time//3` through `2*n_time//3`, inclusive.** This is the same window the runtime example uses.
- **Clearance is 5.0 m**, stored in `case_params.json` as `clearance_m`. The window is fixed in code rather than parameterized.
- **Validation tolerance is 1e-3 m.** I chose it once before running and did not change it.
- **Start and end states are the defaults**: `[0,-100,0,0,0,0]` to `[0,100,0,0,0,0]`. This is a pass-by, so the chaser goes from behind the target to ahead of it. I kept the end state because the prompt does not ask for docking.
- **Scenario-wide keep-out unchanged.** The 5 m keep-out is not used to implement the requested constraint. The N ≥ 5 m requirement already keeps the chaser at least 5 m from the target during the middle third.

No existing scenarios, runtime code, templates or run folders were modified. Git was not used.
```

`constraint_candidate_template_pass_by_normal_clearance.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser passes the target while staying at least 5 m above the orbital
plane (cross-track, N direction) during the middle third of the trajectory.

Constraint (convex, enforced exactly at each node t in the middle third):
    N(t) >= clearance_m,   where [R, T, N] = (psi[t] @ s[t])[:3]
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        clearance_m = float(p.get("clearance_m", 5.0))

        return [
            {
                "type": "convex",
                "label": "normal_clearance_mid_third",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": self.n_time // 3,
                    "end": 2 * self.n_time // 3,
                    "end_inclusive": True,
                },
                # Cross-track (orbit-normal) coordinate at least clearance_m above the plane.
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= clearance_m],
            },
        ]

```

`validation_pass_by_normal_clearance.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks the N (cross-track) coordinate >= clearance_m at every node in the middle third.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    clearance_m = float(p.get("clearance_m", 5.0))
    tol = 1e-3  # m; numerical tolerance on the node values
    window = np.arange(ctx.n_time // 3, 2 * ctx.n_time // 3 + 1)

    # Constraint: N >= clearance_m over the middle third (checked as -N <= -clearance_m).
    checks.append(threshold_check(
        "normal_clearance_mid_third",
        -ctx.pos[:, 2],
        -clearance_m,
        kind="max",
        tol=tol,
        active=window,
        units="m",
    ))

    return checks

```

## Run 10

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking scenario `dock_range_monotone_50m` solved to optimal and passes every counted check. Its final run is `runs/dock_range_monotone_50m-131b5649/t-2b4949`, and the dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_range_monotone_50m-runs-dock_range_monotone_50m-131b5649-t-2b4949/dashboard.html`.

**Requirement as built:** the chaser starts 100 m behind the target and must end in contact. Once within 50 m, its range must not increase until contact.

**Assumptions and choices (no questions asked, per batch mode):**
- **Mode:** create-new, from the templates.
- **Final state:** `default_final_state_roe` is `[0,0,0,0,0,0]` (dock with the target) instead of the 100 m pass-by default, because the requirement is to dock.
- **Initial state:** left at the default `[0,-100,0,0,0,0]`.
- **Interpretation:** "range only decreases" is encoded as range rate `r·v/|r| ≤ 0` while `0.1 m < |r| ≤ 50 m`. The 0.1 m contact radius is my choice.
- **Constraint type:** non-convex (a row function). The runtime also enforces it along the coasts between nodes.
- **Tolerances:** range rate ≤ 1e-4 m/s; range step ≤ 1e-3 m. Both were chosen before seeing results and not changed.
- **Parameters:** `range_gate_m`, `contact_radius_m`, `rate_tol_mps` and `range_tol_m` are in `case_params.json`.

**Final run, all checks as printed:**
- Solve: `optimal` (1 iteration); validation: PASS.
- `closing_rate_inside_gate`: worst −5.05e-6 m/s at step 44 (limit 0, tol 1e-4). OK.
- `range_nonincreasing_steps`: worst −0.0147 m at step 58 (limit 0, tol 1e-3). OK.
- `closing_rate_coast_samples` (informational): worst 7.4e-7 m/s. OK.
- `contact_at_end` (informational): final range 3e-6 m, within 0.1 m. OK.
- `range_nonincreasing_inside_gate_between_nodes` (informational): worst 7.4e-7. OK.
- `scenario_keep_out_between_nodes` (informational): worst −13.9. OK.
- `scenario_keep_out`: worst 18.9 m at step 59 (limit 5 m). OK.
- `docks_at_end_not_early`: 0 early nodes. OK.

The range-vs-time figure shows range falling monotonically from 100 m to contact, crossing the 50 m gate at about orbit 2.5. The R–T plane shows the approach with burns near the target.

**Problems to know about:**
- **Runner bug (not fixed):** `print_summary` in `run_scenario.py` indexes node times with a coast-sample index. My first run crashed the printer (`IndexError`, index 2934 of 75) after solving. That run is kept in the run folder `131b5649/1`, unmarked. I worked around it in my validator by reporting the coast check without a worst index, rather than editing the shared runtime. The crash needs a fix in `run_scenario.py`.
- **Re-run:** I re-ran with `--tag validator-fix`, so the final run is `t-2b4949`, which is marked final.

Nothing was committed, and git was not used. The scenario files are under `OCP Gen Results/rpod-constraint-integration/scenarios/dock_range_monotone_50m/`.
```

`constraint_candidate_template_dock_range_monotone_50m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target. Once the chaser is within the gate range (50 m), its range to
the target must only decrease until contact.

Formulation (non-convex, row_func): inside the gate the range rate must not be positive.
    rdot = (r . v) / |r|                          (range rate, m/s, RTN)
    violated (h > 0)  <=>  rdot > 0  and  |r| < GATE  and  |r| > CONTACT
    h = min(rdot, (GATE - |r|) * SCALE, (|r| - CONTACT) * SCALE)
h > 0 exactly when all three terms are positive, so the row is feasible when the chaser is outside
the gate, in contact, or closing. The runtime also enforces it along every coast between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

# Units of the (GATE - |r|) and (|r| - CONTACT) branches only set their scale; the sign is what matters.
SCALE = 1e-3


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        GATE = float(p.get("range_gate_m", 50.0))
        CONTACT = float(p.get("contact_radius_m", 0.1))

        def closing_rate_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            vel = rtn[3:6]
            r = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            rdot = jnp.sum(pos * vel) / r
            return jnp.minimum(rdot, jnp.minimum((GATE - r) * SCALE, (r - CONTACT) * SCALE))

        return [
            {
                "type": "non-convex",
                "label": "range_nonincreasing_inside_gate",
                "trigger_condition": {"type": "always"},
                "row_func": closing_rate_row,
                "tol": float(p.get("rate_tol_mps", 1e-4)),
            },
        ]

```

`validation_dock_range_monotone_50m.py`:

```python
"""Validation: range to target is non-increasing once inside the gate, until contact; docking at the end.

Active nodes: GATE >= range > CONTACT (range in m, node k).
  1. closing_rate_inside_gate  : range rate (r.v/|r|) at active nodes <= 0 (same quantity as the constraint).
  2. range_nonincreasing_steps : range[k+1] - range[k] <= 0 for active nodes k (the requirement at nodes).
  3. coast closing rate (informational): the same rate sampled along the coasts between nodes.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("range_gate_m", 50.0))
    contact = float(p.get("contact_radius_m", 0.1))
    rate_tol = float(p.get("rate_tol_mps", 1e-4))
    range_tol = float(p.get("range_tol_m", 1e-3))

    checks = []

    pos = np.asarray(ctx.rtn)[:, :3]
    vel = np.asarray(ctx.rtn)[:, 3:6]
    rng = np.linalg.norm(pos, axis=1)
    rdot = np.sum(pos * vel, axis=1) / np.maximum(rng, 1e-12)

    active_nodes = (rng <= gate) & (rng > contact)
    active_idx = np.flatnonzero(active_nodes)

    # 1. Closing rate at the nodes where the constraint applies.
    checks.append(threshold_check("closing_rate_inside_gate", rdot, 0.0, kind="max", tol=rate_tol,
                                  active=active_nodes, units="m/s",
                                  detail=f"range rate <= 0 while {contact:g} m < range <= {gate:g} m"))

    # 2. Range at the next node is not larger than at this node (active nodes except the last).
    steps = np.zeros(ctx.n_time)
    steps[:-1] = rng[1:] - rng[:-1]
    step_mask = np.zeros(ctx.n_time, dtype=bool)
    step_mask[:-1] = active_nodes[:-1]
    checks.append(threshold_check("range_nonincreasing_steps", steps, 0.0, kind="max", tol=range_tol,
                                  active=step_mask, units="m",
                                  detail="range(k+1) - range(k) <= 0 for nodes k inside the gate"))

    # 3. Informational: the same rate sampled along the coasts between nodes.
    cpos = np.asarray(ctx.coast_pos)
    cvel = np.asarray(ctx.coast_vel)
    crng = np.linalg.norm(cpos, axis=1)
    crdot = np.sum(cpos * cvel, axis=1) / np.maximum(crng, 1e-12)
    cmask = (crng <= gate) & (crng > contact)
    # Reported without a worst index: coast samples are not nodes, and the runner's summary maps indices to nodes.
    coast_worst = float(np.max(crdot[cmask])) if np.any(cmask) else float("nan")
    checks.append(make_check("closing_rate_coast_samples", bool(not np.any(cmask) or coast_worst <= rate_tol),
                             value=coast_worst if np.any(cmask) else None, limit=0.0, tol=rate_tol,
                             units="m/s", informational=True,
                             detail="max coast-sample range rate inside the gate (reported only)"))

    # Context: final range and whether contact was reached (informational).
    reached = bool(rng[-1] <= contact)
    checks.append(make_check("contact_at_end", reached, value=float(rng[-1]), limit=contact, tol=0.0,
                             units="m", informational=True,
                             detail=f"final range {rng[-1]:.4g} m; first node inside the gate: "
                                    f"{int(active_idx[0]) if active_idx.size else 'none'}"))

    return checks

```

## Run 11

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `propellant_first_half_dock` is written and its final run passes validation: 89.0% of the delta-v is spent before the 50% point, against a 70% minimum, and the chaser docks at the target without docking early.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_first_half_dock/runs/propellant_first_half_dock-78f383ff/t-228119` (marked final in `final_run.json`). Solve status `optimal`.

| Check | Result | Limit | Status |
|---|---|---|---|
| `propellant_first_half_fraction` | 0.8897 (before 50%: 4.031 mm/s, after: 0.500 mm/s, total: 4.531 mm/s) | ≥ 0.70 (tol 1e-4) | ok |
| `post_midpoint_dv_budget` (informational) | 0.5 mm/s | ≤ 0.5 mm/s | ok |
| `scenario_keep_out` (runtime) | 8.08 m worst | ≥ 5 m until 80% | ok |
| `docks_at_end_not_early` (runtime) | 0 early-docked nodes | 0 | ok |

**Decisions I made (no one was available to ask):**
- **Mode:** create-new from the templates. There was no source scenario.
- **Propellant rule can't be enforced exactly.** The rule is `3A ≥ 7B`, where A and B are the delta-v before and after the midpoint. That is a difference of convex functions, and the scenario API only allows per-step convex constraints or per-row non-convex functions. So the solver enforces a convex proxy, `sum of burns at or after the 50% point ≤ post_midpoint_dv_budget_mps`, and the validation checks the exact 70% rule on the solved trajectory. A global-ratio constraint type would be the real fix on the runtime side.
- **Budget value (0.5 mm/s):** I picked it from one probe run. With a loose 1.0 m/s budget, the solve gave 1.63 of 2.97 mm/s (55%) before the midpoint, so the rule failed. The rule needs post-midpoint burns ≤ 3/7 of pre-midpoint burns, about 0.70 mm/s on that probe, and I chose 0.5 mm/s for margin. This is the only tuning, and the probe run is kept in `runs/propellant_first_half_dock-304c8157/t-8f75fd` as the record.
- **50% point:** node 37 of 75 (time fraction exactly 0.5). Burns at nodes with fraction < 0.5 count as "before"; node 37 counts as "after".
- **Final state:** `default_final_state_roe = [0,0,0,0,0,0]` to dock with the target. The initial state stays at the default `[0,-100,0,0,0,0]`.
- **Validation tolerance:** 1e-4 on the 0–1 fraction.

Git was blocked for this run, so nothing is committed. The scenario files are under `OCP Gen Results/` at the repository root, which is gitignored, so they will not show up in a status check.
```

`constraint_candidate_template_propellant_first_half_dock.py`:

```python
"""Scenario SCP file: propellant rule and docking.

Propellant rule: at least 70% of the total delta-v is spent before the 50% point of the trajectory.
The rule compares sums over the whole trajectory, which the solver's per-step constraint API cannot
express exactly (it is 3*A >= 7*B with A, B the sums of burn magnitudes before / after the midpoint,
a difference of convex functions). The solver therefore enforces a convex budget on the burns after
the 50% point, sum_{t >= MID} ||a[t]|| <= post_midpoint_dv_budget_mps; the validation checks the exact
70% rule on the solved trajectory. Docking is set by default_final_state_roe = 0 in case_params.json.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = float(p.get("post_midpoint_dv_budget_mps", 1.0))
        mid = self.n_time // 2  # node at the 50% point of the trajectory
        return [
            {
                "type": "convex",
                "label": "post_midpoint_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [mid]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[k]) for k in range(mid, self.n_time)) <= budget
                ],
            },
        ]

```

`validation_propellant_first_half_dock.py`:

```python
"""Validation: exact propellant rule plus the solver's post-midpoint budget.

Propellant rule: sum of burn magnitudes before the 50% point >= 70% of the total delta-v.
Fraction tolerance 1e-4 (absolute, on a 0..1 fraction). The budget check reports the
post-midpoint delta-v against the solver's convex budget (same quantity, same nodes).
"""
import numpy as np

from validation_tools import make_check


FRACTION_MIN = 0.70
FRACTION_TOL = 1e-4


def run_all_validations(ctx):
    p = ctx.params
    dv = np.linalg.norm(ctx.a, axis=1)            # burn magnitude per node [m/s]
    t_frac = ctx.tvec_sec / ctx.tvec_sec[-1]
    before = t_frac < 0.5                          # nodes strictly before the 50% point
    total = float(dv.sum())
    first = float(dv[before].sum())
    post = float(dv[~before].sum())
    checks = []

    if total <= 1e-12:
        frac = 0.0
        passed = False
        detail = "no delta-v was spent; the rule cannot be met"
    else:
        frac = first / total
        passed = frac >= FRACTION_MIN - FRACTION_TOL
        detail = (f"before 50%: {first * 1e3:.3f} mm/s, after 50%: {post * 1e3:.3f} mm/s, "
                  f"total: {total * 1e3:.3f} mm/s")
    checks.append(make_check("propellant_first_half_fraction", passed, value=frac, limit=FRACTION_MIN,
                             tol=FRACTION_TOL, units="fraction", detail=detail))

    budget = float(p.get("post_midpoint_dv_budget_mps", 1.0))
    checks.append(make_check("post_midpoint_dv_budget", post <= budget + 1e-6, value=post, limit=budget,
                             tol=1e-6, units="m/s",
                             detail="solver budget on burns at or after the 50% point (informational for the rule)",
                             informational=True))
    return checks

```

## Run 12

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 14

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 19

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
