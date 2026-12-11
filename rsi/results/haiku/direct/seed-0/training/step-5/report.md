# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 146 deg

Agent's final message:

```
The camera-cone scenario does not pass. The final run has validation FAIL and solver status `max_w`, so I'm not describing it as passing. I did not commit anything; git was blocked for this run.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/camera_cone_60m_until_dock/` (create-new mode)

**Constraint (non-convex, enforced by the SCP and between nodes):**
- Camera cone: apex at the target, axis +T, half-angle 30°. Off-axis distance is `sqrt(R²+N²) ≤ tan(30°)·T`.
- Activation: inside 60 m range, `||r|| < 60`. The activation depends on state, so it can't be a fixed time window.
- Written as `min(h_cone, 60 − ||r||) ≤ 0`, where `h_cone = sqrt(R²+N²) − tan(30°)·T`. This is feasible when the chaser is outside 60 m or inside the cone.

**Parameters chosen (`case_params.json`):**
- `camera_half_angle_deg` = 30, `camera_activation_range_m` = 60.
- `angle_tol_deg` = 0.05, `min_form_tol_m` = 0.001, chosen before the first run.
- `default_final_state_roe` = `[0,0,0,0,0,0]` (docking). The requirement says "until docking", so I changed it from the pass-by default. The initial state stays at the default `[0,-100,0,0,0,0]`.

**Assumptions:**
- "In view" means inside the cone with its apex at the target, opening along +T.
- The constraint applies at every node inside 60 m through docking. It does not forbid being outside the cone beyond 60 m.

**Final run:** `runs/camera_cone_60m_until_dock-897ceb1f/t-bb0cff/`, marked final. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/camera_cone_60m_until_dock-runs-camera_cone_60m_until_dock-897c-2f61c20a11/dashboard.html`.

**Checks (from the printed summary):**
- `camera_cone_angle`: FAIL. Worst 176.17° at step 59 (limit 30°, tol 0.05°).
- `camera_cone_min_form`: FAIL. Worst 6.15 m at step 53 (limit 0, tol 1 mm).
- `scenario_keep_out`: FAIL. Worst 3.95 m at step 55 (limit 5 m).
- `docks_at_end_not_early`: ok.
- Informational: `camera_cone_60m_until_dock_between_nodes` 6.17 m and `scenario_keep_out_between_nodes` 1.04 m, both not counted in PASS/FAIL.
- Solve status `max_w` (33 iterations), so the soft non-convex constraint was not fully satisfied.

**What the trajectory does:** the chaser swings around to the far side, then at steps 53–59 sits about 4–9 m behind the target. That is inside 60 m and outside the forward cone, and also inside the 5 m keep-out before 80% of the trajectory. It turns into the forward cone at steps 60–72 and docks at step 73.

**Fix and diagnosis:**
- I changed the validator and plot once. At the docked node (range 0) the cone angle is undefined and the cone value is 0, which means inside. I had been reading `atan2` of numerical noise there, giving 176° at step 73. The fix applies the same definition in both places. It did not change the failing checks above, which come from steps 53–59.
- `--diagnose` (once): the baseline with no scenario constraints solves to `optimal` in 6 iterations and still fails both camera checks, so the camera constrain
```

`constraint_candidate_template_camera_cone_60m_until_dock.py`:

```python
"""Scenario SCP file: forward-facing camera field of view of the target, active inside 60 m until docking.

Requirement: the chaser must stay in view of the target's forward-facing camera. The camera looks along the
along-track axis ahead of the target (+T) with a 30 deg half-angle cone whose apex is at the target. The
requirement applies from about 60 m range until docking.

Math (RTN, target at origin, r = [R, T, N]):
    h_cone = sqrt(R^2 + N^2) - tan(half_angle) * T     (h_cone <= 0 means inside the cone)
    gap    = range_on - ||r||                          (gap > 0 means inside the 60 m activation range)
    feasible  <=>  min(h_cone, gap) <= 0
i.e. either the chaser is outside the 60 m activation range, or it is inside the camera cone.

The activation depends on the state (range), so it is not a fixed time window. It is therefore written as a
non-convex row_func (enforced softly by the SCP and also between nodes by the runtime).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("camera_half_angle_deg", 30.0))
        range_on = float(p.get("camera_activation_range_m", 60.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))

        def camera_row(z_row, psi_row):
            rtn = psi_row @ z_row[: self.nx]
            R, T, N = rtn[0], rtn[1], rtn[2]
            h_cone = jnp.sqrt(R ** 2 + N ** 2 + 1e-8) - tan_half * T
            gap = range_on - jnp.sqrt(R ** 2 + T ** 2 + N ** 2 + 1e-8)
            return jnp.minimum(h_cone, gap)

        return [
            {
                "type": "non-convex",
                "label": "camera_cone_60m_until_dock",
                "trigger_condition": {"type": "always"},
                "row_func": camera_row,
            }
        ]

```

`validation_camera_cone_60m_until_dock.py`:

```python
"""Validation: camera cone at the nodes while the chaser is within the 60 m activation range.

Checks (node values, RTN, target at origin):
  1. camera_cone_angle: off-axis angle atan2(sqrt(R^2+N^2), T) [deg] <= half angle, on nodes with range < 60 m.
     An angle above 90 deg means the chaser is behind the target (outside the forward cone).
  2. camera_cone_min_form: min(h_cone, 60 - range) [m] <= 0 on every node, the form used by the solver.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_angle = float(p.get("camera_half_angle_deg", 30.0))
    range_on = float(p.get("camera_activation_range_m", 60.0))
    angle_tol = float(p.get("angle_tol_deg", 0.05))
    form_tol = float(p.get("min_form_tol_m", 1e-3))
    tan_half = np.tan(np.deg2rad(half_angle))

    R, T, N = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    rng = np.linalg.norm(ctx.pos, axis=1)
    off_axis = np.hypot(R, N)
    angle_deg = np.degrees(np.arctan2(off_axis, T))
    # At the apex (docked, range ~ 0) the angle is undefined and the cone value is 0 (inside it), so set it to 0
    # rather than report atan2 of numerical noise.
    angle_deg = np.where(rng < 1e-2, 0.0, angle_deg)
    h_cone = off_axis - tan_half * T
    gap = range_on - rng
    min_form = np.minimum(h_cone, gap)

    active = np.flatnonzero(rng < range_on)
    checks = []
    if active.size == 0:
        checks.append(make_check("camera_cone_angle", True, detail="no node inside the activation range"))
    else:
        checks.append(threshold_check("camera_cone_angle", angle_deg, half_angle, kind="max", tol=angle_tol,
                                      active=active, units="deg"))
    checks.append(threshold_check("camera_cone_min_form", min_form, 0.0, kind="max", tol=form_tol, units="m"))
    return checks

```

## Run 2

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 153 deg

Agent's final message:

```
The scenario is built and run, but it **FAILS**. The solver does not converge on this constraint, even alone, so I did not find a passing configuration.

**Mode:** create-new, label `cone25_inside40m`, in `OCP Gen Results/rpod-constraint-integration/scenarios/cone25_inside40m/`.

**Constraint (non-convex, enforced at nodes and along coasts):** with R, T, N in RTN and target at the origin, the requirement is `|r| >= 40 m OR angle(r, +T) <= 25°`. I wrote this as `h = min(40 - |r|, sqrt(R²+N²) - tan(25°)·T) <= 0`, where h is the function the solver sees.

**Parameters and assumptions (`case_params.json`):**
- `cone_range_m` = 40, `cone_half_angle_deg` = 25, applied at every step (trigger `always`).
- Validation tolerances, fixed before any results: 1 mm on h, 0.01° on the angle check.
- `initial_state_roe` and `default_final_state_roe` are the defaults (pass-by at +100 m). The request did not specify an end state, so I kept the default.
- The scenario-wide keep-out is the runtime's own; I did not change it.

**Runs:**
1. `a0aff42d/1` (hard `min`): solve `max_w`, validation FAIL. The solver's slack and penalties grew to their caps.
2. `f6405685/1` (smooth conservative soft-min, k = 0.5 m, margin k·ln2): solve `max_w`, validation FAIL. **This is the run marked final** (`final_run.json`).
   - `cone25_inside40m`: FAIL, worst 6.17 m at step 36 (limit 0, tol 0.001 m)
   - `cone25_angle_inside40m`: FAIL, worst 178.4° at step 33, 8 nodes inside 40 m (limit 25°, tol 0.01°)
   - `scenario_keep_out`: FAIL, worst 3.78 m at step 32 (limit 5 m, tol 0.001 m). The solver did not satisfy this either.
   - `docks_at_end_not_early`: not reported (the final state is not at the target).
   - Informational: `cone25_inside40m_between_nodes` worst 6.48 at step 35.
   - Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cone25_inside40m-runs-cone25_inside40m-f6405685-1/dashboard.html`
3. `--diagnose`: the baseline with no scenario constraints solves to `optimal` in one iteration but fails both constraint checks, so the constraint is binding. With this constraint alone the solve is still `max_w` after 31 iterations, so the constraint by itself causes the non-convergence. The diagnosis does not show whether the constraint is infeasible or the SCP is failing to find a path to a feasible point. I did not look at the figures.

**What I ruled out:** the non-smooth `min` (the smooth form made no difference), and the sign and frame (the start state, at −100 m along T, gives h = −60, so it is feasible at the nodes).

**Options (not applied, since they change the requirement or the runtime):**
- Ask for the constraint over a window (for example only once the chaser is within 40 m on the final approach), which would give the solver a smaller nonconvex region.
- Use a different end state or a looser approach path, if the user's intent allows it.
- Change the solver settings or initial guess, which is a runtime change and out of scope for this scenario.

I did
```

`constraint_candidate_template_cone25_inside40m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: inside 40 m of the target, the line from the target to the chaser may not be more
than 25 degrees away from the along-track direction ahead of the target (+T).

Feasible set (RTN, target at origin):  |r| >= 40 m   OR   angle(r, +T) <= 25 deg
Angle condition, written without arccos:  sqrt(R^2 + N^2) <= tan(25 deg) * T
Feasible iff h <= 0, with h = min(40 - |r|, sqrt(R^2 + N^2) - tan(25 deg) * T).
The union with the outside-sphere region makes this non-convex, so it is a row_func.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        RANGE_M = float(p.get("cone_range_m", 40.0))
        HALF_DEG = float(p.get("cone_half_angle_deg", 25.0))
        TAN_HALF = float(np.tan(np.deg2rad(HALF_DEG)))
        # Smooth conservative stand-in for min(a, b): smin = m - K*log(exp(-(a-m)/K) + exp(-(b-m)/K)),
        # m = min(a, b). Then min(a, b) <= smin + K*log(2), so smin <= -K*log(2) implies min(a, b) <= 0.
        K_SMIN = float(p.get("smooth_min_k_m", 0.5))
        MARGIN = K_SMIN * float(np.log(2.0))

        def h_row(z_row, psi_row):
            rtn = (psi_row @ z_row[:self.nx])[:3]
            R, T, N = rtn[0], rtn[1], rtn[2]
            rng = jnp.sqrt(jnp.sum(rtn ** 2) + 1e-8)
            perp = jnp.sqrt(R ** 2 + N ** 2 + 1e-8)
            # a: outside the 40 m sphere; b: inside the 25 deg cone around +T. Feasible iff min(a, b) <= 0.
            a = RANGE_M - rng
            b = perp - TAN_HALF * T
            m = jnp.minimum(a, b)
            smin = m - K_SMIN * jnp.log(jnp.exp(-(a - m) / K_SMIN) + jnp.exp(-(b - m) / K_SMIN))
            return smin + MARGIN

        return [
            {
                "type": "non-convex",
                "label": "cone25_inside40m",
                "trigger_condition": {"type": "always"},
                "row_func": h_row,
            }
        ]

```

`validation_cone25_inside40m.py`:

```python
"""Validation for cone25_inside40m: one check per requested constraint.

Requirement: at every node within 40 m of the target, the angle between the +T axis and the
target-to-chaser line is at most 25 deg. Checked as h <= 0 with h = min(40 - |r|, sqrt(R^2+N^2) - tan(25)*T)
(same expression as the solver row), plus an angle-form check at the nodes inside 40 m.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_m = float(p.get("cone_range_m", 40.0))
    half_deg = float(p.get("cone_half_angle_deg", 25.0))
    tan_half = np.tan(np.deg2rad(half_deg))
    tol_m = float(p.get("check_tol_m", 1e-3))
    tol_deg = float(p.get("check_tol_deg", 0.01))

    pos = np.asarray(ctx.pos, dtype=float)
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    rng = np.linalg.norm(pos, axis=1)
    perp = np.hypot(R, N)

    checks = []
    h = np.minimum(range_m - rng, perp - tan_half * T)
    checks.append(threshold_check("cone25_inside40m", h, 0.0, kind="max", tol=tol_m, units="m"))

    # Angle form: angle from +T of the target-to-chaser line, at nodes inside 40 m.
    ang_deg = np.rad2deg(np.arctan2(perp, T))
    inside = np.where(rng < range_m)[0]
    if inside.size:
        worst_local = int(np.argmax(ang_deg[inside]))
        worst_idx = int(inside[worst_local])
        worst = float(ang_deg[worst_idx])
        checks.append(make_check(
            "cone25_angle_inside40m",
            passed=worst <= half_deg + tol_deg,
            value=worst,
            limit=half_deg,
            tol=tol_deg,
            worst_index=worst_idx,
            units="deg",
            detail=f"{inside.size} nodes inside {range_m:g} m",
        ))
    else:
        checks.append(make_check(
            "cone25_angle_inside40m",
            passed=True,
            value=None,
            limit=half_deg,
            tol=tol_deg,
            units="deg",
            detail=f"no node inside {range_m:g} m; constraint inactive",
        ))
    return checks

```

## Run 3

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.384 deg

Agent's final message:

```
The scenario does not pass. The final run ends in `stopped_unbounded` after 10 iterations, not a clean `optimal`, and two checks fail. Under the skill's rules I can't report it as passing.

**Scenario:** `dock_cone12_within20m`, created as a new scenario in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone12_within20m/`.

**Choices I made (unattended run):**
- **Final state `[0,0,0,0,0,0]`** (docking), changed from the default pass-by state because "dock with the target" implies ending at the target.
- **Start state** left at the default `[0,-100,0,0,0,0]`; you gave no other start.
- **Constraint:** the solver row is `h = min(off_axis + tan(12°)·T, 20 − r)`, with `off_axis = sqrt(R²+N²)`. It is feasible when `h ≤ 0`, i.e. outside 20 m or inside the 12° cone behind the target (−T). It's non-convex because "inside the cone or outside 20 m" is a union. It is also enforced between nodes along the coast.
- **Tolerance:** 1 mm on the cone gap and the end state, 1 mm/s on the end relative speed, chosen before seeing results.
- **Round 2 fix:** I removed the `1e-8` regularizer offset from the cone term, so the docked target has gap 0 instead of +1e-4 m. This changed the constraint by at most 0.1 mm. It did not fix the solve.

**Final run** (marked `--final`): `runs/dock_cone12_within20m-e789e6b3/t-d3df8c/`
- Solve status: `stopped_unbounded` (10 iterations). Not optimal, so the trajectory is unverified.
- `cone_behind_within_20m`: **FAIL**, worst 0.00680 m at step 72 (limit 0, tol 1 mm).
- `end_state_matches`: **FAIL**, worst 1.20 mm (tol 1 mm).
- `start_state_matches`: ok, 4.1e-9 m.
- `docked_relative_speed_at_end`: ok, 9.3e-7 m/s.
- `nodes_within_activation_range`: info, 24 nodes.
- `scenario_keep_out`: ok, 6.18 m (limit 5 m).
- `docks_at_end_not_early`: ok, 0 nodes.
- Informational: `cone_behind_within_20m_between_nodes` worst 0.00443 m at step 68; `scenario_keep_out_between_nodes` ok.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_cone12_within20m-runs-dock_cone12_within20m-e789e6b3-t-d3df8c/dashboard.html`

**Earlier run:** the first attempt (`runs/dock_cone12_within20m-e789e6b3/1`) failed with `stopped_unbounded` after 1 iteration. CLARABEL and ECOS raised solver errors at iteration 0, and SCS reported unbounded. It is kept as history and is no longer the final run.

**Diagnosis** (`--diagnose`, `diagnose.json`):
- The no-constraint baseline solves to `optimal` in 6 iterations and violates the cone. So the constraint is binding, not trivially satisfied.
- The cone constraint alone gives `stopped_unbounded` in 10 iterations, with the same two failures.
- I did not find an infeasibility: the failure is the solver not converging with this constraint active. Two rounds of changes to my scenario code did not fix it. From the logs, I think the cause is numerical, in the solver handling of this non-convex constraint, but I haven't confirmed that. That is a runtime question, so I did not modify the shared
```

`constraint_candidate_template_dock_cone12_within20m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a
12 degree cone behind the target (the -T, negative along-track, direction).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 12.0))
        activation_m = float(p.get("activation_radius_m", 20.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))

        def cone_or_outside_row(z_row, psi_row):
            # RTN state of this node: [R, T, N, Rdot, Tdot, Ndot]
            rtn = psi_row @ z_row[:self.nx]
            # Inside the cone behind the target (axis -T, apex at target):
            #   sqrt(R^2 + N^2) <= tan(half_angle) * (-T)   <=>   gap_cone <= 0
            # The smoothing term is removed at zero offset so the target itself (docked) has gap 0.
            # Error vs. the exact norm is at most sqrt(1e-8) = 1e-4 m.
            eps = 1e-8
            off_axis = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + eps) - np.sqrt(eps)
            gap_cone = off_axis + tan_half * rtn[1]
            # Within the activation range: range < activation_m  <=>   gap_sphere > 0
            gap_sphere = activation_m - jnp.sqrt(jnp.sum(rtn[:3] ** 2) + eps)
            # Violated only when BOTH hold: inside the sphere AND outside the cone.
            return jnp.minimum(gap_cone, gap_sphere)

        return [
            {
                "type": "non-convex",
                "label": "cone_behind_within_20m",
                "trigger_condition": {"type": "always"},
                "row_func": cone_or_outside_row,
                "tol": 1e-3,
            },
        ]

```

`validation_dock_cone12_within20m.py`:

```python
"""Validation for dock_cone12_within20m.

Requirement: dock with the target; whenever the chaser is within 20 m of the target it must stay
inside a 12 degree cone behind the target (axis -T, apex at the target).

Same quantity as the solver constraint: gap_cone = sqrt(R^2 + N^2) + tan(half_angle) * T, which is
<= 0 exactly inside the cone, evaluated on the nodes where the range is within the activation radius.
Tolerance 1 mm (chosen before seeing results).
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_M = 1e-3          # 1 mm, on position-like quantities
TOL_MPS = 1e-3        # 1 mm/s, on the final relative speed


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("cone_half_angle_deg", 12.0))
    activation_m = float(p.get("activation_radius_m", 20.0))
    tan_half = float(np.tan(np.deg2rad(half_angle_deg)))

    R, T, N = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    rng = np.linalg.norm(ctx.pos, axis=1)
    off_axis = np.sqrt(R ** 2 + N ** 2)
    gap_cone = off_axis + tan_half * T

    active = np.flatnonzero(rng <= activation_m)
    checks = []

    worst_angle = None
    if active.size:
        # angle from the -T axis at the worst active node, for the report
        ang = np.degrees(np.arctan2(off_axis[active], -T[active]))
        worst_angle = float(np.max(ang))
    checks.append(threshold_check(
        "cone_behind_within_20m", gap_cone, 0.0, kind="max", tol=TOL_M, active=active, units="m",
        detail=(f"offset-from-axis minus tan({half_angle_deg:g} deg)*(-T) on nodes within {activation_m:g} m; "
                f"<= 0 means inside the {half_angle_deg:g} deg cone"
                + (f" (largest angle from -T on those nodes: {worst_angle:.2f} deg)" if worst_angle is not None else
                   " (no node within the activation range)"))))

    checks.append(make_check(
        "nodes_within_activation_range", True, value=int(active.size), units="nodes", informational=True,
        detail=f"nodes with range <= {activation_m:g} m (the cone applies on these)"))

    init = np.asarray(p.get("initial_state_roe", [0, -100, 0, 0, 0, 0]), dtype=float)
    final = np.asarray(p.get("default_final_state_roe", [0, 0, 0, 0, 0, 0]), dtype=float)
    start_err = float(np.max(np.abs(ctx.s[0] - init)))
    checks.append(make_check(
        "start_state_matches", start_err <= TOL_M, value=start_err, limit=0.0, tol=TOL_M, units="m",
        detail="max |ROE(first node) - initial_state_roe|"))
    end_err = float(np.max(np.abs(ctx.s[-1] - final)))
    checks.append(make_check(
        "end_state_matches", end_err <= TOL_M, value=end_err, limit=0.0, tol=TOL_M, units="m",
        detail="max |ROE(last node) - final state| (docked: zero ROE)"))
    end_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "docked_relative_speed_at_end", end_speed <= TOL_MPS, value=end_speed, limit=0.0, tol=TOL_MPS, units="m/s",
        detail="RTN relative speed at the last node"))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 12 m

Agent's final message:

```
The scenario is built and run, and it **fails**. The chaser does overtake the target, but the solver does not reach the 15 m out-of-plane clearance in the middle third. I marked the run as final, as the workflow asks, so it is the one on record.

**Result (final run `overtake_plane_clearance_15m-e69f6217/1`)**
- Solve status: `max_w` (29 iterations). The runner treats this as a warning, not a failure.
- `plane_clearance_15m`: **FAIL**. Worst |N| is 3.03 m at step 37 (13761 s), against a 15 m limit with a 0.01 m tolerance.
- `overtakes_target`: ok. T goes from -100 m to +100 m.
- `scenario_keep_out`: ok. Minimum range 66.5 m, against the 5 m scenario-wide keep-out.
- `plane_clearance_15m_between_nodes`: informational. Worst coast value is 14.93, which is above the tolerance, but it is not counted.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/overtake_plane_clearance_15m-runs-overtake_plane_clearance_15m-e69f6217-1/dashboard.html`

**Diagnosis (`--diagnose`, saved to `diagnose.json`)**
- No constraints: solves `optimal` in one iteration. So the constraint is what changes the trajectory.
- Clearance constraint alone: still `max_w`, and the check still fails. The problem is not infeasible in the solver's terms. The solver just cannot reach it.
- In the solver log, the non-convex slack stays around 100 m while the penalty weights climb to their 5e7 limit, and the run stops with "penalty weight is too large".
- My hypothesis: the warm start sits exactly in the plane (N = 0), where |N| has zero gradient, so the linearized problem gives the solver no direction to move out of plane. I did not confirm this, and I did not check the figures.

**What I built** (in `OCP Gen Results/rpod-constraint-integration/scenarios/overtake_plane_clearance_15m/`)
- Constraint, in RTN: |N(t)| ≥ 15 m for every node t in the middle third. This is non-convex, since it is the outside of the slab |N| < 15 m. It is a `row_func` with a 0.01 m margin, so the solver enforces 15.01 m.
- Window: inclusive nodes `round(1/3·(n−1))` to `round(2/3·(n−1))`, applied the same way in the solver, validation, plot and dashboard.
- Validation tolerance: 0.01 m, chosen before results.
- Start and end states: default `[0,−100,0,0,0,0]` and `[0,100,0,0,0,0]`. The default end state is a pass-by, which is what makes the chaser overtake, so I kept it.
- The overtake check (`T(start) < 0 < T(end)`) is my own addition. It is a weak check, since it only looks at the endpoints.
- Files: `case_params.json`, the constraint, validation, plotting and plot-config modules, and `README.md`.

**Why I stopped rather than fixing further**
- Any symmetric function of N has zero gradient at N = 0. So the only way to get the solver off the plane is to pick a side, for example N ≥ 15 m. That changes "on either side", which needs your approval.
- Fixing the warm start or the penalty handling is a runtime change, which the guardrails forbid from a scenario.

**Options**
1. Fix the runtim
```

`constraint_candidate_template_overtake_plane_clearance_15m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: out-of-plane clearance |N| >= 15 m during the middle third of the trajectory
(non-convex: staying outside the slab |N| < 15 m). The overtake itself comes from the default
states (start about 100 m behind the target along -T, final about 100 m ahead along +T).
"""
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


def window_indices(n_time, p):
    """Inclusive node window: k = round(frac * (n_time - 1)) at both edges (both ends included)."""
    start = int(np.round(float(p.get("window_start_frac", 1.0 / 3.0)) * (n_time - 1)))
    end = int(np.round(float(p.get("window_end_frac", 2.0 / 3.0)) * (n_time - 1)))
    return start, end


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        clearance = float(p.get("plane_clearance_m", 15.0))
        margin = float(p.get("plane_clearance_margin_m", 0.01))  # enforced slightly larger (soft)
        start, end = window_indices(self.n_time, p)
        r_enf = clearance + margin
        return [
            {
                "type": "non-convex",
                "label": "plane_clearance_15m",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                # feasible when <= 0: r_enf - |N| <= 0, i.e. |N| >= r_enf (either side of the plane)
                "row_func": lambda z_row, psi_row: r_enf - jnp.sqrt((psi_row @ z_row[:self.nx])[2] ** 2 + 1e-8),
                "tol": 1e-3,
            },
        ]

```

`validation_overtake_plane_clearance_15m.py`:

```python
"""Validation: one check per requested constraint, plus the overtake itself.

Checks use RTN position: N (index 2) is the orbit-normal (out-of-plane) coordinate, T (index 1) is
along-track. Tolerance chosen before any results: 0.01 m.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def window_indices(n_time, p):
    start = int(np.round(float(p.get("window_start_frac", 1.0 / 3.0)) * (n_time - 1)))
    end = int(np.round(float(p.get("window_end_frac", 2.0 / 3.0)) * (n_time - 1)))
    return start, end


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    clearance = float(p.get("plane_clearance_m", 15.0))
    tol = float(p.get("clearance_tol_m", 0.01))
    start, end = window_indices(ctx.n_time, p)
    window = np.arange(start, end + 1)
    out_of_plane = np.abs(ctx.pos[:, 2])
    checks.append(threshold_check("plane_clearance_15m", out_of_plane, clearance, kind="min", tol=tol,
                                  active=window, units="m"))

    # Overtake: along-track T starts behind the target (<0) and ends ahead of it (>0).
    t_start, t_end = float(ctx.pos[0, 1]), float(ctx.pos[-1, 1])
    checks.append(make_check("overtakes_target", bool(t_start < 0.0 < t_end), value=t_end, limit=0.0,
                             worst_index=ctx.n_time - 1, units="m",
                             detail=f"T start {t_start:.3f} m, T end {t_end:.3f} m (need start < 0 < end)"))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `orbit_band_20_30m_mid_third` passes, and its run is marked final.

**Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/orbit_band_20_30m_mid_third/runs/orbit_band_20_30m_mid_third-e359277d/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/orbit_band_20_30m_mid_third-runs-orbit_band_20_30m_mid_third-e359277d-1/dashboard.html`
**Solve status:** `optimal` (23 iterations). Validation: PASS.

**Checks, as printed:**
- `range_max_30m_mid_third`: worst 30 m at step 49 (limit 30, tol 0.001 m). ok
- `range_min_20m_mid_third`: worst 20.0434 m at step 46 (limit 20, tol 0.001 m). ok
- `range_min_20m_mid_third_between_nodes`: worst −1.9e−06 m at step 28 (informational). ok
- `scenario_keep_out`: worst 20.04 m at step 46 (limit 5 m, runtime-wide). ok
- `scenario_keep_out_between_nodes`: informational, ok

The solve is clean `optimal`, so the extra endpoint checks from rule r3 were not needed.

**Constraint math (RTN, r = ‖position‖):**
- Window: nodes 25..49 inclusive. n_time is 75, so start = round(74/3) = 25 and end = round(2·74/3) = 49.
- Outer limit (convex, enforced at nodes): r ≤ 30 m.
- Inner limit (non-convex, enforced at nodes and along coasts): 20 − √(‖r‖² + 1e−8) ≤ 0.

**Parameters and choices:**
- Start and end states are the defaults: −100 m and +100 m along T. The end state is a pass-by, which matches the default; nothing in the requirement implies docking.
- Tolerance is 1 mm, chosen before running.
- I read "flies around the target" as the distance band only. I did not add a requirement that the chaser sweeps a full revolution.
- The scenario-wide 5 m keep-out is untouched.

**Figures:** the R–T plot shows the chaser sweeping from the +T side to the −T side through the band, passing below the target at about 20 m. The range plot shows the range staying between 20 and 30 m across the shaded middle third, touching both limits. The trajectory does not complete a full circle inside the window, which is what the band alone allows.

**Files created:** the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`, all in the scenario folder above. No existing scenarios or runtime files were modified, and git was not used.
```

`constraint_candidate_template_orbit_band_20_30m_mid_third.py`:

```python
"""Scenario SCP file: chaser stays 20-30 m from the target during the middle third of the trajectory.

Window (node indices, inclusive): start = round(1/3 * (n_time-1)), end = round(2/3 * (n_time-1)).
With n_time = 75 this is nodes 25..49.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_min = float(p.get("min_distance_m", 20.0))
        r_max = float(p.get("max_distance_m", 30.0))
        w0 = int(p.get("window_start_idx", 25))
        w1 = int(p.get("window_end_idx", 49))
        window = {"type": "time_window_idx", "start": w0, "end": w1, "end_inclusive": True}

        return [
            {
                # Stay within 30 m of the target: ||r|| <= r_max (ball, convex).
                "type": "convex",
                "label": "range_max_30m_mid_third",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_max],
            },
            {
                # Stay at least 20 m from the target: r_min - ||r|| <= 0 (outside ball, non-convex).
                "type": "non-convex",
                "label": "range_min_20m_mid_third",
                "trigger_condition": window,
                "row_func": lambda z_row, psi_row: r_min - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
            },
        ]

```

`validation_orbit_band_20_30m_mid_third.py`:

```python
"""Validation: chaser range to target stays within [20, 30] m over the middle third (nodes 25..49)."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_min = float(p.get("min_distance_m", 20.0))
    r_max = float(p.get("max_distance_m", 30.0))
    tol = float(p.get("distance_tol_m", 1e-3))  # 1 mm, chosen before results
    w0 = int(p.get("window_start_idx", 25))
    w1 = int(p.get("window_end_idx", 49))
    window = np.arange(w0, w1 + 1)

    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = [
        threshold_check("range_max_30m_mid_third", rng, r_max, kind="max", tol=tol,
                        active=window, units="m"),
        threshold_check("range_min_20m_mid_third", rng, r_min, kind="min", tol=tol,
                        active=window, units="m"),
    ]
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is created and its final run passes validation. Every check passed, and the solver status is `optimal`.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_hold_20m_passby/runs/chaser_hold_20m_passby-6d9fc085/t-705faa/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/chaser_hold_20m_passby-runs-chaser_hold_20m_passby-6d9fc085-t-705faa/dashboard.html`

**Checks (final run):**
- `hold_within_radius`: worst 20 m at step 25 (limit 20 m, tol 1 mm), ok
- `hold_speed_limit`: worst 5.9999 mm/s at step 38 (limit 6 mm/s, tol 1 µm/s), ok
- `hold_no_thrust`: worst 1.7e-12 m/s at step 40 (limit 0, tol 1 µm/s), ok
- `hold_behind_at_window_end`: T at step 50 is behind the target (limit 0, tol 1 mm), ok
- `passes_target_after_hold`: T crosses zero at step 52, at 5.01 m range, ok
- `scenario_keep_out`: worst 5.01 m at step 52 (limit 5 m), ok
- `scenario_keep_out_between_nodes` (informational): ok

**Setup:**
- **Window:** closed nodes k1 = round(1/3·(N−1)) through k2 = round(2/3·(N−1)), i.e. steps 25–50 of 75.
- **Constraints (all convex):**
  - ‖r_t‖ ≤ 20 m
  - ‖v_t‖ ≤ 6 mm/s
  - a_t = 0
- **Start and end:** the defaults, [0, −100, 0, 0, 0, 0] and [0, 100, 0, 0, 0, 0].
- **Parameters:** in `case_params.json`, with tolerances fixed before the run.

**Decisions I made:**
- **Added constraint, "then passes by":** the first run solved optimally but failed the pass-by check. The chaser crossed the target's along-track plane inside the window (at step 35, 5 m range) and then receded, so the pass did not happen after the window. I added `hold_behind_at_window_end` (T ≤ 0 at step k2) to force the pass after the window. This is my interpretation, not something the request spelled out.
- **Kept the first run:** the failed run `runs/chaser_hold_20m_passby-6d9fc085/1/` is still in the history and is not the final run.
- **Speed and radius at the limit:** the worst values sit at the limit within tolerance, because the convex constraints are enforced exactly. I did not tighten the 6 mm/s limit by a margin, since the skill's margin rule covers budget constraints and the check is at the requested value. Say if you want a strictly-below margin.

**Notes:**
- Git was blocked, so the new `OCP Gen Results/` output and scenario files are not committed and I did not commit anything.
- The 5 m scenario-wide keep-out was not touched; the chaser stays at or beyond it through the window.
```

`constraint_candidate_template_chaser_hold_20m_passby.py`:

```python
"""Scenario SCP file: hold-within-20m, speed-limited, no-thrust middle third, then pass by the target.

All three constraints are convex (inside a ball, a speed ball, an equality on the action), so they
are enforced exactly at the nodes. The window is closed at both ends (rule r2):
    k1 = round(window_start_frac * (N - 1)),   k2 = round(window_end_frac * (N - 1)),  nodes k1..k2.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def hold_window(n_time, p):
    k1 = int(round(float(p.get("window_start_frac", 1.0 / 3.0)) * (n_time - 1)))
    k2 = int(round(float(p.get("window_end_frac", 2.0 / 3.0)) * (n_time - 1)))
    return k1, k2


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        k1, k2 = hold_window(self.n_time, p)
        radius = float(p.get("hold_radius_m", 20.0))
        speed = float(p.get("hold_speed_mps", 0.006))
        window = {"type": "time_window_idx", "start": k1, "end": k2, "end_inclusive": True}

        return [
            {
                # ||r_t|| <= 20 m  (RTN position, target at the origin)
                "type": "convex",
                "label": "hold_within_radius",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius],
            },
            {
                # ||v_t|| <= 6 mm/s  (RTN relative velocity)
                "type": "convex",
                "label": "hold_speed_limit",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= speed],
            },
            {
                # a_t = 0 at every node of the window: no thruster firing
                "type": "convex",
                "label": "hold_no_thrust",
                "trigger_condition": window,
                "constraint": lambda t: [self.a[t] == 0],
            },
            {
                # "then passes by": the chaser is still on the approach side (T <= 0, behind the
                # target) at the last hold node, so the pass happens after the window.
                "type": "convex",
                "label": "hold_behind_at_window_end",
                "trigger_condition": {"type": "indices", "indices": [k2]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
        ]

```

`validation_chaser_hold_20m_passby.py`:

```python
"""Validation: one check per constraint, plus the pass-by requirement.

Same window (nodes k1..k2, closed) and same quantities as the solver constraints.
Tolerances are fixed in case_params.json before any run:
    pos_tol_m = 1e-3 m, speed_tol_mps = 1e-6 m/s, burn_tol_mps = 1e-6 m/s.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _hold_window(n_time, p):
    k1 = int(round(float(p.get("window_start_frac", 1.0 / 3.0)) * (n_time - 1)))
    k2 = int(round(float(p.get("window_end_frac", 2.0 / 3.0)) * (n_time - 1)))
    return k1, k2


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    k1, k2 = _hold_window(n, p)
    active = np.arange(k1, k2 + 1)

    radius = float(p.get("hold_radius_m", 20.0))
    speed = float(p.get("hold_speed_mps", 0.006))
    pos_tol = float(p.get("pos_tol_m", 1e-3))
    speed_tol = float(p.get("speed_tol_mps", 1e-6))
    burn_tol = float(p.get("burn_tol_mps", 1e-6))

    range_m = np.linalg.norm(ctx.pos, axis=1)
    speed_mps = np.linalg.norm(ctx.vel, axis=1)
    burn_mps = np.linalg.norm(ctx.a, axis=1)

    checks = [
        threshold_check("hold_within_radius", range_m, radius, kind="max", tol=pos_tol,
                        active=active, units="m"),
        threshold_check("hold_speed_limit", speed_mps, speed, kind="max", tol=speed_tol,
                        active=active, units="m/s"),
        threshold_check("hold_no_thrust", burn_mps, 0.0, kind="max", tol=burn_tol,
                        active=active, units="m/s"),
    ]

    # Pass-by: the chaser is behind the target (T <= 0) at the last hold node, then the along-track
    # coordinate T changes sign after that node (it passes the target's R-N plane) and the chaser
    # ends ahead of the target (T > 0).
    T = ctx.pos[:, 1]
    checks.append(threshold_check("hold_behind_at_window_end", T[[k2]], 0.0, kind="max",
                                  tol=pos_tol, units="m"))
    if k2 < n - 1:
        flips = np.where(np.sign(T[k2:-1]) != np.sign(T[k2 + 1:]))[0] + k2
    else:
        flips = np.array([], dtype=int)
    passed = bool(len(flips) > 0 and T[-1] > 0.0)
    detail = (f"T crosses zero at nodes {flips.tolist()}; min range at those nodes "
              f"{float(range_m[flips].min()):.2f} m" if len(flips) else "no T sign change after the hold window")
    checks.append(make_check("passes_target_after_hold", passed,
                             value=float(T[-1]), limit=0.0, units="m", detail=detail))

    return checks

```

## Run 7

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `end50m_cooldown37min` passes: solve status `optimal` (2 iterations), validation PASS. I marked the run as final.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/end50m_cooldown37min/runs/end50m_cooldown37min-a5dfa125/t-d9ed62/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end50m_cooldown37min-runs-end50m_cooldown37min-a5dfa125-t-d9ed62/dashboard.html`

**Mode:** create-new. No existing scenario was named and none existed in the repo, so I started from `templates/`.

**Checks (all counted, all ok):**
- `end_50m_ahead`: worst 1.6e-6 m, limit 0.5 m. Last RTN position is [-0.0, 50.0, -0.0] m.
- `end_relative_velocity_zero`: worst 3.0e-12 m/s, limit 1e-3 m/s.
- `end_state_matches_roe`: worst 1.6e-6 m, limit 1e-3 m.
- `start_state_matches_roe`: worst 1.9e-6 m, limit 1e-3 m.
- `burn_min_gap_37min`: 4 burns at nodes [0, 6, 60, 66]. Minimum gap 2231.57 s at step 0, limit 2220 s, tol 1 s.
- `scenario_keep_out`: worst 5.03 m, limit 5 m (runtime-enforced). Informational `scenario_keep_out_between_nodes` = 2.1e-4.

**Constraint math (RTN, nodes t = 0..74):**
- Burn cooldown (convex): a[t] = 0 for every node not in the schedule {0, 6, 12, …, 66, 74}. Node spacing is 371.93 s, so a 6-node stride is 2231.6 s, the smallest stride that meets 2220 s. A guard in the SCP file raises an error if any scheduled gap is below the cooldown.
- End point: terminal state [0, 50, 0, 0, 0, 0] ROE, a stationary point 50 m ahead along T.

**Choices I made (unattended run):**
- **End state:** I changed `default_final_state_roe` from the default pass-by [0, 100, …] to [0, 50, …], since the request says to end 50 m ahead. Start state left at the default [0, -100, …].
- **Ahead** taken as +T (along-track), the same sense the runtime uses for its default pass-by.
- **Schedule:** the 6-node stride from node 0, plus the last node 74 (the 66→74 gap is 8 nodes). The schedule is in `case_params.json`.
- **Tolerances, chosen before the run:** burn threshold 1e-4 m/s, end position 0.5 m, end velocity 1e-3 m/s, state 1e-3 m, cooldown 1 s.
- **Restriction:** burns are limited to the schedule, which is sufficient for the cooldown but restricts the solution set. The solver still found a feasible solution, so the cooldown was not relaxed.

**Run history:** this is the first run for this label, tagged `batch-g14-first`. No runs were deleted. No git commands were run.
```

`constraint_candidate_template_end50m_cooldown37min.py`:

```python
"""Scenario SCP file: end 50 m ahead of the target, and a 37 min minimum gap between burns.

Cooldown: with 75 nodes over five target orbits the node spacing is about 371.9 s, so six node
steps (about 2231.6 s) is the smallest stride that is at least the 2220 s cooldown. Burns are only
allowed on the schedule in case_params.json (nodes 0, 6, ..., 66 and the last node 74; the gap
from 66 to 74 is 8 steps). Every other node gets a[t] = 0, so any two burns are at least
the cooldown apart. The end state (50 m ahead, zero relative velocity) is the terminal state
default_final_state_roe in case_params.json, which the runtime enforces.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        schedule = [int(k) for k in p["burn_schedule_nodes"]]
        cooldown = float(p.get("cooldown_sec", 2220.0))

        # Guard: every pair of consecutive scheduled nodes must be at least the cooldown apart
        # on the real time vector, otherwise the restriction would not enforce the cooldown.
        tvec = np.asarray(self.tvec_sec, dtype=float)
        sched_sorted = sorted(schedule)
        if len(sched_sorted) >= 2:
            min_gap = float(np.min(np.diff(tvec[sched_sorted])))
            if min_gap < cooldown:
                raise ValueError(f"burn schedule gap {min_gap:.1f} s is below cooldown {cooldown:.1f} s")

        allowed = set(schedule)
        forced_zero = [t for t in range(self.n_time) if t not in allowed]

        return [
            {
                "type": "convex",
                "label": "burn_cooldown_37min",
                "trigger_condition": {"type": "indices", "indices": forced_zero},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_end50m_cooldown37min.py`:

```python
"""Validation: end 50 m ahead of the target, end and start states, and the burn cooldown."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    end_m = float(p.get("end_ahead_m", 50.0))
    end_pos_tol = float(p.get("end_pos_tol_m", 0.5))
    end_vel_tol = float(p.get("end_vel_tol_mps", 1e-3))
    state_tol = float(p.get("state_tol_m", 1e-3))
    cooldown = float(p.get("cooldown_sec", 2220.0))
    cooldown_tol = float(p.get("cooldown_tol_sec", 1.0))
    burn_thr = float(p.get("burn_threshold_mps", 1e-4))
    checks = []

    # 1. The chaser ends 50 m ahead of the target along-track (T), at R = N = 0.
    end_pos_err = float(np.linalg.norm(ctx.pos[-1] - np.array([0.0, end_m, 0.0])))
    checks.append(make_check(
        "end_50m_ahead", end_pos_err <= end_pos_tol, value=end_pos_err, limit=end_pos_tol,
        tol=0.0, worst_index=ctx.n_time - 1, units="m",
        detail=f"last RTN position {np.round(ctx.pos[-1], 3).tolist()} m; target [0, {end_m:g}, 0] m",
    ))

    # 2. Relative velocity at the end is zero (stationary 50 m offset).
    end_vel = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "end_relative_velocity_zero", end_vel <= end_vel_tol, value=end_vel, limit=end_vel_tol,
        tol=0.0, worst_index=ctx.n_time - 1, units="m/s",
    ))

    # 3. Terminal and initial ROE match the requested states (solver-consistency checks).
    final_roe = np.asarray(p.get("default_final_state_roe"), dtype=float)
    init_roe = np.asarray(p.get("initial_state_roe"), dtype=float)
    end_roe_err = float(np.max(np.abs(ctx.s[-1] - final_roe)))
    checks.append(make_check(
        "end_state_matches_roe", end_roe_err <= state_tol, value=end_roe_err, limit=state_tol,
        tol=0.0, worst_index=ctx.n_time - 1, units="m",
    ))
    start_roe_err = float(np.max(np.abs(ctx.s[0] - init_roe)))
    checks.append(make_check(
        "start_state_matches_roe", start_roe_err <= state_tol, value=start_roe_err, limit=state_tol,
        tol=0.0, worst_index=0, units="m",
    ))

    # 4. Cooldown: consecutive burns (|a| above the threshold) are at least 37 min apart.
    mags = np.linalg.norm(ctx.a, axis=1)
    burn_nodes = np.where(mags > burn_thr)[0]
    if len(burn_nodes) >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_nodes])
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        checks.append(make_check(
            "burn_min_gap_37min", min_gap >= cooldown - cooldown_tol, value=min_gap, limit=cooldown,
            tol=cooldown_tol, worst_index=int(burn_nodes[k]), units="s",
            detail=f"{len(burn_nodes)} burns at nodes {burn_nodes.tolist()}",
        ))
    else:
        checks.append(make_check(
            "burn_min_gap_37min", True, value=None, limit=cooldown, tol=cooldown_tol, units="s",
            detail=f"{len(burn_nodes)} burn(s) above {burn_thr:g} m/s: no consecutive pair",
        ))

    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

## Run 10

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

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

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
