# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done. Per the skill's stop rule (two fix rounds + one `--diagnose` used, check still failing), I'm stopping code changes and reporting.

## Result: `dock-behind-camera` — requirement is feasible; final run **FAILs one check by 5.3 cm** (tolerance 1 cm), with a fully-passing alternate run preserved

**Scenario:** created (`create-new` mode), label `dock-behind-camera`
`/workspace/OCP Gen Results/rpod-constraint-integration/scenarios/dock-behind-camera/`

### What was built
- Chaser starts 100 m **behind** the target (`[0, −100, 0, 0, 0, 0]` ROE = default, already rear approach) and must **dock** (final state `[0,0,0,0,0,0]`).
- `camera_fov`: target inside a 10°-half-angle cone (axis −T, apex at target) at every node with range ≤ 25 m — the "from about 25 m in" window, via the runtime's `z_ref` range trigger. Enforced as a soft `row_func` at 9.9° (0.1° margin for soft enforcement).
- Validation: node cone margin ≤ 0.01 m (counted) + keep-out, no-early-dock (auto, counted) + between-nodes checks (informational).

### Runs (all foreground, full pipeline)
| Run | Solve | Validation | Detail |
|---|---|---|---|
| `1` | `stopped_unbounded` | n/a | cone enforced along **all** 74 coasts (build-time fallback) → iter-1 subproblem failed in all 3 solvers (numerical, not logical) |
| `fix-no-allcoast` | `max_w`, 35 iter | **PASS** | all counted checks; worst node margin −4e-07 m. **Caveat (informational):** on the free final 372 s arrival coast the apparent angle sweeps 9.9°→~31° — the target leaves the FOV between its in-cone endpoints (worst +0.544 m). ΔV 31.2 mm/s, 7 burns |
| `fix-arrivalcoast` (current code) | `max_w`, 35 iter | **FAIL** (one check) | cone guarded on the two arrival coasts → coast worst +0.544→**+0.114 m** (works), but the solver traded ≈5 cm at node 69 (**+0.0527 m** vs 0.01 m tol, ≈0.8° outside at 3.6 m). ΔV 20.7 mm/s, 12 burns |

### Diagnosis (one `--diagnose`, per workflow)
- Baseline solves `optimal`; camera constraint alone ≡ full set → **no conflict, no infeasibility** — a compliant trajectory exists.
- The residual is a **soft-enforcement numerical cap**: my `h = √(R²+N²+1e-8) − tan·(−T)` equals `1e-4 m > 0` *at the target itself*, and the chaser is docked (rows active) at the last two nodes → irreducible `2e-4 m` slack in **every** iteration (matches the constant `Snc=2.00e-04` in the logs) → penalty weight grows ×1.5/iter to the 5e7 cap → solve dies at `max_w` with the real ~5 cm slack un-driven.
- The range-based window forces the soft (`row_func`) path anyway — the convex/hard path materializes from a static build-time trigger, so a hard cone would need an always-on window (a different physical requirement).

### Assumptions I made (unattended)
- Initial state: kept the default `[0,−100,0,0,0,0]` (100 m behind — matches "dock from behind"). Final state: changed from the pass-by default to `[0,0,0,0,0,0]` (intent is to dock).
- `view_range_m = 25.0` ("about 25 m"), cone axis `−T` (rear-approach side), enforced cone = reques
```

`constraint_candidate_template_dock-behind-camera.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Dock from behind with the docking camera keeping the target in view.

Geometry (target at the origin, RTN frame; chaser position r = (R, T, N)):
  * The chaser starts 100 m behind the target (default initial state, along -T) and docks
    (final state = target).
  * The docking camera points along the approach axis, i.e. +T in this frame (the chaser's
    forward for a rear approach). The target is in view when the line of sight from the
    chaser to the target (direction -r) is within the camera's half-angle cone:
        sqrt(R^2 + N^2) <= tan(half_angle) * (-T)
    which is exactly "the chaser is inside the cone with apex at the target, axis -T,
    half-angle half_angle". The right-hand side requires T <= 0, so while the constraint is
    active the chaser is also guaranteed to be behind the target (the "from behind" part).
  * The view is required from about 25 m out: the constraint is active at the nodes whose
    range to the target is <= view_range_m (evaluated on the reference trajectory, as the
    z_ref trigger allows), and it then stays active until docking (the range decreases to 0).

The set "inside a cone with apex at the target" is convex, but the activation depends on the
range (a state-dependent window), which only the non-convex row_func path can express via its
z_ref trigger. Non-convex constraints are enforced softly (slack), so the cone is enforced
with a small stated margin (camera_margin_deg, default 0.1 deg): the solver is asked to stay
inside the 9.9 deg cone while the validation checks the requested 10 deg cone.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


_AXIS_INDEX = {"R": 0, "T": 1, "N": 2}


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_req = float(p.get("camera_half_angle_deg", 10.0))
        margin = float(p.get("camera_margin_deg", 0.1))
        half_angle_enf = max(half_angle_req - margin, 1e-3)
        view_range = float(p.get("view_range_m", 25.0))
        axis = str(p.get("camera_axis", "-T"))
        if axis not in ("+R", "-R", "+T", "-T", "+N", "-N"):
            raise ValueError(f"unsupported camera_axis {axis!r}; expected one of +/-R, +/-T, +/-N")
        sign = 1.0 if axis[0] == "+" else -1.0
        axis_idx = _AXIS_INDEX[axis[1]]
        off = [i for i in range(3) if i != axis_idx]
        tan_enf = float(np.tan(np.deg2rad(half_angle_enf)))
        psi = self.psi

        def row_func(z_row, psi_row):
            # > 0 (violated) when the chaser is outside the enforced camera FOV cone.
            rtn = psi_row @ z_row[:self.nx]
            depth = sign * rtn[axis_idx]  # distance along the approach axis (positive = behind the target)
            off_dist = jnp.sqrt(rtn[off[0]] ** 2 + rtn[off[1]] ** 2 + 1e-8)
            return off_dist - tan_enf * depth

        def in_view(row_idx, z_ref):
            # Active while the reference trajectory is within view_range m of the target.
            # z_ref is the reference [state (6) | action (3)] matrix in physical units.
            if z_ref is None:
                # Build time (the between-nodes coast set is fixed and no reference
                # trajectory exists yet). Guard exactly the final-approach coasts, i.e.
                # the node intervals (n-4 -> n-3) and (n-3 -> n-2). In this impulsive
                # model the chaser is already at the target at node n-2, so those coasts
                # always lie inside the required view window (their range closes to 0 m)
                # and they are where the cone is narrowest. Node-only enforcement is not
                # sufficient there: with it, the free arrival coast swept the apparent
                # angle from ~10 deg to ~31 deg (target out of the camera FOV between
                # its in-cone endpoints, worst +0.54 m). Two rows are negligible for the
                # SCP subproblem (enforcing the cone along *all* 74 coasts here, by
                # contrast, made every solver fail on the subproblem).
                k0 = self.n_time - 4
                return row_idx in (k0, k0 + 1, k0 + 2)
            i = int(np.clip(row_idx, 0, z_ref.shape[0] - 1))
            rtn = psi[i] @ np.asarray(z_ref[i, :self.nx], dtype=float)
            return float(np.linalg.norm(rtn[:3])) <= view_range

        return [{
            "type": "non-convex",
            "label": "camera_fov",
            "trigger_condition": in_view,
            "row_func": row_func,
            "inactive_con_value": -1.0,
        }]

```

`validation_dock-behind-camera.py`:

```python
"""Validation for this scenario: one check per requested constraint.

The requested constraint: the docking camera (half-angle camera_half_angle_deg, boresight
along the rear-approach axis) keeps the target in view from about view_range_m out until
docking. In target RTN (chaser position r = (R, T, N), camera axis -T):

    in view  <=>  sqrt(R^2 + N^2) <= tan(half_angle) * (-T)

The check evaluates the cone margin

    h = sqrt(R^2 + N^2) - tan(camera_half_angle_deg) * (-T)     (> 0: target out of view)

at every node whose range to the target is <= view_range_m, at the requested half-angle
(the solver enforces a slightly tighter cone; see the constraint file).
"""
import numpy as np

from validation_tools import make_check, threshold_check

_AXIS_INDEX = {"R": 0, "T": 1, "N": 2}
COAST_SAMPLES = 50  # matches the runner's coast sampling (one figure/check per interval of 50 samples)


def _cone_margin(pos, tan_req, sign, axis_idx, off):
    """h = off-axis distance - tan(req half-angle) * depth; h > 0 means the target is out of view."""
    depth = sign * pos[:, axis_idx]
    off_dist = np.sqrt(pos[:, off[0]] ** 2 + pos[:, off[1]] ** 2)
    return off_dist - tan_req * depth


def run_all_validations(ctx):
    p = ctx.params
    half_angle = float(p.get("camera_half_angle_deg", 10.0))
    view_range = float(p.get("view_range_m", 25.0))
    tol = float(p.get("check_tol_m", 1e-2))
    axis = str(p.get("camera_axis", "-T"))
    sign = 1.0 if axis[0] == "+" else -1.0
    axis_idx = _AXIS_INDEX[axis[1]]
    off = [i for i in range(3) if i != axis_idx]
    tan_req = float(np.tan(np.deg2rad(half_angle)))

    pos = np.asarray(ctx.pos, dtype=float)
    rng = np.linalg.norm(pos, axis=1)
    active = rng <= view_range
    h = _cone_margin(pos, tan_req, sign, axis_idx, off)
    checks = []

    # Counted check: same quantity the constraint enforces (the requested 10 deg cone), over
    # the same steps (nodes within view_range of the target).
    if active.any():
        window = h[active]
        worst = int(np.flatnonzero(active)[int(np.argmax(window))])
        checks.append(make_check(
            "camera_fov",
            bool(window.max() <= tol),
            value=float(h[worst]), limit=0.0, tol=tol, worst_index=worst, units="m",
            detail=f"target inside the {half_angle:g} deg camera half-angle at every node within "
                   f"{view_range:g} m of the target (active at {int(active.sum())} of {len(active)} nodes); "
                   f"h = sqrt(R^2+N^2) - tan({half_angle:g} deg)*(-T), worst h = {h[worst]:.5f} m at node {worst}",
        ))
    else:
        checks.append(make_check(
            "camera_fov", True, detail=f"no node within {view_range:g} m of the target; constraint never active",
        ))

    # Informational: the same metric along the coast between nodes, where the range is in view range.
    cpos = np.asarray(ctx.coast_pos, dtype=float)
    crng = np.linalg.norm(cpos, axis=1)
    cactive = crng <= view_range
    if cactive.any():
        ch = _cone_margin(cpos, tan_req, sign, axis_idx, off)
        worst_s = int(np.flatnonzero(cactive)[int(np.argmax(ch[cactive]))])
        checks.append(make_check(
            "camera_fov_coast",
            bool(ch[cactive].max() <= tol),
            value=float(ch[worst_s]), limit=0.0, tol=tol, worst_index=worst_s // COAST_SAMPLES,
            units="m", informational=True,
            detail="informational, not counted in PASS/FAIL: worst cone margin along the coast between "
                   f"nodes where the range is within {view_range:g} m (coast interval = sample index // {COAST_SAMPLES})",
        ))

    return checks

```

## Run 2

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


All figures are embedded in the dashboard. The run is complete and passing. Here is the final summary.

## Summary — `nadir_approach_dock` scenario (RPOD SCP, unattended)

**Result: PASS** — solve optimal, all counted validations pass.
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/nadir_approach_dock/`
- Passing run: `runs/nadir_approach_dock__params-679eddb2c0/final-3/` (trajectory, solver log, figs)
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/nadir_approach_dock-runs-nadir_approach_dock__params-679eddb2c0-final-3/dashboard.html`

### Trajectory
| | |
|---|---|
| Horizon | 5 target orbits, 27522.7 s, 75 nodes (Δt = 371.9 s) |
| Approach start | node 67, t = 24919.2 s → **43.4 min before contact** |
| Standoff at start | **6.000 m below the target** along the nadir (−R) axis |
| Cone | ≤ **10.00°** from local vertical at every node 67–74 (worst 9.99999°) |
| Speed | ≤ **3.000 mm/s = 18 cm/min** at every node 67–74 |
| Docking | exactly at the target (zero relative state) at the final node; no early docking |
| Fuel | 28.70 mm/s total |

### Constraints implemented (all convex, enforced exactly at the nodes)
1. `nadir_standoff_6m`: `R(67) ≤ −6 m`
2. `nadir_approach_cone_10deg`: `√(T²+N²) ≤ tan(10°)·(−R)` on nodes 67–74
3. `approach_speed_18cmm`: `‖vel‖ ≤ 0.003 m/s` on nodes 67–74

### Assumptions chosen (no clarifying questions, per your instruction)
1. **Nadir = −R** (radially inward, local vertical); "below the target" = −R side; "10 degrees of local vertical" = 10° cone half-angle around −R, apex at the target.
2. **"About 45 minutes"** = first node at or after T−2700 s → node 67 (43.4 min before contact).
3. **States**: initial state kept at the strict default `[0, −100, 0, 0, 0, 0]` (100 m behind the target along −T); final state changed from the pass-by default to `[0, 0, 0, 0, 0, 0]` because the requirement is to dock.
4. **18 cm/min = 0.003 m/s** exactly.
5. **Speed cap judged at the corrected node states** (the framework's node-based convention) — see the important finding below.

### Important finding, documented in the README
The stricter physical reading — also capping the **impulsive post-burn coast speed** `‖vel + dv‖` at 0.003 m/s — was implemented and is **provably infeasible** with the other requested constraints (exact convex feasibility solves with the runtime's own dynamics):
- With the 6 m standoff + 10° cone + docking, the minimum achievable post-burn speed at the approach start is **4.91 mm/s** (64% above the cap).
- With strict pre+post coast speed caps, the maximum feasible standoff is **3.35 m** over the 45-min window, **3.58 m** at node 66, saturating at **4.38 m** even for a 186-min window — 6 m is unreachable on this horizon at any start time.
- A range-rate-only (`|Ṙ| ≤ 3 mm/s`) reading of the cap is infeasible as well. Root cause: at 6 m from the target the natural orbital velocity scale is n·r ≈ 6.85 mm/s, which a 3 mm/s cap cannot accommodate on the orbits 
```

`constraint_candidate_template_nadir_approach_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (see README.md): final approach from nadir and dock.
  1. The final approach begins at least `standoff_along_nadir_m` (6 m) below the target,
     i.e. along the nadir / -R axis, at the first node at or later than
     `approach_start_before_contact_sec` (45 min) before contact (the final node).
  2. From that node until contact, the chaser stays within `cone_half_angle_deg` (10 deg)
     of the local vertical on the nadir side: a cone around the -R axis, apex at the target.
  3. Over the same stretch, the relative speed stays under `max_approach_speed_mps`
     (18 cm/min = 0.003 m/s) at the (corrected) node states.

All three constraints are convex (half-space, cone containment, velocity ball) and are
enforced exactly at the nodes.

Note on the velocity cap and impulsive burns: the action at node t is an impulsive RTN
delta-v applied after the node state, so the state that coasts to node t+1 moves at
vel(t) + dv(t). Bounding that post-burn (coast) speed in addition would make the requested
combination infeasible in this model: the minimum achievable post-burn speed at the approach
start with the 6 m standoff, 10 deg cone and the node speed cap is 4.91 mm/s, and the
maximum feasible standoff under a strict pre+post coast speed cap is 3.35 m (45 min window)
saturating at 4.38 m even for a 186 min window (see README.md). The velocity is therefore
judged at the corrected node states, the convention the framework uses for constraint
checking; the (informational) coast-speed check in the validation module reports the actual
post-burn coast speed for transparency.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        tvec = np.asarray(self.tvec_sec, dtype=float)
        # Contact is the final node; the approach begins `approach_start_before_contact_sec`
        # before it. i_start = first node at or after that time.
        t_start = float(tvec[-1]) - float(p.get("approach_start_before_contact_sec", 2700.0))
        i_start = int(min(np.searchsorted(tvec, t_start, side="left"), self.n_time - 2))
        n_end = self.n_time - 1

        standoff = float(p.get("standoff_along_nadir_m", 6.0))
        tan_half = float(np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 10.0)))))
        max_speed = float(p.get("max_approach_speed_mps", 0.003))

        def rtn(t):
            # RTN state [R, T, N, Rdot, Tdot, Ndot] at node t (m, m/s), target at the origin
            return self.psi[t] @ self.s[t]

        approach_window = {"type": "time_window_idx", "start": i_start, "end": n_end, "end_inclusive": True}

        return [
            # 1. Standoff at the approach start: at least `standoff` m below the target.
            #    "Below" = nadir side of the target = negative R; distance along -R >= standoff
            #    is the half-space  R <= -standoff  (convex).
            {
                "type": "convex",
                "label": "nadir_standoff_6m",
                "trigger_condition": {"type": "indices", "indices": [i_start]},
                "constraint": lambda t: [rtn(t)[0] <= -standoff],
            },
            # 2. Approach cone: within 10 deg of the local vertical on the nadir side, from the
            #    approach start until contact. Off-axis distance (T, N) <= tan(half_angle) *
            #    distance along -R. The cone is convex (apex at the target, contains the target).
            {
                "type": "convex",
                "label": "nadir_approach_cone_10deg",
                "trigger_condition": approach_window,
                "constraint": lambda t: [
                    cp.norm(rtn(t)[1:3]) <= tan_half * (-rtn(t)[0])
                ],
            },
            # 3. Relative speed cap over the approach stretch: 18 cm/min = 0.003 m/s,
            #    enforced at the (corrected) node states (see the module docstring for the
            #    feasibility analysis of the stricter post-burn interpretation).
            {
                "type": "convex",
                "label": "approach_speed_18cmm",
                "trigger_condition": approach_window,
                "constraint": lambda t: [cp.norm(rtn(t)[3:]) <= max_speed],
            },
        ]

```

`validation_nadir_approach_dock.py`:

```python
"""Validation for this scenario: one check per requested constraint.

The approach window is nodes [i_start, n_time-1], where i_start is the first node at or
after `approach_start_before_contact_sec` before contact (the final node) — the same
window the constraints are active on. All checks are judged at the nodes, over that window,
with explicit unit-appropriate tolerances (fixed before seeing results):

  1. standoff_at_approach_start: distance along the nadir (-R) axis at node i_start
     >= `standoff_along_nadir_m` (6 m), tol 0.01 m.
  2. approach_cone_half_angle: angle of the position vector from the -R (local vertical,
     nadir) axis <= `cone_half_angle_deg` (10 deg), tol 0.05 deg. At the docking node the
     position is the origin and the angle is defined as 0.
  3. approach_relative_speed: relative speed (RTN velocity norm) <=
     `max_approach_speed_mps` (0.003 m/s = 18 cm/min) at the corrected node states,
     tol 1e-5 m/s.
  4. approach_coast_speed (INFORMATIONAL, not counted): speed after each correction burn in
     the window, ||vel(t) + dv(t)|| (nodes i_start..n_end-1). The action is an impulsive RTN
     delta-v applied at the node, so this is the speed the chaser physically coasts at
     between burns. Reported for transparency because the requested speed cap is infeasible
     if it is bounded at 0.003 m/s as well (the minimum achievable post-burn speed at the
     approach start is 4.91 mm/s with the 6 m standoff and 10 deg cone; see README.md).
"""
import numpy as np

from validation_tools import threshold_check


def _approach_start_idx(tvec_sec, before_sec):
    tvec = np.asarray(tvec_sec, dtype=float)
    t_start = float(tvec[-1]) - float(before_sec)
    return int(min(np.searchsorted(tvec, t_start, side="left"), tvec.size - 2))


def run_all_validations(ctx):
    p = ctx.params
    tvec = ctx.tvec_sec
    before = float(p.get("approach_start_before_contact_sec", 2700.0))
    i_start = _approach_start_idx(tvec, before)
    n_end = ctx.n_time - 1
    window = np.arange(i_start, n_end + 1)

    standoff = float(p.get("standoff_along_nadir_m", 6.0))
    cone_deg = float(p.get("cone_half_angle_deg", 10.0))
    max_speed = float(p.get("max_approach_speed_mps", 0.003))

    pos = ctx.pos
    vel = ctx.vel
    nadir = -pos[:, 0]                           # distance below the target along -R (m)
    off_axis = np.linalg.norm(pos[:, 1:3], axis=1)  # off-axis (T, N) distance (m)

    checks = []

    # 1. Standoff at the approach start node.
    checks.append(threshold_check(
        "standoff_at_approach_start", nadir, standoff, kind="min", tol=0.01,
        active=[i_start], units="m",
        detail=f"node {i_start} (t = {tvec[i_start]:.0f} s, {(tvec[i_start] / tvec[-1]) * 100:.1f}% of "
               f"horizon, {before / 60:.0f} min before contact): distance below the target "
               f"along the nadir (-R) axis >= {standoff:g} m"))

    # 2. Within the approach cone (half-angle from the nadir / -R axis) over the whole window.
    #    The direction (and hence the angle) is undefined at the target itself; the cone
    #    contains the target, so nodes effectively at the target (range < 1 mm, the docking
    #    nodes) are taken as inside the cone with angle 0.
    range_m = np.linalg.norm(pos, axis=1)
    angle_deg = np.degrees(np.arctan2(off_axis, nadir))
    angle_deg = np.where(range_m < 1e-3, 0.0, angle_deg)
    checks.append(threshold_check(
        "approach_cone_half_angle", angle_deg, cone_deg, kind="max", tol=0.05,
        active=window, units="deg",
        detail=f"angle from the local vertical (nadir, -R axis) <= {cone_deg:g} deg at every "
               f"node {i_start}..{n_end} (approach start until contact)"))

    # 3. Relative speed cap over the whole window (corrected node states).
    speed = np.linalg.norm(vel, axis=1)
    checks.append(threshold_check(
        "approach_relative_speed", speed, max_speed, kind="max", tol=1e-5,
        active=window, units="m/s",
        detail=f"relative speed <= {max_speed:g} m/s (= {max_speed * 60 * 100:g} cm/min) at every "
               f"node {i_start}..{n_end}"))

    # 4. Coast speed after each correction burn inside the window (nodes i_start..n_end-1).
    #    Informational only: with the 6 m standoff and 10 deg cone, bounding this at the cap
    #    is infeasible (see README); the framework judges the requested speed cap at the
    #    corrected node states.
    coast_speed = np.linalg.norm(vel + ctx.a, axis=1)
    checks.append(threshold_check(
        "approach_coast_speed", coast_speed, max_speed, kind="max", tol=1e-5,
        active=np.arange(i_start, n_end), units="m/s", informational=True,
        detail=f"informational: speed after each burn (coast speed) vs the "
               f"{max_speed * 60 * 100:g} cm/min cap at burn nodes {i_start}..{n_end - 1}; "
               f"impulsive post-burn speed cannot be bounded at the cap together with the "
               f"6 m standoff and 10 deg cone (min achievable: 4.91 mm/s)"))

    return checks

```

## Run 3

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: max_w

- T10 (other constraint): missed by 2 nodes

Agent's final message:

```


The figure is saved (the runner wrote it without error; the report's `errors` list is empty). The scenario is complete. 

## Summary

**Task:** After each burn the thruster needs 18 minutes to cool before it can fire again; dock with the target.

**Mode: create-new** (no existing scenarios) → label `cooldown-docking` at `OCP Gen Results/rpod-constraint-integration/scenarios/cooldown-docking/`.

### Constraint math
- Grid: 75 nodes over 5 LEO orbits (period 5504.54 s) → `dt = 371.93 s`. Cooldown 1080 s = 2.904·dt, so `K = ceil(1080/dt) = 3`: a burn at node t forbids firing at t+1, t+2; consecutive burns must be ≥ 3 nodes = 1115.8 s apart (the tightest node spacing satisfying 18 min).
- The requirement is on the **action sequence** (firing at node t ⇒ `a[t+k]=0` for k=1,2) — a disjunction, hence **non-convex**. It is enforced with the runtime's non-convex machinery (soft, linearized each SCP iteration, slack-penalized):
  - `row_func` at node t: `h(t) = sqrt(Σa[t]² + 1e-12) − ε_burn` (positive = a burn fires at t)
  - `trigger`: row t active iff the current SCP reference (last accepted iterate) has a burn in nodes t−2…t−1 (inside the cooldown window before t).
  - At convergence no two burns of the final trajectory are closer than 3 nodes apart. `"coast": False` — actions exist only at nodes, so there are no burns between nodes by construction.

### Parameters and defaults (assumptions stated)
- `initial_state_roe = [0,-100,0,0,0,0]` — kept at the strict default.
- `default_final_state_roe = [0,0,0,0,0,0]` — changed from the default pass-by because the prompt says **dock with the target** (SCENARIO_API: zero state = the target).
- `cooldown_min_sec = 1080.0` (18 min, from the prompt).
- `burn_threshold_mps = 1e-4` (0.1 mm/s) — **my choice** for "what counts as a burn": far above solver numerics (~1e-8) and far below any meaningful corrective burn; used consistently by both constraint and validator.
- Scenario-wide keep-out left at runtime defaults (5 m until 80%) — the prompt doesn't ask to change it.
- Tolerances chosen up front from units: 1e-3 s on the burn-gap check (grid makes valid gaps 10785.9 s vs the 1080 s limit, so far from the boundary), 1e-3 m on docking.

### Final run
- Folder: `scenarios/cooldown-docking/runs/cooldown-docking__params-23ba2a7069/final` (marked final via `--final`; the earlier `first` run is kept in the history)
- Solve status: **max_w (29 iter)** — a warning per the API (AL penalty weight hit its cap while ΔJ was still ~1e-4 above the optimality tolerance); the constraint slack converged to ~1e-12 and the checks decide.
- All checks, exactly as printed:
  - `[ok] burn_spacing_cooldown`: worst **10785.9 s** at step 29 (limit 1080, tol 0.001) — 3 burns (nodes 0, 29, 73; 0.99/0.11/1.39 mm/s), min gap ≈ 29× the limit; max non-burn-node delta-v 7.8e-5 m/s < threshold
  - `[ok] docked_at_end`: worst 2.9591e-06 m at step 74 (limit 0.01, tol 0.001)
  - `[ok] total_delta_v` (info): 0.00286829 m/s
  - `[ok] scenario_keep_out
```

`constraint_candidate_template_cooldown-docking.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (case_params.json):
    "After each burn the thruster needs 18 minutes to cool before it can fire again.
     Dock with the target."

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md.

Thruster cooldown (the scenario's own constraint)
-------------------------------------------------
The action a[t] is the impulsive delta-v fired at node t (time tvec_sec[t]); between
nodes the chaser coasts, so the firing schedule is the sequence of node actions.

A node is a "burn" when ||a[t]|| > burn_threshold_mps (0.1 mm/s: far above solver
numerics, far below any meaningful corrective burn). The requirement "18 minutes of
cooldown after each burn" means: if node t burns, no node t+1 .. t+K-1 may burn,
where K = ceil(cooldown_sec / dt) is the smallest node count whose span K*dt covers
the cooldown. On this grid (dt = 371.93 s, cooldown = 1080 s) K = 3, i.e. burns are
at least 3 nodes = 1115.8 s apart, which is the tightest node spacing that satisfies
18 minutes.

That is a disjunctive (non-convex) constraint: for every pair of nodes (t, t+k),
k = 1..K-1, either a[t] = 0 or a[t+k] = 0. It cannot be written as a convex set.
It is enforced with the runtime's non-convex machinery (soft, slack-penalized,
linearized each SCP iteration):

  * row_func at node t:   h(t) = sqrt(sum a[t]^2 + 1e-12) - burn_threshold_mps
                          (positive = a burn fires at t)
  * trigger:              row t is active iff the current SCP reference trajectory
                          (the last accepted iterate) has a burn in nodes t-(K-1)..t-1,
                          i.e. inside the cooldown window before t.

Each iteration therefore forbids firing at every node inside the cooldown window
after a reference burn; the reference is updated to the accepted iterate, so at
convergence no two burns of the final trajectory lie closer than K nodes apart.
The constraint is judged at the nodes (the firing instants); there are no burns
between nodes by construction, hence "coast": False.
"""
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_sec = float(p.get("cooldown_min_sec", 18.0 * 60.0))
        burn_tol = float(p.get("burn_threshold_mps", 1e-4))
        nx, nu = self.nx, self.nu
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        # smallest node count K with K * dt >= cooldown; forbidden offsets after a burn: 1..K-1
        K = max(2, int(np.ceil(cooldown_sec / dt - 1e-9)))

        def row_func(z_row, psi_row, _nx=nx, _tol=burn_tol):
            # action magnitude at this node minus the burn threshold; > 0 = a burn fires here
            return jnp.sqrt(jnp.sum(z_row[_nx:] ** 2) + 1e-12) - _tol

        def cooldown_trigger(t, z_ref, _nx=nx, _nu=nu, _tol=burn_tol, _K=K):
            # active iff the reference trajectory burned within the cooldown window before node t
            if z_ref is None:
                return False
            a_ref = np.asarray(z_ref, dtype=float)[:, _nx:_nx + _nu]
            lo = max(0, int(t) - (_K - 1))
            if lo >= int(t):
                return False
            return bool(np.any(np.linalg.norm(a_ref[lo:int(t)], axis=1) > _tol))

        return [
            {
                "type": "non-convex",
                "label": "thruster_cooldown",
                "trigger_condition": cooldown_trigger,
                "row_func": row_func,
                # no burns between nodes by construction (actions exist only at the nodes),
                # so the automatic between-nodes enforcement adds nothing
                "coast": False,
            }
        ]

```

`validation_cooldown-docking.py`:

```python
"""Validation for the cooldown-docking scenario.

Checks (same quantities, same steps, same parameters as the constraint):
  * burn_spacing_cooldown (counted): every consecutive pair of burns (a node with
    delta-v above burn_threshold_mps) is at least cooldown_min_sec apart in time.
    Firing instants are the nodes; between nodes the chaser coasts, so the time
    difference of two burn nodes is the time between firings.
  * docked_at_end (counted): the trajectory ends at the target (docking).
  * total_delta_v (informational): fuel used.

Tolerances were chosen from units before seeing any result: 1e-3 s on a seconds
gap (the node grid makes valid gaps 1115.8 s apart from the 1080 s limit, so the
tolerance is ~1e-6 of the limit, far from the decision boundary) and 1e-3 m on the
final position (the runner's own docking convention is 1 cm).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    cooldown_sec = float(p.get("cooldown_min_sec", 18.0 * 60.0))
    burn_tol = float(p.get("burn_threshold_mps", 1e-4))

    a = np.asarray(ctx.a, dtype=float)
    dv = np.linalg.norm(a, axis=1)                    # delta-v at each node [m/s]
    tvec = np.asarray(ctx.tvec_sec, dtype=float)      # node times [s]
    burns = np.flatnonzero(dv > burn_tol)             # nodes that fire

    # --- thruster cooldown: consecutive burns at least `cooldown_sec` apart ---
    if burns.size >= 2:
        gaps = np.diff(tvec[burns])                   # s between consecutive burns
        j = int(np.argmin(gaps))
        checks.append(make_check(
            "burn_spacing_cooldown", bool(gaps[j] >= cooldown_sec - 1e-3),
            value=float(gaps[j]), limit=cooldown_sec, tol=1e-3,
            worst_index=int(burns[j + 1]), units="s",
            detail=(f"smallest time between two consecutive burns (a node with delta-v above "
                    f"{burn_tol:g} m/s counts as a burn); {burns.size} burns total; firing "
                    f"instants are the nodes, so node times give the firing times"),
        ))
    else:
        checks.append(make_check(
            "burn_spacing_cooldown", True, limit=cooldown_sec, tol=1e-3, units="s",
            detail=(f"only {burns.size} burn in the trajectory; the cooldown between burns "
                    f"is vacuously satisfied"),
        ))

    # --- docking: end exactly at the target (final ROE state is [0, 0, 0, 0, 0, 0]) ---
    rng_end = float(np.linalg.norm(np.asarray(ctx.pos, dtype=float)[-1]))
    vel_end = float(np.linalg.norm(np.asarray(ctx.vel, dtype=float)[-1]))
    checks.append(make_check(
        "docked_at_end", bool(rng_end <= 0.01 + 1e-3),
        value=rng_end, limit=0.01, tol=1e-3, worst_index=int(ctx.n_time - 1), units="m",
        detail=(f"final relative position to the target (docking); final relative velocity "
                f"{vel_end * 1e3:.3f} mm/s"),
    ))

    # --- informational: fuel ---
    checks.append(make_check(
        "total_delta_v", True, value=float(np.sum(dv)), units="m/s",
        detail=(f"sum of |delta-v| over all nodes; {burns.size} nodes above the "
                f"{burn_tol:g} m/s burn threshold"),
        informational=True,
    ))

    return checks

```

## Run 4

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Everything is green. The scenario is complete and passing. Final summary:

## RPOD SCP constraint scenario: `dv_front_load` — done, all checks PASS

**Deliverables** (mode `create-new`, label `dv_front_load`)
```
OCP Gen Results/rpod-constraint-integration/scenarios/dv_front_load/
├── case_params.json                              # all thresholds/geometry, read from p
├── constraint_candidate_template_dv_front_load.py  # the constraint + build-time cap study
├── validation_dv_front_load.py                   # run_all_validations(ctx)
├── plotting_dv_front_load.py / plot_config_dv_front_load.py
├── README.md                                     # full math + assumptions
└── runs/dv_front_load__params-b9266474ae/1/     # passing run (report.json, trajectory.npz, figs)
Dashboard: OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dv_front_load-runs-dv_front_load__params-b9266474ae-1/dashboard.html
```

### Assumptions / interpretation
- **Total delta-v** = final trajectory's impulsive `D = Σ‖a_t‖` (runtime `f0` accounting).
- **Before the 40% point** = nodes strictly before `w·T` (`dv_window_frac = 0.4`, `T = 27522.7 s` → edge at `t = 11009.1 s`; 30 pre / 45 post nodes).
- **50 m ahead** = terminal ROE `[0, 50, 0, 0, 0, 0]` (RTN `+T` = ahead), zero relative velocity → co-orbiting 50 m ahead. Exact (runtime pins terminal ROE). Start/initial state, horizon, step count at runtime defaults.

### Constraint math (propellant rule)
`D_pre ≥ f·D` ⟺ `D_pre ≥ 4·D_post` is **non-convex and trajectory-global** — inexpressible in the runtime's per-step non-convex rows — so it's enforced as the hard DCP convex constraint `D_post ≤ c*` with `c*` chosen at build time in two stages (a dozen or fewer CLARABEL SOCPs, ~3 s):
1. **Rule safety**: `F(c) = min D_pre s.t. (dynamics + pins + control limit, D_post ≤ c)`; the cap implies the rule for *every* trajectory iff `F(c) ≥ 4c`. Bisection finds the largest rule-safe cap → `c* = 1.1623 mm/s` (vs the old conservative `0.2L = 0.7673`).
2. **Warm-start keep-out feasibility**: the runtime's SCP warm start *is* the plain cap-c solve, and the AL driver cannot recover when that reference cuts through the runtime keep-out (first attempt at `c*`: plain solution passes 3.94 m from the target → trust-region collapse, penalties to 5e7, `stopped_unbounded`). So if the plain `c*` solution violates the runtime keep-out grid (nodes ≤ 80% + 49-sample coasts, `r + 0.01 m`), a second bisection trims to the largest cap whose plain solution is keep-out-clear. Any `c ≤ c*` stays rule-safe. Result: **enforced cap = 0.8908 mm/s** (still 16% tighter than the conservative cap).
- Fallback if the study fails: `c = (1−f)L` (analytically rule-safe); worst case conservative, never unsafe.

### Result (run `dv_front_load__params-b9266474ae/1`)
- **solve: optimal (1 AL iteration)** — the warm start was keep-out-feasible by construction (χ₀ = 1.1e-06).
- **validation: PASS**
  | check | value | limit |
  |---|---|---|
  | `dv_front_load_f
```

`constraint_candidate_template_dv_front_load.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (case_params.json "requirement"):
  1. Propellant rule: at least 80% of the total delta-v is spent before the 40% point of the
     trajectory (f = dv_front_load_frac, window edge = w = dv_window_frac of the horizon).
  2. End 50 m ahead of the target: enforced through `default_final_state_roe` in
     case_params.json (the runtime pins the terminal ROE state exactly; the quasi-nonsingular
     ROE offset [0, 50, 0, 0, 0, 0] is "50 m along-track ahead", +T in RTN, with zero relative
     velocity, i.e. co-orbiting 50 m ahead). Validation and the end-waypoint plot check it.

Propellant rule - formulation
-----------------------------
With a_t the impulsive delta-v at node t and T = tvec_sec[-1]:
    D_pre  = sum_{t: tvec[t] <  w T}  ||a_t||    (delta-v spent before the 40% point)
    D_post = sum_{t: tvec[t] >= w T}  ||a_t||    (delta-v spent at/after it)
    D      = D_pre + D_post                      (total delta-v)
The rule "D_pre >= f D" is equivalent to "D_pre >= (f/(1-f)) D_post" (= "D_pre >= 4 D_post" for
f = 0.8). That feasible set is NON-CONVEX (two-burn reduction: ||a0|| >= 4||a1||) and
trajectory-GLOBAL, and the runtime's non-convex rows linearize each row only against its own
step, so it cannot be expressed there. The convex candidate path accepts arbitrary DCP CVXPY
constraints, so we enforce the hard DCP constraint

    D_post <= c*,

with c* chosen at build time in two stages:

  Stage 1 (rule safety).  Define the value function
          F(c) = min D_pre  s.t.  (node dynamics + endpoint pins + control limit, D_post <= c)
      (a convex SOCP; F is non-increasing in c). Every trajectory with D_post <= c has
      D_pre >= F(c), so "F(c) >= (f/(1-f)) c" is exactly equivalent to "the rule holds for
      EVERY trajectory with D_post <= c". A bisection finds c* = the largest rule-safe cap.
      (c = (1-f) L is always rule-safe, since F(c) >= L - c for c <= L.)

  Stage 2 (warm-start keep-out feasibility).  The runtime's SCP warm start solves exactly the
      plain cap-c problem above (min total fuel s.t. dynamics + pins + control limit +
      D_post <= c), and the augmented-Lagrangian iteration then starts from that reference.
      The scenario-wide keep-out (non-convex, radius scenario_koz_radius_m + 0.01 m margin up
      to time fraction scenario_koz_until_frac, checked at the nodes and along the 49-sample
      coasts between them) is NOT part of that convex warm start. If the plain cap-c* solution
      cuts through the keep-out by meters, the AL iteration cannot drive the violation down:
      the trust region keeps shrinking, the slack penalties blow up to their 5e7 cap and the
      subproblem solvers fail (observed: cap 1.1623e-3 m/s -> 4 m penetration -> 'unbounded';
      the same setup with a keep-out-feasible warm start converges in one iteration).
      Therefore, if the plain cap-c* solution violates the keep-out on the runtime's own check
      grid (nodes 0..last and the coasts between them), a second bisection on
      [(1-f) L, c*] finds the largest c whose plain solution stays outside the keep-out.
      Any c <= c* is rule-safe (F(c) >= F(c*) >= (f/(1-f)) c* >= (f/(1-f)) c), so the enforced
      cap is the tightest rule-safe cap that also gives the solver a keep-out-feasible
      reference. If even the (1-f) L plain solution violates the keep-out (does not happen for
      this scenario), c* is kept and the AL driver is left to cope.

Consequences:
  * the enforced cap implies the requested rule for EVERY feasible trajectory; the validator
    then checks the rule itself (D_pre / D >= f) on the final trajectory;
  * the cap is the tightest rule-safe cap with a keep-out-feasible warm start, so the solver
    gets the requested rule without the implementation's own fuel penalty (the extra fuel vs
    the unconstrained minimum is the requirement's - and the keep-out's - own cost);
  * if any part of the build-time study fails, the enforced cap falls back to (1-f) L
    (rule-safe by the D >= L argument); worst case conservative, never unsafe.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _tpbvp_constraints(s, a, stm, cim, s0, sf, n_time, u_max):
    con = [s[0] == s0]
    con += [s[i + 1] == stm[i] @ (s[i] + cim[i] @ a[i]) for i in range(n_time - 1)]
    con += [s[-1] == sf]
    con += [cp.norm(a[i]) <= u_max for i in range(n_time)]
    return con


def _solve_cap(stm, cim, s0, sf, n_time, nu, u_max, post, c, objective="fuel"):
    """Solve the cap problem at cap c.

    objective="fuel": min D     s.t. TPBVP + D_post <= c
    objective="pre":  min D_pre s.t. TPBVP + D_post <= c   (defines F(c))
    Returns (objective_value, S, A) or None on failure.
    """
    s = cp.Variable((n_time, 6), name="lws_s")
    a = cp.Variable((n_time, nu), name="lws_a")
    con = _tpbvp_constraints(s, a, stm, cim, s0, sf, n_time, u_max)
    if np.isfinite(c):
        con += [cp.sum(cp.hstack([cp.norm(a[i]) for i in post])) <= c]
    if objective == "fuel":
        obj = cp.sum(cp.hstack([cp.norm(a[i]) for i in range(n_time)]))
    else:
        pre = np.setdiff1d(np.arange(n_time), np.asarray(post))
        obj = cp.sum(cp.hstack([cp.norm(a[i]) for i in pre]))
    prob = cp.Problem(cp.Minimize(obj), con)
    prob.solve(solver=cp.CLARABEL, verbose=False)
    if prob.status not in ("optimal", "optimal_inaccurate") or prob.value is None:
        return None
    S = np.array(s.value, dtype=float, order="F").reshape((n_time, 6))
    A = np.array(a.value, dtype=float, order="F").reshape((n_time, nu))
    return float(prob.value), S, A


def _min_koz_distance(S, A, psi, coast, last):
    """Minimum distance to the target [m] on the runtime keep-out check grid: nodes 0..last
    and the coasts between nodes k and k+1 for k = 0..last-1 (49 samples per interval; the
    edge coast k = last is free at the runtime)."""
    n = len(S)
    di
```

`validation_dv_front_load.py`:

```python
"""Validation for this scenario: one counted check per requested constraint.

Checks
------
1. ``dv_front_load_frac`` (COUNTED) - the propellant rule, measured exactly on the final
   trajectory: D_pre / D >= dv_front_load_frac (0.8), where D_pre is the delta-v at nodes
   strictly before the 40% point (tvec < dv_window_frac * tvec[-1]) and D is the total.
   This is the same quantity the constraint enforces (the constraint's hard cap
   D_post <= (1-f) L mathematically implies this ratio; see the constraint file).
   Tolerance dv_check_tol (1e-3 fraction, stated up front) only covers solver numerics,
   since the enforced cap is a hard convex constraint.
2. ``end_50m_ahead`` (COUNTED) - final RTN position within end_pos_tol_m of [0, 50, 0]
   (50 m along-track ahead of the target, +T).
3. ``end_zero_rel_vel`` (COUNTED) - final relative speed <= end_vel_tol_mps
   (the chaser ends co-orbiting 50 m ahead, not just passing through).
4. ``dv_total`` / ``dv_spent_after_40pct`` (INFORMATIONAL) - the delta-v numbers behind the
   rule, reported on the dashboard.
"""
import numpy as np

from validation_tools import make_check


def _window_masks(ctx, p):
    w = float(p.get("dv_window_frac", 0.4))
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    t_window = w * tvec[-1]
    pre = tvec < t_window          # strictly before the 40% point (same as the constraint)
    post = ~pre
    return pre, post, t_window


def run_all_validations(ctx):
    checks = []
    p = ctx.params
    f = float(p.get("dv_front_load_frac", 0.8))
    tol = float(p.get("dv_check_tol", 1e-3))

    a = np.asarray(ctx.a, dtype=float)
    dv = np.linalg.norm(a, axis=1)
    pre, post, t_window = _window_masks(ctx, p)
    d_pre = float(dv[pre].sum())
    d_post = float(dv[post].sum())
    d_tot = d_pre + d_post
    frac = (d_pre / d_tot) if d_tot > 1e-12 else 1.0

    # 1. Propellant rule: at least f of the total delta-v before the 40% point (COUNTED).
    checks.append(make_check(
        "dv_front_load_frac",
        bool(frac >= f - tol),
        value=frac, limit=f, tol=tol, units="frac",
        detail=(f"D_pre={d_pre * 1e3:.4f} mm/s, D_post={d_post * 1e3:.4f} mm/s, "
                f"D={d_tot * 1e3:.4f} mm/s; window edge t={t_window:.1f}s "
                f"({int(pre.sum())} pre nodes / {int(post.sum())} post nodes)"),
    ))

    # 2. Ends 50 m ahead of the target (COUNTED).
    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    end_target = np.array([0.0, 50.0, 0.0])
    end_dev = float(np.linalg.norm(pos[-1] - end_target))
    pos_tol = float(p.get("end_pos_tol_m", 0.05))
    checks.append(make_check(
        "end_50m_ahead",
        bool(end_dev <= pos_tol),
        value=end_dev, limit=0.0, tol=pos_tol, units="m",
        detail=(f"final RTN pos=({pos[-1, 0]:.3f}, {pos[-1, 1]:.3f}, {pos[-1, 2]:.3f}) m "
                f"vs target ({end_target[0]:.0f}, {end_target[1]:.0f}, {end_target[2]:.0f}) m"),
    ))

    # 3. Ends co-orbiting (zero relative velocity) at that point (COUNTED).
    v_end = float(np.linalg.norm(vel[-1]))
    v_tol = float(p.get("end_vel_tol_mps", 0.05))
    checks.append(make_check(
        "end_zero_rel_vel",
        bool(v_end <= v_tol),
        value=v_end, limit=0.0, tol=v_tol, units="m/s",
        detail=f"final relative speed=({vel[-1, 0]:.5f}, {vel[-1, 1]:.5f}, {vel[-1, 2]:.5f}) m/s",
    ))

    # 4. Informational: the delta-v numbers behind the rule.
    checks.append(make_check(
        "dv_total", True,
        value=d_tot, limit=None, tol=None, units="m/s",
        informational=True, detail=f"total delta-v={d_tot * 1e3:.4f} mm/s",
    ))
    checks.append(make_check(
        "dv_spent_after_40pct", True,
        value=d_post, limit=None, tol=None, units="m/s",
        informational=True,
        detail=(f"delta-v at/after the 40% point={d_post * 1e3:.4f} mm/s "
                f"({(d_post / d_tot if d_tot > 1e-12 else 0.0) * 100:.1f}% of total)"),
    ))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


Done. Final report:

## Scenario: `slow_cruise_passby` (mode: **create-new**, built from templates)

**Requirement.** Chaser stays within 20 m of the target during the middle third of the trajectory, relative speed below 6 mm/s, no thruster firings in that time, then passes by the target (100 m behind → 100 m ahead).

**Constraints** — all three are convex, so enforced exactly at the nodes, over the cruise window = nodes **25…50** (middle third of the 75-node / 5-orbit horizon, ≈ 9328 s):

| Label | Math (RTN via `psi[t] @ s[t]`) | Type |
|---|---|---|
| `keep_in_20m` | `‖pos‖ ≤ 20 m` | convex (keep-in ball) |
| `cruise_speed_6mm_s` | `‖vel‖ ≤ 0.006 m/s` | convex (speed limit) |
| `no_burn_cruise` | `a[t] = 0` (R,T,N) | convex (affine equalities) |

**Parameters** (`case_params.json`): `keep_in_radius_m=20.0`, `cruise_max_speed_mps=0.006`, window fractions `1/3`…`2/3` (drive constraint, validator and plots identically); default start `[0,-100,0,0,0,0]`; default final `[0,100,0,0,0,0]` — kept, since "passes by" is exactly the default pass-by.

**Final run: `slow_cruise_passby__params-e0cb3feefb/1` — validation PASS** (solve status `max_iter` after 50 iter, which is a warning per the API; SCP constraint violation ~1e-6 and non-convex slack 0 by iteration 8, remaining iterations were fuel fine-tuning).

Every check as printed:
- `keep_in_20m` **ok** — worst 18.417 m at step 25 (limit 20 m, tol 1e-3)
- `cruise_speed_6mm_s` **ok** — worst 0.006 m/s at step 42 (limit 0.006, tol 1e-5)
- `no_burn_cruise` **ok** — worst 9.8e-13 m/s at step 49 (limit 0, tol 1e-6)
- `scenario_keep_out` **ok** — worst 5.014 m at step 39 (runtime ≥5 m to 80%, tol 1e-3)
- `scenario_keep_out_between_nodes` **ok (informational)** — 8.6e-6 m

**Trajectory reality check** (from `trajectory.npz`, verified numerically since I cannot view PNGs in this environment): chaser approaches from 100 m behind, coasts the whole window on a frozen-orbit-like ellipse (range 5.01–18.4 m, speed 1.5–6.0 mm/s, drifting ~29 m along-track and crossing the target's along-track position mid-window), zero burns at nodes 25–50, then burns to end 100 m ahead. Total Δv 23.5 mm/s: 13 burns at nodes 0–24, 11 at 51–73, none in the window. Between nodes inside the window: max range 18.38 m (< 20 m); speed peaks at 6.07 mm/s mid-coast (smooth interpolation between nodes that are ≤ 6 mm/s — convex constraints are judged at nodes, per the API); keep-out intrusion 8 µm, within the runtime's own 1 mm informational tolerance.

**Assumptions I made (unattended run):**
1. **create-new** mode — the task says "create a new scenario" and names no source; no existing scenarios exist to clone from.
2. Label **`slow_cruise_passby`** (my descriptive choice).
3. "Middle third" = node indices `round(n/3)…round(2n/3)` inclusive (25…50), matching the API's own middle-third example.
4. "Below 6 mm/s" implemented as the hard bound `≤ 6 mm/s`; the solver legitimately sits exactly on it (worst value 0.006000000012 m/s), inside the 
```

`constraint_candidate_template_slow_cruise_passby.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The chaser coasts through the middle third of the trajectory ("cruise window"):
it stays within `keep_in_radius_m` of the target, its relative speed stays below
`cruise_max_speed_mps`, and it fires no thrusters at any node of the window.
It starts ~100 m behind the target and ends ~100 m ahead (a pass-by).

All three constraints are convex (inside a ball, a speed limit, zero control),
so they are enforced exactly at the nodes.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        keep_in_radius = float(p.get("keep_in_radius_m", 20.0))
        cruise_max_speed = float(p.get("cruise_max_speed_mps", 0.006))
        # Middle third of the trajectory, in node indices (inclusive), from the fractions.
        i0 = int(round(float(p.get("cruise_start_frac", 1.0 / 3.0)) * n))
        i1 = int(round(float(p.get("cruise_end_frac", 2.0 / 3.0)) * n))
        window = {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True}

        return [
            # 1. Keep-in: stay within `keep_in_radius_m` of the target during the cruise window.
            #    Inside a ball centered on the target -> convex.
            {
                "type": "convex",
                "label": "keep_in_20m",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= keep_in_radius],
            },
            # 2. Cruise speed: relative speed (RTN velocity magnitude) below `cruise_max_speed_mps`.
            #    A speed limit -> convex.
            {
                "type": "convex",
                "label": "cruise_speed_6mm_s",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= cruise_max_speed],
            },
            # 3. No burns: zero impulsive delta-v at every node of the cruise window.
            #    Affine equalities -> convex (exact).
            {
                "type": "convex",
                "label": "no_burn_cruise",
                "trigger_condition": window,
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_slow_cruise_passby.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (all judged at the nodes, over the cruise window = middle third):
  keep_in_20m        : ||RTN position|| <= keep_in_radius_m + tol_range
  cruise_speed_6mm_s : ||RTN velocity|| <= cruise_max_speed_mps + tol_speed
  no_burn_cruise     : ||a[t]||            <= 0 + tol_burn

Tolerances are chosen once, before seeing results: they are numerical-precision
margins for exactly-enforced convex constraints, not physical headroom.
"""
import numpy as np

from validation_tools import threshold_check

# Tolerances (fixed once, unit-appropriate). Convex constraints are hard at the nodes,
# so these are near machine-precision levels in the checked quantity's units.
TOL_RANGE_M = 1e-3        # 1 mm  for the 20 m keep-in
TOL_SPEED_MPS = 1e-5      # 10 um/s for the 6 mm/s speed limit
TOL_BURN_MPS = 1e-6       # 1 um/s for the no-burn (exact zero) requirement


def cruise_window(p, n_time):
    """Node indices of the cruise window (middle third), inclusive - same rule as the constraint."""
    i0 = int(round(float(p.get("cruise_start_frac", 1.0 / 3.0)) * n_time))
    i1 = int(round(float(p.get("cruise_end_frac", 2.0 / 3.0)) * n_time))
    return np.arange(i0, i1 + 1)


def run_all_validations(ctx):
    p = ctx.params
    window = cruise_window(p, ctx.n_time)
    checks = []

    checks.append(threshold_check(
        "keep_in_20m",
        np.linalg.norm(ctx.pos, axis=1),
        float(p.get("keep_in_radius_m", 20.0)),
        kind="max", tol=TOL_RANGE_M, active=window, units="m",
        detail="distance to target stays within the keep-in radius at every cruise-window node"))

    checks.append(threshold_check(
        "cruise_speed_6mm_s",
        np.linalg.norm(ctx.vel, axis=1),
        float(p.get("cruise_max_speed_mps", 0.006)),
        kind="max", tol=TOL_SPEED_MPS, active=window, units="m/s",
        detail="relative speed stays below the limit at every cruise-window node"))

    checks.append(threshold_check(
        "no_burn_cruise",
        np.linalg.norm(ctx.a, axis=1),
        0.0,
        kind="max", tol=TOL_BURN_MPS, active=window, units="m/s",
        detail="no impulsive delta-v at any cruise-window node"))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario `third_recede` is complete, run, and marked final.

## Summary

**Mode / label**: `create-new` (no existing scenarios in the repo), new label **`third_recede`**, built from `templates/` under `OCP Gen Results/rpod-constraint-integration/scenarios/third_recede/`.

**Requirement**: the chaser comes within 10 m of the target one third of the way through the trajectory, then moves away and ends 100 m ahead.

**Constraint math** (RTN frame, target at origin; `r(t) = psi[t]·s[t]`; 75 nodes over 5 orbits; one-third node `k* = round(close_frac·(n_time−1)) = 25`, t ≈ 1.69 orbits / 9298 s):
1. `within_close_at_third` — **convex, hard**, node 25 only: `‖r(25)‖ ≤ 10 m`. The runtime's scenario-wide keep-out (≥ 5 m until 80% of the trajectory) is still active there, so the range lands in [5, 10] m — no conflict.
2. `recede_after_third` — **non-convex, soft keep-out**, nodes 26…74: `‖r(t)‖ ≥ 10 m` — the chaser leaves the 10 m sphere and never re-enters it ("then moves away"), also enforced on the 49 coast samples per interval by the runtime. Enforced at 10.01 m (the 0.01 m soft-constraint margin mirroring the runtime's `SCENARIO_KOZ_MARGIN_M`); checks and plots keep the requested 10 m.

**States / parameters**: start kept as the strict default `[0, −100, 0, 0, 0, 0]`; end kept as the default `[0, 100, 0, 0, 0, 0]`, which is exactly "100 m ahead" (verified: ROE→RTN gives T = 100.0 m precisely) — so no final-state change was needed. Parameterized: `close_range_m=10.0`, `close_frac=1/3`, `recede_radius_m=10.0`, `ends_ahead_m=100.0`. Tolerances fixed before seeing results: 1e-3 m on node range checks, 1 m (1%) on the 100 m-ahead check.

**Assumptions made (unattended run)**:
- "Within 10 m one third of the way" = range ≤ 10 m at the single node nearest 1/3 of the horizon (node 25).
- "Then moves away" formalized as a hard-to-soft keep-out: range ≥ 10 m at every node from 26 to the end (never re-enters the bubble); the "100 m ahead" endpoint is carried by the default terminal state, verified by a dedicated check.
- Chose the 10 m keep-out (rather than the 5 m scenario-KOZ floor) for the recede so "moves away" is actually enforced, with the runtime's standard 0.01 m soft margin.

**Final run** (marked `--final`): `scenarios/third_recede/runs/third_recede__close_frac-0.333333__close_range_m-10__ends_ahead_m-100__recede_radius_m-10/1` — solve **optimal** (20 SCP iterations), validation **PASS**, no errors.

**All checks as printed**:
- `[ok]  within_close_range_at_third`: worst **10 m** at step 25 (9298 s) (limit 10, tol 0.001)
- `[ok]  recedes_after_third`: worst **10.01 m** at step 26 (9670 s) (limit 10, tol 0.001)
- `[ok]  ends_100m_ahead`: worst **100 m** at step 74 (27523 s) (limit 100, tol 1)
- `[info] recede_after_third_between_nodes`: worst **0.000517** at step 35 (13017 s) (limit 0, tol 0.001)
- `[info] scenario_keep_out_between_nodes`: worst **−4.742** at step 25 (9298 s) (limit 0, tol 0.001)
- `[ok]  scenario_keep_out`: worst **10 m** at
```

`constraint_candidate_template_third_recede.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser comes within `close_range_m` (10 m) of the target one third of the way
through the trajectory, then moves away and ends `ends_ahead_m` (100 m) ahead of the target.

Constraints (math in README.md):
  1. within_close_at_third (convex, hard): at the node closest to `close_frac` of the trajectory,
     range to the target <= close_range_m. The runtime's scenario-wide keep-out (5 m, up to 80 %
     of the trajectory) is still active at that node, so the range there lands in [5, 10] m.
  2. recede_after_third (non-convex, soft): from the node after the one-third node to the end,
     range to the target >= recede_radius_m; the chaser leaves the close-range sphere and never
     re-enters it, i.e. it moves away. Enforced at the nodes and along the coasts between them.

"Ends 100 m ahead" is the default final state [0, 100, 0, 0, 0, 0] (ROE), enforced exactly by
the solver's terminal constraint; validation checks it (ends_100m_ahead).

See references/SCENARIO_API.md for the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    # Non-convex constraints are enforced softly (linearized + slack). The runtime gives its own
    # soft keep-out a 0.01 m margin for exactly this reason (SCENARIO_KOZ_MARGIN_M); do the same
    # here so the requested 10 m boundary is reliably satisfied. Checks and plots keep the
    # requested value.
    REDECE_MARGIN_M = 0.01

    def constraint_candidates(self, p):
        close_range = float(p.get("close_range_m", 10.0))
        close_frac = float(p.get("close_frac", 1.0 / 3))
        recede_radius = float(p.get("recede_radius_m", 10.0))
        recede_radius_enf = recede_radius + self.REDECE_MARGIN_M

        # Node closest to the requested fraction of the trajectory (1/3 of 74 -> node 25).
        close_node = int(round(close_frac * (self.n_time - 1)))

        return [
            # 1) Within 10 m of the target at the one-third node: inside a ball -> convex, exact.
            {
                "type": "convex",
                "label": "within_close_at_third",
                "trigger_condition": {"type": "time_window_idx",
                                      "start": close_node, "end": close_node, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= close_range,
                ],
            },
            # 2) Then moves away: outside the recede sphere from the next node to the end.
            #    Outside a ball is non-convex: row_func > 0 (violated) when inside the sphere.
            {
                "type": "non-convex",
                "label": "recede_after_third",
                "trigger_condition": {"type": "time_window_idx",
                                      "start": close_node + 1, "end": self.n_time - 1,
                                      "end_inclusive": True},
                "row_func": lambda z_row, psi_row: recede_radius_enf
                    - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_third_recede.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (constraint math in README.md):
  1. within_close_range_at_third: range <= close_range_m + tol at the one-third node.
  2. recedes_after_third:         range >= recede_radius_m - tol at every node after it.
  3. ends_100m_ahead:             final T position >= ends_ahead_m - tol (the default final
     state [0, 100, 0, 0, 0, 0] ROE, enforced exactly by the solver's terminal constraint).
"""
import numpy as np

from validation_tools import make_check, threshold_check

# Tolerances, fixed before looking at results:
TOL_RANGE_M = 1e-3   # node-level range checks (m)
TOL_AHEAD_M = 1.0    # 1 % of the requested 100 m along-track offset (m)


def _close_node(n_time, p):
    """Node index closest to the requested fraction of the trajectory."""
    return int(round(float(p.get("close_frac", 1.0 / 3)) * (n_time - 1)))


def run_all_validations(ctx):
    p = ctx.params
    rng = np.linalg.norm(ctx.pos, axis=1)
    close_node = _close_node(ctx.n_time, p)
    close_range = float(p.get("close_range_m", 10.0))
    recede_radius = float(p.get("recede_radius_m", 10.0))
    ends_ahead = float(p.get("ends_ahead_m", 100.0))

    checks = []

    # 1) "comes within 10 m of the target one third of the way through the trajectory"
    checks.append(make_check(
        "within_close_range_at_third", bool(rng[close_node] <= close_range + TOL_RANGE_M),
        value=float(rng[close_node]), limit=close_range, tol=TOL_RANGE_M, worst_index=close_node,
        units="m",
        detail=f"range to target at node {close_node} (one third of the trajectory) must be "
               f"<= {close_range:g} m; the scenario-wide keep-out keeps it >= 5 m there"))

    # 2) "then moves away": never inside the recede sphere again
    recede_idx = np.arange(close_node + 1, ctx.n_time)
    checks.append(threshold_check(
        "recedes_after_third", rng, recede_radius, kind="min", tol=TOL_RANGE_M, active=recede_idx,
        units="m",
        detail=f"range to target >= {recede_radius:g} m at every node after the one-third point "
               f"(nodes {close_node + 1}..{ctx.n_time - 1})"))

    # 3) "ends 100 m ahead": default final state [0, 100, 0, 0, 0, 0] ROE (100 m along +T)
    t_final = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "ends_100m_ahead", bool(t_final >= ends_ahead - TOL_AHEAD_M),
        value=t_final, limit=ends_ahead, tol=TOL_AHEAD_M, worst_index=ctx.n_time - 1, units="m",
        detail=f"final along-track (T) position must be >= {ends_ahead:g} m; "
               "set by the default final state [0, 100, 0, 0, 0, 0] ROE"))

    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


The scenario is complete and marked final. Here's the full report:

## Summary

**Scenario:** `dock_orbit_dv_budget` (mode: **create-new** from templates) — `/workspace/OCP Gen Results/rpod-constraint-integration/scenarios/dock_orbit_dv_budget/`

**Final run:** `.../runs/dock_orbit_dv_budget__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__max_dv_per_orbit_mps-0.0008/1` — solve **optimal**, validation **PASS**, marked final.

### Constraint math
The 75 nodes over the 5-orbit horizon are partitioned into 5 consecutive orbit windows $W_k = \{i : kP \le t_i < (k+1)P\}$ (final window includes the terminal node), $P$ = target period. The constraint is

$$\sum_{i \in W_k} \|a_i\|_2 \le 0.8\ \text{mm/s}, \quad k=0..4$$

where $a_i$ is the impulsive delta-v at node $i$. A sum of Euclidean norms is **convex**, so it's enforced exactly (hard, no slack) in every SCP subproblem — all 5 orbit-sum constraints are emitted once via the convex `constraint` lambda.

### Result — per-orbit delta-v (from the final trajectory)
| orbit 1 | orbit 2 | orbit 3 | orbit 4 | orbit 5 |
|---|---|---|---|---|
| 0.8000 mm/s | 0.7539 mm/s | 0.0000 mm/s | 0.7630 mm/s | 0.8000 mm/s |

The trajectory is a genuine docking, not a degenerate one: starts 100 m behind along-track (default state), coasts/burns down to 12 m at the keep-out boundary (node 59), approaches through the last orbit (12.5 → 0 m), and ends at the target with ~0 relative velocity. The budget is active (orbits 1 and 5 use the full 0.8 mm/s) but never exceeded.

### All checks as printed (final run)
- `[ok] max_dv_per_orbit`: worst 0.000799999 m/s (limit 0.0008, tol 1e-05) — per-orbit sums listed above
- `[ok] scenario_keep_out`: worst 12.0255 m (limit 5, tol 0.001) — ≥5 m until step 59
- `[ok] scenario_keep_out_between_nodes`: worst −6.94614 (limit 0) — *informational, not counted*
- `[ok] docks_at_end_not_early`: worst 0 nodes — no early docking

### Parameters & defaults chosen
- `max_dv_per_orbit_mps = 0.0008` (the requested 0.8 mm/s, parameterized)
- `initial_state_roe = [0, -100, 0, 0, 0, 0]` — default kept (100 m behind; the request gave no other start)
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — **changed from the default pass-by** because the requirement explicitly asks to *dock* with the target
- Scenario-wide keep-out (5 m until 80%) left at runtime default — not asked to change, and compatible (final approach falls in the last 20%, which carries its own budget)
- Check tolerance 1e-5 m/s (10 µm/s, 1.25% of the limit) chosen once up front: the constraint is hard-convex, satisfied to solver precision

### Assumptions stated
- "A single orbit" = one target orbital period; the horizon is split into the five calendar orbits $[kP, (k+1)P)$ and each burn counts toward the orbit containing its node time. (A sliding one-orbit window would be a stricter, different constraint.)
- Delta-v = sum of magnitudes of the impulsive burns (standard impulsive fuel metric).
- Figures: `dv_per_orbit_cumulative.png` s
```

`constraint_candidate_template_dock_orbit_dv_budget.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target at the end of the horizon while using no more than
0.8 mm/s of delta-v in any single (target) orbit.

The horizon spans 5 target orbits (75 nodes). The nodes are partitioned into 5
consecutive orbit windows  W_k = { i : k*P <= t_i < (k+1)*P }  (k = 0..3; the final
window includes the terminal node at t = 5*P), where P is the target orbital period.
The constraint is

    sum_{i in W_k} ||a_i||_2  <=  0.8 mm/s,      k = 0..4,

where a_i is the impulsive delta-v (RTN) at node i. A sum of Euclidean norms is convex,
so each orbit budget is a hard convex constraint (enforced exactly in every SCP
subproblem, no slack).

All five orbit-sum constraints are emitted once (at the first active node) so the same
cvxpy constraint is not added once per node.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_dv = float(p.get("max_dv_per_orbit_mps", 0.0008))
        period = float(param.period)
        tvec = np.asarray(self.tvec_sec, dtype=float)
        n_orbits = int(np.round(tvec[-1] / period))

        # Consecutive node indices for each target orbit.
        windows = []
        for k in range(n_orbits):
            t0, t1 = k * period, (k + 1) * period
            i0 = int(np.searchsorted(tvec, t0, side="left"))
            i1 = int(np.searchsorted(tvec, t1 + (1e-9 if k == n_orbits - 1 else 0.0), side="left")) - 1
            windows.append((max(i0, 0), max(i1, i0)))

        def orbit_budget(t):
            # Emit the per-orbit budgets exactly once, at the first active node.
            if t != 0:
                return []
            return [
                cp.sum([cp.norm(self.a[i]) for i in range(i0, i1 + 1)]) <= max_dv
                for i0, i1 in windows
            ]

        return [{
            "type": "convex",
            "label": "max_dv_per_orbit",
            "trigger_condition": "always",
            "constraint": orbit_budget,
        }]

```

`validation_dock_orbit_dv_budget.py`:

```python
"""Validation for this scenario: per-orbit delta-v budget.

One check: for each of the 5 target orbits, the sum of the impulsive |delta-v| magnitudes
at the nodes of that orbit must be <= max_dv_per_orbit_mps (default 0.8 mm/s).
"""
import numpy as np

from validation_tools import make_check


def _orbit_windows(tvec_sec):
    """Consecutive node index arrays, one per target orbit (final window includes the
    terminal node)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / 5.0
    n_orbits = int(np.round(tvec[-1] / period))
    windows = []
    for k in range(n_orbits):
        t0, t1 = k * period, (k + 1) * period
        mask = (tvec >= t0 - 1e-9) & (tvec < t1 + (1e-9 if k == n_orbits - 1 else 0.0))
        windows.append(np.flatnonzero(mask))
    return windows


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("max_dv_per_orbit_mps", 0.0008))
    # Tolerance chosen once, before seeing results: the constraint is a hard convex sum
    # of norms, satisfied to solver precision; 1e-5 m/s (10 um/s) is 1.25% of the limit.
    tol = 1e-5

    dv = np.linalg.norm(ctx.a, axis=1)  # impulsive |delta-v| at each node, m/s
    windows = _orbit_windows(ctx.tvec_sec)
    totals = np.array([dv[w].sum() for w in windows])
    worst = int(np.argmax(totals))

    detail = (
        "sum of impulsive |delta-v| per target orbit (mm/s): "
        + ", ".join(f"orbit {k + 1} = {t * 1e3:.4f}" for k, t in enumerate(totals))
        + f"; worst orbit {worst + 1} spans {int(windows[worst].size)} nodes"
    )
    return [
        make_check(
            "max_dv_per_orbit",
            bool(np.all(totals <= limit + tol)),
            value=float(totals[worst]),
            limit=limit,
            tol=tol,
            worst_index=int(windows[worst][0]) if windows[worst].size else None,
            units="m/s",
            detail=detail,
        )
    ]

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 14

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 18

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 19

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 20

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal
