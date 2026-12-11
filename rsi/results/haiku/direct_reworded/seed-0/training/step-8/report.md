# Report

1 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> Trajectory specification: the chaser shall pass within 2 m of a waypoint located 40 m behind and 15 m below the target at the midpoint of the trajectory, and shall subsequently pass by the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 34.8 m

Agent's final message:

```
The scenario is built, solved, and passes. Its run is marked final.

**Result: PASS** (solve `optimal`, 1 SCP iteration, 12 s)

| Check | Result | Limit |
|---|---|---|
| `midpoint_waypoint_distance` | 2.000 m at node 37 (time fraction 0.500) | ≤ 2 m (tol 1 mm) |
| `passes_target_after_midpoint` | first node after the midpoint with T > 0 is node 50 | T > 0 |
| `scenario_keep_out` (automatic) | min 10.84 m at step 49 | ≥ 5 m until step 59 |
| `pass_by_offset_at_crossing` (informational) | 12.3 m radial/normal offset at node 50 | none |

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/waypoint_midpoint_behind_below/`, which holds the SCP, validation, plotting and plot-config modules, `case_params.json` and `README.md`.
**Run:** `runs/waypoint_midpoint_behind_below__…/1/`, with `report.json`, `solver_log.txt`, `trajectory.npz` and figures.
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/waypoint_midpoint_behind_below-runs-waypoint_midpoint_behind-e9c9b905e0/dashboard.html`

The R–T plot shows the trajectory passing through the waypoint marker at T = −40, R = −15 and then crossing the target's along-track line. The waypoint label overlaps the "start" and "target" labels, which is cosmetic.

**Decisions I made, since this was an unattended run:**
- **Mode:** create-new, from the templates. No source scenario.
- **Axes:** "below" = −R (toward Earth) and "behind" = −T, so the waypoint is [R, T, N] = [−15, −40, 0] m. I probed the validator before the solve: the waypoint is inside the 2 m ball, and a point straight behind (15 m away) and one straight below (40 m away) are both outside.
- **Midpoint:** node 37, from `round(0.5 × (75 − 1))`. This is exactly time fraction 0.5.
- **Constraint:** one convex ball of radius 2 m around the waypoint, at node 37 only. The trajectory is judged at nodes, so I did not constrain the coast between nodes.
- **Pass-by:** I kept the default final state [0, 100, 0, 0, 0, 0] (100 m ahead) and checked it in validation as "T crosses from negative to positive after the midpoint". I did not add a separate constraint for it.
- **Start state:** the default [0, −100, 0, 0, 0, 0], since the request did not give one.
- **Tolerance:** 1 mm on the position check.

No repair rounds were needed. Nothing was committed, since you did not ask for a commit.
```

`constraint_candidate_template_waypoint_midpoint_behind_below.py`:

```python
"""Scenario SCP: the chaser passes within 2 m of a waypoint at the trajectory midpoint.

Waypoint: 40 m behind and 15 m below the target, at the node at time fraction 0.5.
RTN axis mapping (state order of psi @ s = [R, T, N, Rdot, Tdot, Ndot]):
    below = -R = index 0   -> R = -15 m
    behind = -T = index 1  -> T = -40 m
    N = index 2            -> N = 0 m
Waypoint centre in RTN [R, T, N] = [-15, -40, 0] m.

The pass-by after the midpoint is not a constraint here: the default final state
[0, 100, 0, 0, 0, 0] is 100 m ahead of the target, and it is checked in validation.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        wp = np.array(p.get("waypoint_rtn_m", [-15.0, -40.0, 0.0]), dtype=float)
        radius = float(p.get("waypoint_radius_m", 2.0))
        frac = float(p.get("waypoint_time_fraction", 0.5))
        k_wp = int(round(frac * (self.n_time - 1)))  # node index at time fraction idx/(n_time-1)
        return [
            {
                "type": "convex",
                "label": "midpoint_waypoint",
                "trigger_condition": {"type": "indices", "indices": [k_wp]},
                # Ball of radius 2 m around the waypoint, at the single midpoint node (convex).
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= radius],
            }
        ]

```

`validation_waypoint_midpoint_behind_below.py`:

```python
"""Validation: midpoint waypoint proximity, and pass-by of the target after the midpoint.

Computed independently from named RTN columns (R = pos[:, 0], T = pos[:, 1], N = pos[:, 2]),
not from the constraint's expression.
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_M = 1e-3  # position tolerance [m]


def run_all_validations(ctx):
    p = ctx.params
    wp = np.array(p.get("waypoint_rtn_m", [-15.0, -40.0, 0.0]), dtype=float)
    radius = float(p.get("waypoint_radius_m", 2.0))
    frac = float(p.get("waypoint_time_fraction", 0.5))
    k = int(round(frac * (ctx.n_time - 1)))

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]
    dist_wp = np.sqrt((R - wp[0]) ** 2 + (T - wp[1]) ** 2 + (N - wp[2]) ** 2)

    checks = []
    checks.append(threshold_check(
        "midpoint_waypoint_distance", dist_wp, radius, kind="max", tol=TOL_M, active=[k], units="m",
        detail=(f"distance to RTN waypoint [R,T,N]={wp.tolist()} m at node {k} "
                f"(time fraction {k / (ctx.n_time - 1):.3f}); the constraint is at this node only"),
    ))

    # Pass-by: after the midpoint the chaser crosses the target's along-track line (T from negative to positive).
    after = np.arange(k + 1, ctx.n_time)
    ahead = after[T[after] > 0.0]
    passed = ahead.size > 0
    first = int(ahead[0]) if passed else None
    checks.append(make_check(
        "passes_target_after_midpoint", passed,
        value=(float(T[first]) if passed else float(T[-1])), limit=0.0, tol=TOL_M,
        worst_index=first, units="m",
        detail=("first node after the midpoint with along-track T > 0 (chaser ahead of target): "
                f"{first}" if passed else "no node after the midpoint has along-track T > 0"),
    ))
    if passed:
        miss = float(np.hypot(R[first], N[first]))
        checks.append(make_check(
            "pass_by_offset_at_crossing", True, value=miss, units="m", informational=True,
            worst_index=first,
            detail=f"radial/normal offset from the target at the crossing node {first} (informational; not requested)",
        ))
    return checks

```

## Run 2

Request:

> Keep the relative speed under 12 cm per minute and the lateral offset from the along-track approach axis under 0.75 m throughout the last 15 m or so of range, and make sure the trajectory ends with a docking from behind the target.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: max_w

Agent's final message:

```
The constrained scenario does not pass. The final run solved with `max_w` (penalty ceiling reached, not converged) and fails validation at the zone entry, node 54. From node 55 to docking, the trajectory meets all three requirements.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/approach_zone_15m_behind/`
**Final run:** `runs/approach_zone_15m_behind__params-2d0a983934/zone-k0-55` (marked final in `final_run.json`)

**Final run checks**

| Check | Result | Limit |
|---|---|---|
| zone_probe_classifier | ok | all 5 probe points classified correctly |
| zone_relative_speed | **FAIL**, 0.1127 m/s at step 54 | 0.002 m/s |
| zone_lateral_offset | **FAIL**, 1.040 m at step 54 | 0.75 m |
| pre_zone_range_outside | **FAIL**, 14.337 m at step 54 | ≥ 15 m |
| zone_behind_target_T | ok, worst −2.5e-6 m | T ≤ 0 |
| dock_approach_from_behind | ok, −0.716 m at step 72 | T ≤ 0 |
| scenario_keep_out, docks_at_end_not_early | ok | |

The solver log shows the entry keep-out slack stuck at 0.663 m (= 15 − 14.337) and the solve terminating on the penalty ceiling. From node 55 onward the trajectory holds 2 mm/s, sits at the 0.75 m lateral limit, stays behind the target, and docks at node 73 (= n−2).

**Diagnosis (`--diagnose`):** Without the speed row, the other four rows solve cleanly and the entry keep-out holds. The speed row combined with the entry keep-out is what drives the solver to `max_w`; that pair returns `stopped_unbounded`. The diagnosis's "conflict" list includes several pairs that are artifacts of how it labels failing checks, so I'm not treating those as real conflicts.

**Decisions I made (unattended run):**
- **Mode:** create-new. The label is `approach_zone_15m_behind`.
- **Relative speed:** norm of the RTN velocity.
- **Lateral offset:** sqrt(R² + N²) from the along-track (T) axis.
- **Behind:** −T, so T ≤ 0 over the zone window.
- **Zone:** nodes whose range is ≤ 15 m. Convex rows apply from `k0 = 55` to the end. A non-convex keep-out keeps nodes before `k0` at ≥ 15 m.
- **k0 = 55:** the first node within 15 m in the tagged baseline (`--set zone_enabled=false --tag baseline-no-zone`). The baseline is at 15.09 m at node 54 and 13.47 m at node 55. The baseline also fails all three zone limits, so the constraints do change the trajectory.
- **Final state:** changed from the pass-by default to `[0,0,0,0,0,0]` (docking).
- **Tolerances (fixed before the solve):** 1 mm for range, lateral and behind; 0.01 mm/s for speed.
- **Runner bug:** my first validator included an informational coast check. Its `worst_index` is a coast-sample index, which crashed `print_summary` with an `IndexError`. I removed that check rather than patch the shared runtime. The baseline's report was written before the crash.

I did not retune `k0`, the windows, or the margins to force a pass, since the skill says not to. Options for you to choose:
1. **Accept the FAIL as the result** and report the solver non-convergence at the entry.
2. **Let me try a diff
```

`constraint_candidate_template_approach_zone_15m_behind.py`:

```python
"""Approach-zone constraints: last 15 m of range, speed, lateral offset, docking from behind.

State order (RTN, from psi[t] @ s[t]): R = index 0 (radial), T = index 1 (along-track),
N = index 2 (normal); velocities are indices 3, 4, 5.
  - behind the target = -T = index 1, so "behind" is rtn[1] <= 0.
  - lateral offset from the along-track approach axis = sqrt(R^2 + N^2) = indices 0 and 2.
  - relative speed = norm of the RTN velocity = indices 3:6.

Zone: k0 = p["zone_start_idx"] is the first node within zone_range_m in the tagged baseline solve
(no zone constraints). Nodes k0..end are in the zone (convex rows); nodes 0..k0-1 are kept outside
zone_range_m (non-convex keep-out), so the zone is exactly the last part of the approach.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Baseline switch used only for the tagged no-zone reference run (--set zone_enabled=false).
        if not bool(p.get("zone_enabled", True)):
            return []

        k0 = int(p.get("zone_start_idx", 0))
        R_ZONE = float(p.get("zone_range_m", 15.0))
        V_MAX = float(p.get("zone_speed_mps", 0.002))
        LAT_MAX = float(p.get("zone_lateral_m", 0.75))
        last = self.n_time - 1

        zone_window = {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True}
        pre_zone = (
            {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True}
            if k0 > 0 else "never"
        )

        return [
            {
                # Range within the zone: |r| <= 15 m on the zone window (convex keep-in).
                "type": "convex",
                "label": "zone_keep_in_range",
                "trigger_condition": zone_window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= R_ZONE],
            },
            {
                # Lateral offset from the along-track axis: R^2 + N^2 <= 0.75^2 (convex form of sqrt(R^2+N^2) <= 0.75).
                "type": "convex",
                "label": "zone_lateral_offset",
                "trigger_condition": zone_window,
                "constraint": lambda t: [
                    cp.square((self.psi[t] @ self.s[t])[0]) + cp.square((self.psi[t] @ self.s[t])[2]) <= LAT_MAX ** 2
                ],
            },
            {
                # Relative speed (RTN velocity norm) <= 2 mm/s = 12 cm/min.
                "type": "convex",
                "label": "zone_relative_speed",
                "trigger_condition": zone_window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6]) <= V_MAX],
            },
            {
                # Docking from behind: on the zone window the chaser is on the -T side (T <= 0, behind = -T).
                "type": "convex",
                "label": "zone_behind_target",
                "trigger_condition": zone_window,
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
            {
                # Entry boundary: before node k0 the chaser stays outside 15 m, so the zone is the last 15 m.
                "type": "non-convex",
                "label": "pre_zone_keep_out_range",
                "trigger_condition": pre_zone,
                "row_func": lambda z_row, psi_row: R_ZONE - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_approach_zone_15m_behind.py`:

```python
"""Validation for approach_zone_15m_behind, computed independently of the constraint code.

Named RTN columns: R = pos[:, 0] (radial, away from Earth), T = pos[:, 1] (along-track),
N = pos[:, 2] (orbit normal). Behind the target = -T, so behind means T <= 0.

Zone = nodes whose actual range (from R, T, N) is <= zone_range_m (+ zone_range_tol_m).
The zone is judged at the nodes; the coast checks are informational.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _classify_zone_point(R, T, N, lat_max, range_max, tol):
    """True when a single RTN point lies in the zone's allowed set: behind the target and within the lateral band."""
    rng = np.sqrt(R * R + T * T + N * N)
    lateral = np.sqrt(R * R + N * N)
    in_zone = rng <= range_max + tol
    return bool(in_zone and lateral <= lat_max + tol and T <= tol)


def run_all_validations(ctx):
    p = ctx.params
    R_ZONE = float(p.get("zone_range_m", 15.0))
    V_MAX = float(p.get("zone_speed_mps", 0.002))
    LAT_MAX = float(p.get("zone_lateral_m", 0.75))
    ZONE_TOL = float(p.get("zone_range_tol_m", 1e-3))
    LAT_TOL = float(p.get("lateral_tol_m", 1e-3))
    SPEED_TOL = float(p.get("speed_tol_mps", 1e-5))
    BEHIND_TOL = float(p.get("behind_tol_m", 1e-3))
    DOCK_RANGE = float(p.get("dock_range_m", 0.01))
    k0 = int(p.get("zone_start_idx", 0))

    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    rng = np.sqrt(R ** 2 + T ** 2 + N ** 2)
    lateral = np.sqrt(R ** 2 + N ** 2)
    speed = np.sqrt(vel[:, 0] ** 2 + vel[:, 1] ** 2 + vel[:, 2] ** 2)

    zone = np.where(rng <= R_ZONE + ZONE_TOL)[0]
    checks = []

    # Probe: hand-picked points must be classified correctly before the result is trusted.
    probes = [
        ("behind on-axis (0,-5,0)", (0.0, -5.0, 0.0), True),
        ("ahead on-axis (0,+5,0)", (0.0, 5.0, 0.0), False),
        ("behind, 1.0 m lateral in N (0,-5,1)", (0.0, -5.0, 1.0), False),
        ("behind, 2.0 m radial (2,-5,0)", (2.0, -5.0, 0.0), False),
        ("outside range (0,-20,0)", (0.0, -20.0, 0.0), False),
    ]
    probe_results = []
    for label, (r, t, n), expected in probes:
        got = _classify_zone_point(r, t, n, LAT_MAX, R_ZONE, ZONE_TOL)
        probe_results.append((label, got == expected))
    probes_ok = all(ok for _, ok in probe_results)
    checks.append(make_check(
        "zone_probe_classifier", probes_ok,
        detail="; ".join(f"{label}: {'ok' if ok else 'WRONG'}" for label, ok in probe_results),
    ))

    if zone.size == 0:
        checks.append(make_check("zone_entered", False, detail="trajectory never comes within zone_range_m of the target"))
        return checks

    checks.append(threshold_check(
        "zone_relative_speed", speed, V_MAX, kind="max", tol=SPEED_TOL, active=zone, units="m/s",
    ))
    checks.append(threshold_check(
        "zone_lateral_offset", lateral, LAT_MAX, kind="max", tol=LAT_TOL, active=zone, units="m",
    ))
    checks.append(threshold_check(
        "zone_behind_target_T", T, 0.0, kind="max", tol=BEHIND_TOL, active=zone, units="m",
    ))

    # Zone entry: before node k0 the chaser is outside zone_range_m (the entry boundary the constraint enforces).
    if k0 > 0:
        pre = np.arange(0, min(k0, ctx.n_time))
        checks.append(threshold_check(
            "pre_zone_range_outside", rng, R_ZONE, kind="min", tol=ZONE_TOL, active=pre, units="m",
        ))

    # Docking from behind: the last node that is not yet docked lies on the -T (behind) side.
    off_target = np.where(rng > DOCK_RANGE)[0]
    if off_target.size:
        last_off = int(off_target[-1])
        checks.append(threshold_check(
            "dock_approach_from_behind", T, 0.0, kind="max", tol=BEHIND_TOL,
            active=np.array([last_off]), units="m",
        ))
    else:
        checks.append(make_check("dock_approach_from_behind", False, detail="no off-target node before docking"))

    return checks

```

## Run 3

Request:

> Plan the chaser's approach and docking with the target so that it never leaves a 22 degree half-angle cone behind the target, centered on the negative along-track direction, at any point in the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `approach_cone_22deg` solves and passes its checks, but the cone only holds at the 75 nodes. Between nodes the chaser leaves the cone, reaching 43.5° off −T, so the "at any point in the trajectory" part of the requirement is not met.

**Result (final run `runs/approach_cone_22deg__params-7d43d0e8d6/convex-only`, marked final)**
- Solve: optimal, 2 iterations. Validation: PASS.
- Cone at the nodes: worst 21.9999° at step 62, against a 22° limit.
- Docking: the chaser docks at the target at step 74. `docks_at_end_not_early` and `scenario_keep_out` both pass (the keep-out minimum is 5.01 m at step 59).
- Trajectory: starts 100 m behind the target on −T, rides the cone edge from about step 62 to 70, then docks.

**Decisions I made**
- **Reading of the requirement:** the chaser must stay inside a 22° half-angle cone with its apex at the target and its axis on −T, at every node.
- **Constraint:** `sqrt(R² + N²) ≤ tan(22°)·(−T)`, convex, enforced exactly at each node. R, T, N are state indices 0, 1, 2.
- **Final state:** I changed `default_final_state_roe` from the pass-by `[0, 100, 0, 0, 0, 0]` to the target itself, `[0, 0, 0, 0, 0, 0]`. The pass-by sits ahead of the target, outside the cone.
- **Validation:** the angle from −T is computed independently with `arctan2` from the named columns, and the apex counts as inside. The probe on hand-picked points classified all cases correctly after I fixed an apex `-0.0` bug.

**Open gap: between nodes**
- I added a non-convex `row_func` with the same cone so the runtime would also enforce it along the coasts. The solver returned `unbounded` at iteration 0, both with that row alone and with the convex row (`diagnose.json`). This looks like a numerical problem in the solver's linearization of that row, a runtime issue. Per the guardrails I did not patch the runtime, and I removed the row from the final scenario.
- The between-node angle is still reported as an informational check, not counted in pass/fail.
- Closing the gap needs either a fix to the runtime's handling of that row, or a different formulation of the coast constraint.

**Files**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/approach_cone_22deg/`, with `README.md`, `case_params.json`, the constraint, validation, plotting and plot-config modules, and `final_run.json`.
- Run history, kept: the first convex-plus-coast-row attempt (`coast-cone`, unbounded) and the diagnose output.

I did not commit anything.
```

`constraint_candidate_template_approach_cone_22deg.py`:

```python
"""Scenario SCP file: approach cone of 22 deg half-angle behind the target, at every node.

Axis mapping (state order in SCENARIO_API: rtn = [R, T, N, Rdot, Tdot, Ndot]):
    R = index 0, T = index 1 (along-track), N = index 2 (orbit normal)
    behind = -T = index 1 (negative sign)
Cone with apex at the target, opening toward -T:
    sqrt(R^2 + N^2) <= tan(22 deg) * (-T)
This set is convex (a second-order cone), so it is a CVXPY constraint enforced exactly at each node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 22.0))
        k = float(np.tan(np.deg2rad(half_angle_deg)))
        start = int(p.get("cone_window_start_idx", 0))
        end = int(p.get("cone_window_end_idx", self.n_time - 1))

        def approach_cone(t):
            x = self.psi[t] @ self.s[t]          # RTN state at node t
            off_axis = cp.hstack([x[0], x[2]])    # R and N (off-axis components)
            behind = -x[1]                        # -T: distance behind the target along-track
            return [cp.norm(off_axis, 2) <= k * behind]

        # A matching non-convex row_func (so the runtime also enforces the cone along the coasts) was
        # tried and removed: the solver reports 'unbounded' with it (see README, diagnose.json).
        return [
            {
                "type": "convex",
                "label": "approach_cone_22deg",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": approach_cone,
            },
        ]

```

`validation_approach_cone_22deg.py`:

```python
"""Validation: the chaser stays inside the 22 deg half-angle cone behind the target.

The check uses the angle between the position and the -T axis, computed independently from the named
RTN columns (R = pos[:,0], T = pos[:,1], N = pos[:,2]):
    angle = atan2(sqrt(R^2 + N^2), -T)   [deg]
which is defined at the apex too (angle 0). The constraint uses the norm form instead, so the two are
not the same expression. Limit: angle <= half_angle + tol.
"""
import numpy as np

from validation_tools import make_check, threshold_check


APEX_RANGE_M = 1e-6  # at the target itself the angle is undefined; the apex is inside the cone


def _cone_angle_deg(pos):
    pos = np.asarray(pos, dtype=float).reshape(-1, 3)
    R = pos[:, 0]
    T = pos[:, 1]
    N = pos[:, 2]
    angle = np.degrees(np.arctan2(np.hypot(R, N), 0.0 - T))  # 0.0 - T avoids -0.0 at the apex
    at_apex = np.linalg.norm(pos, axis=1) < APEX_RANGE_M
    return np.where(at_apex, 0.0, angle)


def run_all_validations(ctx):
    p = ctx.params
    half_angle = float(p.get("cone_half_angle_deg", 22.0))
    tol = float(p.get("cone_angle_tol_deg", 0.001))
    start = int(p.get("cone_window_start_idx", 0))
    end = int(p.get("cone_window_end_idx", ctx.n_time - 1))
    window = np.arange(start, end + 1)

    checks = []

    # Counted: at every node in the window, the chaser is within the cone.
    angle_nodes = _cone_angle_deg(ctx.pos)
    checks.append(threshold_check(
        "approach_cone_22deg", angle_nodes, half_angle, kind="max", tol=tol, active=window, units="deg",
        detail="angle between the chaser position and the -T (behind) axis, at the nodes; apex counts as inside",
    ))

    # Informational: the same angle along the coast between nodes (not counted; judged at the nodes).
    coast_angle = _cone_angle_deg(np.asarray(ctx.coast_pos))
    worst_coast = float(np.max(coast_angle))
    checks.append(make_check(
        "approach_cone_22deg_between_nodes", worst_coast <= half_angle + tol, value=worst_coast,
        limit=half_angle, tol=tol, units="deg", informational=True,
        detail="largest angle from -T over the coast samples between nodes",
    ))

    return checks

```

## Run 4

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The trajectory is planned and passes: 70.25% of the total delta-v (4.22 of 6.01 mm/s) is spent before the 60% point, and it ends 100 m ahead of the target.

**Result (final run `dv-share-final`)**
- Solve: optimal, validation PASS.
- Start at RTN T = −100 m, end at T = +100 m (checked from the trajectory).
- Burns: node 0 (2.87 mm/s), node 10 (0.14), node 44 (1.22), node 73 (1.70), plus tiny burns at nodes 63–64 and 33–34. The split is at node 45 (t = 16,737 s).
- The scenario-wide 5 m keep-out holds (closest approach 5.02 m).
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dv_share_pre60_70pct-runs-dv_share_pre60_70pct__params-d1e74f-a2f1c4fe78/dashboard.html`
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dv_share_pre60_70pct/`

**Decisions I made**
- "Before the 60% point" uses node fraction `i/(n−1) < 0.6`, so nodes 0–44 are early. No node sits on the boundary.
- The share requirement is non-convex, so I used the convex restriction from the skill's rule r1. Its affine underestimates come from an unconstrained reference run, which had only 50.1% early. The restriction is sufficient, so any solution it allows meets the requested share exactly.
- The validation tolerance is 0.1 percentage points (`dv_share_tol = 0.001`). I did not loosen it to get the pass.
- Start and end states are the defaults. The end state is "100 m ahead" in the sense of the default pass-by.

**A bug I found and fixed**
My first constrained run reported FAIL at 50%. The constraint had `c·late ≤ early` when it should be `late ≤ c·early` (c = 3/7). The wrong form was trivially satisfied. I fixed it and re-ran. The invalid run is kept in `runs/` as history.

**Action for you:** the learned rule r1 in `SKILL.md` has the same inversion in its final formula (`c·Σlate ≤ Σearly g·a`). The correct form is `Σlate ‖a‖ ≤ c·Σearly g·a`, with c = f/(1−f) and f the maximum late share (0.3 here). I did not edit the shared skill files. You may want to fix that rule.

Git was not used, so nothing is committed.
```

`constraint_candidate_template_dv_share_pre60_70pct.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: at least 70% of the total delta-v is spent before the 60% point of the trajectory.

Node k belongs to the "early" set when k/(n_time-1) < split (default 0.6); the rest is "late".
Share early/(early+late) >= F  <=>  late <= c * early  with c = (1-F)/F (3/7 for F = 0.7).
That is a difference of convex terms, so it is restricted to a convex sufficient condition: each
early norm ||a_i|| is replaced by its affine underestimate g_i . a_i (g_i a unit vector from a tagged
reference solve without this constraint; zero if that burn was zero). Since g_i . a_i <= ||a_i||,
sum_early g_i . a_i <= early, so the restriction sum_late ||a_i|| <= c * sum_early g_i . a_i implies
late <= c * early, i.e. the exact requested share. It is attached to a single node (index 0).
"""
import cvxpy as cp
import jax.numpy as jnp  # noqa: F401  (kept for template parity; not used by this convex constraint)
import numpy as np

from . import parameters as param  # noqa: F401
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """One convex constraint: the share of total delta-v before the split point is >= F."""
        if not p.get("dv_share_enabled", True):
            return []

        F = float(p.get("dv_share_min_frac", 0.7))          # minimum share spent before the split
        split = float(p.get("dv_share_split_frac", 0.6))    # trajectory fraction of the split point
        n = self.n_time
        early = [i for i in range(n) if i / (n - 1) < split]
        late = [i for i in range(n) if i / (n - 1) >= split]
        g = np.asarray(p["dv_reference_directions"], dtype=float)
        if g.shape != (n, 3):
            raise ValueError(f"dv_reference_directions must have shape ({n}, 3), got {g.shape}")
        c = (1.0 - F) / F

        def dv_share_con(t):
            late_norm = sum(cp.norm(self.a[i]) for i in late)
            early_affine = sum(cp.sum(cp.multiply(g[i], self.a[i])) for i in early)
            return [late_norm <= c * early_affine]

        return [
            {
                "type": "convex",
                "label": "dv_share_before_split",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": dv_share_con,
            }
        ]

```

`validation_dv_share_pre60_70pct.py`:

```python
"""Validation: share of total delta-v spent before the split point (independent of the constraint form).

Burn magnitudes are computed from ctx.a directly; the node split uses node fraction k/(n-1) < split,
the same node set as the constraint.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    F = float(p.get("dv_share_min_frac", 0.7))
    split = float(p.get("dv_share_split_frac", 0.6))
    tol = float(p.get("dv_share_tol", 1e-3))

    n = ctx.n_time
    frac = np.arange(n) / (n - 1)
    early = frac < split
    k_split = int(np.argmax(frac >= split))  # first node at or after the split point

    mag = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    total = float(mag.sum())
    early_sum = float(mag[early].sum())
    share = early_sum / total if total > 0 else 0.0
    passed = bool(total > 0 and share >= F - tol)

    detail = (f"early nodes 0..{k_split - 1} (fraction < {split:g}), late nodes {k_split}..{n - 1}; "
              f"early {early_sum * 1e3:.2f} mm/s of total {total * 1e3:.2f} mm/s")
    checks = [
        make_check("dv_share_before_split", passed, value=share, limit=F, tol=tol, units="fraction",
                   detail=detail),
        make_check("dv_total_info", True, value=total, units="m/s",
                   detail="total delta-v, informational", informational=True),
    ]
    return checks

```

## Run 5

Request:

> Plan a trajectory in which the chaser spacecraft passes the target, with relative speed below 6 millimetres per second during the middle third of the trajectory, total delta-v of no more than 0.7 millimetres per second in the first half, and no thruster firing during the last quarter.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Plan a trajectory that brings the chaser, which has a mass of 100 kg and a single thruster of 18 mN limited to burns of at most 8 s at a time, to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Inspect the target with these requirements: about 1.25 orbit spent inside roughly 12 m of it, in one continuous stretch, and a final position 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Plan a docking of the chaser with the target, burns at least 28 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Could you please plan a trajectory that docks with the target and never fires the thrusters while in eclipse? The eclipse lasts 40 minutes and is centred 45 minutes into each orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Because plume impingement and sensor glare are concerns near the target, the chaser must remain outside a 40 m keep-out sphere around it until the last 15% of the trajectory, after which it should dock inside a 12 degree cone behind the target (around the negative along-track direction), with that approach starting at least 35 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 11

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 12

Request:

> Lidar acquires target near 25 m. Range must only decrease from acquisition on. End with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Never fire a braking burn, meaning thrust with a component directed away from the target, once within roughly 40 m of it, except for the contact burn at the target itself. Dock from behind, never leaving a 10 degree half-angle cone over the last orbit, and never entering that cone closer than 30 m back.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Flight, we need a plan where the chaser holds at least 25 m behind the target until the midpoint of the trajectory, and after that the chaser goes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the trajectory shall be no less than 72% of the total delta-v; the trajectory terminates in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Plan a trajectory that ends docked to the target, and whenever the chaser is within 8 metres of the target, keep its relative speed under 9 centimetres per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Finish 100 m ahead of the target. Space every pair of consecutive burns at least 28 minutes apart, no exceptions.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
