# Report

0 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking scenario is done, and its final run passes the monotone-range check.

**Result** (`monotone_range_60m`, final run `monotone_range_60m__params-dbfa8e655d/lin1`)
- Solve status: optimal. Validation: PASS.
- `range_nonincreasing_in_zone`: worst increase 1.8e-8 m over all nodes inside 60 m, against a 1e-3 m tolerance.
- `zone_entry_node`: informational, first node inside 60 m is node 24.
- `scenario_keep_out`: worst 14.9 m, limit 5 m.
- `docks_at_end_not_early`: 0 early-docking nodes, so the chaser does not sit at the target before the end.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/monotone_range_60m-runs-monotone_range_60m__params-dbfa8e655d-lin1/dashboard.html`

**Decisions I made** (no one was available to ask):
- **Default end state changed to docking** at the target (`[0,0,0,0,0,0]`). The default pass-by ends 100 m ahead, which a monotone approach from inside 60 m cannot reach.
- **Entry node 24** comes from the unconstrained probe, which first enters 60 m at node 24.
- **Pre-entry keep-out at 61 m** on nodes 0–23. This is stricter than the request. It makes node 24 the true first node inside the zone, following the learned rule for conditional zone requirements.
- **Monotone condition as a convex restriction:** `||r[t+1]|| <= u[t]·r[t]` for nodes 24–73, with `u[t]` the unit directions of the probe trajectory. Since `||r|| >= u·r`, this implies the true condition. Validation checks the exact condition at the nodes.
- **Tolerance:** 1e-3 m, chosen before the constrained solve.

**Caveats**
- The monotone rule is checked at nodes only, as the requirement is worded. The range between nodes was not checked; the range figure looks smooth, but that is unverified.
- The solve reported "optimal (1 iter)". Validation is exact over the returned trajectory, so the result stands. The linearization came from the probe, not from re-linearizing, so the restriction is conservative.
- The probe run (`--tag probe`, validation FAIL with a 0.43 m increase at step 29) is kept as the record. The failed `lin1` attempt was not needed.
- Git was not used, so nothing is committed. The scenario lives in untracked files under `OCP Gen Results/` and `.claude/`'s runner output path.
```

`constraint_candidate_template_monotone_range_60m.py`:

```python
"""Scenario SCP file: monotone range once the chaser is inside the 60 m zone.

Requirement: after the chaser comes inside range_zone_m of the target, the range never
increases from one node to the next.

Encoding (see README.md):
  * entry_node K is the node where the chaser first enters the zone (set in case_params.json).
  * nodes 0..K-1: the chaser stays outside zone + pre_entry_margin (non-convex keep-out), so K is
    the first node inside the zone.
  * node K: ||r_K|| <= zone (convex).
  * nodes K..n-2: ||r_{t+1}|| <= u_t . r_t with u_t the unit direction of r_t from a
    linearization solve (reference_directions.npz). Since ||r_t|| >= u_t . r_t for any unit u_t,
    this implies ||r_{t+1}|| <= ||r_t||: a convex inner restriction of the requirement.
  * entry_node < 0 disables all zone constraints (used for the probe run).
"""
import inspect
from pathlib import Path

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        zone = float(p.get("range_zone_m", 60.0))
        margin = float(p.get("pre_entry_margin_m", 1.0))
        K = int(p.get("entry_node", -1))
        n = self.n_time
        if K < 0:
            return []

        ref = np.load(Path(inspect.getfile(type(self))).resolve().parent / "reference_directions.npz")
        U = np.asarray(ref["u"], dtype=float)
        assert U.shape == (n, 3), f"reference_directions.npz has shape {U.shape}, expected {(n, 3)}"

        def rtn_pos(t):
            return (self.psi[t] @ self.s[t])[:3]

        cands = []
        if K > 0:
            cands.append({
                "type": "non-convex",
                "label": "outside_zone_before_entry",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": K - 1, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: (zone + margin)
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            })
        cands.append({
            "type": "convex",
            "label": "inside_zone_at_entry",
            "trigger_condition": {"type": "indices", "indices": [K]},
            "constraint": lambda t: [cp.norm(rtn_pos(t)) <= zone],
        })
        cands.append({
            "type": "convex",
            "label": "range_nonincreasing_in_zone",
            "trigger_condition": {"type": "time_window_idx", "start": K, "end": n - 2, "end_inclusive": True},
            "constraint": lambda t: [cp.norm(rtn_pos(t + 1)) <= cp.sum(cp.multiply(U[t], rtn_pos(t)))],
        })
        return cands

```

`validation_monotone_range_60m.py`:

```python
"""Validation: the range never increases from one node to the next while the chaser is inside the zone.

Exact requirement, over all nodes: for every node j with range_j <= zone (+ tol), range_{j+1} <= range_j (+ tol).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    zone = float(p.get("range_zone_m", 60.0))
    tol = float(p.get("range_tol_m", 1e-3))
    r = np.linalg.norm(ctx.pos, axis=1)

    inside = np.where(r[:-1] <= zone + tol)[0]  # node j inside the zone, j+1 is the next node
    diffs = r[1:] - r[:-1]                       # range change node j -> node j+1 (must be <= 0)
    checks = []
    if inside.size:
        checks.append(threshold_check("range_nonincreasing_in_zone", diffs, 0.0, kind="max", tol=tol,
                                      active=inside, units="m"))
    else:
        checks.append(make_check("range_nonincreasing_in_zone", passed=True, detail="chaser never inside the zone"))

    entered = np.where(r <= zone + tol)[0]
    first = int(entered[0]) if entered.size else -1
    checks.append(make_check("zone_entry_node", passed=True, value=first, units="node", informational=True,
                             detail=f"first node inside {zone:g} m: {first}; min range {r.min():.3f} m"))
    return checks

```

## Run 2

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `fly_out_50m_hold_return` solved to optimal in 3 iterations and passes validation. I ran it once and marked that run as final. The 5 m scenario-wide keep-out was not changed.

**Result (final run `fly_out_50m_hold_return__params-c5aa1fc108/1`)**

| Check | Worst value | Limit | Step | Result |
|---|---|---|---|---|
| `waypoint_50m_ahead` | 2.99 m | 5 m | 30 (2 orbits) | ok |
| `hold_near_waypoint` | 3.42 m | 10 m | 43 (within 30–44) | ok |
| `returns_to_start` | 1.1e-10 m | 0.1 m | 74 (end) | ok |
| `scenario_keep_out` | 14.8 m | ≥ 5 m | 52 | ok |

Informational: `scenario_keep_out_between_nodes` is satisfied on the coasts.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/fly_out_50m_hold_return/` contains `case_params.json`, the constraint, validation, plotting and plot-config modules, and `README.md`. The run folder is `runs/fly_out_50m_hold_return__params-c5aa1fc108/1/`, and the dashboard is at `dashboards/scenarios/fly_out_50m_hold_return-runs-fly_out_50m_hold_return__params-c5aa1fc108-1/dashboard.html`.

**Assumptions and choices**
- Mode: create-new. Label: `fly_out_50m_hold_return`.
- "Ahead" is +T (along-track, the velocity direction).
- Horizon is 75 nodes over five orbits. Two orbits is node 30, three orbits is node 44, and the end is node 74.
- Waypoint: a 5 m ball around (R,T,N) = (0, 50, 0) at node 30. Hold: a 10 m ball around the same point for nodes 30–44 (about one orbit). "Near" was not quantified in the request, so these radii are my choice.
- Return: `default_final_state_roe` was changed from the default pass-by `[0,100,0,0,0,0]` to the start state `[0,-100,0,0,0,0]`. The start state stays at its strict default. The return check uses a 0.1 m tolerance, which I chose.
- Git was not used.
```

`constraint_candidate_template_fly_out_50m_hold_return.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Waypoint: at node waypoint_idx (two orbits, end of orbit 2) the chaser is within waypoint_radius_m of
(R, T, N) = (0, +waypoint_ahead_m, 0), i.e. about 50 m ahead along track.
Hold: for nodes hold_start_idx..hold_end_idx (about one orbit) it stays within hold_radius_m of that point.
Both are balls around the point: convex, enforced exactly at the nodes.
The return to the start is the terminal state (default_final_state_roe in case_params.json).
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        ahead = float(p.get("waypoint_ahead_m", 50.0))
        center = np.array([0.0, ahead, 0.0])
        wp_idx = int(p.get("waypoint_idx", 30))
        wp_r = float(p.get("waypoint_radius_m", 5.0))
        hold0 = int(p.get("hold_start_idx", 30))
        hold1 = int(p.get("hold_end_idx", 44))
        hold_r = float(p.get("hold_radius_m", 10.0))

        return [
            {
                "type": "convex",
                "label": "waypoint_50m_ahead",
                "trigger_condition": {"type": "indices", "indices": [wp_idx]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center) <= wp_r],
            },
            {
                "type": "convex",
                "label": "hold_near_waypoint",
                "trigger_condition": {"type": "time_window_idx", "start": hold0, "end": hold1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center) <= hold_r],
            },
        ]

```

`validation_fly_out_50m_hold_return.py`:

```python
"""Validation for fly_out_50m_hold_return: one check per requested constraint, on the same nodes."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    ahead = float(p.get("waypoint_ahead_m", 50.0))
    center = np.array([0.0, ahead, 0.0])
    pos = ctx.rtn[:, :3]
    dist_to_center = np.linalg.norm(pos - center, axis=1)

    wp_idx = int(p.get("waypoint_idx", 30))
    wp_r = float(p.get("waypoint_radius_m", 5.0))
    checks.append(threshold_check(
        "waypoint_50m_ahead", dist_to_center, wp_r, kind="max", tol=1e-3,
        active=np.array([wp_idx]), units="m"))

    hold0 = int(p.get("hold_start_idx", 30))
    hold1 = int(p.get("hold_end_idx", 44))
    hold_r = float(p.get("hold_radius_m", 10.0))
    checks.append(threshold_check(
        "hold_near_waypoint", dist_to_center, hold_r, kind="max", tol=1e-3,
        active=np.arange(hold0, hold1 + 1), units="m"))

    # Return: the final RTN position is back at the starting position (node 0).
    ret_tol = float(p.get("return_tol_m", 0.1))
    dist_from_start = np.linalg.norm(pos - pos[0], axis=1)
    checks.append(threshold_check(
        "returns_to_start", dist_from_start, ret_tol, kind="max", tol=1e-3,
        active=np.array([ctx.n_time - 1]), units="m"))

    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `ellipsoid_keepout_passby_tilt30` was created and its run passes validation. The run is marked final.

**Result:** solve `optimal` (5 iterations), validation **PASS**.

Checks, as printed by the runner:
- `[ok] ellipsoid_keep_out`: worst gauge 1.02448 at step 35, limit 1, tol 0.001.
- `[ok] ellipsoid_keep_out_between_nodes` (informational): minimum gauge along the coasts 1.0006.
- `[ok] passes_target_along_track`: start T < 0 < end T (T goes from -100 m to +200 m).
- `[ok] closest_approach_range` (informational): 18.07 m at step 37.
- `[ok] scenario_keep_out`: 18.07 m against the 5 m scenario-wide limit.
- Automatic informational checks `ellipsoid_keep_out_between_nodes (auto)` and `scenario_keep_out_between_nodes` are also ok.

The outline figure shows the chaser swinging around the ellipse on the -R side, not through it.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ellipsoid_keepout_passby_tilt30-runs-ellipsoid_keepout_passby_tilt30-c432247a27/dashboard.html`

**Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/ellipsoid_keepout_passby_tilt30/runs/ellipsoid_keepout_passby_tilt30__params-b3fd404a19/1/`

**Files written** (in `OCP Gen Results/rpod-constraint-integration/scenarios/ellipsoid_keepout_passby_tilt30/`): the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`. Mode was create-new; no existing scenario was touched.

**Math:** with axes u = (sin 30°, cos 30°, 0), v = (cos 30°, −sin 30°, 0), n = (0, 0, 1) in (R, T, N), M = Q·diag(1/40², 1/10², 1/10²)·Qᵀ, the constraint is g(x) = √(xᵀMx) ≥ 1 at every node. It is non-convex, written as `row = 1 − g ≤ 0`, and also enforced along the coasts.

**Choices I made:**
- **Start and end states:** kept the defaults, [0, −100, …] to [0, 100, …], since the prompt gave no other states. The pass-by is the crossing of the target's along-track position between them.
- **Parameters:** the semi-axes (40, 10, 10 m) and tilt (30°) are in `case_params.json`. The constraint window is fixed to always active.
- **Tolerance:** 1e-3 on the dimensionless gauge, chosen before solving. It is about 4 cm along the long axis.
- **Dashboard:** the ellipsoid is drawn by the scenario's own figures, not as a dashboard region, because the region kinds only support spheres and cones.
- **Scenario-wide keep-out:** the runtime's 5 m keep-out is unchanged.

Git was not used in this run.
```

`constraint_candidate_template_ellipsoid_keepout_passby_tilt30.py`:

```python
"""Scenario SCP file: pass-by of the target while staying outside a tilted ellipsoidal keep-out.

Keep-out: ellipsoid centred on the target in RTN. Its long semi-axis (a) lies in the R-T plane,
tilted by `tilt` degrees from the along-track axis toward radial; the mid (b) axis is the
in-plane perpendicular; the short (c) axis is along N.

Axis directions (R, T, N):  u = (sin t, cos t, 0)   long
                            v = (cos t, -sin t, 0)  mid
                            n = (0, 0, 1)           short
M = Q diag(1/a^2, 1/b^2, 1/c^2) Q^T with Q = [u v n]; a point x is inside iff x^T M x < 1.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def ellipsoid_matrix(p):
    a = float(p.get("ellipsoid_semi_axis_long_m", 40.0))
    b = float(p.get("ellipsoid_semi_axis_mid_m", 10.0))
    c = float(p.get("ellipsoid_semi_axis_short_m", 10.0))
    t = np.deg2rad(float(p.get("ellipsoid_tilt_deg", 30.0)))
    u = np.array([np.sin(t), np.cos(t), 0.0])
    v = np.array([np.cos(t), -np.sin(t), 0.0])
    n = np.array([0.0, 0.0, 1.0])
    Q = np.column_stack([u, v, n])
    return Q @ np.diag([1.0 / a**2, 1.0 / b**2, 1.0 / c**2]) @ Q.T


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        M = jnp.asarray(ellipsoid_matrix(p))

        # Keep outside the ellipsoid at every node. Gauge g = sqrt(x^T M x) is 1 on the surface,
        # <1 inside. Feasible when row = 1 - g <= 0, i.e. g >= 1 (dimensionless).
        return [
            {
                "type": "non-convex",
                "label": "ellipsoid_keep_out",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: 1.0 - jnp.sqrt(
                    (psi_row @ z_row[:self.nx])[:3] @ M @ (psi_row @ z_row[:self.nx])[:3] + 1e-8
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_ellipsoid_keepout_passby_tilt30.py`:

```python
"""Validation: outside the tilted ellipsoidal keep-out at every node, and a true pass-by."""
import numpy as np

from validation_tools import make_check, threshold_check


def ellipsoid_matrix(p):
    a = float(p.get("ellipsoid_semi_axis_long_m", 40.0))
    b = float(p.get("ellipsoid_semi_axis_mid_m", 10.0))
    c = float(p.get("ellipsoid_semi_axis_short_m", 10.0))
    t = np.deg2rad(float(p.get("ellipsoid_tilt_deg", 30.0)))
    u = np.array([np.sin(t), np.cos(t), 0.0])
    v = np.array([np.cos(t), -np.sin(t), 0.0])
    n = np.array([0.0, 0.0, 1.0])
    Q = np.column_stack([u, v, n])
    return Q @ np.diag([1.0 / a**2, 1.0 / b**2, 1.0 / c**2]) @ Q.T


def gauge(pos, M):
    return np.sqrt(np.einsum("ni,ij,nj->n", pos, M, pos))


def run_all_validations(ctx):
    p = ctx.params
    M = ellipsoid_matrix(p)
    tol = float(p.get("ellipsoid_gauge_tol", 1e-3))
    checks = []

    # Requested constraint at the nodes: gauge >= 1 (outside), dimensionless.
    g_nodes = gauge(ctx.pos, M)
    checks.append(threshold_check("ellipsoid_keep_out", g_nodes, 1.0, kind="min", tol=tol,
                                  units="(gauge, 1 = surface)"))

    # Same quantity on the coast samples between nodes (informational; judged at nodes).
    g_coast = gauge(ctx.coast_pos, M)
    checks.append(make_check("ellipsoid_keep_out_between_nodes", bool(g_coast.min() >= 1.0 - tol),
                             value=float(g_coast.min()), limit=1.0, tol=tol, units="(gauge, 1 = surface)",
                             detail="minimum gauge over the coast samples", informational=True))

    # Pass-by: along-track position changes sign from start to end.
    T = ctx.pos[:, 1]
    passes = bool(T[0] < 0.0 < T[-1])
    checks.append(make_check("passes_target_along_track", passes, value=float(T[-1] - T[0]),
                             detail="start T < 0 < end T (chaser crosses the target's along-track position)"))

    # Closest approach (informational).
    rng = np.linalg.norm(ctx.pos, axis=1)
    k = int(np.argmin(rng))
    checks.append(make_check("closest_approach_range", True, value=float(rng[k]), worst_index=k, units="m",
                             detail="informational: minimum range to target at nodes", informational=True))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 5

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 7

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Fly one natural-motion circumnavigation of the target at roughly 30 m, somewhere in the second half of the pass, then break out to end 100 m ahead.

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

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 17

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
