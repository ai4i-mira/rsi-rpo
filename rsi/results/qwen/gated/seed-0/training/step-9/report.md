# Report

3 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 0.0323 mm/s

Agent's final message:

```


**Scenario complete — validation: PASS** (solver: `optimal`, 5 iterations).

## What was built

`/workspace/OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_cone_plume/` — 5 files per the skill (constraint candidate, validation, plotting, plot config, `case_params.json` + README), plus the run folder and dashboard. The passing run is marked as the scenario's final run (`final_run.json`).

**Resulting trajectory** (5 orbits, 75 nodes, initial state `[0,−100,0,0,0,0]` 100 m behind, final = target):
- Free drift until the last orbit; **enters at node 60 with T = exactly −20.000 m** (20.17 m range, 2.6 m off-axis)
- Trims of 0.6–3.2 mm/s from node 65 on, riding a corridor ~1.2 m back / ~0.06 m off-axis, **docks at node 73 with a 3.2 mm/s contact burn**
- **Cone**: node margins ≤ 3.2e-7 m; worst between-nodes margin **2.8 cm** (tolerance 10 cm) — inside the 15° cone continuously over the last orbit
- **Plume rule**: every burn within 30 m has a·r ≤ 0 (thrust toward the target or transverse; the three slightly-braking trims all point toward the target, so their plume is emitted away from it). The only purely braking burn is the 3.2 mm/s contact burn at the target — the exempt one.

## Defaults I chose (documented in the README)

1. **Cone definition**: 15° *half*-angle, apex at target, axis −T: `√(R²+N²) ≤ tan15°·(−T)`; "last orbit" = time fraction ≥ 0.8 → nodes 60–74 (enforced from node 59 so the coast into the window starts inside).
2. **Entry**: "enter at least 20 m behind" = `−T ≥ 20 m` at the first last-orbit node (the solver met it exactly).
3. **Plume rule**: active where range ≤ 30 m, rows 0…n−3 (contact row n−2 exempt, terminal row n−1 has no dynamics); forbidden = braking (a·v<0) AND away-pointing (a·r>0), modeled as the non-convex row metric `h = min(a·r/‖r‖, −a·v/‖v‖) ≤ 0` (soft denominators, coast: false since burns are impulsive).
4. **Docking intent**: final ROE state set to `[0,0,0,0,0,0]` (the requirement says "dock", not pass-by).
5. **Tolerances** (pre-chosen before the first run): cone 1e-3 m at nodes / 0.1 m on coast samples; standoff 1e-3 m; plume 1e-3 m/s.

## One iteration worth noting

Run 2 passed everything except the *continuous* cone: convex constraints are node-enforced, so the optimal path rode the cone boundary and the 6-min final coast bulged **10.06 cm** out (limit 10 cm, failed by 0.6 mm). Per the skill's "require 2.01 to guarantee 2" rule I did **not** loosen the check — I inset the enforced cone by an explicit **0.25 m parallel offset** on nodes 59–72 (a constant offset is infeasible at the apex, so nodes 73–74, the target itself, enforce the exact cone and satisfy it trivially). That forces the final approach on-axis within ~1 m of the target; the bulge dropped to 2.8 cm and the run converged `optimal`. All checks remain at the requested 15°/20 m/30 m values.

Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_cone_plume-runs-dock_behind_cone_plume__params-73
```

`constraint_candidate_template_dock_behind_cone_plume.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target from behind.
  (1) Last-orbit approach cone: over the last orbit the chaser stays inside a 15 deg
      cone around the -T axis with its apex at the target, and it enters that cone
      (the first node of the last orbit) at least 20 m behind the target. The cone is
      enforced with a small explicit inner offset (cone_enforce_offset_m, 0.25 m) on
      nodes k_cone0..n-3 so the trajectory also stays inside the 15 deg cone BETWEEN
      nodes (the final coast otherwise bulges ~0.1 m out while the nodes ride the
      boundary); the offset is infeasible at the apex, so nodes n-2..n-1 (the target
      itself) enforce the exact cone, which they satisfy trivially.
  (2) Plume impingement: while within 30 m of the target, no impulsive burn may both
      brake (thrust against the relative velocity, a.v < 0) and have a thrust
      component directed away from the target (a.r > 0). The contact burn at the
      target itself (the last burn, row n_time-2) is exempt.

RTN at step t: rtn = psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot], target at the origin.
See references/SCENARIO_API.md for the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        tan_half = np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 15.0))))
        offset = float(p.get("cone_enforce_offset_m", 0.25))
        entry_m = float(p.get("entry_standoff_m", 20.0))
        plume_range = float(p.get("plume_range_m", 30.0))
        eps_r = float(p.get("plume_eps_r_m", 0.5))
        eps_v = float(p.get("plume_eps_v_mps", 1e-3))
        frac = float(p.get("last_orbit_start_frac", 0.8))

        # First node on/after the last-orbit boundary (the horizon is five target orbits).
        k_entry = int(np.ceil(frac * (n - 1)))
        # Enforce the cone from one node before the window opens so the coast into the
        # window begins inside the region (convex constraints are node-enforced only).
        k_cone0 = max(0, k_entry - 1)

        def rtn(t):
            return self.psi[t] @ self.s[t]

        candidates = []

        # (1) Approach cone over the last orbit, apex at the target, axis -T:
        #     off-axis distance (R, N) <= tan(half_angle) * distance along the axis (-T)
        #     - offset, where offset is a small explicit inner margin (0.25 m) that
        #     guarantees the 15 deg cone holds between nodes as well (node-enforced
        #     convex constraints leave a ~0.1 m mid-coast bulge on the final approach
        #     when the trajectory rides the boundary). The constant offset is
        #     infeasible at the apex (it would read off <= -offset at the target), so
        #     the last two nodes (n-2, n-1: the target itself) enforce the exact cone.
        candidates.append({
            "type": "convex",
            "label": "last_orbit_approach_cone",
            "trigger_condition": {"type": "time_window_idx",
                                  "start": k_cone0, "end": n - 3, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm(cp.vstack([rtn(t)[0], rtn(t)[2]]))
                <= tan_half * (-rtn(t)[1]) - offset
            ],
        })
        candidates.append({
            "type": "convex",
            "label": "last_orbit_approach_cone_apex",
            "trigger_condition": {"type": "time_window_idx",
                                  "start": n - 2, "end": n - 1, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm(cp.vstack([rtn(t)[0], rtn(t)[2]])) <= tan_half * (-rtn(t)[1])
            ],
        })

        # (1b) Cone entry standoff: at the first node of the last orbit the chaser is at
        #      least entry_m behind the target along the cone axis (no early/late entry).
        candidates.append({
            "type": "convex",
            "label": "cone_entry_standoff",
            "trigger_condition": {"type": "indices", "indices": [k_entry]},
            "constraint": lambda t: [-rtn(t)[1] >= entry_m],
        })

        # (2) Plume impingement rule. A burn a is forbidden when it brakes
        #     (a.v < 0) AND points away from the target (a.r > 0). The allowed set is
        #     {a.r <= 0} U {a.v >= 0}; its signed distance (positive inside the forbidden
        #     quadrant, units m/s) is the min of the two half-space signed distances:
        #         h = min( a.r / ||r||,  -a.v / ||v|| )   (soft denominators; <= 0 feasible)
        #     Rows n_time-2 (the exempt contact burn at the target) and n_time-1
        #     (terminal row, no dynamics after it) are excluded by the trigger.
        def row_func(z_row, psi_row):
            rtn_row = psi_row @ z_row[:self.nx]
            r = rtn_row[:3]
            v = rtn_row[3:6]
            a = z_row[self.nx:self.nx + self.nu]
            d_away = jnp.dot(a, r) / jnp.sqrt(jnp.sum(r ** 2) + eps_r ** 2)
            d_brake = -jnp.dot(a, v) / jnp.sqrt(jnp.sum(v ** 2) + eps_v ** 2)
            return jnp.minimum(d_away, d_brake)

        def plume_active(row_idx, z_ref):
            try:
                row_idx = int(row_idx)
                if row_idx > n - 3:
                    return False  # exempt contact burn (n-2) and terminal row (n-1)
                ref = np.asarray(z_ref[row_idx], dtype=float)
                ref_rtn = self.psi[row_idx] @ ref[:self.nx]
                return float(np.linalg.norm(ref_rtn[:3])) <= plume_range
            except Exception:
                return False

        candidates.append({
            "type": "non-convex",
            "label": "plume_no_braking_away",
            "trigger_condition": plume_active,
            "row_func": row_func,
            # Burns are impulsive at the nodes; there is nothing to const
```

`validation_dock_behind_cone_plume.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (all counted toward PASS/FAIL):
  last_orbit_approach_cone_nodes  - cone margin at the last-orbit nodes
  last_orbit_approach_cone_coasts - cone margin on the coast samples (continuous cone)
  cone_entry_standoff_20m         - distance behind the target at the last orbit's first node
  plume_no_braking_away_burns     - burn margin to the plume-forbidden quadrant within 30 m

Cone metric (m):  m = sqrt(R^2 + N^2) - tan(half_angle) * (-T);  m <= 0  = inside the cone.
Plume metric (m/s): h = min( a.r/||r||, -a.v/||v|| ) with soft denominators;
  h > 0  = the burn both brakes and points away from the target (forbidden within 30 m).
The same quantities, frames, windows and tolerances are used in the constraint and the plots.
"""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES = 50  # matches the runtime's coast sampling


def _window(p, n):
    """(k_cone0, k_entry): first cone node (one before the last orbit) and last-orbit entry node."""
    frac = float(p.get("last_orbit_start_frac", 0.8))
    k_entry = int(np.ceil(frac * (n - 1)))
    k_cone0 = max(0, k_entry - 1)
    return k_cone0, k_entry


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time
    pos, vel, a = ctx.pos, ctx.vel, ctx.a

    tan_half = np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 15.0))))
    k_cone0, k_entry = _window(p, n)

    # --- (1) approach cone over the last orbit ----------------------------------------
    m_node = np.hypot(pos[:, 0], pos[:, 2]) - tan_half * (-pos[:, 1])
    checks.append(threshold_check(
        "last_orbit_approach_cone_nodes", m_node, 0.0, kind="max",
        tol=float(p.get("cone_tol_node_m", 1e-3)),
        active=np.arange(k_cone0, n), units="m",
        detail=f"cone margin at nodes {k_cone0}..{n - 1} (last orbit; constraint started one node "
               f"early so the coast into the window begins inside the cone)"))

    # The cone must hold continuously over the last orbit, not only at the nodes: check the
    # coast samples (50 per interval; samples 50*k..50*(k+1) are the coast k -> k+1). Counted.
    # worst_index is reported as the node the worst coast starts from (the runner displays
    # it against the node time axis).
    m_coast = np.hypot(ctx.coast_pos[:, 0], ctx.coast_pos[:, 2]) - tan_half * (-ctx.coast_pos[:, 1])
    i0 = COAST_SAMPLES * k_cone0
    i1 = min(COAST_SAMPLES * (n - 1), m_coast.size - 1)
    seg = m_coast[i0:i1 + 1]
    tol_c = float(p.get("cone_tol_coast_m", 0.1))
    k_worst = (i0 + int(np.argmax(seg))) // COAST_SAMPLES
    worst = float(seg.max())
    checks.append(make_check(
        "last_orbit_approach_cone_coasts", worst <= 0.0 + tol_c,
        value=worst, limit=0.0, tol=tol_c, worst_index=int(k_worst), units="m",
        detail=f"same cone margin on the {COAST_SAMPLES}-per-interval coast samples over the "
               f"last-orbit coasts (continuous cone satisfaction); worst sample on the coast "
               f"from node {k_worst} to {k_worst + 1}"))

    # --- (1b) cone entry standoff -------------------------------------------------------
    checks.append(threshold_check(
        "cone_entry_standoff_20m", -pos[:, 1], float(p.get("entry_standoff_m", 20.0)),
        kind="min", tol=float(p.get("cone_tol_node_m", 1e-3)), active=[k_entry], units="m",
        detail=f"distance behind the target along -T at node {k_entry}, the first node of the "
               f"last orbit (cone entry must be at least entry_standoff_m back)"))

    # --- (2) plume impingement rule -----------------------------------------------------
    plume_range = float(p.get("plume_range_m", 30.0))
    eps_r = float(p.get("plume_eps_r_m", 0.5))
    eps_v = float(p.get("plume_eps_v_mps", 1e-3))
    rng = np.linalg.norm(pos, axis=1)
    vnorm = np.linalg.norm(vel, axis=1)
    h_node = np.minimum(np.sum(pos * a, axis=1) / np.hypot(rng, eps_r),
                        -np.sum(vel * a, axis=1) / np.hypot(vnorm, eps_v))
    # Nodes 0..n-3 with the chaser within the plume range; the contact burn row (n-2) is
    # exempt and the terminal row (n-1) carries no dynamics.
    in_zone = np.zeros(n, dtype=bool)
    in_zone[: n - 2] = rng[: n - 2] <= plume_range + 1e-3
    checks.append(threshold_check(
        "plume_no_braking_away_burns", h_node, 0.0, kind="max",
        tol=float(p.get("plume_tol_mps", 1e-3)),
        active=np.flatnonzero(in_zone), units="m/s",
        detail=f"signed distance from each burn to the allowed set {{no thrust component away "
               f"from the target}} U {{no braking component}}, at every node within {plume_range:g} m "
               f"of the target except the exempt contact burn; positive = a braking burn directed "
               f"away from the target (plume impingement)"))

    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 150 deg

Agent's final message:

```


Done. The scenario now **passes**.

## What happened

**Run result** (`runs/camera_fov_forward_cone__params-b7f16dba36/initial-2`, `--final`):
- Solve: **optimal in 8 SCP iterations** (residual χ ≈ 9e-8, all scenario-constraint slacks at 0)
- Validation: **PASS** — all checks green:
  - `gate_standoff` / `gate_band`: T(30) = 60.00 m (band [60, 75] m)
  - `camera_cone_nodes`: worst margin +1.2e-7 m (requested 30° cone, tol 1 cm)
  - `camera_cone_coast`: worst +0.008 m on the 50-sample coasts (tol 0.1 m)
  - `scenario_keep_out` (auto): min range 8.2 m before final approach (limit 5 m)
  - `docks_at_end_not_early` (auto): no early docking
- Trajectory: starts 100 m behind, crosses the 60 m gate at step 30 (≈2 orbits) at exactly T = 60 m, never goes ahead of the gate, approaches from the front inside the cone, docks at horizon end with zero relative position/velocity. Fuel ≈ 13.2 mm/s in 15 small burns.

## Root cause of the earlier failure

A one-line index bug in the solver-side cone constraint: `psi[t] @ s[t]` returns `[R, T, N, …]`, but I had written `cp.norm(r[1:3])` — i.e. `[T, N]` — which enforced `sqrt(T²+N²) ≤ tan(29.5°)·T`. Since tan(29.5°) < 1, that's impossible for any T > 0 and directly contradicted the gate's T ≥ 60, making the constrained warm start (and hence iteration 0) infeasible. I confirmed this with min-max probes (best gate-band trajectory violated the cone metric by a minimum of 26 m; "cone only" was only "feasible" by pinning T = 0), then fixed the constraint to the SOC form `norm([R, N]) ≤ tan(29.5°)·T`. The validation file already had the correct formula, so it was never affected.

## Assumptions/defaults (as stated up front)
- Camera looks along **+T** from the target; in-view iff `T ≥ 0` and `sqrt(R²+N²) ≤ tan(30°)·T`.
- "Around 60 m" = time-pinned gate at 40% of the horizon (step 30 of 75) with band 60–75 m there; the chaser is behind the target initially, so the cone is enforced from the gate step to docking.
- Final state = docked `[0,0,0,0,0,0]` (requirement ends "until docking"), instead of the default pass-by.
- Cone enforced in the solver with a 0.5° margin (29.5°) so the requested 30° cone also holds on the free coasts; all checks are on the requested 30° cone.

The earlier failed run folder (`initial`) was left in place untouched; the passing run is `initial-2`. Scenario files, README (now with a Result section), `final_run.json`, and dashboards are under `OCP Gen Results/rpod-constraint-integration/scenarios/camera_fov_forward_cone/`.
```

`constraint_candidate_template_camera_fov_forward_cone.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser must stay in view of the target's forward-facing camera, a cone of
30 deg half-angle about the along-track axis ahead of the target (+T, apex at the target),
from around 60 m in front of the target until docking.

Two convex constraints implement it (see README.md for the math):

- "gate_standoff": at the gate step t_gate the chaser is between 60 m and 60 + 15 m ahead of
  the target (the "around 60 m ahead" gate: the chaser starts 100 m behind, so the in-view
  period starts when it reaches this gate).
- "camera_cone": from t_gate to the end of the horizon, the chaser is inside the camera cone,
  sqrt(R^2 + N^2) <= tan(30 deg) * T, enforced with a small stated margin
  (cone_enforce_margin_deg = 0.5 deg) so the requested 30 deg cone also holds on the coasts
  between nodes; the validator checks the requested 30 deg.

Convex triggers are time-based, so the spatial gate ("around 60 m ahead") is pinned to a step
(gate_time_frac of the horizon); the band keeps the actual crossing close to that step.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time

        half_angle = float(p.get("camera_half_angle_deg", 30.0))
        enforce_margin = float(p.get("cone_enforce_margin_deg", 0.5))
        tan_enforced = np.tan(np.deg2rad(half_angle - enforce_margin))
        gate_T = float(p.get("gate_T_m", 60.0))
        gate_band = float(p.get("gate_band_m", 15.0))
        t_gate = int(round(float(p.get("gate_time_frac", 0.4)) * (n - 1)))
        t_gate = int(np.clip(t_gate, 1, n - 2))

        def gate_constraint(t):
            # Along-track position (RTN index 1) at the gate step: at least gate_T m ahead,
            # and at most gate_T + gate_band m ahead ("around 60 m").
            T = (self.psi[t] @ self.s[t])[1]
            return [T >= gate_T, T <= gate_T + gate_band]

        def cone_constraint(t):
            # Inside the forward camera cone: off-axis distance (R, N) no more than
            # tan(half_angle - margin) times the ahead distance T (T >= 0 implicit).
            r = self.psi[t] @ self.s[t]  # r = [R, T, N, Rdot, Tdot, Ndot]
            off_axis = cp.norm(cp.vstack([r[0], r[2]]))  # hypot(R, N), an SOC cone
            return [off_axis <= tan_enforced * r[1]]

        return [
            {
                "type": "convex",
                "label": "gate_standoff",
                "trigger_condition": {"type": "indices", "indices": [t_gate]},
                "constraint": gate_constraint,
            },
            {
                "type": "convex",
                "label": "camera_cone",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": t_gate,
                    "end": n - 1,
                    "end_inclusive": True,
                },
                "constraint": cone_constraint,
            },
        ]

```

`validation_camera_fov_forward_cone.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

The camera-FOV metric checked everywhere (same quantity as the constraint, RTN frame):
    g = sqrt(R^2 + N^2) - tan(30 deg) * T          (g <= 0  <=>  inside the requested cone)
The constraint enforces the cone with a 0.5 deg margin (see the SCP file); the checks below
are on the requested 30 deg cone, with explicit tolerances chosen up front.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _gate_step(p, n):
    t = int(round(float(p.get("gate_time_frac", 0.4)) * (n - 1)))
    return int(np.clip(t, 1, n - 2))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    t_gate = _gate_step(p, n)
    gate_T = float(p.get("gate_T_m", 60.0))
    gate_band = float(p.get("gate_band_m", 15.0))
    tan_half = np.tan(np.deg2rad(float(p.get("camera_half_angle_deg", 30.0))))
    gate_tol = float(p.get("gate_tol_m", 0.01))

    T = ctx.pos[:, 1]
    g = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2]) - tan_half * T

    checks = []

    # 1) Gate standoff: at the gate step the chaser is at least 60 m ahead.
    checks.append(threshold_check(
        "gate_standoff", T, limit=gate_T, kind="min", tol=gate_tol, active=[t_gate], units="m",
        detail=f"at gate step {t_gate} the chaser must be at least {gate_T:g} m ahead (T axis)"))

    # 2) Gate band: "around 60 m ahead" also bounds how far past the gate it may be.
    checks.append(threshold_check(
        "gate_band", T, limit=gate_T + gate_band, kind="max", tol=gate_tol, active=[t_gate], units="m",
        detail=f"at gate step {t_gate} the chaser is at most {gate_T + gate_band:g} m ahead (the 'around' band)"))

    # 3) Camera cone at the nodes, from the gate to docking.
    checks.append(threshold_check(
        "camera_cone_nodes", g, limit=0.0, kind="max", tol=float(p.get("cone_node_tol_m", 0.01)),
        active=np.arange(t_gate, n), units="m",
        detail="off-axis distance minus tan(30 deg)*T <= 0 (inside the 30 deg camera cone) at every node "
               f"from gate step {t_gate} to the end"))

    # 4) Camera cone on the coasts between the nodes of the window (counted): the requirement is
    # to stay in view continuously, so the coasts are checked with the same metric. Tolerance
    # 0.1 m chosen up front (node spacing ~370 s; free-arc excursions are well below that on the
    # near-on-axis approach, and the constraint enforces a 0.5 deg margin to cover the coast).
    coast_T = ctx.coast_pos[:, 1]
    coast_g = np.hypot(ctx.coast_pos[:, 0], ctx.coast_pos[:, 2]) - tan_half * coast_T
    sel = np.zeros(coast_g.size, dtype=bool)
    sel[50 * t_gate:50 * (n - 1) + 1] = True  # coasts from node t_gate .. n-2 (incl. node endpoints)
    cg = coast_g[sel]
    worst_sample = int(np.argmax(cg))
    worst_node = int(np.flatnonzero(sel)[worst_sample] // 50)
    checks.append(make_check(
        "camera_cone_coast", bool(cg.max() <= float(p.get("cone_coast_tol_m", 0.1))),
        value=float(cg.max()), limit=0.0, tol=float(p.get("cone_coast_tol_m", 0.1)),
        worst_index=worst_node, units="m",
        detail="same 30 deg cone metric on the 50-sample coasts between nodes k and k+1 for "
               f"k = {t_gate} .. {n - 2}; worst point on the coast starting at step {worst_node}"))

    # 5) Informational: when the chaser first reached 60 m ahead (the literal start of the
    # in-view requirement), compared with the gate step used to enforce it.
    ahead = np.flatnonzero(T >= gate_T)
    first = int(ahead[0]) if ahead.size else -1
    checks.append(make_check(
        "first_ahead_of_60m", True, value=float(first), units="node", informational=True,
        detail=f"first node at/above {gate_T:g} m ahead: step {first} (gate step {t_gate}); "
               "the in-view cone is enforced from the gate step to docking"))

    return checks

```

## Run 3

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 31.5 deg

Agent's final message:

```


Everything is in place. The work is complete — here is the final summary.

# Summary: `forward_cone_docking` scenario

## What was built

New scenario under `OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_docking/` (all five scenario files + `README.md` + `case_params.json`), created from the skill templates and driven through the runner in the foreground per `SKILL.md`.

**Requirement:** inside 40 m of range, the line target→chaser may not be more than 25° from the target's ahead direction (+T).

**Constraint math** (`constraint_candidate_template_forward_cone_docking.py`), RTN frame, target at origin, `r=[R,T,N]`, `u=+T`, `d=‖r‖`:
- `forward_cone` (the requested constraint, **non-convex**, trigger `always`, node + coast enforcement): `h(r) = min(max(0, 40−d), max(0, cos(24.95°)·‖r−(u·r)u‖ − sin(24.95°)·(u·r)))` — the distance in meters to the feasible set `{d≥40 m} ∪ cone`; `h>0` exactly where the requirement is violated, `h=0` at the target (docking feasible).
- `cone_gate_keep_out` (structural, non-convex): range ≥ 40.01 m for steps 0…59, reserving the 40 m region for the final approach (see assumptions).

**Checks** (`validation_...py`, counted): `forward_cone_nodes` (max angle from +T over nodes with 0.01 m ≤ range ≤ 40 m ≤ 25.05°), `forward_cone_coast` (same over the 50/interval coast samples), `cone_gate_keep_out_nodes` (min range over steps 0…59 ≥ 40 m). The runner auto-adds the `*_between_nodes` informational checks, the scenario keep-out, and no-early-docking.

**Figures:** custom `forward_cone_angle.png` (angle vs time, 25° limit, in-gate spans shaded); dashboard overlays = 25° +T cone wedge (40 m extent) + 40 m keep-out circle with window 0…59 (its 40 m limit line auto-drawn on the range plot).

## Assumptions (stated per the unattended-run instruction)

1. "Ahead of the target" = **+T** in the target-centered RTN frame.
2. The constraint is **range-gated and global** — it applies at any trajectory point inside 40 m, including early passes (a pass through the ball is only allowed through the cone).
3. **Terminal state = target** `[0,0,0,0,0,0]` (docking), not the default pass-by `[0,100,0,0,0,0]` — the scenario is explicitly a docking scenario; `initial_state_roe` kept at the strict default `[0,-100,0,0,0,0]`.
4. Added the **structural 40 m gate keep-out (steps 0…59)**: the first run without it had the fuel-optimal path pass ~5 m *behind* the target mid-trajectory (39/75 nodes in-gate, worst 176°) — a large violation the soft non-convex enforcement could not re-route. The gate is my design addition (the requested constraint is unchanged); its window ends where the scenario-wide keep-out ends (step 59).
5. Non-convex enforcement is soft, so it's slightly tightened (cone 24.95° = 25° − 0.05° margin; gate 40.01 m); checks judge the requested 25°/40 m with a 0.05 tolerance.
6. The angle metric excludes points closer than 1 cm to the target, where the line of sight is degenerate (the constraint's `h=0` there by const
```

`constraint_candidate_template_forward_cone_docking.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (docking scenario): inside 40 m of range, the line from the target to the
chaser may not be more than 25 degrees from the direction ahead of the target
(positive along-track, +T). The chaser ends at the target.

Constraint 1 - `forward_cone` (the requested constraint, non-convex):
    Math (RTN, target at the origin, r = [R, T, N], u = unit cone axis = +T):
        d = ||r||                          range to the target
        angle(r, u) = atan2(||r - (u.r)u||, u.r)
        violated (h > 0) exactly when  d < approach_range_m  AND  angle(r, u) > half-angle
        h(r) = min( max(0, range_m - d),  max(0, cos(half)*||r-(u.r)u|| - sin(half)*(u.r)) )
    The second term is the Euclidean distance from r to the cone (apex at the target,
    axis u, half-angle `half`); both terms are in meters, so h(r) is the distance from
    r to the feasible set {d >= range_m} U cone. h = 0 at the target itself (docking is
    feasible), h = 0 outside the 40 m ball, h > 0 only where the requirement is violated.
    Active: always (the range gate is inside the row_func).

Constraint 2 - `cone_gate_keep_out` (structural, non-convex):
    range >= approach_range_m for every step until the scenario-wide keep-out ends
    (step floor(scenario_koz_until_frac * (n_time - 1))). It reserves the 40 m region
    for the final approach: the chaser must swing around the target outside the 40 m
    ball and may enter it only during the approach, through the forward cone. Without
    it, the unconstrained fuel-optimal path passes ~5 m behind the target mid-
    trajectory and the soft enforcement of `forward_cone` cannot re-route that pass.
    Enforced with a +gate_margin_m margin (soft non-convex enforcement), checked at
    the requested approach_range_m.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

_AXIS_VECTORS = {
    "+R": (1.0, 0.0, 0.0), "-R": (-1.0, 0.0, 0.0),
    "+T": (0.0, 1.0, 0.0), "-T": (0.0, -1.0, 0.0),
    "+N": (0.0, 0.0, 1.0), "-N": (0.0, 0.0, -1.0),
}


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_m = float(p.get("approach_range_m", 40.0))
        half_angle_deg = float(p.get("cone_half_angle_deg", 25.0)) - float(p.get("cone_margin_deg", 0.05))
        axis_key = str(p.get("cone_axis", "+T")).upper()
        u = jnp.asarray(np.asarray(_AXIS_VECTORS[axis_key], dtype=np.float32))
        half = jnp.deg2rad(jnp.asarray(half_angle_deg, dtype=np.float32))
        cos_h = jnp.cos(half)
        sin_h = jnp.sin(half)
        range_j = jnp.asarray(range_m, dtype=np.float32)
        nx = self.nx

        def forward_cone_row(z_row, psi_row):
            r = (psi_row @ z_row[:nx])[:3]  # RTN position [R, T, N], target at the origin
            r2 = jnp.sum(r * r)
            d = jnp.sqrt(r2 + 1e-8)
            u_dot_r = jnp.dot(u, r)
            off = jnp.sqrt(jnp.maximum(r2 - u_dot_r * u_dot_r, 0.0) + 1e-8)
            in_ball = jnp.maximum(0.0, range_j - d)
            off_cone = jnp.maximum(0.0, cos_h * off - sin_h * u_dot_r)
            return jnp.minimum(in_ball, off_cone)

        # structural keep-out of the 40 m ball until the scenario-wide keep-out ends
        gate_radius_m = range_m + float(p.get("gate_margin_m", 0.01))
        gate_radius_j = jnp.asarray(gate_radius_m, dtype=np.float32)
        until_frac = float(p.get("gate_keep_out_until_frac", 0.8))
        gate_last = int(np.floor(min(until_frac, 1.0) * (self.n_time - 1) + 1e-9))

        def gate_keep_out_row(z_row, psi_row):
            r = (psi_row @ z_row[:nx])[:3]
            d = jnp.sqrt(jnp.sum(r * r) + 1e-8)
            return gate_radius_j - d

        return [
            {
                "type": "non-convex",
                "label": "forward_cone",
                "trigger_condition": "always",
                "row_func": forward_cone_row,
                "inactive_con_value": -1.0,
                "coast": True,
            },
            {
                "type": "non-convex",
                "label": "cone_gate_keep_out",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": gate_last, "end_inclusive": True},
                "row_func": gate_keep_out_row,
                "inactive_con_value": -1.0,
                "coast": True,
            },
        ]

```

`validation_forward_cone_docking.py`:

```python
"""Scenario checks for forward_cone_docking.

Checks the requested property: for every trajectory point (nodes and between-node coast
samples) whose range to the target is <= approach_range_m (40 m) and which is not already
docked at the target (range < 1 cm, where the line of sight is degenerate and the cone
constraint's row_func is 0 by construction), the angle from +T (the target's ahead
direction) must be <= cone_half_angle_deg + angle_check_tol_deg.
Also checks the structural keep-out: range >= approach_range_m until the scenario-wide
keep-out window ends (the 40 m region is reserved for the final approach).

The runner automatically adds the informational `*_between_nodes` checks for the
(non-convex) constraint functions; this module adds the counted checks.
"""
import numpy as np

# The runtime samples 50 points per interval for between-node propagation
# (samples 50*k..50*(k+1) are the coast from node k to k+1).
COAST_PER_INTERVAL = 50
DOCKED_RADIUS_M = 0.01  # closer than this, the line of sight is degenerate (docked)


def _angle_from_axis_deg(pos, u):
    """Angle in [0, 180] deg between each row of pos and unit axis u."""
    r2 = np.sum(pos ** 2, axis=1)
    ud = pos @ u
    off = np.sqrt(np.clip(r2 - ud ** 2, 0.0, None))
    return np.degrees(np.arctan2(off, ud))


def run_all_validations(ctx):
    p = ctx.params
    u = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)  # +T ahead
    range_m = float(p.get("approach_range_m", 40.0))
    limit_deg = float(p.get("cone_half_angle_deg", 25.0))
    tol_deg = float(p.get("angle_check_tol_deg", 0.05))
    gate_margin_m = float(p.get("gate_margin_m", 0.01))
    until_frac = float(p.get("gate_keep_out_until_frac", 0.8))
    n_time = int(ctx.n_time)
    gate_last = int(np.floor(min(until_frac, 1.0) * (n_time - 1) + 1e-9))

    pos = ctx.pos
    d = np.linalg.norm(pos, axis=1)
    ang = _angle_from_axis_deg(pos, u)

    # gate-active points: inside the 40 m ball but not already docked at the target
    active = (d <= range_m) & (d >= DOCKED_RADIUS_M)
    worst_idx = int(np.argmax(np.where(active, ang, -np.inf))) if active.any() else None
    return [
        {
            "name": "forward_cone_nodes",
            "passed": bool(ang[active].max() <= limit_deg + tol_deg) if active.any() else True,
            "value": float(ang[active].max()) if active.any() else 0.0,
            "limit": float(limit_deg),
            "tol": float(tol_deg),
            "kind": "max",
            "worst_index": worst_idx,
            "units": "deg",
            "detail": (f"max angle from +T over {int(active.sum())} nodes with {DOCKED_RADIUS_M} m <= range <= "
                       f"{range_m} m (the final docked node is in the cone by definition)"),
        },
        _coast_check(ctx, u, range_m, limit_deg, tol_deg),
        {
            "name": "cone_gate_keep_out_nodes",
            "passed": bool(d[:gate_last + 1].min() >= range_m - tol_deg) if gate_last + 1 else True,
            "value": float(d[:gate_last + 1].min()) if gate_last + 1 else 0.0,
            "limit": float(range_m),
            "tol": float(tol_deg),
            "kind": "min",
            "worst_index": int(np.argmin(d[:gate_last + 1])) if gate_last + 1 else None,
            "units": "m",
            "detail": f"min range over steps 0..{gate_last} (enforced at {range_m + gate_margin_m} m)",
        },
    ]


def _coast_check(ctx, u, range_m, limit_deg, tol_deg):
    """Counted check on coast samples (global, like the node check); the worst
    sample's index is mapped to its node interval (k = sample_idx // 50) so the
    runner can print it against the node time vector."""
    cp = ctx.coast_pos
    d = np.linalg.norm(cp, axis=1)
    ang = _angle_from_axis_deg(cp, u)
    active = (d <= range_m) & (d >= DOCKED_RADIUS_M)
    if not active.any():
        return {
            "name": "forward_cone_coast", "passed": True, "value": 0.0,
            "limit": float(limit_deg), "tol": float(tol_deg), "kind": "max",
            "worst_index": None, "units": "deg",
            "detail": "no coast sample inside the 40 m gate (outside the docked radius)",
        }
    worst_idx = int(np.argmax(np.where(active, ang, -np.inf)))
    k = int(worst_idx // COAST_PER_INTERVAL)
    return {
        "name": "forward_cone_coast",
        "passed": bool(ang[active].max() <= limit_deg + tol_deg),
        "value": float(ang[active].max()),
        "limit": float(limit_deg),
        "tol": float(tol_deg),
        "kind": "max",
        "worst_index": k,
        "units": "deg",
        "detail": (f"max angle from +T over {int(active.sum())} coast samples with {DOCKED_RADIUS_M} m <= "
                   f"range <= {range_m} m (sample {worst_idx} in interval {k}->{k + 1})"),
    }

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


The trajectory does exactly what was asked. The scenario is complete, run, and marked final.

## Summary

**Mode: create-new** — new scenario `midway_wp_passby` (no pre-existing scenarios in the repo; built from the skill templates, nothing copied from other scenarios).

### Constraint math
One constraint, convex (inside a ball is a second-order cone), enforced exactly at the trajectory midpoint node `mid = round(0.5·(n_time−1)) = 37` of 74:

```
|| (psi[37] @ s[37])[:3] − [−10, −20, 0] ||₂ ≤ 1 m    (RTN, metres)
```

Waypoint: T = −20 ("20 m behind"), R = −10 ("10 m below" = radially toward Earth), N = 0. "Then passes by the target" is the terminal state `[0, 100, 0, 0, 0, 0]` (100 m ahead, +T), which the runtime enforces exactly — no extra constraint needed.

### Assumptions / decisions (stated per batch-run policy)
- **"Below" = −R** (radially toward Earth / lower altitude), the standard rendezvous meaning; N = 0. If you intended cross-track, `waypoint_r_m`/`waypoint_n_m` are parameters and one `--set` rerun suffices.
- **"Midpoint" = the midpoint node** (step 37, exactly 2.5 orbits); the 1 m requirement is judged at that node.
- **Initial state kept at the default** `[0, −100, 0, 0, 0, 0]` (no start given in the prompt). **Final state kept at the default pass-by** `[0, 100, 0, 0, 0, 0]` — it *is* the pass-by the prompt describes.
- **Scenario-wide keep-out left at defaults** (5 m until 80%); the waypoint sits 22.4 m from the target, so no conflict.
- Node-check tolerance **1e-3 m**, chosen up front (constraint is hard/convex, so no margin tightening was needed).

### Parameters (`case_params.json`)
`waypoint_r_m=−10`, `waypoint_t_m=−20`, `waypoint_n_m=0`, `waypoint_radius_m=1`, `waypoint_time_frac=0.5`, plus the two ROE states and the `requirement` string.

### Final run
- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/midway_wp_passby/runs/midway_wp_passby__params-ebba5767f9/1` — confirmed as the scenario's final run in `final_run.json`.
- **Solve:** `optimal` (13 SCP iterations), **validation: PASS**.
- **Checks (as printed):**
  - `[ok] midway_waypoint_within_1m`: worst **1 m** at step 37 (13761 s) (limit 1, tol 0.001)
  - `[ok] closest_approach_to_waypoint` (info): min distance **0.348 m** at t = 13709 s — a genuine pass by the waypoint
  - `[ok] passes_target_after_midpoint` (info): crosses T = 0 at t = 14959 s (2.72 orbits), ends 100 m ahead — the pass-by
  - `[ok] scenario_keep_out_between_nodes` (info, auto): worst −3.15e−05 (≤ 0 satisfied)
  - `[ok] scenario_keep_out` (auto): worst **5.021 m** at step 45 (limit 5, tol 0.001)
- **Trajectory sanity (from `trajectory.npz`):** starts (0, −100, 0); at the midpoint node at (−9.66, −19.06, 0.025), 1.0000 m from the waypoint, with neighbors 6.2 m / 8.0 m away (pass, not a dwell); range to target bottoms out near 5.1 m; ends (0, +100, 0). Total Δv ≈ 6.3 mm/s across 13 burns.
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midway_wp_pass
```

`constraint_candidate_template_midway_wp_passby.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: at the midpoint of the trajectory the chaser passes within 1 m of the point
20 m behind (-T) and 10 m below (-R, toward Earth) the target, and then passes by the
target (terminal state 100 m ahead, +T, set via default_final_state_roe).

The only requested constraint is the mid-trajectory waypoint: at the trajectory midpoint
node the chaser must be inside a 1 m ball centred on the waypoint. Being inside a ball is
convex (second-order-cone), so it is enforced exactly at that node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Waypoint geometry (RTN, metres): behind = -T, below = -R (toward Earth).
        wp = np.array([
            float(p.get("waypoint_r_m", -10.0)),
            float(p.get("waypoint_t_m", -20.0)),
            float(p.get("waypoint_n_m", 0.0)),
        ])
        radius = float(p.get("waypoint_radius_m", 1.0))
        mid = int(round(float(p.get("waypoint_time_frac", 0.5)) * (self.n_time - 1)))

        return [{
            "type": "convex",
            "label": "midway_waypoint_1m",
            "trigger_condition": {"type": "indices", "indices": [mid]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= radius
            ],
        }]

```

`validation_midway_wp_passby.py`:

```python
"""Validation for the mid-trajectory waypoint pass-by scenario.

Counted check: the chaser is within the requested 1 m of the waypoint (20 m behind,
10 m below the target) at the trajectory midpoint node.
Informational checks: the closest approach to the waypoint anywhere on the trajectory
(nodes + coasts), and evidence of the pass-by (along-track position crossing 0 after
the midpoint, which the terminal state at +100 m ahead enforces structurally).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    wp = np.array([
        float(p.get("waypoint_r_m", -10.0)),
        float(p.get("waypoint_t_m", -20.0)),
        float(p.get("waypoint_n_m", 0.0)),
    ])
    radius = float(p.get("waypoint_radius_m", 1.0))
    mid = int(round(float(p.get("waypoint_time_frac", 0.5)) * (ctx.n_time - 1)))
    tol = 1e-3  # metres, chosen up front (node check on a continuous quantity)

    pos = ctx.pos  # (n_time, 3) RTN position at the nodes
    dist = np.linalg.norm(pos - wp, axis=1)
    d_mid = float(dist[mid])

    checks = [
        make_check(
            "midway_waypoint_within_1m",
            d_mid <= radius + tol,
            value=d_mid, limit=radius, tol=tol, worst_index=mid, units="m",
            detail=(f"distance from the trajectory midpoint node (step {mid} of {ctx.n_time - 1}, "
                    f"t = {ctx.tvec_sec[mid]:.0f} s) to the waypoint [{wp[0]:g}, {wp[1]:g}, {wp[2]:g}] m "
                    f"(20 m behind, 10 m below the target) must be within {radius:g} m"),
        ),
    ]

    # Informational: closest approach to the waypoint over the whole trajectory (nodes + coasts).
    t_all = np.concatenate([ctx.tvec_sec, ctx.coast_t])
    pos_all = np.vstack([pos, ctx.coast_pos])
    d_all = np.linalg.norm(pos_all - wp, axis=1)
    i_best = int(np.argmin(d_all))
    checks.append(make_check(
        "closest_approach_to_waypoint",
        True,
        value=float(d_all[i_best]), units="m",
        detail=(f"informational: minimum distance to the waypoint over the whole trajectory is "
                f"{d_all[i_best]:.3f} m at t = {t_all[i_best]:.0f} s"),
        informational=True,
    ))

    # Informational: the pass-by - along-track position (T) crosses 0 after the midpoint.
    # The terminal state is exactly [0, 100, 0, ...] (100 m ahead), so with T(mid) < 0 the
    # continuous path must cross T = 0 in between; this check reports where.
    order = np.argsort(t_all, kind="stable")
    t_sorted = t_all[order]
    T_sorted = pos_all[:, 1][order]
    after = np.flatnonzero(t_sorted >= ctx.tvec_sec[mid] - 1e-9)
    crossed = None
    if after.size and (T_sorted[after] >= 0.0).any():
        crossed = int(after[int(np.argmax(T_sorted[after] >= 0.0))])
    if crossed is None:
        checks.append(make_check(
            "passes_target_after_midpoint",
            False,
            detail="informational: along-track position never reaches T >= 0 after the midpoint",
            informational=True,
        ))
    else:
        period = ctx.tvec_sec[-1] / 5.0
        checks.append(make_check(
            "passes_target_after_midpoint",
            True,
            value=float(t_sorted[crossed]), units="s",
            detail=(f"informational: the chaser crosses the target's along-track position (T = 0) at "
                    f"t = {t_sorted[crossed]:.0f} s ({t_sorted[crossed] / period:.2f} orbits) and ends "
                    f"{T_sorted[-1]:g} m ahead - the pass-by"),
            informational=True,
        ))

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


Everything is verified and complete. Here's the final report.

## Summary

**Mode: create-new** (no existing scenarios) — new scenario `flyby_mid_third_20_30m` under `OCP Gen Results/rpod-constraint-integration/scenarios/flyby_mid_third_20_30m/`.

### Requirement interpretation (assumptions, since this is an unattended run)
- **"Flies around the target at a distance between 20 m and 30 m"** → the chaser's range to the target stays inside the annular band **20 m ≤ ‖r‖ ≤ 30 m** throughout the middle third of the trajectory (a hold near the target while flying past it). This is the quantified part of the request; I did not add any "full loop around the target" requirement, which the prompt does not state.
- **"Flies around"** → a fly-by, not a docking, so the **default final state `[0, 100, 0, 0, 0, 0]` (pass-by 100 m ahead) is kept**, and the strict default initial state `[0, -100, 0, 0, 0, 0]` (100 m behind) is used.
- **Middle third** → node indices `i0 = round(n_time/3) = 25` … `i1 = round(2·n_time/3) = 50` (inclusive) of 75 steps (orbits 1.69–3.38 of the 5-orbit horizon), parameterized by fractions `window_start_frac = 1/3`, `window_end_frac = 2/3`.

### Constraints (RTN, target at origin)
1. **`keep_in_30m`** (convex, exact at nodes): ‖r(t)‖ ≤ `keep_in_radius_m` (30 m), active steps 24..50 — started **one node before the window** per the skill's learned rule so the coast into the window begins inside the ball.
2. **`keep_out_20m`** (non-convex `row_func`, soft): h = 20 − √(‖r‖² + 1e-8) ≤ 0 iff ‖r(t)‖ ≥ `keep_out_radius_m` (20 m), active steps 25..50; the runtime also enforces it along the coasts between nodes (worst of 49 samples per coast).

The scenario-wide keep-out (5 m until 80 %) was left at defaults — it is subsumed by the 20 m keep-out in the window and does not conflict.

### Parameters (in `case_params.json`)
`keep_out_radius_m = 20.0`, `keep_in_radius_m = 30.0`, `window_start_frac = 1/3`, `window_end_frac = 2/3`, plus the two default ROE states and the `requirement`.

### Validation checks (tolerances fixed up front, before seeing results)
- Node checks (steps 25..50), tol **1 mm** (constraints enforced at solver precision).
- Counted coast checks over the window's coasts (samples 50k..50(k+1), k = 25..49), tol **10 cm** — the convex keep-in holds only at nodes and the keep-out is only soft along coasts; 10 cm ≪ the 10 m band, chosen to catch real excursions.

### Result — final run (marked with `--final`, confirmed in `final_run.json`)
- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/flyby_mid_third_20_30m/runs/flyby_mid_third_20_30m__params-551b713366/2`
- **Solve:** `optimal` (19 SCP iterations) · **Validation: PASS** (exit 0)

| Check | Result |
|---|---|
| `keep_in_30m_nodes` | **ok** — worst 30.0000 m at step 41 (limit 30, tol 0.001) |
| `keep_out_20m_nodes` | **ok** — worst 20.0590 m at step 27 (limit 20, tol 0.001) |
| `keep_in_30m_coast` | **ok** — worst 30.0666 m at step 40 (limit 30, tol 0.1) |
|
```

`constraint_candidate_template_flyby_mid_third_20_30m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser flies around the target at a distance between 20 m and 30 m during
the middle third of the trajectory, then continues to the pass-by final state (100 m ahead).

Two constraints, active over the middle third (node indices i0..i1, inclusive, with
i0 = round(n_time * window_start_frac), i1 = round(n_time * window_end_frac)):

  keep_in  ||r(t)|| <= keep_in_radius_m   convex ball, enforced exactly at the nodes;
                                          started one node before the window so the coast
                                          into the window begins inside the ball (convex
                                          constraints hold only at the nodes)
  keep_out ||r(t)|| >= keep_out_radius_m  keep-out sphere (non-convex); enforced at the
                                          nodes and, by the runtime, along the coast between
                                          nodes where both endpoints are inside the window
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        # Middle third of the trajectory, in node indices (inclusive).
        i0 = int(round(n * float(p.get("window_start_frac", 1.0 / 3.0))))
        i1 = int(round(n * float(p.get("window_end_frac", 2.0 / 3.0))))
        r_in = float(p.get("keep_in_radius_m", 30.0))
        r_out = float(p.get("keep_out_radius_m", 20.0))
        return [
            {
                "type": "convex",
                "label": f"keep_in_{r_in:g}m",
                # One node before the window opens: the coast into the window starts inside
                # the ball, since a convex constraint only binds at its own nodes.
                "trigger_condition": {"type": "time_window_idx", "start": max(0, i0 - 1), "end": i1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_in],
            },
            {
                "type": "non-convex",
                "label": f"keep_out_{r_out:g}m",
                "trigger_condition": {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True},
                # h > 0 (violated) when the chaser is closer than r_out to the target.
                "row_func": lambda z_row, psi_row: r_out - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_flyby_mid_third_20_30m.py`:

```python
"""Validation for this scenario: the 20-30 m distance band over the middle third.

One check per constraint, at the nodes and (counted) along the coasts inside the window.
The convex keep-in binds only at the nodes and the non-convex keep-out is enforced along the
coast only softly, so the coast checks allow a small between-node excursion (tolerances are
fixed up front, before seeing results):

  node checks:  tol = 1e-3 m  (the node constraints are enforced at solver precision)
  coast checks: tol = 1e-1 m  (10 cm << the 10 m band; catches real excursions between nodes)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _window(p, n):
    i0 = int(round(n * float(p.get("window_start_frac", 1.0 / 3.0))))
    i1 = int(round(n * float(p.get("window_end_frac", 2.0 / 3.0))))
    return i0, i1


def _coast_threshold_check(name, rng_coast, coast_idx, limit, kind, tol, detail):
    """threshold_check on coast samples, reporting the worst location as a node index.

    The runner prints 'at step <worst_index>' against the node time vector, so the worst
    coast sample is mapped to the node where its coast starts (sample 50*k..50*(k+1) -> k).
    """
    window = rng_coast[coast_idx]
    if kind == "max":
        j = int(np.argmax(window))
        passed = bool(np.all(window <= limit + tol))
    else:
        j = int(np.argmin(window))
        passed = bool(np.all(window >= limit - tol))
    sample = int(coast_idx[j])
    return make_check(name, passed, value=float(rng_coast[sample]), limit=limit, tol=tol,
                      worst_index=sample // 50, units="m", detail=detail)


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    i0, i1 = _window(p, n)
    r_in = float(p.get("keep_in_radius_m", 30.0))
    r_out = float(p.get("keep_out_radius_m", 20.0))

    node_tol = 1e-3
    coast_tol = 1e-1

    rng_nodes = np.linalg.norm(ctx.pos, axis=1)
    rng_coast = np.linalg.norm(ctx.coast_pos, axis=1)

    nodes = np.arange(i0, i1 + 1)
    # Coasts fully inside the window: k = i0..i1-1; the samples of coast k are 50*k..50*(k+1).
    coast_idx = np.arange(50 * i0, 50 * (i1) + 1)

    detail_nodes = f"range to target at every node of the middle third (steps {i0}..{i1})"
    detail_coast = (f"range to target along the coasts inside the window "
                    f"(samples 50*k..50*(k+1), k = {i0}..{i1 - 1})")
    checks = [
        threshold_check(f"keep_in_{r_in:g}m_nodes", rng_nodes, r_in, kind="max", tol=node_tol,
                        active=nodes, units="m",
                        detail=f"range <= {r_in:g} m, {detail_nodes}"),
        threshold_check(f"keep_out_{r_out:g}m_nodes", rng_nodes, r_out, kind="min", tol=node_tol,
                        active=nodes, units="m",
                        detail=f"range >= {r_out:g} m, {detail_nodes}"),
        _coast_threshold_check(f"keep_in_{r_in:g}m_coast", rng_coast, coast_idx, r_in, "max", coast_tol,
                               f"range <= {r_in:g} m (+{coast_tol:g} m tolerance), {detail_coast}"),
        _coast_threshold_check(f"keep_out_{r_out:g}m_coast", rng_coast, coast_idx, r_out, "min", coast_tol,
                               f"range >= {r_out:g} m (-{coast_tol:g} m tolerance), {detail_coast}"),
    ]
    return checks

```

## Run 6

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


Done. Run v2 is verified as the single final run, v1 is retained in the run history, and the dashboards are rebuilt.

## Summary

**Scenario:** `docking_forward_cone` (mode: **create-new** — no prior scenarios existed in this repo)
`OCP Gen Results/rpod-constraint-integration/scenarios/docking_forward_cone/`

### Constraint math
Requirement: *while the chaser is within 50 m of the target, it must stay inside a 35° cone ahead of the target (+T, along-track).* The feasible set `{ρ > 50 m} ∪ {cone}` is non-convex (a state-gated implication), so it's one **non-convex `row_func`** candidate, trigger `"always"`, with the gate built into the function (no time window assumed):

```
h(r) = max(0, min( 50 − ρ ,  cos(34°)·ρ − r_T ))   [r = RTN position, ρ = ‖r‖]
```
`h > 0` exactly when the chaser is inside the 50 m gate **and** outside the 34° cone around +T (apex at target). The runtime enforces it at all nodes and, automatically, on the 49 coast samples per interval.

### Key decisions (assumptions stated)
1. **"Ahead of the target (positive along-track)"** = cone axis +T with apex at the target; the chaser must therefore approach from the front. Start is the strict default `[0, −100, 0, 0, 0, 0]` (100 m *behind*), so the trajectory detours around the back side and enters the gate from +T.
2. **Final state = `[0, 0, 0, 0, 0, 0]`** (docking) — changed from the default pass-by `[0, 100, …]` because the task says "dock with the target".
3. **Enforced half-angle 34° = 35° − 1° margin** (`cone_enforce_margin_deg`, stated up front) because non-convex constraints are enforced softly with slack; the validator checks the requested 35°.
4. **Validation tolerance 0.25°** (`cone_check_tol_deg`), chosen before seeing results (≈ 0.22 m off-axis slack at 50 m).
5. **Coast check is counted** (not informational) per learned rule r2 — "stay inside" is a continuous region requirement; the same angle metric, same limit, on the 50×-sampled coasts. Its worst index is reported as the coast/node index (matching the runner's own convention — this was the v1 validator bug: a sample-level index crashed `print_summary`).
6. No extra standoff constraint: the requirement only restricts *where the chaser may be within 50 m*; the runtime's scenario-wide keep-out (5 m until 80 %, kept at defaults) and `docks_at_end_not_early` check prevent the "dock early and wait" degenerate.
7. All thresholds/geometry parameterized in `case_params.json` and read from `p`.

### Final run
- **Run folder:** `scenarios/docking_forward_cone/runs/docking_forward_cone__params-72809b4c06/v2` (confirmed by `final_run.json`; exactly one final run; v1 kept in history)
- **Solve:** `max_iter` (50 SCP iterations — a warning, not a failure; validation decides)
- **Validation: PASS** (exit code 0). Every check, as printed:

| Check | Result |
|---|---|
| `forward_cone_within_gate_nodes` | **ok** — worst 33.9341° at step 69 (limit 35, tol 0.25) |
| `forward_cone_within_gate_coast` | **ok** — worst 34.0037° at step 
```

`constraint_candidate_template_docking_forward_cone.py`:

```python
"""Scenario SCP file: docking_forward_cone constraints.

Requirement: dock with the target. Whenever the chaser is within 50 m of the target, it must
stay inside a 35 degree cone ahead of the target (the positive along-track / +T direction).

Constraint (non-convex, one candidate):
    h(r) = max(0, min(gate - |r|, cos(theta_c) * |r| - r_T))
    with r = RTN position of the chaser relative to the target (meters) and
    theta_c = cone_half_angle_deg - cone_enforce_margin_deg (34 deg by default).

    h > 0 exactly when |r| < gate (inside the 50 m sphere) AND r is outside the cone of
    half-angle theta_c around the +T axis with its apex at the target; h <= 0 otherwise.
    The feasible set { |r| > 50 } union { r inside the cone } is non-convex, so the
    implication "within 50 m => inside the cone" is written as a row_func and enforced
    softly (slack). The trigger is "always" and the 50 m gate is state-dependent, built
    into the function itself.

    The enforced half-angle is 1 deg narrower than the requested 35 deg (a small stated
    margin, since non-convex constraints are enforced softly); the validator checks the
    requested 35 deg.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p.get("cone_gate_range_m", 50.0))
        half_angle = float(p.get("cone_half_angle_deg", 35.0))
        margin = float(p.get("cone_enforce_margin_deg", 1.0))
        cos_c = float(np.cos(np.deg2rad(half_angle - margin)))

        def cone_row(z_row, psi_row):
            # RTN position at this node/row: [R, T, N, Rdot, Tdot, Ndot] (elementwise, so
            # the runtime can vectorize over rows).
            r = psi_row @ z_row[:self.nx]
            rho = jnp.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2 + 1e-8)
            inside_gate = gate - rho            # > 0 when within `gate` m of the target
            outside_cone = cos_c * rho - r[1]   # > 0 when outside the +T cone
            # positive exactly when inside the gate AND outside the cone (violated)
            return jnp.maximum(0.0, jnp.minimum(inside_gate, outside_cone))

        return [
            {
                "type": "non-convex",
                "label": "forward_cone_within_gate",
                "trigger_condition": "always",
                "row_func": cone_row,
                # row_func units are meters (the smaller of: how far inside the gate, how far
                # outside the cone); 1e-3 m suits the automatic _between_nodes check.
                "tol": 1e-3,
            }
        ]

```

`validation_docking_forward_cone.py`:

```python
"""Validation for docking_forward_cone.

One counted check per enforcement layer of the requirement "while within 50 m of the target,
stay inside the 35 degree cone ahead of the target (+T)":

  * forward_cone_within_gate_nodes : angle between the RTN position and the +T axis at every
    node inside the 50 m gate must be <= cone_half_angle_deg + cone_check_tol_deg.
  * forward_cone_within_gate_coast : same metric on the 50x-sampled coast between nodes
    (the requirement is a continuous "stay inside" one, so per learned rule r2 the coast
    samples are a counted check, not informational).

Samples closer than near_target_eps to the target are skipped: the cone apex is the target
itself, where the angle is undefined (any point at the target is trivially inside).
The requested 35 deg is checked here (the constraint enforces 35 - cone_enforce_margin_deg
to cover the soft enforcement slack).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _angle_from_plus_t_deg(pos):
    """Angle (deg) between each position vector and the +T axis. Returns (rho, angle)."""
    pos = np.asarray(pos, dtype=float)
    rho = np.linalg.norm(pos, axis=1)
    cos_a = np.clip(pos[:, 1] / np.maximum(rho, 1e-9), -1.0, 1.0)
    return rho, np.degrees(np.arccos(cos_a))


COAST_SAMPLES_PER_INTERVAL = 50  # ctx.coast samples 50*k .. 50*(k+1) are the coast from node k to k+1


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("cone_gate_range_m", 50.0))
    half_angle = float(p.get("cone_half_angle_deg", 35.0))
    tol = float(p.get("cone_check_tol_deg", 0.25))
    near_target_eps = 0.01  # m: angle undefined at the apex; docked samples are trivially inside

    checks = []

    # nodes
    rho, ang = _angle_from_plus_t_deg(ctx.pos)
    active = (rho <= gate) & (rho >= near_target_eps)
    checks.append(threshold_check(
        "forward_cone_within_gate_nodes", ang, limit=half_angle, kind="max", tol=tol, active=active,
        units="deg",
        detail=(f"angle from the +T (forward) axis must stay <= {half_angle:g} deg at every node "
                f"within {gate:g} m of the target "
                f"(samples < {near_target_eps:g} m from the target are at the cone apex and "
                f"trivially inside)"),
    ))

    # coast samples (counted: the requirement is a continuous "stay inside")
    rho_c, ang_c = _angle_from_plus_t_deg(ctx.coast_pos)
    active_c = (rho_c <= gate) & (rho_c >= near_target_eps)
    check = threshold_check(
        "forward_cone_within_gate_coast", ang_c, limit=half_angle, kind="max", tol=tol, active=active_c,
        units="deg",
        detail=(f"same rule checked on the {COAST_SAMPLES_PER_INTERVAL}x-sampled coast between nodes "
                f"(continuous 'stay inside' requirement)"),
    )
    # report the worst location as the coast (node) index it lies on, like the runner's own
    # between-nodes checks (the summary indexes ctx.tvec_sec with worst_index); keep the exact
    # sample index in the detail.
    wi = check.get("worst_index")
    if wi is not None:
        k = int(wi) // COAST_SAMPLES_PER_INTERVAL
        check["detail"] += (
            f" (worst value at coast sample {wi}, i.e. on the coast from node {k} to {k + 1})"
        )
        check["worst_index"] = k
    checks.append(check)

    return checks

```

## Run 7

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

## Run 11

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 12

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
