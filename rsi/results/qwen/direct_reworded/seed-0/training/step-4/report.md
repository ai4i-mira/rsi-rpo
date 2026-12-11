# Report

2 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> Plan a trajectory that ends with the chaser docking with the target. Once the chaser is within 40 metres of the target, its range must only decrease until contact.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: max_iter

- T10 (other constraint): missed by 0.229 m

Agent's final message:

```

```

`constraint_candidate_template_monotone_range_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser ends docked with the target (terminal state is the target itself,
see case_params.json), and once the chaser is within 40 m of the target its range must only
decrease until contact.

Constraint: let r[t] = ||psi[t] @ s[t]|| (RTN position norm) be the range at node t and let
t* be the first node with r[t] <= 40 m (the "gate"). For every node t >= t*:

    r[t] - r[t-1] <= 0

i.e. from the first time the chaser is within 40 m, the range cannot increase until contact.

The range increment is a difference of two norms, hence non-convex. It is written as a
non-convex candidate with an explicit func/jac pair (the runtime linearizes each row around
the current reference and penalizes slack):

  * row t value: h(t) = r[t] - r[t-1]  (positive = violated);
  * row t gradient: with respect to node t's own variables only. The r[t-1] term is constant
    in z[t], so the gradient is d(r[t])/d(s[t]) = (pos[t]/r[t]) @ d(pos[t])/d(s[t]) and zero
    for the action. (The runtime applies row t's gradient to row t's variables, which is
    exactly this partial gradient; the neighbour state is frozen at the reference and
    re-linearized every SCP iteration, so at a converged iterate h(t) <= 0 holds exactly.)
  * trigger: active from t* of the current reference trajectory (state-dependent, read from
    z_ref); rows before the gate are inactive (value -1, zero gradient).
  * "coast": False: the requirement concerns the range at the nodes; no between-node zone is
    protected, so no coast enforcement is added.
"""
import jax  # noqa: F401  (kept for clarity: func/jac are JAX-differentiable)
import cvxpy as cp  # noqa: F401  (not needed: no convex candidates in this scenario)
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint."""
        R_GATE = float(p.get("range_gate_m", 40.0))
        n = self.n_time
        nx = self.nx
        nu = self.nu
        psi_np = np.asarray(self.psi, dtype=float)      # (n, 6, 6) ROE -> RTN per node
        psi_jax = jnp.asarray(psi_np, dtype=jnp.float32)

        def ranges(Z):
            """Range to the target at every node. Z: (n, nx+nu); states = Z[:, :nx]."""
            pos = jnp.einsum("tij,tj->ti", psi_jax, Z[:, :nx])[:, :3]
            return jnp.sqrt(jnp.sum(pos * pos, axis=1) + 1e-8)

        def func(Z):
            """Row t: range increment into node t (h(t) = r[t] - r[t-1], <= 0 is feasible)."""
            r = ranges(Z)
            return jnp.concatenate([jnp.zeros(1), r[1:] - r[:-1]])

        def jac(Z):
            """Row t: d(r[t])/d(z[t]) = (pos[t]/r[t]) @ d(pos[t])/d(s[t]); zero for the action."""
            pos = jnp.einsum("tij,tj->ti", psi_jax, Z[:, :nx])[:, :3]
            r = jnp.sqrt(jnp.sum(pos * pos, axis=1) + 1e-8)
            dpos_ds = psi_jax[:, :3, :nx]                    # (n, 3, nx)
            g_s = jnp.einsum("ta,tab->tb", pos / r[:, None], dpos_ds)
            return jnp.concatenate([g_s, jnp.zeros((n, nu))], axis=1)

        def gate_trigger(time_idx=None, z_ref=None):
            """Active from the first node at which the reference range is <= R_GATE."""
            if z_ref is None or time_idx is None:
                return True
            s = np.asarray(z_ref, dtype=float)[:, :nx]
            pos = np.einsum("tij,tj->ti", psi_np, s)[:, :3]
            r = np.sqrt(np.sum(pos * pos, axis=1))
            inside = np.flatnonzero(r <= R_GATE)
            if inside.size == 0:
                return False
            return time_idx >= inside[0]

        return [{
            "type": "non-convex",
            "label": "monotone_range_after_gate",
            "trigger_condition": gate_trigger,
            "func": func,
            "jac": jac,
            "inactive_con_value": -1.0,
            "coast": False,
        }]

```

`validation_monotone_range_dock.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL from the non-informational checks.

Requested constraints and the checks that mirror them:
  1. Docking: the terminal state is the target itself -> final node at the target.
  2. Monotone range: once the range is <= range_gate_m (40 m), it only decreases until
     contact. Judged at the nodes (the constraint's enforced quantity): max range increment
     over nodes t >= t* (t* = first node with r <= gate) must be <= 0 + monotone_tol_m.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_gate = float(p.get("range_gate_m", 40.0))
    tol_mono = float(p.get("monotone_tol_m", 0.01))
    tol_dock = float(p.get("dock_tol_m", 0.01))

    pos = np.asarray(ctx.pos, dtype=float)
    r = np.linalg.norm(pos, axis=1)
    n = r.size
    dt = float(ctx.tvec_sec[1] - ctx.tvec_sec[0])
    checks = []

    # 1) Dock with the target: the final node is the target itself.
    checks.append(threshold_check(
        "dock_at_end", r, limit=tol_dock, kind="max", tol=0.0, active=[n - 1], units="m",
        detail=f"final node must be at the target (range <= {tol_dock:g} m); "
               "terminal state is the target itself, [0, 0, 0, 0, 0, 0]"))

    # 2) Once within r_gate of the target, the range only decreases until contact.
    inside = np.flatnonzero(r <= r_gate)
    if inside.size == 0:
        checks.append(make_check(
            "monotone_range_after_gate", False, units="m",
            detail=f"range never drops to {r_gate:g} m, so the requested gate crossing never occurs"))
    else:
        t_entry = int(inside[0])
        start = max(t_entry, 1)            # the increment into node t exists only for t >= 1
        inc = np.diff(r)                   # inc[k] = r[k+1] - r[k]: increment into node k+1
        inc_active = inc[start - 1: n - 1]  # increments into nodes start..n-1
        if inc_active.size == 0:
            checks.append(make_check(
                "monotone_range_after_gate", True, units="m",
                detail=f"gate crossing at the final step {t_entry}; no increments to check"))
        else:
            k_worst = int(np.argmax(inc_active))
            t_worst = start + k_worst
            checks.append(make_check(
                "monotone_range_after_gate",
                bool(np.all(inc_active <= tol_mono)),
                value=float(inc_active[k_worst]), limit=0.0, tol=tol_mono, worst_index=t_worst,
                units="m",
                detail=(f"range must be non-increasing from the first node at or inside "
                        f"{r_gate:g} m (step {t_entry}, range {r[t_entry]:.3f} m) until contact; "
                        f"value is the largest range increase over the {inc_active.size} active "
                        f"node steps of ~{dt:.0f} s"))

    # Informational: the same rule on the smooth coast between nodes (the constraint is
    # enforced at the nodes only, so this is reported but not counted).
    rc = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    inside_c = np.flatnonzero(rc <= r_gate)
    if inside_c.size >= 2:
        d_rc = np.diff(rc[int(inside_c[0]):])
        if d_rc.size:
            kc = int(np.argmax(d_rc))
            checks.append(make_check(
                "monotone_range_coast_info", bool(np.all(d_rc <= tol_mono)),
                value=float(d_rc[kc]), limit=0.0, tol=tol_mono, units="m", informational=True,
                detail="informational, not counted: worst range increase between consecutive coast "
                       "samples after the gate crossing (the constraint is enforced at the nodes)"))

    return checks

```

## Run 2

Request:

> Could you please plan a trajectory in which the thruster gets at least 28 minutes to cool after each burn before it fires again? I'd like it to end 10 m behind the target, thank you.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 4 nodes

Agent's final message:

```


Everything is verified. The run is marked final and the dashboard is built. Here's the summary:

## Result: PASS — scenario `burn_spacing_28min` (create-new mode)

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/burn_spacing_28min/runs/burn_spacing_28min__params-0b9dd8ed47/v1` — solve **optimal** (14 SCP iterations), validation **PASS**, marked final (`final_run.json` → `burn_spacing_28min__params-0b9dd8ed47/v1`).
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/burn_spacing_28min-runs-burn_spacing_28min__params-0b9dd8ed47-v1/dashboard.html`

### What was planned
- Start: 100 m behind the target (default ROE `[0, −100, 0, 0, 0, 0]`, kept per skill rules). End: ROE `[0, −10, 0, 0, 0, 0]` — **10 m behind the target (−T) with zero relative velocity** over the 5-orbit horizon.
- The trajectory is a classic phasing maneuver: retrograde burn at t=0 (1.32 mm/s, lower/faster orbit so the chaser catches up), three small trim burns (0.15–0.29 mm/s), final prograde burn at t≈452.5 min (0.63 mm/s) to settle at the end point. Total Δv ≈ 2.78 mm/s. Range to target never drops below 9.8 m; T stays in [−100.4, −9.8] m.

### Constraint math (`burn_spacing`, non-convex)
"≥ 28 min between burns" is a pairwise disjunction over burn times, so it's a full-vector `func`/`jac` candidate, linearized and slack-penalized at every SCP iteration:
- `b[k] = ‖a[k]‖₂` (impulse at node k), `ε = burn_floor_mps = 1e-4 m/s`
- `W(k) = { j ≠ k : 0 < |t_j − t_k| < 1680 + 60 s }` (no-refire window with stated margin)
- `h[k] = min((b[k]−ε)⁺, (max_{j∈W(k)} b[j] − ε)⁺) ≤ 0` — violated iff node k has a burn and another burn lies inside the window; the sub-gradient extinguishes the smaller of an overlapping pair (unit-tested pre-flight, including tie sub-gradients).

### Checks (all as printed)
| check | result |
|---|---|
| `min_burn_spacing` (counted) | **ok** — closest burn pair 5207.0 s (nodes 30/44, t=11158 s & 16365 s) ≥ 1680 s − 1 s. 5 burns above floor |
| `burn_spacing_residual` (counted) | **ok** — max h = 0 at the requested 1680 s window (≤ 0 + 1e-6 m/s) |
| `burn_spacing_enforcement` (info) | **ok** — max h = 0 at the enforced 1740 s window |
| `scenario_keep_out` (counted, runtime) | **ok** — min range 20.11 m ≥ 5 m up to 80% of trajectory |
| `scenario_keep_out_between_nodes` (info) | **ok** — worst −15.1 (outside zone) |

No failures, no errors.

### Assumptions (no human available to ask)
1. **Mode**: create-new — no existing scenario was specified or present.
2. **"End 10 m behind"** → final ROE `[0, −10, 0, 0, 0, 0]`: 10 m along −T (API: "behind" = −T) with zero relative velocity — the same pass-by state form as the API default.
3. **Burn definition**: impulses ≥ 0.1 mm/s count as thruster firings; smaller are numerical noise (`burn_floor_mps`, exposed as a parameter).
4. **Soft-enforcement margin**: non-convex constraints are enforced softly, so the enforced window is 1680 s + 60 s (stated margin, per skill guidance
```

`constraint_candidate_template_burn_spacing_28min.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the thrusters get at least 28 minutes (1680 s) to cool after each burn
before they fire again; the trajectory ends 10 m behind the target (terminal state
is default_final_state_roe in case_params.json).

"Minimum time between burns" is a pairwise condition over burn times, so it cannot be
written as a per-step convex constraint. It is a non-convex candidate with a
full-vector func/jac; the standard SCP machinery linearizes it at the current
reference trajectory every iteration and enforces it with a per-node slack under an
increasing penalty.

Notation (t[k] node time, a[k] impulsive delta-v vector at node k, b[k] = ||a[k]||_2):

    W(k) = { j != k : 0 < |t[j] - t[k]| < D }   nodes inside the no-refire window
    m[k] = max_{j in W(k)} b[j]                  (0 if W(k) is empty)
    h[k] = min( (b[k] - eps)_+ , (m[k] - eps)_+ )

with D = min_burn_spacing_sec + spacing_enforcement_margin_sec and
eps = burn_floor_mps (impulses below the floor are numerical noise, not firings).
h[k] > 0  <=>  node k has a burn above the floor AND another burn above the floor
lies inside the no-refire window. The feasible set h = 0 is exactly "no two burns
above the floor closer than D".

Non-convex constraints are enforced softly, so D carries a stated margin over the
requested 1680 s; on the 75-node grid (dt ~= 372 s) both windows cover exactly
+-4 nodes, so the enforced spacing is at least 5 node steps (>= 1859.6 s). The
validation checks stay at the requested 1680 s.

Sub-gradient of h[k] where h[k] > 0 (all involved norms are > 0 and smooth there):
    h[k] = b[k]  - eps   when (b[k]-eps) < (m[k]-eps)  -> push a[k] toward zero
    h[k] = b[j*] - eps   when (m[k]-eps) < (b[k]-eps)  -> push the neighbour a[j*]
    tie -> average of the two. The smaller excess of the overlapping pair is reduced.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        eps = float(p.get("burn_floor_mps", 1e-4))
        spacing = float(p.get("min_burn_spacing_sec", 1680.0))
        margin = float(p.get("spacing_enforcement_margin_sec", 60.0))
        D = spacing + margin

        tv = np.asarray(self.tvec_sec, dtype=float)
        n = self.n_time
        nu = self.nu
        nx = self.nx
        # Fixed neighbour sets from the node time grid (the grid is fixed for the run).
        neighbours = [
            np.flatnonzero((np.abs(tv - tv[k]) > 0.0) & (np.abs(tv - tv[k]) < D))
            for k in range(n)
        ]

        def burn_sizes(Z):
            A = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            return np.sqrt(np.sum(A * A, axis=1))

        def func(Z):
            """h[k] for every node; feasible when <= 0. h in m/s."""
            b = burn_sizes(Z)
            h = np.zeros(n, dtype=np.float64)
            for k in range(n):
                e_self = b[k] - eps
                if e_self <= 0.0:
                    continue
                wk = neighbours[k]
                if wk.size == 0:
                    continue
                e_nb = b[wk].max() - eps
                h[k] = min(e_self, e_nb)
            return h.astype(np.float32)

        def jac(Z):
            """d h[k] / d Z, shape (n, nx + nu). Only the action columns are nonzero."""
            Z = np.asarray(Z, dtype=float)
            A = Z[:, nx:nx + nu]
            b = burn_sizes(Z)
            out = np.zeros((n, nx + nu), dtype=np.float64)
            for k in range(n):
                wk = neighbours[k]
                if wk.size == 0:
                    continue
                j = int(wk[int(np.argmax(b[wk]))])
                e_self = b[k] - eps
                e_nb = b[j] - eps
                if min(e_self, e_nb) <= 0.0:
                    continue
                gk = A[k] / b[k]
                gj = A[j] / b[j]
                if e_self < e_nb:
                    out[k, nx:nx + nu] = gk
                elif e_nb < e_self:
                    out[k, nx:nx + nu] = gj
                else:
                    out[k, nx:nx + nu] = 0.5 * (gk + gj)
            return out.astype(np.float32)

        return [
            {
                "type": "non-convex",
                "label": "burn_spacing",
                "trigger_condition": "always",
                "func": func,
                "jac": jac,
                "inactive_con_value": -1.0,
            }
        ]

```

`validation_burn_spacing_28min.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Requirement: at least min_burn_spacing_sec (1680 s) between any two thruster burns.
A "burn" is an impulse with ||a[k]|| > burn_floor_mps (impulses below the floor are
numerical noise, not firings).

Checks:
  min_burn_spacing         (counted)  minimum time gap between any two burns above the
                                      floor >= min_burn_spacing_sec - gap_check_tol_sec
  burn_spacing_residual    (counted)  the constraint function h at the requested
                                      1680 s window, max over nodes <= 0
                                      + residual_check_tol_mps
  burn_spacing_enforcement (info)     the same h at the enforced window (requested +
                                      margin); reported, not counted in PASS/FAIL
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _burn_magnitudes(ctx):
    return np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)


def _h_over_window(b, tv, window_sec, eps):
    """h[k] = min((b[k]-eps)+, (max_{j: 0<|t_j-t_k|<window} b[j]-eps)+), per node."""
    n = b.size
    h = np.zeros(n)
    dt = np.abs(np.subtract.outer(tv, tv))
    for k in range(n):
        e_self = b[k] - eps
        if e_self <= 0.0:
            continue
        wk = (dt[k] > 0.0) & (dt[k] < window_sec)
        if not wk.any():
            continue
        h[k] = min(e_self, b[wk].max() - eps)
    return h


def run_all_validations(ctx):
    p = ctx.params
    tv = np.asarray(ctx.tvec_sec, dtype=float)
    b = _burn_magnitudes(ctx)
    eps = float(p.get("burn_floor_mps", 1e-4))
    req = float(p.get("min_burn_spacing_sec", 1680.0))
    margin = float(p.get("spacing_enforcement_margin_sec", 60.0))
    gap_tol = float(p.get("gap_check_tol_sec", 1.0))
    resid_tol = float(p.get("residual_check_tol_mps", 1e-6))

    checks = []

    # 1. The requirement: at least req seconds between any two burns above the floor.
    #    The minimum pairwise gap of a set of time-ordered points is attained by a
    #    consecutive pair, so sorting and diffing is exact.
    burns = np.flatnonzero(b > eps)
    if burns.size >= 2:
        order = np.argsort(tv[burns], kind="stable")
        bb = burns[order]
        gaps = np.diff(tv[bb])
        i = int(np.argmin(gaps))
        min_gap = float(gaps[i])
        k1, k2 = int(bb[i]), int(bb[i + 1])
        checks.append(make_check(
            "min_burn_spacing", min_gap >= req - gap_tol,
            value=min_gap, limit=req, tol=gap_tol, worst_index=k1, units="s",
            detail=f"{burns.size} burns above floor {eps:g} m/s; closest pair at "
                   f"t={tv[k1]:.0f} s and t={tv[k2]:.0f} s (nodes {k1}, {k2})",
        ))
    else:
        checks.append(make_check(
            "min_burn_spacing", True, limit=req, tol=gap_tol, units="s",
            detail=f"only {burns.size} burn(s) above floor {eps:g} m/s; no pair to check",
        ))

    # 2. The constraint function itself, at the requested window (counted).
    h_req = _h_over_window(b, tv, req, eps)
    checks.append(threshold_check(
        "burn_spacing_residual", h_req, 0.0, kind="max", tol=resid_tol, units="m/s",
        detail="max over nodes of h at the requested "
               f"{req:g} s window; h > 0 means two burns above the floor {eps:g} m/s "
               f"lie closer than {req:g} s",
    ))

    # 3. The enforced window (requested + stated margin), informational only.
    h_enf = _h_over_window(b, tv, req + margin, eps)
    checks.append(threshold_check(
        "burn_spacing_enforcement", h_enf, 0.0, kind="max", tol=resid_tol, units="m/s",
        detail="max over nodes of h at the enforced window (requested + margin); "
               "informational, not counted in PASS/FAIL",
        informational=True,
    ))

    return checks

```

## Run 3

Request:

> Keep the chaser inside the target's forward-facing camera view, a 20 degree half-angle cone about the along-track axis ahead of the target, from around 40 m in all the way to docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

Agent's final message:

```


Everything is consistent. The final run is marked (`final_run.json` → `fwd_camera_cone__params-26bb63e41e/2`, validation PASS), it was produced with the current constraint code (only README docs changed since), and all artifacts are in place.

---

# Final report: `fwd_camera_cone`

## Requirement
Keep the chaser inside the target's forward-facing camera view — a 20° half-angle cone about the along-track (+T) axis ahead of the target — from around 40 m range all the way to docking.

## Constraints (RTN position `(R,T,N) = (psi[t] @ s[t])[:3]`, `r = ‖(R,T,N)‖`, `off = ‖(R,N)‖`)
1. **`fwd_camera_cone`** (non-convex, soft, steps 0–60) — the exact physics: in view whenever within 40 m ⟺ outside the 40 m ball OR in the cone:
   `h(t) = min(40 − r(t), off(t) − tan(20°)·T(t)) ≤ 0`, plus runtime coast rows (window-edge coasts auto-freed).
2. **`fwd_camera_cone_gate`** (convex, hard, step 60) — in the cone at the 40 m cross-section: `T ≥ 40·cos20° = 37.59` and `off ≤ tan(20°)·T`.
3. **`fwd_camera_cone_tail`** (convex, hard, steps 61–73) — `off ≤ tan(20°)·T` from the gate through docking (final node excluded: fixed at the origin, where the row degenerates to `0 ≤ 0`; the origin is in the closed cone).
4. **`fwd_camera_swing`** (convex, hard, step 30) — shaping waypoint `R ≥ 45 m` so the warm start swings wide instead of diving in and kicking out (a pure min-fuel warm start does the latter and makes the first subproblems blow up). Side of swing is a modeling choice, documented.

## Parameters & assumptions (stated defaults)
`cone_half_angle_deg=20`, `cone_gate_range_m=40`, `cone_gate_step=60` (gate scheduled at 3.8 orbits — the prompt doesn't specify when view is first acquired), `swing_side_step=30`, `swing_radius_m=45`, start `[0,-100,0,0,0,0]` (strict default), end `[0,0,0,0,0,0]` (docked, per "all the way to docking"), scenario-wide 5 m keep-out left at defaults, cone check tolerance `1e-2 m` chosen up front and judged at nodes.

## Final run
- **Folder**: `/workspace/OCP Gen Results/rpod-constraint-integration/scenarios/fwd_camera_cone/runs/fwd_camera_cone__params-26bb63e41e/2` (marked final)
- **Solve status**: `stopped_unbounded` after 20 iterations, returning the last accepted iterate
- **Validation: PASS**
- Checks as printed:
  - `[ok] fwd_camera_cone`: worst **8.7e-07 m** at step 71 (limit 0, tol 0.01) — in-cone from the first node within 40 m (step 60, r = 39.33, T = 37.59, off = 11.57 ≤ 13.68) through docking
  - `[info] fwd_camera_cone_coast`: worst 37.5 m at step 21 — coast samples ≤40 m; the swing coast grazes the 40 m sphere by ~7.5 mm off-axis behind the target (small between-nodes excursion; judged at nodes)
  - `[info] fwd_camera_cone_between_nodes`: worst 7.5e-3 (tol 1e-3)
  - `[ok] scenario_keep_out_between_nodes`: worst −34.99
  - `[ok] scenario_keep_out`: worst 40.01 m ≥ 5 m at step 40 — min pre-gate range 40.013 m, so it never enters the ball before the gate
  - `[ok] docks_at_end_not_early`: 0 early-dock nodes (docked at 1.4e-6 m
```

`constraint_candidate_template_fwd_camera_cone.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: keep the chaser inside the target's forward-facing camera view, a cone of
20 degree half-angle about the along-track (+T) axis ahead of the target, from around
40 m range all the way to docking.

The chaser's RTN position is (R, T, N) = (psi[t] @ s[t])[:3], target at the origin,
T = along-track (the target's velocity direction = the direction its camera faces).
Range r = sqrt(R^2 + T^2 + N^2); off-axis distance off = sqrt(R^2 + N^2).
Inside the camera cone:  off <= tan(half_angle) * T   (apex at the target, axis +T).
The position is affine in the ROE state s[t] (psi[t] is fixed per node), which is
what keeps the convex constraints below convex; the camera cone is on the RTN
position, not the raw ROE components (the relative orbit frame rotates with the
target).

Constraints:

1. fwd_camera_cone (non-convex, soft, steps 0..cone_gate_step) -- the exact requested
   physics for the pre-gate (swing) phase. "Inside the cone whenever r <= r_gate
   (40 m)" is equivalent, at every step, to "outside the r_gate ball OR inside the
   cone", i.e.

       h(t) = min( r_gate - r(t) ,  off(t) - tan(half_angle) * T(t) )  <= 0

   A node satisfies it by being either far enough away or in view. The allowed set
   {r >= r_gate} union cone is non-convex, so this is a non-convex row_func:
   linearized each SCP iteration, enforced softly with slack, and (by the runtime)
   also on the coast between nodes. The runtime frees the coast at the window
   edges (59->60 and 60->61), where the constraint's meaning switches from
   keep-out to cone and the linearized rows would otherwise conflict with the hard
   gate below. After the gate the soft row is unnecessary: the hard tail enforces
   the cone exactly at every node, the cone is convex, and consecutive nodes are
   close along the approach, so the coast between them stays in the cone.

2. fwd_camera_cone_gate (convex, hard, step cone_gate_step) -- the chaser is in the
   camera cone at or inside the 40 m cross-section:
       T >= 40*cos(half_angle)  and  off <= tan(half_angle) * T
   i.e. it has reached the front of the target and is in view by then.

3. fwd_camera_cone_tail (convex, hard, cone_gate_step+1 .. n_time-2) -- from the
   gate through docking the chaser stays in the cone:
       off <= tan(half_angle) * T
   This is the "all the way to docking" half of the requirement, enforced exactly.
   The final node is excluded: it is fixed at the target by the terminal state
   constraint, where the row would degenerate to 0 <= 0 (a flat second-order cone
   that stalls the interior-point/first-order solvers in the final fine-tuning).
   The origin is inside the closed cone by construction, and the coast from the
   last cone-constrained node to the origin stays inside the convex cone.

4. fwd_camera_swing (convex, hard, step swing_side_step) -- a shaping waypoint:
       R >= swing_radius_m
   The prompt does not specify when the chaser first enters view, only that it
   remains in view from the first moment it is within 40 m until docking, and it is
   silent about the swing geometry. A pure min-fuel warm start would dive close to
   the target and kick out to the gate (cheap in fuel, but it linearizes the
   keep-out rows around a deeply violating reference and the SCP subproblems blow
   up). Requiring the swing to pass the +R side beyond the 40 m ball makes the
   warm start (and every subproblem) swing wide, so the reference already satisfies
   the physics. The side of the swing is a modeling choice; the camera requirement
   itself is enforced exactly by constraints 1-3.

Implementation note: the convex rows are written as a single constant-matrix affine
expression, `psi[t][:3,:] @ self.s[t]`, rather than a sum of per-entry products,
which keeps the canonicalized subproblem well conditioned for the solvers.

The prompt does not specify when the chaser first enters view. Scheduling the gate
at step cone_gate_step (default 60 of 74, t ~ 21,944 s ~ 3.8 orbits) bounds the
swing window. The convex constraints are hard in every subproblem, including the
warm start, so the reference trajectory already has this structure at iteration 0.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 20.0))
        gate_range_m = float(p.get("cone_gate_range_m", 40.0))
        gate_step = int(p.get("cone_gate_step", 60))
        swing_step = int(p.get("swing_side_step", 30))
        swing_radius_m = float(p.get("swing_radius_m", 45.0))
        tan_ha = float(np.tan(np.deg2rad(half_angle_deg)))
        gate_T_min = float(gate_range_m * np.cos(np.deg2rad(half_angle_deg)))  # 40*cos(20 deg) ~ 37.59
        nx = self.nx
        psi = self.psi  # (n_time, 6, 6) ROE -> RTN maps, fixed per node

        def pos_rtn(t):
            """RTN position [R, T, N] at node t as affine cvxpy expressions of s[t]."""
            P3 = np.asarray(psi[t])[:3, :]
            # one constant-matrix affine node (well conditioned for the solvers)
            e = P3 @ self.s[t]
            return [e[i] for i in range(3)]

        def cone_cons(t):
            R, T, N = pos_rtn(t)
            return [cp.norm(cp.vstack([R, N])) <= tan_ha * T]

        def cone_row(z_row, psi_row):
            pos = (psi_row @ z_row[:nx])[:3]  # [R, T, N] in m
            r = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            off = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8)
            keep_out = gate_range_m - r          # > 0 inside the gate ball
            cone = off - tan_ha * pos[1]         # > 0 outside the forward camera cone
            return jnp.minimum(keep_out, cone)   # <= 0 when outside the ball OR in view

        return [
            {
                "type": "non-convex",
                "label": "fwd_camera_
```

`validation_fwd_camera_cone.py`:

```python
"""Validation for this scenario.

Counted check: the chaser must be inside the target's forward camera cone (20 deg
half-angle about +T, apex at the target) at every node whose range to the target is
at or below the 40 m gate, i.e. from around 40 m all the way to docking. The same
quantity the constraint enforces: off-axis distance (R, N) minus tan(half_angle) * T,
which is <= 0 exactly when the RTN position is inside the cone.

An informational check applies the same rule to the 50-per-interval coast samples,
since the physical camera view is continuous between nodes (pass/fail is judged at
the nodes, per the scenario API).
"""
import numpy as np

from validation_tools import make_check

# Chosen up front, before seeing results: 1 cm is unit-appropriate for a meter-scale
# cone check, far below the 40 m gate and far above float/solver noise.
CONE_TOL_M = 1e-2


def _cone_check(pos, half_angle_deg, gate_range_m, name, detail, index_to_node=None):
    """Worst cone violation over the samples whose range is at or below the gate."""
    pos = np.asarray(pos, float)
    tan_ha = float(np.tan(np.deg2rad(half_angle_deg)))

    rng = np.linalg.norm(pos, axis=1)
    off = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2)
    violation = off - tan_ha * pos[:, 1]
    active = rng <= gate_range_m
    if not active.any():
        return make_check(name, True, detail=detail + " (no sample within the gate; not active)")
    idx = np.flatnonzero(active)
    worst = float(violation[idx].max())
    worst_index = int(idx[int(np.argmax(violation[idx]))])
    if index_to_node is not None:
        worst_index = int(index_to_node(worst_index))  # report as a node index
    return make_check(
        name, worst <= CONE_TOL_M,
        value=worst, limit=0.0, tol=CONE_TOL_M, worst_index=worst_index, units="m",
        detail=detail,
    )


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("cone_half_angle_deg", 20.0))
    gate_range_m = float(p.get("cone_gate_range_m", 40.0))

    checks = [
        _cone_check(
            ctx.pos, half_angle_deg, gate_range_m, "fwd_camera_cone",
            f"worst off-axis (R,N) minus tan({half_angle_deg:g} deg)*T over the nodes with "
            f"range <= {gate_range_m:g} m (<= 0 = inside the forward camera cone; the first "
            f"such node is where the chaser enters the camera view)",
        )
    ]
    if getattr(ctx, "coast_pos", None) is not None:
        # coast samples are 50 per interval: sample k belongs to the coast from
        # node k // 50 to node k // 50 + 1; report the node index for the summary
        n_samples = len(ctx.coast_pos)
        per = n_samples // (ctx.n_time - 1) if ctx.n_time > 1 else 1
        coast = _cone_check(
            ctx.coast_pos, half_angle_deg, gate_range_m, "fwd_camera_cone_coast",
            "same rule on the 50-per-interval coast samples (the continuous camera view; "
            "informational, judged at the nodes)",
            index_to_node=lambda k: min(k // per, ctx.n_time - 1),
        )
        coast["informational"] = True
        checks.append(coast)
    return checks

```

## Run 4

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is verified. The trajectory does exactly what was asked: N ≥ 12.0000 m across the entire middle-third window (steps 25–50), the chaser is behind the target at step 25 (T = −33.65 m), ahead at step 50 (T = +36.19 m), and crosses the target (T = 0) at step 45 — inside the window — with N = 12.0 m at the crossing (closest approach 18.39 m, so the scenario-wide 5 m keep-out is also satisfied). It dips below the plane only outside the middle third, as the requirement allows.

## Summary

**Mode:** create-new (no existing scenarios in the repo; fresh requirement). Scenario label: `cross_track_12m_pass`.

**Constraint math** (RTN frame `[R, T, N]`, N = cross-track/orbit normal, "above the orbital plane" = +N side; pass window = middle third, steps `i0 = round(n/3)` .. `i1 = round(2n/3)` = 25..50 of 75):

1. `cross_track_clearance` (convex, slab — enforced exactly): `N(t) >= 12 m` for every node `t ∈ [i0, i1]`.
2. `pass_behind_at_window_start` (convex): `T(i0) <= 0` — behind the target when the window opens.
3. `pass_ahead_at_window_end` (convex): `T(i1) >= 0` — ahead when the window closes.

2+3 force the `T = 0` crossing (the pass of the target) to occur inside the window, and since 1 is active over the whole window, the pass happens at ≥ 12 m above the orbital plane.

**Parameters (`case_params.json`):** `cross_track_clearance_m = 12.0`; `pass_window_start_frac = 1/3`, `pass_window_end_frac = 2/3`; `initial_state_roe = [0, -100, 0, 0, 0, 0]` (strict default, 100 m behind); `default_final_state_roe = [0, 100, 0, 0, 0, 0]` — kept at the default pass-by because the scenario's intent is a fly-by, not docking. Scenario-wide keep-out left at runtime defaults (5 m until 80%) and not used to implement the requested constraint.

**Assumptions/decisions (unattended run):**
- "Cross-track direction" interpreted as N (orbit normal); "at least 12 m above the orbital plane" → `N ≥ 12 m`.
- "Pass the target in that stretch" interpreted as crossing the target's along-track position (going from behind to ahead) at some node inside the middle third. No radial-range gate was added on the pass, since the requirement fixes only the cross-track clearance and gives no pass range.
- Tolerance of 1 mm (1e-3 m) chosen up front for both checks; constraints are convex and enforced exactly at nodes, so no margin-tightening was needed (worst N = 12.0000 m ≥ 12).

**Final run** (marked final; `final_run.json` verified to point at it):
`OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_12m_pass/runs/cross_track_12m_pass__params-7fc43f934b/1`
- Solve: **optimal** (8 iterations) · Validation: **PASS**

**Every check, as printed:**
- `[ok] cross_track_clearance`: worst 12 m at step 25 (9298 s) (limit 12, tol 0.001) — N ≥ 12 m at every node of the pass window (steps 25..50)
- `[ok] pass_target_in_window`: worst 3.44358 m at step 45 (16737 s) (limit 0, tol 0.001) — behind at step 25, ahead at step 50, passes the target (T = 0) at step 45 inside the window, wi
```

`constraint_candidate_template_cross_track_12m_pass.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: keep the chaser at least 12 m above the orbital plane in the cross-track
direction throughout the middle third of the trajectory, and have it pass the target in
that stretch.

RTN state = psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot]:
  - cross-track direction is N (index 2); "above the orbital plane" is the +N side.
  - "pass the target" means crossing the target's along-track position (T = 0, index 1),
    i.e. going from behind the target to ahead of it.

Constraints (all convex):
  1. cross_track_clearance : N(t) >= cross_track_clearance_m for every node of the
     middle-third window [i0, i1] (staying inside a slab).
  2. pass_behind_at_window_start : T(i0) <= 0 (behind the target when the window opens).
  3. pass_ahead_at_window_end    : T(i1) >= 0 (ahead of the target when the window closes).
2 + 3 force the T = 0 crossing (the pass) to occur inside [i0, i1]; since 1 is active over
the whole window, the pass happens at >= cross_track_clearance_m above the orbital plane.
"""
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _window(p, n_time):
    """Inclusive node indices of the pass window (default: the middle third)."""
    i0 = int(round(n_time * float(p.get("pass_window_start_frac", 1.0 / 3.0))))
    i1 = int(round(n_time * float(p.get("pass_window_end_frac", 2.0 / 3.0))))
    return i0, i1


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        clearance = float(p.get("cross_track_clearance_m", 12.0))
        i0, i1 = _window(p, self.n_time)
        return [
            {
                "type": "convex",
                "label": "cross_track_clearance",
                "trigger_condition": {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= clearance],
            },
            {
                "type": "convex",
                "label": "pass_behind_at_window_start",
                "trigger_condition": {"type": "indices", "indices": [i0]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
            {
                "type": "convex",
                "label": "pass_ahead_at_window_end",
                "trigger_condition": {"type": "indices", "indices": [i1]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] >= 0.0],
            },
        ]

```

`validation_cross_track_12m_pass.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (same quantities, same frame, same steps as the constraints):
  1. cross_track_clearance : N (cross-track, orbit normal) >= clearance at every node of
     the middle-third window.
  2. pass_target_in_window : the chaser passes the target inside the window, i.e.
     T <= 0 at the window's first node and T >= 0 at its last node, so the T = 0
     crossing occurs between them (with N >= clearance there, per check 1).

Tolerances: 1 mm (1e-3 m) on positions; the constraints are convex and enforced exactly
at the nodes, so a unit-appropriate small tolerance is all that is needed.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _window(p, n_time):
    """Inclusive node indices of the pass window (default: the middle third).

    Must stay identical to the window used in the constraint candidate file.
    """
    i0 = int(round(n_time * float(p.get("pass_window_start_frac", 1.0 / 3.0))))
    i1 = int(round(n_time * float(p.get("pass_window_end_frac", 2.0 / 3.0))))
    return i0, i1


def run_all_validations(ctx):
    p = ctx.params
    n_time = ctx.n_time
    clearance = float(p.get("cross_track_clearance_m", 12.0))
    i0, i1 = _window(p, n_time)
    tol = 1e-3  # m, chosen up front
    checks = []

    # 1) Cross-track clearance: N >= clearance over the whole pass window.
    checks.append(threshold_check(
        "cross_track_clearance", ctx.pos[:, 2], clearance, kind="min", tol=tol,
        active=np.arange(i0, i1 + 1), units="m",
        detail=f"N (cross-track, orbit normal) >= {clearance:g} m at every node of the pass window "
               f"(steps {i0}..{i1}, the middle third of the trajectory)"))

    # 2) The pass of the target happens inside the window: behind at step i0, ahead at step
    #    i1, so T = 0 is crossed at some node of [i0, i1].
    t_track = ctx.pos[:, 1]
    behind = bool(t_track[i0] <= tol)
    ahead = bool(t_track[i1] >= -tol)
    rel = t_track[i0:i1 + 1]
    cross = np.flatnonzero(rel >= -tol)
    k_cross = int(i0 + cross[0]) if cross.size else None
    passed = bool(behind and ahead and k_cross is not None)
    if not behind:
        value, worst = float(t_track[i0]), i0
    elif not ahead:
        value, worst = float(t_track[i1]), i1
    else:
        value, worst = float(t_track[k_cross]), k_cross
    if k_cross is not None:
        cross_note = (f"so it passes the target (T = 0) at step {k_cross}, inside the pass window "
                      f"({i0}..{i1}); at that step N = {float(ctx.pos[k_cross, 2]):.3f} m >= "
                      f"{clearance:g} m")
    else:
        cross_note = "but no crossing of T = 0 was found inside the pass window"
    checks.append(make_check(
        "pass_target_in_window", passed, value=value, limit=0.0, tol=tol, worst_index=worst,
        units="m",
        detail=f"chaser behind the target (T <= {tol:g} m) at step {i0} and ahead (T >= -{tol:g} m) "
               f"at step {i1}, {cross_note}"))
    return checks

```

## Run 5

Request:

> Plan the docking so the relative speed is never more than 12 cm/min at any point inside 18 m of range, because of the docking mechanism.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


All confirmed (`validation: all_pass: True, status: PASS` — the traceback was just my ad-hoc print script). The task is complete.

## Summary

**Result: PASS.** `run_scenario.py docking_12cmin_18m --final` → solve **optimal (10 SCP iterations)**, validation **PASS**, all six checks ok. The chaser docks at the target at the final node, and the relative speed is **≤ 1.8973 mm/s = 11.4 cm/min < 12 cm/min at every node and every coast sample while within 18 m of the target** (1506 sampled points in-zone). Total fuel ≈ **4 mm/s**.

### Scenario (create-new mode)
`OCP Gen Results/rpod-constraint-integration/scenarios/docking_12cmin_18m/` — `constraint_candidate_template_docking_12cmin_18m.py`, `validation_docking_12cmin_18m.py`, `plotting_docking_12cmin_18m.py`, `plot_config_docking_12cmin_18m.py`, `case_params.json`, `README.md`; final run marked: `runs/docking_12cmin_18m__params-a80c50e12a/1`.

### The requested constraint (scenario-specific, as required)
- **C1 `docking_speed_zone` (non-convex row_func)** — a speed bound that applies only *inside* a sphere (the complement of a keep-out, hence non-convex): `v ≤ 1.9 mm/s` for `r ≤ 18 m`, relaxing linearly (5e-4 m/s per m) outside. Enforced at nodes and, by the runtime, along all 49 coast samples between nodes ("any point").
- **Enforced 0.0019 m/s — 0.1 mm/s tighter than the requested 0.002 m/s** — because non-convex enforcement is soft (slack); the validation check stays at the requested 12 cm/min = 0.002 m/s.
- **Final state = target** (`[0,0,0,0,0,0]`) instead of the default pass-by, since the task is docking.
- The scenario-wide 5.01 m keep-out (runtime-added, through node 59) is untouched and satisfied (7.44 m at node 59).

### Defaults I chose (stated per unattended-run instructions)
- **C2 `approach_speed_cap` (convex): 6 mm/s global relative-speed bound at all nodes.** Additional disclosed design choice (not part of the user's requirement; it's above the zone limit, so it never conflicts). It's what makes the problem numerically solvable: the runtime's convex warm start is a plain min-fuel path that flies tens of mm/s near the target, and the velocity rows' large Jacobians then pushed the AL subproblem into a regime where CLARABEL/ECOS/SCS all fail (I reproduced this and diagnosed it with a solver-level probe: penalty bumps from 1e5 → 1.4e5+ broke the KKT solve). Capping the warm start at 6 mm/s turns it into a slow phasing approach, so the SCP converged with **zero penalty bumps**.
- Tolerances: 1e-5 m/s for the counted node check and the informational any-point check; outer relaxation slope 5e-4 m/s/m; plot window nodes 45–74.

### Solved trajectory (phasing-arc approach)
1. nodes 0–5: ~1 mm/s burn onto a phasing arc 3.4 m below the target plane (5.85 mm/s drift, just under the cap);
2. nodes 5–35: fuel-free phasing cruise −100 m → −32 m at 5.85 mm/s (outside the zone, so unconstrained by the limit);
3. nodes 35–44: de-phasing burn lowers the offset to −1.1 m (1.9 mm/s drift) **before** th
```

`constraint_candidate_template_docking_12cmin_18m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: plan a docking (chaser ends at the target) such that, because of the docking
mechanism, the relative speed is never more than 12 cm/min = 0.002 m/s at any point while the
chaser is within 18 m of the target.

Two constraints:

C1 (the requirement) — `docking_speed_zone` (non-convex): a speed bound that applies only
inside a sphere. "Inside a sphere" is the complement of a keep-out, hence non-convex. Written
as a row_func, linearized at every SCP iteration and enforced softly (slack), at the nodes and,
by the runtime, along the coast between nodes ("any point").

C2 (scenario design) — `approach_speed_cap` (convex): a global upper bound on the relative
speed at every node (default 6 mm/s). The user's requirement bounds the speed only inside the
18 m zone; the cap is an additional approach-speed envelope chosen for this scenario. It is the
fastest the chaser may ever fly, which (a) is standard practice for an approach (the final-approach
phase of a docking is flown at a few mm/s), (b) keeps the whole approach slow and smooth, and
(c) is required for the solver: the convex warm start of the runtime is a plain min-fuel path,
which flies tens of mm/s near the target; capping it makes the warm start itself a slow phasing
approach, close to the solution. The cap is above the requested limit, so it never conflicts with
C1; the zone limit of C1 is what enforces the requirement.

Mathematics (RTN frame, target at the origin):
    r(t) = |pos(t)|,  v(t) = |vel(t)|
    C1 bound B(r):
        r <= 18 m :  v <= v_enf                    (flat inside the zone)
        r >  18 m :  v <= v_enf + slope * (r - 18) (relaxes linearly outside, below the cap)
    row_func h = v - B(r)  (feasible when h <= 0)
    C2:  v <= v_cap  at every node (convex, enforced exactly)

v_enf = 0.0019 m/s is enforced 0.1 mm/s tighter than the requested 0.002 m/s because the
non-convex enforcement is soft (slack); the validation check stays at the requested value.
The 0.1 mm/s margin is stated in case_params.json (docking_speed_enforced_mps).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # 12 cm/min requested by the user
        v_req = float(p.get("docking_speed_limit_mps", 0.002))
        # enforced slightly tighter (soft enforcement margin)
        v_enf = float(p.get("docking_speed_enforced_mps", 0.0019))
        r_zone = float(p.get("docking_speed_zone_m", 18.0))
        # outside the zone the bound relaxes at this slope (m/s per m); keeps the constraint
        # non-binding far from the target without changing anything inside the zone
        slope = float(p.get("docking_speed_outer_slope_mps_per_m", 5e-4))
        # global approach speed envelope (see module docstring)
        v_cap = float(p.get("approach_speed_cap_mps", 6e-3))

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            v = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-8)
            bound = jnp.where(r <= r_zone,
                              jnp.asarray(v_enf),
                              jnp.asarray(v_enf) + slope * (r - r_zone))
            return v - bound

        return [
            # C1: the requested 12 cm/min limit inside the 18 m zone (non-convex)
            {
                "type": "non-convex",
                "label": "docking_speed_zone",
                "trigger_condition": "always",
                "row_func": row_func,
                # the row_func is in m/s: informational between-nodes tolerance accordingly
                "tol": float(p.get("coast_check_tol_mps", 1e-5)),
            },
            # C2: global approach speed envelope (convex, enforced exactly at the nodes)
            {
                "type": "convex",
                "label": "approach_speed_cap",
                "trigger_condition": "always",
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_cap
                ],
            },
        ]

```

`validation_docking_12cmin_18m.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Requested: relative speed <= 12 cm/min = 0.002 m/s at any point while within 18 m of the
target, for a docking (final state at the target).

Checks:
  * docking_speed_in_zone_nodes   (counted):      the speed limit at the nodes inside 18 m.
  * docking_speed_in_zone_any_point (informational): the same limit at every sampled point
    (nodes plus the 49 coast samples per interval), i.e. "any point" as requested.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("docking_speed_limit_mps", 0.002))
    zone = float(p.get("docking_speed_zone_m", 18.0))
    tol = float(p.get("check_tol_mps", 1e-5))

    node_range = np.linalg.norm(ctx.pos, axis=1)
    node_speed = np.linalg.norm(ctx.vel, axis=1)

    checks = [threshold_check(
        "docking_speed_in_zone_nodes", node_speed, limit, kind="max", tol=tol,
        active=node_range <= zone, units="m/s",
        detail=f"relative speed at the nodes while within {zone:g} m of the target; "
               f"requested 12 cm/min = {limit:g} m/s")]

    # Every sampled point: node states plus the coast between nodes (the coast array from
    # propagate_ct contains the pre-burn node states and 49 post-burn samples per interval).
    coast_range = np.linalg.norm(ctx.coast_pos, axis=1)
    coast_speed = np.linalg.norm(ctx.coast_vel, axis=1)
    inside = coast_range <= zone
    if inside.any():
        i_worst = int(np.flatnonzero(inside)[np.argmax(coast_speed[inside])])
        v_worst = float(coast_speed[inside].max())
        checks.append(make_check(
            "docking_speed_in_zone_any_point", bool(v_worst <= limit + tol),
            value=v_worst, limit=limit, tol=tol, worst_index=None, units="m/s",
            informational=True,
            detail=f"informational (not counted in PASS/FAIL): worst relative speed over all "
                   f"{int(inside.sum())} sampled points (nodes + coasts) within {zone:g} m of the "
                   f"target; worst at t = {ctx.coast_t[i_worst]:.0f} s"))
    else:
        checks.append(make_check(
            "docking_speed_in_zone_any_point", True, limit=limit, tol=tol, units="m/s",
            informational=True, detail="informational: no sampled point inside the 18 m zone"))

    return checks

```

## Run 6

Request:

> Could you please plan a trajectory that docks with the target and never fires the thrusters while in eclipse? The eclipse lasts 40 minutes and is centred 45 minutes into each orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Never let the delta-v spent from 75% of the trajectory onward go beyond 35% of the delta-v of the whole trajectory, and have the chaser finish 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Could you please plan a docking in which the chaser never backs away after it comes inside 55 m of the target, so that the range decreases from each node to the next?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 9

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> We're staging a close approach in which the chaser needs to end up 50 m ahead of the target, and its thrusters may fire only during the first 9% and the final 9% of the trajectory, with a coast phase in the middle.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Keep the radial and cross-track offsets within 0.75 m of the along-track axis whenever the chaser is within 20 m of the target, and bring the chaser in to dock with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 12

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Plan a trajectory ending with the chaser docked to the target, where there are at least 65 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The chaser is on a close-proximity pass of the target and has a tight early fuel allowance, so plan a fly-by that uses at most 1.4 mm/s of total delta-v across the first half of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Thrusters must never fire outside ground contact, and contact happens once per orbit for no more than 12 minutes, centred 15 minutes after each orbit starts. The trajectory has to end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the trajectory shall be no less than 72% of the total delta-v; the trajectory terminates in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 19

Request:

> Because the thruster has to cool down after every burn, it can't fire again for about 65 minutes afterward, so plan the approach around that and finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
