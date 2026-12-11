# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 1.87 mm/s

Agent's final message:

```


## Result: **FAIL** — the 76%-early delta-v share could not be achieved; the 50 m-ahead terminal condition is met exactly.

**Marked final run** (per `final_run.json`): `OCP Gen Results/rpod-constraint-integration/scenarios/early_dv_share/runs/early_dv_share__params-6715a5185a/4` — `solve: max_w (48 iter)`, `validation: FAIL`.
- `[FAIL] min_early_dv_share`: share **0.4142** vs required 0.76 (2.237 of 5.401 mm/s spent at/before step 29)
- `[ok] ends_50m_ahead`: final RTN = (−7.7e−10, 50.0000, 5.0e−11) m — exactly 50 m ahead
- `[ok] scenario_keep_out` / between-nodes keep-out: 5.51 m worst (limit 5 m, informational)

## Assumptions & decisions
- **Label**: `early_dv_share` (create-new mode).
- **"Ahead" = +T**: terminal ROE `[0, +50, 0, 0, 0, 0]` → RTN (0, +50, 0); enforced exactly by the runtime terminal constraint (initial state left at the default `[0, −100, 0, 0, 0, 0]`).
- **"Before the 40% point" = closed window**: nodes 0–29 (node 29 at 39.2% of the 5-orbit horizon; `floor(0.4·74) = 29`); late = nodes 30–74.
- Requirement ⇔ `E ≥ 0.76(E+L)` ⇔ `L ≤ cE`, `c = 6/19`; thresholds/windows read from `case_params.json` via `p`; the runtime-managed scenario-wide 5 m keep-out was left untouched.
- Check tolerance: 0.001 **in share units** (0.1 pt), set up front.

## Constraint encoding (final)
The share is a whole-trajectory ratio and the materializer's linearized constraint is element-wise over `(n_time, 9)`, so **row *r* can only see node *r*'s variables** — a single global row with a full-span Jacobian is structurally impossible (verified offline: FD mismatch). The balance is therefore split across one row per late node:

```
v(z) = (L − cE)/L          h_t = d_t · v ≤ 0  for late t   (0 when L = 0)
```
`Σ_t h_t = L − cE` exactly; `{h_t ≤ 0 ∀ late t} ⇔ share ≥ 76%` (verified on 2000 random trajectories); Jacobian = local subgradient `v·a_t/‖a_t‖` (+T at zero-burn late nodes), no floor. Two earlier encodings (balanced per-node caps; self-normalized `d_t(1−cE/L)` with self-corrected Jacobian) were tried and abandoned: the latter's self-derivative term drives an asymptote below the target.

## Evidence (3 formulation runs + diagnose)
| run | encoding | saved share | solver outcome |
|---|---|---|---|
| 1 | per-late-node caps `d_t − (c/45)E` | 12.5% | max_w (44), slack-pen cap |
| 2 | self-normalized + self-corrected jac | 27.0% | max_w (44); **best accepted reference ≈ 74.3%** |
| 4 (final) | `h_t = d_t(L−cE)/L` | 41.4% | penalty cap (pen_w 1.28e6 > 1e6) |

The QP satisfies every node-local cut exactly (`Snc ≈ 1e−13`) yet keeps the aggregate violated: it fragments the late delta-v into many small burns (final trajectory: ~23 late impulses of 0.004–0.66 mm/s, mostly T̂, totalling 3.16 mm/s vs the allowed `cE ≈ 0.71` mm/s) and re-spreads after each re-anchoring. Moves large enough to actually shift Δv early (χ ≈ 0.1–0.2) are repeatedly **rejected** by the SCP merit test, so the slack penalty escalates until the weight cap terminates the run.

`--diagnos
```

`constraint_candidate_template_early_dv_share.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: at least 76% of the total delta-v is spent before the 40% point of the
trajectory, and the trajectory ends 50 m ahead of the target.

- The end state (50 m ahead, +T) is the terminal state in case_params.json
  (default_final_state_roe), enforced exactly by the runtime.
- The delta-v share is a whole-trajectory (global) ratio. With
      d_t = ||a_t||,   E = sum_{t <= last_early} d_t,   L = sum_{t > last_early} d_t,
  "at least share of the total delta-v by the 40% point" is
      E >= share * (E + L)   <=>   L - c * E <= 0,   c = (1 - share) / share.

Encoding (non-convex, per-late-node rows): the SCP linearizes one row per node, and a
row may only see its own node's variables, so the global balance L - c*E is split into
per-late-node rows
      h_t(z) = d_t * (L - c*E) / L        (t late;  0 when L <= EPS),
which is exactly the aggregate excess apportioned to each late node by its share of the
late delta-v:  sum_t h_t = L - c*E.  A set of references is feasible for the requested
share iff the rows are all <= 0 with at least one active late node (h_t = 0 for every
late t, some d_t > 0  =>  L = c*E, i.e. exactly the requested share). The SCP's cuts are
the first-order models of these rows at the current reference, plus a slack per row;
see README.md for the full math.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        share = float(p.get("min_early_dv_share", 0.76))
        frac = float(p.get("early_window_frac", 0.40))

        n = self.n_time
        # Closed "before the 40% point" window: nodes at or before frac of the horizon,
        # including a node exactly on the boundary ('until' = last node at or before).
        last_early = int(np.floor(frac * (n - 1) + 1e-9))
        early_mask = np.zeros(n, dtype=bool)
        early_mask[:last_early + 1] = True
        late_idx = np.where(~early_mask)[0]
        # E >= share*(E + L)   <=>   L - c*E <= 0
        c = (1.0 - share) / share

        nx, nu = self.nx, self.nu
        EPS = 1e-9  # m/s: below this a burn is treated as zero for the subgradient
        # Subgradient of ||.|| at a zero burn: any unit vector is valid; +T (the
        # transfer/drift direction) charges new late along-track burns in the cut and
        # credits new early drift burns.
        t_hat = np.zeros(nu, dtype=float)
        t_hat[1] = 1.0

        def _dv(Z):
            """Impulsive delta-v magnitude at every node, d_t = ||a_t|| [m/s]."""
            Z = np.asarray(Z, dtype=float)
            return np.linalg.norm(Z[:, nx:nx + nu], axis=1)

        def _v(d):
            """Aggregate violation fraction v = (L - c*E)/L (0 when L <= EPS).

            h_t = d_t * v apportion the aggregate excess L - c*E over the late nodes.
            """
            E = float(d[early_mask].sum())
            L = float(d[late_idx].sum())
            if L <= EPS:
                return 0.0
            return (L - c * E) / L

        def func(Z):
            """h_t = d_t * (L - c*E)/L on each late row; sum of rows = L - c*E.

            All late rows <= 0 with an active late node  <=>  L - c*E <= 0  <=>
            E >= share*(E + L): exactly the requested delta-v share.
            """
            d = _dv(Z)
            v = _v(d)
            out = np.full(n, -1.0, dtype=np.float32)
            out[late_idx] = d[late_idx] * v
            return out

        def jac(Z):
            """Local subgradient of h_t w.r.t. node t's action: v * u_t (late nodes).

            u_t = a_t/||a_t||, or +T when a_t = 0 (any unit vector is a valid
            subgradient of the norm at 0). The row sum therefore equals the cut's
            linearized aggregate excess. (The rows' weak coupling through v's own
            dependence on the other nodes is O(||delta z||^2) per step and is carried
            by the SCP's successive linearizations.) All other rows are zero.
            """
            a = Z[:, nx:nx + nu]
            d = _dv(Z)
            v = _v(d)
            u = np.repeat(t_hat[None, :], n, axis=0)
            sel = d > EPS
            u[sel] = a[sel] / d[sel, None]
            g = np.zeros((n, nx + nu), dtype=np.float32)
            g[late_idx, nx:nx + nu] = v * u[late_idx]
            return g

        return [
            {
                "type": "non-convex",
                "label": "min_early_dv_share",
                "trigger_condition": {"type": "indices", "indices": [int(t) for t in late_idx]},
                "func": func,
                "jac": jac,
                # Burns are impulsive at nodes; the delta-v share is a node quantity, so
                # no between-nodes (coast) enforcement applies to this constraint.
                "coast": False,
            }
        ]

```

`validation_early_dv_share.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Requested:
1. At least 76% of the total delta-v is spent before the 40% point of the trajectory.
2. The trajectory ends 50 m ahead of the target (+T is ahead, orbital convention).

The early window is closed at the 40% boundary (same nodes as the constraint):
nodes 0..last_early with t <= 0.40 * T_f.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time

    share_req = float(p.get("min_early_dv_share", 0.76))
    frac = float(p.get("early_window_frac", 0.40))
    tol_share = 1e-3  # share units (0.1 percentage point), chosen up front: solver-noise level for a ratio
    min_T = 1e-6  # m/s: a degenerate zero delta-v trajectory does not satisfy a share requirement

    d = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)  # delta-v per node [m/s]
    last_early = int(np.floor(frac * (n - 1) + 1e-9))  # closed window, same as the constraint
    early = d[:last_early + 1]
    late = d[last_early + 1:]
    E = float(early.sum())
    L = float(late.sum())
    T = float(d.sum())
    share = E / T if T > 0 else float("nan")
    checks.append(make_check(
        "min_early_dv_share", T >= min_T and share >= share_req - tol_share,
        value=share, limit=share_req, tol=tol_share, units="share", worst_index=last_early,
        detail=(f"{E:.6g} m/s of {T:.6g} m/s total spent at or before step {last_early} "
                f"(t <= {frac:.0%} of the horizon, closed window, node at "
                f"{ctx.tvec_sec[last_early] / ctx.tvec_sec[-1]:.3f} of the horizon): share "
                f"{share:.4f} vs required {share_req:.2f}; tolerance {tol_share:g} in share "
                f"(delta-v balance E - {share_req:g}*T = {E - share_req * T:+.3g} m/s)"),
    ))

    # Ends 50 m ahead of the target: +T is ahead (orbital convention).
    ahead = float(p.get("final_ahead_m", 50.0))
    tol_pos = 1e-3  # m, chosen up front: solver noise for the hard terminal equality
    Rf = float(ctx.pos[-1, 0])
    Tf = float(ctx.pos[-1, 1])
    Nf = float(ctx.pos[-1, 2])
    pos_ok = abs(Tf - ahead) <= tol_pos and abs(Rf) <= tol_pos and abs(Nf) <= tol_pos
    checks.append(make_check(
        "ends_50m_ahead", pos_ok,
        value=Tf, limit=ahead, tol=tol_pos, units="m", worst_index=n - 1,
        detail=(f"final RTN position (R={Rf:.4f}, T={Tf:.4f}, N={Nf:.4f}) m; required "
                f"T = +{ahead:g} m (ahead of the target), R = N = 0; tolerance {tol_pos:g} m"),
    ))

    # Informational: the enforced aggregate balance L - c*E (the sum of the constraint rows;
    # <= 0 is exactly the requested share). Mirrors the counted criterion. Not counted in PASS/FAIL.
    c = (1.0 - share_req) / share_req
    balance = L - c * E
    checks.append(make_check(
        "late_minus_c_early", (T < min_T) or (share >= share_req - tol_share),
        value=balance, limit=0.0, tol=tol_share, units="m/s", worst_index=n - 1,
        detail=(f"informational, not counted in PASS/FAIL: enforced constraint balance "
                f"L - c*E with c = (1 - {share_req:g})/{share_req:g} = {c:.6g}: "
                f"{balance:.6g} m/s (<= 0 is exactly the requested share)"),
        informational=True,
    ))

    return checks

```

## Run 2

Request:

> We're setting up a servicing rendezvous with a satellite in orbit. Have the chaser come in along the along-track axis within a corridor 3 m wide in the radial and cross-track directions, end up 10 m behind the target, and keep relative speed below 6 mm/s for the last third of the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T04 (planar bounds): missed by 3.02 m

Agent's final message:

```


Done. The scenario passed on the first run. Final report:

## Result: **PASS** — `along_track_corridor_approach`

**Solve status:** optimal (12 SCP iterations) · **Validation:** PASS, all checks green
**Final run (marked):** `OCP Gen Results/rpod-constraint-integration/scenarios/along_track_corridor_approach/runs/along_track_corridor_approach__params-c2dadfe12e/1`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/along_track_corridor_approach-runs-along_track_corridor_approach__params-c2dadfe12e-1/dashboard.html`

### Constraint math (RTN, `rtn = psi[t]@s[t] = [R, T, N, Ṙ, Ṫ, Ṅ]`)
Axis mapping: along-track → T, "behind" → −T, radial → R, cross-track → N.

1. **`along_track_corridor`** (convex slabs, last third, nodes 50–74): `|R(t)| ≤ 1.5 − 0.005 m` and `|N(t)| ≤ 1.5 − 0.005 m` — a 3 m × 3 m corridor centred on the along-track axis, enforced 5 mm inside the limit.
2. **`max_relative_speed_last_third`** (convex ball, last third, nodes 50–74): `‖[Ṙ, Ṫ, Ṅ](t)‖ ≤ 0.006 × 0.99 m/s = 5.94 mm/s` — enforced 1% inside the requested 6 mm/s.
3. Terminal state (intent-implied): `[0, −10, 0, 0, 0, 0]` = exactly 10 m behind (−T), zero relative velocity. Initial state: default `[0, −100, 0, 0, 0, 0]`. Scenario-wide keep-out left at defaults (5 m until 80%).

### Checks (as printed by the runner)
- `[ok] corridor_radial`: worst **1.4942 m** (limit 1.5, tol 0.001) at step 52
- `[ok] corridor_crosstrack`: worst **0.0078 m** (limit 1.5, tol 0.001) at step 50
- `[ok] relative_speed_last_third`: worst **2.754 mm/s** (limit 6, tol 0.0001 m/s) at step 52
- `[ok] scenario_keep_out`: worst 17.63 m (limit 5 m) up to step 59
- `[ok] scenario_keep_out_between_nodes`: informational, satisfied (worst −12.63)

### Trajectory verified from `trajectory.npz`
Starts 100 m behind, ends exactly at T = −10.000 m with R = N = 0 and 0 mm/s. Over the last third the chaser stays behind the target throughout (T from −24.9 to −10 m), uses the full corridor width in R (1.49 m) and almost none in N (8 mm), with max relative speed 2.75 mm/s. 20 impulsive burns, total Δv 3.1 mm/s — a genuine slow along-track approach, not a degenerate solution.

### Assumptions made (no user available)
1. **Corridor reading:** "a corridor 3 m wide in the radial and cross-track directions" = full width 3 m in each direction, centred on the along-track axis → half-width 1.5 m (offset-from-axis reading), not "within 3 m of the axis."
2. **Corridor window:** the prompt gives an explicit window only for the speed limit ("last third"). I applied the corridor to the same last third of the trajectory, since "come in" describes the final approach. Closed window from the first node at/after 2/3 of the horizon (step 50 of 75, t = 18 596 s of 27 523 s).
3. **Final state:** "end up 10 m behind" → terminal ROE `[0, −10, 0, 0, 0, 0]` (10 m standoff behind, zero relative velocity), instead of the default 100 m pass-by.
4. **Safety margins (fixed before seeing results):** 5 mm inside the co
```

`constraint_candidate_template_along_track_corridor_approach.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser comes in along the along-track (T) axis within a corridor
3 m wide in the radial (R) and cross-track (N) directions, ends 10 m behind the
target (-T), and keeps relative speed below 6 mm/s for the last third of the
trajectory.

RTN axis mapping (orbital convention, see README.md):
    along-track / behind / ahead -> T   (behind = -T)
    radial / above / below       -> R
    cross-track / out-of-plane   -> N
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time

        # Closed window: the first node at or after the given fraction of the horizon
        # (tvec_sec[i] = i/(n-1) * horizon, so the fraction maps to frac*(n-1) nodes).
        def start_idx(frac):
            return int(np.ceil(float(frac) * (n - 1)))

        corr_start = start_idx(p.get("corridor_window_start_frac", 2.0 / 3.0))
        spd_start = start_idx(p.get("speed_window_start_frac", 2.0 / 3.0))

        # Corridor 3 m wide -> half-width 1.5 m, enforced a few mm inside the limit.
        margin = float(p.get("corridor_safety_margin_m", 0.005))
        half_r = float(p.get("corridor_width_radial_m", 3.0)) / 2.0 - margin
        half_n = float(p.get("corridor_width_crosstrack_m", 3.0)) / 2.0 - margin

        # Speed cap 6 mm/s, enforced 1% inside the limit.
        v_max = float(p.get("max_speed_mps", 0.006)) * (
            1.0 - float(p.get("max_speed_safety_margin_frac", 0.01))
        )

        return [
            # Corridor centred on the along-track axis during the final approach:
            # |R| <= 1.5 m and |N| <= 1.5 m (slabs, convex).
            {
                "type": "convex",
                "label": "along_track_corridor",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": corr_start,
                    "end": n - 1,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.abs((self.psi[t] @ self.s[t])[0]) <= half_r,
                    cp.abs((self.psi[t] @ self.s[t])[2]) <= half_n,
                ],
            },
            # Relative speed (norm of the RTN velocity vector) below 6 mm/s,
            # last third of the trajectory (ball, convex).
            {
                "type": "convex",
                "label": "max_relative_speed_last_third",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": spd_start,
                    "end": n - 1,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_max,
                ],
            },
        ]

```

`validation_along_track_corridor_approach.py`:

```python
"""Validation for along_track_corridor_approach: one check per requested constraint.

Checks the same quantities, on the same (closed) windows, as the constraints:
  - |R| and |N| stay within the corridor half-width during the last third,
  - relative speed (RTN velocity norm) stays below 6 mm/s during the last third.
Tolerances were chosen before seeing results: 1 mm in metres, 0.1 mm/s in m/s
(both ~1e-3 of the quantity's unit, i.e. solver noise scale).
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time

    def start_idx(frac):
        return int(np.ceil(float(frac) * (n - 1)))

    corr_start = start_idx(p.get("corridor_window_start_frac", 2.0 / 3.0))
    spd_start = start_idx(p.get("speed_window_start_frac", 2.0 / 3.0))

    half_r = float(p.get("corridor_width_radial_m", 3.0)) / 2.0
    half_n = float(p.get("corridor_width_crosstrack_m", 3.0)) / 2.0
    v_max = float(p.get("max_speed_mps", 0.006))

    corr_window = np.arange(corr_start, n)
    spd_window = np.arange(spd_start, n)

    checks = [
        threshold_check("corridor_radial", np.abs(ctx.pos[:, 0]), half_r,
                        kind="max", tol=1e-3, active=corr_window, units="m"),
        threshold_check("corridor_crosstrack", np.abs(ctx.pos[:, 2]), half_n,
                        kind="max", tol=1e-3, active=corr_window, units="m"),
        threshold_check("relative_speed_last_third", np.linalg.norm(ctx.vel, axis=1), v_max,
                        kind="max", tol=1e-4, active=spd_window, units="m/s"),
    ]
    return checks

```

## Run 3

Request:

> Because of thruster wear and limited propellant margin, I need a scenario in which the chaser still ends up docked with the target, with delta-v held to no more than 1.5 mm/s during any single orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is verified. The run is marked final, `final_run.json` points to the quoted folder, all figures rendered, and the report has no errors.

## Summary

**Task:** dock with the target while holding delta-v to ≤ 1.5 mm/s during any single orbit.

**Mode:** `create-new` from templates — the repository contains no pre-existing scenarios (`OCP Gen Results/` did not exist), so there was no source to clone or edit. Label: `dock_per_orbit_dv_budget`.

### Constraint math
Reading: "no more than 1.5 mm/s during any single orbit" = a **per-orbit propellant budget**. With target period `P = tvec[-1]/5`, node `i` belongs to orbit `⌊t_i/P⌋` (horizon end clamped into orbit 5). On the default 75-node grid there are 14.8 nodes/orbit, so no node lies exactly on an interior boundary — grouping is unambiguous (orbit 1 = nodes 0–14, …, orbit 5 = 60–74). For each orbit *k* with node set *O_k*:

```
sum_{t in O_k} ‖a[t]‖ ≤ 0.0015 m/s
```

Each row is the sublevel set of a convex function (sum of Euclidean norms over a fixed node set) → implemented as a **convex** constraint, enforced exactly (one constraint per orbit, attached to that orbit's last node; validated and plotted over the identical node sets). The requested limit is enforced exactly — the skill's safety-margin rule applies to soft/non-convex rows, and hard convex constraints carry no slack.

### Assumptions / decisions (stated, per batch-mode instruction)
- **End state** `default_final_state_roe = [0,0,0,0,0,0]` — the intent "still ends up docked" is a docking, so the final state is the all-zero (docked) state, not the default pass-by. **Start state** kept at the strict default `[0,-100,0,0,0,0]`.
- **Tolerance** 1 µm/s on each check, chosen before seeing results (hard convex constraint; the solver satisfies it to ~1e-9 m/s).
- **Scenario-wide keep-out left at defaults** (5 m until 80%); it is not used to implement the requested constraint.
- **No constraints beyond the request** were added (no cone, no standoff, no smoothing).
- Parameters: `max_dv_per_orbit_mps = 0.0015`, `horizon_orbits = 5` (only used to define orbit boundaries).

### Result — the solver found the expected phasing solution
1.20 mm/s mostly-retrograde burn at t=0 (slightly lower, faster orbit → drifts ~20 m ahead per orbit), a 9 µm/s trim in orbit 4, then small approach burns and a 1.08 mm/s final prograde burn at node 73; the chaser is at rest exactly at the target at node 74. Total Δv = 2.58 mm/s.

**Final run** (marked via `--final`; `final_run.json` verified to match): `OCP Gen Results/rpod-constraint-integration/scenarios/dock_per_orbit_dv_budget/runs/dock_per_orbit_dv_budget__params-9988b723e0/1`

- Solve: **optimal** (2 SCP iterations) · Validation: **PASS**

| Check | Result | Detail |
|---|---|---|
| orbit_1_dv_budget | ok | 1.2949 mm/s ≤ 1.5 (largest single impulse 1.1951 mm/s, node 0) |
| orbit_2_dv_budget | ok | 0.0000 mm/s |
| orbit_3_dv_budget | ok | 0.0000 mm/s |
| orbit_4_dv_budget | ok | 0.0089 mm/s |
| orbit_5
```

`constraint_candidate_template_dock_per_orbit_dv_budget.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser docks with the target (terminal state at the target, set via
case_params.json), while the total impulsive delta-v applied during any single target
orbit stays at or below `max_dv_per_orbit_mps` (1.5 mm/s by default).

"During any single orbit" is read as a per-orbit propellant budget: for each of the
`horizon_orbits` target periods [k*P, (k+1)*P] of the horizon, the sum of the impulse
magnitudes ||a[t]|| over the nodes falling in that orbit must not exceed the budget.

Each per-orbit budget is the sublevel set of a convex function (a sum of Euclidean norms
of the node actions over a fixed node set), so it is written as a convex constraint and
enforced exactly by the solver (no slack, no margin). One convex constraint is emitted
per orbit; it is attached to the orbit's last node, where it bounds the whole orbit.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def orbit_of_node(tvec_sec, n_orbits):
    """Group the horizon's nodes by target orbit.

    Node i lies in orbit floor(t_i / P) (0-based), where P = tvec[-1] / n_orbits is one
    target period; the horizon end (t = n_orbits*P) is clamped into the last orbit.
    On the default 75-node grid no node falls exactly on an interior orbit boundary
    (14.8 nodes per orbit), so the grouping is unambiguous. Returns {orbit: [node, ...]}.
    """
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    orbits = {}
    for i, t in enumerate(tvec):
        k = min(int(np.floor(t / period + 1e-9)), n_orbits - 1)
        orbits.setdefault(k, []).append(i)
    return dict(sorted(orbits.items()))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = float(p.get("max_dv_per_orbit_mps", 1.5e-3))
        n_orbits = int(p.get("horizon_orbits", 5))

        candidates = []
        for k, nodes in orbit_of_node(self.tvec_sec, n_orbits).items():
            nodes = list(nodes)
            candidates.append({
                "type": "convex",
                "label": f"orbit_{k + 1}_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [nodes[-1]]},
                "constraint": lambda t, nodes=nodes: [
                    sum(cp.norm(self.a[i]) for i in nodes) <= budget
                ],
            })
        return candidates

```

`validation_dock_per_orbit_dv_budget.py`:

```python
"""Validation for this scenario: one check per per-orbit delta-v budget.

The check quantity is exactly the constrained quantity: for each target orbit, the sum of
the impulse magnitudes ||a[t]|| (m/s) over the nodes falling in that orbit, judged at the
nodes over the same node sets the constraint bounds. The constraint is convex (hard), so
the solver satisfies it to far below the tolerance; the tolerance below is a solver-noise
guard chosen before seeing results, not a way to pass a shortfall.
"""
import numpy as np

from validation_tools import make_check

TOL_MPS = 1e-6  # m/s tolerance on the per-orbit budget (hard convex constraint)


def orbit_of_node(tvec_sec, n_orbits):
    """Same orbit/node grouping as the constraint (floor(t/P), horizon end in last orbit)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    orbits = {}
    for i, t in enumerate(tvec):
        k = min(int(np.floor(t / period + 1e-9)), n_orbits - 1)
        orbits.setdefault(k, []).append(i)
    return dict(sorted(orbits.items()))


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("max_dv_per_orbit_mps", 1.5e-3))
    n_orbits = int(p.get("horizon_orbits", 5))

    dv = np.linalg.norm(ctx.a, axis=1)  # impulse magnitude at each node [m/s]
    checks = []
    for k, nodes in orbit_of_node(ctx.tvec_sec, n_orbits).items():
        nodes = np.asarray(nodes)
        total = float(dv[nodes].sum())
        worst_node = int(nodes[np.argmax(dv[nodes])])
        checks.append(make_check(
            name=f"orbit_{k + 1}_dv_budget",
            passed=total <= limit + TOL_MPS,
            value=total,
            limit=limit,
            tol=TOL_MPS,
            worst_index=worst_node,
            units="m/s",
            detail=(f"orbit {k + 1} of {n_orbits} (nodes {nodes[0]}..{nodes[-1]}): "
                    f"sum of impulse magnitudes = {total * 1e3:.4f} mm/s; largest single "
                    f"impulse in the orbit = {dv[worst_node] * 1e3:.4f} mm/s at node {worst_node}"),
        ))
    return checks

```

## Run 4

Request:

> Keeping the chaser inside a 20 degree cone around the cross-track direction above the orbital plane for the last 20% of the trajectory, with that approach beginning at least 40 m above the orbital plane and closing in gradually so contact only happens at the very end, bring the chaser spacecraft to dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is verified. The run is complete and marked final.

## Summary

**Task:** dock the chaser, keeping it inside a 20° cone around the cross-track direction *above* the orbital plane for the last 20% of the trajectory, with the approach starting ≥ 40 m above the plane and contact only at the very end.

**Mode / files:** `create-new` (repo had no scenarios). Scenario **`nbar_cone_dock`** written from the templates under `OCP Gen Results/rpod-constraint-integration/scenarios/nbar_cone_dock/` (SCP file, validation, plotting, plot config, `case_params.json`, `README.md`).

### Constraint math (RTN, target at origin; n_time = 75 nodes over 5 orbits)
Axis mapping (orbital convention): "cross-track / out of the orbital plane" → **N**; "above the orbital plane" → the **+N** side, so the cone axis is **+N**. Window = last 20%: t ≥ 0.8·t_f; 0.8·74 = 59.2 → **nodes 60..74 inclusive** (closed window, boundary node included).

1. **`nbar_approach_cone`** (convex, nodes 60..74): `√(R²+T²) ≤ tan(20°)·N` — 20° cone around +N, apex at the target; also forces N ≥ 0 (the "above" side).
2. **`approach_start_standoff`** (convex, node 60): `N ≥ 40 m` — the approach starts at least 40 m above the plane (the prompt's own distance; the API's standoff-at-window-start pattern).
3. **`no_early_contact`** (convex, nodes 60..72): `N ≥ 1 cm` — encodes "contact only at the very end": inside the cone, range ≥ N, so the chaser stays ≥ 1 cm from the target until the final approach (window ends at n_time−3 because with impulsive burns the last two nodes are the arrival itself). Added after the first run exposed the loophole (below).

### Decisions / assumptions (unattended run)
- **Docking end state**: `default_final_state_roe = [0,0,0,0,0,0]` (the default `[0,100,0,0,0,0]` is a pass-by, incompatible with docking). Start kept at the strict default `[0,-100,0,0,0,0]`.
- **"Gradually"**: qualitative — covered by the explicit numeric limits (cone width + 40 m start); no node-to-node coupling constraint invented, per the skill's learned rules.
- **Contact margin = 1 cm**, chosen once, to exactly match the runtime's own "docked/contact" definition used by the automatic check.
- Check tolerance **1 mm**, fixed before seeing results.

### Run history (kept)
1. `runs/nbar_cone_dock__params-e489ff361a/1` — solve optimal, **FAIL**: cone and 40 m standoff passed, but the solver dove to the target at node 64 and waited inside the cone (`docks_at_end_not_early` failed, 9 early-docked nodes) — exactly the cheap solution the API warns about.
2. `runs/nbar_cone_dock__params-886f55711e/1` — **final** (per `final_run.json`): solve **optimal** (15 iter), validation **PASS**.

### Trajectory (from `trajectory.npz`)
Chaser phases from 100 m behind (−T) into the +N side, reaches the cone entry at node 60 at **N = 40.0 m** (range 40.08 m, off-axis 2.5 m ≪ 14.6 m cone allowance), closes along the cone axis 40 → 37.5 → 28.3 → 14.1 m (nodes 60–63), arrives in the terminal zone at node 64 (range 1.0
```

`constraint_candidate_template_nbar_cone_dock.py`:

```python
"""Scenario SCP file: constraints for the cross-track (+N) approach-cone docking scenario.

Requirement: dock the chaser with the target while keeping the chaser inside a 20-degree cone
around the cross-track direction above the orbital plane for the last 20% of the trajectory;
the approach begins at least 40 m above the orbital plane and contact happens only at the
very end.

Axis mapping (orbital convention, see README):
    "cross-track" / "out of the orbital plane" -> N (orbit normal)
    "above the orbital plane"                  -> the +N side of the plane (cone axis = +N)
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle = np.deg2rad(float(p.get("cone_half_angle_deg", 20.0)))
        tan_half = float(np.tan(half_angle))
        standoff = float(p.get("start_standoff_m", 40.0))
        contact = float(p.get("contact_radius_m", 0.01))
        frac = float(p.get("approach_window_frac", 0.8))
        # Approach window = last (1 - frac) of the trajectory: nodes with t >= frac * t_f.
        # Boundary node handling (closed window): first node at or after the fraction.
        start = int(np.ceil(frac * (self.n_time - 1) - 1e-9))
        end = self.n_time - 1

        return [
            # 20-degree cone around the +N axis with its apex at the target, on the
            # "above the orbital plane" side:
            #     sqrt(R^2 + T^2) <= tan(20 deg) * N
            # This is a second-order cone (convex). It also enforces N >= 0 implicitly:
            # for N < 0 the right-hand side is negative and the non-negative norm can
            # never be <= a negative number. The target (cone apex) satisfies the cone,
            # so the final docking state is compatible with it.
            {
                "type": "convex",
                "label": "nbar_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end,
                                      "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[0:2])
                    <= tan_half * (self.psi[t] @ self.s[t])[2],
                ],
            },
            # The approach begins at least 40 m above the orbital plane:
            #     N >= 40 m  at the first node of the window (node `start`).
            # This makes the cone phase an actual approach: a chaser that docked earlier
            # could not be 40 m above the plane at the window's first node.
            {
                "type": "convex",
                "label": "approach_start_standoff",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[2] >= standoff,
                ],
            },
            # Contact only at the very end: the chaser must not reach the target (the
            # runtime counts "docked"/contact as closer than 1 cm) before the final
            # approach. Burns are impulsive, so a docking trajectory is already at the
            # target at step n_time - 2; a "not yet at the target" requirement can
            # therefore only be required through step n_time - 3. Here (convex, exact):
            #     N >= contact_radius_m  on nodes start..n_time-3
            # Inside the cone, range = sqrt(R^2+T^2+N^2) >= N, so N >= 1 cm implies the
            # chaser is at least 1 cm from the target (no contact) on those nodes. Nodes
            # 0..start-1 are already kept >= 5 m away by the scenario-wide keep-out.
            # This closes the "dock early inside the cone and wait" loophole: a chaser
            # parked at the target after the window start cannot satisfy it.
            {
                "type": "convex",
                "label": "no_early_contact",
                "trigger_condition": {"type": "time_window_idx", "start": start,
                                      "end": self.n_time - 3, "end_inclusive": True},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[2] >= contact,
                ],
            },
        ]

```

`validation_nbar_cone_dock.py`:

```python
"""Validation for the nbar_cone_dock scenario: one check per requested constraint.

Quantities (RTN, target at the origin):
    R = radial (away from Earth), T = along-track, N = orbit normal ("cross-track").
"Above the orbital plane" = +N.

Checks (tolerance 1 mm, chosen up front at solver-noise level for metre quantities):
    approach_cone_20deg          : max over the window of (sqrt(R^2+T^2) - tan(20 deg) * N) <= 0
    approach_start_standoff_40m  : N at the first window node >= 40 m
    no_early_contact_1cm         : N (hence range, inside the cone) >= 1 cm on the nodes
                                   from the window start to n_time - 3 (final approach =
                                   the last two nodes; nodes before the window are kept
                                   >= 5 m by the scenario keep-out)
Automatic runtime checks also apply: scenario_keep_out, docks_at_end_not_early.
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_M = 1e-3  # 1 mm, solver-noise level for metres; fixed before seeing results


def _window(p, n_time):
    """First node at or after the window fraction, inclusive of the final node."""
    frac = float(p.get("approach_window_frac", 0.8))
    start = int(np.ceil(frac * (n_time - 1) - 1e-9))
    return start, n_time - 1


def run_all_validations(ctx):
    p = ctx.params
    pos = ctx.pos  # (n_time, 3) RTN position [m] = [R, T, N]
    n = ctx.n_time
    start, end = _window(p, n)
    window = np.arange(start, end + 1)
    tan_half = float(np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 20.0)))))
    standoff = float(p.get("start_standoff_m", 40.0))
    checks = []

    # 1) Cone: off-axis (R, T) distance <= tan(20 deg) * N at every node of the window.
    #    (If the chaser were on the -N side, N < 0 makes the margin positive, so the
    #    check also catches the wrong side of the orbital plane.)
    off_axis = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2)
    margin = off_axis - tan_half * pos[:, 2]
    checks.append(threshold_check(
        "approach_cone_20deg", margin, 0.0, kind="max", tol=TOL_M, active=window, units="m",
        detail=(f"worst off-axis distance minus tan(20 deg)*N at nodes {start}..{end}; "
                "<= 0 means inside the 20 deg cone around +N (above the orbital plane)")))

    # 2) Standoff: at least 40 m above the orbital plane where the approach begins.
    n_start = float(pos[start, 2])
    checks.append(make_check(
        "approach_start_standoff_40m", n_start >= standoff - TOL_M, value=n_start,
        limit=standoff, tol=TOL_M, worst_index=start, units="m",
        detail=(f"N (cross-track, above the plane) at node {start}, the first node of the "
                f"last {100 * (1 - float(p.get('approach_window_frac', 0.8))):.0f}% window, "
                f"must be >= {standoff:g} m")))

    # 3) Contact only at the very end: N >= 1 cm (hence range >= 1 cm inside the cone)
    #    from the window start through node n_time - 3; the last two nodes are the
    #    arrival itself. Nodes before the window are kept >= 5 m away by the
    #    scenario-wide keep-out (separate counted check).
    contact = float(p.get("contact_radius_m", 0.01))
    hold_end = n - 3
    hold_window = np.arange(start, hold_end + 1)
    checks.append(threshold_check(
        "no_early_contact_1cm", pos[:, 2], contact, kind="min", tol=TOL_M,
        active=hold_window, units="m",
        detail=(f"N (hence range, inside the cone) at nodes {start}..{hold_end} must stay "
                f">= {contact * 100:g} cm until the final approach (last two nodes)")))

    return checks

```

## Run 5

Request:

> Plan a trajectory in which the chaser spacecraft passes the target, with relative speed below 6 millimetres per second during the middle third of the trajectory, total delta-v of no more than 0.7 millimetres per second in the first half, and no thruster firing during the last quarter.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done — the scenario passed on its first solve, and the marked final run is verified. Full report:

# RPOD "budgeted pass" — final report

## What was built
- **Mode:** `create-new` (no source scenario existed in the repo; no label was given, so I chose a new unique one)
- **Label:** `budgeted_pass`
- **Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/budgeted_pass/` — `constraint_candidate_template_budgeted_pass.py`, `validation_budgeted_pass.py`, `plotting_budgeted_pass.py`, `plot_config_budgeted_pass.py`, `case_params.json`, `README.md`

## Assumptions and interpretation decisions
1. **"Passes the target"** = the pass-by carried by the scenario's default states: start 100 m *behind* (`initial_state_roe = [0, −100, 0, 0, 0, 0]`, along-track λ, ROE order `[δa, λ, Δe_x, Δe_y, Δi, ΔΩ sin i]` — kept at the strict default), end 100 m *ahead* (`default_final_state_roe = [0, 100, 0, 0, 0, 0]`, a stationary co-orbiting offset). Axis mapping per convention: behind = −T, ahead = +T. A check (`chaser_passes_target`) verifies T(0) < 0 < T(end) **and** an actual T = 0 crossing between consecutive nodes (found between nodes 51 and 52).
2. **Windows** (n_time = 75, node j at t = j/74·T, closed windows — a node exactly on a boundary belongs to the restricted phase):
   - middle third [1/3, 2/3] → **nodes 25..49**
   - first half [0, 1/2] → **nodes 0..37** (node 37 sits exactly on the 1/2 boundary → included)
   - last quarter [3/4, 1] → **nodes 56..74** (node 55 at 74.3% is the last node allowed to fire)
3. **"Below 6 mm/s"** implemented as the solver-convenient non-strict bound **≤ 6 mm/s** (the constraint is convex and enforced hard, so no extra margin is needed).
4. **"Total delta-v … first half"** = sum of per-node impulse magnitudes over nodes 0..37 (the runtime's burn metric), not a per-step limit.
5. **"No thruster firing … last quarter"** enforced by forcing **a[t] = 0 exactly** on nodes 56..74 (convex equalities — no reliance on a magnitude floor in the solver); the validator counts any impulse above a 1e-6 m/s (solver-noise-scale) floor as a firing.
6. **Tolerances fixed before seeing results** (never loosened): speed 1e-5 m/s, Δv 1e-6 m/s, no-fire floor 1e-6 m/s.
7. **Keep-out:** the runtime's scenario-wide 5 m keep-out until 80% (node 59) was left untouched and is not used for any requested constraint. It does not conflict with the pass: the chaser crosses the target's along-track line at ~35 m radial distance.

## Constraint math (all convex, enforced exactly at the nodes)
1. `mid_third_speed`: ‖(ψ[t]·s[t])[3:]‖₂ ≤ 0.006 m/s for t ∈ 25..49
2. `first_half_dv`: Σ_{t=0..37} ‖a[t]‖₂ ≤ 0.0007 m/s (one global row over the window)
3. `no_fire_last_quarter`: a[t] = 0 (all 3 RTN components) for t ∈ 56..74

## Result — PASS
- **Solve:** `optimal` (1 SCP iteration; the warm-start convex solve already found the optimum). Since the only non-convex element (the keep-out) is inactive — min range 34.87 m ≫ 5.01 m — this is the **global** optimum o
```

`constraint_candidate_template_budgeted_pass.py`:

```python
"""RPOD scenario: the chaser passes the target, with a speed cap in the middle third, a
delta-v budget in the first half, and no thruster firing in the last quarter.

The pass itself is carried by the initial/final states in case_params.json (start 100 m
behind the target along-track, end 100 m ahead: a pass-by). The validator checks that the
along-track coordinate T actually crosses the target (T = 0) in between. The scenario-wide
5 m keep-out until 80% of the trajectory is added by the runtime automatically.

Constraints (all convex, enforced exactly at the nodes; thresholds and windows come from
case_params.json and are read from p):

1. mid_third_speed   (middle third of the trajectory, nodes 25..49 for n_time = 75):
       || (psi[t] @ s[t])[3:] ||_2 <= max_mid_third_speed_mps = 0.006 m/s
   the relative speed (RTN velocity norm) stays at most 6 mm/s ("below 6 mm/s" implemented
   as the solver-convenient non-strict bound <= 6 mm/s).

2. first_half_dv     (first half of the trajectory, nodes 0..37 for n_time = 75):
       sum_{t=0}^{37} ||a[t]||_2 <= max_first_half_dv_mps = 0.0007 m/s
   the total delta-v spent during the first half is at most 0.7 mm/s. One global constraint
   over the window; the callable is invoked per active node and emits the single constraint
   at the first node only.

3. no_fire_last_quarter (last quarter of the trajectory, nodes 56..74 for n_time = 75):
       a[t] == 0
   the action is forced to exactly zero on those nodes, so no impulse above solver noise
   can occur in the last quarter (no reliance on a magnitude floor in the solver).

Node windows from the parameterized time fractions (n_time - 1 = 74 intervals; t_j = j/74 T):
start = first node at or after the fraction, end = last node at or before it, so a node
exactly on a boundary belongs to the restricted phase (closed windows).
"""
import numpy as np

import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


def _window_indices(n_time, start_frac, end_frac):
    """Inclusive node window [i0, i1] for the time fraction [start_frac, end_frac].

    A node exactly on a boundary fraction belongs to the phase (closed window); for a
    fraction falling between nodes, "from" takes the first node at or after it and "until"
    the last node at or before it.
    """
    n_idx = n_time - 1
    i0 = int(np.ceil(n_idx * float(start_frac) - 1e-9))
    i1 = int(np.floor(n_idx * float(end_frac) + 1e-9))
    return max(0, i0), min(n_idx, i1)


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n_time = self.n_time

        max_speed = float(p.get("max_mid_third_speed_mps", 0.006))
        max_dv_first_half = float(p.get("max_first_half_dv_mps", 0.0007))

        mid0, mid1 = _window_indices(
            n_time,
            float(p.get("mid_third_start_frac", 1.0 / 3.0)),
            float(p.get("mid_third_end_frac", 2.0 / 3.0)),
        )
        half1 = _window_indices(n_time, 0.0, float(p.get("first_half_frac", 0.5)))[1]
        q0, q1 = _window_indices(n_time, float(p.get("no_fire_start_frac", 0.75)), 1.0)

        return [
            {
                "type": "convex",
                "label": "mid_third_speed",
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed
                ],
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": mid0,
                    "end": mid1,
                    "end_inclusive": True,
                },
                "non_convex": False,
                "description": (
                    f"relative speed <= {max_speed * 1e3:g} mm/s on nodes {mid0}..{mid1} "
                    f"(middle third)"
                ),
            },
            {
                "type": "convex",
                "label": "first_half_dv",
                "constraint": lambda t: (
                    [sum(cp.norm(self.a[i]) for i in range(half1 + 1)) <= max_dv_first_half]
                    if t == 0
                    else []
                ),
                "trigger_condition": "always",
                "non_convex": False,
                "description": (
                    f"total delta-v on nodes 0..{half1} (first half) "
                    f"<= {max_dv_first_half * 1e3:g} mm/s"
                ),
            },
            {
                "type": "convex",
                "label": "no_fire_last_quarter",
                "constraint": lambda t: [
                    self.a[t, 0] == 0,
                    self.a[t, 1] == 0,
                    self.a[t, 2] == 0,
                ],
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": q0,
                    "end": q1,
                    "end_inclusive": True,
                },
                "non_convex": False,
                "description": (
                    f"no thruster firing (a == 0) on nodes {q0}..{q1} (last quarter)"
                ),
            },
        ]

```

`validation_budgeted_pass.py`:

```python
"""Validation for the budgeted_pass scenario: one check per requested constraint.

Windows use the same closed-window convention as the constraints (see
constraint_candidate_template_budgeted_pass.py): start = first node at or after the
fraction, end = last node at or before it, so a node exactly on a boundary belongs to the
restricted phase. Tolerances are fixed at solver-noise scale and were chosen before seeing
any result (never loosened after the fact):
    speed:   1e-5 m/s  (0.01 mm/s, ~0.2% of the 6 mm/s limit)
    delta-v: 1e-6 m/s  (0.001 mm/s, ~0.1% of the 0.7 mm/s limit)
    no-fire: 1e-6 m/s  floor; any impulse above it counts as a firing (solver noise scale)
"""
import numpy as np

from validation_tools import make_check


def _window_indices(n_time, start_frac, end_frac):
    n_idx = n_time - 1
    i0 = int(np.ceil(n_idx * float(start_frac) - 1e-9))
    i1 = int(np.floor(n_idx * float(end_frac) + 1e-9))
    return max(0, i0), min(n_idx, i1)


def run_all_validations(ctx):
    n = ctx.n_time
    pos = ctx.pos  # (n, 3) RTN position [m]
    vel = ctx.vel  # (n, 3) RTN velocity [m/s]
    a = ctx.a      # (n, 3) per-node delta-v [m/s]
    p = ctx.params or {}

    max_speed = float(p.get("max_mid_third_speed_mps", 0.006))
    max_dv_first_half = float(p.get("max_first_half_dv_mps", 0.0007))
    speed_tol = float(p.get("speed_check_tol_mps", 1e-5))
    dv_tol = float(p.get("dv_check_tol_mps", 1e-6))
    burn_floor = float(p.get("no_fire_floor_mps", 1e-6))

    mid0, mid1 = _window_indices(
        n, p.get("mid_third_start_frac", 1.0 / 3.0), p.get("mid_third_end_frac", 2.0 / 3.0)
    )
    half1 = _window_indices(n, 0.0, p.get("first_half_frac", 0.5))[1]
    q0, q1 = _window_indices(n, p.get("no_fire_start_frac", 0.75), 1.0)

    checks = []

    # 1) middle-third speed cap: ||vel[t]|| <= 6 mm/s on nodes mid0..mid1
    speed = np.linalg.norm(vel[mid0:mid1 + 1], axis=1)
    k = int(np.argmax(speed))
    checks.append(make_check(
        "mid_third_speed",
        float(speed.max()) <= max_speed + speed_tol,
        value=float(speed.max()), limit=max_speed, tol=speed_tol,
        worst_index=mid0 + k, units="m/s",
        detail=(
            f"max relative speed on nodes {mid0}..{mid1} (middle third); "
            f"constraint: speed <= {max_speed * 1e3:g} mm/s there"
        ),
    ))

    # 2) first-half delta-v budget: sum ||a[t]|| <= 0.7 mm/s on nodes 0..half1
    dv_half = float(np.sum(np.linalg.norm(a[:half1 + 1], axis=1)))
    checks.append(make_check(
        "first_half_dv",
        dv_half <= max_dv_first_half + dv_tol,
        value=dv_half, limit=max_dv_first_half, tol=dv_tol,
        worst_index=None, units="m/s",
        detail=(
            f"sum of per-node |delta-v| on nodes 0..{half1} (first half, closed window; "
            f"node {half1} sits exactly on the 1/2 boundary); "
            f"constraint: total delta-v <= {max_dv_first_half * 1e3:g} mm/s there"
        ),
    ))

    # 3) no thruster firing in the last quarter: a[t] == 0 on nodes q0..q1
    a_last = np.linalg.norm(a[q0:q1 + 1], axis=1)
    kq = int(np.argmax(a_last))
    n_fires = int(np.sum(a_last > burn_floor))
    checks.append(make_check(
        "no_fire_last_quarter",
        float(a_last.max()) <= burn_floor,
        value=float(a_last.max()), limit=0.0, tol=burn_floor,
        worst_index=q0 + kq, units="m/s",
        detail=(
            f"max per-node |delta-v| on nodes {q0}..{q1} (last quarter); "
            f"constraint: no firing (a == 0 enforced exactly in the solver); "
            f"{n_fires} impulse(s) above the {burn_floor:g} m/s floor"
        ),
    ))

    # 4) the chaser passes the target: T starts behind (< 0), ends ahead (> 0) and the
    #    along-track coordinate crosses 0 in between (pass-by interpretation of the
    #    request, carried by the initial/final states in case_params.json).
    t_ax = pos[:, 1]
    cross = None
    for i in range(n - 1):
        if t_ax[i] < 0.0 and t_ax[i + 1] > 0.0:
            cross = i
            break
    if cross is None:
        at_zero = np.flatnonzero(np.abs(t_ax) < 1e-6)
        if at_zero.size and t_ax[0] < 0.0 and t_ax[-1] > 0.0:
            cross = int(at_zero[0])
    passed = bool(t_ax[0] < 0.0 and t_ax[-1] > 0.0 and cross is not None)
    detail = (
        f"along-track T starts at {t_ax[0]:.3f} m (behind) and ends at {t_ax[-1]:.3f} m "
        + (
            f"(ahead); crosses the target's along-track position between nodes "
            f"{cross} and {cross + 1}"
            if cross is not None
            else "(no crossing of T = 0 found)"
        )
    )
    checks.append(make_check(
        "chaser_passes_target",
        passed,
        value=None, limit=None, tol=None,
        worst_index=cross, units="node",
        detail=detail,
    ))

    return checks

```

## Run 6

Request:

> Plan the docking so the relative speed is never more than 12 cm/min at any point inside 18 m of range, because of the docking mechanism.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 7

Request:

> Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the trajectory shall be no less than 72% of the total delta-v; the trajectory terminates in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> The chaser must never leave a small box about 7 m across while holding roughly 30 m behind the target for about one orbit somewhere in the middle of the trajectory, and after that hold it should dock.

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

> No more than 30% of your total delta-v may be spent after 75% of the way through the trajectory; the trajectory should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Plan a trajectory that ends in docking with the target, where, once the chaser is within 40 metres, its range to the target may only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 13

Request:

> New scenario requirements: the chaser passes within 6 m of a point 20 m above the target a quarter of the way through the trajectory, it stays at least 8 m out of the orbital plane on either side from 40% to 60% of the way through, and its total delta-v in the last quarter before passing by the target is no more than 0.6 mm/s.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Plan the chaser's approach and docking with the target so that it never leaves a 22 degree half-angle cone behind the target, centered on the negative along-track direction, at any point in the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Could you please plan an approach from nadir that ends in docking? The final approach should start at least 5 m below the target 45 minutes or so before contact, stay within 12 degrees of the local vertical from then on, and keep the relative speed under 12 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Plan a docking of the chaser with the target, burns at least 28 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Could you please plan a trajectory in which the chaser comes within 16 m of the target one third of the way through, and then moves away to finish 100 m ahead?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> The trajectory shall end in a pass by the target. The chaser shall remain at least 15 m behind the target until the midpoint, pass within 4 m of the point 10 m above and 35 m behind the target at one third of the trajectory, and use thrusters only in the first and last 10%.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Flight, we need the thruster to rest at least 25 minutes after each burn before it fires again; plan the approach through to docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Finish 100 m ahead of the target. Space every pair of consecutive burns at least 28 minutes apart, no exceptions.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
