# Report

1 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Plan a straight V-bar approach that holds near 60 metres behind the target for about an orbit, then comes directly in along the V-bar to dock, staying within about 0.5 metres of the V-bar on the way in.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```

```

`constraint_candidate_template_vbar60_hold_dock.py`:

```python
"""Scenario SCP file: straight V-bar hold-and-dock constraints.

Word -> axis mapping (orbital convention):
    behind the target = -T (along-track, anti-velocity direction)
    V-bar             = the T axis through the target
    "off the V-bar"   = distance to the T axis = sqrt(R^2 + N^2)

Phases (horizon = 5 target orbits, n_time nodes):
    0 .. hold_start            free transfer from the -100 m start to the hold point
    hold_start .. hold_end     hold at T = -60 m within +/- hold_band_m (~1 orbit)
    hold_end .. end            straight approach along the V-bar to the target (docking;
                               the terminal state is fixed at the target by the runtime)

All three constraints are convex and are therefore enforced exactly at the nodes.
"""
import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    ORBITS = 5.0  # the horizon is five target orbits

    def _idx(self, frac_orbits):
        """Node index nearest the given fraction of the (5-orbit) horizon."""
        return int(round(frac_orbits * (self.n_time - 1) / self.ORBITS))

    def constraint_candidates(self, p):
        setback = float(p.get("hold_setback_m", 60.0))
        band = float(p.get("hold_band_m", 2.0))
        off_max = float(p.get("vbar_off_axis_max_m", 0.5))
        mono = float(p.get("approach_mono_margin_m", 1e-3))

        hold_start_orbits = float(p.get("hold_start_orbits", 0.2))
        hold_duration_orbits = float(p.get("hold_duration_orbits", 1.0))
        i_hold_start = self._idx(hold_start_orbits)
        i_hold_end = self._idx(hold_start_orbits + hold_duration_orbits)
        i_end = self.n_time - 1

        return [
            # 1) Hold near 60 m behind the target: T inside the band [-60-band, -60+band]
            #    for about one orbit (convex slab on the T coordinate).
            {
                "type": "convex",
                "label": "hold_60m_behind",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": i_hold_start,
                    "end": i_hold_end,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] >= -setback - band,
                    (self.psi[t] @ self.s[t])[1] <= -setback + band,
                ],
            },
            # 2) Stay within 0.5 m of the V-bar (T axis) while coming in:
            #    sqrt(R^2 + N^2) <= off_max from the end of the hold to docking.
            {
                "type": "convex",
                "label": "vbar_within_0p5m",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": i_hold_end,
                    "end": i_end,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.norm(cp.hstack(((self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2])))
                    <= off_max,
                ],
            },
            # 3) Direct approach along the V-bar: the along-track coordinate T never
            #    decreases (no backtracking) from the end of the hold to docking.
            #    Enforced with a 1 mm/node safety margin in the safe direction.
            {
                "type": "convex",
                "label": "approach_monotonic",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": i_hold_end,
                    "end": i_end - 1,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    (self.psi[t + 1] @ self.s[t + 1])[1]
                    >= (self.psi[t] @ self.s[t])[1] + mono,
                ],
            },
        ]

```

`validation_vbar60_hold_dock.py`:

```python
"""Validation for the straight V-bar hold-and-dock scenario: one check per constraint.

Checks the same quantity, frame (RTN) and node windows as the scenario constraints:
    1) hold_at_60m_behind     |T + 60| <= 2 m over the hold window (nodes i0..i1)
    2) vbar_within_0p5m       sqrt(R^2 + N^2) <= 0.5 m over the approach (nodes i1..n-1)
    3) approach_monotonic     T non-decreasing at every approach step (nodes i1..n-1)
The automatic checks (scenario_keep_out, docks_at_end_not_early) are added by the runner.
"""
import numpy as np

from validation_tools import make_check, threshold_check

ORBITS = 5.0  # the horizon is five target orbits


def _idx(n_time, frac_orbits):
    return int(round(frac_orbits * (n_time - 1) / ORBITS))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    T = ctx.pos[:, 1]
    off_axis = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])

    setback = float(p.get("hold_setback_m", 60.0))
    band = float(p.get("hold_band_m", 2.0))
    off_max = float(p.get("vbar_off_axis_max_m", 0.5))
    tol = float(p.get("check_tol_m", 1e-3))

    i0 = _idx(n, float(p.get("hold_start_orbits", 0.2)))
    i1 = _idx(n, float(p.get("hold_start_orbits", 0.2)) + float(p.get("hold_duration_orbits", 1.0)))

    checks = []

    # 1) Hold: along-track coordinate stays within +/- band of the -60 m hold point.
    checks.append(threshold_check(
        "hold_at_60m_behind", np.abs(T + setback), band, kind="max", tol=tol,
        active=np.arange(i0, i1 + 1), units="m",
        detail=f"|T + {setback:g}| at the nodes of the hold window (nodes {i0}..{i1}, ~1 orbit)"))

    # 2) Approach corridor: distance to the V-bar (T axis) stays within the limit.
    checks.append(threshold_check(
        "vbar_within_0p5m", off_axis, off_max, kind="max", tol=tol,
        active=np.arange(i1, n), units="m",
        detail=f"sqrt(R^2 + N^2), distance from the V-bar (T axis), nodes {i1}..{n - 1}"))

    # 3) Direct approach: T never decreases along the approach (monotone, no backtracking).
    dT = T[i1 + 1:] - T[i1:-1]
    worst = float(dT.min())
    worst_node = i1 + int(np.argmin(dT)) + 1
    checks.append(make_check(
        "approach_monotonic_forward", worst >= -tol, value=worst, limit=0.0, tol=tol,
        worst_index=worst_node, units="m/node",
        detail=f"min step-to-step change of T over the approach (nodes {i1}..{n - 1}); "
               f"must be >= -{tol:g} m (the constraint enforces >= +{p.get('approach_mono_margin_m', 1e-3):g} m)"))

    return checks

```

## Run 2

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is complete and verified. Final summary:

## Delivered: `final_ahead100_late_dv10`

**Location:** `OCP Gen Results/rpod-constraint-integration/scenarios/final_ahead100_late_dv10/` — constraint, validation, plotting, plot config, `case_params.json`, README. **Final marked run:** `runs/final_ahead100_late_dv10__params-b9033d9e6e/1` — solve **optimal (3 iter)**, validation **PASS**, dashboard + 11 figures generated.

### Requirements — met
| Requirement | Result |
|---|---|
| Final chaser 100 m ahead of target | Final RTN position (0.000, **100.000**, 0.000) m, rel-vel ~3e-10 m/s (co-orbital pass-by) |
| Δv from 50% of trajectory to end ≤ 10% of total | Closed window nodes **37–74** (node on the 50% boundary included): late Δv = **0.500 mm/s** of total **10.477 mm/s** → share **4.8% ≤ 10%**; worst value of the requested inequality late − 0.1·total = **−0.548 mm/s** (strictly inside) |

Keep-out (scenario-wide, 5 m) also holds: min range 9.37 m at every node and along coasts.

### Key assumptions
- **"Ahead" = +T** (along-track, orbital convention) → terminal state `[0, +100, 0, 0, 0, 0]`; start at the skill default `[0, −100, 0, 0, 0, 0]`.
- Requirement 1 is the scenario's terminal state (enforced exactly by the runtime), not a separate constraint.
- Requirement 2 is a **global non-convex** constraint (`late_dv − 0.10·total_dv + 1e-4 ≤ 0`, margin kept *inside* the limit per skill rule r5) as a single `func`/`jac` row at the final node with the full-trajectory gradient.
- A small **auxiliary convex cap** `late_dv ≤ 0.5 mm/s` (same closed window, hard in every subproblem and the warm start) was added as a solver-shaping aid after observed solver pathologies. It is documented as *not* the requested constraint; the faithful ratio constraint is still enforced, and the validator checks the requested ratio itself.

### Iteration history (why the auxiliary cap exists)
1. **Run 1** (38 duplicated global rows): two-cycled, `max_w`, share 0.77 — per-row linearizations of one global quantity conflict.
2. **Run 2** (single global row): still `max_w` — the plain non-convex ratio two-cycles between the unconstrained drift path (share 0.36, infeasible) and a front-loaded path.
3. **Run 3** (+1 mm/s cap): converged, PASS, worst +0.095 mm/s (within tolerance).
4. **Run 4** (margin direction corrected to inside-the-limit per r5): `max_w` — the cap-active solution sat 0.19 mm/s outside the tightened ratio and the AL couldn't settle it.
5. **Run 5 (delivered)**: cap 0.5 mm/s puts the cap-active solution inside the ratio limit → **optimal in 3 iterations, PASS with worst −0.548 mm/s** (the requested cap is held by a hard constraint, not by the check tolerance).

The delivered trajectory is front-loaded: at the 50% horizon the chaser is already at T ≈ +80.6 m, and only a 0.5 mm/s trim (mostly one burn at node 73) is spent in the late window; total Δv 10.477 mm/s with 9 burns.
```

`constraint_candidate_template_final_ahead100_late_dv10.py`:

```python
"""Scenario SCP file: constraints for final_ahead100_late_dv10.

Requirement (see case_params.json "requirement"):
  1. The final chaser position shall be 100 m ahead of the target.
  2. The delta-v expended from 50% of the trajectory to its end shall not exceed
     10% of the total trajectory delta-v.

Requirement 1 is not a path constraint: it is the scenario's terminal state
(default_final_state_roe = [0, 100, 0, 0, 0, 0] in case_params.json; "ahead" is the
+T along-track axis by orbital convention), which the runtime enforces exactly at
the final node. The validator checks it in RTN.

Requirement 2 is enforced here as one non-convex constraint in the "func/jac" form:
it is a global quantity (sums of impulsive delta-v magnitudes over windows of the
horizon), so it cannot be written per-row as a row_func.

    v(z) = late_dv(z) - f * total_dv(z) + m  <=  0

  late_dv(z)  = sum_{t in W} ||a[t]||    W = closed late window: first node at or
                    after frac * t_f (the node exactly on the 50% boundary is
                    included) through the final node
  total_dv(z) = sum_{t} ||a[t]||
  f           = late_dv_frac_limit (0.10)
  m           = late_dv_margin_mps (1e-4 m/s, a small stated safety margin kept INSIDE
                the limit, per skill rule r5: the constraint enforces
                late_dv <= f*total_dv - m, so the requested 10% cap holds with room to
                spare rather than relying on the check tolerance)

v <= 0  <=>  late_dv <= f * total_dv, exactly the requested share cap. The feasible
set {a: late_dv <= f * total_dv} is non-convex (a ratio of sums of norms), so the
constraint is linearized at every SCP iteration and enforced softly with slack, like
all non-convex constraints in this framework.

The constraint occupies a single active row (the final node) rather than one row per
late node: the runtime linearizes each row independently with that row's own
gradient, which is intended for row-local constraints. Duplicating one global value
over many rows would give mutually inconsistent linearizations of the same quantity
(the observed result is a persistent two-cycle in the slack). A single row with the
full-trajectory gradient is the standard successive-linearization treatment of a
global constraint: at the converged fixed point the constraint value itself is
<= 0. func/jac are evaluated on the physical z = [state | action] of the whole
trajectory. Impulsive delta-v is defined at the nodes only, so this constraint has
no between-nodes (coast) form.

A second, auxiliary CONVEX constraint, late_dv_cap, bounds the late delta-v sum
absolutely (late_dv <= late_dv_cap_mps, same closed window, hard in every subproblem
and in the convex warm start). It is not the requested constraint - the ratio above
remains the faithful enforcement and the validator checks the requested ratio - it is
a solver-shaping aid added after the first solve: the plain non-convex ratio alone
made the SCP two-cycle between the unconstrained min-dv drift path (late share ~0.36,
infeasible) and a front-loaded path, because each iterate's linearized row underestimates
the other's violation and the infeasible drift path keeps re-entering the trust region.
The hard cap removes that non-front-loaded attractor from every subproblem's feasible
set and makes the warm start itself front-loaded, so the ratio constraint starts
satisfied and the SCP converges. The cap is sized (0.5 mm/s) so that the min-dv
solution under the cap (late dv = 0.5 mm/s, total dv ~ 9 mm/s) lies INSIDE the requested
ratio limit (10% of total dv minus the 0.1 mm/s margin ~ 0.8 mm/s): the requested cap is
then held by a hard constraint with ~0.3 mm/s of room to spare, not by the check
tolerance. With a 1 mm/s cap the cap-active solution sat ~0.2 mm/s outside the ratio limit
and the SCP two-cycled around it (max_w); with 0.5 mm/s the ratio constraint is inactive
at the solution and the solve converges. 0.5 mm/s is also smaller than the
unconstrained solution's late delta-v (~2.7 mm/s), so it shapes the warm start, and it
is large enough that front-loaded solutions (late delta-v ~ 0) sit well inside it.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p.get("late_window_start_frac", 0.5))
        f = float(p.get("late_dv_frac_limit", 0.10))
        margin = float(p.get("late_dv_margin_mps", 1e-4))
        cap = float(p.get("late_dv_cap_mps", 5e-4))

        tvec = np.asarray(self.tvec_sec, dtype=float)
        # Closed window (skill rule r3): include the node exactly on the boundary.
        # "from 50% of the trajectory" -> first node with t >= 0.5 * t_f.
        t_half = frac * float(tvec[-1])
        late_idx = np.flatnonzero(tvec >= t_half - 1e-9).astype(int)
        if late_idx.size == 0:
            late_idx = np.array([self.n_time - 1])
        late_list = [int(i) for i in late_idx]
        n = self.n_time
        k = n - 1  # active row of the ratio constraint: the final node
        # v(z) = sum_t w_t * ||a[t]|| - margin, w_t = 1 - f on late nodes and -f elsewhere.
        w = np.full(n, -f, dtype=float)
        w[late_idx] = 1.0 - f

        def func(z):
            """Constraint value per row (n_time,): v(z) on the final row, inactive elsewhere."""
            a = np.asarray(z, dtype=float)[:, self.nx:]
            norms = np.sqrt(np.sum(a * a, axis=1) + 1e-24)
            v = float(w @ norms) + margin  # +m: the margin keeps the solution INSIDE the limit
            out = np.full(n, -1.0, dtype=np.float32)
            out[k] = np.float32(v)
            return out

        def jac(z):
            """Gradient (n_time, nx + nu): full-trajectory dv/da on the final row.

            dv/da[t] = w_t * a[t]/||a[t]|| (0 where a[t] = 0); no state dependence.
            """
            a = np.asarray(z, dtype=float)[:, self.nx:]
            norms = np.sqrt(np.sum(a * a, axis=1) + 1e
```

`validation_final_ahead100_late_dv10.py`:

```python
"""Validation for final_ahead100_late_dv10: one check per requirement.

Counted checks:
  final_pos_100m_ahead : the final RTN position is 100 m ahead of the target (+T),
                         with R and N at zero. The terminal state is a hard equality
                         in the solver, so a 1 cm per-component tolerance suffices.
  late_dv_share_10pct  : late_dv - 0.10 * total_dv <= 1e-3 m/s, where late_dv is the
                         sum of impulsive delta-v magnitudes over the closed window
                         from the first node at or after 50% of the horizon (node 37
                         on the default 75-node grid, the node exactly on the 50%
                         boundary) to the final node (node 74). Equivalently,
                         late_dv <= 10% of the total trajectory delta-v.

Informational:
  late_dv_cap          : the auxiliary convex cap late_dv <= late_dv_cap_mps (solver
                         shaping aid, not the requested constraint) is satisfied.
  final_rel_vel_zero   : the chosen terminal state is a co-orbital pass-by at +100 m
                         with zero relative velocity (documents the end state).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    tvec = ctx.tvec_sec
    pos = ctx.pos
    a = ctx.a
    dv = np.linalg.norm(a, axis=1)
    checks = []

    # --- Requirement 1: final position 100 m ahead (+T) --------------------------------
    final_roe = np.asarray(p.get("default_final_state_roe", [0.0, 100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    t_ahead = float(final_roe[1])  # "ahead" = +T; ROE component 1 is the along-track offset [m]
    r_final, t_final, n_final = (float(v) for v in pos[-1])
    tol = float(p.get("final_pos_tol_m", 1e-2))
    comp_res = np.array([abs(r_final - 0.0), abs(t_final - t_ahead), abs(n_final - 0.0)])
    checks.append(make_check(
        "final_pos_100m_ahead", bool(comp_res.max() <= tol),
        value=t_final, limit=t_ahead, tol=tol, worst_index=n - 1, units="m",
        detail=f"final RTN position (R, T, N) = ({r_final:.4f}, {t_final:.4f}, {n_final:.4f}) m; "
               f"requirement: {t_ahead:g} m ahead of the target (+T) with R, N at zero; "
               f"per-component tolerance {tol:g} m (terminal state is a hard equality in the solver)",
    ))

    # --- Requirement 2: late delta-v share ----------------------------------------------
    frac = float(p.get("late_window_start_frac", 0.5))
    f_lim = float(p.get("late_dv_frac_limit", 0.10))
    tol2 = float(p.get("late_dv_check_tol_mps", 1e-3))
    margin = float(p.get("late_dv_margin_mps", 1e-4))
    cap = float(p.get("late_dv_cap_mps", 5e-4))
    # Same closed window as the constraint: first node at or after frac * t_f (boundary node included).
    late_mask = tvec >= frac * float(tvec[-1]) - 1e-9
    late_nodes = np.flatnonzero(late_mask)
    i_b = int(late_nodes[0]) if late_nodes.size else n - 1
    late_dv = float(dv[late_mask].sum())
    total_dv = float(dv.sum())
    excess = late_dv - f_lim * total_dv
    share = late_dv / total_dv if total_dv > 1e-12 else 0.0
    burns = np.flatnonzero(dv > 1e-6)
    checks.append(make_check(
        "late_dv_share_10pct", bool(excess <= tol2),
        value=excess, limit=0.0, tol=tol2, worst_index=i_b, units="m/s",
        detail=(f"late dv (closed window t >= {frac:.0%} of horizon, nodes {i_b}..{n - 1}) = "
                f"{late_dv * 1e3:.3f} mm/s; total dv = {total_dv * 1e3:.3f} mm/s; "
                f"late share = {share:.3f} vs limit {f_lim:.2f}; check: late dv - {f_lim:g} * total dv "
                f"<= {tol2 * 1e3:g} mm/s (constraint enforces it with a {margin * 1e3:g} mm/s margin kept inside the "
                f"limit: late dv <= 10%*total dv - {margin * 1e3:g} mm/s; an auxiliary convex cap "
                f"late dv <= {cap * 1e3:g} mm/s also holds); "
                f"burns > 1 um/s at nodes {[int(i) for i in burns]}"),
    ))

    # --- Informational: auxiliary convex cap ----------------------------------------------
    checks.append(make_check(
        "late_dv_cap", bool(late_dv <= cap + tol2),
        value=late_dv, limit=cap, tol=tol2, worst_index=i_b, units="m/s",
        detail=(f"auxiliary convex cap (solver shaping aid, not the requested constraint): "
                f"late dv <= {cap * 1e3:g} mm/s on nodes {i_b}..{n - 1}; measured late dv = "
                f"{late_dv * 1e3:.3f} mm/s"),
        informational=True,
    ))

    # --- Informational: terminal relative velocity ---------------------------------------
    v_end = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "final_rel_vel_zero", bool(v_end <= 1e-2),
        value=v_end, limit=1e-2, tol=0.0, worst_index=n - 1, units="m/s",
        detail="terminal state is a co-orbital pass-by at +100 m with zero relative velocity "
               "(part of the chosen end state, not separately required); informational",
        informational=True,
    ))

    return checks

```

## Run 3

Request:

> Plan a trajectory that ends with the chaser docking with the target. Once the chaser is within 40 metres of the target, its range must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is verified. Final state:

- **Final run (r1 check):** `final_run.json` → `dock_range_monotone__params-25264dc4ae/4`, validation **PASS**, solve **optimal** — matches the folder I quote below.
- **Run history preserved:** runs 1–4 all kept (incl. the early error run and the two pre-fix runs), each with a dashboard page; scenario dashboard badges the final run.
- **Scratch test file removed.**

---

# Summary — `dock_range_monotone` (unattended batch run)

## Result

**Validation: PASS** — solve status **`optimal` (24 iterations)**, non-convex slack = 0 at the final iterate.
Final run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_range_monotone/runs/dock_range_monotone__params-25264dc4ae/4`
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_range_monotone-runs-dock_range_monotone__params-25264dc4ae-4/dashboard.html` (scenario page: `.../scenarios/dock_range_monotone/dashboard.html`)

## Checks (as printed)

| Check | Result | Detail |
|---|---|---|
| `docks_at_target` | **ok** | worst 2.96e-06 m at step 74 (limit 0, tol 1 mm) — terminal ROE = target |
| `zero_relative_velocity_at_end` | **ok** | worst 4.82e-12 m/s at step 74 — docking = zero relative velocity |
| `range_only_decreases_within_40m` | **ok** | worst change **+9.00e-09 m** at step 73 (limit 0, tol 1 mm); entry at step 42 (r = 39.44 m) |
| `range_only_decreases_coast` | ok (info) | worst +2.97e-08 m among 50× coast samples — monotone even between nodes |
| `scenario_keep_out` | **ok** | worst 18.10 m at step 59 (limit 5 m, up to 80 % of trajectory) |
| `scenario_keep_out_between_nodes` | ok (info) | worst −13.09 (satisfied along coasts) |
| `docks_at_end_not_early` | **ok** | 0 nodes |

Worst measured violation of the requested inequality (per r5): **+9.0e-9 m** — 9 nm, at solver-noise level, between the two contact nodes (range ≈ 3 µm); five orders of magnitude below the 1 mm check tolerance. No tolerance was ever loosened.

## Trajectory

100 m behind (−T), 5 target orbits (t_f ≈ 27 523 s), **total ΔV 2.62 mm/s**. Range crosses the 40 m gate at step 42 (15 621 s) and decreases monotonically to contact at step 73 (27 151 s), held at the target at step 74: 39.44 → 39.14 → … → 6.64 → 2.74 → 1.53 → 0.81 → 0.37 → 0 m. The only positive range step anywhere is +0.33 m at step 0 (r = 100 m, outside the gate, where the requirement imposes nothing).

## Constraint math (RTN; target at origin)

- **Docking** = OCP terminal state (final ROE `[0,0,0,0,0,0]`) + runtime's automatic `docks_at_end_not_early`.
- **`range_monotone_within_40m`** (non-convex, SCP-linearized, per-row slack), for `t = 0..73`:
  `v_t = max(0, (r_{t+1} − r_t) + m·r_t/R0) · max(0, (R0+f) − r_t) ≤ 0`, where `r_t = ||(psi[t] @ s[t])[:3]||` and `s_{t+1}` is recovered exactly from the hard dynamics `stm[t]@(s_t + cim[t]a_t)`.
  - Inside the gate: `r_{t+1} ≤ r_t(1 − m/R0)` — a strict decrease; no increase is admitted anywhere inside the gate. Outside (`r_t > 41 m`):
```

`constraint_candidate_template_dock_range_monotone.py`:

```python
"""Scenario SCP file for `dock_range_monotone`: this scenario's constraints only.

Requirement: the trajectory ends with the chaser docking with the target, and once the chaser is
within 40 m of the target, the range must only decrease until contact.

The optimization problem itself (variables, dynamics, control limits, terminal state, trust
regions, penalties) is built by ScenarioSCP. The docking is the OCP terminal state (final ROE =
[0, 0, 0, 0, 0, 0] in case_params.json) plus the runtime's automatic `docks_at_end_not_early`
check; this file contributes the range monotonicity constraint.

The candidate is a NON-CONVEX constraint (state-dependent one-sided inequality), linearized at
every SCP iteration and enforced softly via per-row slack.

Formulation (per row t, using only z[t] = [s_t, a_t] so it fits the runtime's per-row
linearization, whose Jacobian row t multiplies (x[t] - x_ref[t])):

  s_{t+1} = stm[t] @ (s_t + cim[t] @ a_t)      # exact scenario dynamics (a hard OCP constraint)
  pos_t    = (psi[t] @ s_t)[:3]                 # RTN position [R, T, N] in metres
  pos_{t+1} = (psi[t+1] @ s_{t+1})[:3]
  r_t = ||pos_t||,  r_{t+1} = ||pos_{t+1}||
  base_t = max(0, (r_{t+1} - r_t) + m * r_t / R0)
  gate_t = max(0, (radius + feather) - r_t)
  v_t = base_t * gate_t <= 0

- Inside the gate (r_t < radius + feather) the constraint requires r_{t+1} <= r_t * (1 - m/R0),
  i.e. a strict per-node decrease. The safety margin is m at the gate radius and tapers
  linearly to zero as r_t -> 0: a fixed per-step decrease would be infeasible on the last step
  before contact, where the range is already ~0 and the terminal state is fixed at the target
  (it would demand a negative range). The taper keeps the margin feasible on every row while the
  constraint stays strictly tighter than the requested inequality (step <= 0) for all r_t > 0:
  no increase is admitted anywhere inside the gate.
- Outside the gate (r_t > radius + feather) the constraint is inactive: the range may change
  freely before the chaser enters the 40 m region (the requested region r <= radius is enforced
  exactly; `feather` is a 1 m conservative extension past the boundary).
- Because every SCP subproblem enforces the dynamics as a HARD constraint, the s_{t+1} predicted
  from (s_t, a_t) is exactly the next state at every iterate, so the per-row linearization is the
  exact first-order information on the feasible manifold (no approximation).
- The last row (the docking node, which has no successor) is inactive (value -1, gradient 0).
- func and jac are supplied directly: the constraint compares two consecutive nodes, so a
  per-row row_func without the dynamics cannot express it.

Parameters (from case_params.json):
  monotone_radius_m       40.0    gate radius R0 (metres)
  monotone_margin_m       0.005   safety margin at R0: required per-node decrease (metres),
                                  tapering linearly to 0 as r_t -> 0
  monotone_gate_feather_m 1.0     conservative extension of the strict region past the radius
"""
import jax
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("monotone_radius_m", 40.0))
        margin = float(p.get("monotone_margin_m", 0.005))
        feather = float(p.get("monotone_gate_feather_m", 1.0))
        n, nx, nu = self.n_time, self.nx, self.nu
        psi = jnp.asarray(self.psi, dtype=jnp.float32)      # (n, 6, 6)
        psi_next = psi[1:]                                  # (n-1, 6, 6)
        stm = jnp.asarray(self.stm, dtype=jnp.float32)      # (n-1, 6, 6)
        cim = jnp.asarray(self.cim, dtype=jnp.float32)      # (n-1, 6, 3)

        def row_value(t, zt):
            s_t = zt[:nx]
            a_t = zt[nx:nx + nu]
            s_next = stm[t] @ (s_t + cim[t] @ a_t)
            pos_t = (psi[t] @ s_t)[:3]
            pos_next = (psi_next[t] @ s_next)[:3]
            r_t = jnp.sqrt(jnp.sum(pos_t * pos_t) + 1e-12)
            r_next = jnp.sqrt(jnp.sum(pos_next * pos_next) + 1e-12)
            step = r_next - r_t
            base = jnp.maximum(0.0, step + margin * r_t / radius)
            gate = jnp.maximum(0.0, (radius + feather) - r_t)
            return base * gate

        rows = jnp.arange(n - 1)

        def func(z):
            z = jnp.asarray(z, dtype=jnp.float32)
            vals = jax.vmap(lambda t, zt: row_value(t, zt))(rows, z[:n - 1])
            return jnp.concatenate([vals, jnp.array([-1.0], dtype=jnp.float32)])

        def jac(z):
            z = jnp.asarray(z, dtype=jnp.float32)
            g = jax.vmap(lambda t, zt: jax.grad(row_value, argnums=1)(t, zt))(rows, z[:n - 1])
            out = jnp.zeros((n, nx + nu), dtype=jnp.float32)
            return out.at[:n - 1].set(g)

        return [
            {
                "type": "non-convex",
                "label": "range_monotone_within_40m",
                "trigger": "always",
                "func": func,
                "jac": jac,
            }
        ]

```

`validation_dock_range_monotone.py`:

```python
"""Validation for dock_range_monotone.

Counted checks:
  docks_at_target                 range at the final node <= 0 + 1 mm (terminal state is the target)
  zero_relative_velocity_at_end   RTN relative speed at the final node <= 0 + 1 mm/s (docking)
  range_only_decreases_within_40m from the first node at/below 40 m to the last but one node,
                                  the per-node range change r(t+1) - r(t) <= 0 + 1 mm

Informational (between nodes, never counted):
  range_only_decreases_coast      the same rule on the 50x-sampled coast between nodes

The check window is closed at the boundary: the first node with r <= 40 m (inclusive) starts
the restricted phase, matching the constraint's gate (the constraint is in fact exact for
r < 41 m, a conservative superset).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    radius = float(p.get("monotone_radius_m", 40.0))
    tol = float(p.get("monotone_check_tol_m", 1e-3))

    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    r = np.linalg.norm(pos, axis=1)
    v = np.linalg.norm(vel, axis=1)
    checks = []

    # Docking: the trajectory ends at the target with zero relative velocity.
    checks.append(threshold_check(
        "docks_at_target", r, limit=0.0, kind="max", tol=tol, active=[n - 1], units="m",
        detail="range at the final node; the terminal state is the target (ROE = 0)"))
    checks.append(threshold_check(
        "zero_relative_velocity_at_end", v, limit=0.0, kind="max", tol=tol, active=[n - 1],
        units="m/s", detail="RTN relative speed at the final node (docking = zero relative velocity)"))

    # Monotone range inside the 40 m gate, judged at the nodes (the requested requirement).
    inside = np.flatnonzero(r <= radius)
    if inside.size == 0 or inside[0] >= n - 1:
        checks.append(make_check(
            "range_only_decreases_within_40m", True, units="m",
            detail=f"no node at/below {radius:g} m before the final node (the docking step only)"))
    else:
        t0 = int(inside[0])
        d = r[t0 + 1:n] - r[t0:n - 1]  # per-node range change for t = t0 .. n-2
        worst = t0 + int(np.argmax(d))
        checks.append(make_check(
            "range_only_decreases_within_40m",
            bool(d.max() <= tol),
            value=float(d.max()), limit=0.0, tol=tol, worst_index=worst, units="m",
            detail=(f"per-node range change must be <= 0 from entry to contact: entry at step {t0} "
                    f"(range {r[t0]:.4f} m); worst change {d.max():+.6f} m at step {worst} "
                    f"({r[worst]:.4f} m -> {r[worst + 1]:.4f} m)")))

    # Same rule on the sampled coast between nodes (informational only).
    rc = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    tc = np.asarray(ctx.coast_t, dtype=float)
    ic = np.flatnonzero(rc <= radius)
    if ic.size == 0 or ic[0] >= rc.size - 1:
        checks.append(make_check(
            "range_only_decreases_coast", True, informational=True, units="m",
            detail=f"informational: no coast sample at/below {radius:g} m before the end"))
    else:
        i0 = int(ic[0])
        dc = rc[i0 + 1:] - rc[i0:-1]
        wc = i0 + int(np.argmax(dc))
        checks.append(make_check(
            "range_only_decreases_coast",
            bool(dc.max() <= tol),
            value=float(dc.max()), limit=0.0, tol=tol, units="m",
            informational=True,
            detail=(f"informational (between nodes): largest range increase among coast samples after the "
                    f"first sample at/below {radius:g} m; worst at coast sample {wc} (t = {tc[wc]:.0f} s)")))

    return checks

```

## Run 4

Request:

> Flight, we need a plan where the chaser holds at least 25 m behind the target until the midpoint of the trajectory, and after that the chaser goes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything verified. The task is complete — here's the report.

## Plan: `behind_25m_until_midpoint_flyby` — **PASS** (solve `optimal`, 4 SCP iterations)

**Mode:** create-new (no existing scenarios in the repo to clone from; built from `templates/`).

### Constraint math
Let `rtn(t) = ψ(t)·s(t) = [R, T, N, …]`. "Behind" maps to **−T** by orbital convention.

- **C1 — hold (convex, hard at nodes):** `T(t) ≤ −(25 + 0.005) m` for nodes `0 … 37` inclusive — node 37 sits exactly at `t = 0.5·t_f` (2.5 orbits of the 75-node, 5-orbit horizon); the boundary node is included ("until the midpoint" includes it). The half-space is linear in the ROE state, so it's enforced exactly; the extra 5 mm is a safety margin in the safe direction (the validated hold is therefore at least 25 m behind at the requested limit).
- **Flyby after the midpoint:** enforced by the fixed terminal state (~100 m ahead) plus C1, which forbids the chaser being ahead of the target up to and including the midpoint — the crossing can only happen afterward. No extra optimization constraint needed.

### Parameters & assumptions (stated per the no-questions policy)
| Parameter | Value | Note |
|---|---|---|
| `min_behind_m` | 25.0 | requested hold distance |
| `behind_margin_m` | 0.005 | 5 mm solver-side safety margin (check stays at the requested 25 m) |
| `hold_until_frac` | 0.5 | midpoint of the trajectory |
| `check_tol_m` | 0.001 | ~1 mm solver-noise tolerance, fixed before seeing results, never loosened |
| `initial_state_roe` | `[0, −100, 0, 0, 0, 0]` | strict default, kept |
| `default_final_state_roe` | `[0, 100, 0, 0, 0, 0]` | **kept** — the request ends with the chaser having gone by the target, and this default *is* the API's pass-by state (~100 m ahead, zero relative velocity) |

Assumptions: "25 m behind" read as the along-track half-space `T ≤ −25 m` (not a 3-D keep-out sphere, since the request names "behind"); "goes by the target" read as passing the target's along-track position and ending ahead (a fly-by, not a near-miss or docking). The scenario-wide 5 m keep-out (until 80%, runtime-added) was left at defaults — the fly-by grazes it at 5.08 m and stays clear.

### Final run
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/behind_25m_until_midpoint_flyby/runs/behind_25m_until_midpoint_flyby__behind_margin_m-0.005__check_tol_m-0.001__hold_until_frac-0.5__min_behind_m-25/1`
- `final_run.json` verified to point to this run; `report.json` has `"final": true`; no errors.
- **Solve:** `optimal` (4 iterations), total ΔV ≈ 6.6 mm/s (phasing burns: small retrograde burn at t=0 drifts the chaser forward along a slightly faster orbit, arriving exactly at the hold boundary at the midpoint; crossing at node 47 / 3.18 orbits; final parking burn at 4.93 orbits).

**All checks as printed:**
- `[ok]` `min_behind_until_midpoint`: worst −25.005 m at step 37 (13761 s) (limit −25, tol 0.001) — worst measured excursion vs the requested inequality is 5 mm *inside* it
- `[ok]`
```

`constraint_candidate_template_behind_25m_until_midpoint_flyby.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser holds at least 25 m behind the target (along -T) until the
midpoint of the trajectory, and after the midpoint it goes by the target.

Constraint (convex):
    T(t) = (psi(t) @ s(t))_T <= -(min_behind_m + behind_margin_m)
    for every node t in [0, mid], mid = last node at or before hold_until_frac of the
    horizon (mid = 37 for the 75-node horizon, exactly t = 0.5 * t_f).

"Behind" maps to -T by orbital convention (r4). The half-space T <= -25 m is convex
(linear in the ROE state), so it is enforced exactly (hard) at the nodes; the small
behind_margin_m is a safety margin in the safe direction (the chaser is required to be
slightly further behind than the requested 25 m), per the one-sided-requirement rule.

The "goes by the target after the midpoint" part is enforced by the fixed terminal
state (~100 m ahead of the target, a pass-by) together with this constraint, which
forbids the chaser being ahead of the target before the midpoint: the crossing of the
target's along-track position can only happen after the midpoint. The flyby is
verified by checks in validation_behind_25m_until_midpoint_flyby.py.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_behind = float(p.get("min_behind_m", 25.0))
        margin = float(p.get("behind_margin_m", 0.005))
        until_frac = float(p.get("hold_until_frac", 0.5))
        # Midpoint node: the last node at or before until_frac of the horizon. The
        # boundary node is included in the hold ("until the midpoint" includes it).
        mid = int(np.floor(until_frac * (self.n_time - 1) + 1e-9))
        limit = -(min_behind + margin)
        return [
            {
                "type": "convex",
                "label": "min_behind_until_midpoint",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": 0,
                    "end": mid,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= limit],
            }
        ]

```

`validation_behind_25m_until_midpoint_flyby.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Requirement: the chaser holds at least 25 m behind the target (along -T) until the
midpoint of the trajectory, and after the midpoint it goes by the target.

Checks (same quantity, same frame, same closed window as the constraint):
1. min_behind_until_midpoint (counted): T(t) <= -min_behind_m at every node up to and
   including the midpoint node (last node at or before hold_until_frac of the horizon).
   Tolerance is tiny (solver noise, ~1 mm), per the one-sided-requirement rule.
2. flyby_after_midpoint (counted): the chaser is behind the target at the midpoint
   (T < 0), ahead of it at the end (T > 0, the pass-by), so the first node ahead of the
   target is strictly after the midpoint.
3. flyby_crossing_time (informational): the first coast sample (50 per node interval)
   with T > 0 occurs at or after the midpoint time.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    min_behind = float(p.get("min_behind_m", 25.0))
    tol = float(p.get("check_tol_m", 1e-3))
    until_frac = float(p.get("hold_until_frac", 0.5))
    n = ctx.n_time
    # Same closed window as the constraint: last node at or before the midpoint.
    mid = int(np.floor(until_frac * (n - 1) + 1e-9))
    t_mid = float(ctx.tvec_sec[mid])
    period = ctx.tvec_sec[-1] / 5.0
    T = ctx.pos[:, 1]
    checks = []

    # 1) Hold: at least min_behind m behind the target (T <= -min_behind) at every node
    #    up to and including the midpoint.
    checks.append(threshold_check(
        "min_behind_until_midpoint",
        T,
        limit=-min_behind,
        kind="max",
        tol=tol,
        active=np.arange(0, mid + 1),
        units="m",
        detail=(f"along-track position T must stay <= {-min_behind:g} m (at least {min_behind:g} m "
                f"behind the target) at every node up to and including the midpoint "
                f"(node {mid}, t = {t_mid:.0f} s = {t_mid / period:.2f} orbits)"),
    ))

    # 2) Flyby after the midpoint: behind at the midpoint, ahead at the end.
    ahead = np.flatnonzero(T > 0.0)
    k_ahead = int(ahead[0]) if ahead.size else None
    passed = bool(T[mid] < 0.0 and T[-1] > 0.0 and (k_ahead is None or k_ahead > mid))
    detail = (f"behind the target at the midpoint (T = {T[mid]:.3f} m), ahead at the end "
              f"(T = {T[-1]:.3f} m) -> the chaser goes by the target only after the midpoint")
    if k_ahead is not None:
        detail += (f"; first node ahead of the target: node {k_ahead} "
                   f"(t = {ctx.tvec_sec[k_ahead]:.0f} s = {ctx.tvec_sec[k_ahead] / period:.2f} orbits)")
    checks.append(make_check("flyby_after_midpoint", passed, value=float(T[-1]),
                             worst_index=k_ahead, units="m", detail=detail))

    # 3) Informational: continuous (coast) crossing of the target's along-track position.
    cT = ctx.coast_pos[:, 1]
    ct = ctx.coast_t
    idx = np.flatnonzero(cT > 0.0)
    t_cross = float(ct[int(idx[0])]) if idx.size else None
    passed_cross = t_cross is not None and t_cross >= t_mid - 1e-6
    checks.append(make_check(
        "flyby_crossing_time",
        passed_cross,
        value=t_cross,
        limit=t_mid,
        tol=1e-6,
        units="s",
        informational=True,
        detail=("first coast sample (50 per node interval) ahead of the target (T > 0), against the "
                f"midpoint time t = {t_mid:.0f} s ({t_mid / period:.2f} orbits). Informational: the "
                "requirement is judged at the nodes."),
    ))

    return checks

```

## Run 5

Request:

> Specification: the chaser spacecraft shall dock with the target via a radial approach from directly below, contained within an 8 degree cone half-angle for the last 25% of the trajectory. The approach shall begin at least 25 m below the target and close in gradually, with the chaser reaching the target only at the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 6

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Keep the radial and cross-track offsets within 0.75 m of the along-track axis whenever the chaser is within 20 m of the target, and bring the chaser in to dock with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Could you please plan a trajectory in which the chaser passes the target while staying outside an ellipsoidal keep-out zone centered on the target, with semi-axes of 50 m, 6 m, and 6 m and the long axis tilted 25 degrees from the along-track direction toward the radial direction?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Could you please plan a docking in which the chaser never backs away after it comes inside 55 m of the target, so that the range decreases from each node to the next?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Trajectory planner, we have two debris fragments sitting roughly 15 m ahead of and behind the target along-track, so route the pass to hold at least 10 m from each of them and bring the vehicle to rest 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 11

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Flight, we need the plan to hold a minimum of 38 minutes between burns so the thruster can cool, and to end up 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> During a station-keeping and capture exercise, have the chaser stay within 25 m of the target for the second half of the trajectory, dock with it at the end, and keep relative speed below 6 mm/s over the last third.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Because plume impingement and sensor glare are concerns near the target, the chaser must remain outside a 40 m keep-out sphere around it until the last 15% of the trajectory, after which it should dock inside a 12 degree cone behind the target (around the negative along-track direction), with that approach starting at least 35 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 19

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
