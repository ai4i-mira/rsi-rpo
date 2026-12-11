# Report

2 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 3.58 m

Agent's final message:

```
The scenario is built and run, but it **FAILS**. The final run is marked as the scenario's final run, so the failure is on record.

**Final run:** `scenarios/pass30m_plane10m_late1p5mms/runs/pass30m_plane10m_late1p5mms-eaf2d61d/t-6e1ef8/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass30m_plane10m_late1p5mms-runs-pass30m_plane10m_late1p5mms-ea-fa470bfb56/dashboard.html`
**Solve:** `max_iter` (50 iterations, slack penalties driven to their limit, solver rejecting iterations from the start). Validation: FAIL.

**Checks from the final run:**
- `pass_point_5m`: ok. Worst 0.84 m at step 18 (limit 5 m).
- `out_of_plane_10m`: **FAIL**. Worst |N| = 6.42 m at step 39 (limit 10 m, tol 1e-3). Between nodes the coast also dips to about |N| = 0.13 m (informational).
- `late_dv_budget`: ok. Worst 0.095 mm/s total over the last quarter (limit 1.5 mm/s).
- `scenario_keep_out`: ok. Minimum 29.2 m (limit 5 m).

**Constraint math (RTN, target at origin):**
1. Convex, step k = round(0.25(n−1)): ‖r − (30, 0, 0) m‖ ≤ 5 m.
2. Non-convex, steps round(0.40(n−1)) to round(0.60(n−1)): |N| ≥ 10 m, linearized as 10 − σ·N ≤ 0 with σ = sign(N_ref).
3. Convex, steps round(0.75(n−1)) to end: Σ‖a[t]‖ ≤ 1.5 mm/s.

**Diagnosis (`--diagnose`):** The out-of-plane constraint is the failing one. Alone it does not converge (`max_w`) and still fails its own check. It conflicts with the pass-point constraint (`max_iter`) and with the late-budget constraint (`max_w`). The pass-point and late-budget constraints together solve fine. So the requirement as written looks infeasible or badly conditioned for this solver. The diagnosis does not prove the cause, and I did not sweep parameters to find a feasible setting, as the workflow requires.

**Fix attempts (two runs):**
- Run 1 used `10 − sqrt(N² + 1e-8)`. Its gradient vanishes at N = 0, so the solver stalled from a zero-N warm start. Failed.
- Run 2 used `10 − sign(N_ref)·N`. This keeps both sides allowed and gives the linearization a slope. Failed the same way.

**Assumptions and choices:**
- "30 m above the target" = +R (radial).
- "Last quarter" = steps from 75% of the trajectory to the end.
- "Out of the orbital plane" = |N|, with the R–T plane as the orbital plane.
- Default states kept: initial `[0, -100, 0, 0, 0, 0]`, final `[0, 100, 0, 0, 0, 0]`.
- Tolerances: 1e-3 m for the distance and offset checks, 1e-6 m/s for the delta-v check. Chosen before results and not changed.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass30m_plane10m_late1p5mms/` (constraint, validation, plotting, plot-config, `case_params.json`, README). I did not touch the runtime or templates. Run history is kept; the earlier run `pass30m_plane10m_late1p5mms-eaf2d61d/1` is also there.

**Options if you want a feasible version:** relax the out-of-plane window or offset, or drop the 1.5 mm/s late budget, and re-run. I did not apply either without your approval.
```

`constraint_candidate_template_pass30m_plane10m_late1p5mms.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Constraints (RTN, target at origin, R radial, T along-track, N orbit normal):
  1. pass_point_5m   (convex, one step k_pass): ||r[k_pass] - [R0, 0, 0]|| <= 5 m, R0 = 30 m.
  2. out_of_plane_10m (non-convex, steps k40..k60): |N[t]| >= 10 m, written as 10 - sqrt(N^2) <= 0.
  3. late_dv_budget  (convex, one step k_late): sum_{t >= k_late} ||a[t]|| <= 1.5e-3 m/s.
Step indices come from the fractions in case_params.json: k = round(frac * (n_time - 1)).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


def _step(frac, n_time):
    return int(round(float(frac) * (n_time - 1)))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        k_pass = _step(p.get("pass_frac", 0.25), n)
        k40 = _step(p.get("plane_band_start_frac", 0.40), n)
        k60 = _step(p.get("plane_band_end_frac", 0.60), n)
        k_late = _step(p.get("late_frac", 0.75), n)
        R0 = float(p.get("pass_point_R_m", 30.0))
        r_pass = float(p.get("pass_radius_m", 5.0))
        d_plane = float(p.get("plane_min_offset_m", 10.0))
        dv_budget = float(p.get("late_dv_budget_mps", 1.5e-3))
        point = np.array([R0, 0.0, 0.0])

        return [
            {
                # Convex: inside a ball of radius r_pass around the point (R0, 0, 0) at step k_pass.
                "type": "convex",
                "label": "pass_point_5m",
                "trigger_condition": {"type": "indices", "indices": [k_pass]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - point) <= r_pass
                ],
            },
            {
                # Non-convex: outside the slab |N| < d_plane. h = d_plane - |N| > 0 is violated.
                # |N| has zero gradient at N = 0, which stalls the SCP from a zero-N reference, so the
                # linearization uses the side of the reference iterate: h = d_plane - sigma * N with
                # sigma = sign(N_ref) (+1 at N_ref = 0). Both sides stay allowed; h equals d_plane - |N|
                # at every iterate that sits on a side.
                "type": "non-convex",
                "label": "out_of_plane_10m",
                "trigger_condition": {"type": "time_window_idx", "start": k40, "end": k60, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: d_plane - jnp.where(
                    (psi_row @ z_row[:self.nx])[2] >= 0.0, 1.0, -1.0) * (psi_row @ z_row[:self.nx])[2],
            },
            {
                # Convex: total impulsive delta-v over steps k_late..end is at most dv_budget.
                # Added once, at the single trigger step k_late, and summed over the window.
                "type": "convex",
                "label": "late_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [k_late]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[i]) for i in range(k_late, n)) <= dv_budget
                ],
            },
        ]

```

`validation_pass30m_plane10m_late1p5mms.py`:

```python
"""Validation: one check per requested constraint, on the same quantity and steps the solver used."""
import numpy as np

from validation_tools import make_check, threshold_check


def _step(frac, n_time):
    return int(round(float(frac) * (n_time - 1)))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    k_pass = _step(p.get("pass_frac", 0.25), n)
    k40 = _step(p.get("plane_band_start_frac", 0.40), n)
    k60 = _step(p.get("plane_band_end_frac", 0.60), n)
    k_late = _step(p.get("late_frac", 0.75), n)
    R0 = float(p.get("pass_point_R_m", 30.0))
    r_pass = float(p.get("pass_radius_m", 5.0))
    d_plane = float(p.get("plane_min_offset_m", 10.0))
    dv_budget = float(p.get("late_dv_budget_mps", 1.5e-3))
    tol_m = 1e-3
    tol_dv = 1e-6  # m/s (1e-3 mm/s)

    # 1. Distance from the point (R0, 0, 0) at the pass step, <= r_pass.
    dist_to_point = np.linalg.norm(ctx.pos - np.array([R0, 0.0, 0.0]), axis=1)
    checks.append(threshold_check("pass_point_5m", dist_to_point, r_pass, kind="max", tol=tol_m,
                                  active=np.array([k_pass]), units="m"))

    # 2. |N| (out of the orbital plane) >= d_plane over the band, both sides allowed.
    abs_n = np.abs(ctx.pos[:, 2])
    checks.append(threshold_check("out_of_plane_10m", abs_n, d_plane, kind="min", tol=tol_m,
                                  active=np.arange(k40, k60 + 1), units="m"))

    # 3. Total impulsive delta-v from k_late to the end, <= dv_budget.
    total_late = float(np.sum(np.linalg.norm(ctx.a[k_late:], axis=1)))
    passed = total_late <= dv_budget + tol_dv
    checks.append(make_check("late_dv_budget", passed, value=total_late, limit=dv_budget, tol=tol_dv,
                             worst_index=k_late, units="m/s",
                             detail="sum of ||a[t]|| over steps k_late..end"))

    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

- T08 (delta-v budget): missed by 0.081 mm/s

Agent's final message:

```
The new scenario `pass_by_slow_mid_budget` passes all its checks on the first solve, and I've marked that run as final.

**Result:** validation PASS, solver status `optimal_inaccurate` (one SCP iteration). The run folder is `OCP Gen Results/rpod-constraint-integration/scenarios/pass_by_slow_mid_budget/runs/pass_by_slow_mid_budget-d5435f80/t-ce2f47/`, and the dashboard is under `OCP Gen Results/rpod-constraint-integration/dashboards/`.

| Check | Result | Limit |
|---|---|---|
| `mid_third_speed` (nodes 25–50) | 5.0 mm/s worst | ≤ 5 mm/s |
| `first_half_dv_budget` (burns at nodes 0–36) | 1.5 mm/s | ≤ 1.5 mm/s |
| `last_quarter_no_burn` (nodes 56–74) | 8e-11 m/s | 0 (tol 1e-6 m/s) |
| `passes_target` | along-track −100 m → +100 m, one crossing | sign change |
| `scenario_keep_out` (runtime, unchanged) | 20.1 m minimum | ≥ 5 m to 80% |
| `mid_third_speed_coast` (informational) | 5.0 mm/s peak between nodes | ≤ 5 mm/s |

**Choices I made (no one was available to ask):**
- **Middle third** is nodes 25–50 (`n//3` to `2n//3`), and the speed limit is applied at those nodes as a convex constraint.
- **First half** is burns at nodes 0–36 (`n//2 = 37` excluded). Their summed Δv is one convex constraint, so the budget is enforced in the solver, not just checked afterward.
- **Last quarter** is nodes 56 onward (`3n//4`), where burns are fixed to zero by equality constraints.
- **Passing** keeps the default terminal state `[0, 100, 0, 0, 0, 0]` ROE, since the start is at −100 m along-track. The pass is confirmed by a validation check, not a solver constraint.
- **Tolerances** are 1e-6 m/s on all checks, chosen before the run.

**Things to know:**
- The solver reports `optimal_inaccurate`, and cvxpy warned that the solution may be inaccurate. The runner accepts that status and the checks all pass, but treat the numbers with that caveat.
- The speed and Δv constraints are active at their limits, so the solution sits exactly on them.
- Total Δv is about 124 mm/s. Most of it comes between roughly 3.3 and 3.7 orbits, after the middle third and before the burn-free last quarter. The three requirements don't restrict that stretch, so the cost of the pass lands there.
- The pass goes about 20–25 m radially below the target, not through it.

I did not use git, and nothing is committed. The scenario files are under `OCP Gen Results/` in the worktree, and the runtime code and skill templates are untouched.
```

`constraint_candidate_template_pass_by_slow_mid_budget.py`:

```python
"""Scenario SCP file: pass-by with a slow middle third, a first-half delta-v budget and a burn-free last quarter.

Constraints (all convex, enforced at the nodes):
  1. mid_third_speed: ||v_rtn[t]|| <= mid_max_speed_mps for t in [mid_window_start_idx, mid_window_end_idx]
  2. first_half_dv_budget: sum_{k < first_half_end_idx} ||a[k]|| <= first_half_dv_budget_mps
     (a single constraint, written on the first node, so the sum is over the whole first half)
  3. last_quarter_no_burn: a[t] == 0 for t in [last_quarter_start_idx, n_time - 1]
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        mid0 = int(p["mid_window_start_idx"])
        mid1 = int(p["mid_window_end_idx"])
        v_max = float(p["mid_max_speed_mps"])
        half_end = int(p["first_half_end_idx"])
        dv_budget = float(p["first_half_dv_budget_mps"])
        quarter0 = int(p["last_quarter_start_idx"])
        n = self.n_time

        return [
            {
                "type": "convex",
                "label": "mid_third_speed",
                "trigger_condition": {"type": "time_window_idx", "start": mid0, "end": mid1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6]) <= v_max],
            },
            {
                # Sum over all first-half burns, written once (on the first node) as a single constraint.
                "type": "convex",
                "label": "first_half_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[k]) for k in range(half_end)) <= dv_budget
                ],
            },
            {
                "type": "convex",
                "label": "last_quarter_no_burn",
                "trigger_condition": {"type": "time_window_idx", "start": quarter0, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_pass_by_slow_mid_budget.py`:

```python
"""Validation for pass_by_slow_mid_budget: one check per requirement, plus the pass itself.

Checks counted toward PASS/FAIL:
  mid_third_speed          max ||v_rtn|| over nodes in the middle third <= 5 mm/s
  first_half_dv_budget     sum ||a_k|| over k < first_half_end_idx <= 1.5 mm/s
  last_quarter_no_burn     max ||a_t|| over the last quarter <= tol (no thrust)
  passes_target            along-track T changes sign from negative to positive (node or coast)

Informational (reported, not counted):
  mid_third_speed_coast    max relative speed between nodes in the middle third (coast samples)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    mid0 = int(p["mid_window_start_idx"])
    mid1 = int(p["mid_window_end_idx"])
    v_max = float(p["mid_max_speed_mps"])
    half_end = int(p["first_half_end_idx"])
    dv_budget = float(p["first_half_dv_budget_mps"])
    quarter0 = int(p["last_quarter_start_idx"])
    speed_tol = float(p["speed_check_tol_mps"])
    dv_tol = float(p["dv_check_tol_mps"])
    burn_tol = float(p["no_burn_check_tol_mps"])

    # 1. Relative speed at the nodes of the middle third (same quantity as the constraint).
    mid_idx = np.arange(mid0, mid1 + 1)
    speed_nodes = np.linalg.norm(ctx.vel, axis=1)
    checks.append(threshold_check("mid_third_speed", speed_nodes, v_max, kind="max", tol=speed_tol,
                                  active=mid_idx, units="m/s"))

    # 2. Total delta-v of the first half: sum of burn magnitudes over the first-half nodes.
    first_idx = np.arange(0, half_end)
    dv_first = float(np.sum(np.linalg.norm(ctx.a[first_idx], axis=1)))
    checks.append(make_check("first_half_dv_budget", passed=dv_first <= dv_budget + dv_tol,
                             value=dv_first, limit=dv_budget, tol=dv_tol, units="m/s",
                             detail=f"total delta-v over nodes 0..{half_end - 1}"))

    # 3. No thrust in the last quarter.
    last_idx = np.arange(quarter0, ctx.n_time)
    burn_all = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check("last_quarter_no_burn", burn_all, 0.0, kind="max", tol=burn_tol,
                                  active=last_idx, units="m/s"))

    # 4. The chaser passes the target: its along-track position goes from negative to positive.
    t_nodes = np.asarray(ctx.pos[:, 1], dtype=float)
    t_coast = np.asarray(ctx.coast_pos[:, 1], dtype=float) if getattr(ctx, "coast_pos", None) is not None else t_nodes
    seq = np.concatenate([t_coast, t_nodes[-1:]])
    crossings = np.where((seq[:-1] < 0.0) & (seq[1:] >= 0.0))[0]
    passed = bool(len(crossings) > 0 and t_nodes[0] < 0.0 and t_nodes[-1] > 0.0)
    detail = (f"along-track T: start {t_nodes[0]:.1f} m, end {t_nodes[-1]:.1f} m; "
              f"{len(crossings)} negative-to-positive crossing(s)")
    checks.append(make_check("passes_target", passed=passed, value=float(t_nodes[-1]), limit=0.0,
                             units="m", detail=detail))

    # Informational: relative speed on the coast between nodes inside the middle third.
    if getattr(ctx, "coast_vel", None) is not None and len(ctx.coast_vel) > 0:
        cv = np.linalg.norm(np.asarray(ctx.coast_vel, dtype=float), axis=1)
        per_node = int(round((len(cv) - 1) / max(ctx.n_time - 1, 1)))
        i0 = min(mid0 * per_node, len(cv) - 1)
        i1 = min(mid1 * per_node, len(cv) - 1)
        window = cv[i0:i1 + 1]
        peak = float(window.max()) if window.size else float("nan")
        checks.append(make_check("mid_third_speed_coast", passed=peak <= v_max + speed_tol, value=peak,
                                 limit=v_max, tol=speed_tol, units="m/s", informational=True,
                                 detail="peak relative speed on the coast between middle-third nodes"))

    return checks

```

## Run 3

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario solved to optimal and passes validation on the first run. It is marked as the final run.

**Result: PASS** (`rear_dock_cone15_plume30`, run `rear_dock_cone15_plume30-d61529d3/1`, final)

| Check | Worst value | Limit | Status |
|---|---|---|---|
| `approach_cone_last_orbit` | 1.9e-7 m, step 73 | 0 (tol 1 mm) | ok |
| `cone_entry_standoff` | 20.0 m behind, step 59 | ≥ 20 m (tol 1 mm) | ok |
| `no_away_burn_within_plume_radius` | −4e-9 m/s, step 53 | ≤ 0 (tol 0.1 mm/s); 22 nodes inside 30 m | ok |
| `scenario_keep_out` (runtime) | 20.3 m, step 59 | ≥ 5 m | ok |
| `docks_at_end_not_early` (runtime) | 0 early nodes | — | ok |

The solver reported `optimal (14 iter)`. CVXPY also printed "Solution may be inaccurate", which I did not investigate further. The check results above are the authoritative outcome.

**What I built** (in `OCP Gen Results/rpod-constraint-integration/scenarios/rear_dock_cone15_plume30/`):
- **Approach cone, last orbit (convex):** for nodes from 80% of the horizon to the end, `sqrt(R² + N²) ≤ tan(15°) · (−T)`. The apex is at the target and the axis is −T, i.e. behind the target.
- **Entry standoff (convex):** at the first cone node, the chaser is at least 20 m behind along −T.
- **Plume rule (non-convex):** at each burn node with 0.01 m < |r| ≤ 30 m, the burn's component away from the target, `a·r/|r|`, must be ≤ 0. Burns within 0.01 m of the target are exempt as the contact burn.

**Assumptions and choices:**
- "Behind" means along −T, so the start state is the default `[0, −100, 0, 0, 0, 0]`.
- Docking means `default_final_state_roe = [0, 0, 0, 0, 0, 0]`. This is the one default I changed.
- "Last orbit" means nodes from 80% of the horizon to the end, since the horizon is five orbits.
- Cone entry is the first node of that window.
- The contact-burn exemption uses a 0.01 m radius, matching the runtime's 1 cm docking test.
- Validation tolerances were fixed before solving: 1 mm for the cone and standoff, 0.1 mm/s for the plume component.
- The plume check runs over all nodes, including the last one, which is slightly stricter than the solver's constraint rows.
- The plume constraint is enforced by the solver softly, so a validation pass depends on the solver's slack being small. Here it is ~1e-9 m/s.

**Not done:** I did not commit anything, and I did not read the runtime code. Git was not used, and I did not inspect the dashboard HTML. The dashboard path is in the run output above.
```

`constraint_candidate_template_rear_dock_cone15_plume30.py`:

```python
"""Scenario SCP file: rear docking inside a last-orbit approach cone, with a plume rule.

Frames: psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot], target at the origin.
Burn a[t] is applied at node t, from the chaser position r_t = (psi[t] @ s[t])[:3]
(a burn does not move the chaser, so this is also the position at burn time).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cone_half = float(p.get("cone_half_angle_deg", 15.0))
        tan_cone = float(np.tan(np.deg2rad(cone_half)))
        standoff = float(p.get("entry_standoff_m", 20.0))
        plume_r = float(p.get("plume_radius_m", 30.0))
        contact_r = float(p.get("contact_radius_m", 0.01))
        # Last orbit of the 5-orbit horizon: nodes from 80% of the trajectory to the end.
        start = int(round(float(p.get("last_orbit_start_frac", 0.8)) * (self.n_time - 1)))
        nx = self.nx

        def rtn(t):
            return self.psi[t] @ self.s[t]

        def plume_row(z_row, psi_row):
            # z_row = [state (nx) | action (3)]; burn component directed away from the target (m/s).
            x = psi_row @ z_row[:nx]
            r = x[:3]
            rn = jnp.sqrt(jnp.sum(r ** 2) + 1e-8)
            a = z_row[nx:nx + 3]
            away = jnp.dot(a, r) / rn
            in_zone = (rn <= plume_r) & (rn > contact_r)  # contact burn at the target is exempt
            return jnp.where(in_zone, away, -1.0)

        return [
            {
                # Approach cone, apex at the target, axis -T: sqrt(R^2 + N^2) <= tan(15 deg) * (-T).
                "type": "convex",
                "label": "approach_cone_last_orbit",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 1,
                                      "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm(cp.hstack([rtn(t)[0], rtn(t)[2]])) <= tan_cone * (-rtn(t)[1])
                ],
            },
            {
                # Chaser is at least `standoff` m behind the target (along -T) when it enters the cone.
                "type": "convex",
                "label": "cone_entry_standoff",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [-rtn(t)[1] >= standoff],
            },
            {
                # No burn with a component away from the target while within plume_radius_m.
                # Non-convex (bilinear in burn and position, active only inside the radius).
                "type": "non-convex",
                "label": "no_away_burn_within_plume_radius",
                "trigger_condition": {"type": "always"},
                "coast": False,
                "row_func": plume_row,
            },
        ]

```

`validation_rear_dock_cone15_plume30.py`:

```python
"""Validation for rear_dock_cone15_plume30: one check per requested constraint."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    pos = np.asarray(ctx.pos, dtype=float)
    a = np.asarray(ctx.a, dtype=float)

    cone_half = float(p.get("cone_half_angle_deg", 15.0))
    tan_cone = float(np.tan(np.deg2rad(cone_half)))
    standoff = float(p.get("entry_standoff_m", 20.0))
    plume_r = float(p.get("plume_radius_m", 30.0))
    contact_r = float(p.get("contact_radius_m", 0.01))
    start = int(round(float(p.get("last_orbit_start_frac", 0.8)) * (n - 1)))
    cone_tol = float(p.get("cone_tol_m", 1e-3))
    standoff_tol = float(p.get("standoff_tol_m", 1e-3))
    plume_tol = float(p.get("plume_tol_mps", 1e-4))

    checks = []

    # 1. Approach cone over the last orbit: sqrt(R^2 + N^2) - tan(half) * (-T) <= tol  [m].
    win = pos[start:]
    h_cone = np.sqrt(win[:, 0] ** 2 + win[:, 2] ** 2) - tan_cone * (-win[:, 1])
    k = int(np.argmax(h_cone))
    worst_cone = float(h_cone[k])
    checks.append(make_check(
        "approach_cone_last_orbit", worst_cone <= cone_tol, value=worst_cone, limit=0.0, tol=cone_tol,
        worst_index=start + k, units="m",
        detail=f"cone half-angle {cone_half:g} deg about -T, nodes {start}..{n - 1}",
    ))

    # 2. Entry standoff: at the first cone node the chaser is >= standoff m behind (-T).
    behind = float(-pos[start, 1])
    checks.append(make_check(
        "cone_entry_standoff", behind >= standoff - standoff_tol, value=behind, limit=standoff,
        tol=standoff_tol, worst_index=start, units="m",
        detail="along-track distance behind the target at the cone entry node",
    ))

    # 3. Plume rule: at every node within plume_radius_m (but not at the contact point), the burn's
    #    component away from the target, a . r / |r|, must be <= tol [m/s]. Contact burns exempt.
    rn = np.linalg.norm(pos, axis=1)
    active = (rn <= plume_r) & (rn > contact_r)
    away = np.sum(a * pos, axis=1) / np.maximum(rn, 1e-12)
    idx = np.flatnonzero(active)
    if idx.size:
        j = idx[int(np.argmax(away[idx]))]
        worst_plume = float(away[j])
        passed = worst_plume <= plume_tol
        worst_i = int(j)
    else:
        worst_plume, passed, worst_i = 0.0, True, None
    checks.append(make_check(
        "no_away_burn_within_plume_radius", passed, value=worst_plume, limit=0.0, tol=plume_tol,
        worst_index=worst_i, units="m/s",
        detail=f"{idx.size} node(s) within {plume_r:g} m (contact burns within {contact_r:g} m exempt)",
    ))

    return checks

```

## Run 4

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario solved to optimal and passes all of its checks on the first run. It is marked as the final run.

**Result** (`OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_24min_end_10m_behind/`)
- Final run: `runs/thruster_cooldown_24min_end_10m_behind-caa042ab/t-46250d`, validation PASS, 18 SCP iterations.
- `burn_cooldown_gap`: the shortest gap between real burns is 24.80 min (limit 24).
- `end_10m_behind`: the along-track position at the final node is -10.0000 m (limit -10 m, tolerance 0.1 m).
- `scenario_keep_out`: closest approach at the checked nodes is 21.43 m (limit 5 m).
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_24min_end_10m_behind-runs-thruster_cooldown_2-d8dc598836/dashboard.html`

**Decisions I made without asking**
- **Cooldown implementation.** A "fire, then wait 24 min" rule couples burns at different time steps. The convex solver cannot express that exactly. I restricted burns to every fourth node, where the step is about 6.2 min, so any two burns are at least 24.8 min apart. Thrust is forced to zero on the other nodes. This is a sufficient restriction, not the exact feasible set, so the solution may be more constrained than the requirement strictly needs. The validator checks the true gap between actual burns, not the grid.
- **Grid anchor.** I anchored the grid at node 0 so the last burn still affects the final state. Burns at the last node have no effect on the end state.
- **Burn threshold.** A node counts as a burn if its delta-v exceeds 1e-5 m/s (0.01 mm/s).
- **End state.** "10 m behind" is the -10 m along-track hold, so I set `default_final_state_roe` to `[0, -10, 0, 0, 0, 0]`. The initial state stays at the default `[0, -100, 0, 0, 0, 0]`.
- **Keep-out.** I left the scenario-wide keep-out unchanged.

I ran only the one scenario solve, so I did not run `--diagnose` or any variants. The run is recorded in its folder and was not overwritten. I did not use git.
```

`constraint_candidate_template_thruster_cooldown_24min_end_10m_behind.py`:

```python
"""Scenario SCP file: thruster cooldown (24 min between burns).

Cooldown is a coupling between burns at different nodes, which the convex SCP cannot express
exactly (it would need binary variables). Implemented here as a sufficient burn grid: burns are
allowed only at nodes spaced by `stride` nodes, where stride = ceil(cooldown / dt), so any two
burns are at least `cooldown` apart. The grid is anchored at node 0 so the last burn can still
act on the terminal state. Off-grid nodes are forced to zero thrust. Validation checks the real
requirement (time between actual burns) independently of the grid.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = float(p.get("cooldown_min", 24.0)) * 60.0
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        stride = int(np.ceil(cooldown_s / dt - 1e-9))
        off_grid = [int(t) for t in range(self.n_time) if t % stride != 0]
        return [
            {
                "type": "convex",
                "label": "burn_cooldown_grid",
                "trigger_condition": {"type": "indices", "indices": off_grid},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_thruster_cooldown_24min_end_10m_behind.py`:

```python
"""Validation: 24 min minimum time between burns, and the end state 10 m behind the target."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown_min = float(p.get("cooldown_min", 24.0))
    eps = float(p.get("burn_threshold_mps", 1e-5))
    end_m = float(p.get("end_along_track_m", -10.0))
    end_tol = float(p.get("end_tol_m", 0.1))

    checks = []

    # A burn is any node with thrust above the threshold; the gap is the time since the previous burn.
    mag = np.linalg.norm(ctx.a, axis=1)
    burns = np.where(mag > eps)[0]
    if len(burns) < 2:
        checks.append(make_check("burn_cooldown_gap", True, value=None, limit=cooldown_min, units="min",
                                 detail=f"{len(burns)} burn(s); no pair of burns to check"))
    else:
        gaps_min = np.full(ctx.n_time, np.inf)
        gaps_min[burns[1:]] = np.diff(ctx.tvec_sec[burns]) / 60.0
        checks.append(threshold_check("burn_cooldown_gap", gaps_min, cooldown_min, kind="min", tol=1e-3,
                                      active=burns[1:], units="min"))

    # End state: along-track position 10 m behind the target (T = -10 m), at the final node.
    end_T = float(ctx.rtn[-1, 1])
    err = abs(end_T - end_m)
    checks.append(make_check("end_10m_behind", err <= end_tol, value=end_T, limit=end_m, tol=end_tol,
                             worst_index=ctx.n_time - 1, units="m",
                             detail=f"along-track at final node {end_T:.4f} m vs {end_m:g} m (+/- {end_tol:g} m)"))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is created, solved, and validated: **PASS**. The run is marked final.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/waypoint_midpoint_pass/`
**Final run:** `runs/waypoint_midpoint_pass-283c0874/t-ebaef9/` (tag `waypoint-midpoint-v1`)
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/waypoint_midpoint_pass-runs-waypoint_midpoint_pass-283c0874-t-ebaef9/dashboard.html`

**Constraint (convex, active only at the midpoint node k = round(0.5·(n_time−1)) = 37):**
- With RTN position r = (psi[k]·s[k])[0:3] and waypoint P = (R, T, N) = (−10, −20, 0) m, require ‖r − P‖ ≤ 1 m.
- I read "below" as −R and "behind" as −T. The default start is 100 m along −T, so −T is behind.

**Checks (as printed by the runner):**
- `solve: optimal (9 iter)`, `validation: PASS`
- `[ok] waypoint_midpoint_within_1m`: worst 0.999993 m at step 37 (limit 1 m, tol 1 mm)
- `[ok] passes_target_after_waypoint`: T crosses from behind to ahead at node 41, range there 5.07 m
- `[ok] scenario_keep_out`: worst 5.035 m at step 45 (limit 5 m)
- `[info] scenario_keep_out_between_nodes`: 0.00127 m inside the 5 m zone on the coast between nodes. This is informational only and does not count toward PASS/FAIL.

**Choices and assumptions:**
- Parameters are in `case_params.json`: waypoint R, T, N, the midpoint fraction (0.5), radius (1 m), and check tolerance (1 mm).
- `initial_state_roe` is the default `[0, −100, 0, 0, 0, 0]`.
- `default_final_state_roe` is the default `[0, 100, 0, 0, 0, 0]`. The chaser ends 100 m ahead along T, which is the pass-by. I did not change it.
- The scenario-wide 5 m keep-out is untouched.
- I added a validation-only check, `passes_target_after_waypoint`, to make "passes by the target" explicit. It requires T to change sign from behind to ahead after the waypoint.
- The solution's closest node to the target on the pass is about 5.07 m, right at the scenario-wide keep-out limit. The chaser passes by the target without entering the keep-out zone.

No existing scenarios, runtime code or templates were modified. Run history is kept under `runs/`.
```

`constraint_candidate_template_waypoint_midpoint_pass.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: at the midpoint of the trajectory the chaser is within 1 m of the point
P = 20 m behind the target (-T) and 10 m below it (-R), then passes by the target.

RTN frame: R radial (away from Earth), T along-track, N orbit normal; target at the origin.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def waypoint_rtn(p):
    """Waypoint position in RTN [m]: R = -10 (below), T = -20 (behind), N = 0."""
    return np.array([float(p.get("waypoint_R_m", -10.0)),
                     float(p.get("waypoint_T_m", -20.0)),
                     float(p.get("waypoint_N_m", 0.0))], dtype=float)


def waypoint_index(n_time, p):
    """Node index of the trajectory midpoint."""
    return int(round(float(p.get("waypoint_frac", 0.5)) * (n_time - 1)))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        P = waypoint_rtn(p)
        radius = float(p.get("waypoint_radius_m", 1.0))
        k = waypoint_index(self.n_time, p)
        return [
            {
                # Convex: the RTN position at node k lies in a ball of radius r around P.
                # ||r[k] - P|| <= r   (enforced exactly at the node)
                "type": "convex",
                "label": "waypoint_midpoint_within_1m",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - P) <= radius],
            },
        ]

```

`validation_waypoint_midpoint_pass.py`:

```python
"""Validation for the midpoint waypoint scenario.

Checks:
  1. waypoint_midpoint_within_1m: distance from the RTN position to P at the midpoint node <= 1 m (+ tol).
  2. passes_target_after_waypoint: the along-track coordinate T changes sign from negative (behind)
     to non-negative (ahead) after the waypoint, i.e. the chaser passes the target.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _waypoint_rtn(p):
    return np.array([float(p.get("waypoint_R_m", -10.0)),
                     float(p.get("waypoint_T_m", -20.0)),
                     float(p.get("waypoint_N_m", 0.0))], dtype=float)


def _waypoint_index(n_time, p):
    return int(round(float(p.get("waypoint_frac", 0.5)) * (n_time - 1)))


def run_all_validations(ctx):
    p = ctx.params
    P = _waypoint_rtn(p)
    radius = float(p.get("waypoint_radius_m", 1.0))
    tol = float(p.get("waypoint_check_tol_m", 1e-3))
    k = _waypoint_index(ctx.n_time, p)
    checks = []

    dist = np.linalg.norm(ctx.pos - P, axis=1)
    checks.append(threshold_check("waypoint_midpoint_within_1m", dist, radius, kind="max",
                                  tol=tol, active=np.array([k]), units="m"))

    # Pass-by: find the first node after the waypoint where T has crossed from behind to ahead.
    T = ctx.pos[:, 1]
    crossing = None
    for j in range(k + 1, ctx.n_time):
        if T[j - 1] < 0.0 <= T[j]:
            crossing = j
            break
    if crossing is None:
        checks.append(make_check("passes_target_after_waypoint", False,
                                 detail="along-track T never changes from behind to ahead after the waypoint"))
    else:
        r_cross = float(np.linalg.norm(ctx.pos[crossing]))
        checks.append(make_check("passes_target_after_waypoint", True, value=r_cross, units="m",
                                 worst_index=crossing,
                                 detail=f"T crosses from behind to ahead at node {crossing}; range there {r_cross:.2f} m"))
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 11

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 16

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 19

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
