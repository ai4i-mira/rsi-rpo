# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done. The scenario ran in the foreground and **passed on the first solve** (solver status `optimal`, validation `PASS` → exit code 0 per `run_scenario.py:608`).

## Result: `nadir_approach_dock` — PASS

**Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/nadir_approach_dock/runs/nadir_approach_dock__params-c262feccf2/1` (solve: optimal, 2 SCP iterations; total Δv: 28.7 mm/s; final state: pos ≈ 1.2e-7 m, vel ≈ 2.3e-8 m/s → docked at the final node)

| Check (nodes 67–74 = final approach, contact at node 74) | Result |
|---|---|
| Approach start ≥ 6 m below target (node 67, 43.4 min before contact) | **6.000 m** below, exactly on the 10° cone wall |
| Within 10° of local vertical, start → contact | worst margin 2.7e-7 m (on the cone wall at 67/70/71/72, well inside) |
| Relative speed < 18 cm/min (= 3 mm/s) | worst 3.000 mm/s at node 69 (active at the limit) |
| No early docking (range ≥ 1.5 cm, nodes 68–72) | worst 13.8 cm at node 72 |
| Auto: scenario keep-out ≥ 5 m to node 59; `docks_at_end_not_early` | 64.2 m worst; 0 early-dock nodes |

The approach is a genuine slow crawl: 6 m below at node 67 → 3.9 m → 2.2 m → 1.05 m → 0.44 m → 0.14 m → at the target at 73 (0.36 mm/s) → a 0.36 mm/s final burn zeros it at node 74.

## Defaults chosen (and why)
- **Contact = dock at the final node** (74): `default_final_state_roe = 0`, since "dock" means reaching and staying at the target at mission end.
- **Local vertical / nadir:** RTN radial axis; the repo's RTN frame has R positive outward (zenith), so "below the target" = **−R**.
- **Approach start = node 67 = 43.4 min before contact** — the node closest to exactly 45 min (grid step is 372 s; node 66 would be 49.6 min). "About 45 minutes" is satisfied.
- **"Within 10 degrees of the local vertical"** = position inside a 10° cone about the nadir axis: `√(T²+N²) ≤ tan(10°)·(−R)` — convex, enforced exactly by SCP.
- **Speed** = RTN relative velocity norm ≤ 18 cm/min = 3 mm/s = 0.003 m/s.
- **Initial state** = template default: 100 m along-track behind, at rest (leaves the pre-approach phasing free).
- **Auxiliary constraint:** 1.505 cm keep-out from the target at nodes 68–72. The cone and speed limit both contain the target, so without it the solver could dock early and wait, trivially satisfying both; the keep-out (ending at `n_time−3`, leaving the final coast free) forces the approach to actually fly its window. Feasibility was verified a priori with a convex SOCP on the repo dynamics before running.
- Runtime scenario-wide keep-out (≥ 5 m to node 59) kept at defaults, as instructed.

## Files (scenario created from templates, no existing scenario used)
`OCP Gen Results/rpod-constraint-integration/scenarios/nadir_approach_dock/`
- `constraint_candidate_template_nadir_approach_dock.py` — 4 constraints (`approach_cone`, `approach_standoff`, `approach_speed`, `late_keep_out`)
- `validation_nadir_approach_dock.py` — one check per constraint, same quantities/windows
- `plotting_nadir_approach_dock.
```

`constraint_candidate_template_nadir_approach_dock.py`:

```python
"""Scenario SCP file: nadir approach and dock.

The chaser starts 100 m along-track behind the target (template default), phases freely, then
starts its final approach at least 6 m below the target (nadir) about 45 minutes before the end
of the horizon, and crawls in along the local vertical -- within 10 degrees of nadir and at a
relative speed under 18 cm/min (3 mm/s) -- until it docks at the target at the final node.

Constraints
-----------
approach_cone      (convex)     off-axis distance <= tan(10 deg) * range below the target
                                (position inside a 10-degree cone about the local vertical, nadir
                                side) at every node of the final-approach window
approach_standoff  (convex)     at least 6 m below the target (R <= -6 m) at the approach-start
                                node (the node closest to 45 minutes before contact)
approach_speed     (convex)     relative speed <= 18 cm/min (3 mm/s) at every node of the
                                final-approach window
late_keep_out      (non-convex) stay outside a 1.505-cm sphere about the target from the node
                                after the approach start until node n_time - 3.  The cone and the
                                speed limit both contain the target itself, so without this the
                                chaser could dock early and wait (trivially satisfying them).
                                Ending the keep-out at n_time - 3 leaves the final coast into the
                                target free, as required for impulsive-burn docking.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        lead_min = float(p.get("approach_lead_time_min", 45.0))
        half_angle_deg = float(p.get("approach_cone_half_angle_deg", 10.0))
        standoff_m = float(p.get("approach_start_standoff_m", 6.0))
        vmax_mps = float(p.get("approach_max_speed_mps", 0.003))
        late_koz_m = float(p.get("late_keep_out_radius_m", 0.01505))

        # First node of the final approach: the node closest to (end of horizon - lead time).
        tvec = np.asarray(self.tvec_sec, dtype=float)
        t_target = tvec[-1] - lead_min * 60.0
        i0 = int(np.argmin(np.abs(tvec - t_target)))
        i_end = self.n_time - 1
        tan_half = np.tan(np.deg2rad(half_angle_deg))

        approach_window = {"type": "time_window_idx", "start": i0, "end": i_end, "end_inclusive": True}
        late_window = {"type": "time_window_idx", "start": i0 + 1, "end": self.n_time - 3, "end_inclusive": True}

        candidates = [
            {
                # Within 10 degrees of the local vertical (nadir) during the final approach.
                # psi @ s is the RTN state: [R, T, N, vR, vT, vN]; R > 0 is zenith, so "below
                # the target" is R < 0 and the cone opens toward -R.
                "type": "convex",
                "label": "approach_cone",
                "trigger_condition": approach_window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3]) <= tan_half * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                # The final approach starts at least 6 m below the target.
                "type": "convex",
                "label": "approach_standoff",
                "trigger_condition": {"type": "indices", "indices": [i0]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[0] <= -standoff_m
                ],
            },
            {
                # Relative speed under 18 cm/min (3 mm/s) during the final approach.
                "type": "convex",
                "label": "approach_speed",
                "trigger_condition": approach_window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:6]) <= vmax_mps
                ],
            },
            {
                # Not yet docked: keep 1.505 cm or more from the target until node n_time - 3.
                # The constraint is on the node state (pre-burn), like the validator's check, and
                # its window ends before the last two nodes so the final approach coast is free.
                "type": "non-convex",
                "label": "late_keep_out",
                "trigger_condition": late_window,
                "row_func": lambda z_row, psi_row: late_koz_m - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8
                ),
            },
        ]
        return candidates

```

`validation_nadir_approach_dock.py`:

```python
"""Validation for the nadir approach and dock scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

Checks (each on the same node quantity the SCP constraint constrains):
    approach_start_at_least_6m_below   - R(n_i0) <= -6 m, i.e. at least 6 m below the target
                                         (nadir) at the final-approach start node i0
    within_10deg_of_local_vertical     - off-axis distance <= tan(10 deg) * below at every node
                                         of the final-approach window (i0 .. n_time-1)
    relative_speed_under_18cm_per_min  - |v| <= 18 cm/min = 3 mm/s at every node of the window
    late_keep_out_no_early_dock        - range >= 1.5 cm from i0+1 to n_time-3, so the final
                                         approach is actually flown instead of docking early
"""
import numpy as np

from validation_tools import threshold_check


def _approach_start_idx(tvec_sec, lead_min):
    """First node of the final approach: the node closest to (end of horizon - lead time)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    t_target = tvec[-1] - float(lead_min) * 60.0
    return int(np.argmin(np.abs(tvec - t_target)))


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    lead_min = float(p.get("approach_lead_time_min", 45.0))
    half_angle_deg = float(p.get("approach_cone_half_angle_deg", 10.0))
    standoff_m = float(p.get("approach_start_standoff_m", 6.0))
    vmax_mps = float(p.get("approach_max_speed_mps", 0.003))
    late_koz_m = float(p.get("late_keep_out_radius_m", 0.01505))

    tvec = ctx.tvec_sec
    i0 = _approach_start_idx(tvec, lead_min)
    i_end = ctx.n_time - 1
    window = np.arange(i0, i_end + 1)
    lead_min_actual = (tvec[-1] - tvec[i0]) / 60.0

    pos = np.asarray(ctx.pos, dtype=float)
    below = -pos[:, 0]  # > 0 on the nadir (below-target) side; R > 0 is zenith
    speed = np.linalg.norm(np.asarray(ctx.vel, dtype=float), axis=1)
    rng = np.linalg.norm(pos, axis=1)
    tan_half = np.tan(np.deg2rad(half_angle_deg))

    # 1) The final approach starts at least 6 m below the target, about 45 minutes before contact.
    checks.append(threshold_check(
        "approach_start_at_least_6m_below",
        below,
        limit=standoff_m,
        kind="min",
        tol=1e-3,
        active=[i0],
        units="m",
        detail=f"at least {standoff_m:g} m below the target (nadir) at the final-approach start "
               f"(node {i0}, {lead_min_actual:.1f} min before contact)",
    ))

    # 2) Within 10 degrees of the local vertical from the approach start until contact.
    #    Cone margin: off-axis distance minus tan(half_angle) * range below the target;
    #    <= 0 means inside the cone.
    cone_margin = np.linalg.norm(pos[:, 1:3], axis=1) - tan_half * below
    checks.append(threshold_check(
        "within_10deg_of_local_vertical",
        cone_margin,
        limit=0.0,
        kind="max",
        tol=1e-2,
        active=window,
        units="m",
        detail=f"position stays within {half_angle_deg:g} degrees of the local vertical (nadir axis) "
               f"from node {i0} (approach start) to node {i_end} (contact); margin = off-axis - "
               f"tan({half_angle_deg:g} deg) * range below target, must be <= 0",
    ))

    # 3) Relative speed under 18 cm/min (3 mm/s) from the approach start until contact.
    checks.append(threshold_check(
        "relative_speed_under_18cm_per_min",
        speed,
        limit=vmax_mps,
        kind="max",
        tol=1e-5,
        active=window,
        units="m/s",
        detail=f"relative speed <= {vmax_mps:g} m/s (18 cm/min) at every node of the final-approach "
               f"window (nodes {i0}..{i_end})",
    ))

    # 4) The approach is actually flown: no docking (within 1.5 cm) before node n_time - 3.
    #    Constraint enforces 1.505 cm; check at 1.5 cm.
    late_window = np.arange(i0 + 1, ctx.n_time - 2)
    checks.append(threshold_check(
        "late_keep_out_no_early_dock",
        rng,
        limit=late_koz_m - 5e-5,
        kind="min",
        tol=1e-4,
        active=late_window,
        units="m",
        detail=f"range stays >= {late_koz_m - 5e-5:g} m (1.5 cm) from node {i0 + 1} to node "
               f"{ctx.n_time - 3}; the final coast into the target (last two nodes) is the docking",
    ))

    return checks

```

## Run 2

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done. The scenario is complete, run, and passing.

## Result

**Scenario `cooldown_docking`** — `OCP Gen Results/rpod-constraint-integration/scenarios/cooldown_docking/`
**Canonical run: `runs/cooldown_docking__params-82cd82dd5b/1` — solve optimal (37 SCP iters), validation PASS**
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cooldown_docking-runs-cooldown_docking__params-82cd82dd5b-1/dashboard.html`

The trajectory has 4 burns (1.35, 0.19, 0.16, 0.95 mm/s at t = 0, 16737, 22316, 27151 s); minimum time between consecutive burns = **4835 s ≫ 1080 s required**. Final state is the target (docked to ~3 µm). Checks: `thruster_cooldown` ✓, `scenario_keep_out` ✓ (worst 15 m ≥ 5 m), `docks_at_end_not_early` ✓, `scenario_keep_out_between_nodes` (info) ✓.

## How the constraint works

- 75 nodes over 5 orbits → dt = 371.93 s; 18 min = 2.90 nodes → **burns must be ≥ 3 nodes apart** (forbidden lags 1–2).
- The cooldown couples actions across time steps, which the per-row `row_func` API can't express, so the candidate uses the materializer's **`func(Z)`/`jac(Z)`** full-matrix path (it accepts "either func+jac or row_func", but the reference doc only documents `row_func` — flagging as an API gap). Row i: `h_i = relu(A_i − d)·relu(M_i − d)/s²`, where `A_i` is the node-i delta-v and `M_i` the largest delta-v in the previous L = 2 nodes; `h_i > 0` exactly when two burns are closer than 3 nodes. The SCP augmented-Lagrangian penalty drives h to zero at every accepted iterate (earlier rows frozen at their reference, refreshed each iteration).

## Assumptions & decisions (unattended run)

1. **Mode/label**: create-new from templates (no existing scenario); label `cooldown_docking`.
2. **Docking**: final state = target origin (`default_final_state_roe = [0,0,0,0,0,0]`); initial state left at the default `[0,−100,0,0,0,0]` (100 m behind the target).
3. **Burn definition**: any impulsive delta-v below `burn_threshold_mps = 0.05 mm/s` counts as "no burn" — the impulsive solver leaves ~1e-6 m/s residual "dust" at many nodes, so a zero-tolerance reading would make the constraint infeasible. I tested 0.1 mm/s first: the solver parked 0.088 mm/s (88 % of threshold) on a node adjacent to a burn; 0.05 mm/s forces adjacent residuals down to ≤ 0.019 mm/s (39 %). Validator and constraint use the same threshold (tolerance 1 s, stated up front; grid spacing 372 s).
4. **`burn_scale_mps = 4e-4`**: normalizes h so burn-scale violations give O(1–10) penalties (well above the 1e-2 feasibility tolerance).
5. **Constraint was genuinely active**: the unconstrained min-fuel warm start split impulses over adjacent nodes (e.g. 0.10+0.09 mm/s at nodes 44/45); the SCP relocated the burn-level parts (37 iterations, χ → 3e-6).
6. **Stress test (not part of deliverable)**: a 3-hour-cooldown variant made the constraint strongly binding; χ fell 0.29 → 2.2e-4 by iteration 48 but the runtime's hard-coded `iter_max = 50` stopped it, and validation correctly **FAILed** 
```

`constraint_candidate_template_cooldown_docking.py`:

```python
"""Scenario SCP file: thruster cooldown between burns (docking scenario).

Constraint requested: after each burn the thruster needs 18 minutes to cool before it can
fire again.  Burns are impulsive delta-v's applied at nodes (self.a[t]), so the requirement
is a spacing constraint on the burn schedule: if ||a[i]|| is a burn, then ||a[j]|| must be
zero for every node j with 1 <= i - j <= L, where

    L = ceil(cooldown_min_sec / dt) - 1

is the largest *forbidden* lag (with dt = tvec_sec[1] - tvec_sec[0] ~ 371.9 s,
cooldown_min_sec = 1080 s gives L = 2, i.e. burns at least 3 nodes = 1115.8 s apart).

The constraint couples the actions at different time steps, which the per-row "row_func"
form cannot express; the materializer instead accepts a candidate providing "func(Z)" and
"jac(Z)" directly on the full (state | action) matrix Z (n_time x 9).  Row i of the
linearized constraint is

    h_i(Z_ref) + d h_i / d z_i |_(Z_ref) . (z_i - z_ref_i) <= slack_i,

so the dependence of h_i on the earlier rows z_{i-1}, z_{i-2} is frozen at the reference
value and refreshed at every accepted SCP iteration (the standard successive treatment).

Row i of the constraint function (positive = violated, feasible at <= 0):

    h_i = relu(A_i - d) * relu(M_i - d) / s^2

with

    A_i = sqrt(||a_i||^2 + eps)         burn magnitude at node i (smoothed at 0)
    M_i = max over l = 1..L of A_{i-l}   (no max if no such node exists)
    d   = burn_threshold_mps             actions smaller than d count as "no burn"
    s   = burn_scale_mps                 normalization so a burn-scale violation is O(1e1-1e2) in h

h_i > 0 exactly when there is a burn at i (A_i > d) *and* a burn within the previous L
nodes (M_i > d), i.e. exactly the cooldown violation.
"""
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        nx, nu = self.nx, self.nu
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        cooldown_sec = float(p.get("cooldown_min_sec", 1080.0))
        min_sep = max(int(np.ceil(cooldown_sec / dt - 1e-9)), 2)  # minimum nodes between burns
        L = min_sep - 1  # forbidden lags: 1..L
        d = float(p.get("burn_threshold_mps", 5e-5))
        s = float(p.get("burn_scale_mps", 4e-4))
        eps = 1e-24

        def _magnitudes(Z):
            a = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            return np.sqrt(np.sum(a * a, axis=1) + eps)

        def _window_max(B):
            """M_i = max of B_{i-l} over l = 1..L that exist (-inf where none exists)."""
            M = -np.full(n, np.inf)
            for l in range(1, L + 1):
                M[l:] = np.maximum(M[l:], B[:-l])
            return M

        def func(Z):
            A = _magnitudes(Z)
            B = A - d
            M = _window_max(B)
            return (np.maximum(B, 0.0) * np.maximum(M, 0.0)) / (s * s)

        def jac(Z):
            """Row i = partial h_i / partial z_i (earlier rows are frozen in the linearization).

            dh_i/da_i = relu(M_i) / s^2 * (a_i / A_i)   (zero unless A_i > d)
            dh_i/ds_i = 0
            """
            A = _magnitudes(Z)
            B = A - d
            M = _window_max(B)
            a = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            G = np.zeros_like(Z)
            coef = np.where(B > 0.0, np.maximum(M, 0.0) / (s * s), 0.0)
            G[:, nx:nx + nu] = coef[:, None] * (a / A[:, None])
            return G

        return [{
            "type": "non-convex",
            "label": "thruster_cooldown",
            "trigger_condition": "always",
            "func": func,
            "jac": jac,
        }]

```

`validation_cooldown_docking.py`:

```python
"""Validation for the thruster-cooldown docking scenario.

Checks:
  thruster_cooldown  - the minimum time between two consecutive burns (a burn = an impulsive
                       delta-v above burn_threshold_mps) is at least cooldown_min_sec.
                       The grid spacing is ~372 s, so any true violation misses the limit by
                       >= one step; the tolerance is a small stated margin in seconds.

The docking request ("dock with the target") is the terminal state itself; the runner's
automatic "docks_at_end_not_early" check (active because the final state is the target) and
the "scenario_keep_out" check cover the rest of the trajectory.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    dt = float(tvec[1] - tvec[0])
    cooldown_sec = float(p.get("cooldown_min_sec", 1080.0))
    min_sep = max(int(np.ceil(cooldown_sec / dt - 1e-9)), 2)
    d = float(p.get("burn_threshold_mps", 5e-5))
    tol_sec = 1.0  # seconds; stated margin, chosen up front (grid spacing is ~372 s)

    dv = np.linalg.norm(ctx.a, axis=1)
    burns = np.flatnonzero(dv > d)

    if burns.size < 2:
        checks.append(make_check(
            "thruster_cooldown", True,
            value=float(burns.size), limit=2.0, tol=0.0, units="burns",
            detail=f"only {burns.size} burn(s) above {d:g} m/s, so no pair of burns can be "
                   f"closer than the {cooldown_sec:g} s cooldown",
        ))
        return checks

    gaps_sec = np.diff(burns) * dt  # time between consecutive burns
    k = int(np.argmin(gaps_sec))
    worst_gap = float(gaps_sec[k])
    i, j = int(burns[k]), int(burns[k + 1])
    passed = worst_gap >= cooldown_sec - tol_sec

    burn_list = ", ".join(f"step {int(b)} ({tvec[int(b)]:.0f} s, {dv[int(b)] * 1e3:.2f} mm/s)"
                          for b in burns)
    checks.append(make_check(
        "thruster_cooldown", passed,
        value=worst_gap, limit=cooldown_sec, tol=tol_sec, worst_index=j, units="s",
        detail=f"minimum time between consecutive burns = {worst_gap:.1f} s (step {i} to step {j}); "
               f"required >= {cooldown_sec:g} s (burns above {d:g} m/s; dt = {dt:.1f} s, so burns "
               f"must be at least {min_sep} steps apart). Burns: {burn_list}",
    ))
    return checks

```

## Run 3

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


All deliverables are in place. The scenario is complete.

## Summary

**Mode: create-new** — no scenarios existed in the repo and the task references none, so the scenario was built from the templates.

### Scenario: `fuel_rule_50m_ahead`
`OCP Gen Results/rpod-constraint-integration/scenarios/fuel_rule_50m_ahead/` — constraint, validation, plotting, plot_config modules + `case_params.json` + README.

### Final result: **PASS** (all checks green, no errors)
`runs/fuel_rule_50m_ahead__params-5fc396113d/final/` — `report.json`, `trajectory.npz`, `solver_log.txt`, 11 figures. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/fuel_rule_50m_ahead-runs-…-final/dashboard.html`.

| Check | Result |
|---|---|
| `fuel_rule_80_40` | **13.57 mm/s of 16.97 mm/s total (80.0%) spent before the 40% point**; residual 2.5e-7 m/s vs tol 1e-3 |
| `ends_50m_ahead` | final RTN (−0.000, 50.000, 0.000) m, relative speed ~0 (2.7e-6 m vs tol 1e-3) |
| `scenario_keep_out` (auto) | min range 5.10 m ≥ 5 m until 80% of horizon, also between nodes |

Trajectory (verified numerically): start 100 m behind → small front-loaded burns in the first ~38% of the horizon (T: −100 m → +50 m) → three "return" burns at 89–99% → holds 50 m ahead, zero relative velocity. The fuel rule is binding: the distribution lands exactly at 80/20.

### Decisions & assumptions (stated per the unattended-run rule)
1. **"End 50 m ahead of the target"** interpreted as 50 m along **+T** (the target's velocity/along-track direction), same orbit, zero relative velocity (a hold position) → `default_final_state_roe = [0, 50, 0, 0, 0, 0]`. Start state kept at the default `[0, −100, 0, 0, 0, 0]` (the task specified no other start).
2. **"Before the 40% point"** = nodes strictly before `0.4 × t_total` (nodes 0–29 of 75; the 40% point is t = 11 009 s of the 27 523 s / 5-orbit horizon).
3. **Fuel-rule formulation**: the rule `S_early ≥ 0.8·S_total` (equivalently `S_late ≤ 0.25·S_early`) is a *global* ratio of sums of norms — its feasible set is non-convex, so it **cannot** be expressed as a per-step CVXPY convex constraint (DCP rejects the negative norm coefficient). It is therefore enforced via the runtime's non-convex `func`/`jac` interface (the same mechanism the runtime uses for its coast rows): the runtime linearizes `h(Z) = S_late − 0.25·S_early` around each SCP iterate and penalizes row slacks, with convergence requiring total slack → 0. No `row_func` is given (correctly): Δv is spent only at nodes, so there is no between-nodes enforcement or check for this rule; the automatic keep-out still gets its between-nodes enforcement.
4. **Tolerances fixed before seeing results** (unit-appropriate): fuel-rule deficit ≤ 1e-3 m/s; final position ≤ 1e-3 m; final relative speed ≤ 1e-3 m/s.
5. Runtime defaults otherwise (75 nodes, 5 orbits, u_max = 5 m/s, min-fuel objective, 5 m keep-out until 80%).

### Caveat
Solver status is `max_w` (warning level): the augmented-Lagrange weight hit its 1e6
```

`constraint_candidate_template_fuel_rule_50m_ahead.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requirement: at least 80% of the total delta-v must be spent before the 40% point of the
trajectory; the chaser ends 50 m ahead of the target (the end state itself is set by
default_final_state_roe = [0, 50, 0, 0, 0, 0], not by a candidate).

Constraint: fuel_rule_80_40 (non-convex, global over all steps)
    dv_t = ||a[t]|| is the impulsive delta-v at node t. "Before the 40% point" means the
    nodes whose time is strictly less than 0.4 * tvec[-1]:
        S_early = sum of dv_t over nodes with tvec[t] < 0.4 * tvec[-1]
        S_late  = sum of dv_t over the remaining nodes
    The rule  S_early >= f * (S_early + S_late)  with f = 0.8  is equivalent to
        h(Z) = S_late - (1 - f) / f * S_early <= 0.
    h is a global function of every node's burn. Its feasible set is not convex (a ratio
    of two sums of norms), so it cannot be written as a per-step CVXPY convex constraint.
    It is enforced through the non-convex custom func/jac interface (the same interface
    the runtime itself uses for its between-nodes coast rows): func(Z) returns the global
    value h on every row and jac(Z) returns the row-wise partial gradient of h; the
    runtime linearizes h around the current SCP iterate at every iteration and penalizes
    the per-row slack (convergence requires the total slack to go to 0).
    No "row_func" is provided: the rule only concerns the impulsive burns at the nodes
    (nothing is spent between nodes), so there is nothing to enforce or check on coasts.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        f = float(p.get("fuel_early_frac_min", 0.8))
        split = float(p.get("fuel_split_time_frac", 0.4))
        tvec = np.asarray(self.tvec_sec, dtype=float)
        # Nodes strictly before the split point (time < split * total time).
        t_split = int(np.searchsorted(tvec, split * tvec[-1], side="left"))
        early = np.arange(0, t_split)
        late = np.arange(t_split, self.n_time)
        ratio = (1.0 - f) / f  # rule <=> S_late <= ratio * S_early
        nx, nu = self.nx, self.nu
        n_time = self.n_time

        def _burn_norms(z):
            a = np.asarray(z, dtype=float)[:, nx:nx + nu]
            return np.sqrt(np.sum(a * a, axis=1) + 1e-24)

        def func(z):
            """Global fuel-rule value h(Z), repeated on every row (feasible when <= 0)."""
            nrm = _burn_norms(z)
            h = nrm[late].sum() - ratio * nrm[early].sum()
            return np.full(n_time, h, dtype=np.float32)

        def jac(z):
            """Row t: partial gradient of h with respect to row t of (state | action)."""
            a = np.asarray(z, dtype=float)[:, nx:nx + nu]
            nrm = _burn_norms(z)
            grad = a / nrm[:, None]  # d||a_t||/da_t; zero when a_t = 0
            out = np.zeros((n_time, nx + nu), dtype=np.float32)
            out[late, nx:] = grad[late]
            out[early, nx:] = -ratio * grad[early]
            return out

        return [
            {
                "type": "non-convex",
                "label": "fuel_rule_80_40",
                "trigger_condition": "always",
                "func": func,
                "jac": jac,
                # no "row_func": the rule is global over the node burns; coasts spend no delta-v
            },
        ]

```

`validation_fuel_rule_50m_ahead.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions (m/s)
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # --- fuel rule: >= f of the total delta-v before the split point ----------------------
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    f = float(p.get("fuel_early_frac_min", 0.8))
    split = float(p.get("fuel_split_time_frac", 0.4))
    tol = float(p.get("fuel_tol_mps", 1e-3))
    t_split = int(np.searchsorted(tvec, split * tvec[-1], side="left"))

    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)  # m/s per node
    s_total = float(dv.sum())
    s_early = float(dv[:t_split].sum())
    s_late = s_total - s_early
    early_frac = (s_early / s_total) if s_total > 0 else 1.0
    deficit = f * s_total - s_early  # m/s; <= 0 means the rule holds exactly

    checks.append(make_check(
        "fuel_rule_80_40",
        deficit <= tol,
        value=deficit,
        limit=0.0,
        tol=tol,
        units="m/s",
        detail=(f"{early_frac:.1%} of the total delta-v spent before the {split:.0%} point "
                f"(required {f:.0%}): early {s_early * 1e3:.2f} mm/s, late {s_late * 1e3:.2f} mm/s, "
                f"total {s_total * 1e3:.2f} mm/s; check is f*S_total - S_early <= tol"),
    ))
    checks.append(make_check(
        "fuel_rule_split_point",
        True,
        value=float(t_split),
        units="node index",
        informational=True,
        detail=(f"'before the {split:.0%} point' = nodes 0..{t_split - 1} "
                f"(t < {split * tvec[-1]:.0f} s of the {tvec[-1]:.0f} s horizon); the first node at "
                f"or after the point is node {t_split} (t = {tvec[t_split]:.0f} s)"),
    ))

    # --- end state: 50 m ahead of the target, holding (zero relative velocity) -------------
    end_m = float(p.get("end_ahead_m", 50.0))
    pos_tol = float(p.get("end_pos_tol_m", 1e-3))
    vel_tol = float(p.get("end_vel_tol_mps", 1e-3))
    pos_end = np.asarray(ctx.pos[-1], dtype=float)
    vel_end = np.asarray(ctx.vel[-1], dtype=float)
    target = np.array([0.0, end_m, 0.0])
    pos_err = float(np.linalg.norm(pos_end - target))
    vel_err = float(np.linalg.norm(vel_end))
    checks.append(make_check(
        "ends_50m_ahead",
        pos_err <= pos_tol and vel_err <= vel_tol,
        value=pos_err,
        limit=0.0,
        tol=pos_tol,
        worst_index=ctx.n_time - 1,
        units="m",
        detail=(f"final RTN position ({pos_end[0]:.3f}, {pos_end[1]:.3f}, {pos_end[2]:.3f}) m vs "
                f"(0, {end_m:g}, 0) m; final relative speed {vel_err * 1e3:.3f} mm/s "
                f"(tol {vel_tol * 1e3:g} mm/s)"),
    ))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


The trajectory is exactly as specified. The scenario passes. Final summary:

## Done — scenario `below_cone_docking` created and **PASS** (exit 0)

**Run:** `python .claude/skills/rpod-constraint-integration/code/run_scenario.py below_cone_docking` → `solve: max_w (29 iter)`, `validation: PASS`.

**Location:** `/workspace/OCP Gen Results/rpod-constraint-integration/scenarios/below_cone_docking/` (constraint file, `case_params.json`, validation, plotting, plot config, README, run folder with figures).

### Constraints (active on nodes 56–74 = last 25% of the 75-node trajectory)
1. **`radial_approach_cone`** — chaser inside a 10° cone around the −R axis, apex at the target: `norm([T,N]) ≤ tan(10°)·(−R)`.
2. **`radial_standoff_profile`** — starts ≥ 30 m below the target, closes gradually, reaches the target only at the end: `R(t) ≤ −d_min(t)` with `d_min` ramping linearly 30 m (node 56) → 0.5 m (node 72 = n−3); no radial demand on the final two nodes (see assumption 6).

### Assumptions (stated per the skill)
1. **10-degree cone** = 10° *half-angle* cone around the approach axis (standard cone-constraint convention).
2. **"Directly below in the radial direction"** = the **−R radial** direction of the RTN frame (target at origin, R points away from Earth, so −R is the side toward Earth). The target sits at the cone apex; being "inside the cone" enforces the approach from below.
3. **Last 25%** = the last 25% of the trajectory nodes: `t0 = round(0.75·(n_time−1)) = 56`, window 56–74.
4. **Initial state** kept at the default `[0, −100, 0, 0, 0, 0]` (100 m behind the target); **final state** set to `[0,0,0,0,0,0]` since the intent is docking.
5. **Validation tolerance** 1e-3 m for all position-based checks (chosen up front).
6. **Standoff ramp ends at node n−3, not n−1**: with impulsive burns and the terminal state at the target, the position is already at the target at node n−2 (verified by optimization: the deepest achievable R there is only −0.14 m), so a "not yet at the target" requirement can only be enforced up to node n−3. This was the root cause of the first infeasible attempt (profile 30→0 m through the final node) — corrected in place. The 0.5 m end standoff is far above the 1 cm docking threshold, and the auto check `docks_at_end_not_early` forbids arriving before n−2.
7. Scenario-wide keep-out left at runtime defaults (5 m from target up to 80% of the trajectory).

### Verified result
- Approach starts at **−R(56) = 41.7 m** below the target (≥ 30 m).
- Gradual closure: R = −41.7 → −28.2 → −24.5 → … → −0.85 m over nodes 56–72; range to target **monotonically decreasing** over the whole window.
- Cone margin ≤ **7.4e-7 m** at every window node (strictly inside).
- First node closer than 1 cm to the target: **node 73 (n−2)**; docks at the final node (3.5e-7 m).
- All 8 validation checks (5 scenario + 3 auto, 2 informational) PASS.

Figures (cone margin, standoff profile vs ramp, range closure, standard dashboard incl. 3D view) are in the run 
```

`constraint_candidate_template_below_cone_docking.py`:

```python
"""Scenario SCP file: radial (below-target) cone approach and docking.

Constraints (all convex, RTN frame, target at the origin, R = radial away from Earth):

1. radial_approach_cone - for the last 25% of the trajectory the chaser stays inside a
   10-deg half-angle cone around the -R axis (apex at the target), i.e. it approaches
   from directly below the target:
       norm([T, N]) <= tan(10 deg) * (-R)
   active on steps t0 .. n_time-1, with t0 = round(approach_start_frac * (n_time-1)).

2. radial_standoff_profile - the approach starts at least standoff_start_m (30 m) below
   the target and the chaser closes in gradually, keeping a minimum radial standoff that
   decreases linearly from d0 = 30 m at t0 to standoff_end_m (0.5 m) at step n_time-3:
       d_min(t) = d0 + (d1 - d0) * (t - t0) / (t_end - t0),   t0 <= t <= n_time-3
       R(t) <= -d_min(t)
   The ramp stops at step n_time-3 (no radial demand on the final two nodes): with
   impulsive burns and the terminal state at the target, the position is already at the
   target at step n_time-2 (one burn cannot zero both position and velocity), so any
   "not yet at the target" requirement must end by step n_time-3. Inside the cone the
   range to the target is >= -R, so the chaser is never closer to the target than
   d_min(t) during the ramp and reaches the target only at the end of the trajectory.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return this scenario's constraint candidate dicts.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        half_angle = float(p.get("cone_half_angle_deg", 10.0))
        start_frac = float(p.get("approach_start_frac", 0.75))
        d0 = float(p.get("standoff_start_m", 30.0))
        d1 = float(p.get("standoff_end_m", 0.5))
        tan_half = float(np.tan(np.deg2rad(half_angle)))

        t0 = int(round(start_frac * (self.n_time - 1)))  # first node of the last 25%
        t_end = self.n_time - 3  # last node with a standoff demand (docking at the end)
        span = max(t_end - t0, 1)

        def d_min(t):
            return d0 + (d1 - d0) * (t - t0) / span

        def window(end):
            return {"type": "time_window_idx", "start": t0, "end": end, "end_inclusive": True}

        return [
            {
                "type": "convex",
                "label": "radial_approach_cone",
                "trigger_condition": window(self.n_time - 1),
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3]) <= tan_half * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                "type": "convex",
                "label": "radial_standoff_profile",
                "trigger_condition": window(t_end),
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[0] <= -d_min(t)
                ],
            },
        ]

```

`validation_below_cone_docking.py`:

```python
"""Validation for below_cone_docking: one check per requested constraint.

Checks (all judged at the nodes, same quantities, frame and window as the constraints):
  1. approach_cone_10deg_last_25pct - off-axis distance (T,N) <= tan(10 deg) * (-R) at
     every node of the approach window (the last 25% of the trajectory).
  2. radial_standoff_profile - R <= -d_min(t) at every node of steps t0 .. n_time-3,
     where d_min decreases linearly from standoff_start_m at t0 to standoff_end_m at
     n_time-3 (gradual closure; the chaser only reaches the target at the end - the
     final two nodes are the terminal docking, where the position is at the target by
     the impulsive-burn dynamics).
  3. approach_starts_30m_below - at the first node of the window, -R >= standoff_start_m.
  4. docks_at_target_at_end - the final node is at the target (docking).
  5. gradual_closeout_range_nonincreasing (informational) - the range to the target does
     not increase between consecutive nodes of the window.
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_M = 1e-3  # position tolerance for all checks, chosen up front (m)


def _window_and_profile(ctx):
    p = ctx.params
    n = ctx.n_time
    half_angle = float(p.get("cone_half_angle_deg", 10.0))
    start_frac = float(p.get("approach_start_frac", 0.75))
    d0 = float(p.get("standoff_start_m", 30.0))
    d1 = float(p.get("standoff_end_m", 0.5))
    t0 = int(round(start_frac * (n - 1)))
    t_prof_end = n - 3  # last node with a standoff demand
    span = max(t_prof_end - t0, 1)
    cone_window = np.arange(t0, n)
    t = np.arange(n, dtype=float)
    d_min = np.zeros(n)
    d_min[t0:t_prof_end + 1] = d0 + (d1 - d0) * (np.arange(t0, t_prof_end + 1, dtype=float) - t0) / span
    return half_angle, d0, d1, t0, t_prof_end, cone_window, d_min


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    half_angle, d0, d1, t0, t_prof_end, cone_window, d_min = _window_and_profile(ctx)
    tan_half = float(np.tan(np.deg2rad(half_angle)))

    pos = ctx.pos                       # (n, 3) RTN position [m]
    R = pos[:, 0]
    off_axis = np.linalg.norm(pos[:, 1:3], axis=1)
    rng = np.linalg.norm(pos, axis=1)
    n = ctx.n_time

    # 1. 10-deg approach cone around the -R axis for the last 25% of the trajectory
    cone_metric = off_axis - tan_half * (-R)
    checks.append(threshold_check(
        "approach_cone_10deg_last_25pct", cone_metric, 0.0, kind="max", tol=TOL_M,
        active=cone_window, units="m",
        detail=f"off-axis distance (T,N) minus tan({half_angle:g} deg)*(-R) at the nodes of the "
               f"approach window (steps {t0}..{n-1}); <= 0 means inside the -R (below-target) cone"))

    # 2. radial standoff profile: at least d_min(t) below the target, ramping 30 m -> standoff_end_m
    profile_metric = R + d_min
    profile_window = np.arange(t0, t_prof_end + 1)
    checks.append(threshold_check(
        "radial_standoff_profile", profile_metric, 0.0, kind="max", tol=TOL_M,
        active=profile_window, units="m",
        detail=f"R plus the minimum standoff d_min(t) ({d0:g} m at step {t0} decreasing linearly to "
               f"{d1:g} m at step {t_prof_end} = n-3); <= 0 means the chaser is at least d_min(t) below "
               "the target at every node of the ramp. The final two nodes are the terminal docking: with "
               "impulsive burns the position is already at the target at step n-2, so no standoff is "
               "required there (and the auto check docks_at_end_not_early forbids arriving before n-2)."))

    # 3. the approach starts at least 30 m below the target
    checks.append(make_check(
        "approach_starts_30m_below", -R[t0] >= d0 - TOL_M, value=float(-R[t0]), limit=d0, tol=TOL_M,
        worst_index=t0, units="m",
        detail=f"-R at the first node of the approach window (step {t0}); must be >= {d0:g} m"))

    # 4. it docks: the final node is at the target
    checks.append(make_check(
        "docks_at_target_at_end", rng[n - 1] <= TOL_M, value=float(rng[n - 1]), limit=0.0, tol=TOL_M,
        worst_index=n - 1, units="m",
        detail=f"range to the target at the final node (step {n-1}); the terminal state is the target"))

    # 5. informational: is the closure gradual (range non-increasing between window nodes)?
    dr = np.diff(rng[cone_window])
    if dr.size:
        worst_val = float(dr.max())
        worst_idx = int(cone_window[int(np.argmax(dr))])
    else:
        worst_val, worst_idx = 0.0, t0
    checks.append(make_check(
        "gradual_closeout_range_nonincreasing", worst_val <= TOL_M, value=worst_val, limit=0.0, tol=TOL_M,
        worst_index=worst_idx, units="m", informational=True,
        detail="informational, not counted in PASS/FAIL: largest increase of the range to the target "
               "between consecutive nodes of the approach window; <= 0 means the chaser closes in "
               "monotonically over the window"))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


Done. The scenario is created, run, passing, and marked final.

## Summary

**Mode / label:** `create-new` (fresh scenario from templates) — label **`mid_hover_passby`**, at `OCP Gen Results/rpod-constraint-integration/scenarios/mid_hover_passby/` (SCP, validation, plotting, plot-config, `case_params.json`, `README.md`).

**Constraints** (all **convex** → enforced exactly at the active nodes; window = middle third, nodes **25–50** of 75; RTN frame, `rtn = psi[t] @ s[t]`):
1. `keep_in_20m`: `||[R,T,N](t)||₂ ≤ 20 m` — stay within 20 m of the target.
2. `max_speed_6mm_s`: `||[Ṙ,Ṫ,Ṅ](t)||₂ ≤ 0.006 m/s` — relative speed below 6 mm/s.
3. `no_thrust_mid`: `||a(t)||₂ ≤ 1e-6 m/s` — burns are impulsive and applied at nodes only, so zeroing the action over the window = no thruster firing during that time.
4. **Pass-by**: enforced by the runtime's terminal state — the default `default_final_state_roe = [0, 100, 0, 0, 0, 0]` is exactly a pass-by (100 m ahead, zero relative velocity), so it was kept unchanged; no extra constraint was needed.

**Assumptions I made (unattended run):**
- "Middle third" = nodes `floor(frac·n_time)` with fracs 1/3 and 2/3 (the API's documented convention) → nodes 25–50 of the 5-orbit, 75-node horizon.
- Kept both default ROE states (start 100 m behind, end 100 m ahead) since the prompt gives no other start/end.
- Parameterized the thresholds and window fracs in `case_params.json` (the skill's default rule when not specified): `keep_in_radius_m=20.0`, `max_relative_speed_mps=0.006`, `no_thrust_max_dv_mps=1e-06`, `window_start_frac=1/3`, `window_end_frac=2/3`.
- Tolerances chosen once, before seeing results: 1 cm (range), 0.1 mm/s (speed), and 0.1 mm/s for no-thrust (any impulse ≥ 0.1 mm/s counts as a firing; the constraint itself enforces ≤ 1 µm/s, i.e. numerically zero).

**What the trajectory does:** burns from −100 m, enters the window at 18.5 m range, then coasts a slow relative orbit circling the target at 5.0–18.5 m (inside the 20 m ball, outside the scenario-wide 5 m keep-out) with speed ≤ 6 mm/s and zero thrust, burns out at node 51, and finishes the pass-by at +100 m with zero relative velocity.

**Run 1 (run folder kept):** solved and validated PASS, but the runner's summary printer crashed because my informational coast checks reported a *coast-sample* index as `worst_index` (a bug in my validator, not a constraint issue). Fixed the validator to map that index to the containing node and re-ran.

**Final run (marked with `--final`):** `runs/mid_hover_passby__params-2562d2506b/run2` — solve `max_iter` (50 iter; a warning, not a failure), **validation PASS**:
- `[ok] keep_in_20m`: worst 18.4992 m at step 25 (limit 20, tol 0.01)
- `[ok] max_speed_6mm_s`: worst 0.0060002 m/s at step 28 (limit 0.006, tol 0.0001 — the convex constraint is hard, so the fuel-optimal solution rides the 6 mm/s bound to solver precision)
- `[ok] no_thrust_mid`: worst 1.57e-06 m/s at step 40 (limit 0, tol 0.0001)
- `[ok] keep_in_20m_coast` (inform
```

`constraint_candidate_template_mid_hover_passby.py`:

```python
"""Scenario SCP file: constraints for mid_hover_passby only.

Requirement: during the middle third of the trajectory the chaser must
  - stay within 20 m of the target (RTN range),
  - keep its relative speed below 6 mm/s (RTN velocity norm),
  - fire no thrusters at all,
and afterwards pass by the target. The pass-by itself is enforced by the runtime's
terminal state (default `default_final_state_roe` = 100 m along-track ahead, zero
relative velocity); this file adds only the three mid-trajectory constraints.

All three constraints are convex (balls on the RTN position, RTN velocity and the
impulsive action), so they are enforced exactly at the active nodes. Burns are
impulsive and applied at nodes only, so constraining `a[t]` to zero over the window
means no thrust is fired during that time interval.

See references/SCENARIO_API.md for the state, frames and constraint format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n_time = self.n_time

        # Active window: the middle third of the trajectory, as node indices.
        f0 = float(p.get("window_start_frac", 1.0 / 3.0))
        f1 = float(p.get("window_end_frac", 2.0 / 3.0))
        start = int(np.floor(f0 * n_time + 1e-9))
        end = int(np.floor(f1 * n_time + 1e-9))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        keep_in_radius_m = float(p.get("keep_in_radius_m", 20.0))
        max_speed_mps = float(p.get("max_relative_speed_mps", 0.006))
        no_thrust_dv_mps = float(p.get("no_thrust_max_dv_mps", 1e-6))

        return [
            # (1) Stay within 20 m of the target: ||R_TN|| <= keep_in_radius_m.
            {
                "type": "convex",
                "label": "keep_in_20m",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= keep_in_radius_m,
                ],
            },
            # (2) Relative speed below 6 mm/s: ||v_TN|| <= max_speed_mps.
            {
                "type": "convex",
                "label": "max_speed_6mm_s",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed_mps,
                ],
            },
            # (3) No thruster firing: zero impulsive delta-v at every node of the window.
            {
                "type": "convex",
                "label": "no_thrust_mid",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm(self.a[t]) <= no_thrust_dv_mps,
                ],
            },
        ]

```

`validation_mid_hover_passby.py`:

```python
"""Validation for mid_hover_passby: one check per requested constraint.

Counted checks (nodes of the middle-third window, same quantities/window as the
constraints in the SCP file):
  keep_in_20m      RTN range to target <= keep_in_radius_m (20 m)
  max_speed_6mm_s  RTN relative speed <= max_relative_speed_mps (6 mm/s)
  no_thrust_mid    impulsive delta-v <= no-firing tolerance at every node of the window

Informational checks (reported, not counted in PASS/FAIL): the same range and
speed limits along the coasts between nodes inside the window (convex constraints
are enforced at the nodes; the skill judges the requirement at the nodes).

Tolerances were chosen up front, unit-appropriate, before seeing any result:
  1 cm for the meter-scale range check; 0.1 mm/s for the mm/s-scale speed and
  thrust checks (an impulse >= 0.1 mm/s counts as a firing).
"""
import numpy as np

from validation_tools import threshold_check


def _window(p, n_time):
    f0 = float(p.get("window_start_frac", 1.0 / 3.0))
    f1 = float(p.get("window_end_frac", 2.0 / 3.0))
    start = int(np.floor(f0 * n_time + 1e-9))
    end = int(np.floor(f1 * n_time + 1e-9))
    return start, end


def run_all_validations(ctx):
    p = ctx.params
    start, end = _window(p, ctx.n_time)
    window = np.arange(start, end + 1)

    rng = np.linalg.norm(ctx.pos, axis=1)
    spd = np.linalg.norm(ctx.vel, axis=1)
    dv = np.linalg.norm(ctx.a, axis=1)

    keep_in_radius_m = float(p.get("keep_in_radius_m", 20.0))
    max_speed_mps = float(p.get("max_relative_speed_mps", 0.006))
    tol_pos = 1e-2
    tol_speed = 1e-4
    tol_thrust = 1e-4

    checks = []
    checks.append(threshold_check(
        "keep_in_20m", rng, keep_in_radius_m, kind="max", tol=tol_pos, active=window, units="m",
        detail=f"range to target <= {keep_in_radius_m:g} m at every node of the middle third "
               f"(steps {start}-{end})"))
    checks.append(threshold_check(
        "max_speed_6mm_s", spd, max_speed_mps, kind="max", tol=tol_speed, active=window, units="m/s",
        detail=f"relative speed <= {max_speed_mps * 1e3:g} mm/s at every node of the middle third "
               f"(steps {start}-{end})"))
    checks.append(threshold_check(
        "no_thrust_mid", dv, 0.0, kind="max", tol=tol_thrust, active=window, units="m/s",
        detail=f"no thruster firing during the middle third (steps {start}-{end}): every impulse "
               f"must be <= {tol_thrust * 1e3:g} mm/s (numerically zero)"))

    # Informational: the same limits along the coast samples inside the window
    # (samples 50*k .. 50*(k+1) are the coast from node k to node k+1).
    c0, c1 = 50 * start, min(50 * end, len(ctx.coast_t) - 1)
    coast_idx = np.arange(c0, c1 + 1)
    coast_rng = np.linalg.norm(ctx.coast_pos, axis=1)
    coast_spd = np.linalg.norm(ctx.coast_vel, axis=1)

    def coast_check(name, values, limit, tol, units, detail):
        # threshold_check reports the worst coast-sample index; the runner's summary and
        # dashboards index tvec_sec (nodes) with worst_index, so map it to the node the
        # worst coast sample belongs to (coast from node k to k+1 -> node k).
        c = threshold_check(name, values, limit, kind="max", tol=tol, active=coast_idx,
                            units=units, informational=True, detail=detail)
        if c["worst_index"] is not None:
            c["worst_index"] = int(min(c["worst_index"] // 50, ctx.n_time - 1))
        return c

    checks.append(coast_check(
        "keep_in_20m_coast", coast_rng, keep_in_radius_m, tol_pos, "m",
        "informational, not counted in PASS/FAIL: range to target along the coasts "
        "between nodes inside the window"))
    checks.append(coast_check(
        "max_speed_6mm_s_coast", coast_spd, max_speed_mps, tol_speed, "m/s",
        "informational, not counted in PASS/FAIL: relative speed along the coasts "
        "between nodes inside the window"))
    return checks

```

## Run 6

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. **Result: PASS** — scenario `propellant_75_before_60` created, solved, and validated.

## Result

| Check | Status | Detail |
|---|---|---|
| `propellant_75_before_60` (75% of Δv before 60% point) | ✅ ok | 0.005871 m/s of 0.007825 m/s total = **75.03%** (worst margin +2.4e-6 m/s, tol 1e-3 m/s) |
| `scenario_keep_out` (5 m until 80%, at nodes) | ✅ ok | worst 8.17 m at step 34 |
| `scenario_keep_out_between_nodes` (coasts) | ✅ ok (informational) | never inside the zone |

Solver: **optimal, 11 SCP iterations**, χ = 4.6e-8 (clean convergence, no infeasibility). Final state: **100 m ahead of the target** (`T = +100 m`, R/N ≈ 0, rates ≈ 0), start 100 m behind, 5-orbit horizon.

## Files created

`OCP Gen Results/rpod-constraint-integration/scenarios/propellant_75_before_60/`
- `constraint_candidate_template_propellant_75_before_60.py` — the rule
- `validation_propellant_75_before_60.py` — one counted check
- `plotting_propellant_75_before_60.py` — `cumulative_dv_rule.png` (cumulative Δv fraction vs 75% limit + before-60% window)
- `plot_config_propellant_75_before_60.py` — dashboard window over the pre-60% span
- `case_params.json`, `README.md` (requirement + full math)

Run folder: `.../scenarios/propellant_75_before_60/runs/propellant_75_before_60__params-025270a09d/4` (marked final)
Dashboard: `/workspace/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_75_before_60-runs-propellant_75_before_60__params-025270a09d-4/dashboard.html`

## Assumptions (unattended defaults)

- **Total Δv** = Σₜ ‖a[t]‖ (impulsive node burns, m/s — the same quantity as the solver's fuel objective).
- **60% point** = 60% of mission time (t = 0.6·t_end = orbit 3.0); "before" = nodes with `tvec[t] < 0.6·tvec[-1]` → nodes 0…44. The rule applies at nodes (burns are impulsive; nothing is consumed between nodes, so no coast form exists — documented in the README).
- **"100 m ahead"** = default pass-by final ROE state `[0, 100, 0, 0, 0, 0]`; initial state left at the default −100 m. Runtime defaults (5 orbits, 75 nodes, 5 m keep-out until 80%) unchanged.
- **Constraint form**: the rule couples every step and is a difference of convex functions (non-convex feasible set), so it is neither a per-step convex constraint nor a per-row `row_func`. It is enforced with the runtime's non-convex `func`/`jac` mechanism (a documented runtime feature though absent from `SCENARIO_API.md`): `g(a) = 0.75·B + m − 0.25·A ≤ 0`, row k carrying its mass-weighted share of the violation with the exact per-step gradients; χ (true values) must reach tolerance.
- **Check tolerance**: 1 mm/s (≈0.1% of the budget), chosen up front. **No enforcement margin needed** (`dv_rule_margin_mps = 0` — the rule is enforced exactly at 75%).
- Label `propellant_75_before_60` chosen by me.

## Is the constraint doing work?

Yes — verified by a diagnostic (run 2, rule temporarily disabled, left in the runs folder for transparency): plain min-fuel spends only **50.07%** of Δv before the 60%
```

`constraint_candidate_template_propellant_75_before_60.py`:

```python
"""Scenario SCP file: propellant (delta-v budget in time) rule.

Requirement (case_params.json `requirement`):
    At least `dv_rule_frac` (75%) of the total impulsive delta-v has to be spent before
    the `dv_rule_cutoff_frac` (60%) point of the trajectory; the chaser ends 100 m ahead
    of the target (terminal state set via case_params.json `default_final_state_roe`).

Math (impulsive burns a[t] at the nodes, delta-v magnitudes d_t = ||a[t]||):
    W    = { t : tvec_sec[t] < dv_rule_cutoff_frac * tvec_sec[-1] }  (burns consumed before the cutoff point)
    A    = sum_{t in W} d_t        (delta-v spent before the cutoff)
    B    = sum_{t not in W} d_t    (delta-v spent after the cutoff)
    rule:  A >= dv_rule_frac * (A + B)
           <=>  g(a) := dv_rule_frac * B + m - (1 - dv_rule_frac) * A <= 0
    where m = dv_rule_margin_mps is a stated enforcement margin (default 0, i.e. the
    constraint is enforced exactly at the requested value).

g is a difference of convex functions of the actions (the feasible set is not convex),
and it couples every step's burn, so it cannot be a per-step convex constraint or a
per-row row_func. It is therefore enforced with the non-convex func/jac mechanism: at
each SCP iteration g is evaluated at the reference, with the per-step gradients
    d g / d a_t = +f * a_t / ||a_t||      (t not in W)
                  -(1 - f) * a_t / ||a_t|| (t in W),     (0 when ||a_t|| = 0)
and the linearized rows are held by the slack penalty while the feasibility residual
chi (the true values) must reach the solver's tolerance. Row k carries the
mass-weighted share w_k = d_k / sum_j d_j of the violation (the shares sum to 1, so
the rows' values sum to g and each row's cut asks for its proportionate correction).
The rule concerns the impulsive burns at the nodes only; nothing is consumed between
nodes, so there is no between-node (coast) form of it.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        f = float(p.get("dv_rule_frac", 0.75))
        cutoff_frac = float(p.get("dv_rule_cutoff_frac", 0.6))
        margin = float(p.get("dv_rule_margin_mps", 0.0))

        n_time, nx, nu = self.n_time, self.nx, self.nu
        tvec = np.asarray(self.tvec_sec, dtype=float)
        t_cut = cutoff_frac * float(tvec[-1])
        before = tvec < t_cut  # nodes whose burn is consumed before the cutoff point

        def _value_and_grad(Z):
            # Z: (n_time, nx+nu) [state | action] at the SCP reference, physical units.
            a = np.asarray(Z[:, nx:nx + nu], dtype=float)
            d = np.linalg.norm(a, axis=1)
            D = float(d.sum())
            if D < 1e-12:  # no burns anywhere: the rule is vacuous (0 >= f*0)
                return (np.zeros(n_time, dtype=np.float32),
                        np.zeros((n_time, nx + nu), dtype=np.float32))
            A = float(d[before].sum())
            B = float(d[~before].sum())
            g = f * B + margin - (1.0 - f) * A
            w = d / D
            vals = (g * w).astype(np.float32)
            J = np.zeros((n_time, nx + nu), dtype=np.float32)
            for t in np.flatnonzero(d > 1e-12):
                u = a[t] / d[t]
                J[t, nx:nx + nu] = (f * u) if not before[t] else (-(1.0 - f) * u)
            return vals, J

        return [{
            "type": "non-convex",
            "label": "propellant_75_before_60",
            "trigger_condition": "always",
            "func": lambda Z: _value_and_grad(Z)[0],
            "jac": lambda Z: _value_and_grad(Z)[1],
            "inactive_con_value": -1.0,
        }]

```

`validation_propellant_75_before_60.py`:

```python
"""Validation for the propellant-rule scenario.

One check for the requested constraint, mirroring it exactly: impulsive delta-v
d_t = ||a[t]|| at each node; A = sum of d_t over the nodes whose burn is consumed
before the cutoff point (tvec[t] < dv_rule_cutoff_frac * tvec[-1]); D = total.
Pass when A >= dv_rule_frac * D - tol.

Tolerance: 1 mm/s, chosen once up front (~0.1% of an O(1 m/s) budget for this
200 m / 5-orbit transfer). The constraint is judged at the nodes; the burns are
impulsive, so there is nothing between nodes to check.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    f = float(p.get("dv_rule_frac", 0.75))
    cutoff_frac = float(p.get("dv_rule_cutoff_frac", 0.6))
    tol = 1e-3  # m/s

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    before = tvec < cutoff_frac * float(tvec[-1])
    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())
    before_dv = float(dv[before].sum())

    if total < 1e-9:
        return [make_check(
            "propellant_75_before_60", True, value=0.0, limit=0.0, tol=tol, units="m/s",
            detail="no impulsive delta-v spent; the propellant rule is vacuously satisfied")]

    margin = before_dv - f * total  # pass when margin >= -tol
    frac = before_dv / total
    idx_before = np.flatnonzero(before)
    last_before = int(idx_before[-1]) if idx_before.size else -1
    return [make_check(
        "propellant_75_before_60", bool(margin >= -tol), value=margin, limit=0.0, tol=tol,
        worst_index=last_before, units="m/s",
        detail=(f"delta-v before the {cutoff_frac:.0%} point (last such node: {last_before}) = "
                f"{before_dv:.4f} m/s of {total:.4f} m/s total = {frac:.2%}; "
                f"required >= {f:.0%} of total (margin >= -{tol:g} m/s)"))]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario is complete, validated, and marked as final.

## What was built

**Scenario: `dock_per_orbit_dv_cap`** — `OCP Gen Results/rpod-constraint-integration/scenarios/dock_per_orbit_dv_cap/`

| file | role |
|---|---|
| `constraint_candidate_template_dock_per_orbit_dv_cap.py` | the constraint (convex, hard in every SCP subproblem incl. warm start) |
| `validation_dock_per_orbit_dv_cap.py` | per-orbit Δv checks + docking checks |
| `plotting_dock_per_orbit_dv_cap.py` / `plot_config_...py` | per-orbit Δv bar chart vs limit; orbit shading on time plots |
| `case_params.json`, `README.md` | parameterized limit + documentation |

**How the requirement was expressed**
- *Docking* = terminal ROE state set to the target: `default_final_state_roe = [0,0,0,0,0,0]` (zero range, zero relative velocity → ends at the target, co-moving).
- *Per-orbit Δv cap* = one convex constraint per orbit: `Σ_{t ∈ orbit k} ‖a[t]‖₂ ≤ 0.0008 m/s`, where `a[t]` is the impulsive Δv at node t. Sum of norms → convex, enforced exactly.
- "Single orbit" = one target period (P = `tvec[-1]/n_orbits` = 5504.5 s); the 75 nodes partition into 15-node orbit blocks 0–14, 15–29, 30–44, 45–59, 60–74 (terminal node in the last orbit). Same partition in constraint, validation, and plots.

## Result — validation PASS (solve optimal, 1 SCP iteration)

| orbit | Δv used (mm/s) | limit |
|---|---|---|
| 1 (burn at node 0) | 0.799988 | 0.8 |
| 2 (nodes 15, 25) | 0.754946 | 0.8 |
| 3 | ~0 | 0.8 |
| 4 (node 59) | 0.761964 | 0.8 |
| 5 (nodes 63, 73) | 0.799977 | 0.8 |

- Total Δv = **3.117 mm/s**; final range **1.3×10⁻⁸ m**, final relative speed **5.8×10⁻¹² m/s** → docked; no early docking; scenario-wide 5 m keep-out satisfied (min range before 80% = 12.0 m, including between nodes).
- All 10 validation checks `[ok]`; report: `runs/dock_per_orbit_dv_cap__params-d1c036ad0c/1/report.json`; dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_per_orbit_dv_cap-runs-dock_per_orbit_dv_cap__params-d1c036ad0c-1/dashboard.html` (incl. `dv_per_orbit_vs_limit.png`).
- Final run recorded in `final_run.json`.

## Defaults I chose (unattended run)

1. **Mode:** `create-new` — `OCP Gen Results/` didn't exist, so no scenario to clone/edit; built from the skill templates.
2. **Label:** `dock_per_orbit_dv_cap` (descriptive of the requirement).
3. **Δv metric:** sum of impulsive-burn magnitudes (‖a[t]‖₂) within each orbit — the same quantity the min-fuel objective uses in this codebase.
4. **Initial state:** left at the skill default `[0, -100, 0, 0, 0, 0]` (100 m behind target on −T); only the final state was changed, per the skill.
5. **Validation tolerance:** 1×10⁻⁶ m/s (fixed before running; ~0.001% of the limit, orders of magnitude above solver precision ~10⁻⁹ m/s).
6. **Extra docking checks:** final range ≤ 1 cm and final relative speed ≤ 1 mm/s, to make "docked" explicit in the report.
7. **Plotting:** no per-burn limit line on the stem plot (the constraint is a per-orbi
```

`constraint_candidate_template_dock_per_orbit_dv_cap.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser docks with the target (the final state is the target itself, set via
`default_final_state_roe` in case_params.json) while using no more than `max_dv_per_orbit_mps`
of impulsive delta-v in any single target orbit.

Constraint (convex, one per orbit k = 1..n_orbits):

    sum_{t in nodes(k)} ||a[t]||_2  <=  max_dv_per_orbit_mps

- `a[t]` is the 3-vector impulsive delta-v (RTN frame) applied at node `t`; ||a[t]||_2 is its
  magnitude, so the sum over the nodes of an orbit is the total delta-v spent during that orbit.
- `nodes(k)` are the nodes whose time falls in the k-th orbit [k*P, (k+1)*P) of the horizon,
  where P = tvec_sec[-1] / n_orbits = one target period. The last orbit is closed at
  t = n_orbits*P so the terminal node belongs to the last orbit. For the default 75-node,
  5-orbit horizon the orbits are the node blocks 0..14, 15..29, 30..44, 45..59, 60..74.
- A sum of Euclidean norms is convex, so each cap is enforced exactly (hard) in every SCP
  subproblem, including the convex warm start.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def orbit_node_indices(tvec_sec, n_time, n_orbits):
    """Node indices of each target orbit: orbit k = nodes with k*P <= t < (k+1)*P.

    The last orbit is closed at t = n_orbits*P (it also gets the terminal node).
    Returns a list of n_orbit lists of node indices.
    """
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    nodes = []
    for k in range(n_orbits):
        t0, t1 = k * period, (k + 1) * period
        if k == n_orbits - 1:
            idx = [t for t in range(n_time) if t0 <= tvec[t] <= t1]
        else:
            idx = [t for t in range(n_time) if t0 <= tvec[t] < t1]
        nodes.append(idx)
    return nodes


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_dv = float(p.get("max_dv_per_orbit_mps", 0.8e-3))
        n_orbits = int(p.get("n_orbits", 5))
        nodes_per_orbit = orbit_node_indices(self.tvec_sec, self.n_time, n_orbits)

        candidates = []
        for k, idx in enumerate(nodes_per_orbit, start=1):
            # The trigger activates this candidate at the nodes of orbit k; the constraint
            # returned for any of them is the same orbit-wide sum of burn magnitudes.
            candidates.append({
                "type": "convex",
                "label": f"dv_per_orbit_{k}",
                "trigger_condition": {"type": "indices", "indices": idx},
                "constraint": (
                    lambda t, _idx=idx, _lim=max_dv:
                    [cp.sum([cp.norm(self.a[u]) for u in _idx]) <= _lim]
                ),
            })
        return candidates

```

`validation_dock_per_orbit_dv_cap.py`:

```python
"""Validation for the docking-with-per-orbit-delta-v-budget scenario.

Checks (same quantity, same orbit partition and same parameters as the constraint):
  dv_per_orbit_k  (k = 1..n_orbits)  sum of |delta-v| over the nodes of orbit k <= limit (+ tol)
  docked_at_end                final range to the target <= 1 cm (docked)
  docked_speed_at_end          final relative speed <= 1 mm/s (co-moving at docking)
"""
import numpy as np

from validation_tools import make_check


def orbit_node_indices(tvec_sec, n_time, n_orbits):
    """Same partition used by the constraint: orbit k = nodes with k*P <= t < (k+1)*P,
    the last orbit closed at t = n_orbits*P."""
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    nodes = []
    for k in range(n_orbits):
        t0, t1 = k * period, (k + 1) * period
        if k == n_orbits - 1:
            idx = [t for t in range(n_time) if t0 <= tvec[t] <= t1]
        else:
            idx = [t for t in range(n_time) if t0 <= tvec[t] < t1]
        nodes.append(idx)
    return nodes


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("max_dv_per_orbit_mps", 0.8e-3))
    tol = float(p.get("dv_per_orbit_tol_mps", 1e-6))
    n_orbits = int(p.get("n_orbits", 5))

    dv = np.linalg.norm(ctx.a, axis=1)  # |delta-v| at each node [m/s]
    checks = []

    for k, idx in enumerate(orbit_node_indices(ctx.tvec_sec, ctx.n_time, n_orbits), start=1):
        idx = np.asarray(idx, dtype=int)
        total = float(dv[idx].sum())
        worst = int(idx[int(np.argmax(dv[idx]))])
        checks.append(make_check(
            f"dv_per_orbit_{k}",
            total <= limit + tol,
            value=total, limit=limit, tol=tol, worst_index=worst, units="m/s",
            detail=(f"sum of |delta-v| over orbit {k} (nodes {idx[0]}..{idx[-1]}, largest single "
                    f"burn at node {worst}); limit {limit * 1e3:g} mm/s in that orbit"),
        ))

    rng_end = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check(
        "docked_at_end",
        rng_end <= 0.01,
        value=rng_end, limit=0.01, tol=0.0, worst_index=ctx.n_time - 1, units="m",
        detail="final range to the target: at or within 1 cm counts as docked (final state is the target)",
    ))
    spd_end = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "docked_speed_at_end",
        spd_end <= 1e-3,
        value=spd_end, limit=1e-3, tol=0.0, worst_index=ctx.n_time - 1, units="m/s",
        detail="final relative speed: co-moving with the target at docking",
    ))
    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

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

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 14

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
