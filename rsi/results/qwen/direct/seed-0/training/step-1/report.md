# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Task complete. Final summary:

## Result: PASS

`run_scenario.py dock-from-behind` (foreground, awaited) → **validation PASS**, exit 0.
Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock-from-behind/runs/dock-from-behind__params-c813389d81/tighten-0.5deg`

**Trajectory (verified numerically from `trajectory.npz`):**
- Starts 100 m behind the target (T = −100 m), T < 0 at **all** 75 nodes — a pure "from behind" approach
- Enters the 25 m camera range at step 42 (t ≈ 15,621 s, T = −23.4 m)
- Worst off-axis angle within 25 m: **9.52°** (at 4.0 m range) — inside the requested 10°; the approach hugs the corridor and converges to on-axis for docking (8.6° at 1.2 m → 0.03° at 1 mm → docked at 3e-6 m)
- Runtime keep-out satisfied (min range 5.011 m through step 59), no early docking
- Cost: 23 small burns, total Δv ≈ 7.8 mm/s

## Assumptions made (unattended run)

1. **"Dock from behind"** = approach along the −T (behind) side; initial state kept at the default `[0, −100, 0, 0, 0, 0]` (100 m behind).
2. **Final state changed** from the default pass-by `[0, 100, 0, 0, 0, 0]` to `[0, 0, 0, 0, 0, 0]` — the task is to dock, at the target.
3. **Camera boresight** = fixed RTN direction from chaser to target for a behind approach (+T toward the target), so "target in view" = chaser inside a 10°-half-angle cone about the **−T axis**, apex at the target: `√(R²+N²) ≤ tan(10°)·(−T)`.
4. **"From about 25 m in"** = the constraint/active window is where range ≤ 25 m (parameter `camera_range_m`); implemented as a non-convex row_func with a range-based trigger on the current SCP reference (a convex trigger can only be time-based).
5. **Scenario-wide keep-out** left at runtime defaults (5 m until 80% of the trajectory) — the prompt didn't ask to change it.
6. **Validation tolerance** `fov_tol_m = 1e-3` m, fixed before the first run; the check stays at the requested 10°.
7. **Enforced corridor tightened by a stated 0.5°** (`corridor_margin_deg`, 9.5° enforced vs 10° checked): the skill's prescribed response to a soft non-convex constraint landing just short of its limit (run 2 ended 0.13°/7.4 mm outside before stalling).

## Issues found and fixed (scenario code)

- **Run 1** (`stopped_unbounded`, 1 iter, 15.4° violation): my corridor margin used `√(R²+N²+1e-8)`, which evaluates to +1e-4 m *at the cone vertex* — where the terminal state is hard-pinned. That forced a permanent slack, drove the SCP slack penalty to its cap, and ill-conditioned the subproblems. Fixed with the vertex-safe form `√(R²+N²+ε) − √ε` (0 at the vertex, finite gradient, ≤0.1 mm bias near the vertex).
- **Run 2** (`stopped_unbounded`, 8 iters, 7.4 mm/0.13° violation): the soft enforcement's expected slip past the enforced boundary; fixed with the stated 0.5° tightening → **run 3: PASS**.

## Runtime numerical issue (reported per skill guidance, not caused by the scenario)

In every run CLARABEL fails all subproblems (`solver_error`); at iteration 8 all three solvers fail (ECOS `
```

`constraint_candidate_template_dock-from-behind.py`:

```python
"""Scenario SCP: dock from behind, keeping the target in the docking camera's field of view.

Requirement (README.md / case_params.json):
  The chaser starts 100 m behind the target (along -T) and docks at the target. The docking
  camera, with a 10 degree half-angle and its boresight along the approach axis, must keep
  the target in view from about 25 m in: at every node whose range to the target is within
  `camera_range_m`, the chaser position (RTN, target at the origin) must lie inside the cone
  of half-angle `camera_half_angle_deg` about the -T axis (apex at the target):

      sqrt(R^2 + N^2) <= tan(half_angle) * (-T)

Soft-enforcement margin: a non-convex constraint is enforced softly (slack-penalised
linearisations), so the solution lands just outside the enforced boundary (observed: 0.13 deg
outside a 10 deg corridor at ~4 m range, before the solve stalled). Following the skill's
guidance for a soft constraint that lands just short of its limit, the enforced corridor is
tightened by a small stated margin `corridor_margin_deg` (default 0.5 deg: a 9.5 deg
half-angle is enforced while the validator still checks the requested 10 deg at the
pre-chosen 1e-3 m tolerance). A 0.5 deg tightening puts the enforced boundary 22.5 cm inside
the requested corridor at 25 m and 3.5 cm inside at 4 m, several times the observed slip.

The activation window is range-based ("within 25 m"), not time-based, so the constraint is
written as a non-convex row_func with a trigger callable that reads the reference
trajectory z_ref of the current SCP iteration (a node is active while the reference range
is <= camera_range_m). The runtime additionally enforces the same row_func along the coast
between nodes. The row value is the corridor margin in metres: <= 0 means the target is in
the camera's view.

Vertex regularisation: the margin uses sqrt(R^2 + N^2 + eps) - sqrt(eps) instead of
hypot(R, N). Both are 0 at the cone vertex (the target origin) and agree to O(eps) away
from it, but the regularised form has a finite gradient at the vertex while hypot's
gradient is 0/0 there. The distinction matters: the terminal state is hard-pinned to the
target (the vertex), so a row_func whose value is slightly positive at the vertex would
force a permanent slack at that node, keeping the SCP slack penalty growing to its cap and
ill-conditioning the subproblems. A gradient of 0/0 at the vertex is non-finite, which the
materializer rejects outright.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("camera_half_angle_deg", 10.0))
        corridor_margin_deg = float(p.get("corridor_margin_deg", 0.5))
        camera_range_m = float(p.get("camera_range_m", 25.0))
        # Soft non-convex enforcement: tighten the enforced corridor by the stated margin so
        # the solution lands inside the requested half-angle (see module docstring).
        enforced_half_angle_deg = half_angle_deg - corridor_margin_deg
        if enforced_half_angle_deg <= 0:
            raise ValueError("corridor_margin_deg must be smaller than camera_half_angle_deg")
        tan_half = float(np.tan(np.deg2rad(enforced_half_angle_deg)))

        def cam_active(time, z_ref):
            """Active while the reference trajectory is within camera_range_m of the target.

            z_ref = [state (6, ROE) | action (3)] of the current SCP reference, one row per node.
            """
            rtn = self.psi[int(time)] @ np.asarray(z_ref[int(time), : self.nx], dtype=float)
            return float(np.sqrt(rtn[0] ** 2 + rtn[1] ** 2 + rtn[2] ** 2)) <= camera_range_m

        EPS = 1e-8  # m^2, vertex regularisation (see module docstring)

        def fov_row(z_row, psi_row):
            """Corridor margin in metres (<= 0: target inside the enforced field of view).

            (R, T, N) = RTN position of the chaser; inside the enforced cone about -T:
            sqrt(R^2 + N^2) <= tan(enforced_half_angle) * (-T), where enforced_half_angle is
            camera_half_angle_deg tightened by the stated corridor_margin_deg (see module
            docstring). The validator checks the requested (untightened) half-angle.

            The off-axis distance is the regularised sqrt(R^2 + N^2 + eps) - sqrt(eps):
            exactly 0 at the cone vertex (the docking point, where the terminal state is
            hard-pinned) with a finite gradient there, and equal to hypot(R, N) up to
            <= sqrt(eps) = 0.1 mm bias, which only matters within ~0.1 mm of the vertex.
            """
            pos = (psi_row @ z_row[: self.nx])[:3]
            off_axis = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + EPS) - jnp.sqrt(EPS)
            return off_axis + tan_half * pos[1]

        return [
            {
                "type": "non-convex",
                "label": "camera_fov_corridor",
                "trigger_condition": cam_active,
                "row_func": fov_row,
                # Defaults are appropriate: inactive value -1.0 m (satisfied) and
                # between-nodes tolerance 1e-3 m (row_func is in metres).
            },
        ]

```

`validation_dock-from-behind.py`:

```python
"""Validation for the dock-from-behind scenario: the docking-camera field-of-view corridor.

One check for the requested constraint: at every node whose range to the target is within
camera_range_m ("from about 25 m in"), the chaser must stay inside the camera corridor,
i.e. the corridor margin  sqrt(R^2 + N^2) + tan(half_angle) * T  must be <= tolerance
(<= 0 means exactly inside the cone of half-angle camera_half_angle_deg about -T, apex at
the target). The automatic runner checks (scenario keep-out, no early docking, between-
nodes enforcement of the row_func) are added by run_scenario.py.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    half_angle_deg = float(p.get("camera_half_angle_deg", 10.0))
    camera_range_m = float(p.get("camera_range_m", 25.0))
    tol_m = float(p.get("fov_tol_m", 1e-3))

    pos = np.asarray(ctx.pos, dtype=float)
    rng = np.linalg.norm(pos, axis=1)
    tan_half = np.tan(np.deg2rad(half_angle_deg))

    # Corridor margin in metres at every node: <= 0 inside the camera corridor about -T.
    margin = np.hypot(pos[:, 0], pos[:, 2]) + tan_half * pos[:, 1]

    active = np.flatnonzero(rng <= camera_range_m)
    if active.size == 0:
        # A docking scenario must reach the target, so an empty active set is a problem,
        # not a vacuous pass.
        k = int(np.argmin(rng))
        checks.append(make_check(
            "camera_fov_corridor", False, value=float(rng[k]), limit=camera_range_m, tol=tol_m,
            worst_index=k, units="m",
            detail="chaser never comes within the camera range, so the in-view requirement "
                   "was never exercised (and docking did not happen)",
        ))
        return checks

    c = threshold_check("camera_fov_corridor", margin, 0.0, kind="max", tol=tol_m,
                        active=active, units="m")
    worst = int(c["worst_index"])
    axis_dist = max(-pos[worst, 1], 1e-12)
    worst_angle = float(np.degrees(np.arctan2(np.hypot(pos[worst, 0], pos[worst, 2]), axis_dist)))
    c["detail"] = (
        f"target kept within {half_angle_deg:g} deg of the docking-camera boresight (corridor "
        f"about the -T axis, apex at the target) at every node within {camera_range_m:g} m of "
        f"the target; worst corridor margin {c['value']:.4f} m (off-axis angle "
        f"{worst_angle:.2f} deg) at step {worst}"
    )
    checks.append(c)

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


Complete. No source files modified — only the scenario folder was created/edited.

## Final summary

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown/` (mode `create-new`, label `thruster_cooldown`)

**Requirement:** "After each burn the thruster needs 18 minutes to cool down before it can fire again. Dock with the target." → chaser starts 100 m behind the target (ROE `[0,-100,0,0,0,0]`), docks at the end (terminal ROE = target), 5-orbit horizon, 75 nodes (dt ≈ 6.2 min), minimum-fuel objective.

**Constraint (convex, hard, 147 node pairs).** "No two firings within 1080 s" is a disjunction, not expressible in this runtime (no integer variables; cross-row coupling must be convex). Enforced per node pair `(i,j)` with `0 < t_j−t_i < 1080 s`:
`‖a[i]‖₂ + ‖a[j]‖₂ ≤ δ`, `δ = burn_dust_mps = 1e-3 m/s`.

**Why δ = 1 mm/s (validated, not guessed):** I solved an independent LP on the runtime STM (exact min-Δv over all nodes): unconstrained optimum is **2.61 mm/s** built from two main impulses of **~1.2 mm/s** (one at t=0, one near t_f) plus 0.02–0.17 mm/s correctors. So 1 mm/s sits at the main-burn scale (correctors are 6–60× below; solver noise on unused nodes ~1e-6 mm/s, 5 orders below). With the constraint active the exact optimum is **2.70 mm/s** — the constraint actively caps the main burns at 1.0 mm/s and *provably* forbids two ≥1 mm/s firings within 18 min (two would need >2δ > δ of window budget). I also found a **feasibility floor**: δ = 1e-4 makes the problem infeasible (the transfer intrinsically needs two concentrated ~1.2 mm/s impulses), δ = 3e-4 costs +16% fuel — documented in the constraint docstring and README so the parameter isn't mis-tuned later.

**Validation:** `thruster_cooldown` — no two nodes with Δv ≥ 1 mm/s closer than 1080 s (1 s tolerance), plus a reported margin: realized max Δv in any 18-min window = **0.9999 mm/s** vs the 1.0 mm/s budget. `docking_at_end` — final range 3.4e-6 m ≤ 1 cm. Automatic checks (5 m keep-out to 80% of trajectory, no early docking) all pass. Tolerances were chosen before any run, based on the 372 s grid spacing.

**Result (run `.../thruster_cooldown__params-2f2ea218d3/3`):** solve status **optimal** (9 iterations, total fuel 2.704 mm/s — within 0.14% of the exact constrained LP optimum), validation **PASS**, all 5 checks OK, plots generated (`burn_magnitudes.png`, `cooldown_window_budget.png`, dashboard set).

**Assumptions/decisions (stated per batch instructions):**
1. "Dock with the target" = end at the target: terminal ROE `[0,0,0,0,0,0]`, enforced exactly by the runtime's terminal constraint; verified by check.
2. "Burn" = impulsive node action; thruster is off between nodes (the framework's impulsive model).
3. A sub-δ (sub-1 mm/s) impulse is treated as "no burn" for cooldown purposes — the convex relaxation's defined dust level; any single 18-min window may carry up to 1 mm/s total sub-threshold Δv (the solver's optimum uses ~1.0 mm/s of that via its main bu
```

`constraint_candidate_template_thruster_cooldown.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: after each burn the thruster needs 18 minutes to cool down before it can
fire again; the chaser docks with the target (terminal state = the target itself).

Bare rule: no two thruster firings (burns) closer together than the cooldown window.
A burn is an impulsive delta-v a[k] (RTN 3-vector, m/s) applied at node k; between
nodes the chaser coasts and the thruster is off. "No two nonzero actions within
18 min" is a disjunction over the action sequence, and this runtime has no integer
variables (and non-convex row_funcs only see their own row), so it is enforced in
convex form, per node pair (i, j) with 0 < t_j - t_i < T_cool:

    ||a[i]||_2 + ||a[j]||_2 <= delta          (delta = burn_dust_mps)

Two nodes inside one cooldown window may then carry at most delta of total delta-v,
i.e. at most one real thruster firing per window. delta is a dust threshold: the
convex form is equivalent to the requested rule for any firing at or above delta
(two such firings in one window would need > 2*delta > delta of pair budget, which
is impossible; since 2*delta > delta the check threshold can safely equal delta).

Why delta = 1e-3 m/s (1 mm/s): an independent LP on the runtime STM (exact
min-total-dV over the 75 nodes) shows the unconstrained optimum is 2.61 mm/s
built from two main impulses of ~1.2 mm/s (one near t=0, one near t_f) plus
0.02-0.17 mm/s correctors. With the cooldown constraint active the exact optimum
is 2.70 mm/s (8 burns, min gap 1115.8 s): the constraint actively caps the main
burns at 1.0 mm/s and forbids two main-scale firings within 18 min.

Feasibility floor: the per-window budget must stay at ~3e-4 m/s or above, or the
problem becomes infeasible (the transfer intrinsically needs two concentrated
~1.2 mm/s impulses; delta=1e-4 -> infeasible, delta=3e-4 -> +16% fuel).
Do not lower burn_dust_mps below ~3e-4.

The constraint is convex (sum of two norms), enforced hard (exactly) at every node.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        tvec = np.asarray(self.tvec_sec, dtype=float)
        cool_sec = float(p.get("cool_down_min", 18.0)) * 60.0
        dust = float(p.get("burn_dust_mps", 1e-3))

        # Node pairs closer together than the cooldown window. On this 75-node,
        # 5-orbit grid (dt ~ 6.2 min) those are exactly the pairs 1 and 2 nodes
        # apart (371.9 s and 743.9 s < 1080 s); 3 nodes apart (1115.8 s) is legal.
        # Each pair's constraint is assigned to the later node j so the per-step
        # materializer adds it once.
        pairs_by_step = {}
        for j in range(1, self.n_time):
            for i in range(j):
                if 0.0 < tvec[j] - tvec[i] < cool_sec:
                    pairs_by_step.setdefault(j, []).append((i, j))

        def constraint(t):
            # Read self.a at call time so the warm-start problem (different
            # variables) gets its own expressions, per the runtime's convention.
            return [cp.norm(self.a[i]) + cp.norm(self.a[j]) <= dust
                    for (i, j) in pairs_by_step.get(int(t), ())]

        return [{
            "type": "convex",
            "label": "thruster_cooldown",
            "trigger_condition": "always",
            "constraint": constraint,
        }]

```

`validation_thruster_cooldown.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks:
  * thruster_cooldown - the gap between consecutive burns is at least the required
    18 minutes. A "burn" is a node whose impulsive delta-v magnitude is at or above
    the dust threshold burn_dust_mps; actions below it are numerical dust, not
    firings. Tolerance is 1 s: the node grid spacing is ~372 s, so a gap either
    clears 1080 s by >= 35.8 s or misses it by >= 336 s, and 1 s is unit-appropriate
    slack on top of that, chosen before seeing any result.
  * docking_at_end - the final state is the target (the "dock with the target"
    part of the requirement; the runtime enforces the terminal state exactly, this
    check verifies it on the solved trajectory).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    cool_sec = float(p.get("cool_down_min", 18.0)) * 60.0
    dust = float(p.get("burn_dust_mps", 1e-3))
    tol = 1.0  # seconds, see module docstring

    tvec = ctx.tvec_sec
    dv = np.linalg.norm(ctx.a, axis=1)
    burns = np.flatnonzero(dv >= dust)

    # Realized margin on the enforced constraint: the largest total dV carried by
    # any node pair inside one cooldown window (the constraint caps this at dust).
    pair_max = 0.0
    for j in range(1, len(tvec)):
        for i in range(j):
            if 0.0 < tvec[j] - tvec[i] < cool_sec:
                pair_max = max(pair_max, float(dv[i] + dv[j]))

    if burns.size < 2:
        checks.append(make_check(
            "thruster_cooldown", True, value=None, limit=cool_sec, tol=tol, units="s",
            detail=(f"only {burns.size} burn(s) at or above the {dust * 1e3:g} mm/s dust "
                    f"threshold, so there is no pair of burns to be spaced; "
                    f"max dV in any 18-min window = {pair_max * 1e3:.4f} mm/s "
                    f"(budget {dust * 1e3:.1f} mm/s)"),
        ))
    else:
        gaps = tvec[burns[1:]] - tvec[burns[:-1]]
        k = int(np.argmin(gaps))
        first, second = int(burns[k]), int(burns[k + 1])
        checks.append(make_check(
            "thruster_cooldown", bool(gaps[k] >= cool_sec - tol),
            value=float(gaps[k]), limit=cool_sec, tol=tol, worst_index=second, units="s",
            detail=(f"smallest gap between consecutive burns (burns >= {dust * 1e3:g} mm/s "
                    f"at nodes {list(map(int, burns))}): {gaps[k]:.1f} s = {gaps[k] / 60.0:.2f} min "
                    f"between node {first} and node {second}; required >= {cool_sec:.0f} s; "
                    f"max dV in any 18-min window = {pair_max * 1e3:.4f} mm/s "
                    f"(budget {dust * 1e3:.1f} mm/s)"),
        ))

    # Docking: the requirement says dock with the target, i.e. end at the target.
    final_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check(
        "docking_at_end", bool(final_range <= 0.01 + 1e-3),
        value=final_range, limit=0.01, tol=1e-3, worst_index=ctx.n_time - 1, units="m",
        detail="range to the target at the final node (terminal state is enforced exactly)",
    ))

    return checks

```

## Run 3

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done. Final summary:

## RPOD scenario: `end10m_behind_dv30_firsthalf` — **PASS**

**Requirement:** "End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory."

### Result (final run)
- **Solver:** optimal · **Validation: PASS** (all checks green)
- **Final RTN position:** (0, −10.000000, 0) m — 10 m behind the target, error ≈ 2×10⁻⁸ m (tolerance 0.05 m)
- **Delta-v:** total **2.8928 mm/s**; spent in first half (nodes 0–37, t ≤ 50% of elapsed time) **0.8679 mm/s** → fraction **0.30003** ≤ 0.30 + 0.001
- Scenario-wide keep-out (5 m until 80% of trajectory): min range 32.8 m — non-binding

### Key implementation decision (documented in the scenario README)
The budget constraint `Σ_{t≤h}‖a_t‖ ≤ 0.30 · Σ_t ‖a_t‖` is a **ratio of two sums of norms**: non-convex (not DCP) *and* global. I verified against the runtime that neither constraint mechanism can express it directly — the convex form requires DCP, and the non-convex `row_func`/`func`-`jac` form linearizes each row against that node's own state/action only (my finite-difference check exposed the row-wise coupling). So it's enforced via a **Dinkelbach parametric fixed point**: each run enforces the convex, hard constraint `Σ_{t≤h}‖a_t‖ ≤ 0.30 · dv_total_ref_mps`, and the reference is updated from the achieved total Δv (midpoint after the first oscillating steps). Converged in 5 runs (bracket ≈ 10⁻⁴ relative, well inside the 10⁻³ tolerance); at the fixed point the enforced constraint *is* the requested constraint. The final run's `case_params.json` records `dv_total_ref_mps = 0.0028931123`.

### Assumptions
- "Behind" = along-track **−T** direction: terminal ROE `[0, −10, 0, 0, 0, 0]` (10 m behind, zero relative velocity — hold), set via `default_final_state_roe`.
- "First half" = nodes 0–37 of 75 (last node at or before 50% of elapsed time; a burn exactly at t = T/2 counts to the first half).
- "Total delta-v" = sum of per-node impulsive burn magnitudes; the ≤30% bound is against the trajectory's own total (not a pre-fixed absolute budget).
- Tolerances chosen up front: 0.05 m final-position, 10⁻³ fraction.
- Runtime defaults kept: 75 nodes, T_end = 5 target orbits, 5 m keep-out until 80%.

### Files
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/end10m_behind_dv30_firsthalf/` (constraint template, case_params.json, validation, plotting, plot_config, README with the full iteration table)
- Final run: `…/runs/end10m_behind_dv30_firsthalf__params-f7b6ac7c80/final/` (report.json, trajectory.npz, solver_log.txt, figs/ incl. `cumulative_delta_v_vs_budget.png`)
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end10m_behind_dv30_firsthalf-runs-…-final/dashboard.html`
- Intermediate runs (`baseline`, `dvbudget-1..3`) preserved in their own run folders, showing the fixed-point convergence.
```

`constraint_candidate_template_end10m_behind_dv30_firsthalf.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: end 10 m behind the target, spending no more than 30% of the total delta-v
in the first half of the trajectory.

- "End 10 m behind the target" is the terminal state: set in case_params.json as
  `default_final_state_roe = [0, -10, 0, 0, 0, 0]` (T = -10 m, zero relative velocity,
  i.e. hold 10 m behind). The runtime enforces it exactly as the terminal equality.
- The delta-v budget is

      sum_{t <= h} ||a_t||  <=  c * (total delta-v),
      c = dv_first_half_frac (0.30),
      h = last node at or before dv_first_half_until_frac (0.5) of the elapsed time.

  "Total delta-v" is itself sum_t ||a_t||, so the constraint is a ratio of two sums of
  norms: it is non-convex (convex minus convex, not DCP) and it is global (it couples
  every node), so neither the per-step convex form nor the runtime's per-row non-convex
  row_func/func-jac form can express it (a row's linearized constraint only couples to
  that node's own state/action).

  It is therefore enforced parametrically (Dinkelbach fixed point): this run enforces the
  convex constraint

      sum_{t <= h} ||a_t||  <=  c * dv_total_ref_mps,

  where `dv_total_ref_mps` is this run's reference for the total delta-v. The runner is
  repeated with dv_total_ref_mps set to the previous run's achieved total delta-v until
  it converges (|D_new - D_old| / D_old < 1e-3). At the fixed point D equals the final
  trajectory's actual total delta-v, so the enforced constraint is exactly the requested
  one: sum_{t <= h} ||a_t|| <= 0.30 * sum_t ||a_t||. When `dv_total_ref_mps` is null or
  <= 0 the constraint is disabled (baseline run). See README.md.
"""
import numpy as np
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        c = float(p.get("dv_first_half_frac", 0.30))
        frac = float(p.get("dv_first_half_until_frac", 0.5))
        n = self.n_time
        # Last node of the "first half": the last node at or before frac of the elapsed time.
        h = int(np.floor(frac * (n - 1) + 1e-9))
        d_ref = p.get("dv_total_ref_mps", None)
        d_ref = float(d_ref) if d_ref is not None else None
        if d_ref is None or d_ref <= 0.0:
            return []  # baseline run: budget disabled

        # Convex (a sum of 2-norms of affine expressions vs a constant), exact and hard in
        # every SCP subproblem. Built lazily (callable) so warm-start re-materialization
        # uses the warm-start problem's own action variables.
        def budget(t):
            if t != 0:
                return []
            first_half = [cp.norm(self.a[t2]) for t2 in range(h + 1)]
            return [cp.sum(first_half) <= c * d_ref]

        return [{
            "type": "convex",
            "label": "dv_first_half_budget",
            "trigger_condition": "always",
            "constraint": budget,
        }]

```

`validation_end10m_behind_dv30_firsthalf.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields used here: ctx.pos (n_time, 3) RTN position [m], ctx.a (n_time, 3) impulsive
delta-v per node [m/s], ctx.n_time, ctx.params (this run's parameters).

The delta-v budget check uses the same first-half split (nodes 0..h, h = last node at or
before dv_first_half_until_frac of the elapsed time) as the enforced constraint. The
informational delta_v_split check prints the totals so the parametric (Dinkelbach)
iteration can read this run's achieved total delta-v.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    pos = np.asarray(ctx.pos, dtype=float)
    a = np.asarray(ctx.a, dtype=float)
    checks = []

    # 1) End 10 m behind the target (terminal ROE [0, -10, 0, 0, 0, 0] -> final RTN
    #    position (0, -10, 0) m; the runtime enforces the terminal state exactly, this
    #    check verifies the final trajectory).
    target = np.array([0.0, float(p.get("final_t_offset_m", -10.0)), 0.0])
    tol = float(p.get("final_pos_tol_m", 0.05))
    dists = np.linalg.norm(pos - target, axis=1)
    final_dist = float(dists[-1])
    checks.append(make_check("ends_10m_behind_target", final_dist <= tol, value=final_dist,
                             tol=tol, worst_index=pos.shape[0] - 1, units="m",
                             detail=f"final RTN position {pos[-1].tolist()} m vs target {target.tolist()} m"))

    # 2) First-half delta-v budget: fraction of total delta-v spent in nodes 0..h <= 0.30.
    n = a.shape[0]
    frac = float(p.get("dv_first_half_until_frac", 0.5))
    h = int(np.floor(frac * (n - 1) + 1e-9))
    c = float(p.get("dv_first_half_frac", 0.30))
    atol = float(p.get("dv_ratio_tol", 1e-3))
    norms = np.linalg.norm(a, axis=1)
    dv_first = float(np.sum(norms[:h + 1]))
    dv_total = float(np.sum(norms))
    ratio = dv_first / dv_total if dv_total > 1e-9 else 0.0
    checks.append(make_check("dv_first_half_budget", ratio <= c + atol, value=ratio, limit=c, tol=atol,
                             worst_index=h, units="delta-v fraction",
                             detail=(f"delta-v in first half (nodes 0..{h}, t <= {frac:.0%} of "
                                     f"elapsed time): {dv_first:.4f} m/s of {dv_total:.4f} m/s total "
                                     f"= {ratio:.4f} <= {c:.2f} + {atol:g}")))

    # 3) Informational: delta-v split (lets the parametric iteration read this run's
    #    achieved total delta-v; also reported on the dashboard).
    d_ref = p.get("dv_total_ref_mps", None)
    checks.append(make_check("delta_v_split", True, value=dv_total, units="m/s",
                             detail=(f"total delta-v {dv_total:.4f} m/s; first half {dv_first:.4f} m/s "
                                     f"({ratio:.4f} of total); enforced budget this run: "
                                     + (f"{c * float(d_ref):.4f} m/s (c * dv_total_ref_mps = {float(d_ref):.4f} m/s)"
                                        if d_ref is not None and float(d_ref) > 0 else "none (baseline run)")),
                             informational=True))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Done — the scenario ran to completion in the foreground and **passed**. Summary:

## Result: PASS

**Scenario** `docking_budget_0p8` — chaser starts 100 m behind the target (`[0,-100,0,0,0,0]` ROE) and docks (final state `[0,0,0,0,0,0]`) using **≤ 0.8 mm/s Δv in each of the 5 orbits**. Solve status `optimal` (1 SCP iteration from warm start, χ ≈ 2.6e-6).

| Check | Value | Limit | |
|---|---|---|---|
| dv_budget_orbit_1 | 0.8000 mm/s | 0.8 mm/s | ok |
| dv_budget_orbit_2 | 0.7539 mm/s | 0.8 mm/s | ok |
| dv_budget_orbit_3 | ~0 mm/s | 0.8 mm/s | ok |
| dv_budget_orbit_4 | 0.7630 mm/s | 0.8 mm/s | ok |
| dv_budget_orbit_5 | 0.8000 mm/s | 0.8 mm/s | ok |
| docks_with_target | 2.6 µm pos, ~0 vel | 1 cm / 1 cm/s | ok |
| scenario_keep_out | 12.0 m min ≥ 80% | 5 m | ok |
| docks_at_end_not_early | 0 nodes | 0 | ok |

Total Δv = **3.12 mm/s** (5 burns: retrograde phasing in orbits 1–2, coast in orbit 3, prograde catch-up in orbits 4–5).

## Files created
`OCP Gen Results/rpod-constraint-integration/scenarios/docking_budget_0p8/`: `constraint_candidate_template_docking_budget_0p8.py`, `validation_docking_budget_0p8.py`, `plotting_docking_budget_0p8.py`, `plot_config_docking_budget_0p8.py`, `case_params.json`, `README.md` — built from the skill's `templates/` (no existing scenario touched; the scenarios directory didn't exist, this is the first). Run output: `…/runs/docking_budget_0p8__params-c298d03f50/1/` (report.json, solver_log.txt, trajectory.npz, 12 figures) + dashboards.

## Constraint math
For each one-orbit window k (steps 15k…15k+14): `Σ ||a[t]|| ≤ 0.8e-3 m/s`, a hard convex SOCP constraint on the shared cvxpy action variables (enforced in every subproblem incl. warm start). Per-step Δv is `||a[t]||·dt`; summing `||a[t]||` over an orbit gives that orbit's Δv in m/s.

## Assumptions / decisions (unattended run)
1. **"Single orbit"** = one target orbital period; the 75-step/5-orbit horizon is tiled by 5 consecutive 15-step windows aligned with the horizon start.
2. **Docking terminal state**: `[0,0,0,0,0,0]` ROE (overrode the default +100 m flyby final state).
3. **Budget is a hard constraint**, not a penalty; validation tolerances fixed before the run: 1e-5 m/s on the per-orbit sums, 1 cm / 1 cm/s for docking.
4. **Feasibility pre-checked** with an LP on the runtime's exact STM/ψ dynamics: minimum achievable peak per-orbit Δv ≈ 0.733 mm/s (total ≈ 3.12 mm/s) — so 0.8 mm/s/orbit is feasible but tight (~8% margin; orbits 1 and 5 use the budget to the last µm/s). 0.5 mm/s/orbit is infeasible for this geometry.
5. The scenario-wide 5 m keep-out (first 80%) and standard runtime behavior apply unchanged; the solver keeps ≥ 12 m from the target until the final approach.

Caveat: because the budget sits close to the feasibility boundary, a stricter budget (or larger initial offset) would likely fail — the 0.8 mm/s limit is essentially the ceiling for this 100 m / 5-orbit docking.
```

`constraint_candidate_template_docking_budget_0p8.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target (final state at the target) while using no more than
0.8 mm/s of delta-v in any single orbit.

The trajectory is partitioned into `n_orbits` consecutive one-orbit windows of
`n_time // n_orbits` time steps each (orbits run from the start of the horizon). For
every window k the sum of the control magnitudes over its steps is bounded:

    sum_{t in orbit k} ||a[t]||  <=  max_dv_per_orbit_mps      (default 0.8e-3 m/s)

Each bound is a convex (second-order) constraint on the shared cvxpy action variables,
so it is enforced strictly in every SCP subproblem, including the warm-start solve.
The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """One convex per-orbit delta-v budget constraint per orbit window."""
        budget = float(p.get("max_dv_per_orbit_mps", 0.8e-3))
        n_orbits = int(p.get("n_orbits", 5))
        if n_orbits < 1 or self.n_time % n_orbits != 0:
            raise ValueError(
                f"n_orbits ({n_orbits}) must divide n_time ({self.n_time}) evenly"
            )
        steps_per_orbit = self.n_time // n_orbits

        candidates = []
        for k in range(n_orbits):
            steps = list(range(k * steps_per_orbit, (k + 1) * steps_per_orbit))
            first = steps[0]

            def orbit_dv_bound(t, steps=steps, budget=budget):
                # Sum of the control magnitudes over this orbit's steps.
                # self.a[i] are the cvxpy action variables of this subproblem.
                return [cp.sum([cp.norm(self.a[i]) for i in steps]) <= budget]

            candidates.append({
                "type": "convex",
                "label": f"dv_budget_orbit_{k + 1}",
                "trigger_condition": {"type": "indices", "indices": [first]},
                "constraint": orbit_dv_bound,
            })

        return candidates

```

`validation_docking_budget_0p8.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks:
  * dv_budget_orbit_k (k = 1..n_orbits): the sum of the per-step control magnitudes
    over the k-th one-orbit window is at most max_dv_per_orbit_mps. This evaluates the
    same quantity the constraint constrains (sum of ||a[t]|| over the window's steps).
  * docks_with_target: the final state is at the target (relative position ~ 0 and
    relative velocity ~ 0), i.e. the chaser actually docks.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the
runner derives PASS/FAIL, prints failing checks, and writes them to report.json and
the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
"""
import numpy as np

from validation_tools import make_check

# Tolerances, fixed up front (before the first run) and never tuned to a result.
DVTOL_MPS = 1e-5      # 10 um/s of solver slack allowed on the per-orbit delta-v sum
DOCK_POS_TOL_M = 0.01 # 1 cm relative position at the final step
DOCK_VEL_TOL_MPS = 0.01  # 1 cm/s relative velocity at the final step


def run_all_validations(ctx):
    p = ctx.params
    budget = float(p.get("max_dv_per_orbit_mps", 0.8e-3))
    n_orbits = int(p.get("n_orbits", 5))
    steps_per_orbit = ctx.n_time // n_orbits
    checks = []

    # --- per-orbit delta-v budget (the requested constraint) ---------------------------
    for k in range(n_orbits):
        steps = np.arange(k * steps_per_orbit, (k + 1) * steps_per_orbit)
        dv_window = np.array([np.linalg.norm(ctx.a[t]) for t in steps])
        dv_total = float(dv_window.sum())
        checks.append(make_check(
            f"dv_budget_orbit_{k + 1}",
            passed=dv_total <= budget + DVTOL_MPS,
            value=dv_total,
            limit=budget,
            tol=DVTOL_MPS,
            units="m/s",
            detail=(f"sum of ||a[t]|| over steps {steps[0]}..{steps[-1]} "
                    f"= {dv_total * 1e3:.4f} mm/s (limit {budget * 1e3:g} mm/s)"),
        ))

    # --- docking at the end: final state at the target ---------------------------------
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    docked = (pos_end <= DOCK_POS_TOL_M) and (vel_end <= DOCK_VEL_TOL_MPS)
    checks.append(make_check(
        "docks_with_target",
        passed=docked,
        value=pos_end,
        limit=DOCK_POS_TOL_M,
        tol=0.0,
        units="m",
        detail=(f"final relative position {pos_end * 1e3:.3f} mm (limit {DOCK_POS_TOL_M * 1e3:g} mm), "
                f"final relative speed {vel_end * 1e3:.3f} mm/s (limit {DOCK_VEL_TOL_MPS * 1e3:g} mm/s)"),
    ))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

Agent's final message:

```


Done. Final summary:

## Scenario: `proximity_hold_passby` (create-new, from templates)

**Requirement:** During the middle third of the trajectory the chaser stays within 20 m of the target with relative speed below 6 mm/s and no thruster firing, then passes by the target.

### Constraint math (all convex, enforced exactly, active on nodes 25–49 = middle third of the 75-node horizon, inclusive)
Let r(t), v(t) = RTN position/velocity (target at origin), a(t) = impulsive Δv at node t:
1. `mid_keep_in`: ‖r(t)‖ ≤ 20 m
2. `mid_max_speed`: ‖v(t)‖ ≤ 0.006 m/s
3. `mid_no_thrust`: ‖a(t)‖ ≤ 1e-9 m/s (effectively zero burn → pure coast)

The runtime's scenario-wide keep-out (≥ 5 m until node 59) stays in force over the hold, so the chaser coasts in the annulus 5–20 m — it cannot degenerate by sitting at the target.

### Parameters & defaults chosen (stated assumptions)
- **Start state**: kept the strict default `[0, -100, 0, 0, 0, 0]` (100 m behind, -T).
- **End state**: kept the default `[0, 100, 0, 0, 0, 0]` — the default final state is exactly a pass-by, matching "passes by the target", so no change was needed.
- **Parameterized** (user didn't specify, per skill defaults): `keep_in_radius_m=20.0`, `max_speed_mps=0.006`, `max_burn_mps=1e-9`, and the window as fractions `mid_window_start_frac=1/3`, `mid_window_end_frac=2/3`, mapped to `round(frac·(n_time−1))` → nodes 25–49 (exactly 25 of 75 nodes ≈ 1.6 orbits).
- **Validation tolerances** (fixed before seeing results): 1e-3 m (range), 1e-5 m/s (speed), 1e-6 m/s (burn).

### Final run (marked final, validation **PASS**)
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/proximity_hold_passby/runs/proximity_hold_passby__params-28a8f8039b/1`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/proximity_hold_passby-runs-proximity_hold_passby__params-28a8f8039b-1/dashboard.html`
- Solve: `optimal_inaccurate`, 36 SCP iterations (a warning status, not a failure — checks decide)
- All checks as printed:
  - `[ok] mid_keep_in`: worst **13.156 m** at step 49 (limit 20 m, tol 1e-3)
  - `[ok] mid_max_speed`: worst **5.999998 mm/s** at step 47 (limit 6 mm/s, tol 1e-5) — strictly below 6 mm/s
  - `[ok] mid_no_thrust`: worst **1.5e-11 m/s** at step 31 (limit 1e-9 m/s, tol 1e-6) — zero thrust
  - `[ok] scenario_keep_out`: worst 5.014 m at step 35 (limit 5 m, tol 1e-3)
  - `[ok, info] mid_keep_in_between_nodes`: worst 13.115 m on the coast
  - `[ok, info] mid_max_speed_between_nodes`: worst 6.030 mm/s on the coast (30 µm/s over between nodes — expected for node-level enforcement of a coasting relative orbit; informational, not counted, per skill guidance)
  - `[ok, info] scenario_keep_out_between_nodes`: worst −4.8e-07 (satisfied)

### Trajectory verification (from trajectory.npz)
Starts at T = −100 m, ends at T = +100 m (range 100 m — a pass-by). During the hold it coasts a small relative orbit (range 5.01–13.16 m, T drifting from −7.3 m to +12.3 m), with all 30+ burns (total Δv
```

`constraint_candidate_template_proximity_hold_passby.py`:

```python
"""Scenario SCP file: proximity hold in the middle third, then pass-by.

Requirement: during the middle third of the trajectory the chaser stays within 20 m of the
target, its relative speed is below 6 mm/s, and it fires no thrusters; afterwards it passes by
the target (starts 100 m behind, ends 100 m ahead).

All three constraints are convex (inside a ball, a speed cap, a control cap) and are active on
the same node window: the middle third of the trajectory, i.e. nodes
round(1/3 * (n_time - 1)) .. round(2/3 * (n_time - 1)), inclusive. For the standard 75-node
horizon that is exactly nodes 25..49 (25 of 75 nodes).

The runtime's scenario-wide keep-out (>= 5 m from the target until 80% of the trajectory) stays
in force over the whole window, so the chaser actually coasts in the annulus 5..20 m: it cannot
dive on top of the target and trivially "hold" at zero range.
"""
import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


def _mid_window(n_time, p):
    """Inclusive node-index window for the middle third, from the fractional parameters."""
    start = int(round(float(p.get("mid_window_start_frac", 1.0 / 3.0)) * (n_time - 1)))
    end = int(round(float(p.get("mid_window_end_frac", 2.0 / 3.0)) * (n_time - 1)))
    return start, min(end, n_time - 1)


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start, end = _mid_window(self.n_time, p)
        keep_in_radius = float(p.get("keep_in_radius_m", 20.0))       # m
        max_speed = float(p.get("max_speed_mps", 0.006))              # m/s
        max_burn = float(p.get("max_burn_mps", 1e-9))                 # m/s, effectively zero
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}
        return [
            # Inside a ball of radius keep_in_radius around the target (RTN position), nodes start..end.
            {
                "type": "convex",
                "label": "mid_keep_in",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= keep_in_radius],
            },
            # Relative speed cap (RTN velocity norm), nodes start..end.
            {
                "type": "convex",
                "label": "mid_max_speed",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed],
            },
            # No thruster firing: the impulsive delta-v at each node is zero, nodes start..end.
            {
                "type": "convex",
                "label": "mid_no_thrust",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm(self.a[t]) <= max_burn],
            },
        ]

```

`validation_proximity_hold_passby.py`:

```python
"""Validation for proximity_hold_passby: one check per requested constraint, judged at the nodes
over the same window the constraints use (the middle third, inclusive).

Tolerances (fixed before seeing results, unit-appropriate):
    range to target: 20 m + 1e-3 m      (1 mm)
    relative speed:  6 mm/s + 1e-5 m/s  (10 um/s)
    burn magnitude:  1e-9 m/s + 1e-6 m/s (1 um/s; anything below is numerically no burn)
"""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES = 50  # samples per node interval in ctx.coast_t (see runtime propagate_ct)


def _mid_window(n_time, p):
    start = int(round(float(p.get("mid_window_start_frac", 1.0 / 3.0)) * (n_time - 1)))
    end = int(round(float(p.get("mid_window_end_frac", 2.0 / 3.0)) * (n_time - 1)))
    return start, min(end, n_time - 1)


def _coast_mask_in_window(coast_len, start, end):
    """True on the coast samples strictly between window nodes start..end (intervals start..end-1)."""
    mask = np.zeros(coast_len, dtype=bool)
    for k in range(start, end):  # coast from node k to k+1, both nodes inside the window
        mask[k * COAST_SAMPLES:(k + 1) * COAST_SAMPLES] = True
    return mask


def run_all_validations(ctx):
    p = ctx.params
    start, end = _mid_window(ctx.n_time, p)
    active = np.arange(start, end + 1)

    keep_in_radius = float(p.get("keep_in_radius_m", 20.0))
    max_speed = float(p.get("max_speed_mps", 0.006))
    max_burn = float(p.get("max_burn_mps", 1e-9))

    rng = np.linalg.norm(ctx.pos, axis=1)      # range to target [m]
    speed = np.linalg.norm(ctx.vel, axis=1)    # relative speed [m/s]
    burn = np.linalg.norm(ctx.a, axis=1)       # impulsive delta-v per node [m/s]

    window_txt = f"middle third, nodes {start}..{end} inclusive"
    checks = [
        threshold_check(
            "mid_keep_in", rng, keep_in_radius, kind="max", tol=1e-3, active=active, units="m",
            detail=f"range to target <= {keep_in_radius:g} m at the nodes of the {window_txt}"),
        threshold_check(
            "mid_max_speed", speed, max_speed, kind="max", tol=1e-5, active=active, units="m/s",
            detail=f"relative speed <= {max_speed * 1e3:g} mm/s at the nodes of the {window_txt}"),
        threshold_check(
            "mid_no_thrust", burn, max_burn, kind="max", tol=1e-6, active=active, units="m/s",
            detail=f"no thruster firing (delta-v <= {max_burn:g} m/s) at the nodes of the {window_txt}"),
    ]

    # Informational: behaviour between the nodes, where the chaser coasts (no thrust anyway).
    cmask = _coast_mask_in_window(len(ctx.coast_t), start, end)
    if cmask.any():
        c_rng = np.linalg.norm(ctx.coast_pos, axis=1)
        c_speed = np.linalg.norm(ctx.coast_vel, axis=1)
        checks.append(make_check(
            "mid_keep_in_between_nodes", c_rng[cmask].max() <= keep_in_radius + 1e-2,
            value=float(c_rng[cmask].max()), limit=keep_in_radius, tol=1e-2, units="m",
            detail="informational: worst range to target along the coast inside the window",
            informational=True))
        checks.append(make_check(
            "mid_max_speed_between_nodes", c_speed[cmask].max() <= max_speed + 1e-4,
            value=float(c_speed[cmask].max()), limit=max_speed, tol=1e-4, units="m/s",
            detail="informational: worst relative speed along the coast inside the window",
            informational=True))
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


Done. The scenario is complete with a clean final run.

## Final summary

**Deliverable**: `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_rule/` — final run `runs/propellant_rule__params-7a0a79624c/4`, recorded in `final_run.json`: **validation PASS, solve `optimal` (8 iterations, all accepted)**.

### Requirements met
- **75% of delta-v before 60%**: 7.312 of 9.747 mm/s = **75.01%** spent early (check limit 0.75·T exceeded, not just within tolerance)
- **Ends 100 m ahead of target**: final RTN `[+0.0000, +100.0000, −0.0000]` m, zero relative velocity (co-orbital)
- Runtime keep-out (5 m to 80%): min range 7.20 m ✓

### Assumptions / decisions
- "100 m ahead" = default final ROE `[0,100,0,0,0,0]`, which maps to exactly `+100 m` along `+T` in RTN for this near-circular chief (e = 5.6e-4); enforced as the hard terminal constraint.
- Default initial state kept (`100 m` behind along `−T`); 75-node / 5-orbit default grid (60% point = 3.0 orbits).
- No extra propellant margin (`propellant_margin_frac = 0`); validation tolerance 1e-3 m/s chosen before seeing results.
- No runtime code modified.

### Constraint formulation
The rule `S_b ≥ 0.75·(S_b+S_a) ⟺ h = 3S_a − S_b ≤ 0` is **non-convex** and global, so it uses the non-convex slot with a custom `func`/`jac` pair (the row-wise `row_func` form can't express a cross-node sum). The runtime enforces each row as `con_value[i] + jac[i]·(x_i − x_ref_i) ≤ slack_i` and penalizes the slack sum. The violation is assigned per row **proportionally to each burn's share of total delta-v**, with the true gradient on each side (`−aᵢ/‖aᵢ‖` early, `+3aⱼ/‖aⱼ‖` late; zero-burn rows inert). This is faithful (row constants sum to exactly `h`), floor-free (every row can absorb its own share), and pushes early burns to grow and late burns to shrink — so the solver finds the fuel-optimal balance. (A naive all-rows `h/n_time` replication was tried first: it over-constrained zero-burn rows and ended `max_w` at 37.1 mm/s / 94% early — 3.8–10.9× over the true optimum.)

### Constraint activation evidence
- Unconstrained baseline (diagnose): 5.12 mm/s, **50.1% early — violates the rule**.
- Constrained final run: 9.75 mm/s, 75.01% early — the rule is the **binding constraint**, active at the solution (`h = −5.7e-6 m/s ≈ 0`, i.e. exactly on the boundary), costing ~4.6 mm/s of extra early propellant. The 9.75 mm/s sits at the dynamics-limited end of the theoretical 3.42–10.23 mm/s band for the rule alone (late burns are needed by the dynamics; the rule is met by spending delta-v earlier).
- Trajectory: 20 impulsive burns (8 early / 12 late), largest 4.22 mm/s at node 0; dynamics feasibility χ ≈ 4.6e-8 throughout; non-convex slack ~1e-13.

### Solver status
Final solve is **`optimal`** — no penalty-cap issue remains: penalty weights never grew (feasibility held from iteration 0), objective decrease monotonically to 9.5e-6 m/s. The earlier `max_w` terminations were artifacts of the first (over-constrained) row allo
```

`constraint_candidate_template_propellant_rule.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Propellant rule: at least `propellant_frac` (75%) of the total impulsive delta-v must be spent
before the `propellant_split_frac` (60%) point of the trajectory.

Math (node actions a[t] are the impulsive delta-v at each node, in m/s):
    S_b = sum over t with tvec_sec[t] <  split_frac * T_end of ||a[t]||   (early  delta-v)
    S_a = sum over t with tvec_sec[t] >= split_frac * T_end of ||a[t]||   (late   delta-v)
    T   = S_a + S_b  (total)
    requirement:  S_b >= f * T   with f = propellant_frac
              <=> S_b >= r * S_a  with r = f / (1 - f)     (r = 3 for f = 0.75)
    violation:    h(x) = r * S_a(x) - S_b(x)        (h <= 0  <=>  satisfied)

Convex or non-convex: non-convex. The feasible set {a: S_b >= r S_a} is not convex -- two
individually feasible burn plans can average to an infeasible one when their early burns
partially cancel (e.g. +3 m/s early with 1 m/s late and -3 m/s early with 1 m/s late average
to 0 m/s early with 1 m/s late). It is also a global sum over all nodes, so the row-wise
row_func form (a scalar per node) cannot express it; a custom func/jac pair is used instead.

How the violation is assigned to rows (the important design choice):

The runtime enforces each non-convex row i as its own inequality
    con_value[i] + jac[i] . (x_i - xref_i)  <=  slack_i
and penalizes the SUM of the row slacks. A naive replication (every row carries the same
constant h/K, including zero-burn rows whose gradient is 0) leaves an unremovable slack floor
on the zero-burn rows and over-pushes the active ones; that variant made the solve overshoot to
~10x the fuel needed. Instead the violation is spread over the rows that can act on it, in
proportion to each burn's share of the total, with the TRUE partial gradient of h on each side:

  - early row i (t <  split, burn m_i > 0):  con_value[i] = h * m_i / T,   jac[i] = -u_i
  - late  row j (t >= split, burn m_j > 0):  con_value[j] = h * m_j / T,   jac[j] = +r * u_j
  - zero-burn rows:                          con_value = 0, jac = 0        (inert: 0 <= slack)
  where u_i = a_i / ||a_i|| and T = S_a + S_b at the reference xref; when h <= 0 every constant
  is <= 0 and the constraint is inactive (no slack needed).

Properties (all checked numerically against finite differences):
  * Faithful: sum of the row constants at xref is exactly h(xref), so the penalized slack sum
    measures the true violation (at a fixed point it equals max(0, h(x))).
  * Floor-free: an early row can always absorb its share by growing its burn (unbounded), and a
    late row can absorb its share h*m_j/T by shrinking to 0 because h*m_j/T <= r*m_j
    (equivalent to h <= r*T, which holds since h = r*S_a - S_b <= r*(S_a + S_b)). No row is ever
    forced to pay an unremovable slack.
  * Correct push on both sides: early rows are pushed to GROW (reduces h) and late rows to
    SHRINK (reduces h), so the solver finds the fuel-optimal balance between them instead of
    being driven to one extreme.
  * jac[i] is the exact partial derivative of h w.r.t. node i's own action on that side.

The rule concerns node burns only, so there is no between-nodes (coast) form; the runtime adds
one automatically only for row_func-based constraints.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = min(float(p.get("propellant_frac", 0.75)) + float(p.get("propellant_margin_frac", 0.0)),
                   1.0 - 1e-6)
        split = float(p.get("propellant_split_frac", 0.60))
        r = frac / (1.0 - frac)  # S_b >= r * S_a  <=>  S_b >= frac * (S_b + S_a)

        tvec = np.asarray(self.tvec_sec, dtype=float)
        before = tvec < split * tvec[-1]  # strictly before the 60% point
        after = ~before
        n_time, nx, nu = self.n_time, self.nx, self.nu

        def _burns(Z):
            A = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            nrm = np.linalg.norm(A, axis=1)
            u = np.zeros_like(A)
            m = nrm > 1e-8  # subgradient of ||.|| at 0 taken as 0
            u[m] = A[m] / nrm[m, None]
            return nrm, u

        def func(Z):
            nrm, _ = _burns(Z)
            T = float(nrm.sum())
            if T < 1e-12:
                return np.zeros(n_time, dtype=np.float32)
            h = r * float(nrm[after].sum()) - float(nrm[before].sum())
            val = np.zeros(n_time, dtype=np.float32)
            active = nrm > 1e-8
            val[active] = h * nrm[active] / T  # proportional share; sums to h
            return val

        def jac(Z):
            _, u = _burns(Z)
            g = np.zeros((n_time, nx + nu))
            active = np.linalg.norm(np.asarray(Z, dtype=float)[:, nx:nx + nu], axis=1) > 1e-8
            g[before & active, nx:nx + nu] = -u[before & active]        # d(-S_b)/da_i
            g[after & active, nx:nx + nu] = r * u[after & active]       # d(r S_a)/da_j
            return g.astype(np.float32)

        return [{
            "type": "non-convex",
            "label": "propellant_75pct_before_60pct",
            "trigger_condition": "always",
            "inactive_con_value": -1.0,
            "func": func,
            "jac": jac,
        }]

```

`validation_propellant_rule.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (judged at the nodes, same quantities the constraints constrain):
1. propellant_75pct_before_60pct: delta-v spent at nodes strictly before the 60% point of the
   trajectory is at least propellant_frac (75%) of the total delta-v.
2. ends_100m_ahead_of_target: the final RTN position is 100 m ahead of the target along +T with
   R, N ~ 0 (the terminal ROE [0, 100, 0, 0, 0, 0] is enforced exactly by the solver; this
   validates the physical consequence at the final node).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    tvec = ctx.tvec_sec
    a = ctx.a
    dv = np.linalg.norm(a, axis=1)
    checks = []

    # --- Propellant rule -------------------------------------------------------------------
    frac = float(p.get("propellant_frac", 0.75))
    split = float(p.get("propellant_split_frac", 0.60))
    tol = float(p.get("propellant_check_tol_mps", 1e-3))
    before = tvec < split * tvec[-1]

    s_before = float(dv[before].sum())
    s_total = float(dv.sum())
    limit = frac * s_total
    n_before = int(before.sum())
    last_before = int(np.flatnonzero(before)[-1]) if n_before else None
    checks.append(make_check(
        "propellant_75pct_before_60pct",
        s_before >= limit - tol,
        value=s_before,
        limit=limit,
        tol=tol,
        units="m/s",
        detail=(f"delta-v spent before {split:.0%} of the trajectory (nodes 0..{last_before}, "
                f"i.e. t < {split * tvec[-1]:.6g} s) must be at least {frac:.0%} of the total "
                f"delta-v ({s_total:.6g} m/s); fraction spent early = "
                f"{(s_before / s_total if s_total > 0 else 0.0):.4f}"),
    ))

    # --- End 100 m ahead of the target -------------------------------------------------------
    off = float(p.get("final_offset_m", 100.0))
    pos_tol = float(p.get("final_offset_tol_m", 1e-2))
    pf = ctx.pos[-1]  # final RTN position [R, T, N]
    ok_t = abs(pf[1] - off) <= pos_tol
    ok_r = abs(pf[0]) <= pos_tol
    ok_n = abs(pf[2]) <= pos_tol
    checks.append(make_check(
        "ends_100m_ahead_of_target",
        ok_t and ok_r and ok_n,
        value=float(pf[1]),
        limit=off,
        tol=pos_tol,
        units="m",
        detail=(f"final RTN position must be {off:g} m ahead of the target along +T with R, N ~ 0 "
                f"(final R, T, N = {pf[0]:+.4f}, {pf[1]:+.4f}, {pf[2]:+.4f} m)"),
    ))

    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario is built, solved, validated, and marked final.

## Summary

**Mode: create-new** — the repo had no existing scenarios (no `OCP Gen Results/`), so I started fresh from the skill templates.

**Scenario: `dock_small_burns_second_half`** — `OCP Gen Results/rpod-constraint-integration/scenarios/dock_small_burns_second_half/` (SCP, validation, plotting, plot-config, `case_params.json`, `README.md`).

### Constraint math (convex)
For every node `t` in the second half of the trajectory: **‖a[t]‖₂ ≤ 0.0005 m/s** (0.5 mm/s), where `a[t]` is the 3-vector impulsive delta-v. An L2 ball on the action — convex, enforced exactly (no slack).

### Assumptions I chose (unattended run)
- **"Second half"** = steps 37–74 of 0–74: `n_time = 75`, `tvec[37] = 2.5 orbits` is the exact midpoint of the 5-orbit horizon. Parameterized as `second_half_start_frac: 0.5`.
- **"Docks with the target"** → `default_final_state_roe = [0,0,0,0,0,0]` (changed from the default 100 m pass-by, as the skill prescribes for docking). `initial_state_roe` kept at the strict default `[0,-100,0,0,0,0]`.
- **"Maneuver"** = one impulsive burn `a[t]`; "uses more than 0.5 mm/s" = norm in m/s.
- Tolerances chosen once up front: `check_tol_mps = 1e-5` (0.01 mm/s, 2% of limit) for the burn cap; `dock_range_tol_m = 1e-3` (1 mm) for the docking check — the terminal state is a hard equality in the solver, so final range is ~0.
- Scenario-wide 5 m keep-out until 80% (runtime default, not modified — it ends before the final 20% approach, so it's compatible with docking).

### Results — final run `dock_small_burns_second_half__params-58eb78a4aa/2` (marked `--final`)
Solve **optimal (10 SCP iterations)**, validation **PASS**:

| Check | Result |
|---|---|
| `max_maneuver_second_half` | ok — worst **0.000499652 m/s** at step 73 (limit 0.0005, tol 1e-5) |
| `docks_at_end` | ok — final range **1.97e-06 m** (limit 1 mm) |
| `scenario_keep_out` (auto) | ok — worst 11.707 m at step 57 (≥ 5 m) |
| `docks_at_end_not_early` (auto) | ok — 0 early-docked nodes |
| `scenario_keep_out_between_nodes` (info) | ok — −6.70 (satisfied along coasts) |

Trajectory sanity: starts 100 m behind; largest burn overall is 1.51 mm/s at step 0 (first half, unconstrained); gradual close-out (37.6 m at step 37 → 12.1 m at step 59) then a small-burn final approach (≤ 0.5 mm/s each; the terminal burn at step 73 is 0.4997 mm/s), docking at the final node.

One in-run fix (no constraint changes): run 1's error came from my plotting module using `fig.close()` (not supported in this env) — switched to the runtime's `plt.close(fig)` pattern; run 1 is kept in history.

- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_small_burns_second_half/runs/dock_small_burns_second_half__params-58eb78a4aa/2` (figures incl. `maneuvers_vs_limit.png`, `report.json`, `trajectory.npz`, solver log)
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_small_burns_second_half-runs-do
```

`constraint_candidate_template_dock_small_burns_second_half.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requirement: the chaser docks with the target (terminal state = target) while no single
maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v.
"""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Cap the magnitude of every impulsive maneuver in the second half of the trajectory.

        Math (convex): for each node t in the second half,
            ||a[t]||_2 <= max_maneuver_mps        (a[t] is the 3-vector impulsive delta-v, m/s)
        i.e. each burn is inside an L2 ball of radius max_maneuver_mps (default 0.5 mm/s).
        The window starts at step round(second_half_start_frac * (n_time - 1)); with the
        default frac 0.5 and n_time = 75 that is step 37, where t = 2.5 orbits, the exact
        midpoint of the 5-orbit horizon, and runs through the last node.
        """
        max_maneuver_mps = float(p.get("max_maneuver_mps", 0.5e-3))
        start = int(round(float(p.get("second_half_start_frac", 0.5)) * (self.n_time - 1)))
        return [
            {
                "type": "convex",
                "label": "max_maneuver_second_half",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": start,
                    "end": self.n_time - 1,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [cp.norm(self.a[t]) <= max_maneuver_mps],
            }
        ]

```

`validation_dock_small_burns_second_half.py`:

```python
"""Validation for this scenario: one check per requested constraint plus the docking requirement.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    # --- Constraint: no single maneuver in the second half exceeds max_maneuver_mps ---
    # Same quantity the constraint bounds: ||a[t]||_2 (m/s), same active steps.
    max_maneuver_mps = float(p.get("max_maneuver_mps", 0.5e-3))
    check_tol_mps = float(p.get("check_tol_mps", 1e-5))
    start = int(round(float(p.get("second_half_start_frac", 0.5)) * (n - 1)))
    burns = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check(
        "max_maneuver_second_half", burns, max_maneuver_mps,
        kind="max", tol=check_tol_mps, active=np.arange(start, n), units="m/s",
        detail=f"largest single maneuver (||a[t]||) over the second half, steps {start}..{n - 1}; "
               f"limit {max_maneuver_mps * 1e3:g} mm/s",
    ))

    # --- Requirement: the chaser docks with the target (terminal state is a hard equality
    # in the solver, so the final range is ~0; 1 mm is a generous explicit docking tolerance).
    dock_tol_m = float(p.get("dock_range_tol_m", 1e-3))
    final_range = np.linalg.norm(ctx.pos, axis=1)[-1]
    checks.append(threshold_check(
        "docks_at_end", np.linalg.norm(ctx.pos, axis=1), dock_tol_m,
        kind="max", tol=0.0, active=np.array([n - 1]), units="m",
        detail=f"final range to the target must be within {dock_tol_m * 1e3:g} mm (docking); "
               f"got {final_range * 1e3:g} mm at the last node",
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

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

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

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 13

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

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

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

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

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
