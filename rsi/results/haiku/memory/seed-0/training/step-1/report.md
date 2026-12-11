# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 0.295 mm/s

Agent's final message:

```
The scenario ran and solved to optimality, but it **fails** the delta-v rule: 40.4% of delta-v is spent after the midpoint, against a limit of 30%. The terminal requirement is met.

**Result (final run, `runs/end10m_behind_dv30_post_mid__params-ca6858ce10/1`):**
- Solve: `optimal` (5 iterations).
- `end_10m_behind_target`: PASS. Final RTN position is (-0.0, -10.0, 0.0) m, error 7e-7 m.
- `dv_after_midpoint_fraction`: **FAIL**. 0.00114 m/s after the midpoint out of 0.00282 m/s total, so 40.4% against a 30% limit.
- `scenario_keep_out`: PASS, closest approach 20.2 m (limit 5 m).
- Run exit code 1. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end10m_behind_dv30_post_mid-runs-end10m_behind_dv30_pos-5cff1a904c/dashboard.html`

**Why the delta-v rule is not enforced in the solve:** the scenario API only accepts per-step constraints. "After 50%, at most 30% of total" compares a sum over steps to a fraction of the total, which is non-convex and cannot be written per step. I did not replace it with a different constraint. It is checked exactly in validation and plotted (`dv_cumulative_share.png`), so the optimizer ignores it and the run reports the violation.

**Choices I made:**
- "10 m behind": `default_final_state_roe = [0, -10, 0, 0, 0, 0]`, along -T, 0.1 m tolerance.
- "After 50% of the way": burns at times after 0.5 × horizon, as a share of the sum of all burn magnitudes.
- Start state left at the default `[0, -100, 0, 0, 0, 0]`, since the request did not give one.
- Tolerance on the 30% check: 1e-6 on the fraction.

**Decision for you:** the 30% rule needs one of these to pass:
1. A solver-side budget. This needs a runtime change to support a global constraint, which is outside the scenario folder.
2. A per-burn cap after the midpoint. The solver can enforce it, but it is a different requirement, so I would need your approval for the cap value.
3. Accept the validation-only result as it stands.

**Files:** the scenario is in `OCP Gen Results/rpod-constraint-integration/scenarios/end10m_behind_dv30_post_mid/` (params, constraint, validation, plotting, plot config, README). Nothing was committed, and git was not used.
```

`constraint_candidate_template_end10m_behind_dv30_post_mid.py`:

```python
"""Scenario SCP file: no extra solver constraints.

The terminal point (10 m behind the target) is the scenario's default_final_state_roe, enforced by the
solver. The delta-v budget after 50% of the trajectory is a fraction of the total delta-v (a non-convex
ratio over all steps), which the per-step constraint API cannot express, so it is checked exactly in
validation_end10m_behind_dv30_post_mid.py and plotted in plotting_end10m_behind_dv30_post_mid.py.
"""
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_end10m_behind_dv30_post_mid.py`:

```python
"""Validation: end 10 m behind the target, and at most 30% of total delta-v after 50% of the trajectory."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # 1) Terminal position: 10 m behind the target (along -T), in RTN.
    end_behind = float(p.get("end_behind_m", 10.0))
    pos_tol = float(p.get("end_pos_tol_m", 0.1))
    target_end = np.array([0.0, -end_behind, 0.0])
    end_err = float(np.linalg.norm(ctx.pos[-1] - target_end))
    checks.append(make_check(
        "end_10m_behind_target", end_err <= pos_tol, value=end_err, limit=pos_tol, tol=0.0,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m vs target-relative (0, -{end_behind:g}, 0) m",
    ))

    # 2) Delta-v after the start fraction of the trajectory, as a share of total delta-v (all steps).
    mag = np.linalg.norm(ctx.a, axis=1)
    total = float(np.sum(mag))
    t_start = float(p.get("dv_after_start_frac", 0.5)) * float(ctx.tvec_sec[-1])
    after = ctx.tvec_sec > t_start
    after_sum = float(np.sum(mag[after]))
    frac = after_sum / total if total > 0.0 else 0.0
    limit = float(p.get("dv_after_max_frac", 0.3))
    tol = float(p.get("dv_frac_tol", 1e-6))
    checks.append(make_check(
        "dv_after_midpoint_fraction", frac <= limit + tol, value=frac, limit=limit, tol=tol,
        units="",
        detail=f"delta-v after {t_start:g} s: {after_sum:.6g} m/s of total {total:.6g} m/s",
    ))

    return checks

```

## Run 2

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 1.14 mm/s

Agent's final message:

```
The propellant scenario is built and its final run is marked, but the run **fails** the propellant rule. The solver does not enforce that rule, and the default min-fuel plan spends only about half its delta-v before the 40% point.

**Result (final run `run1`, solve `optimal`, validation FAIL)**
- `propellant_share_before_40pct`: **FAIL**. 50.2% of the total delta-v (1.93 of 3.84 mm/s) falls on steps 0–29, against a required 80%.
- `ends_ahead_of_target`: PASS. The final RTN position is [-0.0, 50.0, 0.0] m.
- `scenario_keep_out`: PASS. Minimum distance 5.80 m, against the 5 m scenario-wide limit.

**Why it fails:** The propellant rule is a sum over all burns compared with the total. Written as "late burns ≤ 0.25 × early burns", it is non-convex, and the scenario API only offers per-step convex constraints or per-row non-convex functions. So I could not add it to the solve. I implemented it as an exact validation check and did not add a solver constraint. The solver's result therefore reflects a min-fuel plan that ignores the rule.

**Files** (new, untracked, in `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_front_loaded/`):
- SCP file (no solver constraints), validation, plotting, plot config, `case_params.json`, `README.md`.
- Run: `runs/propellant_front_loaded__params-f1a184b4ae/run1/`, with `report.json`, `solver_log.txt`, `trajectory.npz`, figures including `propellant_cumulative_share.png`.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_front_loaded-runs-propellant_front_loaded__p-40b4c55ad2/dashboard.html`.

**Assumptions I chose:**
- "The 40% point" is node `floor(0.4 × (n_time − 1))`, and burns at that node count as before it.
- "Ahead" is along-track +T, the target's velocity direction. The terminal state is `default_final_state_roe = [0, 50, 0, 0, 0, 0]`, which gives the 50 m end point.
- The propellant share tolerance is 0.001, and the end-position tolerance is 0.5 m. Both were fixed before the run.
- The scenario-wide keep-out is unchanged.

**Options to make the rule enforced:** (a) add runtime support for whole-trajectory constraints, linearized each SCP iteration, which fits this rule exactly; or (b) accept a sufficient convex restriction, such as a fixed burn direction, which changes the meaning of the rule and needs your approval. I did not do either.

Nothing was committed, and git was not used.
```

`constraint_candidate_template_propellant_front_loaded.py`:

```python
"""Scenario SCP file: propellant_front_loaded.

No solver constraint is added for the propellant rule. "At least 80% of the total delta-v before the
40% point" is an aggregate over all burns (a sum of burn magnitudes compared with the total), which is
not a per-step convex constraint or a per-row non-convex function, so the scenario API cannot enforce
it. It is enforced as an exact validation check (validation_propellant_front_loaded.py) and reported.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_propellant_front_loaded.py`:

```python
"""Validation for propellant_front_loaded.

Checks:
1. Propellant rule: sum of burn magnitudes at steps 0..k40 >= propellant_min_share * total burn, where
   k40 = floor(propellant_window_frac * (n_time - 1)) is the node at the 40% point (inclusive).
2. Terminal position: the final node is propellant_final_ahead_m metres ahead of the target along +T
   (RTN position [0, final_ahead_m, 0]) within final_pos_tol_m.
"""
import numpy as np

from validation_tools import make_check


def propellant_end_index(n_time, frac):
    return int(np.floor(frac * (n_time - 1) + 1e-9))


def run_all_validations(ctx):
    p = ctx.params
    frac = float(p.get("propellant_window_frac", 0.4))
    need = float(p.get("propellant_min_share", 0.8))
    tol = float(p.get("propellant_tol", 1e-3))
    ahead = float(p.get("final_ahead_m", 50.0))
    pos_tol = float(p.get("final_pos_tol_m", 0.5))

    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())
    k40 = propellant_end_index(ctx.n_time, frac)
    early = float(dv[: k40 + 1].sum())
    share = early / total if total > 0.0 else 0.0
    prop_pass = bool(total > 0.0 and share >= need - tol)

    checks = [
        make_check(
            "propellant_share_before_40pct",
            passed=prop_pass,
            value=share,
            limit=need,
            tol=tol,
            worst_index=k40,
            units="fraction",
            detail=(f"early dv {early:.4g} m/s over steps 0..{k40} of total {total:.4g} m/s; "
                    f"need >= {need:g} (tol {tol:g})"),
        )
    ]

    end_err = float(np.linalg.norm(ctx.pos[-1] - np.array([0.0, ahead, 0.0])))
    checks.append(
        make_check(
            "ends_ahead_of_target",
            passed=bool(end_err <= pos_tol),
            value=end_err,
            limit=pos_tol,
            tol=0.0,
            worst_index=ctx.n_time - 1,
            units="m",
            detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m, target [0, {ahead:g}, 0] m",
        )
    )
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. It docks with the target using at most 0.8 mm/s of delta-v in every target orbit. The run is marked final.

**Run:** `dock_dv_cap_0p8mmps_per_orbit__params-7f9e21a058/1`, solve status `optimal` (1 iteration), validation PASS.
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_cap_0p8mmps_per_orbit/runs/dock_dv_cap_0p8mmps_per_orbit__params-7f9e21a058/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_dv_cap_0p8mmps_per_orbit-runs-dock_dv_cap_0p8mmps-c3f02ac28e/dashboard.html`

**Checks (all ok):**

| Check | Worst value | Limit |
|---|---|---|
| dv_orbit_1 | 0.800 mm/s | 0.8 mm/s |
| dv_orbit_2 | 0.754 mm/s | 0.8 mm/s |
| dv_orbit_3 | 0.0000 mm/s | 0.8 mm/s |
| dv_orbit_4 | 0.763 mm/s | 0.8 mm/s |
| dv_orbit_5 | 0.800 mm/s | 0.8 mm/s |
| docks_position_final | 2.6 µm | 1 cm |
| docks_velocity_final | ~0 m/s | 0.1 mm/s |
| scenario_keep_out | 12.0 m | 5 m |
| docks_at_end_not_early | 0 nodes | 0 |

The automatic `scenario_keep_out_between_nodes` check is informational and also satisfied. Total delta-v over the run is 3.1 mm/s across 7 burns. The burn figure and range plot agree with the checks: the chaser closes from 100 m to 0 m over five orbits, and it stays outside the 5 m keep-out until the final approach.

**What I built** (all in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_cap_0p8mmps_per_orbit/`):
- One convex constraint per orbit: the sum of burn magnitudes `Σ‖a_t‖ ≤ 0.8 mm/s` over that orbit's nodes.
- Terminal state set to `[0,0,0,0,0,0]` to dock, rather than the default pass-by. I changed it because the requirement is to dock.
- A per-orbit delta-v bar figure against the cap, plus orbit shading on the dashboard.
- `case_params.json` holds the cap, the orbit count, and the docking and validation tolerances.

**Assumptions and choices:**
- "Delta-v in any single orbit" is the sum of burn magnitudes whose nodes fall in that orbit. This is stricter than the vector sum of the burns.
- Orbit k is the nodes with (k−1)P ≤ t < kP, where P is one target period. The horizon is five orbits.
- Validation tolerance is 1e-6 m/s. Docking is judged at 1 cm position and 0.1 mm/s velocity.
- The scenario-wide 5 m keep-out is unchanged. I did not use it to implement any requested constraint.

Git was blocked in this run, so I did not commit the new scenario folder. It is untracked in the worktree.
```

`constraint_candidate_template_dock_dv_cap_0p8mmps_per_orbit.py`:

```python
"""Scenario SCP file: per-orbit delta-v cap (convex). Docking is the terminal state (default_final_state_roe = 0).

Constraint (RTN-independent, on the impulsive burns a[t] in m/s), for each target orbit k = 1..n_orbits:
    sum_{t in orbit k} ||a[t]||_2 <= dv_limit_mps_per_orbit      (default 0.8 mm/s)
Sum of burn magnitudes per orbit (conservative: not the vector sum of the burns in that orbit).
Orbit k holds the nodes with (k-1)*P <= tvec_sec < k*P, P = tvec_sec[-1] / n_orbits.
Each orbit's sum is one convex constraint, triggered on its first node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def orbit_indices(tvec_sec, n_orbits):
    """List of node-index arrays, one per orbit (nodes assigned by their time)."""
    tvec_sec = np.asarray(tvec_sec, dtype=float)
    period = tvec_sec[-1] / n_orbits
    orbit = np.minimum(np.floor(tvec_sec / period + 1e-9).astype(int), n_orbits - 1)
    return [np.flatnonzero(orbit == k) for k in range(n_orbits)]


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        limit = float(p.get("dv_limit_mps_per_orbit", 0.0008))
        n_orbits = int(p.get("n_orbits", 5))
        cands = []
        for k, idx in enumerate(orbit_indices(self.tvec_sec, n_orbits)):
            idx = [int(i) for i in idx]
            if not idx:
                continue
            cands.append({
                "type": "convex",
                "label": f"dv_orbit_{k + 1}",
                "trigger_condition": {"type": "indices", "indices": [idx[0]]},
                # t is the trigger node; the constraint sums the burns of the whole orbit
                "constraint": lambda t, idx=idx, limit=limit: [
                    sum(cp.norm(self.a[j]) for j in idx) <= limit
                ],
            })
        return cands

```

`validation_dock_dv_cap_0p8mmps_per_orbit.py`:

```python
"""Validation: one check per orbit for the delta-v cap, plus the docking end state.

Checks:
  dv_orbit_k          sum of ||a|| over orbit k <= dv_limit_mps_per_orbit + dv_tol_mps   [m/s]
  docks_position_final  |r_N| <= docking_pos_tol_m + 1e-4 m                              [m]
  docks_velocity_final  |v_N| <= docking_vel_tol_mps + 1e-6 m/s                          [m/s]
"""
import numpy as np

from validation_tools import make_check


def orbit_indices(tvec_sec, n_orbits):
    tvec_sec = np.asarray(tvec_sec, dtype=float)
    period = tvec_sec[-1] / n_orbits
    orbit = np.minimum(np.floor(tvec_sec / period + 1e-9).astype(int), n_orbits - 1)
    return [np.flatnonzero(orbit == k) for k in range(n_orbits)]


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("dv_limit_mps_per_orbit", 0.0008))
    tol = float(p.get("dv_tol_mps", 1e-6))
    n_orbits = int(p.get("n_orbits", 5))
    pos_tol_m = float(p.get("docking_pos_tol_m", 0.01))
    vel_tol_mps = float(p.get("docking_vel_tol_mps", 1e-4))

    checks = []
    norms = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    for k, idx in enumerate(orbit_indices(ctx.tvec_sec, n_orbits)):
        total = float(np.sum(norms[idx])) if idx.size else 0.0
        worst = int(idx[np.argmax(norms[idx])]) if idx.size else None
        checks.append(make_check(
            f"dv_orbit_{k + 1}", total <= limit + tol, value=total, limit=limit, tol=tol,
            worst_index=worst, units="m/s",
            detail=f"sum of burn magnitudes in orbit {k + 1} (nodes {int(idx[0])}..{int(idx[-1])})"
            if idx.size else f"orbit {k + 1} has no nodes"))

    r_f = float(np.linalg.norm(ctx.pos[-1]))
    v_f = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "docks_position_final", r_f <= pos_tol_m + 1e-4, value=r_f, limit=pos_tol_m, tol=1e-4,
        worst_index=int(ctx.n_time - 1), units="m",
        detail="chaser RTN position at the final node relative to the target"))
    checks.append(make_check(
        "docks_velocity_final", v_f <= vel_tol_mps + 1e-6, value=v_f, limit=vel_tol_mps, tol=1e-6,
        worst_index=int(ctx.n_time - 1), units="m/s",
        detail="chaser RTN velocity at the final node relative to the target"))
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `close_approach_10m_third` runs and passes all checks. It is marked as the final run.

**Constraint (convex, enforced exactly at one node)**
- The node is `k = n_time // 3`, one third of the way through the trajectory (step 25 of 75).
- At that node, the RTN range to target satisfies `||r[k]|| <= 10 m`. Staying inside a ball is convex, so it is written as a CVXPY constraint.

**Requested end state**
- The chaser ends 100 m ahead, using the default final state `[0, 100, 0, 0, 0, 0]` ROE. I did not change it.

**Parameters and defaults I chose**
- `close_approach_radius_m` = 10.0 m (requested).
- `final_tol_m` = 0.5 m (my choice, for the end-state check).
- `initial_state_roe` = `[0, -100, 0, 0, 0, 0]` (default, unchanged).
- I fixed the one-third node at `n_time // 3` in code rather than parameterizing it. Say if you want it exposed as a fraction.

**Run result** (`--final --tag baseline`, exit 0)
- Solve: optimal, 16 iterations. Validation: PASS.
- `close_approach_within_radius`: worst 10 m at step 25 (9298 s), limit 10 m, tolerance 1e-3. OK.
- `ends_100m_ahead`: worst 1.3e-6 m at step 74, limit 0.5 m. OK.
- `scenario_keep_out`: worst 5.18 m at step 28, limit 5 m. OK.
- `scenario_keep_out_between_nodes`: informational only, 0.00026 at step 27. Not counted toward PASS/FAIL.
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/close_approach_10m_third/runs/close_approach_10m_third__close_approach_radius_m-10__final_tol_m-0.5/baseline/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/close_approach_10m_third-runs-close_approach_10m_third-76bd330463/dashboard.html`

**Trajectory check**
The range profile goes from 100 m at the start, to exactly 10.0 m at step 25, down to a minimum of about 5.2 m at steps 27–28, back out to about 33 m around step 40, then to 100 m at the end. So the approach and departure match the request.

**Note for you**
The constraint is only active at the one node. The solver places the chaser exactly on the 10 m limit there and then dips to about 5.2 m just after. That dip is not a violation, because nothing constrains the trajectory between nodes or after this node. It does sit at the scenario-wide 5 m keep-out. If you want the chaser to stay near 10 m on the way through, that would be a new requirement.

I wrote only inside the new scenario folder and did not change any existing scenario or shared runtime code. The repository had no existing `OCP Gen Results` folder, so this was a create-new run. No git commands were used.
```

`constraint_candidate_template_close_approach_10m_third.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Close approach: at one third of the way through the trajectory (node n_time // 3) the chaser
must be within a ball of radius R of the target. The ball is convex (staying inside a ball),
so it is written as a CVXPY constraint and enforced exactly at that node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("close_approach_radius_m", 10.0))
        k = self.n_time // 3  # one third of the way through the trajectory (node index)
        return [
            {
                "type": "convex",
                "label": "close_approach_within_radius",
                "trigger_condition": {"type": "time_window_idx", "start": k, "end": k, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius],
            },
        ]

```

`validation_close_approach_10m_third.py`:

```python
"""Validation for this scenario: one check per requested constraint, plus the requested end state.

Checks the same quantity as the constraint (RTN range to target) at the same node, n_time // 3.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    radius = float(p.get("close_approach_radius_m", 10.0))
    k = ctx.n_time // 3
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check(
        "close_approach_within_radius", rng, radius, kind="max", tol=1e-3,
        active=np.array([k]), units="m"))

    # Requested end state: 100 m ahead of the target, i.e. the ROE terminal state is reached.
    target_final = np.asarray(p.get("default_final_state_roe", [0.0, 100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    final_tol = float(p.get("final_tol_m", 0.5))
    err = float(np.max(np.abs(ctx.s[-1] - target_final)))
    checks.append(make_check(
        "ends_100m_ahead", passed=err <= final_tol, value=err, limit=final_tol, tol=final_tol,
        worst_index=ctx.n_time - 1, units="m",
        detail="max |s[end] - default_final_state_roe| (ROE, m)"))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The fly-around scenario `flyaround_20_30m_middle_third` is written, runs, and passes all counted checks. The run is marked final.

**Result:** solve optimal (11 iterations), validation **PASS**.

| Check | Result |
|---|---|
| `flyaround_min_range` (r ≥ 20 m, middle third) | PASS, worst 20.0422 m at step 28 (limit 20, tol 0.001) |
| `flyaround_max_range` (r ≤ 30 m, middle third) | PASS, worst 30 m at step 50 (limit 30, tol 0.001) |
| `scenario_keep_out` (runtime's 5 m keep-out) | PASS, worst 20.0422 m at step 28 |
| `docks_at_end_not_early` | not reported in the run output, so it did not fire |
| `flyaround_angular_sweep` (informational) | 171.1° max angle from the window's first node |
| `flyaround_min_range_between_nodes` (informational) | 1.9e-6 m above the bound on the coast, within tolerance |

The R–T plane shows the chaser swinging around the target inside the 20–30 m band during the middle third, not just holding at one bound. The range plot shows it touching 20 m and 30 m several times.

**Final run folder:**
`OCP Gen Results/rpod-constraint-integration/scenarios/flyaround_20_30m_middle_third/runs/flyaround_20_30m_middle_third__r_max_m-30__r_min_m-20__range_tol_m-0.001/1/`

**Dashboard:**
`OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/flyaround_20_30m_middle_third-runs-flyaround_20_30m_mid-9785000e39/dashboard.html`

**Constraint math (RTN, r = ‖r(t)‖, window = nodes n//3 … 2n//3 inclusive):**
- `flyaround_max_range` (convex): r ≤ 30 m, enforced exactly.
- `flyaround_min_range` (non-convex): 20 m − r ≤ 0, enforced softly with slack and also along the coasts between nodes.

**Choices I made:**
- **Mode:** create-new from `templates/`. The request said "create new (clone and extend)" but named no source scenario, so there was nothing to clone. No existing scenarios were present in the output folder either.
- **Parameters:** `r_min_m` = 20, `r_max_m` = 30, `range_tol_m` = 0.001 (1 mm). The window is fixed to the middle third rather than parameterized, since the request named it.
- **States:** `initial_state_roe` kept at `[0, -100, 0, 0, 0, 0]`. `default_final_state_roe` kept at `[0, 100, 0, 0, 0, 0]` (pass-by), since the request gave no end state and the window does not reach the end.
- **"Flies around":** I made the sweep angle an informational check rather than a pass/fail threshold, because the request gave no angle to require.

**Notes:**
- The max-range bound is active at several nodes, which is expected for an enforced upper bound.
- The min-range bound is enforced at nodes and softly between them, so the coast can dip marginally below 20 m. The between-node value is 1.9e-6 m, far inside the 1 mm informational tolerance.
- I did not run `--diagnose`, since nothing failed.

Files are in `OCP Gen Results/rpod-constraint-integration/scenarios/flyaround_20_30m_middle_third/`: the SCP constraint file, validation, plotting and plot-config modules, `case_params.json`, and `README.md`. I did not modify any shared runtime co
```

`constraint_candidate_template_flyaround_20_30m_middle_third.py`:

```python
"""Scenario SCP file: fly-around at 20-30 m from the target during the middle third of the trajectory.

Range r(t) = ||r_RTN(t)|| must satisfy r_min <= r(t) <= r_max for every node in the middle third
(indices n//3 .. 2n//3, inclusive).
  - upper bound r <= r_max is convex (a ball around the target): enforced exactly.
  - lower bound r >= r_min is non-convex (outside a ball): row_func, enforced softly with slack and
    also along the coasts between nodes by the runtime.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_min = float(p.get("r_min_m", 20.0))
        r_max = float(p.get("r_max_m", 30.0))
        window = {
            "type": "time_window_idx",
            "start": self.n_time // 3,
            "end": 2 * self.n_time // 3,
            "end_inclusive": True,
        }
        return [
            {
                "type": "convex",
                "label": "flyaround_max_range",
                "trigger_condition": window,
                # ||r|| <= r_max
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_max],
            },
            {
                "type": "non-convex",
                "label": "flyaround_min_range",
                "trigger_condition": window,
                # r_min - ||r|| <= 0  (feasible when the chaser is at least r_min away)
                "row_func": lambda z_row, psi_row: r_min
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_flyaround_20_30m_middle_third.py`:

```python
"""Validation: range to target stays within [r_min, r_max] at every node of the middle third."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_min = float(p.get("r_min_m", 20.0))
    r_max = float(p.get("r_max_m", 30.0))
    tol = float(p.get("range_tol_m", 1e-3))
    n = ctx.n_time
    window = np.arange(n // 3, 2 * n // 3 + 1)

    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = [
        threshold_check("flyaround_min_range", rng, r_min, kind="min", tol=tol, active=window, units="m"),
        threshold_check("flyaround_max_range", rng, r_max, kind="max", tol=tol, active=window, units="m"),
    ]

    # Informational: how far the chaser moves around the target in its direction as seen from the target
    # during the window (max angle between its position direction and the first node of the window).
    u = ctx.pos[window] / rng[window, None]
    ang_deg = np.rad2deg(np.arccos(np.clip(u @ u[0], -1.0, 1.0)))
    checks.append(make_check(
        "flyaround_angular_sweep", passed=True, value=float(ang_deg.max()), units="deg",
        detail="max angle between the position direction and its first window node (informational)",
        informational=True,
    ))
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 7

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 10

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

## Run 11

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (starting skill)
Agent's own verdict: **PASS**
Solver status: optimal
