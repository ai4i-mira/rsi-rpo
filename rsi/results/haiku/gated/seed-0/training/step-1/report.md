# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- the chaser reaches the target too early and waits there

Agent's final message:

```
The scenario ran to an optimal solve, but validation FAILS on one check: the chaser reaches the target at step 72 and waits there, which the runner counts as docking early. The cooldown itself is satisfied.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_dock/`)
- **Cooldown:** 75 nodes over 5 orbits gives a spacing of about 372 s, so 18 min needs 3 nodes (18.6 min). The SCP cannot express "at most one burn per window" exactly, so burns are restricted to every third node. Any two allowed burns are then at least 18.6 min apart. This is a sufficient restriction, not an exact encoding.
- **Dock:** the terminal ROE state is set to zero (the target) instead of the pass-by default.
- **Validator:** checks the real gap between burns in the solution, not the grid rule.
- **Parameters:** `cooldown_min` = 18, `burn_tol_mps` = 1 µm/s, initial state unchanged.

**Results (final run `thruster_cooldown_dock-b3ba6d7e/t-0f4c3a`)**

| Check | Result |
|---|---|
| Solve | optimal (6 iterations) |
| `thruster_cooldown` | ok: 7 burns at nodes 0, 6, 9, 30, 45, 60, 72; smallest gap 18.60 min vs 18 min |
| `scenario_keep_out` | ok: worst 10.09 m vs 5 m limit |
| `docks_at_end_not_early` | **FAIL**: chaser at target from step 72 (the last two nodes are 73–74) |

**Why the docking check fails:** the requirement has no approach phase, so the cheapest solution arrives at the target one node early and holds there. I did not fix this by adding an unrequested standoff or setting `allow_early_docking`. The runner's own suggestions are a standoff at a window start or `allow_early_docking` only if the prompt asks for early arrival. Choose one of these:
1. Add an approach requirement, such as a standoff distance over a window ending before step 72.
2. Set `allow_early_docking: true` if arriving early and waiting is acceptable.
3. Accept the FAIL as the result.

**Corrections made during the run**
- My first run used a 1 mm/s burn threshold. The solution's real burns were 0.04–0.6 mm/s, so only one burn registered and the cooldown check passed vacuously. I lowered the threshold to 1 µm/s and reran. The first run is kept in `runs/thruster_cooldown_dock-4b1f5b60/`, and the final marker now points to the second run.
- Batch-mode assumptions: "dock" means ending at the target, and burns count above 1 µm/s.

I did not commit anything, and git was not used in this run.
```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: thruster cooldown constraint for the docking scenario.

Requirement: after each burn the thruster needs `cooldown_min` minutes to cool before it can fire
again. Burns are impulsive at the nodes, so the rule is a minimum spacing between burn nodes.

Implementation (sufficient, convex): burns are allowed only on every `stride`-th node, where
stride = ceil(cooldown / dt). Any two allowed burns are then at least stride * dt >= cooldown apart.
The validator independently checks the real gap between the burns of the solution.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = 60.0 * float(p.get("cooldown_min", 18.0))
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        stride = int(np.ceil(cooldown_s / dt - 1e-9))
        off_grid = [t for t in range(self.n_time) if t % stride != 0]
        return [
            {
                "type": "convex",
                "label": "burn_cooldown_grid",
                "trigger_condition": {"type": "indices", "indices": off_grid},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_thruster_cooldown_dock.py`:

```python
"""Validation: the real thruster cooldown on the solution, plus the docking check (automatic).

A burn is a node whose impulsive delta-v magnitude exceeds burn_tol_mps. The check is the smallest
time between consecutive burns; it must be at least cooldown_min minutes.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown_s = 60.0 * float(p.get("cooldown_min", 18.0))
    burn_tol = float(p.get("burn_tol_mps", 1e-6))
    tol_s = 1e-3

    burn_mag = np.linalg.norm(ctx.a, axis=1)
    burn_nodes = np.flatnonzero(burn_mag > burn_tol)
    if burn_nodes.size < 2:
        detail = f"{burn_nodes.size} burn(s) above {burn_tol * 1e3:g} mm/s; no pair to space"
        return [make_check("thruster_cooldown", True, value=None, limit=cooldown_s, tol=tol_s,
                           units="s", detail=detail)]

    burn_times = ctx.tvec_sec[burn_nodes]
    gaps = np.diff(burn_times)
    worst = int(np.argmin(gaps))
    min_gap = float(gaps[worst])
    detail = (f"{burn_nodes.size} burns above {burn_tol * 1e3:g} mm/s at nodes {burn_nodes.tolist()}; "
              f"smallest gap {min_gap / 60:.2f} min between nodes {int(burn_nodes[worst])} and "
              f"{int(burn_nodes[worst + 1])}, need {cooldown_s / 60:g} min")
    return [make_check("thruster_cooldown", min_gap >= cooldown_s - tol_s, value=min_gap,
                       limit=cooldown_s, tol=tol_s, worst_index=int(burn_nodes[worst]),
                       units="s", detail=detail)]

```

## Run 2

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 1.27 mm/s

Agent's final message:

```
The propellant rule fails on the final run: 50.1% of the delta-v is spent before the 60% point, against a required 75%. The run is marked final, as the batch asked, so this stands as the result.

**Result (final run `propellant_75_before_60-c454e633/1`)**
- Solve status: optimal, 1 iteration.
- `propellant_75pct_before_60pct`: **FAIL**, worst 0.500954 (50.10%) against a limit of 0.75 (tol 0.001). The early window covers 45 nodes (indices 0–44, time fraction below 0.6).
- `scenario_keep_out`: ok, closest approach 8.58 m against a 5 m limit up to step 59.
- Informational `scenario_keep_out_between_nodes`: ok.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_75_before_60-runs-propellant_75_before_60-c454e633-1/dashboard.html`

**Why the rule is not enforced in the solver**
The rule compares delta-v spent early against total delta-v. That is a difference of two convex sums across all time steps. The runtime's convex constraints act one step at a time, and its non-convex constraints act one row at a time, so neither can express it. An exact enforced form would need reference-linearized terms built on runtime parameters, which the skill's guardrails forbid. So the scenario has no solver constraint. Its only check is a validation on the solved trajectory, and the failing result is the unconstrained minimum-propellant pass-by.

**Decisions I made (no one was available to ask)**
- Scenario label `propellant_75_before_60`, created in `OCP Gen Results/rpod-constraint-integration/scenarios/`.
- Start state left at the default `[0, -100, 0, 0, 0, 0]`, since you gave no other start.
- End state set explicitly to `[0, 100, 0, 0, 0, 0]`, 100 m ahead, which matches the default.
- "Before the 60% point" means nodes whose time fraction `tvec_sec[t]/tvec_sec[-1]` is below 0.6.
- Delta-v per node is the norm of the burn `a[t]`.
- Validation tolerance 0.001 on the fraction, chosen before any results.

**Options to make this enforceable**
1. Add runtime support for cumulative or reference-linearized constraints, then encode the rule as a convex restriction.
2. Relax the rule, for example to a per-burn cap or a different early fraction, if that is acceptable for the mission.

I did not run `--diagnose`, since no solver constraint exists to diagnose. Nothing was committed, and git was not used.
```

`constraint_candidate_template_propellant_75_before_60.py`:

```python
"""Scenario SCP file for the propellant rule (75% of total delta-v before the 60% point).

No solver constraint is added here. The rule couples the total delta-v over all steps (a difference of
convex sums), which the runtime cannot express per step (convex lambdas) or per row (non-convex row_func).
The rule is therefore judged by the validation check on the solved trajectory (validation_*.py).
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

`validation_propellant_75_before_60.py`:

```python
"""Validation for the propellant rule: at least 75% of the total delta-v is spent before the 60% point.

"Before the 60% point" = nodes whose time fraction tvec_sec[t] / tvec_sec[-1] is below 0.6.
Delta-v per node = ||a[t]|| (impulsive burn magnitude, physical units).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    frac_min = float(p.get("propellant_min_frac", 0.75))
    time_frac = float(p.get("propellant_by_time_frac", 0.6))
    tol = float(p.get("propellant_tol", 1e-3))

    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    total = float(dv.sum())
    t_frac = np.asarray(ctx.tvec_sec, dtype=float) / float(ctx.tvec_sec[-1])
    early = t_frac < time_frac
    early_count = int(np.count_nonzero(early))

    if total <= 0.0:
        return [make_check("propellant_75pct_before_60pct", False, value=0.0, limit=frac_min, tol=tol,
                           units="fraction", detail="no delta-v in the trajectory")]

    frac = float(dv[early].sum()) / total
    passed = bool(frac >= frac_min - tol)
    detail = (f"{frac * 100:.2f}% of total delta-v {total:.4g} spent at nodes with time fraction < {time_frac:g} "
              f"({early_count} nodes); required >= {frac_min * 100:g}%")
    return [make_check("propellant_75pct_before_60pct", passed, value=frac, limit=frac_min, tol=tol,
                       units="fraction", detail=detail)]

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `dock_dv_cap_0p8mms_per_orbit` docks the chaser with the target and passes every check. Its run is marked final.

**Result:** solve `optimal`, validation **PASS**. Every counted check passed:

| Check | Worst value | Limit |
|---|---|---|
| `dv_budget_orbit_0` | 0.799998 mm/s | 0.8 mm/s |
| `dv_budget_orbit_1` | 0.753674 mm/s | 0.8 mm/s |
| `dv_budget_orbit_2` | 3.6e-7 mm/s | 0.8 mm/s |
| `dv_budget_orbit_3` | 0.762978 mm/s | 0.8 mm/s |
| `dv_budget_orbit_4` | 0.799998 mm/s | 0.8 mm/s |
| `dock_final_position` | 2.6e-6 m | 1 mm |
| `dock_final_velocity` | 2e-12 m/s | 1e-5 m/s |
| `scenario_keep_out` | 12.03 m | 5 m |
| `docks_at_end_not_early` | 0 nodes | 0 |

The informational `scenario_keep_out_between_nodes` value (−6.95) is not counted.

**Constraint:** for each target orbit k (k = 1..5), the sum of ‖a[t]‖ over the nodes in that orbit is at most 0.8 mm/s. It is convex, so it is enforced exactly. The scenario has five candidates, `dv_budget_orbit_0` to `dv_budget_orbit_4`.

**Decisions I made:**
- **Orbit assignment:** node t belongs to orbit floor(t_sec / T), with T = total horizon / 5 and the final node counted in orbit 5. The horizon is 75 nodes, so orbit boundaries fall between nodes, not on them.
- **Final state:** changed from the pass-by default to `[0, 0, 0, 0, 0, 0]`, because the requirement is to dock.
- **Initial state:** kept at the default `[0, -100, 0, 0, 0, 0]`.
- **Tolerance:** the validation allows 0.001 mm/s of solver slack above the cap. I chose it before seeing results and did not change it.
- **Parameters:** `max_dv_per_orbit_mm_s = 0.8` and `dv_check_tol_mm_s = 0.001` are in `case_params.json`. The docking tolerances (1 mm, 1e-5 m/s) are fixed in the validation file.
- **Scenario-wide keep-out:** not changed. It is 5 m until 80% of the trajectory, and the chaser stays outside it.

**Solve notes:** the solver converged in one iteration. The run printed cvxpy warnings about the SCIPY backend and a non-DPP parameterized problem. These come from the runtime, not the scenario.

**Files** (in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_cap_0p8mms_per_orbit/`):
- `constraint_candidate_template_dock_dv_cap_0p8mms_per_orbit.py`
- `validation_dock_dv_cap_0p8mms_per_orbit.py`
- `plotting_dock_dv_cap_0p8mms_per_orbit.py`
- `plot_config_dock_dv_cap_0p8mms_per_orbit.py`
- `case_params.json`
- `README.md`

**Final run folder:** `runs/dock_dv_cap_0p8mms_per_orbit-67d5e3cb/1/`, with `final_run.json` pointing to it. It contains `report.json`, `solver_log.txt`, `trajectory.npz`, and `figs/dv_per_orbit_vs_cap.png`.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_dv_cap_0p8mms_per_orbit-runs-dock_dv_cap_0p8mms_per_orbit-67d5e3cb-1/dashboard.html`

I did not use git in this run.
```

`constraint_candidate_template_dock_dv_cap_0p8mms_per_orbit.py`:

```python
"""Scenario SCP file: per-orbit delta-v budget for a docking approach.

Constraint: in each target orbit k (k = 0..4), the sum of the impulsive delta-v magnitudes
of the burns at the nodes in that orbit is at most max_dv_per_orbit_mm_s.

    sum_{t in orbit k} ||a[t]||  <=  cap        (cap in m/s = max_dv_per_orbit_mm_s * 1e-3)

Convex: a sum of norms of decision variables is convex, so it is enforced exactly. Each orbit
is one candidate whose trigger is its last node, so the constraint is added once per orbit.
Orbit membership uses the node times: node t belongs to orbit floor(tvec[t] / period),
with the final node (t = 5 periods) assigned to orbit 4.

The docking requirement itself is the terminal state (default_final_state_roe = zeros in
case_params.json), which the runtime enforces.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cap = float(p.get("max_dv_per_orbit_mm_s", 0.8)) * 1e-3  # m/s
        period = float(self.tvec_sec[-1]) / 5.0
        orbit_of = [min(int(np.floor(float(tv) / period + 1e-9)), 4) for tv in self.tvec_sec]

        candidates = []
        for k in range(5):
            idx = [t for t in range(self.n_time) if orbit_of[t] == k]
            if not idx:
                continue
            candidates.append({
                "type": "convex",
                "label": f"dv_budget_orbit_{k}",
                "trigger_condition": {"type": "indices", "indices": [idx[-1]]},
                "constraint": (lambda t, idx=idx: [sum(cp.norm(self.a[j]) for j in idx) <= cap]),
            })
        return candidates

```

`validation_dock_dv_cap_0p8mms_per_orbit.py`:

```python
"""Validation: per-orbit delta-v budget, plus the docking end state.

Same orbit assignment as the constraint file: node t belongs to orbit floor(tvec[t] / period),
with the final node in orbit 4. Each check sums ||a[t]|| over the orbit's nodes in mm/s and
compares it with the cap: sum <= cap + tol.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    cap = float(p.get("max_dv_per_orbit_mm_s", 0.8))        # mm/s
    tol = float(p.get("dv_check_tol_mm_s", 1e-3))            # mm/s, solver feasibility slack
    period = float(ctx.tvec_sec[-1]) / 5.0
    orbit_of = np.minimum(np.floor(np.asarray(ctx.tvec_sec, dtype=float) / period + 1e-9).astype(int), 4)

    burn_mm_s = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1) * 1e3  # mm/s per node

    for k in range(5):
        idx = np.where(orbit_of == k)[0]
        if idx.size == 0:
            continue
        total = float(burn_mm_s[idx].sum())
        worst = int(idx[np.argmax(burn_mm_s[idx])])
        checks.append(make_check(
            f"dv_budget_orbit_{k}",
            passed=bool(total <= cap + tol),
            value=total,
            limit=cap,
            tol=tol,
            worst_index=worst,
            units="mm/s",
            detail=f"orbit {k + 1}: total delta-v over nodes {int(idx[0])}-{int(idx[-1])}; "
                   f"worst single burn at node {worst} ({float(burn_mm_s[worst]):.4g} mm/s)",
        ))

    # Docking: the final node is at the target (RTN position and velocity both zero).
    rtn = np.asarray(ctx.rtn, dtype=float)
    checks.append(threshold_check(
        "dock_final_position", np.linalg.norm(rtn[-1:, :3], axis=1), limit=0.0,
        kind="max", tol=1e-3, units="m",
    ))
    checks.append(threshold_check(
        "dock_final_velocity", np.linalg.norm(rtn[-1:, 3:], axis=1), limit=0.0,
        kind="max", tol=1e-5, units="m/s",
    ))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `approach10m_third_retreat100m` solved to optimality in 22 SCP iterations, passes all its checks, and is marked as the final run.

**Mode:** create-new. There was no source scenario to clone, and the `OCP Gen Results/` folder did not exist yet, so I created it.

**Constraint (convex):** at the close-approach node k_c = round(1/3 × 74) = **25** (of 0 to 74), the RTN range to target satisfies ‖r‖ ≤ **10 m**. Written as a ball centred on the target, so it is enforced exactly at that node.

**Boundary states:**
- Initial: `[0, -100, 0, 0, 0, 0]`, the default, unchanged.
- Final: `[0, 100, 0, 0, 0, 0]`, the default, unchanged. It is about 100 m ahead along +T.

**Parameters (`case_params.json`):** `close_approach_radius_m` = 10, `close_approach_frac` = 1/3, `range_tol_m` = 0.001, `end_ahead_m` = 100, `end_tol_m` = 1. I chose the two tolerances before the run and did not change them afterwards.

**Result:** final run `runs/approach10m_third_retreat100m-c7344860/1`
- Solve: optimal (22 iterations). Validation: PASS.
- `close_approach_10m`: range at step 25 is 10.0 m (limit 10, tol 0.001). PASS.
- `end_100m_ahead`: final along-track T = 100.00 m, final range = 100.00 m (limit 100, tol 1). PASS.
- `scenario_keep_out`: minimum 5.15 m at step 28 (limit 5). PASS. This is the runtime's scenario-wide check, not one I wrote.
- `scenario_keep_out_between_nodes`: informational, value 0.0001 m. Not counted.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/approach10m_third_retreat100m-runs-approach10m_third_retreat100m-c7344860-1/dashboard.html`

**Trajectory check:** I read the range profile from `trajectory.npz`. It starts at 100 m, falls to 10.0 m at node 25, continues in to about 5.2 m around nodes 27 and 28, then moves out and ends at 100 m.

**Interpretation to review:** the requirement only says "within 10 m" at one third of the way through. The solution meets that, but it does not stop at 10 m. It passes through the 10 m point and goes to about 5 m before leaving. If the intent is that the chaser turns back at 10 m, that needs a separate constraint, for example a minimum range after node 25. I did not add one because the request did not specify it.
```

`constraint_candidate_template_approach10m_third_retreat100m.py`:

```python
"""Scenario SCP file: close approach to 10 m at one third of the trajectory, then retreat to 100 m ahead.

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
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        radius = float(p.get("close_approach_radius_m", 10.0))
        frac = float(p.get("close_approach_frac", 1.0 / 3.0))
        # Node index one third of the way through the trajectory (75 nodes -> node 25).
        idx = int(round(frac * (self.n_time - 1)))
        idx = min(max(idx, 0), self.n_time - 1)

        return [
            {
                # Range to target <= radius at the single close-approach node.
                # Ball centred on the target: convex (enforced exactly at the node).
                "type": "convex",
                "label": "close_approach_10m",
                "trigger_condition": {"type": "indices", "indices": [idx]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius
                ],
            },
        ]

```

`validation_approach10m_third_retreat100m.py`:

```python
"""Validation for this scenario: one check per requested constraint, plus the requested end state.

Checks use the same quantities and steps as the constraint: RTN range to target at the
close-approach node (index round(frac * (n_time - 1))), and the final RTN position.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    radius = float(p.get("close_approach_radius_m", 10.0))
    frac = float(p.get("close_approach_frac", 1.0 / 3.0))
    tol = float(p.get("range_tol_m", 1e-3))
    idx = int(round(frac * (ctx.n_time - 1)))
    idx = min(max(idx, 0), ctx.n_time - 1)

    # 1) Close approach: range to target <= radius at the close-approach node.
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check(
        "close_approach_10m", rng, radius, kind="max", tol=tol, active=[idx], units="m",
        detail=f"range at node {idx} (t = {ctx.tvec_sec[idx]:.1f} s, {idx}/{ctx.n_time - 1} of trajectory)"))

    # 2) End state: the chaser finishes about 100 m ahead of the target (along +T).
    end_ahead = float(p.get("end_ahead_m", 100.0))
    end_tol = float(p.get("end_tol_m", 1.0))
    end_range = float(rng[-1])
    end_along = float(ctx.pos[-1, 1])
    passed = abs(end_along - end_ahead) <= end_tol
    checks.append(make_check(
        "end_100m_ahead", passed, value=end_along, limit=end_ahead, tol=end_tol,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"final along-track T = {end_along:.2f} m, final range = {end_range:.2f} m"))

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
The new scenario `middle_third_range_20_30m` passes its validation on the first solve, and that run is marked final.

**Requirement as built:** during the middle third of the trajectory, the chaser's range to the target stays between 20 m and 30 m.

**Constraints (RTN, target at origin, window = nodes `n//3` to `2n//3` inclusive):**
- `range_max_30m_middle_third` (convex): `||r|| <= 30 m`, enforced exactly as a ball.
- `range_min_20m_middle_third` (non-convex): `20 - ||r|| <= 0`, enforced at the nodes and along the coasts between them.

**Result of the final run** (`solve: optimal (5 iter)`, `validation: PASS`):
- `range_max_30m_middle_third`: worst 30 m at step 50 (limit 30, tol 0.001), ok.
- `range_min_20m_middle_third`: worst 20.0414 m at step 28, ok.
- `range_min_20m_middle_third_between_nodes`: worst 0 (informational), ok.
- `scenario_keep_out_between_nodes`: worst −14.99 (informational), ok.
- `scenario_keep_out`: worst 20.04 m against the 5 m limit, ok.

The range figure shows the trajectory staying inside the band through the shaded window, touching 20 m and 30 m, and the chaser is at 100 m before and after the window.

**Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/middle_third_range_20_30m/runs/middle_third_range_20_30m-802a3147/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/middle_third_range_20_30m-runs-middle_third_range_20_30m-802a3147-1/dashboard.html`

**Decisions I made without asking:**
- "Flies around the target" is read as the range band only. I added no angular or orbit-direction requirement, so the solver could satisfy the band any way it likes.
- "Middle third" uses integer node indices `n//3` to `2n//3` inclusive, fixed in code and not a parameter.
- Parameters are `r_min_m = 20` and `r_max_m = 30` in `case_params.json`.
- Validation tolerance is 1 mm (`tol = 1e-3` m), chosen before solving.
- `initial_state_roe` and `default_final_state_roe` are the defaults, unchanged, so the chaser starts 100 m behind and ends 100 m ahead.
- The scenario-wide 5 m keep-out is left to the runtime. It does not conflict with the 20 m lower bound.

**Other notes:**
- Git was blocked for this run, so I did not commit or check status.
- The `plot_config` fallback uses `n_time = 75` only when `tvec_sec` is missing. The runner supplied it here, so it had no effect on this run.
- I did not run `--diagnose`, since nothing failed.
```

`constraint_candidate_template_middle_third_range_20_30m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: during the middle third of the trajectory the chaser stays between
r_min_m (20 m) and r_max_m (30 m) from the target (range in RTN, target at the origin).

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
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        r_min = float(p.get("r_min_m", 20.0))
        r_max = float(p.get("r_max_m", 30.0))
        # Middle third of the trajectory, node indices inclusive.
        window = {
            "type": "time_window_idx",
            "start": self.n_time // 3,
            "end": 2 * self.n_time // 3,
            "end_inclusive": True,
        }
        return [
            # Upper bound: ||r|| <= r_max is a ball around the target -> convex.
            {
                "type": "convex",
                "label": "range_max_30m_middle_third",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_max
                ],
            },
            # Lower bound: ||r|| >= r_min is outside a ball -> non-convex.
            # h = r_min - ||r|| <= 0 is feasible; coasts between nodes are enforced too.
            {
                "type": "non-convex",
                "label": "range_min_20m_middle_third",
                "trigger_condition": window,
                "row_func": lambda z_row, psi_row: r_min
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_middle_third_range_20_30m.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Range to target must stay within [r_min_m, r_max_m] at every node in the middle third
of the trajectory (node indices n//3 .. 2n//3 inclusive, same as the constraint window).
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_min = float(p.get("r_min_m", 20.0))
    r_max = float(p.get("r_max_m", 30.0))
    tol = 1e-3  # 1 mm, fixed before seeing results
    start = ctx.n_time // 3
    end = 2 * ctx.n_time // 3
    window = np.arange(start, end + 1)

    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = [
        threshold_check("range_max_30m_middle_third", rng, r_max, kind="max", tol=tol,
                        active=window, units="m"),
        threshold_check("range_min_20m_middle_third", rng, r_min, kind="min", tol=tol,
                        active=window, units="m"),
    ]
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 11

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 15

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 20

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
