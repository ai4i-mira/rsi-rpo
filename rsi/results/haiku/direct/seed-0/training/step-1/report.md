# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 0.376 mm/s

Agent's final message:

```
The scenario solves to optimal and reaches 50 m ahead, but it **fails** the delta-v requirement: after-midpoint spend is 49.8% of the total, against a limit of one third.

**Result (final run `reach50m_ahead_dv_third-dff62cb1/1`, validation FAIL, solve optimal)**

| Check | Result | Limit | Status |
|---|---|---|---|
| `terminal_50m_ahead` | final RTN T = 50.000 m, R = N = 0 | 50 m ± 1 m | ok |
| `dv_share_after_midpoint` | 1.912 mm/s of 3.841 mm/s total = 0.498 | ≤ 0.333 + 0.01 | **FAIL** |
| `scenario_keep_out` (auto) | min 5.80 m | ≥ 5 m | ok |

Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/reach50m_ahead_dv_third/runs/reach50m_ahead_dv_third-dff62cb1/1/`
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/reach50m_ahead_dv_third-runs-reach50m_ahead_dv_third-dff62cb1-1/dashboard.html`

**Why it fails**

- The requirement is a ratio: after-midpoint spend ≤ ⅓ of total spend. That is not a convex constraint on the burns, and the runtime's non-convex constraints are per-row, so it cannot be enforced exactly.
- I enforced a convex surrogate instead: after-midpoint Σ‖a‖ ≤ `after_mid_dv_budget_mps` = 0.03 m/s. I picked that value before seeing results, and it was about ten times the total spend, so it never bound. The share check is what actually decides pass/fail.
- I did not tune the budget to force a pass. Getting a ratio-compliant solution needs either a tighter absolute budget (a sweep, which needs your approval) or a reference-linearized form of the ratio, which needs runtime support.

**Assumptions I made**

- "50 m ahead" means terminal ROE `[0, 50, 0, 0, 0, 0]`, i.e. T = +50 m at the final node, following the skill's default pass-by convention.
- "After the midpoint" means burns at nodes `t ≥ n_time // 2`.
- The share tolerance is 0.01, chosen before results.
- The constraint is a single convex budget on the after-midpoint Δv, not a per-step one.

**Other notes**

- I did not run `--diagnose`, because the solve is optimal and the failure is the share check, not infeasibility.
- No git commands were run and nothing was committed.
- Scenario files are in `OCP Gen Results/rpod-constraint-integration/scenarios/reach50m_ahead_dv_third/`. Because that folder is not in the repo, check whether `OCP Gen Results/` is meant to be tracked before committing anything.
```

`constraint_candidate_template_reach50m_ahead_dv_third.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: reach 50 m ahead of the target (terminal ROE in case_params.json), and spend no more
than about a third of the total delta-v after the midpoint of the trajectory.

The share constraint (after-midpoint spend <= 1/3 of total) is not convex in the burns, so it is
enforced as a convex budget on the after-midpoint delta-v: sum_{t >= mid} ||a[t]|| <= budget.
The validation checks the true share sum_after / sum_total <= 1/3 (+ tolerance) on the solution.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        mid = self.n_time // 2
        budget = float(p.get("after_mid_dv_budget_mps", 0.03))

        def after_midpoint_dv_budget(t):
            return [sum(cp.norm(self.a[k]) for k in range(mid, self.n_time)) <= budget]

        return [
            {
                "type": "convex",
                "label": "after_midpoint_dv_budget",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": 0, "end_inclusive": True},
                "constraint": lambda t: after_midpoint_dv_budget(t),
            },
        ]

```

`validation_reach50m_ahead_dv_third.py`:

```python
"""Validation for reach50m_ahead_dv_third: one check per requirement.

1. Terminal position: the chaser ends 50 m ahead of the target (along-track +T), with R and N near 0.
2. Delta-v share: sum of burns from the midpoint on <= 1/3 of the total sum of burns (+ tolerance).
"""
import numpy as np

from validation_tools import make_check

# Tolerances chosen before seeing results.
POS_TOL_M = 1.0          # terminal along-track position tolerance [m]
SHARE_LIMIT = 1.0 / 3.0  # requested share of total delta-v after the midpoint
SHARE_TOL = 0.01         # absolute tolerance on the share


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    target_T = float(p.get("final_T_m", 50.0))
    end = ctx.pos[-1]
    err_T = abs(end[1] - target_T)
    checks.append(make_check(
        "terminal_50m_ahead",
        passed=bool(err_T <= POS_TOL_M),
        value=float(end[1]),
        limit=target_T,
        tol=POS_TOL_M,
        worst_index=int(ctx.n_time - 1),
        units="m",
        detail=f"final RTN position = [{end[0]:.3f}, {end[1]:.3f}, {end[2]:.3f}] m",
    ))

    dv = np.linalg.norm(ctx.a, axis=1)
    mid = ctx.n_time // 2
    total = float(np.sum(dv))
    after = float(np.sum(dv[mid:]))
    share = after / total if total > 0 else 0.0
    checks.append(make_check(
        "dv_share_after_midpoint",
        passed=bool(share <= SHARE_LIMIT + SHARE_TOL),
        value=share,
        limit=SHARE_LIMIT,
        tol=SHARE_TOL,
        worst_index=mid,
        units="fraction",
        detail=f"after-midpoint dv = {after * 1e3:.3f} mm/s of total {total * 1e3:.3f} mm/s (from step {mid})",
    ))

    return checks

```

## Run 2

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal_inaccurate

- T10 (other constraint): missed by 0.199 mm/s

Agent's final message:

```
The scenario ran and was marked as the final run, but validation **FAILED**: the delta-v share check came in at 36.9%, above the 30% limit.

## Result

- **Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/term10m_dv30_late/runs/term10m_dv30_late-fc77fb69/1` (marked final)
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/term10m_dv30_late-runs-term10m_dv30_late-fc77fb69-1/dashboard.html`
- **Solve status:** `optimal_inaccurate` (26 iterations). The runner treats this as a warning, not a failure.

| Check | Result | Counts toward PASS/FAIL |
|---|---|---|
| `terminal_position_10m_behind` | ok: final RTN position (-0.0, -10.0, 0.0) m, error 7e-7 m (limit 0.05 m) | yes |
| `dv_late_share_max_30pct` | **FAIL**: 36.9% of total delta-v spent after 50% (1.062 of 2.875 mm/s), limit 30% + 1e-3 | yes |
| `scenario_keep_out` | ok: closest approach 21.4 m (limit 5 m) | yes |
| `scenario_keep_out_between_nodes` | informational | no |

## Why the delta-v constraint is not enforced in the solver

The requirement is a ratio of partial to total delta-v: `sum_late ||a|| <= 0.3 * sum_all ||a||`. That is not convex. The API only accepts a per-step convex constraint or a per-row `row_func`, and neither can see the cumulative sum over all burns. So the solver never saw this requirement. The failing check is a real measurement of the solution, not a numerical problem.

## Choices I made

- **Mode:** create-new, label `term10m_dv30_late`.
- **Terminal state:** `default_final_state_roe = [0, -10, 0, 0, 0, 0]`, following the skill's convention that `-100` in the second ROE component is 100 m behind. The RTN check confirms the chaser ends at (0, -10, 0) m.
- **Delta-v definition:** `sum ||a_k||` over the burn nodes, with "after 50%" meaning nodes at or after 50% of the time span.
- **Tolerances, fixed before the run:** 0.05 m on terminal position, 1e-3 on the delta-v ratio.
- **Constraint file:** empty, because there is nothing per-step to add.

I did not tune any parameter or add a surrogate budget to force a pass.

## Options

1. Extend the runtime to support aggregate constraints (a cumulative or ratio delta-v term in the SCP), then rerun. This is a runtime change, so it needs your approval.
2. Add a convex approximation, such as a fixed late-phase delta-v budget chosen from the early-phase numbers. It is solvable, but it changes the requirement's meaning, so it needs your approval.
3. Accept this run as a documented failure of the delta-v requirement.

Git was blocked for this run, so nothing was committed.
```

`constraint_candidate_template_term10m_dv30_late.py`:

```python
"""Scenario SCP file for term10m_dv30_late.

No extra per-step constraints are added. The requirement's two parts are handled as follows:
- "end 10 m behind the target": set through case_params.json (default_final_state_roe = [0, -10, 0, 0, 0, 0]),
  which the runtime enforces as the terminal ROE state.
- "no more than 30% of total delta-v after 50% of the trajectory": this is a ratio of partial to total
  delta-v (0.7 * late - 0.3 * early <= 0). It is not convex, and a per-row row_func cannot see the
  cumulative sum over all burns, so it cannot be written as a constraint of this API. It is checked on the
  solution in validation_term10m_dv30_late.py instead (see README.md).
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

`validation_term10m_dv30_late.py`:

```python
"""Validation for term10m_dv30_late.

Checks:
1. terminal_position_10m_behind: the final RTN position is (0, -10, 0) m within a stated tolerance.
2. dv_late_share_max_30pct: delta-v spent at nodes from 50% of the trajectory onward is at most 30% of the
   total delta-v over all burns (ratio check on the solution, tolerance stated below).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    final_behind_m = float(p.get("final_behind_m", 10.0))
    final_pos_tol_m = float(p.get("final_pos_tol_m", 0.05))
    target_rtn = np.array([0.0, -final_behind_m, 0.0])
    pos_err = np.abs(ctx.pos[-1] - target_rtn)
    checks.append(make_check(
        "terminal_position_10m_behind",
        passed=bool(np.max(pos_err) <= final_pos_tol_m),
        value=float(np.max(pos_err)),
        limit=final_pos_tol_m,
        tol=0.0,
        worst_index=int(ctx.n_time - 1),
        units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 4).tolist()} m, target {target_rtn.tolist()} m",
    ))

    late_frac = float(p.get("late_start_frac", 0.5))
    dv_share_max = float(p.get("dv_late_share_max", 0.30))
    dv_tol = float(p.get("dv_share_tol", 1e-3))
    t_end = float(ctx.tvec_sec[-1])
    start = int(np.argmax(ctx.tvec_sec >= late_frac * t_end))
    dv_per_node = np.linalg.norm(ctx.a, axis=1)
    dv_total = float(np.sum(dv_per_node))
    dv_late = float(np.sum(dv_per_node[start:]))
    share = dv_late / dv_total if dv_total > 0 else 0.0
    checks.append(make_check(
        "dv_late_share_max_30pct",
        passed=bool(share <= dv_share_max + dv_tol),
        value=share,
        limit=dv_share_max,
        tol=dv_tol,
        worst_index=start,
        units="fraction of total delta-v",
        detail=(f"late (nodes {start}..{ctx.n_time - 1}) dv {dv_late * 1e3:.3f} mm/s of total "
                f"{dv_total * 1e3:.3f} mm/s"),
    ))

    return checks

```

## Run 3

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 1.14 mm/s

Agent's final message:

```
The scenario ran and the propellant rule **fails**. The solver ends 50 m ahead of the target, but only 50.2% of the delta-v is spent before the 40% point, against the required 80%.

**Result** (final run, marked with `--final`)
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_80by40_end50m/runs/propellant_80by40_end50m-0e1e9780/t-01bada/`
- Solve status: `optimal`. Validation status: **FAIL**.
- `propellant_before_40pct`: FAIL. 0.00193 of 0.00384 total delta-v is spent at nodes 0–29, a fraction of 0.502 against a limit of 0.8.
- `total_delta_v`: info only, 0.00384.
- `scenario_keep_out`: PASS, worst 5.80 m against the 5 m minimum.
- Terminal ROE is `[0, 50, 0, 0, 0, 0]`, so the 50 m terminal state is met.
- Burns sit at nodes 0 (1.74 mm/s), 10 (0.19), 58 (0.16), 59 (0.07) and 70 (1.68). The late 1.68 burn at node 70 is what breaks the rule.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_80by40_end50m-runs-propellant_80by40_end50m-0e1e9780-t-01bada/dashboard.html`

**Why it fails, and why I did not fix it in the run**
The propellant rule compares a sum over the whole trajectory (`pre-40% delta-v ≥ 4 × post-40% delta-v`). That is non-convex and cannot be written as a per-step constraint or `row_func`. So the solver never sees it, and it is checked exactly on the solved trajectory instead. The check is correct: I recomputed the fraction from the saved burns.

**Choices I made**
- "End 50 m ahead" means `default_final_state_roe = [0, 50, 0, 0, 0, 0]` (along-track +T), following the default's "about 100 m ahead" convention.
- Initial state stays at the default `[0, -100, 0, 0, 0, 0]`, since no other start was given.
- "Before the 40% point" means nodes with normalized time < 0.4, which is nodes 0–29 of 75.
- Tolerance on the fraction is 1e-6, numerical only.
- Mode was `create-new`, since no scenario existed to clone.

**Options for the user (none applied)**
1. Enforce a stricter sufficient condition in the solver: zero burns after the 40% point. That guarantees the rule, but it demands 100% rather than 80%, so it changes the optimum.
2. Extend the runtime to support trajectory-level aggregate constraints. That is a change to the shared runtime, which this skill does not allow from a scenario.
3. Accept the FAIL as the result of the current run.

I did not commit anything; the scenario files are untracked under `OCP Gen Results/`.
```

`constraint_candidate_template_propellant_80by40_end50m.py`:

```python
"""Scenario SCP file for propellant_80by40_end50m.

Solver constraints: none beyond the runtime's own. The terminal state (50 m ahead of the target,
set in case_params.json as default_final_state_roe) is enforced by the runtime.

The propellant rule (at least 80% of the total delta-v spent before the 40% point) is a ratio over
the whole trajectory: sum_{before} ||a_t|| >= 0.8 * sum_{all} ||a_t||. That is non-convex and not
expressible as a per-step constraint or row_func, so it is not enforced in the solver. It is checked
exactly on the solved trajectory in validation_propellant_80by40_end50m.py.
"""
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_propellant_80by40_end50m.py`:

```python
"""Validation for propellant_80by40_end50m.

Propellant rule: at least 80% of the total delta-v is spent before the 40% point of the trajectory.
  fraction = sum_{nodes t with normalized time < 0.4} ||a_t|| / sum_{all nodes} ||a_t||  >=  0.8

Parameters (case_params.json):
  propellant_min_fraction   0.8    required share of total delta-v before the point
  propellant_point_frac     0.4    trajectory point (normalized time) that the burns must precede
  propellant_tol            1e-6   numerical tolerance only (fraction >= limit - tol)
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("propellant_min_fraction", 0.8))
    point = float(p.get("propellant_point_frac", 0.4))
    tol = float(p.get("propellant_tol", 1e-6))

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    norm_t = (tvec - tvec[0]) / (tvec[-1] - tvec[0])
    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    total = float(dv.sum())
    before = norm_t < point  # nodes strictly before the 40% point
    spent_before = float(dv[before].sum())
    fraction = spent_before / total if total > 0 else 0.0
    passed = total > 0 and fraction >= limit - tol

    last_idx = int(np.flatnonzero(before)[-1]) if before.any() else -1
    detail = (f"{spent_before:.6g} of {total:.6g} delta-v spent at nodes 0..{last_idx} "
              f"(normalized time < {point:g})")

    return [
        make_check("propellant_before_40pct", passed, value=fraction, limit=limit, tol=tol,
                   worst_index=last_idx, units="fraction", detail=detail),
        make_check("total_delta_v", True, value=total, units="", informational=True,
                   detail="total action norm over all nodes (info only)"),
    ]

```

## Run 4

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 1.27 mm/s

Agent's final message:

```
The propellant scenario ran and **FAILS**. The solver did not enforce the 75%-before-60% rule, so the final run does not meet the requirement.

**Result (final run `propellant_75pct_before_60pct-93b6bfa0/1`)**
- Solve: `optimal`, 1 iteration.
- `propellant_75pct_before_60pct`: **FAIL**. 50.1% of the delta-v (0.0026 of 0.0051 m/s) is spent before the 60% point (node 44), against a required 75% with tolerance 0.001.
- `scenario_keep_out`: pass (closest approach 8.58 m, limit 5 m).
- `scenario_keep_out_between_nodes`: informational, pass.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_75pct_before_60pct-runs-propellant_75pct_before_60pc-0c17e39010/dashboard.html`

**Why the rule is not enforced**
The rule compares sums of burn magnitudes over the whole trajectory. The scenario API's convex constraints are per step, and its non-convex `row_func` sees only one row, so neither can express it. The constraint file therefore adds no solver constraint. The rule is only checked after the solve, and that check is counted in PASS/FAIL. The solver returned the unconstrained fuel-optimal burn split, which is why it fails.

**Decisions I made (unattended run)**
- **End state:** kept the default `[0, 100, 0, 0, 0, 0]` ROE, which is about 100 m ahead along-track, matching the request. Start state is the default `[0, -100, 0, 0, 0, 0]`.
- **60% point:** node `floor(0.6 × (n_time − 1))`. "Before" means burns at nodes strictly before that node.
- **Tolerance:** 0.001 on the fraction, chosen once before the run.
- **Final run:** marked with `--final` as the handoff rules require, even though it fails.
- **No `--diagnose`:** there are no solver constraints to diagnose, so it would not tell us anything.
- **No runtime edits:** I did not change the shared runtime or the scenario-wide keep-out parameters.

**To make it pass, the runtime needs a new constraint type**, one that sums over the whole trajectory and linearizes the early burn norms from the previous SCP iteration. That is a runtime change, so I did not make it. Approve that and I can add it and re-run.

No git commands were run and nothing was committed.
```

`constraint_candidate_template_propellant_75pct_before_60pct.py`:

```python
"""Scenario SCP file: propellant_75pct_before_60pct.

The propellant rule is a whole-trajectory condition on the sum of burn magnitudes:
    sum_{t < k60} ||a[t]||  >=  0.75 * sum_{t} ||a[t]||      (k60 = the 60% point)
A sum of norms over a window is not a per-step convex constraint, and a non-convex row_func
only sees its own row, so the solver cannot enforce it. The rule is therefore checked after the
solve in validation_propellant_75pct_before_60pct.py (counted in PASS/FAIL) and no solver
constraint is added here.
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

`validation_propellant_75pct_before_60pct.py`:

```python
"""Validation for propellant_75pct_before_60pct.

Rule: at least 75% of the total delta-v is spent at nodes before the 60% point of the trajectory.
delta-v per node = ||a[t]|| (m/s). k60 = the 60% node index, same rounding as the runner's
scenario keep-out window. Burns at nodes t < k60 count as "before the 60% point".
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    frac_min = float(p.get("propellant_min_fraction", 0.75))
    time_frac = float(p.get("propellant_time_frac", 0.6))
    tol = float(p.get("propellant_tol", 1e-3))

    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)  # m/s per node
    total = float(np.sum(dv))
    k60 = int(np.floor(time_frac * (ctx.n_time - 1) + 1e-9))
    early = float(np.sum(dv[:k60]))

    if total <= 0.0:
        return [make_check("propellant_75pct_before_60pct", False, value=None, limit=frac_min, tol=tol,
                           units="fraction", detail="no delta-v was spent")]

    frac = early / total
    passed = frac >= frac_min - tol
    detail = (f"{early:.4f} m/s of {total:.4f} m/s spent at nodes 0..{k60 - 1} "
              f"(before the {time_frac * 100:.0f}% point, node {k60}, t = {ctx.tvec_sec[k60] / 3600.0:.2f} h)")
    return [make_check("propellant_75pct_before_60pct", passed, value=frac, limit=frac_min, tol=tol,
                       worst_index=k60, units="fraction", detail=detail)]

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I created the scenario `mid_third_hold_pass_by` and its final run passes: solve status `optimal`, validation **PASS**. The run is marked final.

**Mode:** create-new. This worktree has no existing scenarios to clone, so I built it from the templates.

**Constraints** (window = nodes `n//3` to `2n//3`, inclusive; RTN frame, target at origin):
- `hold_within_radius`: `‖r(t)‖ ≤ 20 m` (convex)
- `hold_speed_limit`: `‖ṙ(t)‖ ≤ 0.006 m/s` (convex)
- `hold_no_thrust`: `a(t) = 0` (convex)
- `pass_by_after_hold` (added, see assumptions): `T(t_end) ≤ 0` at the window's end node (convex)

Parameters are in `case_params.json`: `hold_radius_m = 20`, `hold_max_speed_mps = 0.006`. Initial state is the default `[0, -100, 0, 0, 0, 0]`. Final state is the default pass-by `[0, 100, 0, 0, 0, 0]`.

**Final run results:**

| Check | Result | Limit | Status |
|---|---|---|---|
| hold_within_radius | worst 20.000 m (step 32) | 20 m | ok |
| hold_speed_limit | worst 0.006 m/s (step 38) | 0.006 m/s | ok |
| hold_no_thrust | worst 1.0e-12 m/s (step 28) | 0 (tol 1e-6) | ok |
| passes_by_after_window | T at window end −6.69 m, T at final node +100 m | T_end ≤ 0 and T_final > 0 | ok |
| scenario_keep_out (runtime) | min 5.16 m (step 52) | ≥ 5 m until 80% | ok |
| hold_within_radius_between_nodes | 20.053 m (coast from step 32) | 20 m | info |
| hold_speed_limit_between_nodes | 6.045 mm/s (coast from step 37) | 6 mm/s | info |

- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/mid_third_hold_pass_by/runs/mid_third_hold_pass_by-cafd7f39/2/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/mid_third_hold_pass_by-runs-mid_third_hold_pass_by-cafd7f39-2/dashboard.html`

I checked the R–T plane and speed figures: the chaser holds inside the 20 m sphere through the middle third, and passes the target on the far side after it.

**Assumptions and decisions:**
- **Pass-by ordering.** The first solve reached the terminal state without the pass coming after the hold: at the window's end the chaser was already 11.5 m ahead of the target. I read "then passes by" as the pass happening after the hold, so I added the `T(t_end) ≤ 0` solver constraint and a matching validation check. Run 1 (`runs/.../1`) is the record of the solve without it; it also crashed while printing because of an indexing bug in my validation code, which I fixed in the scenario. The runner itself is unchanged.
- **"Below 6 mm/s"** is implemented as `≤ 6 mm/s`, with a 1 µm/s tolerance.
- **Zero thrust** covers both window end nodes, since a burn at the window's last node would still change the hold state.
- **Relative speed** is the norm of the RTN velocity (target-rotating frame).
- **Between-node excursions** (informational, not counted in PASS/FAIL): the coasts reach 20.05 m and 6.045 mm/s. The convex constraints hold exactly at the nodes only, so these small overshoots are expected. If you need strict continuous compliance, I would tighten the node limits by a small margi
```

`constraint_candidate_template_mid_third_hold_pass_by.py`:

```python
"""Scenario SCP file: mid-third hold, then pass by the target.

Constraints (active on the middle third of the nodes, n//3 .. 2n//3 inclusive):
  1. hold_within_radius:  ||r(t)|| <= hold_radius_m            (convex, ball about the target)
  2. hold_speed_limit:    ||rdot(t)|| <= hold_max_speed_mps     (convex, relative speed in RTN)
  3. hold_no_thrust:      a(t) = 0                              (convex, no burns in the window)
The pass-by after the window is checked in validation (it is an outcome of the terminal state).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("hold_radius_m", 20.0))
        max_speed = float(p.get("hold_max_speed_mps", 0.006))
        window = {
            "type": "time_window_idx",
            "start": self.n_time // 3,
            "end": 2 * self.n_time // 3,
            "end_inclusive": True,
        }
        return [
            {
                "type": "convex",
                "label": "hold_within_radius",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius],
            },
            {
                "type": "convex",
                "label": "hold_speed_limit",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= max_speed],
            },
            {
                "type": "convex",
                "label": "hold_no_thrust",
                "trigger_condition": window,
                "constraint": lambda t: [self.a[t] == 0],
            },
            {
                # "then passes by": the pass happens after the hold, so at the window's end node the
                # chaser is still on the trailing side of the target (along-track T <= 0).
                "type": "convex",
                "label": "pass_by_after_hold",
                "trigger_condition": {"type": "indices", "indices": [2 * self.n_time // 3]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
        ]

```

`validation_mid_third_hold_pass_by.py`:

```python
"""Validation for mid_third_hold_pass_by: one check per constraint, plus the pass-by outcome."""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES = 50  # samples per coast interval (ctx.coast_pos)


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    start, end = n // 3, 2 * n // 3
    window = np.arange(start, end + 1)
    radius = float(p.get("hold_radius_m", 20.0))
    max_speed = float(p.get("hold_max_speed_mps", 0.006))

    checks = []

    # 1. within radius at the nodes of the window (metres)
    checks.append(threshold_check(
        "hold_within_radius", np.linalg.norm(ctx.pos, axis=1), radius,
        kind="max", tol=1e-3, active=window, units="m"))

    # 2. relative speed at the nodes of the window (m/s; 6 mm/s = 0.006 m/s)
    checks.append(threshold_check(
        "hold_speed_limit", np.linalg.norm(ctx.vel, axis=1), max_speed,
        kind="max", tol=1e-6, active=window, units="m/s"))

    # 3. no thrust: burn magnitude at the window's nodes (m/s), limit 0 with a 1 um/s tolerance
    checks.append(threshold_check(
        "hold_no_thrust", np.linalg.norm(ctx.a, axis=1), 0.0,
        kind="max", tol=1e-6, active=window, units="m/s"))

    # 4. pass-by: behind the target (along-track <= 0) at the window's end, ahead at the final node
    t_end = float(ctx.pos[end, 1])
    t_final = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "passes_by_after_window", passed=bool(t_end <= 1e-3 and t_final > 0.0),
        value=t_end, limit=0.0, tol=1e-3, worst_index=end, units="m",
        detail=f"along-track T at window end = {t_end:.3f} m (must be <= 0), at final node = {t_final:.3f} m (must be > 0)"))

    # Informational: the same limits between nodes (coast samples), not counted in PASS/FAIL
    coast_pos = getattr(ctx, "coast_pos", None)
    coast_vel = getattr(ctx, "coast_vel", None)
    if coast_pos is not None and coast_vel is not None and len(coast_pos) > 0:
        i0 = COAST_SAMPLES * start
        i1 = min(COAST_SAMPLES * end + 1, len(coast_pos))
        idx = np.arange(i0, i1)
        checks.append(_coast_check("hold_within_radius_between_nodes",
                                   np.linalg.norm(coast_pos[idx], axis=1), idx, radius, 1e-3, "m"))
        checks.append(_coast_check("hold_speed_limit_between_nodes",
                                   np.linalg.norm(coast_vel[idx], axis=1), idx, max_speed, 1e-6, "m/s"))

    return checks


def _coast_check(name, values, sample_idx, limit, tol, units):
    """Informational check on coast samples; worst_index is mapped back to the node that starts the coast."""
    k = int(np.argmax(values))
    node = int(sample_idx[k] // COAST_SAMPLES)
    return make_check(
        name, passed=bool(values[k] <= limit + tol), value=float(values[k]), limit=limit, tol=tol,
        worst_index=node, units=units, informational=True,
        detail=f"coast sample {int(sample_idx[k])} (from node {node})")

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. It solved to optimality in 22 iterations and is marked as the final run.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/close_approach_10m_third/`

**Constraint (convex):** at node k = floor(n_time/3) (step 25 of this run), the chaser lies inside a 10 m ball around the target: ‖r_RTN[k]‖ ≤ 10 m. Nothing else is required at other steps. The "moves away, end 100 m ahead" part is enforced by the terminal state.

**Parameters (`case_params.json`):**
- `close_approach_radius_m` = 10
- `close_approach_frac` = 1/3
- `close_approach_range_tol_m` = 0.001 (chosen before the run)
- `final_along_track_m` = 100 and `final_along_track_tol_m` = 1.0 (chosen before the run)
- `initial_state_roe` = [0, -100, 0, 0, 0, 0], unchanged
- `default_final_state_roe` = [0, 100, 0, 0, 0, 0], unchanged (already "100 m ahead")

**Checks, as printed by the runner:**
- `close_approach_10m`: ok. Worst 10 m at step 25, limit 10, tol 0.001.
- `ends_100m_ahead`: ok. Worst 100 m at step 74, limit 100, tol 1.
- `scenario_keep_out`: ok. Worst 5.15 m at step 28, minimum 5 m until 80% of the trajectory.
- `scenario_keep_out_between_nodes`: ok, informational only.

**Final run:** `scenarios/close_approach_10m_third/runs/close_approach_10m_third-7e438fbf/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/close_approach_10m_third-runs-close_approach_10m_third-7e438fbf-1/dashboard.html`

**Figures:** the range plot shows the chaser reaching 10 m at the approach node, then dipping to about 5 m between nodes (on the coast) before climbing to 100 m. The R–T plane shows the trajectory going from 100 m behind to 100 m ahead, passing close to the target around the middle.

**Decisions I made without asking:**
- "One third of the way through" is node floor(n_time/3). This is step 25 in this run, which is 1/3 of the horizon in nodes.
- The 10 m is a ball at a single node, not a window. The prompt says "comes within 10 m" at one point in time, so I did not add a window.
- The scenario-wide 5 m keep-out is left untouched; the 10 m requirement sits outside it.
- The end state is the default, so no change to `default_final_state_roe` was needed.

I did not use git and did not read anything outside the repository. Nothing in the existing `runs/` or dashboards was touched, since this was the first scenario in its folder.
```

`constraint_candidate_template_close_approach_10m_third.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("close_approach_radius_m", 10.0))
        frac = float(p.get("close_approach_frac", 1.0 / 3.0))
        # One third of the way through the trajectory (node index).
        idx = int(np.floor(self.n_time * frac + 1e-9))

        # Convex: the chaser lies inside a 10 m ball around the target at the approach node.
        # After that node there is no further requirement, so the terminal state
        # (100 m ahead) is what pulls the chaser away again.
        return [
            {
                "type": "convex",
                "label": "close_approach_10m",
                "trigger_condition": {"type": "indices", "indices": [idx]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius],
            },
        ]

```

`validation_close_approach_10m_third.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p.get("close_approach_radius_m", 10.0))
    frac = float(p.get("close_approach_frac", 1.0 / 3.0))
    range_tol = float(p.get("close_approach_range_tol_m", 1e-3))
    final_at = float(p.get("final_along_track_m", 100.0))
    final_tol = float(p.get("final_along_track_tol_m", 1.0))
    idx = int(np.floor(ctx.n_time * frac + 1e-9))
    checks = []

    # Requested: within 10 m of the target at the one-third node (same node as the constraint).
    checks.append(threshold_check(
        "close_approach_10m", np.linalg.norm(ctx.pos, axis=1), radius,
        kind="max", tol=range_tol, active=np.array([idx]), units="m"))

    # Requested: ends 100 m ahead of the target (along-track, T axis).
    end_T = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "ends_100m_ahead", abs(end_T - final_at) <= final_tol,
        value=end_T, limit=final_at, tol=final_tol, worst_index=ctx.n_time - 1,
        units="m", detail="final along-track position vs 100 m ahead"))

    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `dock_dv_cap_0p8mms_per_orbit` solved to optimal in one SCP iteration and passes validation. It is marked as the final run.

**Result:** PASS

| Check | Result | Limit |
|---|---|---|
| `dv_per_orbit_cap` | worst 0.799998 mm/s (orbit 1 and 5 at the cap; orbit 2: 0.7537, orbit 3: 0.0000, orbit 4: 0.7630) | 0.8 mm/s, tol 1e-6 m/s |
| `docks_at_target` | final \|r\| = 2.6e-6 m, final \|v\| = 2e-12 m/s | 0.01 m, 1e-4 m/s |
| `scenario_keep_out` | min 12.03 m | 5 m until 80% |
| `docks_at_end_not_early` | 0 early-docked nodes | 0 |
| `scenario_keep_out_between_nodes` | informational, satisfied | — |

The R–T plot shows the chaser starting 100 m behind the target, making a few short hops with burns, and ending at the target.

**Run and files**
- Final run: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_cap_0p8mms_per_orbit/runs/dock_dv_cap_0p8mms_per_orbit-6fefc999/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_dv_cap_0p8mms_per_orbit-runs-dock_dv_cap_0p8mms_per_orbit-6fefc999-1/dashboard.html`
- Scenario files are in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_cap_0p8mms_per_orbit/`: constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`.

**Constraint (convex, enforced exactly)**
For each target orbit k = 1..5, with O_k the nodes whose time falls in that orbit:
Σ_{t∈O_k} ‖a_t‖₂ ≤ 0.8 mm/s = 8e-4 m/s.
Each cap is attached to the last node of its orbit.

**Choices I made (no one was available to confirm)**
- **"Delta-v in any single orbit"** is read as the sum of burn magnitudes per orbit, not the net vector change. This is the stricter reading.
- **Orbit assignment:** orbit length is the horizon divided by 5, and each burn belongs to the orbit containing its node time.
- **Docking** is the terminal state, so I set `default_final_state_roe` to `[0,0,0,0,0,0]` instead of the default pass-by value. The start stays at the default `[0,-100,0,0,0,0]`.
- **Tolerances** were chosen before the run: 1e-6 m/s on the cap, and 1 cm / 1e-4 m/s for docking.
- **Scenario-wide keep-out** was not changed.

The cap is binding in orbits 1 and 5, so the requirement is feasible here but tight. I did not test lower caps or other windows, since that was not asked.

I did not commit anything, and I did not touch the shared runtime, the templates, or any existing scenario.
```

`constraint_candidate_template_dock_dv_cap_0p8mms_per_orbit.py`:

```python
"""Scenario SCP file: docking with a per-orbit delta-v cap.

Constraints:
  1. For each target orbit k (k = 1..n_orbits), the total impulse magnitude spent in that orbit
     is at most max_dv_per_orbit_mms:  sum_{t in orbit k} ||a[t]||_2 <= limit  [m/s].
     Sum of norms is convex, so this is enforced exactly. It is attached to the last node of each
     orbit (trigger "indices") and sums the actions of all nodes in that orbit.
  The docking itself is the terminal state (default_final_state_roe = 0), set in case_params.json.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def orbit_of_node(tvec_sec, n_orbits):
    """Target-orbit index (0-based) of every node; the horizon is n_orbits target periods."""
    tvec_sec = np.asarray(tvec_sec, dtype=float)
    period = tvec_sec[-1] / n_orbits
    idx = np.floor(tvec_sec / period + 1e-9).astype(int)
    return np.clip(idx, 0, n_orbits - 1)


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        limit = float(p.get("max_dv_per_orbit_mms", 0.8)) * 1e-3  # m/s
        n_orbits = int(p.get("n_orbits", 5))
        orbit_idx = orbit_of_node(self.tvec_sec, n_orbits)

        candidates = []
        for k in range(n_orbits):
            nodes = [int(i) for i in np.where(orbit_idx == k)[0]]
            if not nodes:
                continue
            candidates.append({
                "type": "convex",
                "label": f"dv_cap_orbit_{k + 1}",
                "trigger_condition": {"type": "indices", "indices": [nodes[-1]]},
                "constraint": self._make_orbit_cap(nodes, limit),
            })
        return candidates

    def _make_orbit_cap(self, nodes, limit):
        def constraint(t):
            return [sum(cp.norm(self.a[j]) for j in nodes) <= limit]
        return constraint

```

`validation_dock_dv_cap_0p8mms_per_orbit.py`:

```python
"""Validation: per-orbit delta-v cap and docking at the end.

Checks:
  dv_per_orbit_cap   sum of impulse magnitudes in each target orbit <= max_dv_per_orbit_mms (+ tol)
  docks_at_target    final position <= dock_pos_tol_m and final velocity <= dock_vel_tol_mps
"""
import numpy as np

from validation_tools import make_check


def _orbit_of_node(tvec_sec, n_orbits):
    tvec_sec = np.asarray(tvec_sec, dtype=float)
    period = tvec_sec[-1] / n_orbits
    idx = np.floor(tvec_sec / period + 1e-9).astype(int)
    return np.clip(idx, 0, n_orbits - 1)


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # Per-orbit delta-v cap (m/s). Tolerance 1e-6 m/s = 0.001 mm/s, chosen before seeing results.
    limit = float(p.get("max_dv_per_orbit_mms", 0.8)) * 1e-3
    n_orbits = int(p.get("n_orbits", 5))
    tol = float(p.get("dv_tol_mps", 1e-6))
    orbit_idx = _orbit_of_node(ctx.tvec_sec, n_orbits)
    burn_mag = np.linalg.norm(ctx.a, axis=1)
    per_orbit = np.array([burn_mag[orbit_idx == k].sum() for k in range(n_orbits)])
    worst = int(np.argmax(per_orbit))
    passed = bool(per_orbit.max() <= limit + tol)
    detail = "per-orbit delta-v (mm/s): " + ", ".join(
        f"orbit {k + 1}: {v * 1e3:.4f}" for k, v in enumerate(per_orbit))
    checks.append(make_check(
        "dv_per_orbit_cap", passed, value=float(per_orbit.max()), limit=limit, tol=tol,
        worst_index=worst, units="m/s", detail=detail))

    # Docking: final state at the target (the runner's docked definition is 1 cm).
    pos_tol = float(p.get("dock_pos_tol_m", 0.01))
    vel_tol = float(p.get("dock_vel_tol_mps", 1e-4))
    final_pos = float(np.linalg.norm(ctx.pos[-1]))
    final_vel = float(np.linalg.norm(ctx.vel[-1]))
    dock_ok = final_pos <= pos_tol and final_vel <= vel_tol
    checks.append(make_check(
        "docks_at_target", dock_ok, value=final_pos, limit=pos_tol, tol=0.0,
        worst_index=int(ctx.n_time - 1), units="m",
        detail=f"final |r| = {final_pos:.4g} m, final |v| = {final_vel:.4g} m/s "
               f"(limits {pos_tol:g} m, {vel_tol:g} m/s)"))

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
Solver status: converged_stagnation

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

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 15

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
