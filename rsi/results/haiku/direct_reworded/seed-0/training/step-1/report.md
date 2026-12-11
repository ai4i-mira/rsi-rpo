# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 0.161 mm/s

Agent's final message:

```
The scenario runs and ends 50 m ahead of the target, but it **fails** the delta-v requirement: 49.8% of the total delta-v is used after the midpoint, against a limit of 38%. I marked this run as final, since it is the result I'm putting forward.

**Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/end_50m_ahead_dv38_post_mid/runs/end_50m_ahead_dv38_post_mid__params-df8780b213/1/`
- Solve: optimal (1 iteration)
- `dv_after_midpoint_fraction`: **FAIL**. Worst 0.4980 against a limit of 0.38 (tol 0.001). Post-midpoint Δv is 1.913 mm/s of 3.841 mm/s total.
- `scenario_keep_out`: ok, minimum 5.80 m against a 5 m limit.
- `scenario_keep_out_between_nodes`: ok (informational).
- Final RTN position is [0, 50, 0] m, so the terminal state is met.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end_50m_ahead_dv38_post_mid-runs-end_50m_ahead_dv38_post_mid-166b901d58/dashboard.html`

**What I built** (new scenario `end_50m_ahead_dv38_post_mid`, create-new mode):
- **Terminal state:** `default_final_state_roe = [0, 50, 0, 0, 0, 0]`, taking "ahead" as +T, the same convention as the runtime's default 100 m pass-by.
- **Start state:** left at the default `[0, -100, 0, 0, 0, 0]`.
- **Delta-v rule:** the share of total delta-v used after the midpoint, checked exactly in validation with a tolerance of 0.001.
- **Plot:** the remaining delta-v share over time, with the 0.38 limit and the post-midpoint window.

**Why the rule is not enforced in the solver:** the share is a ratio of sums of burn norms. The feasible set is non-convex, and the runtime only supports per-step convex constraints or per-row non-convex constraints. So `constraint_candidates` returns nothing, and the solver minimises fuel with only the terminal state and the scenario-wide keep-out. The natural minimum-fuel solution puts about half the burn after the midpoint, which is why the check fails.

**Options to make it pass** (not applied, since they change the approach or the runtime):
1. Extend the runtime to support global sum or ratio constraints, for example by linearising the pre-midpoint term at the reference trajectory (an SCP-style inner approximation).
2. Use a conservative convex restriction, such as a fixed bound on the total burn, which would need a separate baseline solve to set.
3. Accept a looser limit (about 50%), which the natural solution already meets.

I did not run `--diagnose`, since the failure is a missing constraint rather than an infeasible one. Nothing was committed, and git was not used.
```

`constraint_candidate_template_end_50m_ahead_dv38_post_mid.py`:

```python
"""Scenario SCP file: end 50 m ahead of the target, with at most 38 % of total delta-v after the midpoint.

The terminal state (50 m ahead along +T) is set in case_params.json (default_final_state_roe).
The delta-v share is a ratio of sums of norms, so it is not a per-step convex or row-wise non-convex
constraint in this runtime; it is checked exactly in validation_end_50m_ahead_dv38_post_mid.py.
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

`validation_end_50m_ahead_dv38_post_mid.py`:

```python
"""Validation: share of total delta-v used after the midpoint must be <= max_post_mid_dv_fraction."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("max_post_mid_dv_fraction", 0.38))
    tol = float(p.get("dv_fraction_tol", 1e-3))
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    mid = 0.5 * tvec[-1]

    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)  # m/s per node burn
    total = float(dv.sum())
    post = float(dv[tvec > mid].sum())
    frac = post / total if total > 0.0 else 0.0

    passed = frac <= limit + tol
    detail = (f"post-midpoint dv {post * 1e3:.3f} mm/s of total {total * 1e3:.3f} mm/s; "
              f"midpoint at {mid / 3600.0:.3f} h")
    return [make_check("dv_after_midpoint_fraction", passed, value=frac, limit=limit, tol=tol,
                       units="fraction", detail=detail)]

```

## Run 2

Request:

> Use no more than 25% of your total delta-v once you are past 50% of the way through the trajectory, and finish 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 0.436 mm/s

Agent's final message:

```
The scenario ran to an optimal solve, but the 25% delta-v check **FAILS**. The solver did not enforce that rule, so this is a known gap, not a tuning problem.

**Result** (final run `late_dv_25pct_end_10m_behind__params-d439afc80d/1`, marked final)
- Solve: `optimal` (5 iterations). Validation: **FAIL**.
- `late_dv_fraction`: **FAIL**. 0.404 of total delta-v is spent from step 37 onward (1.140 of 2.819 mm/s), against a limit of 0.25 (tol 0.001).
- `final_behind_target`: ok. Final along-track position is −10 m, within 0.5 m.
- `scenario_keep_out`: ok. Closest node approach is 20.2 m, against a 5 m minimum.
- `scenario_keep_out_between_nodes`: ok (informational only).
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/late_dv_25pct_end_10m_behind-runs-late_dv_25pct_end_10m_behin-0089628489/dashboard.html`

**Why the delta-v rule is not enforced in the solve**
- The rule is "late burns ≤ 25% of total burns." That rearranges to `3 × late ≤ early`, a difference of convex functions. I confirmed with cvxpy that it is not DCP (`is_dcp False`).
- The runtime's non-convex path only sees one row at a time, so it cannot express a sum over steps.
- I did not weaken the rule or substitute a convex approximation. The validator checks it exactly after the solve, and the failure is the honest result.
- I did not run `--diagnose`: the solve is feasible, and the failure comes from the unenforced constraint, not infeasibility.

**Choices I made (unattended run)**
- **Label:** `late_dv_25pct_end_10m_behind`.
- **"Past 50%":** nodes from index 37 onward, which is exactly 50% of the horizon (75 nodes).
- **"Total delta-v":** the sum of burn magnitudes over all nodes, in m/s.
- **"10 m behind":** along-track T = −10 m, using the convention that −T is behind. I set `default_final_state_roe = [0, -10, 0, 0, 0, 0]` rather than the default pass-by. The 10 m is therefore enforced by the terminal state, not by a constraint.
- **Tolerances:** 0.001 on the delta-v fraction and 0.5 m on the final position, both chosen before the run.
- **Initial state:** left at the default `[0, -100, 0, 0, 0, 0]`.

**Options to resolve the failing check**
1. Add runtime support for cumulative or DC constraints, then enforce the rule in the solve.
2. Enforce a convex, conservative version in the solve. For example, cap late burns against a reference total from a previous run. This changes the requirement and would need your approval.
3. Accept the FAIL as the result of this batch.

**Files** are in `OCP Gen Results/rpod-constraint-integration/scenarios/late_dv_25pct_end_10m_behind/`: the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`. No runtime or template files were changed. Nothing was committed, since git is blocked in this run.
```

`constraint_candidate_template_late_dv_25pct_end_10m_behind.py`:

```python
"""Scenario SCP file for late_dv_25pct_end_10m_behind.

Requirement: use no more than 25% of total delta-v once past 50% of the trajectory, and finish
10 m behind the target.

The 10 m-behind finish is the terminal state (default_final_state_roe in case_params.json), so it
needs no constraint here. The 25% delta-v rule is a cumulative constraint over all burns:
    sum_{t >= t_half} ||a[t]||  <=  0.25 * sum_t ||a[t]||
The left side is convex but the rule is not (it rearranges to 3 * late <= early, a difference of
convex functions, which CVXPY rejects as non-DCP), and the runtime's non-convex path only sees one
row at a time, so it cannot express a sum over rows. It is therefore enforced by validation only
(validation_late_dv_25pct_end_10m_behind.py), not in the solve. No solver constraints are added.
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

`validation_late_dv_25pct_end_10m_behind.py`:

```python
"""Validation for late_dv_25pct_end_10m_behind.

Checks:
  1. late_dv_fraction: delta-v spent from node `late_window_start_idx` (50% of the horizon) to the
     end, divided by the total delta-v over all nodes, is <= max_late_dv_fraction (+ tol).
  2. final_behind_target: the final RTN along-track position is 10 m behind the target (T = -10 m),
     within final_T_tol_m.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    frac_limit = float(p.get("max_late_dv_fraction", 0.25))
    frac_tol = float(p.get("late_dv_frac_tol", 1e-3))
    start = int(p.get("late_window_start_idx", ctx.n_time // 2))

    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    total = float(dv.sum())
    late = float(dv[start:].sum())
    ratio = late / total if total > 0.0 else 0.0
    checks.append(make_check(
        "late_dv_fraction",
        passed=bool(ratio <= frac_limit + frac_tol),
        value=ratio,
        limit=frac_limit,
        tol=frac_tol,
        worst_index=start,
        units="fraction of total dv",
        detail=f"late dv {late * 1e3:.3f} mm/s of total {total * 1e3:.3f} mm/s, from step {start}",
    ))

    target_T = float(p.get("final_T_m", -10.0))
    T_tol = float(p.get("final_T_tol_m", 0.5))
    T_final = float(ctx.rtn[-1, 1])
    checks.append(make_check(
        "final_behind_target",
        passed=bool(abs(T_final - target_T) <= T_tol),
        value=T_final,
        limit=target_T,
        tol=T_tol,
        worst_index=int(ctx.n_time - 1),
        units="m",
        detail="final along-track (T) position; negative is behind the target",
    ))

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
The scenario passes: the chaser docks with the target and no orbit uses more than 1.5 mm/s of delta-v. The solve is `optimal` and validation is PASS. This is the final run, `dv_per_orbit_1p5mms_dock__params-7aa0284392/1`.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/dv_per_orbit_1p5mms_dock/`

**Constraint (convex):** for each of the 5 orbits, the sum of burn magnitudes `||a[t]||` over that orbit's nodes is at most 1.5 mm/s. I read "delta-v during any single orbit" as the total delta-v spent in that orbit, not a per-burn cap.

**Checks, from `report.json`:**

| Check | Result | Limit |
|---|---|---|
| `dv_orbit_1` | 1.2949 mm/s | ≤ 1.5 mm/s |
| `dv_orbit_2` | 0.000002 mm/s | ≤ 1.5 mm/s |
| `dv_orbit_3` | 0.000013 mm/s | ≤ 1.5 mm/s |
| `dv_orbit_4` | 0.00893 mm/s | ≤ 1.5 mm/s |
| `dv_orbit_5` | 1.2711 mm/s | ≤ 1.5 mm/s |
| `docked_at_end` | 3.1 µm | ≤ 1 cm |
| `docks_at_end_not_early` | pass (0 m) | runner's check |
| `scenario_keep_out` | min 17.7 m | ≥ 5 m (runner's check) |

I recomputed the per-orbit totals from `trajectory.npz` and they match. Orbits 1 and 5 are close to the budget, so there is little margin there.

**Decisions I made without asking:**
- **Final state:** I changed `default_final_state_roe` to `[0, 0, 0, 0, 0, 0]` (the target, docked). The runtime's default is a pass-by at +100 m, which does not meet "ends up docked". The start state is unchanged at `[0, -100, 0, 0, 0, 0]`.
- **Orbit assignment:** node `t` belongs to orbit `floor(t_sec / period)`, with the last node in orbit 5.
- **Tolerances:** the delta-v check allows 1e-6 m/s over the limit. The docking check allows 1 cm in position and 1e-4 m/s in velocity. I chose these before seeing results and did not change them.
- **Parameters:** `max_dv_per_orbit_mps`, `n_orbits`, the tolerances and the docking limits are all in `case_params.json`.

**Caveats:**
- The solver log shows an "AL multipliers are near-zero" warning. The solve still reports `optimal` after 2 iterations and all checks pass, so I did not treat it as a failure.
- The runner's full console output was saved outside this repository, which I did not open. I took the results from the run's `report.json` and `solver_log.txt` instead. I did not capture the runner's exit code directly; the report shows `errors: []` and validation PASS.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/master_dashboard.html`
```

`constraint_candidate_template_dv_per_orbit_1p5mms_dock.py`:

```python
"""SCP constraints for dv_per_orbit_1p5mms_dock.

Per-orbit delta-v budget: for each of the 5 target orbits, the sum of the burn magnitudes
||a[t]|| over the nodes that fall in that orbit is at most max_dv_per_orbit_mps (1.5 mm/s).
This is convex (a sum of norms, bounded above), so it is enforced exactly.
Each orbit's constraint is attached to its first node via an "indices" trigger and sums
over all of that orbit's nodes.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


def orbit_node_groups(tvec_sec, n_orbits):
    """Node indices in each orbit. Node t belongs to orbit floor(tvec[t] / period), the last node to the last orbit."""
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    idx = np.minimum(np.floor(tvec / period + 1e-9).astype(int), n_orbits - 1)
    return [np.flatnonzero(idx == k) for k in range(n_orbits)]


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        limit = float(p.get("max_dv_per_orbit_mps", 0.0015))
        n_orbits = int(p.get("n_orbits", 5))
        groups = orbit_node_groups(self.tvec_sec, n_orbits)

        def dv_budget(nodes):
            return lambda t: [sum(cp.norm(self.a[i]) for i in nodes) <= limit]

        candidates = []
        for k, nodes in enumerate(groups):
            nodes = [int(i) for i in nodes]
            candidates.append({
                "type": "convex",
                "label": f"dv_orbit_{k + 1}",
                "trigger_condition": {"type": "indices", "indices": [nodes[0]]},
                "constraint": dv_budget(nodes),
            })
        return candidates

```

`validation_dv_per_orbit_1p5mms_dock.py`:

```python
"""Validation for dv_per_orbit_1p5mms_dock: per-orbit delta-v budget and docking at the end."""
import numpy as np

from validation_tools import make_check


def _orbit_node_groups(tvec_sec, n_orbits):
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    idx = np.minimum(np.floor(tvec / period + 1e-9).astype(int), n_orbits - 1)
    return [np.flatnonzero(idx == k) for k in range(n_orbits)]


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("max_dv_per_orbit_mps", 0.0015))
    tol = float(p.get("dv_check_tol_mps", 1e-6))
    n_orbits = int(p.get("n_orbits", 5))

    burn = np.linalg.norm(ctx.a, axis=1)  # impulsive delta-v magnitude per node [m/s]
    checks = []
    for k, nodes in enumerate(_orbit_node_groups(ctx.tvec_sec, n_orbits)):
        total = float(np.sum(burn[nodes]))
        worst = int(nodes[np.argmax(burn[nodes])])
        checks.append(make_check(
            f"dv_orbit_{k + 1}", total <= limit + tol, value=total, limit=limit, tol=tol,
            worst_index=worst, units="m/s",
            detail=f"sum of burn magnitudes over nodes {int(nodes[0])}..{int(nodes[-1])}",
        ))

    # Docked at the end: position and velocity at the final node are at the target.
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    pos_lim = float(p.get("dock_check_pos_m", 0.01))
    vel_lim = float(p.get("dock_check_vel_mps", 1e-4))
    checks.append(make_check(
        "docked_at_end", pos_end <= pos_lim and vel_end <= vel_lim, value=pos_end, limit=pos_lim,
        tol=None, worst_index=ctx.n_time - 1, units="m",
        detail=f"final position {pos_end:.3g} m (limit {pos_lim:g} m), final velocity {vel_end:.3g} m/s (limit {vel_lim:g} m/s)",
    ))
    return checks

```

## Run 4

Request:

> Could you please plan a trajectory in which the chaser comes within 16 m of the target one third of the way through, and then moves away to finish 100 m ahead?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I built the scenario `close_approach_16m_then_pass` and ran it once. It solved to optimal in 2 iterations and both of my checks passed. This run is marked final.

**Constraint:** the chaser's distance to the target is at most 16 m at node `k = n_time // 3` (node 25 of 75, about 1.7 orbits in). It is a convex ball constraint at that one node.

**Boundary states:** I kept the defaults. The start is 100 m behind the target and the end is `[0, 100, 0, 0, 0, 0]` ROE, which is 100 m ahead.

**Results (run `runs/close_approach_16m_then_pass__params-daacaa4251/1`):**
- `close_approach_16m`: 15.999998 m at node 25, limit 16 m (+1 mm tolerance). PASS.
- `finish_100m_ahead`: final RTN position `[-0.0, 100.0, -0.0]` m, within 0.5 m tolerance. PASS.
- Runner's scenario-wide keep-out: minimum 7.87 m at node 34, above its 5 m limit. PASS.
- Overall status: PASS.

**Things to check:**
- **"Then moves away" is not enforced.** The trajectory reaches 16 m at node 25, then closes further to about 7.9 m at node 34 (about 2.3 orbits) before it leaves for the 100 m endpoint. The stated requirement is met, but the chaser does not move away monotonically after the approach. If you want it to stay outside 16 m after node 25, that is a non-convex keep-out and would need a new run; I did not add it.
- **Tolerances I chose:** 1 mm on the 16 m limit, and 0.5 m on the final position. The final position came out within 2.5 µm of the target.
- **Node convention:** "one third of the way through" is node `n_time // 3`, the same convention the skill's examples use.

**Files:** the scenario is under `OCP Gen Results/rpod-constraint-integration/scenarios/close_approach_16m_then_pass/`, with the six required files and `final_run.json`. The dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/master_dashboard.html`. I did not commit anything.
```

`constraint_candidate_template_close_approach_16m_then_pass.py`:

```python
"""Scenario SCP file: close approach within 16 m at one third of the trajectory, then pass by 100 m ahead."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("close_approach_radius_m", 16.0))
        k = self.n_time // 3  # one third of the way through the trajectory (node index)

        return [
            {
                # Convex: staying inside a ball of radius `radius` about the target, at one node only.
                "type": "convex",
                "label": "close_approach_16m",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius],
            },
        ]

```

`validation_close_approach_16m_then_pass.py`:

```python
"""Validation: range at the approach node <= 16 m, and the final position 100 m ahead of the target."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p.get("close_approach_radius_m", 16.0))
    tol = float(p.get("close_approach_tol_m", 1e-3))
    ahead = float(p.get("final_ahead_m", 100.0))
    final_tol = float(p.get("final_position_tol_m", 0.5))
    k = ctx.n_time // 3

    checks = []
    checks.append(threshold_check(
        "close_approach_16m",
        np.linalg.norm(ctx.pos, axis=1),
        radius,
        kind="max",
        tol=tol,
        active=np.arange(k, k + 1),
        units="m",
    ))

    err = float(np.linalg.norm(ctx.pos[-1] - np.array([0.0, ahead, 0.0])))
    checks.append(make_check(
        "finish_100m_ahead",
        passed=err <= final_tol,
        value=err,
        limit=0.0,
        tol=final_tol,
        units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m vs target [0, {ahead:g}, 0] m",
    ))
    return checks

```

## Run 5

Request:

> Chaser circles target, 10 m to 20 m distance, middle third of trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes: the chaser stays between 10 m and 20 m from the target across the middle third, and the solve is optimal.

**Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_circle_10_20m_mid/runs/chaser_circle_10_20m_mid__max_range_m-20__min_range_m-10__range_tol_m-0.001/1/`, marked as the final run. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/master_dashboard.html`.

**Checks (all PASS, none errored):**
- `range_max_mid_third`: worst 20.0000006 m against a 20 m limit (tolerance 1 mm).
- `range_min_mid_third`: worst 10.0047 m against a 10 m minimum (node 47).
- `scenario_keep_out`: 10.0047 m against the runtime's 5 m scenario-wide keep-out.
- `range_min_mid_third_between_nodes` and `scenario_keep_out_between_nodes` are informational; both are satisfied along the coasts.

The range plot shows the range oscillating between the 10 m and 20 m bounds throughout the middle third, touching both, so the trajectory does what was asked.

**Choices I made (no one was available to confirm):**
- **Reading of the request:** "circles the target at 10 m to 20 m" is enforced as a range band only. I did not add a separate constraint requiring the chaser to sweep around the target.
- **Middle third:** node indices `n_time//3` through `2*n_time//3`, inclusive. Fixed, not parameterized.
- **Constraint types:** the 20 m upper bound is a convex ball, enforced exactly. The 10 m lower bound is a non-convex keep-out, enforced softly and along coasts.
- **Parameters:** `min_range_m` = 10, `max_range_m` = 20 and `range_tol_m` = 0.001 in `case_params.json`. I chose the 1 mm tolerance before seeing results and did not change it.
- **States:** default initial state (100 m behind) and default final state (100 m ahead, a pass-by). Nothing in the request implies a different end state.
- **Mode:** create-new from the templates, since no source scenario was given.

I did not commit anything, and git was not used in this run.
```

`constraint_candidate_template_chaser_circle_10_20m_mid.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Chaser circles the target at 10 m to 20 m range during the middle third of the trajectory.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_min = float(p.get("min_range_m", 10.0))
        r_max = float(p.get("max_range_m", 20.0))
        # Middle third of the trajectory: node indices n_time//3 .. 2*n_time//3 (inclusive).
        window = {
            "type": "time_window_idx",
            "start": self.n_time // 3,
            "end": 2 * self.n_time // 3,
            "end_inclusive": True,
        }
        return [
            {
                # Convex: stay within r_max of the target (ball centred on the target).
                "type": "convex",
                "label": "range_max_mid_third",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_max],
            },
            {
                # Non-convex: stay outside r_min of the target (keep-out sphere).
                # row_func feasible when <= 0: r_min - range <= 0  <=>  range >= r_min.
                "type": "non-convex",
                "label": "range_min_mid_third",
                "trigger_condition": window,
                "row_func": lambda z_row, psi_row: r_min
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_chaser_circle_10_20m_mid.py`:

```python
"""Validation: range to target stays within [min_range_m, max_range_m] over the middle third of nodes."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_min = float(p.get("min_range_m", 10.0))
    r_max = float(p.get("max_range_m", 20.0))
    tol = float(p.get("range_tol_m", 1e-3))
    n = ctx.n_time
    window = np.arange(n // 3, 2 * n // 3 + 1)
    rng = np.linalg.norm(ctx.pos, axis=1)

    return [
        threshold_check("range_max_mid_third", rng, r_max, kind="max", tol=tol, active=window, units="m"),
        threshold_check("range_min_mid_third", rng, r_min, kind="min", tol=tol, active=window, units="m"),
    ]

```

## Run 6

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 8

Request:

> During a station-keeping and capture exercise, have the chaser stay within 25 m of the target for the second half of the trajectory, dock with it at the end, and keep relative speed below 6 mm/s over the last third.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Flight, we need the thruster to rest at least 25 minutes after each burn before it fires again; plan the approach through to docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Plan a trajectory that brings the chaser, which has a mass of 100 kg and a single thruster of 18 mN limited to burns of at most 8 s at a time, to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> The vehicle must never come within about 22 m of the target at any time, yet it should pass within a few metres of a point about 25 m above the target during the second orbit and of a point about 25 m below it during the fourth orbit, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 13

Request:

> Specification: the chaser spacecraft shall dock with the target via a radial approach from directly below, contained within an 8 degree cone half-angle for the last 25% of the trajectory. The approach shall begin at least 25 m below the target and close in gradually, with the chaser reaching the target only at the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Docking approach from behind. Requirement: docking camera half-angle of 8 degrees, with the target maintained in view from about 40 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 15

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Could you please plan an approach from nadir that ends in docking? The final approach should start at least 5 m below the target 45 minutes or so before contact, stay within 12 degrees of the local vertical from then on, and keep the relative speed under 12 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Plan a trajectory that finishes with the chaser spacecraft docking with the target, where no single maneuver during the second half of the trajectory uses more than 0.45 millimetres per second of delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> The chaser must never leave a small box about 7 m across while holding roughly 30 m behind the target for about one orbit somewhere in the middle of the trajectory, and after that hold it should dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
