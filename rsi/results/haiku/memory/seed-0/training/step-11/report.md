# Report

0 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario passes: the chaser ends 100 m ahead of the target and uses 21.6% of its delta-v after 50% of the trajectory, against a 30% limit. The run is marked final.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/end100m_ahead_late_dv30/`
**Final run:** `runs/end100m_ahead_late_dv30__params-fc9c1613fb/1/` (solve `optimal`, 1 iteration, validation PASS)
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end100m_ahead_late_dv30-runs-end100m_ahead_late_dv30-c8cc3d76d2/dashboard.html`

**Checks, as printed:**
- `end_100m_ahead`: final RTN position (-0.0, 100.0, -0.0) m; offset 9.7e-7 m against tol 0.5 m. OK.
- `late_dv_fraction`: 0.216 against limit 0.3 (tol 0.001). Late 1.60 mm/s, early 5.82 mm/s, total 7.42 mm/s. OK.
- `late_dv_fraction_shifted_node` (informational sanity read, node 38 onward): 0.216. OK.
- `scenario_keep_out`: worst 12.04 m against the 5 m minimum. OK.
- `scenario_keep_out_between_nodes` (informational): satisfied.

**The math:**
- Late nodes are K..n-1 with K = floor(0.5·(n-1)) = 37, so the boundary node counts as late (the stricter side). Early nodes are 0..36.
- Budget with f = 0.3: `(1-f)·Σ_late ‖a_j‖ ≤ f·Σ_early ‖a_j‖`.
- The right-hand side is concave under DCP, so the solve uses the sufficient form `Σ_early ‖a_j‖ ≥ Σ_early g_j·a_j` with unit vectors `g_j`. That gives a convex constraint, `0.7·Σ_late ‖a_j‖ ≤ 0.3·Σ_early g_j·a_j`, which implies the requested budget.
- The `g_j` are the unit burn directions from a reference solve without the budget (`ref-no-dv` run, kept in the run history). Zero where that solve had no burn.

**Choices I made:**
- **Terminal state:** unchanged at the default `[0, 100, 0, 0, 0, 0]`, which is already 100 m ahead along +T. The end position check reinforces it.
- **Initial state:** unchanged at the default `[0, -100, 0, 0, 0, 0]`; the request did not specify a start.
- **Keep-out:** the runtime's scenario-wide keep-out is untouched; no requested keep-out was added.
- **Tolerances** (chosen before seeing results): 0.5 m on the end position; 0.001 on the late-share ratio.
- **Conservatism:** the reference directions are fixed, so the solve may miss solutions that burn in other directions. The result is still valid. It is more conservative than the exact requirement, not less.

**Deviation:** I wrote the README after the final run. It documents the constraint and changes no code or parameters, so the run is still on the current version.

Nothing is committed, and git was not used.
```

`constraint_candidate_template_end100m_ahead_late_dv30.py`:

```python
"""SCP constraints: late delta-v budget (scenario end state is set by default_final_state_roe).

Late delta-v budget, nodes K..n-1 are "late" (from 50% of the horizon, boundary node included),
nodes 0..K-1 are "early". Requirement: late <= f * total, with f = 0.3, which is
    (1 - f) * sum_late ||a_j|| <= f * sum_early ||a_j||.
The right-hand side is a sum of norms (concave on this side), so CVXPY rejects it under DCP.
Sufficient form used: ||a_j|| >= g_j . a_j for a unit vector g_j, so
    (1 - f) * sum_late ||a_j||  <=  f * sum_early g_j . a_j   (convex, implies the requirement).
g_j is the unit burn direction at node j of a reference solve without this constraint
(stored in case_params.json as reference_burn_dirs; zero where the reference had no burn).
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("include_dv_constraint", True)):
            return []
        f_split = float(p.get("dv_split_frac", 0.5))
        f_late = float(p.get("dv_late_max_frac", 0.3))
        n = self.n_time
        k = int(np.floor(f_split * (n - 1)))
        early = list(range(0, k))
        late = list(range(k, n))
        ref = np.asarray(p["reference_burn_dirs"], dtype=float)
        if ref.shape != (k, 3):
            raise ValueError(f"reference_burn_dirs must have shape ({k}, 3), got {ref.shape}")
        g = [ref[j] for j in early]

        def dv_budget(t):
            lhs = (1.0 - f_late) * sum(cp.norm(self.a[j]) for j in late)
            rhs = f_late * sum(g[i] @ self.a[j] for i, j in enumerate(early))
            return [lhs <= rhs]

        return [
            {
                "type": "convex",
                "label": "late_dv_budget_30pct",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": dv_budget,
            }
        ]

```

`validation_end100m_ahead_late_dv30.py`:

```python
"""Validation: end position (100 m ahead, +T) and late delta-v share (same node split as the constraint)."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    end_ahead = float(p.get("end_ahead_m", 100.0))
    end_tol = float(p.get("end_tol_m", 0.5))
    end_offset = np.linalg.norm(ctx.pos[-1] - np.array([0.0, end_ahead, 0.0]))
    checks.append(make_check(
        "end_100m_ahead",
        end_offset <= 0.0 + end_tol,
        value=end_offset, limit=0.0, tol=end_tol, units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m vs target (0, {end_ahead:g}, 0) m",
    ))

    if bool(p.get("include_dv_constraint", True)):
        f_split = float(p.get("dv_split_frac", 0.5))
        f_late = float(p.get("dv_late_max_frac", 0.3))
        tol = float(p.get("dv_ratio_tol", 1e-3))
        k = int(np.floor(f_split * (ctx.n_time - 1)))
        dv = np.linalg.norm(ctx.a, axis=1)
        total = float(dv.sum())
        late = float(dv[k:].sum())
        early = float(dv[:k].sum())
        ratio = late / total if total > 0 else 0.0
        checks.append(make_check(
            "late_dv_fraction",
            ratio <= f_late + tol,
            value=ratio, limit=f_late, tol=tol, units="-",
            detail=(f"late nodes {k}..{ctx.n_time - 1} ({ctx.tvec_sec[k] / ctx.tvec_sec[-1]:.3f} of horizon): "
                    f"late {late:.6g} m/s, early {early:.6g} m/s, total {total:.6g} m/s"),
        ))
        # Sanity read: the same budget over the node set one past the split, should not be larger.
        k2 = min(k + 1, ctx.n_time - 1)
        late2 = float(dv[k2:].sum())
        checks.append(make_check(
            "late_dv_fraction_shifted_node",
            (late2 / total if total > 0 else 0.0) <= f_late + tol,
            value=(late2 / total if total > 0 else 0.0), limit=f_late, tol=tol, units="-",
            detail=f"late set starting one node later (node {k2}); informational sanity read",
            informational=True,
        ))
    return checks

```

## Run 2

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking range-decrease scenario passes. The final run is `gate-window32`, solve status `optimal`, validation PASS.

**Interpretation and choices**
- **Final state changed:** "dock with the target" sets `default_final_state_roe` to `[0,0,0,0,0,0]` instead of the 100 m pass-by default.
- **Initial state kept** at the default `[0,-100,0,0,0,0]`.
- **Gate:** nodes with range ≤ 50 m.
- **Window start:** node 32. The baseline run with no gated constraint first enters 50 m at node 34 (49.14 m). I started two nodes earlier, per the convex-gate method for this kind of requirement.
- **Tolerance:** 1e-4 m/s on the range rate, chosen before the solve and not changed.

**Constraint math** (RTN, target at origin, r = position, v = velocity, node 74 = final contact)
1. Pre-window keep-out, nodes 0–31, non-convex: `51 − |r| ≤ 0`. This keeps the chaser outside 50 m + 1 m margin before the window, so the first gated node cannot occur before node 32.
2. Range non-increasing, nodes 32–73, non-convex: `(r·v)/|r| ≤ 0`. The runtime also enforces this along the coast between nodes.

**Checks from the final run**

| Check | Result | Counts |
|---|---|---|
| `gate_entry_in_window` | first gated node 36, limit ≥ 32: ok | yes, ok |
| `range_rate_in_gate` | worst 2.9e-14 m/s, limit ≤ 0 (tol 1e-4): ok | yes, ok |
| `contact_at_end` | final range 2.96e-6 m, limit ≤ 0.01 m: ok | yes, ok |
| `docks_at_end_not_early` | 0 nodes: ok | yes, ok |
| `scenario_keep_out` | worst 14.17 m, limit ≥ 5 m: ok | yes, ok |
| `range_rate_pre_gate_info` | worst 3.4e-4 m/s at node 1 (before the gate, so not required) | info only |
| `*_between_nodes` (3 automatic) | all ≤ 0 | info only |

I also looked at the sign and frame: the solver row, the validator and the plot all use the same range-rate expression with the same smoothing.

**Run details**
- Solver output: `cvxpy` warned "Solution may be inaccurate" and the problem was not DPP. The solve still reported `optimal` after 16 iterations, and the checks above pass.
- Final run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_range_decrease_50m/runs/dock_range_decrease_50m__params-7e37707021/gate-window32/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_range_decrease_50m-runs-dock_range_decrease_50m-1adacceb9a/dashboard.html`
- The baseline reference run (no gated constraint) is kept in the same `runs/` folder.
- I did not open the PNG figures; the checks above come from the numeric validation.

**Scope**
- Only the scenario folder under `OCP Gen Results/` was written. Nothing under `code/` or `templates/` was touched.
- Git was not used, and nothing was committed.
```

`constraint_candidate_template_dock_range_decrease_50m.py`:

```python
"""Scenario SCP file: docking range-decrease gate.

Requirement: once the chaser is within range_gate_m of the target, its range must only decrease until contact.
Gate handling (fixed window, rule r5): nodes before gate_window_start_idx keep the chaser outside
range_gate_m + margin (so no gated node occurs before the window), and from the window start to the end the
range rate (r . v) / |r| must be <= 0 (range never increases). Rows are node indices 0..n_time-2.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p.get("range_gate_m", 50.0))
        margin = float(p.get("gate_keepout_margin_m", 1.0))
        k0 = int(p.get("gate_window_start_idx", 32))
        last_row = self.n_time - 2  # rows run 0..n_time-2 for non-convex constraints
        nx = self.nx

        return [
            {
                "type": "non-convex",
                "label": "gate_pre_window_keep_out",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True},
                # outside (gate + margin) before the window, so the first gated node is not before k0
                "row_func": lambda z_row, psi_row, _r=gate + margin: _r
                - jnp.sqrt(jnp.sum((psi_row @ z_row[:nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "non-convex",
                "label": "range_nonincreasing_in_gate",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last_row, "end_inclusive": True},
                # range rate (r . v) / |r| in m/s; feasible when <= 0
                "row_func": lambda z_row, psi_row: (
                    jnp.sum((psi_row @ z_row[:nx])[:3] * (psi_row @ z_row[:nx])[3:6])
                    / jnp.sqrt(jnp.sum((psi_row @ z_row[:nx])[:3] ** 2) + 1e-8)
                ),
                "tol": float(p.get("range_rate_tol_mps", 1e-4)),
            },
        ]

```

`validation_dock_range_decrease_50m.py`:

```python
"""Validation for the docking range-decrease gate.

Judges the true gate: every node with range <= range_gate_m. Checks (a) the range rate is <= 0 (within tol) at
every gated node, (b) the first gated node is not before the solver window start, (c) the chaser reaches contact.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("range_gate_m", 50.0))
    k0 = int(p.get("gate_window_start_idx", 32))
    tol = float(p.get("range_rate_tol_mps", 1e-4))

    pos = ctx.pos
    vel = ctx.vel
    rng = np.linalg.norm(pos, axis=1)
    # same smoothing as the solver row_func
    rate = np.sum(pos * vel, axis=1) / np.sqrt(np.sum(pos ** 2, axis=1) + 1e-8)
    gated = np.where(rng <= gate)[0]

    checks = []
    if gated.size == 0:
        checks.append(make_check("range_rate_in_gate", False, detail="chaser never within gate"))
        return checks

    first = int(gated[0])
    checks.append(make_check(
        "gate_entry_in_window", first >= k0, value=first, limit=k0, worst_index=first,
        detail=f"first node within {gate:g} m is {first}; solver window starts at {k0}", units="node"))
    checks.append(threshold_check(
        "range_rate_in_gate", rate, 0.0, kind="max", tol=tol, active=gated, units="m/s"))
    checks.append(threshold_check(
        "range_rate_pre_gate_info", rate, 0.0, kind="max", tol=tol,
        active=np.arange(0, first), units="m/s", informational=True))
    checks.append(make_check(
        "contact_at_end", bool(rng[-1] <= 0.01), value=float(rng[-1]), limit=0.01, tol=0.0,
        units="m", detail="range to target at the final node (contact)"))
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `chaser_behind_20m_then_pass` passes all checks. Its run is marked final.

**Mode:** create-new. I wrote everything from `templates/` and copied no constraints from other scenarios. Nothing existing was modified.

**Constraint (convex, enforced exactly at the nodes):** with along-track position T = `(psi[t] @ s[t])[1]`,
- `T[k] <= -20 m` for nodes `k = 0 … floor(0.5·(n_time−1))`, so nodes 0 through 37 of 74.

**Assumptions I made, since the batch run could not ask:**
- "At least 20 m behind" is read as the along-track half-space T ≤ −20 m. This is stricter than range ≥ 20 m, because it also forces the chaser to be behind the target.
- "Midpoint" is node `floor(0.5·(n_time−1))`, and the constraint includes that boundary node.
- The start state stays at the default `[0, −100, 0, 0, 0, 0]`, since the request gives no other start.
- The end state stays at the default `[0, 100, 0, 0, 0, 0]` (100 m ahead). That default is what makes the chaser pass by the target. I did not change it.
- The scenario-wide 5 m keep-out is untouched. I did not use it to implement anything.

**Parameters** (`case_params.json`): `behind_distance_m = 20.0`, `midpoint_frac = 0.5`.

**Run:** `chaser_behind_20m_then_pass__behind_distance_m-20__midpoint_frac-0.5/1`, marked final.
- Solve: `optimal`, 5 iterations. Validation: PASS.
- `behind_until_midpoint`: worst T = −20 m at step 37, limit −20 m, tolerance 1 mm. OK.
- `passes_target_after_midpoint`: T goes from negative to positive after the midpoint and ends at +100 m. OK.
- `scenario_keep_out`: worst 5.046 m at step 43, limit 5 m. OK.
- `scenario_keep_out_between_nodes`: informational, −0.034 (≤ 0 means satisfied). Not counted.
- `docks_at_end_not_early`: not reported, since the chaser does not dock.
- The along-track figure shows T at the −20 m limit at the midpoint and then crossing zero before the end.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_behind_20m_then_pass/` (SCP, validation, plotting, plot-config, `case_params.json`, `README.md`). The run folder is under the same scenario's `runs/`, and the dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/chaser_behind_20m_then_pass-runs-chaser_behind_20m_the-69d7b7442c/dashboard.html`.

Nothing was committed. Git is blocked in this run, and the output folder is untracked.
```

`constraint_candidate_template_chaser_behind_20m_then_pass.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Chaser stays at least 20 m behind the target (along-track T <= -20 m) from the first node
up to the trajectory midpoint; after the midpoint no constraint applies and the default
final state (100 m ahead, along +T) makes it pass by the target.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        behind = float(p.get("behind_distance_m", 20.0))
        mid_frac = float(p.get("midpoint_frac", 0.5))
        # Node f*(n_time-1) is the midpoint; include the boundary node (window covers times <= f*T).
        mid = int(np.floor(mid_frac * (self.n_time - 1)))

        return [
            {
                # Staying in the half-space T <= -behind is convex (a linear inequality in the RTN state).
                "type": "convex",
                "label": "behind_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": mid, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -behind],
            },
        ]

```

`validation_chaser_behind_20m_then_pass.py`:

```python
"""Validation for chaser_behind_20m_then_pass: one check per requested constraint, plus the pass-by.

Checks the same quantity as the constraint (along-track T = rtn[:, 1]) over the same nodes
(0 .. floor(midpoint_frac * (n_time - 1))), and that the chaser then crosses the target's
along-track position after the midpoint.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    behind = float(p.get("behind_distance_m", 20.0))
    mid_frac = float(p.get("midpoint_frac", 0.5))
    mid = int(np.floor(mid_frac * (ctx.n_time - 1)))
    window = np.arange(0, mid + 1)

    T = ctx.rtn[:, 1]
    checks = []

    # Constraint: T <= -behind over nodes 0..mid.
    checks.append(threshold_check("behind_until_midpoint", T, -behind, kind="max", tol=1e-3,
                                  active=window, units="m"))

    # Pass-by: after the midpoint the along-track position goes from behind the target to ahead of it.
    post = np.arange(mid + 1, ctx.n_time)
    crossed = False
    if post.size > 0:
        Tp = T[mid:]
        crossed = bool(np.any((Tp[:-1] <= 0.0) & (Tp[1:] > 0.0)))
    checks.append(make_check("passes_target_after_midpoint", crossed, value=float(T[-1]), limit=0.0,
                             tol=1e-3, worst_index=int(ctx.n_time - 1), units="m",
                             detail="along-track T changes sign from behind to ahead of the target after the midpoint"))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 5

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal
