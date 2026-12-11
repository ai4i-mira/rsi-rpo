# Report

2 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T05 (approach cone): missed by 27.5 m
- the chaser reaches the target too early and waits there

Agent's final message:

```
**Result: the run is marked final and it FAILS.** The scenario does not pass. The solver returns `stopped_unbounded`, and the early-docking check fails. I did not change the runtime, the solver, or any tolerances.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_sphere15_cone10_final/runs/tumbling_sphere15_cone10_final__params-30ce4b83ba/cone-from-node71/`
Dashboards: `OCP Gen Results/rpod-constraint-integration/dashboards/master_dashboard.html` (per-scenario pages are under `dashboards/scenarios/`).

**Constraints (RTN, target at origin, n = 75 nodes, contact at node 74 at about 27,523 s)**
1. **Keep-out sphere (non-convex):** `|(R,T,N)| >= 15 m` at nodes 0–70. Node 70 is the last node at least 1800 s before contact, and the window includes it so the coast 69→70 is also enforced.
2. **Final-approach cone (convex, SOC):** `sqrt(R² + N²) <= tan(10°)·(−T)` at nodes 71–74. The apex is the target and the axis is −T ("from behind").
3. **Entry timing (validation only):** the first node with range < 15 m has time-to-contact ≤ 1800 s (+60 s tolerance).

**Parameters (`case_params.json`):** `keep_out_radius_m` 15, `cone_half_angle_deg` 10, `entry_not_before_contact_s` 1800, `entry_time_tolerance_s` 60. I changed `default_final_state_roe` from the pass-by `[0,100,0,0,0,0]` to `[0,0,0,0,0,0]` so the chaser docks. `initial_state_roe` stays at the default `[0,-100,0,0,0,0]` because the request gives no start.

**Solve status:** `stopped_unbounded` after 16 iterations. CLARABEL and ECOS both return `solver_error` on iterations where the slack is zero, and SCS then reports unbounded. The runner treats this as a failure.

**Checks for the final run**

| Check | Result |
|---|---|
| keep_out_15m_until_final_approach | PASS (worst −0.0078 m at node 70, i.e. 15.008 m) |
| final_approach_cone_10deg_from_behind | PASS (worst 2e-6 m at node 71) |
| sphere_entry_not_earlier_than_30min_before_contact | PASS (1116 s before contact, node 71) |
| keep_out_15m_coast_before_final_approach (info) | PASS |
| keep_out_sphere_until_final_approach_between_nodes (info) | PASS |
| scenario_keep_out_between_nodes (info) | PASS |
| scenario_keep_out | PASS |
| **docks_at_end_not_early** | **FAIL** |

**Why it fails:** the chaser reaches the target at node 71 (about 18.6 min before the end) and waits there for nodes 72–74. The cone check passes only because the chaser sits at the apex, which is the cheap solution the skill warns about. My own checks don't catch that.

**What happened along the way**
- **Run 1 (cone window from node 70, `max_w`):** the keep-out was violated at node 70 (worst 9.58 m), slack stayed near 28, and the penalties hit their cap. `--diagnose` (in `diagnose.json`) showed each constraint solves alone (keep-out only is optimal, cone only is optimal) but the pair does not converge with the cone at node 70.
- **Fix I made:** I moved the cone start to node 71, the first node after the keep-out window. I chose this because the request a
```

`constraint_candidate_template_tumbling_sphere15_cone10_final.py`:

```python
"""Scenario SCP file: constraints for the tumbling-target docking scenario.

Requirement: stay outside a 15 m sphere (appendage sweep) until the final approach; the final approach
docks from behind inside a 10 degree cone (apex at the target, opening toward -T); the chaser enters the
15 m sphere no earlier than 30 min before contact.

Node/time mapping (n_time = 75 nodes over the horizon, node k at tvec_sec[k], contact at node n_time-1):
  k_out     = last node with tvec <= tvec[-1] - 1800 s   (node 69, 31 min before contact)
  keep-out  = nodes 0 .. k_out+1                          (node 70 is included so that the coast 69->70 is
                                                           enforced too; the chaser cannot enter the sphere
                                                           before node 70, which is 24.8 min before contact)
  cone      = nodes k_out_end+1 .. n_time-1 = 71 .. 74    (first node after the keep-out window; fixed
                                                           window, convex SOC form)
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_keep = float(p.get("keep_out_radius_m", 15.0))
        half_deg = float(p.get("cone_half_angle_deg", 10.0))
        tan_half = float(np.tan(np.deg2rad(half_deg)))
        t_before = float(p.get("entry_not_before_contact_s", 1800.0))

        tvec = np.asarray(self.tvec_sec, dtype=float)
        k_out = int(np.max(np.where(tvec <= tvec[-1] - t_before)[0]))
        k_out_end = min(k_out + 1, self.n_time - 1)

        return [
            {
                "type": "non-convex",
                "label": "keep_out_sphere_until_final_approach",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k_out_end, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: r_keep - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "final_approach_cone_from_behind",
                "trigger_condition": {"type": "time_window_idx", "start": k_out_end + 1, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]]))
                    <= tan_half * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
        ]

```

`validation_tumbling_sphere15_cone10_final.py`:

```python
"""Validation for the tumbling-target docking scenario: one check per requested constraint, judged at the nodes.

Same quantities, windows and parameters as constraint_candidate_template_tumbling_sphere15_cone10_final.py.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    r_keep = float(p.get("keep_out_radius_m", 15.0))
    half_deg = float(p.get("cone_half_angle_deg", 10.0))
    tan_half = float(np.tan(np.deg2rad(half_deg)))
    t_before = float(p.get("entry_not_before_contact_s", 1800.0))
    entry_tol_s = float(p.get("entry_time_tolerance_s", 60.0))

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    n = int(ctx.n_time)
    k_out = int(np.max(np.where(tvec <= tvec[-1] - t_before)[0]))
    k_out_end = min(k_out + 1, n - 1)
    keep_window = np.arange(0, k_out_end + 1)
    cone_window = np.arange(k_out_end + 1, n)

    rng = np.linalg.norm(ctx.pos, axis=1)
    rtn = np.asarray(ctx.rtn, dtype=float)
    lateral = np.hypot(rtn[:, 0], rtn[:, 2])
    axial = -rtn[:, 1]  # distance behind the target along -T

    # 1) Outside the 15 m sphere at every node up to the final approach: r_keep - range <= 0 (+tol).
    checks.append(threshold_check(
        "keep_out_15m_until_final_approach", r_keep - rng, 0.0, kind="max", tol=1e-3,
        active=keep_window, units="m"))

    # 2) Inside the 10 deg cone from behind (apex at target, axis -T) over the final-approach window:
    #    |(R,N)| - tan(half) * (-T) <= 0 (+tol, in m).
    checks.append(threshold_check(
        "final_approach_cone_10deg_from_behind", lateral - tan_half * axial, 0.0, kind="max", tol=1e-3,
        active=cone_window, units="m"))

    # 3) Enters the sphere no earlier than 30 min before contact: time-to-contact at the first node
    #    inside the sphere must be <= 1800 s (+ 60 s "about" tolerance).
    inside = np.where(rng < r_keep - 1e-3)[0]
    if inside.size:
        first = int(inside[0])
        tte = float(tvec[-1] - tvec[first])
        checks.append(make_check(
            "sphere_entry_not_earlier_than_30min_before_contact", tte <= t_before + entry_tol_s,
            value=tte, limit=t_before, tol=entry_tol_s, worst_index=first, units="s",
            detail="first node inside the 15 m sphere, seconds before contact"))
    else:
        checks.append(make_check(
            "sphere_entry_not_earlier_than_30min_before_contact", False, value=None, limit=t_before,
            tol=entry_tol_s, units="s", detail="chaser never inside the sphere (not a docking)"))

    # 4) Informational: the keep-out on the coast samples before the final-approach window.
    coast_rng = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    coast_t = np.asarray(ctx.coast_t, dtype=float)
    early = coast_t <= tvec[-1] - t_before
    if np.any(early):
        checks.append(threshold_check(
            "keep_out_15m_coast_before_final_approach", r_keep - coast_rng, 0.0, kind="max", tol=1e-3,
            active=np.where(early)[0], units="m", informational=True))

    return checks

```

## Run 2

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 0.667 m

Agent's final message:

```
The scenario did not pass. The final run (window start at node 47) solved to optimal, but the radial-offset check failed: the chaser was 2.17 m off-axis at node 41, while inside 20 m.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_radial_gate_20m/runs/dock_behind_radial_gate_20m__params-67a2fb9d12/gated-w47/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_radial_gate_20m-runs-dock_behind_radial_gat-645133376e/dashboard.html`

**Checks, as printed for the final run:**
- `[ok]` trailing_side_T_le_0: worst −1.8e-7 m at step 74 (limit 0, tol 1e-3)
- `[FAIL]` radial_offset_in_gate: worst 2.167 m at step 41 (limit 1.5, tol 1e-3)
- `[ok]` scenario_keep_out: worst 5.947 m at step 59 (limit 5)
- `[ok]` docks_at_end_not_early: 0 early-docked nodes
- `info` scenario_keep_out_between_nodes: −0.945 (satisfied)

**Why it fails:** the gate is a range condition, and the solver reshapes the approach each time the window moves. I tried three windows:
- Reference (no gated constraint): first node inside 20 m is node 63.
- Window start 61: the chaser entered the gate at node 49, and the check failed at node 52 (2.99 m).
- Window start 47: the chaser entered the gate at node 41, and the check failed (2.17 m).

`--diagnose` found no infeasibility. The full problem solves, and the only failing check is the gate check at node 41. This is the window placement, not a conflict between the constraints. I stopped after two fix rounds rather than sweep windows, as the workflow requires.

**Options (I did not apply any of these):**
- Start the window earlier, around node 30 or lower, and re-run. This may pass but needs a search, which you have not asked for.
- Enforce |R| ≤ 1.5 m on every node. That is stricter than the request, because it also applies beyond 20 m, so I did not do it.
- Write the gate as a non-convex row. The workflow advises against it because it stalls the solve.

**Choices I made (batch defaults):**
- Label `dock_behind_radial_gate_20m`, mode create-new.
- "From behind" means the chaser stays on the trailing side, T ≤ 0, at every node.
- Final state changed from the pass-by default to `[0,0,0,0,0,0]` (docking), since the request says dock.
- Initial state kept at the default `[0,−100,0,0,0,0]`.
- Tolerance 1 mm, chosen before seeing results and not changed.
- Runs tagged `ref-no-gate`, `gated-w61` (fail), and `gated-w47` (fail, marked final). The earlier runs are kept.

I did not open the generated figures, so the plots are unchecked. No git commands were run.
```

`constraint_candidate_template_dock_behind_radial_gate_20m.py`:

```python
"""Scenario SCP file: dock from behind; radial offset limit inside the 20 m gate."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        behind_T_max = float(p.get("behind_T_max_m", 0.0))
        radial_limit = float(p.get("radial_limit_m", 1.5))
        gate_start = int(p.get("gate_window_start_idx", 61))
        return [
            {
                # Approach from behind: the chaser stays on the trailing side (T <= 0) at every node.
                "type": "convex",
                "label": "trailing_side_T_le_0",
                "trigger_condition": "always",
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= behind_T_max],
            },
            {
                # Inside the 20 m gate the radial offset is limited to 1.5 m. The gate is a range condition
                # that is non-convex as a constraint, so the convex slab |R| <= 1.5 is imposed on a fixed window
                # that starts two nodes before the first node inside 20 m of the reference trajectory (node 63);
                # the validator checks the true gate at every node.
                "type": "convex",
                "label": "radial_offset_in_gate",
                "trigger_condition": {"type": "time_window_idx", "start": gate_start,
                                      "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[0]) <= radial_limit],
            },
        ]

```

`validation_dock_behind_radial_gate_20m.py`:

```python
"""Validation: trailing side (T <= 0) at every node; |R| <= 1.5 m at every node inside the 20 m gate."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    tol = float(p.get("tol_m", 1e-3))
    behind_T_max = float(p.get("behind_T_max_m", 0.0))
    gate = float(p.get("gate_range_m", 20.0))
    radial_limit = float(p.get("radial_limit_m", 1.5))
    checks = []
    checks.append(threshold_check("trailing_side_T_le_0", ctx.pos[:, 1], behind_T_max, kind="max",
                                  tol=tol, units="m"))
    rng = np.linalg.norm(ctx.pos, axis=1)
    gated = np.flatnonzero(rng <= gate)
    if gated.size == 0:
        checks.append(make_check("radial_offset_in_gate", True, detail="trajectory never inside the gate"))
    else:
        checks.append(threshold_check("radial_offset_in_gate", np.abs(ctx.pos[:, 0]), radial_limit,
                                      kind="max", tol=tol, active=gated, units="m",
                                      ))
    return checks

```

## Run 3

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `thruster_cooldown_24min_end_10m_behind` solved to optimal and passes validation. It is marked as the final run.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_24min_end_10m_behind/runs/thruster_cooldown_24min_end_10m_behind__params-04cec60b07/readme-fixed/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_24min_end_10m_behind-runs-thruster_co-15bac58ccc/dashboard.html`

Checks, as printed by the runner:
- `burn_cooldown`: worst 2.2e-13 m/s, limit 1e-4 m/s. PASS.
- `end_10m_behind`: end RTN position [-0.0, -10.0, 0.0] m, error 1.3e-6 m, limit 0.1 m. PASS.
- `scenario_keep_out`: worst 21.3 m, limit 5 m. PASS.
- `burn_count`: 7 burns, informational.

The first run (`.../1`, same parameters) also passed. I re-ran after fixing the README and a code comment, so the final run matches the files on disk. Both runs are kept.

**Burn schedule (from the saved trajectory):** nodes 0, 8, 32, 44, 60, 64 and 72, at times 0, 2975, 11902, 16365, 22316, 23803 and 26779 s. The spacing between consecutive burns is at least 1487 s. The burns are small, from 0.12 to 1.18 mm/s, so the control limit is not binding.

**Decisions I made, since no one was available to ask:**
- **"Behind" means along -T.** This matches the default initial state, which is also behind the target along -T.
- **End state.** I set `default_final_state_roe` to `[0, -10, 0, 0, 0, 0]`. The initial state stays at the default.
- **Cooldown is enforced by a sufficient grid.** Burns are allowed only at nodes 0, 4, 8, …, 72, and all other nodes have `a = 0`. Node spacing is 371.9 s, so four nodes is 1488 s, which covers the 24-minute (1440 s) cooldown. This is stricter than the requirement, since it rules out some legal burn timings. The validator checks the requirement itself, not the grid.
- **Burn threshold.** A node counts as a burn if |a| > 0.1 mm/s. This is my choice, and a smaller burn would be ignored.

**Caveats:**
- I did not open the figures and did not check the dashboard visually.
- The grid is one way to satisfy the cooldown, and a different formulation might find a different trajectory.
- I did not commit anything. The scenario lives under `OCP Gen Results/` at the worktree root.
```

`constraint_candidate_template_thruster_cooldown_24min_end_10m_behind.py`:

```python
"""Scenario SCP file: thruster cooldown (24 min after each burn) for this scenario only.

Sufficient condition for the cooldown: burns are allowed only on a grid of nodes whose spacing is
at least the cooldown. Every other node has a[t] = 0. Any two allowed burns are then at least
cooldown apart, so the requirement holds. The validator checks the requirement itself on the
solution, not the grid.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = float(p.get("cooldown_min_s", 1440.0))
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        # smallest node stride whose time spacing is at least the cooldown (dt = 371.9 s -> 4 nodes = 1488 s)
        stride = int(np.ceil(cooldown_s / dt - 1e-9))
        off_grid = [j for j in range(self.n_time) if j % stride != 0]
        return [{
            "type": "convex",
            "label": "burn_cooldown_grid",
            "trigger_condition": {"type": "indices", "indices": off_grid},
            "constraint": lambda t: [self.a[t] == 0],
        }]

```

`validation_thruster_cooldown_24min_end_10m_behind.py`:

```python
"""Validation: the 24-min thruster cooldown and the end point 10 m behind the target.

Cooldown: a burn is a node with |a| > burn_threshold_mps. Two burns closer in time than the
cooldown violate it. For each node, the conflict is the largest min(|a_i|, |a_j|) over the other
nodes j within the cooldown; the check passes when no conflict exceeds the threshold.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown_s = float(p.get("cooldown_min_s", 1440.0))
    thr = float(p.get("burn_threshold_mps", 1e-4))
    end_behind = float(p.get("end_behind_m", 10.0))
    end_tol = float(p.get("end_tol_m", 0.1))

    t = np.asarray(ctx.tvec_sec, dtype=float)
    mag = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    n = int(ctx.n_time)

    conflict = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i != j and abs(t[j] - t[i]) < cooldown_s:
                conflict[i] = max(conflict[i], min(mag[i], mag[j]))

    checks = []
    checks.append(threshold_check("burn_cooldown", conflict, thr, kind="max", tol=1e-9, units="m/s",
                                  active=None))
    n_burns = int(np.sum(mag > thr))
    checks.append(make_check("burn_count", passed=True, value=n_burns, units="burns",
                             detail="nodes with |a| above burn_threshold_mps", informational=True))

    end_pos = np.asarray(ctx.pos, dtype=float)[-1]
    target = np.array([0.0, -end_behind, 0.0])
    err = float(np.linalg.norm(end_pos - target))
    checks.append(make_check("end_10m_behind", passed=bool(err <= end_tol), value=err, limit=end_tol,
                             units="m", detail=f"end RTN position {np.round(end_pos, 3).tolist()} m, "
                                               f"target {target.tolist()} m"))
    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. The final run is `probe-window-39`, solve optimal, validation PASS, and it is marked final.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_gate15m_lat1m/`

**Final run folder:** `runs/dock_behind_gate15m_lat1m__params-e70fec9ced/probe-window-39/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_gate15m_lat1m-runs-dock_behind_gate15m_lat1-dbad8923d6/dashboard.html`

**Checks on the final run (all counted checks passed):**
- `gated_nodes_exist`: 30 nodes within 15 m.
- `gated_nodes_inside_window`: first gated node is step 45, after the window start at 39.
- `gated_abs_R_m`: worst |R| = 1.000 m at step 62, limit 1 m (tol 1 mm).
- `gated_abs_N_m`: worst |N| = 0.016 m at step 60, limit 1 m.
- `approach_from_behind_T_m`: worst T = 1e-7 m at step 73, limit 0 m.
- `scenario_keep_out`: 6.05 m at step 59, limit 5 m.
- `docks_at_end_not_early`: 0 early-docked nodes.
- `scenario_keep_out_between_nodes`: informational only.

**Math (RTN, target at origin, nodes W = [39, n_time−1]):**
- Gate: range(t) ≤ 15 m.
- Convex box inside the window: |R(t)| ≤ 1 m and |N(t)| ≤ 1 m.
- Approach from behind inside the window: T(t) ≤ 0.

**Parameters and defaults:**
- `initial_state_roe` = `[0, -100, 0, 0, 0, 0]` (default, unchanged).
- `default_final_state_roe` = `[0, 0, 0, 0, 0, 0]`, changed from the pass-by default because the requirement is to dock with the target.
- `gate_range_m` = 15, `lateral_limit_m` = 1, `gate_window_start_idx` = 39.

**Window search (how 39 was found):**
- Baseline with the gate off: the first node within 15 m is step 55, and the baseline itself violates the 1 m lateral limit.
- Probe with window start 53: validation FAIL. With the gate active, the chaser closes faster and first enters 15 m at step 41, so the window started too late.
- Final probe with window start 39: PASS. I did this as two probes plus the baseline, not a sweep.

**Assumptions I chose:**
- "Radial and cross-track offsets are limited to 1 m" means each axis separately (a box, |R| ≤ 1 and |N| ≤ 1), not a 1 m radial cylinder.
- "From behind" means the chaser stays on the trailing side (T ≤ 0) across the same window. This is an extra constraint I added beyond the lateral limit.
- The gate is judged on the true range at every node, so a gated node before step 39 would fail the check. None occurred.
- Validation tolerance is 1 mm, chosen before seeing results.

**Run history:** `baseline-no-gate` (FAIL, expected), `probe-window-53` (FAIL, window too late), and `probe-window-39` (PASS, final) are all kept.

No git commands were run and nothing was committed.
```

`constraint_candidate_template_dock_behind_gate15m_lat1m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target from behind; whenever the chaser is within 15 m of the
target, its radial (R) and cross-track (N) offsets are limited to 1 m, i.e. it stays near
the along-track (T) axis.

Gate: range <= gate_range_m at a node. Per the convex-shape rule, the convex box is imposed on
a fixed window [gate_window_start_idx, last node], chosen so that it starts before the first
node inside 15 m (the validator checks the true gate at every node).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        enabled = bool(p.get("gate_enabled", True))
        lat = float(p.get("lateral_limit_m", 1.0))
        i0 = int(p.get("gate_window_start_idx", 0))
        i1 = self.n_time - 1
        window = (
            {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True}
            if enabled else "never"
        )
        return [
            {
                # |R| <= 1 m and |N| <= 1 m (radial and cross-track offsets) inside the gate.
                "type": "convex",
                "label": "lateral_offset_within_gate",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.abs((self.psi[t] @ self.s[t])[0]) <= lat,
                    cp.abs((self.psi[t] @ self.s[t])[2]) <= lat,
                ],
            },
            {
                # Approach from behind: along-track T <= 0 (chaser on the trailing side)
                # over the same window.
                "type": "convex",
                "label": "approach_from_behind",
                "trigger_condition": window,
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
        ]

```

`validation_dock_behind_gate15m_lat1m.py`:

```python
"""Validation: dock from behind; inside 15 m range, |R| <= 1 m and |N| <= 1 m.

Tolerance chosen before seeing results: 1e-3 m (1 mm).
The gate is judged on the true range at every node (not on the solver window).
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_M = 1e-3


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("gate_range_m", 15.0))
    lat = float(p.get("lateral_limit_m", 1.0))
    i0 = int(p.get("gate_window_start_idx", 0))
    i1 = ctx.n_time - 1
    window = np.arange(i0, i1 + 1)

    rng = np.linalg.norm(ctx.pos, axis=1)
    gated = np.where(rng <= gate)[0]
    checks = []

    checks.append(make_check(
        "gated_nodes_exist", passed=len(gated) > 0, value=float(len(gated)), limit=1.0,
        units="nodes", detail="nodes with range <= gate_range_m",
    ))
    checks.append(make_check(
        "gated_nodes_inside_window", passed=bool(len(gated) == 0 or gated.min() >= i0),
        value=float(gated.min()) if len(gated) else None, limit=float(i0), units="node",
        detail="first node within the gate must not precede the constraint window start",
    ))
    if len(gated):
        checks.append(threshold_check(
            "gated_abs_R_m", np.abs(ctx.pos[:, 0]), lat, kind="max", tol=TOL_M,
            active=gated, units="m",
        ))
        checks.append(threshold_check(
            "gated_abs_N_m", np.abs(ctx.pos[:, 2]), lat, kind="max", tol=TOL_M,
            active=gated, units="m",
        ))
    checks.append(threshold_check(
        "approach_from_behind_T_m", ctx.pos[:, 1], 0.0, kind="max", tol=TOL_M,
        active=window, units="m",
    ))
    return checks

```

## Run 5

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `dock_monotone_range_25m` is solved and validates PASS. The final run is `monotone-final`, marked as the one to report.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotone_range_25m/runs/dock_monotone_range_25m__params-4e889a59d6/monotone-final/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_monotone_range_25m-runs-dock_monotone_range_25m__p-92f4c6e1ff/dashboard.html`

**Solve:** optimal, 2 iterations.

**Checks, as printed:**
- `range_monotone_after_25m_gate`: PASS. Worst value −0.025 m (limit 0, tol 1 mm). The true gate is first reached at node 38, and range is non-increasing from there to contact.
- `contact_at_end`: PASS. Final range 5.2e-7 m (limit 1 cm).
- `scenario_keep_out`: PASS. Minimum 5.24 m (limit 5 m).
- `docks_at_end_not_early`: PASS. 0 early-docked nodes.
- `scenario_keep_out_between_nodes`: informational, ≤ 0 (satisfied).

**Decisions I made, since no one was available to ask:**
- **Mode:** create-new. The requirement was read as: once range first drops to 25 m or less, range must not increase until contact (range ≤ 1 cm).
- **Final state:** `default_final_state_roe` changed to zeros, so the chaser docks. Initial state is the default, `[0, −100, 0, 0, 0, 0]`.
- **Constraint form:** the requirement is non-convex, so I used a convex sufficient condition, `‖p_{k+1}‖ ≤ g_kᵀ p_k`, with `g_k` the unit direction of a reference trajectory. Since `g_kᵀ p_k ≤ ‖p_k‖`, meeting it guarantees range does not increase. The solve then uses this constraint, not a relaxation.
- **Reference and window:** an unconstrained docking solve first reached 25 m at node 51 and then rose by up to 0.37 m, so the constraint does real work. The enforced window is nodes 49–73, two nodes before the reference gate.
- **Tolerances:** chosen before the constrained run: 1 mm on the per-step range increase, and contact at 1 cm. I did not change them after seeing results.

**Things to know:**
- The validator judges the true gate on the actual trajectory (node 38 here), not the window start (49). The range figure shades only the enforced window, so its shading starts later than the true gate.
- Two earlier run folders are kept as history: `reference-no-monotone` (constraint disabled) and `monotone-v1` (same parameters, before the final run).
- I did not commit. Git is blocked in this run and no commit was requested. The new files are untracked under `OCP Gen Results/`.
```

`constraint_candidate_template_dock_monotone_range_25m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target; once the chaser is within 25 m, its range to the target
must only decrease until contact.

Convex sufficient form. For consecutive nodes k, k+1 with range r_k = ||p_k|| (p = RTN position),
the requirement r_{k+1} <= r_k is implied by
    ||p_{k+1}|| <= g_k^T p_k,   with g_k = p_k^ref / ||p_k^ref||  (unit reference direction),
because g_k^T p_k <= ||p_k|| by Cauchy-Schwarz. The left side is convex in the solver variables and
the right side is linear, so the constraint is convex and enforced exactly.

The window starts at gate_start_idx (the first node within 25 m of the reference trajectory, a node
or two earlier) and runs to the second-to-last node (every step that has a successor).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


MIN_REF_RANGE_FOR_DIR_M = 0.5  # below this the reference direction is undefined; reuse the last one


def _reference_directions(ref_pos, k_start, last):
    """Unit reference directions g_k for k in [k_start, last], carried forward near contact."""
    dirs = {}
    last_dir = None
    for k in range(0, last + 1):
        r = np.linalg.norm(ref_pos[k])
        if r >= MIN_REF_RANGE_FOR_DIR_M:
            last_dir = ref_pos[k] / r
        if k >= k_start:
            if last_dir is None:
                raise ValueError("reference trajectory never has range >= 0.5 m before the window")
            dirs[k] = last_dir
    return dirs


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        if not bool(p.get("monotone_enabled", True)):
            return []

        k_start = int(p["gate_start_idx"])
        last = self.n_time - 2  # last step that has a successor node
        ref_pos = np.asarray(p["reference_pos_rtn"], dtype=float)  # (n_time, 3)
        dirs = _reference_directions(ref_pos, k_start, last)

        def monotone_range(t):
            g = dirs[t]
            p_t = (self.psi[t] @ self.s[t])[:3]
            p_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
            return [cp.norm(p_next) <= g @ p_t]

        return [
            {
                "type": "convex",
                "label": "range_monotone_after_25m_gate",
                "trigger_condition": {"type": "time_window_idx", "start": k_start, "end": last, "end_inclusive": True},
                "constraint": monotone_range,
            }
        ]

```

`validation_dock_monotone_range_25m.py`:

```python
"""Validation: once the chaser is within the gate range, its range to the target only decreases until contact.

The gate is judged on the actual trajectory: the first node with range <= gate_range_m. From that node
to the last node, every step whose range is above contact_range_m must not be followed by a larger
range (r[k+1] - r[k] <= monotone_tol_m).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("gate_range_m", 25.0))
    contact = float(p.get("contact_range_m", 0.01))
    tol = float(p.get("monotone_tol_m", 1e-3))
    n = ctx.n_time

    rng = np.linalg.norm(ctx.pos, axis=1)
    inside = np.flatnonzero(rng <= gate)
    checks = []
    if inside.size == 0:
        checks.append(make_check("range_monotone_after_25m_gate", False, detail="chaser never came within the gate range"))
        return checks

    k_gate = int(inside[0])
    d_range = np.zeros(n)
    d_range[: n - 1] = rng[1:] - rng[:-1]  # r[k+1] - r[k]; last entry unused
    steps = np.arange(k_gate, n - 1)
    active = steps[rng[steps] > contact]
    checks.append(threshold_check(
        "range_monotone_after_25m_gate", d_range, 0.0, kind="max", tol=tol, active=active, units="m",
        detail=f"steps {k_gate}..{n - 2} with range above {contact:g} m; gate first reached at node {k_gate}",
    ))

    checks.append(make_check(
        "contact_at_end", bool(rng[-1] <= contact), value=float(rng[-1]), limit=contact, units="m",
        detail="final range to target (contact)",
    ))
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 10

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal
