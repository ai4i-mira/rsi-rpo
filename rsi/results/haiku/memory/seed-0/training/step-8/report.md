# Report

1 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 3 nodes

Agent's final message:

```
The batch run passed: solve status `optimal`, all counted checks PASS, and the run is marked final. One requirement is only checked, not enforced in the solve, as explained below.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/end100m_ahead_burn_gap_24min/`
**Final run:** `runs/end100m_ahead_burn_gap_24min__params-2d8195e867/1/` (`final_run.json` marks it PASS, solve `optimal`)
**Dashboards:** rebuilt under `OCP Gen Results/rpod-constraint-integration/dashboards/` (master_dashboard.html).

**Checks as printed in report.json**

| Check | Result | Worst value | Limit | Counts |
|---|---|---|---|---|
| `end_100m_ahead` | PASS | 2.5e-7 m at step 74 | 0 ± 0.01 m | yes |
| `maneuver_min_gap` | PASS | 3719 s (nodes 63 and 73) | ≥ 1440 − 1 s | yes |
| `scenario_keep_out` | PASS | 8.59 m at step 36 | ≥ 5 m (runtime, to step 59) | yes |
| `scenario_keep_out_between_nodes` | informational | −3.18 | ≤ 0 | no |

Four maneuvers (above 0.1 mm/s) occur at nodes 63 and 73 and the others, with the closest pair 10 nodes apart. No errors.

**Constraints and math (RTN, +T = ahead)**
1. **End 100 m ahead (convex, in the solve):** at node 74, `||r_RTN − [0, 100, 0]|| ≤ 0.01 m`. The terminal ROE state is also the default `[0, 100, 0, 0, 0, 0]`.
2. **24-minute maneuver spacing (validation only, not enforced in the solve):** for consecutive burns `i < j` (burn = `||a|| > 1e-4 m/s`), `t_j − t_i ≥ 1440 − 1 s`. Node spacing is about 372 s, so this means burns at least 4 nodes apart.

**Decisions and assumptions**
- **Mode:** create-new. The label `end100m_ahead_burn_gap_24min` is my choice; the request gave no label.
- **Initial and final states:** left at the defaults. The 100 m end is the default final state, so I changed nothing.
- **Spacing not enforced:** "at most one of two nearby nodes burns" is a disjunction. A convex constraint can't express it, and a single-row non-convex constraint only sees its own node. Enforcing it needs an integer or binary formulation, which this runtime doesn't have. The PASS here comes from the solver's chosen burns, not a guarantee. If a future solve puts two burns within 4 nodes, the check will fail and the requirement will need a runtime change or a different formulation.
- **Tolerances:** 1 cm on the end point, 1 s on the gap, 0.1 mm/s burn threshold. I chose these once before the run and did not change them.
- **Output:** I didn't loosen anything or make extra runs. I tried to read a run output file under `~/.claude` to get the summary; that was outside the repo, the access was denied, and I used the in-repo `report.json` instead.
```

`constraint_candidate_template_end100m_ahead_burn_gap_24min.py`:

```python
"""Scenario SCP file: end 100 m ahead of the target (RTN +T), with a solver constraint at the final node."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        ahead = float(p.get("end_target_ahead_m", 100.0))
        end_tol = float(p.get("end_tol_m", 0.01))
        target_end = np.array([0.0, ahead, 0.0])
        return [
            {
                "type": "convex",
                "label": "end_100m_ahead",
                "trigger_condition": {"type": "indices", "indices": [self.n_time - 1]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - target_end) <= end_tol
                ],
            },
        ]

```

`validation_end100m_ahead_burn_gap_24min.py`:

```python
"""Validation: (1) end 100 m ahead of the target; (2) any two burns are at least 24 min apart.

The 24-minute spacing is a disjunction over burn pairs (at most one of two nearby nodes burns), which a
convex constraint or a single-row non-convex constraint cannot express in this solver, so it is checked
on the solved burns here only.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # 1) End 100 m ahead of the target: RTN position at the final node.
    ahead = float(p.get("end_target_ahead_m", 100.0))
    end_tol = float(p.get("end_tol_m", 0.01))
    dist_end = np.linalg.norm(ctx.pos - np.array([0.0, ahead, 0.0]), axis=1)
    checks.append(threshold_check("end_100m_ahead", dist_end, 0.0, kind="max", tol=end_tol,
                                  active=[ctx.n_time - 1], units="m",
                                  detail=f"distance of the final RTN position from [0, {ahead:g}, 0] m"))

    # 2) Burn spacing: consecutive maneuvers (nodes with ||a|| above the burn threshold) at least 24 min apart.
    thr = float(p.get("burn_threshold_mps", 1e-4))
    min_gap = float(p.get("min_maneuver_gap_s", 1440.0))
    gap_tol = float(p.get("gap_tol_s", 1.0))
    burn_nodes = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > thr)
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    if burn_nodes.size < 2:
        checks.append(make_check("maneuver_min_gap", True, value=None, limit=min_gap, tol=gap_tol, units="s",
                                 detail=f"{burn_nodes.size} maneuver(s) above {thr:g} m/s; no pair to space"))
    else:
        gaps = np.diff(tvec[burn_nodes])
        k = int(np.argmin(gaps))
        worst_node = int(burn_nodes[k + 1])
        checks.append(make_check(
            "maneuver_min_gap", bool(np.all(gaps >= min_gap - gap_tol)), value=float(gaps[k]), limit=min_gap,
            tol=gap_tol, worst_index=worst_node, units="s",
            detail=f"min gap between consecutive maneuvers (nodes {burn_nodes[k]} and {worst_node}); "
                   f"{burn_nodes.size} maneuvers above {thr:g} m/s"))
    return checks

```

## Run 2

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking-from-behind scenario `dock_from_behind` passes: the solve is optimal and every counted check is within its limit.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-4009d2dc9c/window38`, marked final. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-4009d2dc9c-window38/dashboard.html`.

| Check | Result | Limit |
|---|---|---|
| `gate_lateral_offset` | worst 0.500 m (step 61) | ≤ 0.5 m |
| `gate_rel_speed` | worst 1.28 mm/s (step 71) | ≤ 1.667 mm/s (10 cm/min) |
| `gate_entry_in_window` | first gated node 43 ≥ window start 38 | — |
| `scenario_keep_out` | 5.01 m at step 59 | ≥ 5 m |
| `docks_at_end_not_early` | 0 early-docked nodes | 0 |

**Assumptions and choices:**
- **Interpretation:** "last 10 m or so of range" is the gate `range ≤ 10 m`. The approach axis is along-track T, so lateral offset is `sqrt(R² + N²)`. Relative speed is the RTN velocity magnitude.
- **Mode:** create-new. No source scenario was given.
- **Docking:** I set `default_final_state_roe` to the target (zeros) instead of the default pass-by, because "dock" implies arrival. Initial state is left at the default of 100 m behind.
- **Tolerances:** 1e-3 m for lateral and 1e-6 m/s for speed, chosen before seeing results.
- **Window:** The window method needed three fixed-point steps, and all stayed in the scenario folder:
  - A reference solve without the gate enters 10 m at node 64.
  - Start 56 led to entry at node 51, so the constraint was not active there.
  - Start 46 led to entry at node 43, still outside the window.
  - Start 38 passed.
- **Window extent:** the convex constraints run over nodes 38–74, which is wider than the 10 m gate. That is stricter than the request outside the gate, but the speed cap cannot be applied from far out without making the approach infeasible.

**Not done:** I did not commit anything. The scenario output sits in an untracked `OCP Gen Results/` folder at the repo root. Git was blocked in this run in any case.
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario SCP file: docking from behind, gated to the last 10 m of range.

Both requested constraints are convex (inside a speed ball, inside a cylinder about the
along-track axis), so they are written as CVXPY constraints on a fixed window that starts
before the gate (see README.md for how the window start was chosen).
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if p.get("reference_only"):
            # Reference solve: no gated constraints, used only to locate the first gated node.
            return []

        start = int(p.get("gate_window_start_idx", 0))
        end = self.n_time - 1
        v_max = float(p.get("max_rel_speed_mps", 0.1 / 60.0))
        lat_max = float(p.get("max_lateral_offset_m", 0.5))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "convex",
                "label": "gate_lateral_offset",
                "trigger_condition": window,
                # Lateral offset from the along-track (T) axis through the target: sqrt(R^2 + N^2).
                "constraint": lambda t: [cp.norm(cp.hstack([rtn(t)[0], rtn(t)[2]])) <= lat_max],
            },
            {
                "type": "convex",
                "label": "gate_rel_speed",
                "trigger_condition": window,
                # Relative speed in the target-centred RTN frame: |Rdot, Tdot, Ndot|.
                "constraint": lambda t: [cp.norm(rtn(t)[3:6]) <= v_max],
            },
        ]

```

`validation_dock_from_behind.py`:

```python
"""Validation: the requested limits, judged on the true gate (every node with range <= gate_range_m)."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate_range = float(p.get("gate_range_m", 10.0))
    lat_max = float(p.get("max_lateral_offset_m", 0.5))
    v_max = float(p.get("max_rel_speed_mps", 0.1 / 60.0))
    start = int(p.get("gate_window_start_idx", 0))

    rng = np.linalg.norm(ctx.pos, axis=1)
    gate = rng <= gate_range
    lateral = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])
    speed = np.linalg.norm(ctx.vel, axis=1)

    checks = [
        threshold_check("gate_lateral_offset", lateral, lat_max, kind="max", tol=1e-3, active=gate, units="m"),
        threshold_check("gate_rel_speed", speed, v_max, kind="max", tol=1e-6, active=gate, units="m/s"),
    ]

    gated = np.flatnonzero(gate)
    first = int(gated[0]) if gated.size else None
    ok = first is not None and first >= start
    checks.append(make_check(
        "gate_entry_in_window", ok, value=first, limit=start, units="node", worst_index=first,
        detail=f"first node with range <= {gate_range:g} m must be inside the convex window (starts at node {start})"))
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```
The scenario `dock_cone20_behind_target` passes, and run 2 is marked final.

**Requirement:** the chaser approaches and docks with the target while staying inside a 20° cone behind the target (the -T side) for the whole trajectory.

**Constraint (convex, all 75 nodes, apex at the target, axis -T, half-angle 20°):**

`sqrt(R² + N²) ≤ tan(20°) · (−T)` at every node. The inequality also forces −T ≥ 0, so the chaser stays on the behind side.

**Parameters and defaults:**
- `initial_state_roe` = `[0, -100, 0, 0, 0, 0]`, the default. Not changed.
- `default_final_state_roe` = `[0, 0, 0, 0, 0, 0]`, changed from the pass-by default because the requirement is to dock with the target.
- `cone_half_angle_deg` = 20, parameterized.
- `cone_tol_m` = 0.001 m, chosen before seeing results.
- `cone_extent_m` = 120, drawing only.
- The window is fixed to the whole trajectory (nodes 0 to 74) and is not parameterized.
- The scenario-wide keep-out (5 m until 80%) is unchanged.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone20_behind_target/runs/dock_cone20_behind_target__params-f26abec8f2/2`
- Solve status: `max_w` after 29 iterations. This is a warning, not a failure, and the checks decide.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_cone20_behind_target-runs-dock_cone20_behind_target-0c4e63a3d0/dashboard.html`

**Checks, as printed:**
- `inside_cone_behind_20deg_nodes`: **ok**. Worst −6.5e-07 m at step 73, limit 0, tol 1 mm.
- `inside_cone_behind_20deg_between_nodes`: info. Worst 0.0115 m at step 72, not enforced between nodes.
- `scenario_keep_out_between_nodes`: ok (informational).
- `scenario_keep_out`: ok. Worst 5.01 m at step 59, limit 5 m.
- `docks_at_end_not_early`: ok. No node before the final approach is at the target.

**Trajectory check:** the chaser closes from 100 m to about 0 along −T. The angle off −T rises to the 20° limit from about step 54 and stays there through step 72, so the cone is binding during the approach. It is not satisfied trivially. The chaser reaches the target at step 73.

**Things to know:**
- Between nodes, the cone can be exceeded by about 1.2 cm at step 72. The requirement is judged at the nodes, so I left it as informational.
- Run 1 crashed in the summary printer, after the node checks had passed. The cause was my between-nodes check: its `worst_index` was a coast-sample index (50 per interval), and the printer looks it up as a node index. I mapped it to the node index in `validation_dock_cone20_behind_target.py` and re-ran. Run 1 is kept as history (`runs/.../1`). The printer bug itself is in `run_scenario.py`, and I did not edit the shared runtime.
- The `OCP Gen Results/` folder did not exist in this worktree, so I created it. Its scenario files are in the scenario folder listed above.
```

`constraint_candidate_template_dock_cone20_behind_target.py`:

```python
"""Scenario SCP file: approach cone behind the target, for the whole trajectory."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle = np.deg2rad(float(p.get("cone_half_angle_deg", 20.0)))
        tan_half = float(np.tan(half_angle))

        # Cone with apex at the target, opening toward -T (behind the target).
        # Lateral offset (R, N) <= tan(half_angle) * distance behind the target (-T).
        # The inequality also forces -T >= 0, i.e. the chaser stays on the -T side.
        return [
            {
                "type": "convex",
                "label": "approach_cone_behind_20deg",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": 0,
                    "end": self.n_time - 1,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]]))
                    <= tan_half * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
        ]

```

`validation_dock_cone20_behind_target.py`:

```python
"""Validation: the chaser stays inside the 20 deg cone behind the target at every node.

Metric (m): lateral offset sqrt(R^2 + N^2) minus tan(half_angle) * (-T). Feasible when <= 0.
Checked at the nodes (the convex constraint's own quantity); the coast between nodes is
reported as an informational check.
"""
import numpy as np

from validation_tools import threshold_check


def _cone_metric(rtn, tan_half):
    lateral = np.linalg.norm(rtn[:, [0, 2]], axis=1)
    axial_behind = -rtn[:, 1]
    return lateral - tan_half * axial_behind


def run_all_validations(ctx):
    p = ctx.params
    half_deg = float(p.get("cone_half_angle_deg", 20.0))
    tan_half = float(np.tan(np.deg2rad(half_deg)))
    tol = float(p.get("cone_tol_m", 1e-3))

    checks = []

    node_metric = _cone_metric(np.asarray(ctx.rtn, dtype=float), tan_half)
    checks.append(threshold_check(
        "inside_cone_behind_20deg_nodes", node_metric, 0.0, kind="max", tol=tol, units="m",
        detail=f"lateral(R,N) - tan({half_deg:g} deg) * (-T) <= 0 at every node, all {ctx.n_time} nodes"))

    coast_metric = _cone_metric(np.asarray(ctx.coast_pos, dtype=float), tan_half)
    between = threshold_check(
        "inside_cone_behind_20deg_between_nodes", coast_metric, 0.0, kind="max", tol=tol, units="m",
        informational=True,
        detail="same cone sampled along the coast between nodes (not enforced there)")
    # The coast has 50 samples per interval (sample 50*k is node k); report the worst node index
    # so the summary's step lookup stays within the node range.
    if between.get("worst_index") is not None:
        between["worst_index"] = min(int(between["worst_index"]) // 50, ctx.n_time - 1)
    checks.append(between)

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The midpoint waypoint scenario solves and passes validation. It is marked as the final run.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_waypoint_pass/`
**Final run:** `runs/midpoint_waypoint_pass__params-c66844600b/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_waypoint_pass-runs-midpoint_waypoint_pass__par-dfa94a4ded/dashboard.html`

**Result:** solve `optimal` (13 iterations), validation **PASS**, runner exit code 0.

| Check | Result | Status |
|---|---|---|
| `midpoint_waypoint_within_1m` | worst 1 m at step 37 (limit 1 m, tol 0.01 m) | ok |
| `scenario_keep_out` | worst 5.02 m at step 45 (limit 5 m) | ok |
| `scenario_keep_out_between_nodes` | −3.1e-5 (informational) | ok |

The `docks_at_end_not_early` check did not run because the final state is a pass-by, not a docking.

**Constraint math (RTN, convex, enforced exactly):**
`‖r[k] − c‖₂ ≤ 1 m`, with `r = (psi[k] @ s[k])[:3]`, `c = (R, T, N) = (−10, −20, 0) m`, and `k = 37`.

**Assumptions and choices:**
- **Frame:** "below" means −R (toward Earth) and "behind" means −T. The waypoint is about 22.4 m from the target.
- **Midpoint node:** `k = round(0.5 × 74) = 37`, the exact midpoint of nodes 0–74 (75 nodes total).
- **Within 1 m:** judged at the midpoint node only. Between nodes the path is not constrained, so the 1 m requirement is a node check.
- **Tolerance:** 0.01 m, chosen before the run.
- **Start and end states:** left at the defaults. The start is `[0, −100, 0, 0, 0, 0]`, and the end is the default pass-by `[0, 100, 0, 0, 0, 0]`, which gives the "then passes by the target" part. I did not change either state.
- **Scenario-wide keep-out:** not used to implement the waypoint, and not changed.

**Files written** (all in the scenario folder): `case_params.json` (waypoint geometry, radius, node fraction, tolerance), the SCP constraint file, the validation, plotting and plot-config modules, and `README.md`.

I did not run `--diagnose` because the first run passed. I did not inspect the figures.
```

`constraint_candidate_template_midpoint_waypoint_pass.py`:

```python
"""Scenario SCP file: midpoint waypoint constraint for the midpoint_waypoint_pass scenario.

The chaser must be within `waypoint_radius_m` of the point (R, T, N) = (-10, -20, 0) m at the
trajectory midpoint node. Staying inside a ball is convex, so it is enforced exactly.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = np.array([float(p["waypoint_R_m"]), float(p["waypoint_T_m"]), float(p["waypoint_N_m"])])
        radius = float(p["waypoint_radius_m"])
        mid_node = int(round(float(p["waypoint_node_frac"]) * (self.n_time - 1)))
        return [
            {
                "type": "convex",
                "label": "midpoint_waypoint_within_1m",
                "trigger_condition": {"type": "indices", "indices": [mid_node]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center) <= radius],
            },
        ]

```

`validation_midpoint_waypoint_pass.py`:

```python
"""Validation for the midpoint_waypoint_pass scenario: distance to the waypoint at the midpoint node."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    center = np.array([float(p["waypoint_R_m"]), float(p["waypoint_T_m"]), float(p["waypoint_N_m"])])
    radius = float(p["waypoint_radius_m"])
    tol = float(p["waypoint_tol_m"])
    mid_node = int(round(float(p["waypoint_node_frac"]) * (ctx.n_time - 1)))

    dist = np.linalg.norm(ctx.pos - center, axis=1)
    checks = [
        threshold_check("midpoint_waypoint_within_1m", dist, radius, kind="max", tol=tol,
                        active=np.array([mid_node]), units="m"),
    ]
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 14

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal
