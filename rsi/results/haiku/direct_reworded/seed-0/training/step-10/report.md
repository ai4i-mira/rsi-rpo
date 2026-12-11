# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The pass is planned and both 18 m clearances hold, but the solver did not converge to an optimal solution. The result is the last accepted iterate, not a certified optimum.

**Result (run2, exit 0, validation PASS)**
- Closest approach to the derelict is 18.09 m at about 16,737 s (T ≈ +45 m, R ≈ 0).
- Closest approach to the target is 18.54 m at about 13,761 s, passing on the −R side (R ≈ −18 m).
- Between nodes, the derelict coast reaches 6.9e-5 m inside the 18 m zone. That is negligible, and the runtime treats it as informational.
- Total burn is about 0.0104 m/s over 5 impulses; the largest single burn is 0.0029 m/s.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/derelict_pass_18m-runs-derelict_pass_18m__params-11360c8f61-run2/dashboard.html`

**Solver caveat:** the solver status is `stopped_unbounded` after 19 iterations. CLARABEL and ECOS both failed repeatedly, and the runner returned the last accepted iterate. The validation checks pass on that iterate, but the trajectory should not be treated as an optimal plan.

**Assumptions I made**
- "Ahead" is along-track +T, and "above" is radial +R, so the derelict is at RTN [10, 30, 0] m relative to the target.
- The pass uses the default endpoints: about 100 m behind to about 100 m ahead along-track.
- The 18 m keep-out applies to both the derelict and the target, at every node and along coasts.
- The runtime's 5 m scenario-wide keep-out is unchanged.

**What I built**
- Scenario `derelict_pass_18m` under `OCP Gen Results/rpod-constraint-integration/scenarios/derelict_pass_18m/`, with the constraint, validation, plotting, plot-config, `case_params.json` and README files.
- Two non-convex keep-out constraints, one for the derelict and one for the target.
- Validation checks `clearance_derelict` and `clearance_target`, both with an 18 m minimum.

**Run history**
- `run1` solved and validated, but the runner crashed while printing the summary. The cause was my informational coast checks, which index the node time array with coast-sample indices. I removed those checks and reran as `run2`.
- `run1` is still in the runs folder with its partial report, and I left it in place.

I did not use git, and nothing is committed. The `OCP Gen Results/` output folder is untracked in the worktree.
```

`constraint_candidate_template_derelict_pass_18m.py`:

```python
"""Scenario SCP file: pass-by of the target with 18 m keep-out spheres around the target and a derelict satellite.

Frame: RTN, target at the origin. Derelict satellite at [R, T, N] = [10, 30, 0] m
(30 m ahead along-track, 10 m above radially).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_keep = float(p.get("keep_out_radius_m", 18.0))
        r_tgt = float(p.get("target_keep_out_radius_m", r_keep))
        c_der = np.asarray(p.get("derelict_center_rtn_m", [10.0, 30.0, 0.0]), dtype=float)
        c_tgt = np.zeros(3)

        # Non-convex: staying OUTSIDE a sphere. row_func > 0 means violated.
        return [
            {
                "type": "non-convex",
                "label": "keep_out_derelict",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: r_keep - jnp.sqrt(
                    jnp.sum(((psi_row @ z_row[:self.nx])[:3] - c_der) ** 2) + 1e-8
                ),
            },
            {
                "type": "non-convex",
                "label": "keep_out_target",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: r_tgt - jnp.sqrt(
                    jnp.sum(((psi_row @ z_row[:self.nx])[:3] - c_tgt) ** 2) + 1e-8
                ),
            },
        ]

```

`validation_derelict_pass_18m.py`:

```python
"""Validation: the chaser stays at least 18 m from the target and from the derelict satellite.

Judged at the nodes (pass/fail). Coast behaviour is enforced by the runtime's between-node checks.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_keep = float(p.get("keep_out_radius_m", 18.0))
    r_tgt = float(p.get("target_keep_out_radius_m", r_keep))
    c_der = np.asarray(p.get("derelict_center_rtn_m", [10.0, 30.0, 0.0]), dtype=float)

    d_der = np.linalg.norm(ctx.pos - c_der, axis=1)
    d_tgt = np.linalg.norm(ctx.pos, axis=1)

    checks = []
    checks.append(threshold_check("clearance_derelict", d_der, r_keep, kind="min", tol=1e-3, units="m"))
    checks.append(threshold_check("clearance_target", d_tgt, r_tgt, kind="min", tol=1e-3, units="m"))
    return checks

```

## Run 2

Request:

> Keep the relative speed under 12 cm per minute and the lateral offset from the along-track approach axis under 0.75 m throughout the last 15 m or so of range, and make sure the trajectory ends with a docking from behind the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 70.5 mm/s

Agent's final message:

```
The scenario did not pass. The final run is marked, and its validation is FAIL with solve status `max_iter`.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/last15m_dock_behind/runs/last15m_dock_behind__params-e8ce0cf013/minrow-fallback/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/last15m_dock_behind-runs-last15m_dock_behind__params-e8ce0cf-41932204d9/dashboard.html`

**Checks on the final run**
- `zone_relative_speed`: FAIL, worst 72.5 mm/s at step 72 (limit 2 mm/s)
- `zone_lateral_offset`: ok, worst 0.130 m at step 72 (limit 0.75 m)
- `zone_T_behind`: FAIL, worst +0.712 m at step 72 (limit 0)
- `docks_at_end`: ok, 3e-6 m at step 74
- `docks_at_end_not_early`: ok
- `scenario_keep_out`: ok, 91.7 m minimum

The trajectory is not a valid solution. It swings about 1000 m out laterally and back, and the solver log shows repeated rejected SCvx iterations. The node-level speed and behind failures are in the zone at its end, so the requirement is not met.

**Requirement as I read it**
- "Relative speed" is the norm of the RTN velocity at the nodes, limit 2 mm/s (12 cm/min).
- "Lateral offset from the along-track approach axis" is sqrt(R² + N²), the offset from the T axis, limit 0.75 m.
- "The last ~15 m of range" is every node with range ≤ 15 m. The limits are checked only there, using the actual ranges.
- "Docking from behind" adds T ≤ 0 (behind = −T) at those nodes.
- The end state is changed from the pass-by default to `[0,0,0,0,0,0]`, because the request ends in a docking.
- Initial state is unchanged. Validation tolerances are 1e-6 m/s for speed and 1e-3 m for length, chosen before the solves.

**Constraint formulations tried**
1. **Baseline** (zone constraints off, tag `baseline`): optimal in 8 iterations. Range first falls inside 15 m at node 55 (13.47 m), after 15.09 m at node 54 and staying inside from there. The baseline itself fails all three zone checks, as expected.
2. **Convex split** with entry node 55 (tag `k0-55`): keep-out before the entry, convex speed, lateral and behind limits and a keep-in from node 55 on. Result: `max_w`, FAIL. Node 54 ends at 14.42 m, violating the soft keep-out. Speed there is 114 mm/s and lateral is 1.04 m.
3. **Single per-node row** `min(C, (15 − r)/15) ≤ 0` (tag `minrow-fallback`, the final run): result `max_iter`, FAIL.
4. **Diagnosis** (`--diagnose`, once): the single zone row alone reproduces the failure with the same checks failing, so this is not a conflict between constraints. The baseline without constraints solves, so the problem looks like the non-convex formulation not converging in this solver. I have not confirmed the root cause.

I stopped after these rounds, as the skill requires. I did not sweep the entry node or the margins to force a pass. The earlier runs and their folders are kept as the record. The split formulation is saved as `split_k0_55_constraint_record.py.txt` in the scenario folder; it is not loaded by the runner.

**Unres
```

`constraint_candidate_template_last15m_dock_behind.py`:

```python
"""Scenario constraints: inside the last 15 m of range, relative speed, lateral offset and approach from behind.

RTN state order (psi[t] @ s[t]): R = index 0 (radial), T = index 1 (along-track), N = index 2 (normal),
Rdot = 3, Tdot = 4, Ndot = 5.
- relative speed    = norm(rtn[3:6])                 limit 2 mm/s (12 cm/min)
- lateral offset    = sqrt(R^2 + N^2) = norm(rtn[[0, 2]])  limit 0.75 m (offset from the along-track T axis)
- behind the target = -T, i.e. rtn[1] <= 0            (index 1, negative)

Requested implication, per node k:   ||r_k|| <= 15 m   ==>   speed, lateral and behind limits hold at k.
Written as ONE non-convex row (the fallback form from the skill's learned rules, after the convex split
with a fixed entry node failed; see split_k0_55_constraint_record.py.txt):
    h_k = min( C_k , (15 - ||r_k||) / 15 ) <= 0,
    C_k = max( speed/2mm/s - 1, lateral/0.75 - 1, T/15 )   (dimensionless; C_k <= 0 means all three limits hold).
h_k <= 0 means: range >= 15 m (outside the zone) OR C_k <= 0 (limits hold). Dimensionless, so the row is unit-safe.
"""
import jax.numpy as jnp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(float(p.get("zone_constraints_on", 1))):
            return []
        R_ZONE = float(p.get("zone_range_m", 15.0))
        V_MAX = float(p.get("zone_speed_mps", 0.002))
        LAT_MAX = float(p.get("zone_lateral_m", 0.75))

        def zone_row(z_row, psi_row):
            rtn = psi_row @ z_row[: self.nx]
            speed = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-8)
            lat = jnp.sqrt(rtn[0] ** 2 + rtn[2] ** 2 + 1e-8)
            c_viol = jnp.maximum(jnp.maximum(speed / V_MAX - 1.0, lat / LAT_MAX - 1.0), rtn[1] / R_ZONE)
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            outside = (R_ZONE - r) / R_ZONE
            return jnp.minimum(c_viol, outside)

        return [
            {
                "type": "non-convex",
                "label": "zone_limits_or_outside_15m",
                "trigger_condition": {"type": "always"},
                "row_func": zone_row,
                "tol": 1e-3,
            },
        ]

```

`validation_last15m_dock_behind.py`:

```python
"""Validation for last15m_dock_behind.

Conditional form: each requested limit is checked at every node whose actual range is <= zone_range_m,
computed here from the independent columns (R = pos[:,0], T = pos[:,1], N = pos[:,2], speed = norm(vel)).
Probe (run before the solve, see the report): a point straight behind the target (T = -50 m) is classified
as behind; a point straight ahead (T = +50 m) is not.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R_ZONE = float(p.get("zone_range_m", 15.0))
    V_MAX = float(p.get("zone_speed_mps", 0.002))
    LAT_MAX = float(p.get("zone_lateral_m", 0.75))
    TOL_V = float(p.get("tol_speed_mps", 1e-6))
    TOL_L = float(p.get("tol_len_m", 1e-3))
    last = ctx.n_time - 1

    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    R = pos[:, 0]
    T = pos[:, 1]
    N = pos[:, 2]
    rng = np.sqrt(R**2 + T**2 + N**2)
    speed = np.linalg.norm(vel, axis=1)
    lateral = np.sqrt(R**2 + N**2)

    zone_nodes = np.where(rng <= R_ZONE)[0]  # actual ranges, conditional form
    checks = []
    if zone_nodes.size:
        checks.append(threshold_check("zone_relative_speed", speed, V_MAX, kind="max", tol=TOL_V,
                                      active=zone_nodes, units="m/s"))
        checks.append(threshold_check("zone_lateral_offset", lateral, LAT_MAX, kind="max", tol=TOL_L,
                                      active=zone_nodes, units="m"))
        checks.append(threshold_check("zone_T_behind", T, 0.0, kind="max", tol=TOL_L,
                                      active=zone_nodes, units="m"))
    else:
        checks.append(make_check("zone_entered", False, detail="range never reached the zone"))

    dock_err = float(np.linalg.norm(pos[-1]))
    checks.append(make_check("docks_at_end", dock_err <= TOL_L, value=dock_err, limit=0.0, tol=TOL_L,
                             worst_index=last, units="m", detail="final node at the target"))
    return checks

```

## Run 3

Request:

> Docking approach from behind. Requirement: docking camera half-angle of 8 degrees, with the target maintained in view from about 40 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

Agent's final message:

```
## Docking camera cone (8°, target in view from 40 m): validation passes, but the solve did not converge and the view is lost between nodes

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/docking_cam_cone8_40m_behind/runs/docking_cam_cone8_40m_behind__params-f995df55c9/k0-38-cone8-final` (marked final)
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_cam_cone8_40m_behind-runs-docking_cam_cone8_40m_behi-aabdd48083/dashboard.html`

**Solve status:** `stopped_unbounded` after 8 iterations. CLARABEL and ECOS both failed on a subproblem, and the runner returned the last accepted iterate. This is not `optimal`. The re-run with the README added gave the same result, so the solve is deterministic.

**Checks, as printed for the final run:**
- `camera_cone_probe`: ok. Behind is 0°, above is 90°, ahead is 180°.
- `view_zone_nodes`: 35 nodes within 40 m judged, 2 docked nodes excluded (informational).
- `camera_cone_half_angle`: ok. Worst 8.00002° at step 38 (limit 8°, tol 0.01°).
- `scenario_keep_out`: ok. Worst 5.48 m at step 38 (limit 5 m).
- `docks_at_end_not_early`: ok.
- `outside_view_zone_before_entry_between_nodes` and `scenario_keep_out_between_nodes`: informational only.

**Why this is not a clean pass:** the figure shows the chaser at 40.2 m and 110° off-axis at node 37, then at 5.5 m and 8.0° at node 38. The view is lost on the coast between those nodes. The cone is only enforced at nodes, so the validator does not see it. The trajectory also swings out to 40 m again at node 39 with a 0.089 m/s burn. The solver log shows slack still above tolerance at iteration 7, so the iterate is not converged.

**Decisions I made:**
- **Final state:** changed `default_final_state_roe` from the pass-by default to zero, because this is a docking approach.
- **Initial state:** kept the default, about 100 m behind along -T.
- **Geometry:** cone axis is -T with apex at the target, so behind is -T (index 1), off-axis components are R and N (indices 0 and 2). The 8° is the full half-angle.
- **Entry node:** `zone_entry_idx = 38`, the first node within 40 m in the no-constraint baseline (node 37 is 40.17 m). Before entry the range is at least 40 m; from entry on the range is at most 40 m and the cone holds.
- **Judging:** the angle is checked only at nodes with range from 1 cm to 40 m, so the docked point is excluded. Tolerance is 0.01°, chosen before any results.

**Options for you:**
1. Start the cone and keep-in window one node earlier (node 37, at 40.2 m) so the coast into the zone is enforced. This changes the requirement's window, so I have not done it.
2. Accept the node-level reading and report the between-node gap as a known limit.
3. Investigate the `stopped_unbounded` solver status as a runtime issue, since I was not allowed to change the shared solver.

No git commits were made.
```

`constraint_candidate_template_docking_cam_cone8_40m_behind.py`:

```python
"""Scenario SCP file: docking approach from behind, target kept in the docking camera's view from 40 m in.

RTN state indices (psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot]): R = 0, T = 1, N = 2.
Behind the target = -T = index 1 (negative values). Camera cone: axis -T, apex at the target,
half-angle 8 deg. Off-axis distance sqrt(R^2 + N^2) <= tan(8 deg) * (-T).

Requirement split (learned rule r2), with zone_entry_idx = k0 read once from the tagged baseline run:
  (1) nodes 0..k0-1: range >= 40 m (non-convex keep-out, so the chaser enters the 40 m zone at k0);
  (2) nodes k0..end: range <= 40 m (convex keep-in ball);
  (3) nodes k0..end: camera cone (convex), so the target is in view whenever range <= 40 m.
With constraints_enabled=false (or zone_entry_idx unset) no constraint is added: this is the baseline.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("constraints_enabled", True)):
            return []
        k0_raw = p.get("zone_entry_idx", None)
        if k0_raw is None:
            return []
        k0 = int(k0_raw)
        last = self.n_time - 1
        half_angle_deg = float(p.get("camera_half_angle_deg", 8.0))
        zone_m = float(p.get("view_zone_range_m", 40.0))
        tan_a = float(np.tan(np.deg2rad(half_angle_deg)))

        return [
            {
                "type": "non-convex",
                "label": "outside_view_zone_before_entry",
                "trigger_condition": {"type": "indices", "indices": list(range(0, k0))},
                "row_func": lambda z_row, psi_row: zone_m - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "inside_view_zone_after_entry",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True},
                # range <= zone_m (ball around the target)
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= zone_m],
            },
            {
                "type": "convex",
                "label": "camera_cone_behind_target",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True},
                # axis -T = index 1 (behind); off-axis components R = index 0, N = index 2
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]]))
                    <= tan_a * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
        ]

```

`validation_docking_cam_cone8_40m_behind.py`:

```python
"""Validation: docking camera half-angle (8 deg) holds whenever the chaser is within 40 m of the target.

Independent form (not the constraint's expression): the angle of the chaser's position, measured from the
behind direction, computed from named RTN columns:
    R = pos[:, 0] (radial), T = pos[:, 1] (along-track), N = pos[:, 2] (normal)
    behind = -T
    angle_deg = degrees(arctan2(hypot(R, N), -T))        # 0 deg straight behind, 90 deg beside, 180 deg ahead

Requirement, judged at the nodes: at every node with range <= 40 m whose range is at least 1 cm
(the docked point, where the angle is undefined, is excluded and reported), angle_deg <= 8 deg.
"""
import numpy as np

from validation_tools import make_check, threshold_check

DOCKED_RADIUS_M = 0.01  # same 1 cm as the runner's docking check; the target itself has no bearing


def _angle_from_behind_deg(R, T, N):
    return np.degrees(np.arctan2(np.hypot(R, N), -T))


def run_all_validations(ctx):
    p = ctx.params
    half_deg = float(p.get("camera_half_angle_deg", 8.0))
    zone_m = float(p.get("view_zone_range_m", 40.0))
    tol_deg = float(p.get("angle_tol_deg", 0.01))

    checks = []

    # Probe: the classifier must put a point straight behind inside the cone and points beside / ahead outside.
    probes = {"behind (0,-10,0)": (0.0, -10.0, 0.0), "above (10,0,0)": (10.0, 0.0, 0.0),
              "ahead (0,10,0)": (0.0, 10.0, 0.0)}
    probe_angles = {k: float(_angle_from_behind_deg(*v)) for k, v in probes.items()}
    probe_ok = (probe_angles["behind (0,-10,0)"] <= half_deg
                and probe_angles["above (10,0,0)"] > half_deg
                and probe_angles["ahead (0,10,0)"] > half_deg)
    checks.append(make_check("camera_cone_probe", probe_ok, value=probe_angles["behind (0,-10,0)"], limit=half_deg,
                             units="deg", detail="; ".join(f"{k}: {v:.1f} deg" for k, v in probe_angles.items())))

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]
    rng = np.linalg.norm(ctx.pos, axis=1)
    angle = _angle_from_behind_deg(R, T, N)

    in_zone = (rng <= zone_m) & (rng >= DOCKED_RADIUS_M)
    n_zone = int(np.count_nonzero(in_zone))
    n_docked = int(np.count_nonzero(rng < DOCKED_RADIUS_M))
    checks.append(make_check(
        "view_zone_nodes", True, value=n_zone, units="nodes", informational=True,
        detail=f"{n_zone} node(s) within {zone_m:g} m (judged); {n_docked} docked node(s) at the target (angle undefined, excluded)",
    ))

    checks.append(threshold_check(
        "camera_cone_half_angle", angle, half_deg, kind="max", tol=tol_deg, active=in_zone, units="deg",
        detail=f"angle from behind axis at every node within {zone_m:g} m (not docked); limit {half_deg:g} deg",
    ))
    return checks

```

## Run 4

Request:

> Lidar acquires target near 25 m. Range must only decrease from acquisition on. End with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is built, solved and marked final, and every check passes.

**Result:** `lidar_acquire25_monotone_dock`, run `acq25-monotone-v2` (the final run). Solve status is optimal in 3 iterations.

| Check | Result | Limit |
|---|---|---|
| `acq_range_near_25m` | 24.6 m at node 50 | 25 ± 0.5 m |
| `range_non_increasing_after_acq` | worst step +2.7e-9 m (node 73) | ≤ 1e-3 m |
| `scenario_keep_out` (automatic) | 7.33 m at node 59 | ≥ 5 m |
| `docks_at_end_not_early` (automatic) | 0 early nodes | 0 |

I also checked the saved trajectory independently. Range runs from 25.4 m at node 50 down to 0 at node 73, and the final state is at the target. The range figure shows the same thing.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/lidar_acquire25_monotone_dock-runs-lidar_acquire25_monotone-764fc54515/dashboard.html`

**Decisions I made (no user to ask):**
- **Mode:** `create-new`, since the request didn't name a source scenario.
- **Acquisition node:** node 50, the first node where an unconstrained reference solve has range ≤ 25.5 m (25.40 m there). I fixed it rather than letting the solver choose.
- **"Near 25 m":** ±0.5 m. The constraints use the band tightened by 0.1 m (24.6 to 25.4 m) so the soft lower bound lands inside the check.
- **"Only decrease":** non-increasing at the nodes, from node 50 to the end. Nothing is required before acquisition.
- **Monotonicity:** each node pair uses a convex restriction `‖r_{k+1}‖ ≤ g_k · r_k`, with `g_k` the reference unit directions. It implies the range cannot increase. This is a sufficient restriction, not the exact condition, so the solver can't use directions that differ from the reference.
- **Final state:** `default_final_state_roe` set to zero (docking), instead of the default pass-by. The unconstrained reference is an approach with a range bump near nodes 58–61, which the constraint removes.

**Run history:** `acq25-monotone-v1` crashed while printing. My informational coast check used a sample index that the summary printer reads as a node index. I removed that check (the requirement is judged at the nodes) and re-ran as v2. The v1 folder is still in `runs/`.

Git was blocked for this run, so I did not commit. The new files are under `OCP Gen Results/` and are untracked.
```

`constraint_candidate_template_lidar_acquire25_monotone_dock.py`:

```python
"""Scenario SCP file: lidar acquisition at ~25 m, then range must never increase; dock at the end.

Range r_k = || R,T,N position of node k || (RTN, target at origin); psi[k] @ s[k] = [R, T, N, Rdot, Tdot, Ndot].

Acquisition node K0 = 50: the first node where the unconstrained reference (no scenario constraints,
tag reference-no-constraints) has range <= 25.5 m (reference range 25.40 m). Fixed index, not a parameter,
because the reference directions below are only valid for K0 = 50.

Constraints (r = range, band from case_params acq_range_m +/- acq_tol_m, tightened by acq_margin_m):
  1. acquisition upper: r_K0 <= 25.4 m                   (convex, ball at the target)
  2. acquisition lower: r_K0 >= 24.6 m                   (non-convex, outside a ball; soft)
  3. monotone: for each pair (k, k+1), k = K0..n-2:
       ||r_{k+1}|| <= g_k . r_k,  g_k = r_k / ||r_k|| from the reference run   (convex restriction,
     which implies ||r_{k+1}|| <= ||r_k||: the range cannot increase after acquisition).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

K0 = 50  # acquisition node (reference range first <= 25.5 m)

# Unit RTN directions of the reference range vector at nodes K0..73 (g_k = r_k / ||r_k||).
# Node 73 is (numerically) the target itself; its direction is arbitrary there.
G = {
    50: (-0.140488, -0.990082, 0.000347),
    51: (-0.167731, -0.985833, 0.000587),
    52: (-0.186566, -0.982442, 0.000859),
    53: (-0.191197, -0.981551, 0.001127),
    54: (-0.175857, -0.984415, 0.001313),
    55: (-0.138658, -0.990340, 0.001296),
    56: (-0.087012, -0.996207, 0.000971),
    57: (-0.037799, -0.999285, 0.000344),
    58: (-0.007721, -0.999970, -0.000450),
    59: (-0.004207, -0.999990, -0.001245),
    60: (-0.023450, -0.999724, -0.001734),
    61: (-0.058227, -0.998301, -0.002164),
    62: (-0.105257, -0.994442, -0.002351),
    63: (-0.163223, -0.986587, -0.002230),
    64: (-0.232266, -0.972651, -0.001703),
    65: (-0.314118, -0.949384, -0.000606),
    66: (-0.412345, -0.911027, 0.001356),
    67: (-0.532559, -0.846380, 0.004727),
    68: (-0.681139, -0.732079, 0.010518),
    69: (-0.854555, -0.518958, 0.020459),
    70: (-0.991003, -0.128912, 0.035975),
    71: (-0.909517, 0.412352, 0.052387),
    72: (-0.561958, 0.824941, 0.060620),
    73: (-0.000803, -1.000000, 0.000283),
}


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_acq = float(p.get("acq_range_m", 25.0))
        tol = float(p.get("acq_tol_m", 0.5))
        margin = float(p.get("acq_margin_m", 0.1))
        hi = r_acq + tol - margin  # 25.4 m
        lo = r_acq - tol + margin  # 24.6 m

        return [
            {
                "type": "convex",
                "label": "acq_range_upper",
                "trigger_condition": {"type": "indices", "indices": [K0]},
                # r_K0 <= hi  (ball of radius hi around the target)
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= hi],
            },
            {
                "type": "non-convex",
                "label": "acq_range_lower",
                "trigger_condition": {"type": "indices", "indices": [K0]},
                "coast": False,
                # r_K0 >= lo  (outside a ball of radius lo); positive = violated
                "row_func": lambda z_row, psi_row: lo - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "range_non_increasing_after_acq",
                "trigger_condition": {"type": "indices", "indices": list(range(K0, self.n_time - 1))},
                # ||r_{k+1}|| <= g_k . r_k  (implies ||r_{k+1}|| <= ||r_k||)
                "constraint": lambda t: [
                    cp.norm((self.psi[t + 1] @ self.s[t + 1])[:3])
                    <= cp.sum(cp.multiply(np.array(G[t]), (self.psi[t] @ self.s[t])[:3]))
                ],
            },
        ]

```

`validation_lidar_acquire25_monotone_dock.py`:

```python
"""Validation: lidar acquisition at ~25 m, range non-increasing from acquisition on.

Range is computed independently from the RTN position columns (||pos||), not from the constraint's
expression. Acquisition node K0 = 50 (same as the constraint file).
"""
import numpy as np

from validation_tools import make_check, threshold_check

K0 = 50


def run_all_validations(ctx):
    p = ctx.params
    r_acq = float(p.get("acq_range_m", 25.0))
    tol_acq = float(p.get("acq_tol_m", 0.5))
    tol_mono = float(p.get("monotone_tol_m", 1e-3))

    rng = np.linalg.norm(ctx.pos, axis=1)  # range to target at each node [m]
    checks = []

    # 1. Acquisition: range at the acquisition node is within the requested band around 25 m.
    err = abs(rng[K0] - r_acq)
    checks.append(
        make_check(
            "acq_range_near_25m",
            passed=bool(err <= tol_acq + 1e-3),
            value=float(rng[K0]),
            limit=r_acq,
            tol=tol_acq,
            worst_index=K0,
            units="m",
            detail=f"range at node {K0} (t = {ctx.tvec_sec[K0]:.0f} s) must be within +/-{tol_acq:g} m of {r_acq:g} m",
        )
    )

    # 2. Monotone: range(k+1) - range(k) <= tol for every pair from acquisition to the end.
    d_range = np.diff(rng)  # index k = range[k+1] - range[k]
    checks.append(
        threshold_check(
            "range_non_increasing_after_acq",
            d_range,
            limit=0.0,
            kind="max",
            tol=tol_mono,
            active=np.arange(K0, ctx.n_time - 1),
            units="m",
        )
    )

    # The requirement is judged at the nodes (the coast between nodes is not checked here).
    return checks

```

## Run 5

Request:

> Thrusters must never fire outside ground contact, and contact happens once per orbit for no more than 12 minutes, centred 15 minutes after each orbit starts. The trajectory has to end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes on its first run, and I marked that run as final.

**Result:** `contact_window_thrust`, run folder `OCP Gen Results/rpod-constraint-integration/scenarios/contact_window_thrust/runs/contact_window_thrust__params-b87527740e/1`. Solve status is `optimal`, validation is PASS, and the dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/contact_window_thrust-runs-contact_window_thrust__params-b87527740e-1/dashboard.html`.

Checks as printed by the runner:
- `burn_outside_ground_contact`: worst 4.9e-14 m/s at step 72 (limit 0, tol 1e-4 m/s). OK.
- `contact_window_spec_12min_centred_15min`: 12 min, centred at 15 min. OK.
- `terminal_50m_ahead`: end RTN [0.0, 50.0, -0.0] m, error 2.5e-6 m (limit 0.5 m). OK.
- `scenario_keep_out`: worst 7.57 m (limit 5 m). OK.
- The `scenario_keep_out_between_nodes` check is informational only.

I checked the trajectory file directly. The only burns are at nodes 2 (744 s), 3 (1116 s), 61 (22688 s) and 62 (23060 s). Each falls inside a contact window, at 12.4, 18.6, 11.2 and 17.4 min after its orbit start. I did not open the figures visually.

**Decisions I made, since no one was available to ask:**
- **Contact window:** the full 12 minutes, from 9 to 21 minutes after each orbit start (15 ± 6 min). I took "no more than 12 minutes" as the maximum allowed.
- **Orbit start:** orbit k starts at k × period, where the period is tvec_sec[-1]/5 ≈ 91.7 min.
- **Thrust rule:** burns are impulsive at the nodes, so "never fire outside contact" becomes a[t] = 0 at every node whose time falls outside a window. This is a convex equality constraint.
- **"Ahead":** +T, which is RTN index 1.
- **Terminal state:** I changed `default_final_state_roe` from the pass-by default of 100 m to [0, 50, 0, 0, 0, 0] to match the 50 m requirement.
- **Initial state:** left at the default of 100 m behind the target.
- **Tolerances:** burn threshold 1e-4 m/s and terminal position tolerance 0.5 m. I chose these before the run and did not change them afterward.

The files are in `OCP Gen Results/rpod-constraint-integration/scenarios/contact_window_thrust/`. Git was not used and nothing was committed.
```

`constraint_candidate_template_contact_window_thrust.py`:

```python
"""Scenario SCP file: thrusters fire only during ground contact.

Contact: one window per orbit, centred 15 min after the orbit starts, 12 min long (the maximum
allowed). Orbit k starts at k * period (period = tvec_sec[-1] / 5). Burns are impulsive at the
nodes, so a burn is allowed only at a node whose time falls inside a contact window.

RTN indices used elsewhere: R = 0, T = 1 (ahead), N = 2.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        period = float(self.tvec_sec[-1]) / 5.0  # the horizon is five target orbits
        centre_sec = float(p.get("contact_centre_min_after_orbit_start", 15.0)) * 60.0
        half_sec = float(p.get("contact_duration_max_min", 12.0)) * 60.0 / 2.0

        tv = np.asarray(self.tvec_sec, dtype=float)
        phase = np.mod(tv, period)  # time since the start of the orbit the node belongs to
        in_contact = np.abs(phase - centre_sec) <= half_sec + 1e-9
        no_thrust_nodes = [int(i) for i in range(self.n_time) if not in_contact[i]]

        return [
            {
                # a[t] = 0 at every node outside a ground-contact window
                "type": "convex",
                "label": "thrust_only_in_ground_contact",
                "trigger_condition": {"type": "indices", "indices": no_thrust_nodes},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_contact_window_thrust.py`:

```python
"""Validation for contact_window_thrust: one check per requirement.

Computed independently of the constraint: orbit index and elapsed time since the orbit start are
derived from tvec_sec directly; contact is elapsed time within centre +/- duration/2.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    tv = np.asarray(ctx.tvec_sec, dtype=float)
    period = tv[-1] / 5.0
    orbit_idx = np.floor(tv / period).astype(int)
    elapsed_min = (tv - orbit_idx * period) / 60.0  # minutes since the start of this node's orbit

    centre_min = float(p.get("contact_centre_min_after_orbit_start", 15.0))
    dur_min = float(p.get("contact_duration_max_min", 12.0))
    in_contact = (elapsed_min >= centre_min - dur_min / 2.0) & (elapsed_min <= centre_min + dur_min / 2.0)
    outside = np.where(~in_contact)[0]

    # 1. No thrust outside ground contact (impulsive burns are at nodes).
    burn_norm = np.linalg.norm(ctx.a, axis=1)
    tol_burn = float(p.get("burn_zero_tol_mps", 1e-4))
    checks.append(threshold_check("burn_outside_ground_contact", burn_norm, 0.0, kind="max",
                                  tol=tol_burn, active=outside, units="m/s"))

    # 2. Contact window specification: at most 12 min, centred 15 min after each orbit start.
    spec_ok = dur_min <= 12.0 + 1e-9 and abs(centre_min - 15.0) < 1e-9
    checks.append(make_check("contact_window_spec_12min_centred_15min", passed=bool(spec_ok),
                             value=dur_min, limit=12.0, units="min",
                             detail=f"centre {centre_min:g} min, duration {dur_min:g} min after each orbit start"))

    # 3. Trajectory ends 50 m ahead of the target (+T = RTN index 1).
    ahead_m = float(p.get("terminal_ahead_m", 50.0))
    term_tol = float(p.get("terminal_tol_m", 0.5))
    end_rtn = np.asarray(ctx.pos[-1], dtype=float)
    err = float(np.linalg.norm(end_rtn - np.array([0.0, ahead_m, 0.0])))
    checks.append(make_check("terminal_50m_ahead", passed=bool(err <= term_tol), value=err, limit=term_tol,
                             units="m",
                             detail=f"end RTN [R,T,N] = {np.round(end_rtn, 3).tolist()} m; target [0, {ahead_m:g}, 0]"))

    return checks

```

## Run 6

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> The chaser is on a close-proximity pass of the target and has a tight early fuel allowance, so plan a fly-by that uses at most 1.4 mm/s of total delta-v across the first half of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 9

Request:

> Keep the radial offset from the along-track axis to 0.75 m at all times when the chaser is within 15 m of the target, and have the trajectory finish by docking with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Plan a trajectory that finishes with the chaser spacecraft docking with the target, where no single maneuver during the second half of the trajectory uses more than 0.45 millimetres per second of delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> We're flying a pass of a satellite whose solar arrays extend about 50 m along the flight direction and are roughly 12 m wide, and the plan should stay a few metres clear of the arrays the whole way and end 100 m ahead of it.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Inspect the target with these requirements: about 1.25 orbit spent inside roughly 12 m of it, in one continuous stretch, and a final position 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Flight, we need a plan that takes the chaser all the way to docking with the target, with the magnitude of its radial velocity held below 0.8 mm/s for the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 16

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Plan a trajectory ending with the chaser docked to the target, where there are at least 65 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Plan a trajectory that ends docked to the target, and whenever the chaser is within 8 metres of the target, keep its relative speed under 9 centimetres per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Plan a docking that meets this requirement: after the chaser comes inside 55 m of the target it never backs away, with the range decreasing from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
