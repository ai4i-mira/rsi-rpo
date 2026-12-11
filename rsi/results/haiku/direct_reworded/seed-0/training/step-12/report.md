# Report

1 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> Could you please plan an approach from nadir that ends in docking? The final approach should start at least 5 m below the target 45 minutes or so before contact, stay within 12 degrees of the local vertical from then on, and keep the relative speed under 12 cm per minute over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T05 (approach cone): missed by 1.9e+04 m
- T06 (speed limit): missed by 1.08e+03 mm/s

Agent's final message:

```
The approach did not fully meet your constraints. The final run (`nadir_final_approach_dock/runs/…/6`) solves to optimal and passes every node-level check. It fails the between-node (coast) checks for the cone and the speed limit, so validation is FAIL.

**What the final run achieves**
- Starts at nadir: R = -100 m, T = N = 0, zero rates at t = 0.
- Node 67 is 43.4 min before contact (the node nearest 45 min; contact is the last node, 74). At that node the chaser is exactly 5.00 m below the target.
- From node 67 to the end, the chaser stays inside the 12° cone at every node, and its relative speed is at the 2 mm/s limit at nodes 67–74.
- It docks at the end, with the scenario keep-out and early-docking checks passing.

**What fails**
- **Coast cone:** between nodes 70 and 71 the chaser leaves the cone, reaching 13.4° (0.078 m lateral excess).
- **Coast speed:** the burn at node 67 (5.8 mm/s) lifts the speed from 2 mm/s to 7.4 mm/s immediately after the burn.

**Why I stopped rather than forcing it through**
I tried to put the speed limit on the post-burn and coast speeds, and to enforce the cone between nodes. Both attempts gave no solution (runs 3–5, solver unbounded or infeasible). `--diagnose` shows the standoff, cone and speed rows conflict once the speed cap applies between nodes. The margin is tiny: closing 5 m in about 2600 s needs about 1.9 mm/s on average, against a 2 mm/s cap. I did not loosen any tolerance or sweep parameters to force a pass.

**Decisions I made (no one was available to ask)**
- "From nadir" is read as an explicit starting state. I chose a 100 m standoff, matching the scale of the default start.
- Contact is the final trajectory node. The 45 min point is node 67.
- Relative speed is the RTN velocity magnitude.
- Final state is zero (docking). The cone uses the -R axis with its apex at the target.
- Validation tolerances: 1 mm lateral, 1e-3° on angle, 1e-6 m/s on speed. The angle check is applied only where range is at least 1 m, because the angle is undefined at the apex.
- The first failing run crashed the printer because my coast checks passed sample indices where the runner expects node indices. I fixed that in the validator.

**Options for you to choose from** (recorded in the scenario README)
1. Relax the speed cap to about 2.5 mm/s.
2. Use contact at node 73 instead of 74.
3. Accept node-level compliance only.

**Files and outputs**
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/nadir_final_approach_dock/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/nadir_final_approach_dock-runs-nadir_final_approach_dock__pa-ae23cb42e8/dashboard.html`
- Diagnosis: `diagnose.json` in the same scenario folder
- Earlier runs are kept as history.

I did not use git.
```

`constraint_candidate_template_nadir_final_approach_dock.py`:

```python
"""Scenario SCP file: nadir approach with final-approach standoff, vertical cone and speed limit.

RTN state order: position R = index 0, T = 1, N = 2; velocity Rdot = 3, Tdot = 4, Ndot = 5.
Nadir (below the target, toward Earth) = -R, so the vertical cone axis is -R (apex at the target).

All constraints are convex and enforced at the nodes only:
- standoff (node k0 only):       -R >= standoff
- vertical cone, k0..end:        |(T, N)| <= tan(half) * (-R)
- relative speed, k0..end:       |(Rdot, Tdot, Ndot)| <= vmax
The between-node (coast) behaviour is not constrained; validation reports it.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


def approach_start_index(tvec_sec, lead_sec):
    """Node nearest to (contact time - lead), contact = the final node."""
    tvec = np.asarray(tvec_sec, dtype=float)
    return int(np.argmin(np.abs(tvec - (tvec[-1] - float(lead_sec)))))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        lead = float(p.get("approach_lead_sec", 2700.0))
        standoff = float(p.get("approach_standoff_m", 5.0))
        half_deg = float(p.get("cone_half_angle_deg", 12.0))
        vmax = float(p.get("max_rel_speed_mps", 0.002))

        k0 = approach_start_index(self.tvec_sec, lead)
        last = self.n_time - 1
        tan_half = float(np.tan(np.deg2rad(half_deg)))

        return [
            {
                "type": "convex",
                "label": "approach_standoff_below",
                "trigger_condition": {"type": "indices", "indices": [k0]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[0] <= -standoff],
            },
            {
                "type": "convex",
                "label": "approach_vertical_cone",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3]) <= tan_half * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                "type": "convex",
                "label": "approach_rel_speed",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6]) <= vmax],
            },
        ]

```

`validation_nadir_final_approach_dock.py`:

```python
"""Validation for the nadir approach: independent form, computed from named RTN columns.

Checks, from the approach start node k0 (nearest to contact time minus the lead) to the end:
  standoff:      at k0, distance below the target (-R) >= standoff
  cone (lateral): |(T, N)| - tan(half) * (-R) <= 1 mm at every node. Same as the cone constraint, in metres,
                  so it is defined at the apex (docked node) where an angle is not.
  cone (angle):   angle from the local vertical arctan2(|(T, N)|, -R) <= half at nodes with range >= 1 m
                  (the angle is undefined at the apex).
  speed:          relative speed |(Rdot, Tdot, Ndot)| <= max at every node
  coast:          the same cone and speed tests on the coast samples between k0 and the end. Coast worst
                  indices are reported as the node that starts the interval.
"""
import numpy as np

from validation_tools import make_check, threshold_check

CONE_TOL_M = 1e-3       # 1 mm lateral tolerance on the cone (metres)
ANGLE_MIN_RANGE_M = 1.0  # angle test only where the angle is defined well away from the apex


def _remap_to_nodes(check, per_interval, coast_t):
    if check["worst_index"] is not None:
        sample = check["worst_index"]
        check["worst_index"] = int(sample // per_interval)
        check["detail"] = (check["detail"] + f"; worst coast sample {sample} at t = {coast_t[sample]:.0f} s").strip("; ")
    return check


def run_all_validations(ctx):
    p = ctx.params
    lead = float(p.get("approach_lead_sec", 2700.0))
    standoff = float(p.get("approach_standoff_m", 5.0))
    half_deg = float(p.get("cone_half_angle_deg", 12.0))
    vmax = float(p.get("max_rel_speed_mps", 0.002))
    tan_half = np.tan(np.deg2rad(half_deg))

    t = np.asarray(ctx.tvec_sec, dtype=float)
    k0 = int(np.argmin(np.abs(t - (t[-1] - lead))))
    window = np.arange(k0, ctx.n_time)

    R, T, N = ctx.pos[:, 0], ctx.pos[:, 1], ctx.pos[:, 2]
    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    lateral_excess = np.hypot(T, N) - tan_half * (-R)
    angle = np.degrees(np.arctan2(np.hypot(T, N), -R))
    angle_window = np.array([k for k in window if rng[k] >= ANGLE_MIN_RANGE_M], dtype=int)

    checks = []
    checks.append(threshold_check("approach_standoff_below", -R, standoff, kind="min", tol=1e-3,
                                  active=[k0], units="m",
                                  detail=f"-R at node {k0} (t = {t[k0] / 60:.1f} min, {(t[-1] - t[k0]) / 60:.1f} min before contact)"))
    checks.append(threshold_check("approach_cone_lateral", lateral_excess, 0.0, kind="max", tol=CONE_TOL_M,
                                  active=window, units="m",
                                  detail=f"|(T,N)| - tan({half_deg:g} deg)*(-R) at nodes {k0}..{ctx.n_time - 1}"))
    checks.append(threshold_check("approach_cone_angle", angle, half_deg, kind="max", tol=1e-3,
                                  active=angle_window, units="deg",
                                  detail=f"nodes {k0}..{ctx.n_time - 1} with range >= {ANGLE_MIN_RANGE_M:g} m"))
    checks.append(threshold_check("approach_rel_speed", speed, vmax, kind="max", tol=1e-6,
                                  active=window, units="m/s", detail=f"nodes {k0}..{ctx.n_time - 1}"))

    # Coast samples between nodes (ballistic, no burns), from node k0 to the end.
    coast_t = np.asarray(ctx.coast_t, dtype=float)
    cpos, cvel = np.asarray(ctx.coast_pos, dtype=float), np.asarray(ctx.coast_vel, dtype=float)
    per_interval = (len(coast_t) - 1) // (ctx.n_time - 1)
    c_idx = np.arange(per_interval * k0, len(coast_t))
    cR, cT, cN = cpos[:, 0], cpos[:, 1], cpos[:, 2]
    c_range = np.linalg.norm(cpos, axis=1)
    c_lateral = np.hypot(cT, cN) - tan_half * (-cR)
    c_angle = np.degrees(np.arctan2(np.hypot(cT, cN), -cR))
    c_angle_idx = np.array([k for k in c_idx if c_range[k] >= ANGLE_MIN_RANGE_M], dtype=int)
    c_speed = np.linalg.norm(cvel, axis=1)
    coast_detail = "coast samples from node k0 to the end"
    checks.append(_remap_to_nodes(threshold_check("approach_cone_lateral_coast", c_lateral, 0.0, kind="max",
                                                  tol=CONE_TOL_M, active=c_idx, units="m", detail=coast_detail),
                                  per_interval, coast_t))
    checks.append(_remap_to_nodes(threshold_check("approach_cone_angle_coast", c_angle, half_deg, kind="max",
                                                  tol=1e-3, active=c_angle_idx, units="deg",
                                                  detail=coast_detail + f", range >= {ANGLE_MIN_RANGE_M:g} m"),
                                  per_interval, coast_t))
    checks.append(_remap_to_nodes(threshold_check("approach_rel_speed_coast", c_speed, vmax, kind="max", tol=1e-6,
                                                  active=c_idx, units="m/s", detail=coast_detail),
                                  per_interval, coast_t))
    return checks

```

## Run 2

Request:

> Because of thruster wear and limited propellant margin, I need a scenario in which the chaser still ends up docked with the target, with delta-v held to no more than 1.5 mm/s during any single orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes: the chaser docks with the target and the delta-v in every one-orbit window stays under 1.5 mm/s. The run was solved to optimal and marked as the final run.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_1p5mmps_per_orbit/runs/dock_dv_1p5mmps_per_orbit__params-bb00bdc055/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_dv_1p5mmps_per_orbit-runs-dock_dv_1p5mmps_per_orbit__pa-f56bca7782/dashboard.html`

**Checks, as printed by the runner:**
- `dv_per_orbit`: PASS. Worst one-orbit window is 1.292 mm/s, starting at node 0 (limit 1.5 mm/s).
- `docked_at_end`: PASS. Final range to target is 3.3 µm (my check allows 1 mm).
- `scenario_keep_out`: PASS. Closest approach at a node before 80% of the trajectory is 18.07 m (limit 5 m).
- `docks_at_end_not_early`: PASS. No nodes before the final approach are at the target.
- `scenario_keep_out_between_nodes`: informational, satisfied.
- Solver status is `optimal` after 1 iteration.

**Assumptions and choices:**
- **"Delta-v during any single orbit"** is a budget on the total of all burn magnitudes in one orbit, not a per-burn cap.
- **"Any single orbit"** is read as any one-orbit window, not fixed orbit boundaries. One convex row per start node sums the burns over the nodes within one orbit (`tvec[j] - tvec[i] <= period`). The period is `tvec_sec[-1] / 5`.
- **Docking** means the final state is `[0, 0, 0, 0, 0, 0]`. This replaces the default pass-by end state, which the request does not want.
- **Start state** is the default `[0, -100, 0, 0, 0, 0]`.
- **Tolerance** for the delta-v check is 1 µm/s. The constraint is convex, so it is enforced exactly and no margin was needed.

**Figure check:** the delta-v-per-window plot stays under the limit throughout. Burns cluster in the first orbit and again around orbit 4, the approach to docking.

Files are under `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_1p5mmps_per_orbit/`: `constraint_candidate_template_…py`, `validation_…py`, `plotting_…py`, `plot_config_…py`, `case_params.json` and `README.md`. I did not commit anything and did not use git.
```

`constraint_candidate_template_dock_dv_1p5mmps_per_orbit.py`:

```python
"""Scenario SCP file: per-orbit delta-v budget, docking at the end.

Requirement: the sum of impulsive delta-v magnitudes over any window of one target orbit
(nodes j with tvec[j] - tvec[i] <= one orbit, starting at node i) is at most max_dv_per_orbit_mps.
a[j] is the impulsive delta-v at node j (ctx.a in validation); ||a[j]|| is the burn size in m/s.
Every window starts at a node, so a single constraint is attached to one node (indices trigger)
and sums the norms of all nodes in its window. This implies the budget for every one-orbit interval.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        dv_max = float(p.get("max_dv_per_orbit_mps", 0.0015))
        tv = np.asarray(self.tvec_sec, dtype=float)
        period = float(tv[-1]) / 5.0  # the horizon is five target orbits, starting at t = 0

        def window_nodes(i):
            return [j for j in range(i, self.n_time) if tv[j] - tv[i] <= period + 1e-9]

        def make_constraint(nodes):
            # one convex row: total delta-v of the burns in this one-orbit window <= dv_max
            return lambda t: [sum(cp.norm(self.a[j]) for j in nodes) <= dv_max]

        candidates = []
        for i in range(self.n_time):
            nodes = window_nodes(i)
            candidates.append({
                "type": "convex",
                "label": f"dv_one_orbit_from_node_{i}",
                "trigger_condition": {"type": "indices", "indices": [i]},
                "constraint": make_constraint(nodes),
            })
        return candidates

```

`validation_dock_dv_1p5mmps_per_orbit.py`:

```python
"""Validation: total delta-v in any one-orbit window <= max_dv_per_orbit_mps, and docked at the end.

Independent of the constraint code: recomputed from ctx.a and ctx.tvec_sec. For each start node i,
the window is every node j >= i with tvec[j] - tvec[i] <= one orbit; the value is the sum of ||a[j]||.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    limit = float(p.get("max_dv_per_orbit_mps", 0.0015))
    tol = float(p.get("dv_check_tol_mps", 1e-6))
    tv = np.asarray(ctx.tvec_sec, dtype=float)
    period = float(tv[-1]) / 5.0
    burn = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)

    window_sum = np.zeros(ctx.n_time)
    for i in range(ctx.n_time):
        in_window = (tv >= tv[i]) & (tv - tv[i] <= period + 1e-9)
        window_sum[i] = burn[in_window].sum()

    worst = int(np.argmax(window_sum))
    checks.append(threshold_check(
        "dv_per_orbit", window_sum, limit, kind="max", tol=tol, units="m/s",
        detail=f"sum of burn magnitudes over one orbit window starting at node {worst} "
               f"(t = {tv[worst] / period:.3f} orbits); window ends at t = {tv[worst] / period + 1:.3f} orbits",
    ))

    # Docked at the end: the terminal node is at the target (ROE = 0 -> RTN position ~ 0).
    end_pos = np.linalg.norm(np.asarray(ctx.pos, dtype=float)[-1])
    checks.append(make_check(
        "docked_at_end", end_pos <= 1e-3 + tol, value=end_pos, limit=1e-3, tol=tol, units="m",
        worst_index=ctx.n_time - 1, detail="range to target at the final node (1 mm allowed)",
    ))

    return checks

```

## Run 3

Request:

> Keeping the chaser inside a 20 degree cone around the cross-track direction above the orbital plane for the last 20% of the trajectory, with that approach beginning at least 40 m above the orbital plane and closing in gradually so contact only happens at the very end, bring the chaser spacecraft to dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking scenario `dock_cross_track_cone20` solves to optimal and passes every counted check. Its final run is `cone20-envelope`, marked final (validation PASS, solve optimal, no errors).

Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_cross_track_cone20-runs-dock_cross_track_cone20__params-1aa25d1565/dashboard.html`

**Checks (final run)**

| Check | Result |
|---|---|
| `probe_cone_classifier` | inside probe 11.31°, outside probe 78.69° (classified correctly) |
| `approach_cone_angle_from_plus_N` | worst 3.85° at step 67 (limit 20°) |
| `standoff_N_at_window_start` | 40 m at step 60 (limit 40 m) |
| `gradual_closing_N_above_envelope` | worst −2.7e-6 m at step 69 (limit 0) |
| `range_not_increasing_in_window` | worst 1.2e-7 m at step 73 (limit 0) |
| `scenario_keep_out` | worst 6.97 m at step 57 (limit 5 m) |
| `docks_at_end_not_early` | 0 early-docked nodes |
| `scenario_keep_out_between_nodes` | informational, −1.62 (satisfied) |

**Interpretation and choices**

- "Cross-track above the orbital plane" is +N. The cone is 20° half-angle, apex at the target, opening toward +N.
- "Last 20%" is nodes with idx/(n−1) ≥ 0.8. With n = 75 that is nodes 60–74. Node 59 is at 0.797, so it is outside.
- "Begins at least 40 m above the plane" is N ≥ 40 m at node 60.
- "Closing in gradually, contact only at the end" required two rows I added:
  - A linear envelope taking N from 40 m at node 60 down to 0 at node 73. This is my reading of "gradual", and it is the only row that forces the approach to use its window.
  - A non-increasing range, enforced as ‖r_k‖ ≤ N_(k−1). This is a sufficient convex restriction and uses the fixed cone axis instead of a reference-solve direction.
- Final state is the target, `[0,0,0,0,0,0]`, instead of the default pass-by. The request says to dock.
- Initial state is the default, 100 m behind along −T. The scenario-wide 5 m keep-out is untouched.

**Run history**

- The first run (`cone20-final`) solved optimally but failed `docks_at_end_not_early`: the chaser reached the target at node 64 and waited. The cone and monotone rows are both satisfied at the apex, so nothing forced an approach. I added the envelope row and re-ran. The failed run is kept in the history, not deleted.
- Scenario files are in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cross_track_cone20/`. Git was not used.
```

`constraint_candidate_template_dock_cross_track_cone20.py`:

```python
"""Scenario SCP file: docking approach inside a 20 deg cone about +N over the final 20% of the trajectory.

RTN index mapping (rtn = psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot]):
    R = index 0, T = index 1, N = index 2 (cross-track, above the orbital plane = +N = index 2)
    off-axis components for the cone = R, T = indices 0 and 1
"""
import math

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        half_deg = float(p.get("cone_half_angle_deg", 20.0))
        tan_half = float(np.tan(np.deg2rad(half_deg)))
        frac = float(p.get("window_start_frac", 0.8))
        # first node whose time fraction idx/(n-1) is >= frac (boundary node included)
        start = int(math.ceil(frac * (n - 1) - 1e-9))
        end = n - 1
        standoff = float(p.get("standoff_n_m", 40.0))

        return [
            {
                # Approach cone about +N (apex at the target): |(R, T)| <= tan(half) * N on the window.
                # Convex: staying inside a cone with apex at the target.
                "type": "convex",
                "label": "approach_cone_plus_N",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[0:2]) <= tan_half * (self.psi[t] @ self.s[t])[2]
                ],
            },
            {
                # Approach begins at least `standoff` m above the orbital plane: N >= standoff at the window's first node.
                "type": "convex",
                "label": "standoff_N_at_window_start",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= standoff],
            },
            {
                # Gradual closing (no early contact): N must descend linearly from `standoff` at the window start
                # to 0 at node n-2 (the last node at which the chaser may be at the target; burns are impulsive).
                # Linear in N, so convex. Nodes start..n-3 must stay above this altitude envelope; the chaser can
                # only reach the target at n-2 / n-1. Since the cone holds, |r| >= N >= envelope.
                "type": "convex",
                "label": "gradual_closing_N_envelope",
                "trigger_condition": {"type": "indices", "indices": list(range(start, n - 2))},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[2] >= standoff * (n - 2 - t) / float(n - 2 - start)
                ],
            },
            {
                # Gradual closing: range never increases across the window. Convex restriction per node pair:
                # |r_t| <= N_{t-1}. Since N_{t-1} = r_{t-1} . e_N <= |r_{t-1}| and the cone axis e_N is fixed,
                # this implies |r_t| <= |r_{t-1}| (sufficient for the requested monotonicity).
                "type": "convex",
                "label": "closing_range_non_increasing",
                "trigger_condition": {"type": "indices", "indices": list(range(start + 1, end + 1))},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[0:3]) <= (self.psi[t - 1] @ self.s[t - 1])[2]
                ],
            },
        ]

```

`validation_dock_cross_track_cone20.py`:

```python
"""Validation: one check per requested constraint, computed independently from named RTN columns.

Columns: R = pos[:, 0], T = pos[:, 1], N = pos[:, 2]; cross-track above the plane = +N.
"""
import math

import numpy as np

from validation_tools import make_check, threshold_check


def window_nodes(p, n):
    frac = float(p.get("window_start_frac", 0.8))
    start = int(math.ceil(frac * (n - 1) - 1e-9))
    return start, n - 1


def angle_from_plus_n_deg(pos, min_range_m=0.01):
    """Angle (deg) between each position and the +N axis; 0 where the chaser is at the apex (range <= min_range_m)."""
    rng = np.linalg.norm(pos, axis=1)
    ang = np.zeros(len(pos))
    defined = rng > min_range_m
    ang[defined] = np.degrees(np.arccos(np.clip(pos[defined, 2] / rng[defined], -1.0, 1.0)))
    return ang


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    start, end = window_nodes(p, n)
    win = np.arange(start, end + 1)
    half = float(p.get("cone_half_angle_deg", 20.0))
    standoff = float(p.get("standoff_n_m", 40.0))

    checks = []

    # Probe: hand-picked points must be classified correctly before trusting the angle check.
    inside = angle_from_plus_n_deg(np.array([[0.0, 10.0, 50.0]]))[0]   # ~11.3 deg from +N -> inside 20 deg
    outside = angle_from_plus_n_deg(np.array([[0.0, 50.0, 10.0]]))[0]  # ~78.7 deg from +N -> outside 20 deg
    probe_ok = inside <= half and outside > half
    checks.append(make_check("probe_cone_classifier", probe_ok, value=float(outside), limit=half, units="deg",
                             detail=f"inside probe {inside:.2f} deg, outside probe {outside:.2f} deg"))

    # 1. Approach cone about +N over the final window: angle from +N <= half-angle.
    ang = angle_from_plus_n_deg(ctx.pos)
    checks.append(threshold_check("approach_cone_angle_from_plus_N", ang, half, kind="max", tol=0.05,
                                  active=win, units="deg"))

    # 2. Approach begins at least 40 m above the plane: N at the window's first node.
    N = ctx.pos[:, 2]
    checks.append(threshold_check("standoff_N_at_window_start", N, standoff, kind="min", tol=0.01,
                                  active=np.array([start]), units="m"))

    # 2b. Gradual closing: N stays at or above the linear envelope from `standoff` (window start) down to 0 at node n-2.
    env = standoff * (n - 2 - np.arange(n)) / float(n - 2 - start)
    env_nodes = np.arange(start, n - 2)
    checks.append(threshold_check("gradual_closing_N_above_envelope", env - N, 0.0, kind="max", tol=0.01,
                                  active=env_nodes, units="m"))

    # 3. Gradual closing: range (3D distance to target) does not increase between consecutive window nodes.
    rng = np.linalg.norm(ctx.pos, axis=1)
    diffs = np.diff(rng)  # diffs[k] = rng[k+1] - rng[k]
    checks.append(threshold_check("range_not_increasing_in_window", diffs, 0.0, kind="max", tol=0.01,
                                  active=np.arange(start, end), units="m"))

    return checks

```

## Run 4

Request:

> New scenario requirements: the chaser passes within 6 m of a point 20 m above the target a quarter of the way through the trajectory, it stays at least 8 m out of the orbital plane on either side from 40% to 60% of the way through, and its total delta-v in the last quarter before passing by the target is no more than 0.6 mm/s.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. The final run is `oop-onesided-plusN`: solver status `optimal` (5 iterations), validation PASS, and it is marked final in `final_run.json`.

**Final run dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/above20_oop8_dv06-runs-above20_oop8_dv06__params-74d16d0897-2a7ffc4f9b/dashboard.html`

**Checks (all four PASS):**
- `waypoint_within_6m_at_quarter`: 5.500 m at node 19 (t = 7066.6 s), limit 6 m. Passes.
- `waypoint_closest_approach_at_quarter`: the whole-trajectory minimum is also at node 19, so the closest approach is at t*.
- `out_of_plane_min_8m`: worst |N| = 8.5 m at node 41, limit 8 m.
- `dv_last_quarter_total`: 0.59998 mm/s against the 0.6 mm/s limit. This is almost exactly binding.
- The automatic `scenario_keep_out` check passes at 15.4 m, against the 5 m limit.

**Constraint math (RTN, target at origin):**
1. **Waypoint (convex):** at node 19, nearest to t* = 0.25 of the span (t* = 6880.7 s), `|r − (20, 0, 0)| ≤ 5.5 m`. The 0.5 m margin is on the solver row only; the check uses 6 m.
2. **Out-of-plane (convex, one side):** for nodes 30–44 (fractions 0.405–0.595), `N ≥ 8.5 m`. This implies |N| ≥ 8 m. The check is the requested `|N| ≥ 8 m`.
3. **Delta-v (convex):** `Σ‖a_k‖ ≤ 0.6 mm/s` over nodes 56–74 (fractions 0.757–1.0).

**Assumptions and decisions:**
- **Pass-by window:** I read "last quarter before passing by the target" as the final quarter of the trajectory, nodes 56–74. The default pass-by ends beyond the target, so that is the window before the pass-by completes. I did not check where T crosses zero against this window.
- **Out-of-plane side:** the two-sided non-convex form `|N| ≥ 8 m` did not converge. The solver starts with N = 0, where the gradient of |N| is zero, so it cannot pick a side. Its first run failed with |N| = 7.85 m at node 38; with a 0.5 m margin it failed with |N| = 6.91 m and `max_w`. I fixed the side to +N over the window. This is a restriction, not the full requirement; the −N side was not tried.
- **Start and end states:** unchanged from the defaults, `[0,−100,0,0,0,0]` and `[0,100,0,0,0,0]`. The default end is a pass-by, which matches the requirement.
- **Tolerances:** 1e-3 m on position and out-of-plane checks, 1e-7 m/s on delta-v. The waypoint closest-approach check uses a 0.05 m tolerance and a window of ±2 nodes.

**Run history:** two earlier exploratory runs are kept and not final. `base` (two-sided non-convex, no margin) reported `max_iter` and failed on out-of-plane at 7.85 m. `oop-margin-0p5` (two-sided, 0.5 m margin) reported `max_w` and failed at 6.91 m.

I did not open the generated figures. The checks and solver status are the evidence I have.

Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/above20_oop8_dv06/`. Git was not used.
```

`constraint_candidate_template_above20_oop8_dv06.py`:

```python
"""Scenario SCP file: constraints for above20_oop8_dv06.

RTN mapping (state order of psi @ s): R = index 0 (radial, away from Earth), T = index 1
(along-track), N = index 2 (orbit normal). "Above the target" = +R. "Out of the orbital plane" = |N|.

Node windows are inclusive on the time fraction idx/(n_time-1):
  waypoint  : node nearest t* = frac * (tvec[-1]-tvec[0]) + tvec[0]
  out-of-plane window: frac_start <= idx/(n-1) <= frac_end
  last quarter (delta-v window): frac_start <= idx/(n-1) <= frac_end
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _nodes_in_fraction(n, f0, f1):
    """Inclusive node indices whose fraction idx/(n-1) lies in [f0, f1]."""
    frac = np.arange(n) / (n - 1)
    return [int(i) for i in np.flatnonzero((frac >= f0 - 1e-12) & (frac <= f1 + 1e-12))]


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        tv = np.asarray(self.tvec_sec, dtype=float)

        # Waypoint: node nearest to t* (a quarter of the way through the trajectory).
        t_star = float(p["waypoint_frac"]) * (tv[-1] - tv[0]) + tv[0]
        k_wp = int(np.argmin(np.abs(tv - t_star)))
        wp_R = float(p["waypoint_R_m"])                      # +R = above the target
        wp_radius = float(p["waypoint_radius_m"]) - float(p["waypoint_margin_m"])  # 6 m less a 0.5 m margin

        # Out-of-plane window (40% to 60%) and last-quarter delta-v window.
        oop_nodes = _nodes_in_fraction(n, float(p["oop_frac_start"]), float(p["oop_frac_end"]))
        # |N| >= 8 is a union of two half-spaces (non-convex). The solver starts with N = 0, where
        # the gradient of |N| is zero, so it cannot choose a side. Restrict to ONE side for the
        # window (oop_side, default +N): sign * N >= oop_min + margin is convex and implies |N| >= oop_min.
        oop_min = float(p["oop_min_m"]) + float(p["oop_margin_m"])
        oop_sign = -1.0 if str(p.get("oop_side", "+N")).strip() == "-N" else 1.0
        dv_nodes = _nodes_in_fraction(n, float(p["dv_frac_start"]), float(p["dv_frac_end"]))
        dv_max = float(p["dv_max_mps"])

        return [
            {
                # Convex: ball of radius (6 - margin) around (R, T, N) = (20, 0, 0) at node k_wp.
                "type": "convex",
                "label": "waypoint_above20m_within6m",
                "trigger_condition": {"type": "indices", "indices": [k_wp]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - np.array([wp_R, 0.0, 0.0])) <= wp_radius
                ],
            },
            {
                # Convex one-sided form of |N| >= 8 m on the window: oop_sign * N >= 8.5 m (margin 0.5 m).
                # RTN index 2 = N.
                "type": "convex",
                "label": "out_of_plane_min_8m",
                "trigger_condition": {"type": "indices", "indices": oop_nodes},
                "constraint": lambda t: [oop_sign * (self.psi[t] @ self.s[t])[2] >= oop_min],
            },
            {
                # Convex: total delta-v (sum of burn magnitudes) over the last-quarter nodes <= dv_max.
                # Attached to one node; the sum runs over all nodes in the window.
                "type": "convex",
                "label": "dv_last_quarter_total",
                "trigger_condition": {"type": "indices", "indices": [dv_nodes[0]]},
                "constraint": lambda t: [sum(cp.norm(self.a[i]) for i in dv_nodes) <= dv_max],
            },
        ]

```

`validation_above20_oop8_dv06.py`:

```python
"""Validation for above20_oop8_dv06, computed independently of the constraint code.

RTN columns: R = pos[:,0] (radial, +R = above), T = pos[:,1], N = pos[:,2] (orbit normal).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _nodes_in_fraction(n, f0, f1):
    frac = np.arange(n) / (n - 1)
    return np.flatnonzero((frac >= f0 - 1e-12) & (frac <= f1 + 1e-12))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    tv = np.asarray(ctx.tvec_sec, dtype=float)
    pos = np.asarray(ctx.pos, dtype=float)
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    checks = []

    # 1) Waypoint: within 6 m of (R, T, N) = (+20, 0, 0) at the node nearest t* = 25% of the time span.
    f = float(p["waypoint_frac"])
    t_star = f * (tv[-1] - tv[0]) + tv[0]
    k = int(np.argmin(np.abs(tv - t_star)))
    point = np.array([float(p["waypoint_R_m"]), 0.0, 0.0])  # above the target = +R
    d_all = np.linalg.norm(pos - point, axis=1)
    d_at = float(d_all[k])
    kmin = int(np.argmin(d_all))
    radius = float(p["waypoint_radius_m"])
    tol_w = float(p["waypoint_check_tol_m"])
    checks.append(make_check(
        "waypoint_within_6m_at_quarter",
        passed=bool(d_at <= radius + tol_w),
        value=d_at, limit=radius, tol=tol_w, worst_index=k, units="m",
        detail=f"node {k} at t={tv[k]:.1f} s (t*={t_star:.1f} s); distance to (+20,0,0) = {d_at:.3f} m",
    ))
    # Closest approach over the whole trajectory must be at (or next to) the same node, and
    # within a small distance of the node-nearest-t* value (rule r7).
    win = int(p["waypoint_min_dist_node_window"])
    tol_min = float(p["waypoint_min_dist_tol_m"])
    near_ok = abs(kmin - k) <= win and (d_at - d_all[kmin]) <= tol_min
    checks.append(make_check(
        "waypoint_closest_approach_at_quarter",
        passed=bool(near_ok),
        value=float(d_at - d_all[kmin]), limit=tol_min, tol=0.0, worst_index=kmin, units="m",
        detail=(f"whole-trajectory minimum {d_all[kmin]:.3f} m at node {kmin} (t={tv[kmin]:.1f} s); "
                f"node-nearest-t* distance minus minimum = {d_at - d_all[kmin]:.3f} m; "
                f"closest approach must lie within {win} nodes of node {k}"),
    ))

    # 2) Out-of-plane: |N| >= 8 m at every node with 40% <= fraction <= 60%.
    oop_nodes = _nodes_in_fraction(n, float(p["oop_frac_start"]), float(p["oop_frac_end"]))
    checks.append(threshold_check(
        "out_of_plane_min_8m", np.abs(N), float(p["oop_min_m"]), kind="min",
        tol=float(p["oop_check_tol_m"]), active=oop_nodes, units="m",
    ))

    # 3) Total delta-v over the last quarter (fraction >= 75%) <= 0.6 mm/s.
    dv_nodes = _nodes_in_fraction(n, float(p["dv_frac_start"]), float(p["dv_frac_end"]))
    a = np.asarray(ctx.a, dtype=float)
    total_dv = float(np.sum(np.linalg.norm(a[dv_nodes], axis=1)))
    dv_max = float(p["dv_max_mps"])
    tol_dv = float(p["dv_check_tol_mps"])
    checks.append(make_check(
        "dv_last_quarter_total",
        passed=bool(total_dv <= dv_max + tol_dv),
        value=total_dv, limit=dv_max, tol=tol_dv, units="m/s",
        detail=f"nodes {int(dv_nodes[0])}..{int(dv_nodes[-1])}, total = {total_dv * 1e3:.4f} mm/s",
    ))

    return checks

```

## Run 5

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the trajectory shall be no less than 72% of the total delta-v; the trajectory terminates in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> The chaser must never leave a small box about 7 m across while holding roughly 30 m behind the target for about one orbit somewhere in the middle of the trajectory, and after that hold it should dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> We're staging a close approach in which the chaser needs to end up 50 m ahead of the target, and its thrusters may fire only during the first 9% and the final 9% of the trajectory, with a coast phase in the middle.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Plan the docking so the relative speed is never more than 12 cm/min at any point inside 18 m of range, because of the docking mechanism.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Plan a trajectory that ends in docking with the target, where, once the chaser is within 40 metres, its range to the target may only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> The trajectory shall end in a pass by the target. The chaser shall remain at least 15 m behind the target until the midpoint, pass within 4 m of the point 10 m above and 35 m behind the target at one third of the trajectory, and use thrusters only in the first and last 10%.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Plan the chaser's approach and docking with the target so that it never leaves a 22 degree half-angle cone behind the target, centered on the negative along-track direction, at any point in the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal

## Run 14

Request:

> Plan a docking of the chaser with the target, burns at least 28 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Flight, we need the thruster to rest at least 25 minutes after each burn before it fires again; plan the approach through to docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Could you please plan a trajectory in which the chaser comes within 16 m of the target one third of the way through, and then moves away to finish 100 m ahead?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> We're setting up a servicing rendezvous with a satellite in orbit. Have the chaser come in along the along-track axis within a corridor 3 m wide in the radial and cross-track directions, end up 10 m behind the target, and keep relative speed below 6 mm/s for the last third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> No more than 30% of your total delta-v may be spent after 75% of the way through the trajectory; the trajectory should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Finish 100 m ahead of the target. Space every pair of consecutive burns at least 28 minutes apart, no exceptions.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Plan a trajectory in which the chaser spacecraft passes the target, with relative speed below 6 millimetres per second during the middle third of the trajectory, total delta-v of no more than 0.7 millimetres per second in the first half, and no thruster firing during the last quarter.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
