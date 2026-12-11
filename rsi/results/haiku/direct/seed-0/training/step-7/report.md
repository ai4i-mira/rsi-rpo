# Report

1 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T05 (approach cone): missed by 107 m

Agent's final message:

```
The scenario does not pass. The final run (`t-ba7b1f`) fails the keep-out check: the solver stops at `max_w` without converging, and the chaser is 5.46 m from the target at node 70, against a 15 m limit. The cone and entry-timing checks pass.

**Result (final run, marked with `--final`)**
- Solve: `max_w` after 29 iterations, validation FAIL.
- `keep_out_sphere_15m`: FAIL, worst 5.46 m at step 70 (limit 15 m).
- `approach_cone_10deg`: pass, worst 7.8e-7 m against a 1 mm tolerance.
- `entry_not_early`: pass, first entry at step 70, 24.8 min before contact.
- `docks_at_end_not_early`, `scenario_keep_out`: pass.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/master_dashboard.html`
- Final run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_sphere_cone_dock/runs/tumbling_sphere_cone_dock-28a62dae/t-ba7b1f/`

**Diagnosis (`--diagnose`)**
- Baseline with no constraints solves cleanly, but fails all three requirement checks, so both constraints are active.
- Keep-out alone and cone alone each solve, though the keep-out-only solve is only `optimal_inaccurate`.
- Keep-out plus cone together does not converge. Slack stays near 28 while the penalty weights hit their cap and the solver terminates.
- I have not shown the pair is infeasible. Node 70 needs to be outside 15 m and inside the 10° cone, and the chaser then has to reach the target in four steps. Physically that looks reachable, so this may be a solver convergence problem. It would need a solver-side look, which I did not do.

**Fix made during the run**
- The first run also failed the cone check at the docked node. That was a bug in my validator: the angle is undefined at the origin, so `arctan2` returned 180°. I changed the check to the solver's own form, `sqrt(R²+N²) − tan(10°)·(−T) ≤ 0` with a 1 mm tolerance, and made the cone plot treat the docked node as 0°. The solver's constraint and tolerance were not changed. The earlier run is kept under `runs/…/t-cfd8d7`.

**Choices I made (no one was available to ask)**
- **Scenario folder:** `tumbling_sphere_cone_dock`, created from scratch (no existing scenario to clone).
- **Keep-out:** 15.0 m sphere plus a 0.01 m solver margin, active from node 0 through node 70.
- **Entry rule:** the 30-minute point falls between nodes 69 (31.0 min before contact) and 70 (24.8 min). I rounded to the later node so the keep-out also covers the coast from 69 to 70. The cost is that node 70 must be outside the sphere, about 5 minutes stricter than asked.
- **Cone:** 10° half-angle about −T (behind the target), apex at the target, enforced at nodes 70–74.
- **Final state:** set to the target `[0,0,0,0,0,0]` (docking), not the runtime's pass-by default.
- **Radius:** "roughly 15 m" taken as 15 m. The sphere is isotropic, so tumbling does not change the constraint.

I did not change the keep-out window or other parameters to chase a pass. Options if you want to continue: relax the keep-out window to end at node 69, which is the
```

`constraint_candidate_template_tumbling_sphere_cone_dock.py`:

```python
"""Scenario SCP file: constraints for tumbling_sphere_cone_dock.

1. Keep-out sphere (non-convex, 15 m + margin) around the target, from node 0 through the node
   that brackets the 30-minute entry point from above (node k_entry, inclusive).
2. Approach cone (convex, 10 deg half-angle about the -T axis, apex at the target), from node
   k_entry through the final node (docking).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def entry_node(tvec_sec, lead_sec):
    """First node at or after (contact - lead). Rounded to the LATER node so the keep-out covers
    the whole stretch before the entry limit (the coast into that node is enforced too)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    return int(np.argmax(tvec >= tvec[-1] - lead_sec))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_enf = float(p.get("keep_out_radius_m", 15.0)) + float(p.get("keep_out_margin_m", 0.01))
        half_angle = np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 10.0))))
        k_entry = entry_node(self.tvec_sec, float(p.get("entry_lead_time_sec", 1800.0)))
        last = self.n_time - 1

        def cone_at(t):
            r = self.psi[t] @ self.s[t]  # RTN: [R, T, N, Rdot, Tdot, Ndot]
            # Off-axis distance (R, N) <= tan(half_angle) * distance behind the target (-T)
            return [cp.norm(cp.hstack([r[0], r[2]])) <= half_angle * (-r[1])]

        return [
            {
                "type": "non-convex",
                "label": "keep_out_sphere_15m",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k_entry, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: r_enf - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "approach_cone_10deg",
                "trigger_condition": {"type": "time_window_idx", "start": k_entry, "end": last, "end_inclusive": True},
                "constraint": cone_at,
            },
        ]

```

`validation_tumbling_sphere_cone_dock.py`:

```python
"""Validation for tumbling_sphere_cone_dock: one check per requirement, on the full requirement.

Checks (node-based, the same nodes the solver constrains):
  keep_out_sphere_15m   range to target >= keep_out_radius_m at nodes 0..k_entry (tol 1e-3 m)
  approach_cone_10deg   sqrt(R^2+N^2) - tan(cone_half_angle_deg) * (-T) <= 0 at nodes k_entry..end (tol 1e-3 m)
  entry_not_early       the first node inside the sphere is no earlier than the lead time before contact
                        (time from contact to entry <= entry_lead_time_sec, tol 1e-3 s)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def entry_node(tvec_sec, lead_sec):
    tvec = np.asarray(tvec_sec, dtype=float)
    return int(np.argmax(tvec >= tvec[-1] - lead_sec))


def run_all_validations(ctx):
    p = ctx.params
    r_koz = float(p.get("keep_out_radius_m", 15.0))
    cone_deg = float(p.get("cone_half_angle_deg", 10.0))
    lead = float(p.get("entry_lead_time_sec", 1800.0))
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    k = entry_node(tvec, lead)
    n = ctx.n_time

    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = []

    # 1. Keep-out sphere, until the node that brackets the entry limit from above.
    checks.append(threshold_check(
        "keep_out_sphere_15m", rng, r_koz, kind="min", tol=1e-3, active=np.arange(0, k + 1), units="m",
        detail=f"outside {r_koz:g} m from node 0 through node {k} (t = {tvec[k] / 60:.1f} min)"))

    # 2. Approach cone, in the solver's own form: off-axis distance (R, N) <= tan(half-angle) * distance
    # behind the target (-T). Written as an excess in metres (<= 0) rather than as an angle, because the
    # angle is undefined at the docked node (the origin), where the constraint is simply 0 <= 0.
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)  # R and N components
    behind = -ctx.pos[:, 1]                                 # distance behind the target along -T
    excess_m = off_axis - np.tan(np.deg2rad(cone_deg)) * behind
    checks.append(threshold_check(
        "approach_cone_10deg", excess_m, 0.0, kind="max", tol=1e-3, active=np.arange(k, n), units="m",
        detail=f"inside a {cone_deg:g} deg half-angle cone about -T from node {k} to the end "
               "(value = off-axis distance minus tan(half-angle) x distance behind; <= 0 is inside)"))

    # 3. Entry into the sphere: first node inside it must be no earlier than `lead` before contact.
    inside = np.flatnonzero(rng < r_koz - 1e-3)
    if inside.size:
        first = int(inside[0])
        before_contact = float(tvec[-1] - tvec[first])
        passed = before_contact <= lead + 1e-3
        value = before_contact / 60.0
        detail = f"first node inside the sphere is step {first} ({before_contact / 60:.1f} min before contact)"
    else:
        first = None
        passed = False
        value = None
        detail = "the chaser never enters the sphere (no approach to the target)"
    checks.append(make_check(
        "entry_not_early", passed, value=value, limit=lead / 60.0, tol=1e-3 / 60.0, worst_index=first,
        units="min", detail=f"entry no earlier than {lead / 60:g} min before contact; {detail}"))

    return checks

```

## Run 2

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `dock_behind_zone10m` passes: the final run solved to `optimal` and every validation check is PASS. Two earlier runs are kept in the history and not marked final.

**Mode:** create-new. There was no existing scenario in the repo to clone, so I built it from the templates. The original constraint-scenario folders were untouched, since none exist.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_zone10m/runs/dock_behind_zone10m-8c68aca7/t-4b7670/`
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_zone10m-runs-dock_behind_zone10m-8c68aca7-t-4b7670/dashboard.html`

**Checks, as printed:**
- `approach_standoff_at_window_start`: PASS (−10 m at step 50, limit −10 m)
- `zone_radial_abs`: PASS (worst 0.499999 m at step 52, limit 0.5 m)
- `zone_cross_track_abs`: PASS (worst 0.172 m at step 54, limit 0.5 m)
- `zone_approach_from_behind`: PASS (worst −5e-7 m at step 74, limit 0 m)
- `zone_node_count`: info, 25 nodes within 10 m (first 44, last 74)
- `scenario_keep_out`: PASS (worst 6.40 m at step 59, limit 5 m)
- `docks_at_end_not_early`: PASS (0 early-docked nodes)
- `scenario_keep_out_between_nodes`: informational, not counted

**Math (RTN, target at origin, zone nodes are those with range ρ ≤ 10 m):**
- Requirement: ρ ≤ 10 m ⇒ |R| ≤ 0.5 m and |N| ≤ 0.5 m.
- Solver encoding, a convex sufficient condition: for all nodes t ≥ k0 = 50, |R[t]| ≤ 0.5 and |N[t]| ≤ 0.5.
- Interpretation I added: "dock from behind" is encoded as T[t] ≤ 0 for t ≥ k0, plus a standoff T[k0] ≤ −10 m so the approach is actually flown.

**Choices and assumptions:**
- **End state:** I changed `default_final_state_roe` from the pass-by default to `[0,0,0,0,0,0]`, because the requirement is to dock. Start state kept at the default `[0,−100,0,0,0,0]`.
- **Zone start k0 = 50:** the reference solve (zone disabled) enters 10 m at node 64. The first constrained attempt with k0 = 64 failed: the chaser entered at node 55, before the window, and then docked at node 71 and waited. Fix round 1 moved k0 to 50 and added the 10 m standoff. That was my second scenario-code round, and it passed.
- **Standoff value 10 m:** not given in the request. I set it equal to the zone radius as a stated choice.
- **Tolerance 1 mm:** chosen before results.

**Caveat:** the solver's slab starts at node 50, but the zone is entered at node 44. Nodes 44–49 are inside the zone and were not formally constrained by the solver. The validator checks them and they pass (the lateral offsets there are at most about 0.18 m), so the PASS covers them, but the guarantee for those nodes is incidental rather than enforced. Setting k0 = 44 would enforce it formally; I did not re-run for that.

The solve is at the 0.5 m lateral limit for nodes 51–71, and the final burn is at step 73 (n−2), which is the expected docking step.
```

`constraint_candidate_template_dock_behind_zone10m.py`:

```python
"""Scenario SCP file: dock with the target from behind; lateral offsets limited within 10 m.

Requirement: whenever the chaser is within 10 m of the target, |R| <= 0.5 m and |N| <= 0.5 m
(radial and cross-track offsets from the along-track axis), and the chaser is on the behind
(-T) side of the target.

Convex sufficient condition: the set of nodes within 10 m is only known after a solve, so the
slab is imposed on every node from zone_start_idx to the end (a superset of the zone, since the
zone is entered at zone_start_idx and the chaser then stays inside it). zone_start_idx is the
first node within 10 m in a reference solve without the zone. Validation checks the true
requirement at the nodes that are within 10 m.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("zone_enabled", True)):
            return []

        zone_start = int(p.get("zone_start_idx", 0))
        lat = float(p.get("lateral_limit_m", 0.5))
        window = {
            "type": "time_window_idx",
            "start": zone_start,
            "end": self.n_time - 1,
            "end_inclusive": True,
        }

        def rtn(t):
            return self.psi[t] @ self.s[t]

        def lateral(t):
            r = rtn(t)
            return [r[0] <= lat, r[0] >= -lat, r[2] <= lat, r[2] >= -lat]

        def behind(t):
            r = rtn(t)
            return [r[1] <= 0.0]

        standoff = float(p.get("approach_standoff_m", 10.0))

        def standoff_at_start(t):
            r = rtn(t)
            return [r[1] <= -standoff]

        return [
            {
                "type": "convex",
                "label": "zone_lateral_offsets",
                "trigger_condition": window,
                "constraint": lateral,
            },
            {
                "type": "convex",
                "label": "zone_approach_from_behind",
                "trigger_condition": window,
                "constraint": behind,
            },
            {
                "type": "convex",
                "label": "zone_approach_standoff",
                "trigger_condition": {"type": "indices", "indices": [zone_start]},
                "constraint": standoff_at_start,
            },
        ]

```

`validation_dock_behind_zone10m.py`:

```python
"""Validation for dock_behind_zone10m: the requirement evaluated at the nodes within 10 m of the target.

Tolerance: 1 mm (1e-3 m) on position offsets, chosen before results.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p.get("zone_radius_m", 10.0))
    lat = float(p.get("lateral_limit_m", 0.5))
    tol = 1e-3

    rng = np.linalg.norm(ctx.pos, axis=1)
    zone = np.where(rng <= radius)[0]

    if zone.size == 0:
        return [make_check("zone_nodes_within_radius", False, value=0, units="nodes",
                           detail=f"no node within {radius:g} m of the target; docking not reached")]

    start = int(p.get("zone_start_idx", 0))
    standoff = float(p.get("approach_standoff_m", 10.0))

    checks = [
        threshold_check("approach_standoff_at_window_start", ctx.pos[:, 1], -standoff, kind="max", tol=tol,
                        active=np.array([start]), units="m"),
        threshold_check("zone_radial_abs", np.abs(ctx.pos[:, 0]), lat, kind="max", tol=tol,
                        active=zone, units="m"),
        threshold_check("zone_cross_track_abs", np.abs(ctx.pos[:, 2]), lat, kind="max", tol=tol,
                        active=zone, units="m"),
        threshold_check("zone_approach_from_behind", ctx.pos[:, 1], 0.0, kind="max", tol=tol,
                        active=zone, units="m"),
        make_check("zone_node_count", True, value=int(zone.size), units="nodes", informational=True,
                   detail=f"nodes within {radius:g} m: first {int(zone[0])}, last {int(zone[-1])}"),
    ]
    return checks

```

## Run 3

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal

Agent's final message:

```
The scenario `dock_cone35_within50m` is built and run, but the requirement is **not met in continuous time**, so the final run is reported as **FAIL**.

**Final run:** `runs/dock_cone35_within50m-06f907e5/t-8f7f7f` (marked final, `final_run.json`). Solve status is `optimal` (11 iterations). Validation is FAIL:

| Check | Result |
|---|---|
| `cone_within_50m` (every node within 50 m is in the cone, 1 mm) | ok, worst 3e-7 m |
| `start_state_matches` (1 mm) | ok, 1.2e-6 m |
| `docked_at_end` (1 cm, 1 mm/s) | ok, final range 1.6e-7 m |
| `cone_on_coast_within_50m` (continuous time, 1 mm) | **FAIL, 45.8 m** |
| `scenario_keep_out` (5 m until 80%) | ok, worst 5.01 m |
| `docks_at_end_not_early` | ok |

The coast failure is between nodes 0 and 1. The 0.29 m/s burn at node 0 sends the chaser about 40 m behind the target while it is within 50 m. Both node-level cone checks are satisfied, so only the continuous-time check catches it.

**Decisions made:**
- **Mode:** create-new, label `dock_cone35_within50m`. Start is the default `[0,-100,0,0,0,0]`. Terminal state is the target, `[0,0,0,0,0,0]`, because the request says "dock".
- **Cone:** apex at the target, axis +T, 35° half-angle, so `sqrt(R²+N²) ≤ tan(35°)·T`. The 50 m range is handled by the window, not by the cone itself.
- **Window:** the cone is enforced from node 1 onward. Node 0 is at 100 m, so this covers every node within 50 m. It is stricter than the request, because it also applies outside 50 m.

**Alternatives tried, and why they were rejected:**
1. **Window from the reference entry (node 33).** This failed validation at node 15: the solver brought the chaser inside 50 m earlier.
2. **Non-convex union row, `min(50 − |r|, cone excess) ≤ 0`.** This is the exact continuous-time requirement, and the runtime enforces it along the coasts. The solve stopped `stopped_unbounded` at iteration 6 (CLARABEL, ECOS and SCS errors), with a linearized slack of about 95 at the last accepted iterate. I did not try other solver settings. The run is kept as `union-row` but is unverified.

**Not done:** I did not find a convex solution that also covers the coast between nodes 0 and 1. Fixing this likely needs the union row to solve, which is a numerical problem in the runtime. I did not diagnose it with `--diagnose`, since that does not address a solver failure.

**Other runs (kept in history, not final):** `reference-no-cone` (`d1bb014d/t-ec1503`), the window-33 run (`5f17bbcd/1`), the window-1 run before the coast check was counted (`06f907e5/t-c7790f`, which passed only because the coast check was informational at that time), and the union run (`4cd79e4e/t-b1ca8d`). The `--tag` names did not appear in the run folder names; the folders got auto-generated names instead.

**Output:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone35_within50m/` (the README documents the math and the decisions). Dashboard for the final run:
`OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_con
```

`constraint_candidate_template_dock_cone35_within50m.py`:

```python
"""Scenario SCP file: dock with the target; inside 50 m the chaser stays in a 35 deg +T cone.

Requirement (RTN, target at origin): whenever range |r| <= cone_range_m, the chaser lies in the cone
with apex at the target, axis +T, half-angle cone_half_angle_deg:
    sqrt(R^2 + N^2) <= tan(half_angle) * T

Non-convex union row (feasible when <= 0): range >= cone_range_m OR inside the cone. Two convex windows
were tried first and rejected: (1) a cone from the reference entry node 33 failed validation (the solver
brought the chaser inside 50 m before node 33); (2) a cone on every node from 1 passed the node checks but
left a coast 40 m behind the target inside 50 m between nodes 0 and 1, so the node-level convex cone is not
sufficient for the continuous-time requirement. The union row is enforced at the nodes and along the coasts
by the runtime.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p.get("cone_window_start_idx", 1))
        tan_half = float(np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 35.0)))))
        return [
            {
                "type": "convex",
                "label": "dock_cone_within_50m",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": start,
                    "end": self.n_time - 1,
                    "end_inclusive": True,
                },
                # off-axis (R, N) norm <= tan(half) * along-track T  (cone opens toward +T)
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]]))
                    <= tan_half * (self.psi[t] @ self.s[t])[1]
                ],
            }
        ]

    # Union-row alternative (kept for reference, not used in this run):
    #   "type": "non-convex", "row_func": min(R_cone - |r|, sqrt(R^2+N^2) - tan(half)*T), feasible when <= 0.
    #   It was solved once: stopped_unbounded at iteration 6 (CLARABEL, ECOS and SCS errors), so unverified.

```

`validation_dock_cone35_within50m.py`:

```python
"""Validation for dock_cone35_within50m.

Checks (tolerances chosen once, before any result):
- cone_within_50m: at every node with range <= cone_range_m, sqrt(R^2+N^2) - tan(half)*T <= 0 (+1 mm).
  This is the full requirement, over all nodes within 50 m (not just the solver window).
- start_state_matches: first node equals initial_state_roe in RTN position (1 mm) and velocity (1 mm/s).
- docked_at_end: last node equals the target state in position (1 cm) and velocity (1 mm/s).
- cone_on_coast_within_50m (informational): the same cone on the coast samples within 50 m.
"""
import numpy as np

from validation_tools import make_check, threshold_check

POS_TOL_M = 1e-3   # cone tolerance, 1 mm
START_POS_TOL_M = 1e-3
END_POS_TOL_M = 1e-2  # 1 cm, same as the runner's docking criterion
VEL_TOL_MPS = 1e-3    # 1 mm/s


def _excess(pos, tan_half):
    """Positive when outside the +T cone: off-axis (R,N) norm minus tan(half) * T (metres)."""
    off = np.linalg.norm(pos[:, [0, 2]], axis=1)
    return off - tan_half * pos[:, 1]


def run_all_validations(ctx):
    p = ctx.params
    tan_half = float(np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 35.0)))))
    R_cone = float(p.get("cone_range_m", 50.0))
    checks = []

    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = np.where(range_m <= R_cone)[0]
    excess = _excess(ctx.pos, tan_half)
    checks.append(threshold_check(
        "cone_within_50m", excess, 0.0, kind="max", tol=POS_TOL_M,
        active=active, units="m",
    ))

    # Start and end states (rule r3: the trajectory must follow from its end points)
    start_target = np.array(p["initial_state_roe"], dtype=float)
    start_err = float(np.max(np.abs(ctx.s[0] - start_target)))  # ROE components, metres
    checks.append(make_check(
        "start_state_matches", bool(start_err <= START_POS_TOL_M),
        value=start_err, limit=START_POS_TOL_M, tol=0.0, units="m",
        detail=f"max ROE component error at node 0: {start_err:.3g} m",
    ))

    end_pos = np.linalg.norm(ctx.pos[-1])
    end_vel = np.linalg.norm(ctx.vel[-1])
    checks.append(make_check(
        "docked_at_end",
        bool(end_pos <= END_POS_TOL_M and end_vel <= VEL_TOL_MPS),
        value=end_pos, limit=END_POS_TOL_M, tol=0.0, units="m",
        detail=f"final range {end_pos:.3g} m, relative speed {end_vel:.3g} m/s (limit {VEL_TOL_MPS:g} m/s)",
    ))

    # Informational: the cone along the coast between nodes
    if hasattr(ctx, "coast_pos") and ctx.coast_pos is not None:
        cp_pos = np.asarray(ctx.coast_pos)
        coast_range = np.linalg.norm(cp_pos, axis=1)
        coast_active = np.where(coast_range <= R_cone)[0]
        coast_excess = _excess(cp_pos, tan_half)[coast_active] if coast_active.size else np.array([-np.inf])
        worst = float(np.max(coast_excess))
        checks.append(make_check(
            "cone_on_coast_within_50m", bool(worst <= POS_TOL_M),
            value=worst, limit=0.0, tol=POS_TOL_M, units="m",
            detail="continuous-time check on the coast samples within 50 m (not node-indexed); excess over the cone, positive is outside",
        ))

    return checks

```

## Run 4

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `thruster_cooldown_end_10m_behind` passes. The solve is `optimal` (18 iterations), and the run is marked final.

**Mode and assumptions (unattended run, no questions asked):**
- Mode was **create-new**, since no source scenario was given. Everything is under `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_end_10m_behind/`.
- "Behind the target" is −T, following the scenario API convention.
- The end state is `default_final_state_roe = [0, -10, 0, 0, 0, 0]` instead of the pass-by default. This holds the chaser 10 m along −T at zero relative velocity. The request gave no end velocity, so I chose rest.

**Cooldown constraint:**
- With `dt ≈ 372 s`, the 1440 s cooldown needs 4 nodes between burns.
- Burns are allowed only at nodes 0, 4, …, 72. Every other node has its action forced to zero. This is a convex constraint, so it is enforced exactly rather than softly.

**Final run results:**

| Check | Result | Limit | Status |
|---|---|---|---|
| `thruster_cooldown` | 1487.7 s smallest gap (burns at nodes 60 and 64) | ≥ 1440 s (tol 1 s) | ok |
| `end_position_error` | 1.3e-6 m | ≤ 0.05 m | ok |
| `end_relative_velocity` | 1.5e-11 m/s | ≤ 1 mm/s | ok |
| `scenario_keep_out` | 21.4 m minimum | ≥ 5 m | ok |

Burns fired at nodes 0, 8, 32, 44, 60, 64 and 72. The run folder is `runs/thruster_cooldown_end_10m_behind-8a71c849/t-46c7cc`. The dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_end_10m_behind-runs-thruster_cooldown_end_10m-9cfe4bfaf7/dashboard.html`.

**Tolerances chosen before results:** burn threshold 1e-4 m/s, cooldown tolerance 1 s, end position 0.05 m, end velocity 1 mm/s.

No git commands were run, and no shared runtime or templates were edited.
```

`constraint_candidate_template_thruster_cooldown_end_10m_behind.py`:

```python
"""Scenario SCP file: thruster cooldown (24 min after each burn). This scenario's constraints only.

Cooldown rule (convex, enforced in the solver): burns are allowed only at the schedule nodes
`burn_nodes` (case_params.json). At every other node the action is forced to zero. The schedule
is spaced at least ceil(cooldown_sec / dt) nodes apart, so consecutive burns are at least
cooldown_sec apart in time. The spacing is checked against the real tvec below.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_sec = float(p.get("cooldown_sec", 1440.0))
        burn_nodes = sorted({int(k) for k in p.get("burn_nodes", [])})
        if not burn_nodes or burn_nodes[0] != 0 or burn_nodes[-1] > self.n_time - 2:
            raise ValueError("burn_nodes must start at node 0 and end at or before node n_time-2 "
                             "(the last action does not enter the dynamics)")
        gaps_sec = np.diff(np.asarray(self.tvec_sec, dtype=float)[burn_nodes])
        if gaps_sec.size and gaps_sec.min() < cooldown_sec:
            raise ValueError(f"burn_nodes spacing {gaps_sec.min():.1f} s is below the cooldown {cooldown_sec:.1f} s")

        off_nodes = [t for t in range(self.n_time) if t not in set(burn_nodes)]
        return [
            {
                "type": "convex",
                "label": "thruster_cooldown_24min",
                "trigger_condition": {"type": "indices", "indices": off_nodes},
                "constraint": lambda t: [self.a[t] == np.zeros(3)],
            },
        ]

```

`validation_thruster_cooldown_end_10m_behind.py`:

```python
"""Validation for thruster_cooldown_end_10m_behind.

Checks:
  thruster_cooldown    the smallest time gap between two burns (||a|| above burn_threshold_mps)
                       is at least cooldown_sec (tolerance cooldown_tol_sec).
  end_position_error   RTN position at the last node is (0, -end_behind_m, 0), within end_position_tol_m.
  end_relative_velocity relative velocity at the last node is zero, within end_velocity_tol_mps.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p.get("cooldown_sec", 1440.0))
    cool_tol = float(p.get("cooldown_tol_sec", 1.0))
    burn_thr = float(p.get("burn_threshold_mps", 1e-4))
    end_behind = float(p.get("end_behind_m", 10.0))
    pos_tol = float(p.get("end_position_tol_m", 0.05))
    vel_tol = float(p.get("end_velocity_tol_mps", 1e-3))
    checks = []

    # Cooldown: pairwise gap between consecutive burns (the minimum gap decides).
    mag = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.flatnonzero(mag > burn_thr)
    if burn_idx.size >= 2:
        gaps = np.diff(np.asarray(ctx.tvec_sec, dtype=float)[burn_idx])
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        passed = min_gap >= cooldown - cool_tol
        detail = (f"{burn_idx.size} burns at nodes {burn_idx.tolist()}; smallest gap {min_gap:.1f} s "
                  f"between nodes {int(burn_idx[k])} and {int(burn_idx[k + 1])}")
        checks.append(make_check("thruster_cooldown", passed, value=min_gap, limit=cooldown, tol=cool_tol,
                                 worst_index=int(burn_idx[k]), units="s", detail=detail))
    else:
        checks.append(make_check("thruster_cooldown", True, limit=cooldown, tol=cool_tol, units="s",
                                 detail=f"{burn_idx.size} burn(s); no pair to compare"))

    # End state: 10 m behind the target (along -T), at rest relative to it.
    last = ctx.n_time - 1
    target_pos = np.array([0.0, -end_behind, 0.0])
    pos_err = np.linalg.norm(np.asarray(ctx.pos, dtype=float) - target_pos, axis=1)
    checks.append(threshold_check("end_position_error", pos_err, pos_tol, kind="max", tol=0.0,
                                  active=[last], units="m"))
    vel_mag = np.linalg.norm(np.asarray(ctx.vel, dtype=float), axis=1)
    checks.append(threshold_check("end_relative_velocity", vel_mag, vel_tol, kind="max", tol=0.0,
                                  active=[last], units="m/s"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 11

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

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

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
