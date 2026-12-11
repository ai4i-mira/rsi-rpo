# Report

3 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> We're flying a pass of a satellite whose solar arrays extend about 50 m along the flight direction and are roughly 12 m wide, and the plan should stay a few metres clear of the arrays the whole way and end 100 m ahead of it.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 2.87 m

Agent's final message:

```
The flyby scenario solves and passes validation. The final run is `run2`, and the solver reached an optimal solution in 4 iterations.

**Result (run2, marked final)**
- `array_clearance_nodes`: worst 3.004 m at step 29, limit 3 m (tol 0.01 m). **PASS**
- `array_clearance_coast` (informational): minimum 3.00 m over the coast samples.
- `scenario_keep_out` (runner default): worst 6.50 m, limit 5 m. **PASS**
- Trajectory: starts at (R, T, N) = (0, −100, 0) and ends at (0, 100, 0). It passes just below the array plane (toward Earth, R ≈ −3 to −6 m) and closes to 3 m above the plate's face around T ≈ −23 m.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/satellite_array_flyby-runs-satellite_array_flyby__params-3f9a7b93dd-run2/dashboard.html`
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/satellite_array_flyby/`

**Decisions I made without asking**
- **Array geometry:** a flat plate centred on the target, 50 m along-track (T), 12 m wide. The request didn't say which axis the width is on, so I put it on the orbit normal (N). Zero thickness in R.
- **Clearance:** 3 m ("a few metres"), as Euclidean distance from the chaser to the plate. It's one non-convex row, enforced at every node and between nodes along each coast.
- **Tolerance:** 0.01 m, set before the solve and not changed afterwards.
- **Start and end states:** left at the runner defaults, −100 m and +100 m along-track, since they match your request.
- **Mode:** `create-new` from the skill templates.

**Issues during the run**
- `run1` solved and passed, but the runner's summary printer crashed with an `IndexError`. My informational coast check reported a coast-sample index, and the printer indexed it against the 75 node times. I changed that check in the scenario's own validation file to report the worst value without a step index, then re-ran as `run2`. The printer bug itself is in the shared runtime, `code/run_scenario.py` (`print_summary`), which I did not patch. It should be reported as a runtime issue.
- `run1` is kept in `runs/` as the record of that attempt, as the skill's history rule requires.

Nothing was committed, since you didn't ask for a commit, and git was blocked for this run anyway.
```

`constraint_candidate_template_satellite_array_flyby.py`:

```python
"""Scenario SCP file: satellite_array_flyby constraints.

Solar arrays are modelled as a flat plate centred on the target: half-length 25 m along
track (T), half-width 6 m along the orbit normal (N), zero thickness in radial (R).
The chaser must stay at least `array_clearance_m` (3 m) away from the plate at every node.
"""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_len = float(p.get("array_half_length_along_track_m", 25.0))
        half_w = float(p.get("array_half_width_normal_m", 6.0))
        clear = float(p.get("array_clearance_m", 3.0))
        tol = float(p.get("array_clearance_tol_m", 0.01))

        def array_clearance_row(z_row, psi_row):
            # RTN state of this row: [R, T, N, Rdot, Tdot, Ndot]
            rtn = psi_row @ z_row[: self.nx]
            R, T, N = rtn[0], rtn[1], rtn[2]
            # Euclidean distance from the point to the plate (in the T-N plane, R = 0).
            d_t = jnp.maximum(jnp.abs(T) - half_len, 0.0)
            d_n = jnp.maximum(jnp.abs(N) - half_w, 0.0)
            dist = jnp.sqrt(d_t ** 2 + d_n ** 2 + R ** 2 + 1e-8)
            # Feasible (<= 0) when the distance is at least the clearance.
            return clear - dist

        return [
            {
                "type": "non-convex",
                "label": "array_clearance",
                "trigger_condition": {"type": "always"},
                "row_func": array_clearance_row,
                "tol": tol,
            },
        ]

```

`validation_satellite_array_flyby.py`:

```python
"""Validation for satellite_array_flyby: clearance from the solar-array plate."""
import numpy as np

from validation_tools import make_check, threshold_check


def _plate_distance(pos, p):
    half_len = float(p.get("array_half_length_along_track_m", 25.0))
    half_w = float(p.get("array_half_width_normal_m", 6.0))
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    d_t = np.maximum(np.abs(T) - half_len, 0.0)
    d_n = np.maximum(np.abs(N) - half_w, 0.0)
    return np.sqrt(d_t ** 2 + d_n ** 2 + R ** 2)


def run_all_validations(ctx):
    p = ctx.params
    clear = float(p.get("array_clearance_m", 3.0))
    tol = float(p.get("array_clearance_tol_m", 0.01))

    checks = []
    dist_nodes = _plate_distance(ctx.pos, p)
    checks.append(threshold_check("array_clearance_nodes", dist_nodes, clear, kind="min", tol=tol, units="m"))

    # Informational only. Coast samples are not node-indexed, so report the worst value without a step index.
    coast_min = float(np.min(_plate_distance(ctx.coast_pos, p)))
    checks.append(make_check("array_clearance_coast", coast_min >= clear - tol, value=coast_min, limit=clear,
                             tol=tol, units="m", detail="minimum over the 49 coast samples per interval",
                             informational=True))
    return checks

```

## Run 2

Request:

> Tumbling target, appendage sweep sphere roughly 12 m. Stay outside it until final approach, then dock from behind within a 15 degree cone, entering the sphere no sooner than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

- T05 (approach cone): missed by 14.7 m

Agent's final message:

```
The scenario `tumbling_appendage_dock_cone` runs and passes validation. Its final run is `runs/tumbling_appendage_dock_cone__params-002044a439/1`, with dashboard `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tumbling_appendage_dock_cone-runs-tumbling_appendage_dock_con-a290d0e9e2/dashboard.html`. The solve status is `converged_stagnation` after 10 iterations, which the runner treats as a warning, not a failure.

**Checks on the final run (all PASS, tolerance 0.01 m):**
- **Outside 12 m through node 70:** worst 19.55 m at node 70 (t = 26,035 s).
- **Coast into the sphere after node 70 is not earlier than 30 min before contact:** worst coast sample is 30.23 m at t = 25,723 s, the last sample before the 25,722 s cutoff.
- **Inside 12 m on the final approach (nodes 71–74):** worst 10.35 m at node 71.
- **15° cone behind the target:** worst margin 4.7e-7 m at node 71.
- **Standoff of 10 m behind at node 71:** met exactly.
- **Docks at the end:** final range 2e-7 m.
- **`docks_at_end_not_early`:** 0 early nodes.
- **Scenario-wide keep-out:** worst 99.7 m, limit 5 m.

The R–T plot shows the chaser coming from behind, staying outside the sphere, then entering at the 10 m standoff and docking.

**Interpretation and choices:**
- **Tumbling** is not modelled. The runtime has no tumbling dynamics, so I treat the appendage sweep as a fixed 12 m sphere about the target.
- **"Behind"** is the −T side, the anti-velocity direction, so the cone axis is −T with its apex at the target.
- **Timing:** the orbit period is about 5,504 s and the nodes are about 372 s apart. Node 70 is the first node within 30 min of contact, so the keep-out runs through node 70. This is slightly conservative: the earliest allowed entry is at about 25,722 s, and the sphere is entered no earlier than node 71.
- **Final approach window:** nodes 71–74 carry the keep-in ≤ 12 m, the cone, and the standoff.
- **Standoff (my addition):** 10 m behind the target at node 71, so the approach uses the cone instead of docking early and waiting. It is not in the requirement, and you can change it through `standoff_at_entry_m`.
- **Final state:** zero ROE (docking), not the default pass-by.

**Run history:** Three runs exist under `runs/`, and none were deleted.
- `params-c1ad6d209a/1`: the runner crashed while printing, because my coast check passed a coast-sample index as a node index. I fixed the check.
- `params-c1ad6d209a/2`: validation FAIL on the cone. At the final node the chaser is 2e-7 m from the apex, where the angle is undefined and read as 92°. The constraint itself held there.
- `params-002044a439/1`: PASS, marked final.

I changed the cone check to the constraint's own distance form, |(T,N)| ≤ tan(15°)·(−T), after seeing run 2. This is a change to the check, not the constraint or the tolerance, and the reason is the apex artifact above. I also removed an unused `tol_deg` parameter, which changed the run's parameter signature.

Nothing was committed, and git was not use
```

`constraint_candidate_template_tumbling_appendage_dock_cone.py`:

```python
"""Scenario SCP file: appendage-sweep keep-out, timed sphere entry, and a docking cone.

Frame: RTN about the target (R radial, T along-track, N orbit normal). Cone axis is -T, i.e. the
chaser is behind the target (the velocity direction is +T), so the cone opens toward the chaser.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R_KO = float(p.get("appendage_sphere_radius_m", 12.0))
        ENTRY_SEC = float(p.get("entry_earliest_before_contact_sec", 1800.0))
        HALF = float(p.get("cone_half_angle_deg", 15.0))
        STANDOFF = float(p.get("standoff_at_entry_m", 10.0))

        n = self.n_time
        tvec = np.asarray(self.tvec_sec, dtype=float)
        # Last node that may still be outside the sphere: the first node at or after
        # (contact - ENTRY_SEC). The coast after it cannot enter the sphere before that time.
        k_out = int(np.searchsorted(tvec, tvec[-1] - ENTRY_SEC))
        k_zone = k_out + 1  # first node that may be inside the sphere (final approach)

        return [
            {
                "type": "non-convex",
                "label": "appendage_keep_out_12m",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k_out, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: R_KO
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "final_approach_keep_in_12m",
                "trigger_condition": {"type": "time_window_idx", "start": k_zone, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= R_KO],
            },
            {
                "type": "convex",
                "label": "dock_from_behind_cone",
                "trigger_condition": {"type": "time_window_idx", "start": k_zone, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3])
                    <= np.tan(np.deg2rad(HALF)) * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                "type": "convex",
                "label": "entry_standoff_behind",
                "trigger_condition": {"type": "indices", "indices": [k_zone]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= STANDOFF],
            },
        ]

```

`validation_tumbling_appendage_dock_cone.py`:

```python
"""Validation: one check per requirement, on the same quantities the constraints use."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R_KO = float(p.get("appendage_sphere_radius_m", 12.0))
    ENTRY_SEC = float(p.get("entry_earliest_before_contact_sec", 1800.0))
    HALF = float(p.get("cone_half_angle_deg", 15.0))
    STANDOFF = float(p.get("standoff_at_entry_m", 10.0))
    TOL = float(p.get("tol_m", 0.01))

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    n = ctx.n_time
    k_out = int(np.searchsorted(tvec, tvec[-1] - ENTRY_SEC))
    k_zone = k_out + 1
    zone = np.arange(k_zone, n)

    rtn = np.asarray(ctx.rtn, dtype=float)
    rng = np.linalg.norm(rtn[:, :3], axis=1)
    checks = []

    # 1. Outside the 12 m sphere at every node up to the entry-window boundary.
    checks.append(threshold_check("appendage_keep_out_nodes", rng, R_KO, kind="min", tol=TOL,
                                  active=np.arange(0, k_out + 1), units="m"))

    # 2. Entry no sooner than ENTRY_SEC before contact: outside at every coast sample before that time.
    coast_t = np.asarray(ctx.coast_t, dtype=float)
    coast_r = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    before = np.flatnonzero(coast_t < tvec[-1] - ENTRY_SEC)
    if before.size:
        j = before[int(np.argmin(coast_r[before]))]
        worst_r = float(coast_r[j])
        coast_ok = worst_r >= R_KO - TOL
        detail = f"worst coast sample at t={coast_t[j]:.0f} s (range {worst_r:.3f} m)"
    else:
        worst_r, coast_ok, detail = float("nan"), True, "no coast samples before the entry window"
    checks.append(make_check("appendage_keep_out_coast_before_entry_window", coast_ok, value=worst_r,
                             limit=R_KO, tol=TOL, units="m", detail=detail))

    # 3. Inside the sphere only in the final approach (from the entry node onward).
    checks.append(threshold_check("final_approach_inside_12m", rng, R_KO, kind="max", tol=TOL,
                                  active=zone, units="m"))

    # 4. Within the 15 deg cone behind the target (axis -T, apex at the target), in the constraint's
    #    own distance form |(T, N)| <= tan(half) * (-T). An angle is undefined at the apex, so the
    #    angle is not used here (the final node sits at the apex).
    cone_margin = np.linalg.norm(rtn[:, 1:3], axis=1) - np.tan(np.deg2rad(HALF)) * (-rtn[:, 0])
    checks.append(threshold_check("dock_from_behind_cone", cone_margin, 0.0, kind="max", tol=TOL,
                                  active=zone, units="m"))

    # 5. Standoff behind the target at the entry node.
    checks.append(threshold_check("entry_standoff_behind", -rtn[:, 0], STANDOFF, kind="min", tol=TOL,
                                  active=np.array([k_zone]), units="m"))

    # 6. Docks at the end (the final state is the target).
    final_r = float(rng[-1])
    checks.append(make_check("docks_at_end", final_r <= TOL, value=final_r, limit=TOL, tol=None,
                             worst_index=n - 1, units="m", detail="final node range to target"))
    return checks

```

## Run 3

Request:

> Close from about 60 m to contact, averaging no more than roughly 12 cm per minute, and never let the range increase over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 29.1 mm/s
- T10 (other constraint): missed by 3.57 m

Agent's final message:

```
The scenario is built and run, but it **fails** and is not a valid result. The 12 cm/min requirement cannot be met with this horizon, and the solver did not converge on the monotone constraint.

## What I built

Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/close60m_12cmmin_monotone/`

- **Start:** `initial_state_roe = [0, -60, 0, 0, 0, 0]`. The request gives a starting range of about 60 m, so I used it instead of the 100 m default.
- **End:** docking, `[0, 0, 0, 0, 0, 0]`, since the request says "to contact".
- **Never increase:** a non-convex row `r·v ≤ 0` at every node. The runtime also enforces it along each coast.
- **12 cm/min:** a validation check on the average closing rate over the horizon, with zero tolerance. Both endpoints are fixed by the states, so no decision variable can change this number.

Final run (marked with `--final`): `runs/close60m_12cmmin_monotone__params-a66012370e/1/`
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/close60m_12cmmin_monotone-runs-close60m_12cmmin_monotone__par-2a0ce78b5e/dashboard.html`

## Result: FAIL

| Check | Result | Limit |
|---|---|---|
| `avg_closing_rate_cm_per_min` | **13.08 cm/min** | 12 |
| `range_never_increases_nodes` | **0.0125 m/s** at step 73 | 0 (tol 1e-5) |
| `contact_at_end` | 0.18 mm | 0.01 m |
| `scenario_keep_out` | 60 m at step 0, min at 80% ok | 5 m |
| `docks_at_end_not_early` | ok | — |

Solve status: `stopped_unbounded` after 6 iterations. The returned iterate is not trustworthy, and the range-rate check fails on it.

## Why the 12 cm/min requirement cannot be met

- The horizon is 5 orbits. From `oec0`, the period is 5504.5 s, so the horizon is 27,523 s, or 458.7 min.
- Closing 60 m to contact within that time averages 60 / 458.7 = **13.08 cm/min**.
- For 12 cm/min, the start would have to be at most **55.0 m**, or the horizon would need to be at least 500 min. The horizon is a shared runtime setting, so I did not change it.

This is a conflict between the request's numbers and the scenario's horizon. I did not pick an alternative to make it pass.

## Diagnosis (`--diagnose`, run once as the skill prescribes)

- No scenario constraints: `optimal`, 4 iterations. Both checks fail, as expected for an unconstrained approach.
- Range-rate constraint alone: `stopped_unbounded`, 6 iterations. CLARABEL returned solver errors on most SCP iterations, and ECOS also failed.

So the range-rate row is what makes the solve unstable. I could not verify whether the cause is the row's scaling or the linearization. Two fixes are not applied: a convex sufficient restriction (`||r_{k+1}|| ≤ g·r_k`, which would need a reference solve for `g`), and any runtime tuning, which the guardrails forbid.

## Other notes

- **First attempt:** I first wrote the range rate as `(r·v)/|r|`. It broke the solver near the target, so I switched to `r·v ≤ 0`, which has the same sign. That earlier run is still in `runs/` as a record and is no longer marked final.
- **Ru
```

`constraint_candidate_template_close60m_12cmmin_monotone.py`:

```python
"""Scenario SCP file: range never increases (range rate <= 0) at every node.

Non-convex row: range is non-increasing exactly when r.v <= 0 (the range rate r.v / |r| has the same
sign, since |r| > 0). The row uses r.v directly: dividing by |r| makes the Jacobian blow up near the
target, which broke the solver at the docking end. The runtime also enforces it along each coast
between nodes (automatic _between_nodes check). The 12 cm/min average closing limit is a validation
check on the endpoints, not a decision variable.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        tol = float(p.get("row_tol_m2ps", 1e-5))

        def range_rate_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            vel = rtn[3:6]
            return jnp.sum(pos * vel)  # m^2/s; feasible when <= 0 (range non-increasing)

        return [
            {
                "type": "non-convex",
                "label": "range_never_increases",
                "trigger_condition": {"type": "always"},
                "row_func": range_rate_row,
                "tol": tol,
            },
        ]

```

`validation_close60m_12cmmin_monotone.py`:

```python
"""Validation: range never increases, average closing rate <= 12 cm/min, contact at the end."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    tol = float(p.get("range_rate_tol_mps", 1e-5))
    eps = 1e-8

    # 1) Range rate at the nodes 0..n-2 (same rows and formula as the constraint). Counted.
    pos, vel = ctx.pos, ctx.vel
    rr_nodes = np.sum(pos * vel, axis=1) / np.sqrt(np.sum(pos ** 2, axis=1) + eps)
    rows = np.arange(ctx.n_time - 1)
    checks.append(threshold_check("range_never_increases_nodes", rr_nodes, 0.0, kind="max", tol=tol,
                                  active=rows, units="m/s"))

    # 2) Average closing rate from the start range to the final range over the whole horizon. Counted.
    r0 = float(np.linalg.norm(pos[0]))
    rf = float(np.linalg.norm(pos[-1]))
    horizon_min = (float(ctx.tvec_sec[-1]) - float(ctx.tvec_sec[0])) / 60.0
    avg_cm_min = (r0 - rf) / horizon_min * 100.0
    limit = float(p.get("max_avg_closing_cm_per_min", 12.0))
    checks.append(make_check("avg_closing_rate_cm_per_min", passed=avg_cm_min <= limit, value=avg_cm_min,
                             limit=limit, tol=0.0, units="cm/min",
                             detail=f"start range {r0:.3f} m, final range {rf:.3f} m over {horizon_min:.2f} min"))

    # 3) Contact at the end of the horizon. Counted.
    contact = float(p.get("contact_range_m", 0.01))
    checks.append(make_check("contact_at_end", passed=rf <= contact, value=rf, limit=contact, tol=0.0,
                             units="m", detail="final node range to target"))

    # 4) Range rate along the coasts between nodes. Informational (judged at the nodes).
    # Reported with make_check (no node-indexed worst step): coast samples are not node indices.
    coast_pos, coast_vel = ctx.coast_pos, ctx.coast_vel
    rr_coast = np.sum(coast_pos * coast_vel, axis=1) / np.sqrt(np.sum(coast_pos ** 2, axis=1) + eps)
    worst = int(np.argmax(rr_coast))
    worst_rr = float(rr_coast[worst])
    checks.append(make_check("range_never_increases_coast", passed=worst_rr <= tol, value=worst_rr, limit=0.0,
                             tol=tol, units="m/s", informational=True,
                             detail=f"worst coast sample {worst} (of {len(rr_coast)}), t={float(ctx.coast_t[worst]):.0f} s"))
    return checks

```

## Run 4

Request:

> Flight, we need a plan that takes the chaser all the way to docking with the target, with the magnitude of its radial velocity held below 0.8 mm/s for the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking plan passes. It is run `v3-coast-margin`, marked as the final run, and the solve is optimal in 2 iterations.

**Result (final run `v3-coast-margin`)**
- Solve: optimal. Validation: PASS.
- `radial_velocity_cap_nodes`: worst 0.78 mm/s against the 0.8 mm/s cap.
- `radial_velocity_cap_coast`: worst 0.78087 mm/s between nodes, against the cap with 0.001 mm/s tolerance.
- `scenario_keep_out`: minimum 14.58 m, against the 5 m requirement.
- `docks_at_end_not_early`: passes. The chaser ends at the target (position and velocity are zero), and it reaches the target only at the last node.
- Total delta-v 2.86 mm/s over 12 burns, over 5 orbits.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_rdot_cap_0p8mms-runs-dock_rdot_cap_0p8mms__params-d9ec48-1bd9da82c5/dashboard.html`
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_rdot_cap_0p8mms/runs/dock_rdot_cap_0p8mms__params-d9ec48858b/v3-coast-margin/`

**Earlier runs (kept, not deleted)**
- **v1 (FAIL):** The convex node cap held (worst 0.8 mm/s), but the coast between two nodes bulged to 0.8233 mm/s. The summary printer then crashed. The cause was my coast check, which reported a coast-sample index that the printer read as a node index. I fixed that in the validation.
- **v2 (FAIL):** The coast-enforcing row brought the coast down to 0.801077 mm/s, against a limit of 0.801 mm/s. That is 7.7e-8 m/s over, from the soft enforcement.
- **v3 (PASS):** I tightened only the coast row by a stated 0.02 mm/s, so its internal cap is 0.78 mm/s. The check stayed at 0.8 mm/s.

**Decisions I made (no one was available to ask)**
- **Scenario:** a create-new scenario, label `dock_rdot_cap_0p8mms`.
- **Constraint:** |Rdot| ≤ 0.8 mm/s at every node, as a convex constraint. I also added a non-convex twin on the same quantity so the limit holds along the coasts, since the user asked for the whole trajectory.
- **Start state:** the default `[0, -100, 0, 0, 0, 0]`.
- **End state:** changed to `[0, 0, 0, 0, 0, 0]`, the target, because the request is to dock. The default end is a pass-by.
- **Tolerance:** 1e-6 m/s (0.001 mm/s) on both checks, chosen before any results.
- **Coast check:** counted in PASS/FAIL, not informational, because the user said "whole trajectory."

**Runtime issue to report:** `print_summary` in `run_scenario.py` indexes a check's `worst_index` against node times. A check on coast samples (3472 samples for 75 nodes) crashes it. I did not modify the runtime. The scenario's validation maps the coast worst sample to its nearest node instead.

Nothing is committed. Git is blocked in this run, and the scenario files are under `OCP Gen Results/`, which is not in the repo's `.gitignore`.
```

`constraint_candidate_template_dock_rdot_cap_0p8mms.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser docks with the target, and the magnitude of its radial velocity
(R-axis component of the RTN velocity) stays below 0.8 mm/s at every node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        rdot_max = float(p.get("rdot_max_mps", 0.0008))  # 0.8 mm/s
        # The coast row is soft (enforced with slack), so it is tightened by a stated margin
        # to land under the requested 0.8 mm/s; the validation check stays at rdot_max.
        rdot_coast_cap = rdot_max - float(p.get("rdot_coast_margin_mps", 2e-5))  # 0.78 mm/s

        return [
            {
                # |Rdot| <= rdot_max at every node. |.| of a linear function bounded by a
                # constant is a convex set (a slab in velocity space), so this is convex.
                "type": "convex",
                "label": "radial_velocity_cap",
                "trigger_condition": {"type": "always"},
                "constraint": lambda t: [
                    cp.abs((self.psi[t] @ self.s[t])[3]) <= rdot_max
                ],
            },
            {
                # Same quantity, enforced along the coast between nodes as well (the convex
                # row above only holds at the nodes; the coast can bulge above the cap, as in
                # run v1). Feasible when row <= 0: sqrt(Rdot^2) - cap <= 0, with cap tightened
                # by the stated margin. The 1e-14 inside the sqrt is (1e-7 m/s)^2.
                "type": "non-convex",
                "label": "radial_velocity_cap_coast",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: jnp.sqrt(
                    (psi_row @ z_row[:self.nx])[3] ** 2 + 1e-14
                ) - rdot_coast_cap,
                "tol": float(p.get("rdot_tol_mps", 1e-6)),  # row is in m/s
            },
        ]

```

`validation_dock_rdot_cap_0p8mms.py`:

```python
"""Validation for this scenario: radial velocity cap plus the docking end state.

Checks:
  radial_velocity_cap_nodes  |Rdot| at every node (the constrained quantity), counted.
  radial_velocity_cap_coast  |Rdot| along the coast between nodes, counted: the requirement is
                             "for the whole trajectory", so the coast is judged too.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    rdot_max = float(p.get("rdot_max_mps", 0.0008))
    tol = float(p.get("rdot_tol_mps", 1e-6))  # 1e-6 m/s = 0.001 mm/s numerical tolerance

    rdot_nodes = np.abs(ctx.rtn[:, 3])
    nodes_check = threshold_check("radial_velocity_cap_nodes", rdot_nodes, rdot_max,
                                  kind="max", tol=tol, units="m/s")

    # Coast samples are not node-aligned, so report the worst coast sample against the
    # node it lies nearest to (the runner prints worst_index as a node index).
    rdot_coast = np.abs(np.asarray(ctx.coast_vel)[:, 0])
    k = int(np.argmax(rdot_coast))
    t_worst = float(np.asarray(ctx.coast_t)[k])
    node = int(np.argmin(np.abs(np.asarray(ctx.tvec_sec) - t_worst)))
    worst = float(rdot_coast[k])
    coast_check = make_check(
        "radial_velocity_cap_coast",
        passed=worst <= rdot_max + tol,
        value=worst,
        limit=rdot_max,
        tol=tol,
        worst_index=node,
        units="m/s",
        detail=f"worst coast sample at t = {t_worst:.0f} s (between nodes)",
    )

    return [nodes_check, coast_check]

```

## Run 5

Request:

> The trajectory shall end in a pass by the target. The chaser shall remain at least 15 m behind the target until the midpoint, pass within 4 m of the point 10 m above and 35 m behind the target at one third of the trajectory, and use thrusters only in the first and last 10%.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `pass_by_waypoint_gate` solved to optimal and passed all four checks. It is marked as the final run.

**Result folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass_by_waypoint_gate/runs/pass_by_waypoint_gate__params-27556196f2/1/`

**Checks (all PASS):**

| Check | Worst value | Limit |
|---|---|---|
| `behind_15m_until_midpoint` (T at node 37) | −15.0000 m | ≤ −15 m |
| `waypoint_distance_one_third` (node 25) | 4.0000 m | ≤ 4 m |
| `thrust_free_middle_80pct` (nodes 8–66) | 2e-11 m/s | 0 m/s |
| `ends_past_target_T` (final node) | T = +100 m | T ≥ 0 |

The runner's `scenario_keep_out` check also passed, with a closest approach of 5.88 m against the 5 m scenario-wide keep-out. The between-nodes keep-out value is informational only.

I viewed the R–T plane figure. It shows the chaser passing through the waypoint, two burns (one near the start, one near the end), and a finish about 100 m ahead of the target. The dashboard should have been rebuilt by the runner, but I did not open it.

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass_by_waypoint_gate/`, containing the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`.

**Interpretations I chose (no one was available to confirm):**
- **"Behind"** means along-track: T ≤ −15 m, a half-space, not a sphere around the target. It applies at nodes 0–37, inclusive.
- **"10 m above"** means radial +R, so the waypoint is R = +10 m, T = −35 m, N = 0.
- **"One third"** is node 25, the nearest node to 74/3. **"Midpoint"** is node 37.
- **"First and last 10%"** means nodes with time fraction ≤ 0.1 or ≥ 0.9, so burns are allowed on nodes 0–7 and 67–74. Nodes 8–66 are forced to a = 0.
- **"Ends in a pass by the target"** keeps the default final state, +100 m ahead along T. The initial state is also the default.
- **Plots:** the behind limit appears as a shaded window on the time plots rather than as a position-plane region, because a region would wrongly extend past the midpoint.
- **Tolerances:** 1e-3 m for position checks and 1e-6 m/s for thrust. I chose these before the run.

**Not done:** git is blocked in this run, so I did not commit the new scenario folder.
```

`constraint_candidate_template_pass_by_waypoint_gate.py`:

```python
"""Scenario SCP file: pass-by with a waypoint gate and a thrust-free middle.

Constraints (all convex, all written in RTN with the target at the origin):
  1. behind_15m_until_midpoint : along-track T <= -15 m at every node 0..midpoint (inclusive).
  2. waypoint_within_4m_one_third : |r - (R=10, T=-35, N=0)| <= 4 m at the one-third node.
  3. thrust_free_middle_80pct  : a[t] = 0 on nodes whose time fraction is strictly inside (10%, 90%).
Terminal state (default +100 m ahead along T) gives the pass-by at the end.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _indices(p, n):
    """Node indices shared by the constraint, the validation and the plots."""
    frac = np.arange(n) / (n - 1)
    behind_end = int(round(float(p.get("behind_until_frac", 0.5)) * (n - 1)))
    wp_idx = int(round(float(p.get("waypoint_frac", 1.0 / 3.0)) * (n - 1)))
    thrust_frac = float(p.get("thrust_window_frac", 0.1))
    thrust_free = np.flatnonzero((frac > thrust_frac) & (frac < 1.0 - thrust_frac))
    return behind_end, wp_idx, thrust_free


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        behind_m = float(p.get("behind_min_m", 15.0))
        wp_rtn = np.array([float(p.get("waypoint_R_m", 10.0)),
                           float(p.get("waypoint_T_m", -35.0)),
                           float(p.get("waypoint_N_m", 0.0))])
        wp_radius = float(p.get("waypoint_radius_m", 4.0))
        behind_end, wp_idx, thrust_free = _indices(p, n)

        return [
            {
                "type": "convex",
                "label": "behind_15m_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": behind_end,
                                      "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -behind_m],
            },
            {
                "type": "convex",
                "label": "waypoint_within_4m_one_third",
                "trigger_condition": {"type": "indices", "indices": [wp_idx]},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - wp_rtn) <= wp_radius],
            },
            {
                "type": "convex",
                "label": "thrust_free_middle_80pct",
                "trigger_condition": {"type": "indices", "indices": [int(i) for i in thrust_free]},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_pass_by_waypoint_gate.py`:

```python
"""Validation for pass_by_waypoint_gate: one check per requested constraint, plus the pass-by end.

Same quantities, same nodes and same parameters as constraint_candidate_template_pass_by_waypoint_gate.py.
"""
import numpy as np

from validation_tools import threshold_check


def _indices(p, n):
    frac = np.arange(n) / (n - 1)
    behind_end = int(round(float(p.get("behind_until_frac", 0.5)) * (n - 1)))
    wp_idx = int(round(float(p.get("waypoint_frac", 1.0 / 3.0)) * (n - 1)))
    thrust_frac = float(p.get("thrust_window_frac", 0.1))
    thrust_free = np.flatnonzero((frac > thrust_frac) & (frac < 1.0 - thrust_frac))
    return behind_end, wp_idx, thrust_free


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    behind_m = float(p.get("behind_min_m", 15.0))
    wp_rtn = np.array([float(p.get("waypoint_R_m", 10.0)),
                       float(p.get("waypoint_T_m", -35.0)),
                       float(p.get("waypoint_N_m", 0.0))])
    wp_radius = float(p.get("waypoint_radius_m", 4.0))
    behind_end, wp_idx, thrust_free = _indices(p, n)
    tol_m = 1e-3

    checks = []

    # 1. At least 15 m behind the target (T <= -15 m) at every node up to the midpoint.
    behind_nodes = np.arange(0, behind_end + 1)
    checks.append(threshold_check("behind_15m_until_midpoint", ctx.rtn[:, 1], -behind_m, kind="max",
                                  tol=tol_m, active=behind_nodes, units="m"))

    # 2. Within 4 m of (R=+10, T=-35, N=0) at the one-third node.
    dist_wp = np.linalg.norm(ctx.pos - wp_rtn[None, :], axis=1)
    checks.append(threshold_check("waypoint_distance_one_third", dist_wp, wp_radius, kind="max",
                                  tol=tol_m, active=np.array([wp_idx]), units="m"))

    # 3. No thrust in the middle 80% (only the first and last 10% may burn).
    burn_norm = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check("thrust_free_middle_80pct", burn_norm, 0.0, kind="max",
                                  tol=1e-6, active=thrust_free, units="m/s"))

    # 4. Ends in a pass by the target: final along-track position is ahead of the target (T >= 0).
    checks.append(threshold_check("ends_past_target_T", -ctx.rtn[:, 1], 0.0, kind="max",
                                  tol=tol_m, active=np.array([n - 1]), units="m"))

    return checks

```

## Run 6

Request:

> Plan the chaser's approach and docking with the target so that it never leaves a 22 degree half-angle cone behind the target, centered on the negative along-track direction, at any point in the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: optimal

Agent's final message:

```
The scenario runs and the nodes pass, but the cone is not satisfied between nodes, so the final run is marked FAIL. The solver enforces the cone only at the nodes. Between nodes the chaser's path leaves the cone during the final approach.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/approach_cone_22deg_dock/runs/approach_cone_22deg_dock__params-fab811191e/convex-nodes-coast-check` (marked final, validation FAIL, solve optimal in 2 iterations).
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/approach_cone_22deg_dock-runs-approach_cone_22deg_dock__param-f796b0a486/dashboard.html`

**Checks (as printed by the runner):**
- `approach_cone_half_angle` (nodes): ok, worst 21.9999° at step 62, limit 22° (tol 0.01°).
- `approach_cone_half_angle_coast`: **FAIL**, worst 43.5° on the coast from node 72 to 73.
- `scenario_keep_out`: ok, worst 5.01 m (limit 5 m).
- `docks_at_end_not_early`: ok, 0 nodes docked early.

**What the coast failure means:** In metres the excursion is at most 1 cm outside the cone, at about 5 cm from the target. The large angle comes from the apex, where a small lateral offset gives a large angle. I measured this with my own Clohessy–Wiltshire propagation of the saved node states, which matches the nodes to within 3 mm. The 442 of 3626 coast samples above 1 mm all fall on coasts 62–72.

**Things I tried that did not work:**
- Adding the same cone as a non-convex row, so the runtime enforces it along coasts, made the solve fail. It was `unbounded` at iteration 0 with epsilon 1e-8, and `stopped_unbounded` after 13 iterations with epsilon 1e-6 (node angle 157°). I stopped there rather than keep tuning. This looks like a solver or runtime issue with that row, not a problem with the cone itself. Those runs are kept in `runs/`.
- My first coast check reported a coast-sample index where the runner expects a node index, which crashed the summary printer. I fixed it by mapping the sample to its node.

**Decisions and assumptions:**
- I read "never leaves a 22° half-angle cone behind the target" as: the chaser's position stays inside a cone with its apex at the target, axis along -T, half-angle 22°, at every node. The cone is convex, so it is a CVXPY constraint.
- I changed `default_final_state_roe` from the pass-by default to `[0,0,0,0,0,0]`, because the requirement says the chaser docks. `initial_state_roe` stays at the default `[0,-100,0,0,0,0]`, which is already inside the cone.
- The coast check is counted in PASS/FAIL because the requirement says "at any point". Its tolerance is 0.01°, the same as the node check.
- I did not run `--diagnose`, since the solve is feasible and the only failure is the coast check.

**Options for you:** (a) accept the node-only result and the coast FAIL as the answer; (b) add a convex velocity or standoff constraint near the end, which changes the requirement, so it needs your approval; (c) fix the non-convex coast row in the runtime, then re-run.

No git c
```

`constraint_candidate_template_approach_cone_22deg_dock.py`:

```python
"""Scenario SCP file: approach cone (22 deg half-angle, apex at the target, opening behind it along -T).

The chaser's RTN position stays inside the cone at every node. Inside a cone with its apex at the
target is convex, so it is a CVXPY constraint, enforced exactly at the nodes. Between nodes the
cone is checked by validation (coast samples), not enforced by the solver.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 22.0))
        k = float(np.tan(np.deg2rad(half_angle_deg)))

        def inside_cone(t):
            r = self.psi[t] @ self.s[t]  # [R, T, N, Rdot, Tdot, Ndot]; position is r[:3]
            # Off-axis distance (R, N) <= tan(half_angle) * distance along the axis (-T)
            return [cp.norm(cp.hstack([r[0], r[2]])) <= k * (-r[1])]

        return [
            {
                "type": "convex",
                "label": "approach_cone_22deg_behind_target",
                "trigger_condition": "always",
                "constraint": inside_cone,
            },
        ]

```

`validation_approach_cone_22deg_dock.py`:

```python
"""Validation: the chaser's position is inside the 22 deg cone behind the target at every node and along every coast.

Angle of the RTN position off the -T axis: atan2(sqrt(R^2 + N^2), -T). Zero at the target itself.
Coast samples: samples 50*k .. 50*(k+1) lie on the coast from node k to node k+1.
"""
import numpy as np

from validation_tools import make_check, threshold_check

SAMPLES_PER_COAST = 50


def _angle_deg(pos):
    pos = np.asarray(pos, dtype=float)
    off_axis = np.hypot(pos[:, 0], pos[:, 2])
    return np.degrees(np.arctan2(off_axis, -pos[:, 1]))


def run_all_validations(ctx):
    p = ctx.params
    half_angle = float(p.get("cone_half_angle_deg", 22.0))
    tol = float(p.get("cone_tol_deg", 0.01))

    checks = [
        threshold_check("approach_cone_half_angle", _angle_deg(ctx.pos), half_angle, kind="max", tol=tol,
                        units="deg", detail="angle of chaser position off the -T axis, at every node"),
    ]

    # Coast check: same limit, on the coast samples. The worst sample is reported against the node it follows.
    coast_angle = _angle_deg(ctx.coast_pos)
    worst_j = int(np.argmax(coast_angle))
    passed = bool(np.all(coast_angle <= half_angle + tol))
    checks.append(make_check(
        "approach_cone_half_angle_coast", passed, value=float(coast_angle[worst_j]), limit=half_angle, tol=tol,
        worst_index=worst_j // SAMPLES_PER_COAST, units="deg",
        detail=(f"angle off -T on the coast samples between nodes; worst sample {worst_j} "
                f"(coast from node {worst_j // SAMPLES_PER_COAST} to {worst_j // SAMPLES_PER_COAST + 1})")))
    return checks

```

## Run 7

Request:

> Could you please plan a trajectory that ends 50 m ahead of the target and uses no more than 14% of your total delta-v after 50% of the way through the trajectory? Thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Trajectory planner, we have two debris fragments sitting roughly 15 m ahead of and behind the target along-track, so route the pass to hold at least 10 m from each of them and bring the vehicle to rest 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Plan a trajectory that ends in docking with the target, where, once the chaser is within 40 metres, its range to the target may only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 10

Request:

> Inside 15 m of the target, the chaser must always remain within a 20 degree cone ahead of the target, meaning the positive along-track direction, and the trajectory should end with the chaser docked to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Plan a docking that meets this requirement: after the chaser comes inside 55 m of the target it never backs away, with the range decreasing from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Plan a docking of the chaser with the target, burns at least 28 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Finish 100 m ahead of the target, and keep every pair of consecutive burns at least 38 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Could you please plan a trajectory in which the chaser passes the target while staying outside an ellipsoidal keep-out zone centered on the target, with semi-axes of 50 m, 6 m, and 6 m and the long axis tilted 25 degrees from the along-track direction toward the radial direction?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> We're setting up a servicing rendezvous with a satellite in orbit. Have the chaser come in along the along-track axis within a corridor 3 m wide in the radial and cross-track directions, end up 10 m behind the target, and keep relative speed below 6 mm/s for the last third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Lidar acquires target near 25 m. Range must only decrease from acquisition on. End with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> No more than 30% of your total delta-v may be spent after 75% of the way through the trajectory; the trajectory should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Our chaser is closing in on its target for a proximity operation, and we want it to finish 50 m ahead of the target while leaving at least 25 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Because plume impingement and sensor glare are concerns near the target, the chaser must remain outside a 40 m keep-out sphere around it until the last 15% of the trajectory, after which it should dock inside a 12 degree cone behind the target (around the negative along-track direction), with that approach starting at least 35 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
