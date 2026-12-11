# Report

1 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> The chaser is on a close-proximity pass of the target and has a tight early fuel allowance, so plan a fly-by that uses at most 1.4 mm/s of total delta-v across the first half of the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T08 (delta-v budget): missed by 0.62 mm/s

Agent's final message:

```
The fly-by scenario solved to optimal and passes validation. Its one requirement check uses the full 1.4 mm/s budget: the first-half burns total 0.0014 m/s, at the limit. The solver put all of it into a single 1.4 mm/s burn at node 0.

**Scenario:** `flyby_early_dv_budget`, created as a new scenario (no source to clone). Files are in `OCP Gen Results/rpod-constraint-integration/scenarios/flyby_early_dv_budget/`.

**Constraint:** the sum of burn magnitudes over nodes 0–36 is at most `early_dv_budget_mps = 0.0014` m/s. It is convex and attached once to node 0 as a single row over the window. Node 0 is an arbitrary trigger for a sum constraint, not a physical point.

**Validation:** recomputed from the saved actions with a 1e-6 m/s tolerance. Result: `early_dv_total_first_half` is 0.0014 m/s against a 0.0014 limit, PASS.

**Other checks (all PASS):**
- `scenario_keep_out` (scenario-wide, 5 m until 80% of the trajectory): closest approach 11.1 m at step 49.
- The whole-trajectory delta-v of 7.9 mm/s is informational only.

**Assumptions and choices:**
- **Mode:** create-new, with a new label.
- **"First half":** burns at nodes 0–36, before the midpoint of the 75-node horizon (node 37).
- **Start and end states:** I kept the defaults: start 100 m behind the target, end 100 m ahead as a pass-by. The request is a fly-by and the defaults already describe one, so I did not change them.
- **Tolerance:** 1e-6 m/s, which is numerical slack, not a loosened requirement.
- **Final run:** `runs/.../1`, marked with `--final`. Its dashboard is under `OCP Gen Results/rpod-constraint-integration/dashboards/`.

The run emitted many `Segoe UI` font warnings. They come from the plotting environment and did not affect the result. I did not use git in this session.
```

`constraint_candidate_template_flyby_early_dv_budget.py`:

```python
"""Scenario SCP file: fly-by with an early delta-v budget.

Mode: create-new (no source scenario).

Constraint (convex, enforced exactly):
    sum_{t=0..E} ||a[t]||  <=  B        with B = early_dv_budget_mps (m/s), E = early_dv_window_end_idx
The burns at nodes 0..E are the burns in the first half of the trajectory (the horizon has 75 nodes,
so the midpoint is node 37 and E = 36). a[t] is the RTN impulsive delta-v in m/s.

Attached once, to node 0, as a single constraint whose sum runs over all window nodes (the constraint
is a sum over nodes, so it is one row rather than one row per node).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = float(p.get("early_dv_budget_mps", 1.4e-3))
        end = int(p.get("early_dv_window_end_idx", 36))
        window_nodes = list(range(0, end + 1))
        return [
            {
                "type": "convex",
                "label": "early_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [sum(cp.norm(self.a[i]) for i in window_nodes) <= budget],
            },
        ]

```

`validation_flyby_early_dv_budget.py`:

```python
"""Validation for flyby_early_dv_budget: total delta-v over the first-half burns stays within budget.

Computed independently from the saved actions (ctx.a, physical m/s): the magnitude of each node's burn,
summed over nodes 0..E. Tolerance: 1e-6 m/s (0.001 mm/s), numerical slack on the solver's values.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    budget = float(p.get("early_dv_budget_mps", 1.4e-3))
    end = int(p.get("early_dv_window_end_idx", 36))
    tol = 1e-6  # m/s

    burn_mag = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    window = burn_mag[: end + 1]
    total = float(window.sum())
    k_max = int(np.argmax(window))
    passed = total <= budget + tol

    checks = [
        make_check(
            "early_dv_total_first_half",
            passed,
            value=total,
            limit=budget,
            tol=tol,
            units="m/s",
            detail=(f"sum of |dv| over nodes 0..{end} (first half); largest single burn "
                    f"{window[k_max] * 1e3:.4g} mm/s at node {k_max}"),
        ),
        make_check(
            "dv_total_whole_trajectory",
            True,
            value=float(burn_mag.sum()),
            units="m/s",
            detail="total delta-v over all nodes (informational)",
            informational=True,
        ),
    ]
    return checks

```

## Run 2

Request:

> Keep the radial and cross-track offsets within 0.75 m of the along-track axis whenever the chaser is within 20 m of the target, and bring the chaser in to dock with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
**Result: PASS.** The final run is `tube20m_behind_dock__params-f9b5604294/entry52`, solve `optimal` (5 iterations), validation PASS. It is marked final in `final_run.json`.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tube20m_behind_dock-runs-tube20m_behind_dock__params-f9b5604294-entry52/dashboard.html`

**Checks (all counted, tolerance 1 mm on each):**
- `lateral_offset_in_zone`: worst 0.75 m at step 63 (limit 0.75) — ok, at the limit within tolerance
- `behind_target_in_zone`: worst −2.6e-6 m at step 73 (limit 0) — ok
- `outside_zone_before_entry`: worst 20 m at step 51 (limit 20) — ok
- `inside_zone_from_entry`: worst 19.35 m at step 52 (limit 20) — ok
- `docked_at_end`: worst 2.8e-6 m at step 74 (limit 0.01) — ok
- `docks_at_end_not_early`: 0 early-docked nodes — ok
- `scenario_keep_out`: min 13.4 m at step 59 (limit 5) — ok
- Informational: `outside_zone_before_entry_between_nodes` 1.6e-4 (≤ 0, satisfied); `scenario_keep_out_between_nodes` satisfied

**Constraint math (RTN, target at origin, node index t, k0 = 52, end = 74):**
1. Non-convex, t < k0: ‖r_t‖ ≥ 20 m
2. Convex, t ≥ k0: ‖r_t‖ ≤ 20 m
3. Convex, t ≥ k0: |R_t| ≤ 0.75 m and |N_t| ≤ 0.75 m
4. Convex, t ≥ k0: T_t ≤ 0 (behind = −T = index 1)

**Choices I made (unattended, no questions asked):**
- **Split form with k0 = 52.** I took k0 from a tagged baseline solve with the requested constraints switched off (`baseline-no-constraints`). The nominal trajectory first enters 20 m at node 52 (19.94 m) and stays inside; node 51 is at 22.72 m. The split pins the entry there and keeps the chaser inside 20 m from k0 to the end. That is a stronger reading than "whenever within 20 m"; the chaser is not allowed to leave the zone after entry, and it cannot enter earlier or later than k0.
- **Lateral bound as a box.** "Radial and cross-track offsets within 0.75 m" is read as |R| ≤ 0.75 and |N| ≤ 0.75 separately, not a cylinder on √(R²+N²).
- **Docking target.** `default_final_state_roe` changed from the pass-by `[0,100,0,0,0,0]` to `[0,0,0,0,0,0]` because the request is to dock.
- **"From behind" window.** Applied over the zone window (k0 to the end), where the approach happens, not over the whole trajectory.
- **Between-node coverage.** The lateral and behind rows are convex and enforced at nodes only. The lateral offset is therefore judged at nodes, not along the coast between them.

**Validation probe:** before the solve, hand-picked points were classified correctly: a point behind the target passes, a point ahead fails the behind check, and a point with R = 1.0 m fails the lateral check.

**Not checked:** I did not visually inspect the figures. Solver log shows a cvxpy "solution may be inaccurate" warning on the final solve, though the solve status is optimal and the checks pass.

**Other runs (kept, not final):** `baseline-no-constraints` (requested constraints off, validation FAIL as expected, used only to choose k0) and the first `entry52` run folder. The s
```

`constraint_candidate_template_tube20m_behind_dock.py`:

```python
"""Scenario SCP file: lateral tube inside 20 m and docking from behind.

RTN state order (SCENARIO_API): R = index 0 (radial), T = index 1 (along-track),
N = index 2 (normal). behind = -T, so "behind the target" is T <= 0 (index 1).

Split form of "whenever within R_zone of the target, C holds" (learned rule r2):
  entry node k0 is fixed by case_params (zone_entry_idx, chosen from a baseline solve);
  - before k0: range >= R_zone (non-convex keep-out row),
  - from k0 to the end: range <= R_zone (convex keep-in),
  - from k0 to the end: |R| <= lateral, |N| <= lateral, T <= 0 (convex).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not p.get("include_requested_constraints", True):
            return []

        R_ZONE = float(p.get("zone_radius_m", 20.0))
        LAT = float(p.get("lateral_limit_m", 0.75))
        k0 = int(p.get("zone_entry_idx", 1))
        end = self.n_time - 1

        def rtn(t):
            return self.psi[t] @ self.s[t]

        zone = {"type": "time_window_idx", "start": k0, "end": end, "end_inclusive": True}

        candidates = []
        if k0 > 0:
            candidates.append({
                "type": "non-convex",
                "label": "outside_zone_before_entry",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True},
                # feasible when <= 0, i.e. range >= R_ZONE
                "row_func": lambda z_row, psi_row: R_ZONE - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            })
        candidates += [
            {
                "type": "convex",
                "label": "inside_zone_from_entry",
                "trigger_condition": zone,
                "constraint": lambda t: [cp.norm(rtn(t)[:3]) <= R_ZONE],
            },
            {
                "type": "convex",
                "label": "lateral_offset_in_zone",
                "trigger_condition": zone,
                # |R| <= LAT and |N| <= LAT (radial and cross-track offsets)
                "constraint": lambda t: [cp.abs(rtn(t)[0]) <= LAT, cp.abs(rtn(t)[2]) <= LAT],
            },
            {
                "type": "convex",
                "label": "behind_target_in_zone",
                "trigger_condition": zone,
                # behind = -T = index 1 negative, so T <= 0
                "constraint": lambda t: [rtn(t)[1] <= 0.0],
            },
        ]
        return candidates

```

`validation_tube20m_behind_dock.py`:

```python
"""Validation: lateral tube and behind-the-target approach inside the 20 m zone, plus the split's entry rules.

Quantities are computed from named RTN columns of ctx.pos (R = pos[:,0], T = pos[:,1], N = pos[:,2]),
independently of the constraint expressions. Zone nodes are those with range <= zone_radius_m.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    R_ZONE = float(p.get("zone_radius_m", 20.0))
    LAT = float(p.get("lateral_limit_m", 0.75))
    TOL = float(p.get("check_tol_m", 1e-3))
    DOCK = float(p.get("dock_radius_m", 0.01))
    k0 = int(p.get("zone_entry_idx", 1))
    n = int(ctx.n_time)

    pos = np.asarray(ctx.pos, dtype=float)
    R = pos[:, 0]
    T = pos[:, 1]
    N = pos[:, 2]
    rng = np.linalg.norm(pos, axis=1)

    zone = np.where(rng <= R_ZONE)[0]
    checks = []

    if zone.size == 0:
        checks.append(make_check("lateral_offset_in_zone", False, detail="no nodes within the zone radius"))
        checks.append(make_check("behind_target_in_zone", False, detail="no nodes within the zone radius"))
    else:
        lateral = np.maximum(np.abs(R), np.abs(N))  # both |R| and |N| must be <= LAT
        checks.append(threshold_check("lateral_offset_in_zone", lateral, LAT, kind="max", tol=TOL,
                                      active=zone, units="m"))
        checks.append(threshold_check("behind_target_in_zone", T, 0.0, kind="max", tol=TOL,
                                      active=zone, units="m"))

    # Split-form rules for the entry node k0 (this scenario's assumption, see README).
    if k0 > 0:
        checks.append(threshold_check("outside_zone_before_entry", rng, R_ZONE, kind="min", tol=TOL,
                                      active=np.arange(0, k0), units="m"))
    checks.append(threshold_check("inside_zone_from_entry", rng, R_ZONE, kind="max", tol=TOL,
                                  active=np.arange(k0, n), units="m"))

    checks.append(threshold_check("docked_at_end", rng, DOCK, kind="max", tol=TOL,
                                  active=np.array([n - 1]), units="m"))

    return checks

```

## Run 3

Request:

> Thrusters must never fire outside ground contact, and contact happens once per orbit for no more than 12 minutes, centred 15 minutes after each orbit starts. The trajectory has to end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `ground_contact_thrust_gate` solved to optimal on the first iteration and passed validation. I marked that run as final. I did not commit anything; git was blocked for this run.

**Result (run `run1`, final)**

| Check | Result |
|---|---|
| `thrust_outside_ground_contact` | PASS, worst 4.9e-14 m/s (limit 0, tol 1e-6) |
| `contact_once_per_orbit_window` | PASS, 5 of 5 orbits have a contact window, each 12 min, centred 15 min after orbit start |
| `ends_ahead_of_target` | PASS, final RTN = [0.000, 50.000, −0.000] m, zero final velocity |
| `scenario_keep_out` (runtime default) | PASS, closest approach at a node 7.57 m (limit 5 m) |

The only burns are at nodes 2 and 3 (orbit 0, at 12.4 and 18.6 min) and nodes 61 and 62 (orbit 4, at 378.1 and 384.3 min). Total delta-v is 4.7 mm/s. Every burn is inside a contact window, and orbits 1–3 have none.

**Where things are**
- Scenario files: `OCP Gen Results/rpod-constraint-integration/scenarios/ground_contact_thrust_gate/`
- Run folder: `.../runs/ground_contact_thrust_gate__params-88cc79ab1a/run1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ground_contact_thrust_gate-runs-ground_contact_thrust_gate__p-e9eac9cc8b/dashboard.html`

**Decisions I made without asking**
- **"Ahead" means +T**, the along-track velocity direction.
- **Contact window** for orbit k is [k·T + 9 min, k·T + 21 min], where T = 5504.5 s from the runtime's `oec0`. The horizon is 5 orbits.
- **Thrust rule** is a convex constraint `a[t] = 0` on every node outside those windows. Burns happen at nodes, so this is exact.
- **Final state** changed from the pass-by default `[0, 100, 0, 0, 0, 0]` to `[0, 50, 0, 0, 0, 0]`, which gives T = +50 m.
- **Initial state** kept at the default `[0, −100, 0, 0, 0, 0]`, since the request did not give one.
- **Tolerances:** 1e-6 m/s for zero thrust, and 0.5 m on the end position.

**Caveats**
- The contact windows contain only 2 nodes each, except orbit 2 which has 1 (node 32). So the solver's freedom is limited to those nodes.
- The "Segoe UI not found" messages during the run are only font warnings from the plotting code.
```

`constraint_candidate_template_ground_contact_thrust_gate.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Thrusters may fire only during ground contact. Contact is one window per orbit, 12 minutes long
(centred 15 minutes after each orbit starts), i.e. [k*T + 9 min, k*T + 21 min] for k = 0..4.
Impulsive burns happen at nodes, so every node outside a contact window must have a[t] = 0.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        T = float(self.tvec_sec[-1]) / float(p.get("n_orbits", 5))  # orbit period (horizon = n_orbits orbits)
        n_orb = int(p.get("n_orbits", 5))
        centre = float(p.get("contact_centre_min", 15.0)) * 60.0
        half = float(p.get("contact_max_duration_min", 12.0)) * 60.0 / 2.0
        tv = np.asarray(self.tvec_sec, dtype=float)

        in_contact = np.zeros(self.n_time, dtype=bool)
        for k in range(n_orb):
            in_contact |= (tv >= k * T + centre - half) & (tv <= k * T + centre + half)
        no_thrust = [int(i) for i in np.flatnonzero(~in_contact)]

        return [
            {
                # Thruster off outside ground contact: a[t] = 0 at every node not in a contact window.
                "type": "convex",
                "label": "thrust_only_in_ground_contact",
                "trigger_condition": {"type": "indices", "indices": no_thrust},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_ground_contact_thrust_gate.py`:

```python
"""Validation: thrust only in ground contact, and the trajectory ends 50 m ahead of the target.

Contact is evaluated independently of the constraint code: the orbit phase (time modulo the
period, in minutes) must lie within 15 min +/- 6 min.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    tv = np.asarray(ctx.tvec_sec, dtype=float)
    n_orb = int(p.get("n_orbits", 5))
    T = tv[-1] / n_orb
    centre_min = float(p.get("contact_centre_min", 15.0))
    dur_min = float(p.get("contact_max_duration_min", 12.0))
    burn_tol = float(p.get("burn_zero_tol_mps", 1e-6))

    # Orbit phase in minutes, independent form of the contact window.
    phase_min = np.mod(tv, T) / 60.0
    in_contact = np.abs(phase_min - centre_min) <= dur_min / 2.0
    outside = ~in_contact

    mag = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check(
        "thrust_outside_ground_contact", mag, 0.0, kind="max", tol=burn_tol, active=outside, units="m/s",
        detail="delta-v magnitude at nodes outside the ground-contact windows (must be zero)",
    ))

    n_windows = sum(1 for k in range(n_orb) if np.any(in_contact & (tv >= k * T) & (tv < (k + 1) * T)))
    checks.append(make_check(
        "contact_once_per_orbit_window", n_windows == n_orb and dur_min <= 12.0 + 1e-9,
        value=dur_min, limit=12.0, tol=1e-9, units="min",
        detail=f"windows with at least one node: {n_windows} of {n_orb}; window length {dur_min:g} min (max 12 min); "
               f"centred {centre_min:g} min after each orbit start",
    ))

    pos_end = ctx.pos[-1]
    ahead_m = float(p.get("end_ahead_m", 50.0))
    end_tol = float(p.get("end_tol_m", 0.5))
    ok = abs(pos_end[1] - ahead_m) <= end_tol and abs(pos_end[0]) <= end_tol and abs(pos_end[2]) <= end_tol
    checks.append(make_check(
        "ends_ahead_of_target", ok, value=pos_end[1], limit=ahead_m, tol=end_tol, worst_index=ctx.n_time - 1,
        units="m",
        detail=f"final RTN position [R, T, N] = [{pos_end[0]:.3f}, {pos_end[1]:.3f}, {pos_end[2]:.3f}] m; "
               f"requires T = {ahead_m:g} +/- {end_tol:g} m and |R|, |N| <= {end_tol:g} m",
    ))

    return checks

```

## Run 4

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The overtake scenario is written and its final run passes all checks: `overtake_oop_22m`, run `side-plus-n-checkfix`, solve `optimal` (13 iterations), validation PASS.

**Decision you should check:** the requirement says "either side", but the passing run keeps the chaser on the **+N side** (N ≥ 22 m). I made that choice because the either-side form |N| ≥ 22 m is non-convex and the first run failed: the chaser stayed near N = 0 through the middle third (worst |N| 3.86 m at step 37, solver `max_w`). The gradient of |N| vanishes at N = 0, so the linearized solver had no push to leave the plane. The +N side is a convex half-space and solved cleanly. If you want both sides allowed, that needs a different formulation; I did not pursue one.

**Constraint:** for nodes 25 to 50 of 75 (the middle third), N ≥ 22 m. The row is convex, so it is enforced exactly at the nodes but not between them. The coast-between-nodes check was not reported for it, so I did not confirm the coast stays above 22 m.

**Checks on the final run:**
- `out_of_plane_clearance`: worst |N| 22 m at step 50, limit 22 m, tol 1 mm, PASS.
- `out_of_plane_side`: worst +N 22 m at step 50, limit 22 m, tol 1 mm, PASS.
- `overtake_T_sign`: T = −100 m at the start and +100 m at the end, PASS. This check is effectively fixed by the boundary states, not an active constraint.
- `scenario_keep_out`: worst 22.13 m, limit 5 m, PASS.
- `scenario_keep_out_between_nodes`: informational, −17.15, OK.

**Other choices:**
- Start and end states are the defaults, `[0,-100,0,0,0,0]` and `[0,100,0,0,0,0]`.
- Parameters are in `case_params.json`: `min_out_of_plane_m` = 22, `window_start_idx` = 25, `window_end_idx` = 50, `validation_tol_m` = 0.001, `side` = "+N".
- The first run was an either-side non-convex attempt, run `overtake_oop_22m__params-c6eaca62c7/1`, which failed. The second, `side-plus-n`, errored because of a bug in my validator. I fixed the bug and re-ran. All three runs are kept.

**Final run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/overtake_oop_22m/runs/overtake_oop_22m__params-2bf9a4470e/side-plus-n-checkfix/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/overtake_oop_22m-runs-overtake_oop_22m__params-2bf9a4470e-sid-b69fb949d5/dashboard.html`

Files written are in `OCP Gen Results/rpod-constraint-integration/scenarios/overtake_oop_22m/`. I did not use git, and I did not change any shared runtime or template files.
```

`constraint_candidate_template_overtake_oop_22m.py`:

```python
"""Scenario SCP file: out-of-plane clearance during the middle third of an overtake.

RTN state order: R = index 0, T = index 1, N = index 2 (out-of-plane).
Requirement: during the middle third, |N| >= min_out_of_plane_m on either side of the target's orbit plane.
Side: the run uses side "+N" (N >= min_out_of_plane_m, a convex half-space enforced exactly). The
either-side form |N| >= 22 m (non-convex) stalled at N = 0 in the first run, where its gradient vanishes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n_min = float(p.get("min_out_of_plane_m", 22.0))
        w0 = int(p.get("window_start_idx", 25))
        w1 = int(p.get("window_end_idx", 50))
        side = str(p.get("side", "+N"))
        window = {"type": "time_window_idx", "start": w0, "end": w1, "end_inclusive": True}

        if side == "+N":
            # N >= n_min: convex half-space (index 2 = N).
            return [
                {
                    "type": "convex",
                    "label": "out_of_plane_clearance",
                    "trigger_condition": window,
                    "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= n_min],
                },
            ]
        if side == "-N":
            # N <= -n_min: convex half-space (index 2 = N).
            return [
                {
                    "type": "convex",
                    "label": "out_of_plane_clearance",
                    "trigger_condition": window,
                    "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] <= -n_min],
                },
            ]
        raise ValueError(f"side must be '+N' or '-N', got {side!r}")

```

`validation_overtake_oop_22m.py`:

```python
"""Validation for the overtake out-of-plane scenario.

Checks:
  1. out_of_plane_clearance: |N| >= min_out_of_plane_m at every node in the middle third (idx 25..50).
     Computed from the RTN position columns directly (N = pos[:, 2]), not from the constraint expression.
  2. overtake_T_sign: chaser starts behind the target (T < 0) and ends ahead of it (T > 0).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    n_min = float(p.get("min_out_of_plane_m", 22.0))
    tol = float(p.get("validation_tol_m", 1e-3))
    w0 = int(p.get("window_start_idx", 25))
    w1 = int(p.get("window_end_idx", 50))
    window = np.arange(w0, w1 + 1)

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]

    checks.append(threshold_check(
        "out_of_plane_clearance", np.abs(N), n_min, kind="min", tol=tol, active=window, units="m",
        detail=f"|N| >= {n_min:g} m at nodes {w0}..{w1} (middle third)"))

    side = str(p.get("side", "+N"))
    sgn = 1.0 if side == "+N" else -1.0
    side_worst = float(np.min(sgn * N[window]))
    checks.append(threshold_check(
        "out_of_plane_side", -sgn * N, -n_min, kind="max", tol=tol, active=window, units="m",
        detail=f"side {side}: {sgn:+.0f}*N >= {n_min:g} m at nodes {w0}..{w1} (worst {side_worst:.3f} m)"))

    start_T, end_T = float(T[0]), float(T[-1])
    passed = (start_T < 0.0) and (end_T > 0.0)
    checks.append(make_check(
        "overtake_T_sign", passed, value=end_T, limit=0.0, tol=0.0, worst_index=ctx.n_time - 1, units="m",
        detail=f"T starts at {start_T:.3f} m (behind, needs < 0) and ends at {end_T:.3f} m (ahead, needs > 0); R at end {R[-1]:.3f} m"))

    return checks

```

## Run 5

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Keep the chaser inside the target's forward-facing camera view, a 20 degree half-angle cone about the along-track axis ahead of the target, from around 40 m in all the way to docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 7

Request:

> We're staging a close approach in which the chaser needs to end up 50 m ahead of the target, and its thrusters may fire only during the first 9% and the final 9% of the trajectory, with a coast phase in the middle.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Plan a trajectory that ends with the chaser docking with the target. Once the chaser is within 40 metres of the target, its range must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the trajectory shall be no less than 72% of the total delta-v; the trajectory terminates in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Plan a trajectory ending with the chaser docked to the target, where there are at least 65 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 13

Request:

> Could you please plan a trajectory in which the thruster gets at least 28 minutes to cool after each burn before it fires again? I'd like it to end 10 m behind the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Plan the docking so the relative speed is never more than 12 cm/min at any point inside 18 m of range, because of the docking mechanism.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

## Run 15

Request:

> Could you please plan a docking in which the chaser never backs away after it comes inside 55 m of the target, so that the range decreases from each node to the next?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Could you please plan a trajectory that docks with the target and never fires the thrusters while in eclipse? The eclipse lasts 40 minutes and is centred 45 minutes into each orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Never let the delta-v spent from 75% of the trajectory onward go beyond 35% of the delta-v of the whole trajectory, and have the chaser finish 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Because the thruster has to cool down after every burn, it can't fire again for about 65 minutes afterward, so plan the approach around that and finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
