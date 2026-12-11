# Report

0 failed runs and 20 passing runs, 17 of them shown short.

## Run 1

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking scenario `dock_n2_orbit_budget` solved to optimal and passes every check. It is marked as the final run.

**Result:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_n2_orbit_budget/runs/dock_n2_orbit_budget__params-a25c39ace2/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_n2_orbit_budget-runs-dock_n2_orbit_budget__params-a25c39ace2-1/dashboard.html`

Checks as printed:

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `n2_orbit_1` | 0.2 g (step 0) | 0.2 g | ok |
| `n2_orbit_2` | 0.1249 g | 0.2 g | ok |
| `n2_orbit_3` | 5e-8 g | 0.2 g | ok |
| `n2_orbit_4` | 0.1268 g | 0.2 g | ok |
| `n2_orbit_5` | 0.199999 g | 0.2 g | ok |
| `scenario_keep_out` | 13.63 m | ≥ 5 m until 80% | ok |
| `docks_at_end_not_early` | 0 nodes | 0 | ok |

The solve was optimal in one iteration. I checked the saved trajectory directly: the chaser starts at −100 m along-track and ends at the target. Total delta-v is 2.98 mm/s over five orbits, and the largest single burn is 0.915 mm/s at t = 0.

**Decisions I made (no one was available to ask):**
- **Fuel model:** nitrogen per burn is `m·Δv/(Isp·g0)` with m = 150 kg. Since the exact exponential is concave and the mass falls during the burn, this linear form is conservative. The constraint caps the sum of burn norms per orbit at 0.915 mm/s. The validator uses the exact Tsiolkovsky equation with mass tracking.
- **Orbit windows:** fixed windows `[kT, (k+1)T]`, with T = horizon/5. Rolling any-one-orbit windows would be stricter; I did not use them. A node on a shared boundary counts in both neighbouring orbits.
- **End state:** docking, ROE = 0, as requested. The start stays at the default −100 m.
- **Tolerance:** 1e-4 g on the check, about 0.05% of the limit, to cover solver accuracy only.

**Files written** (all in the scenario folder, not yet committed): `case_params.json`, the constraint, validation, plotting and plot-config modules, and `README.md`. The `OCP Gen Results/` tree is untracked. I did not commit anything, and git was blocked in this run anyway.
```

`constraint_candidate_template_dock_n2_orbit_budget.py`:

```python
"""Scenario SCP file: nitrogen budget per orbit (convex), docking end state set in case_params.json.

Fuel model: Tsiolkovsky, dm = m * dv / (Isp * g0) for a burn dv. Mass drops during a burn so the
linear form m0 * dv / (Isp * g0) with m0 = chaser mass at the start is an upper bound on the fuel of
each burn (1 - exp(-x) <= x), so capping the summed burn norms per orbit at the linear budget also caps
the exact nitrogen mass.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

G0 = 9.80665     # m/s^2, standard gravity (Isp definition)
N_ORBITS = 5     # the horizon is five target orbits


def orbit_windows(tvec_sec):
    """Node indices of each orbit k: nodes with k*T <= t <= (k+1)*T, T = tvec[-1]/5 (boundary nodes shared)."""
    tv = np.asarray(tvec_sec, dtype=float)
    period = tv[-1] / N_ORBITS
    eps = 1e-6
    return [np.where((tv >= k * period - eps) & (tv <= (k + 1) * period + eps))[0] for k in range(N_ORBITS)]


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        isp = float(p.get("isp_s", 70.0))
        m0 = float(p.get("chaser_mass_kg", 150.0))
        n2_max_kg = float(p.get("n2_max_per_orbit_g", 0.2)) * 1e-3
        # per-orbit budget on the summed burn norms [m/s] (linear form of the nitrogen limit)
        dv_budget = n2_max_kg * isp * G0 / m0

        cands = []
        for k, idx in enumerate(orbit_windows(self.tvec_sec)):
            if idx.size == 0:
                continue

            def budget(t, idx=idx, dv_budget=dv_budget):
                # one joint constraint over the orbit's burns; the trigger fires once, at the first node of the window
                return [sum(cp.norm(self.a[i]) for i in idx) <= dv_budget]

            cands.append({
                "type": "convex",
                "label": f"n2_orbit_{k + 1}",
                "trigger_condition": {"type": "indices", "indices": [int(idx[0])]},
                "constraint": budget,
            })
        return cands

```

`validation_dock_n2_orbit_budget.py`:

```python
"""Validation: nitrogen used per orbit, exact Tsiolkovsky with mass tracking, against the per-orbit limit."""
import numpy as np

from validation_tools import make_check

G0 = 9.80665
N_ORBITS = 5


def orbit_windows(tvec_sec):
    tv = np.asarray(tvec_sec, dtype=float)
    period = tv[-1] / N_ORBITS
    eps = 1e-6
    return [np.where((tv >= k * period - eps) & (tv <= (k + 1) * period + eps))[0] for k in range(N_ORBITS)]


def nitrogen_per_node_g(a, m0, isp):
    """Mass of nitrogen used by the burn at each node [g], mass decreasing through the burns."""
    dv = np.linalg.norm(np.asarray(a, dtype=float), axis=1)
    mass = m0
    used = np.zeros(dv.size)
    for i in range(dv.size):
        dm = mass * (1.0 - np.exp(-dv[i] / (isp * G0)))
        used[i] = dm
        mass -= dm
    return used * 1e3


def run_all_validations(ctx):
    p = ctx.params
    isp = float(p.get("isp_s", 70.0))
    m0 = float(p.get("chaser_mass_kg", 150.0))
    limit = float(p.get("n2_max_per_orbit_g", 0.2))
    tol = float(p.get("n2_check_tol_g", 1e-4))

    used_g = nitrogen_per_node_g(ctx.a, m0, isp)
    checks = []
    for k, idx in enumerate(orbit_windows(ctx.tvec_sec)):
        total = float(used_g[idx].sum())
        worst = int(idx[np.argmax(used_g[idx])]) if idx.size else None
        checks.append(make_check(
            f"n2_orbit_{k + 1}", total <= limit + tol, value=total, limit=limit, tol=tol,
            worst_index=worst, units="g",
            detail=f"nitrogen used in orbit {k + 1} (nodes {int(idx[0])}..{int(idx[-1])}), limit {limit:g} g per orbit",
        ))
    return checks

```

## Run 2

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The dock-from-behind scenario is written and its final run passes every check: `dock_from_behind_10m`, run `zone-entry-52-lat-margin`, solve `optimal` in 3 iterations, validation PASS.

**Interpretation:** "Last 10 m of range" means every node with range ≤ 10 m. "Lateral offset from the along-track axis" means hypot(R, N). "Dock from behind" means the chaser stays on the −T side (T ≤ 0).

**Final run checks (as printed):**
- `zone_speed_under_10cm_per_min`: worst 1.450 mm/s at step 71, limit 1.667 mm/s (tol 1e-6 m/s), PASS
- `zone_lateral_offset_under_0p5m`: worst 0.49 m at step 63, limit 0.5 m (tol 1e-3 m), PASS
- `zone_approach_from_behind`: worst −6.8e-8 m at step 74, limit 0 (tol 1e-3 m), PASS
- `scenario_keep_out`: worst 6.98 m at step 59, limit 5 m, PASS
- `docks_at_end_not_early`: 0 nodes, PASS
- The two `*_between_nodes` checks are informational and within limit.

**Choices I made, since the batch run had no one to ask:**
- **Disjunction handled by a time split.** The requirement only binds when range ≤ 10 m, so I used a probe run (no constraints) to find the entry node. The probe first drops under 10 m at node 64, which is too late to reach zero at ≤1.67 mm/s by the last node. I chose entry node K = 52 (range ≈ 20 m in the probe).
- **Nodes 0–51:** a non-convex keep-out at 10.5 m (`outside_zone_before_entry`).
- **Nodes 52–74:** speed ≤ 10 cm/min, lateral ≤ 0.49 m, and T ≤ 0, applied at every node from 52 on, whether or not the chaser is inside 10 m. This is stronger than the request.
- **Lateral margin:** the enforced limit is 0.49 m, a 1 cm margin, because the first solve sat exactly at 0.5 m against a "under 0.5 m" request. The validator still checks 0.5 m.
- **Dropped constraint:** an in-10 m ball constraint (`zone_inside_range`) was my own addition. With it, all three solvers returned `unbounded` at iteration 0. `--diagnose` showed removing only that constraint solves and passes every check, so I dropped it. This is a runtime/numerical issue: the speed cap and the ball conflict in the solver, though the physics would allow the approach.
- **Final state:** `default_final_state_roe` is set to zeros (dock with the target), not the pass-by default. Initial state is unchanged at [0, −100, 0, 0, 0, 0].
- **Tolerances:** speed 1e-6 m/s, lateral and behind 1e-3 m, chosen before the results.

**Trajectory check:** T stays negative throughout, so the approach is from behind. The chaser stays at about 0.49 m lateral from node 52 onward, using the allowance fully. It reaches the target at step 73 and sits there at step 74. The speed cap is not the binding constraint (1.45 mm/s peak).

**Run history kept:** `probe-no-constraints` (unconstrained probe), `zone-entry-52` (with the ball, failed: unbounded), `zone-entry-52-no-ball` (passes, lateral exactly 0.5 m), and `zone-entry-52-lat-margin` (final).

**Output:**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind_10m/`
- Final run: `runs/dock_from_behind_10m
```

`constraint_candidate_template_dock_from_behind_10m.py`:

```python
"""Dock-from-behind terminal approach: constraints for this scenario only.

Requirement: over the last ~10 m of range the relative speed stays under 10 cm/min and the lateral
offset from the along-track approach axis stays under 0.5 m.

The disjunction "range > D OR (speed <= v AND lateral <= L)" is conservative-restricted in time (r4):
  - nodes 0 .. K-1: stay outside D + 0.5 m (smooth non-convex keep-out, enforced between nodes too);
  - nodes K .. n-1: slow (speed cap), on the lateral cylinder, and behind the target (T <= 0). The
    speed cap and cylinder are applied at every node from K on, not only inside D (stronger than the
    request; keeps the problem solvable). The "inside D ball" version (zone_inside_range) made the
    solve fail: CLARABEL/ECOS/SCS returned unbounded at iteration 0 (diagnose: removing only that
    constraint solves and passes every check), so it was dropped.
K (zone_entry_idx) is chosen from an unconstrained probe run (range first under 10 m at node 64).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        D = float(p.get("zone_radius_m", 10.0))                       # pre-entry keep-out radius is D + 0.5 m
        V = float(p.get("zone_speed_cm_per_min", 10.0)) / 60.0 / 100.0  # speed limit [m/s]
        L = float(p.get("zone_lateral_max_m", 0.5))                   # lateral offset limit [m]
        Lc = L - float(p.get("zone_lateral_margin_m", 0.01))         # enforced limit: 0.49 m (tighter than the request)
        K = int(p.get("zone_entry_idx", 52))                          # zone enforced from node K on
        last = self.n_time - 1
        win = {"type": "time_window_idx", "start": K, "end": last, "end_inclusive": True}
        pre = {"type": "time_window_idx", "start": 0, "end": K - 1, "end_inclusive": True}
        return [
            {
                "type": "non-convex",
                "label": "outside_zone_before_entry",
                "trigger_condition": pre,
                "row_func": lambda z_row, psi_row: (D + 0.5)
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "zone_speed_cap",
                "trigger_condition": win,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= V],
            },
            {
                "type": "convex",
                "label": "zone_lateral_offset",
                "trigger_condition": win,
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]])) <= Lc
                ],
            },
            {
                "type": "convex",
                "label": "zone_approach_from_behind",
                "trigger_condition": win,
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
        ]

```

`validation_dock_from_behind_10m.py`:

```python
"""Validation: the requirement judged exactly at the nodes, on the nodes inside the 10 m zone."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    D = float(p.get("zone_radius_m", 10.0))
    V = float(p.get("zone_speed_cm_per_min", 10.0)) / 60.0 / 100.0
    L = float(p.get("zone_lateral_max_m", 0.5))

    rng = np.linalg.norm(ctx.pos, axis=1)
    zone = np.flatnonzero(rng <= D)          # nodes within the last 10 m of range
    speed = np.linalg.norm(ctx.vel, axis=1)
    lateral = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])

    return [
        threshold_check("zone_speed_under_10cm_per_min", speed, V, kind="max", tol=1e-6, active=zone,
                        units="m/s", detail=f"nodes with range <= {D:g} m"),
        threshold_check("zone_lateral_offset_under_0p5m", lateral, L, kind="max", tol=1e-3, active=zone,
                        units="m", detail=f"nodes with range <= {D:g} m; lateral = hypot(R, N)"),
        threshold_check("zone_approach_from_behind", ctx.pos[:, 1], 0.0, kind="max", tol=1e-3, active=zone,
                        units="m", detail=f"nodes with range <= {D:g} m; T must be <= 0 (behind)"),
    ]

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `dock_burn_cap_second_half` passes: the solve is optimal and all counted checks pass. It is marked as the final run.

**Scenario:** the chaser starts at `[0, -100, 0, 0, 0, 0]` ROE and must dock at `[0, 0, 0, 0, 0, 0]`. For every node t from 37 to 74, `||a[t]|| <= 0.5 mm/s`, applied to each maneuver separately.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_burn_cap_second_half/runs/dock_burn_cap_second_half__params-08101688df/1/`
- Solver status: `optimal`, 10 SCP iterations.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/master_dashboard.html`

**Checks, as printed in `report.json`:**

| Check | Result | Value | Limit |
|---|---|---|---|
| `second_half_max_burn` | PASS | 0.4997 mm/s (node 73) | 0.5 mm/s (tol 1e-6 m/s) |
| `scenario_keep_out` | PASS | 11.71 m (node 57) | at least 5 m until 80% |
| `docks_at_end_not_early` | PASS | 0 early-docked nodes | 0 |
| `scenario_keep_out_between_nodes` | info | -6.70 | informational only |

The trajectory itself is consistent with the requirement. The range falls from 100 m to 0 m over the horizon, and the chaser reaches the target only at the last nodes. The largest maneuver in the first half is 1.51 mm/s at node 0, and the second-half maneuvers are at most 0.5 mm/s. The final approach burn at node 73 sits essentially at the cap.

**Choices I made:**
- **"Second half"** is nodes 37 to 74, so node 37 (exactly the midpoint) is included. For an upper cap I took the stricter side.
- **"Delta-v per maneuver"** is the per-node norm `||a[t]||`, not a sum over the half. The sum would be a different and looser requirement.
- **Final state** changed from the pass-by default `[0, 100, 0, 0, 0, 0]` to `[0, 0, 0, 0, 0, 0]`, because the requirement is to dock.
- **Check tolerance** is 1e-6 m/s, which is 0.001 mm/s on the 0.5 mm/s cap. I fixed it before seeing results and did not change it.
- **Parameters** are in `case_params.json`: `max_burn_mps`, the window indices, and the tolerance.

I wrote the scenario as create-new from the templates. I did not touch any existing scenario folders or the shared runtime. I did not commit anything. The run took one solve with no fix rounds, so no diagnosis was needed.
```

`constraint_candidate_template_dock_burn_cap_second_half.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser docks with the target while no single maneuver in the second half
of the trajectory uses more than 0.5 mm/s of delta-v.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_burn = float(p.get("max_burn_mps", 0.0005))
        i0 = int(p.get("burn_window_start_idx", self.n_time // 2))
        i1 = int(p.get("burn_window_end_idx", self.n_time - 1))
        return [
            {
                "type": "convex",
                "label": "second_half_burn_cap",
                "trigger_condition": {"type": "time_window_idx", "start": i0, "end": i1, "end_inclusive": True},
                # Each impulsive maneuver in the second half: ||a[t]|| <= 0.5 mm/s.
                "constraint": lambda t: [cp.norm(self.a[t]) <= max_burn],
            },
        ]

```

`validation_dock_burn_cap_second_half.py`:

```python
"""Validation: each maneuver in the second half uses at most 0.5 mm/s; the chaser docks at the end."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    max_burn = float(p.get("max_burn_mps", 0.0005))
    tol = float(p.get("burn_check_tol_mps", 1e-6))  # 1e-3 mm/s tolerance on the 0.5 mm/s cap
    i0 = int(p.get("burn_window_start_idx", ctx.n_time // 2))
    i1 = int(p.get("burn_window_end_idx", ctx.n_time - 1))
    window = np.arange(i0, i1 + 1)

    burn_norm = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check("second_half_max_burn", burn_norm, max_burn, kind="max", tol=tol,
                                  active=window, units="m/s"))
    return checks

```

## Run 4

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 5

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 10

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter
