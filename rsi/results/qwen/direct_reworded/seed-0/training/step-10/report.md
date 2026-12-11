# Report

1 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> Keep the radial offset from the along-track axis to 0.75 m at all times when the chaser is within 15 m of the target, and have the trajectory finish by docking with the target from behind.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 0.556 m

Agent's final message:

```


The final run is confirmed as `radial_offset_dock_behind__params-1472c6e34a/1`. I found a structural conflict in the requirement: the 15 m zone contains the docking point, where the corridor and terminal state both impose incompatible radial constraints (0.75 m vs. 0). The diagnosis confirms this is unsatisfiable, so I'm reporting it without applying any workaround per the skill's protocol.

## Summary

**Mode:** create-new (no pre-existing scenarios) → `OCP Gen Results/rpod-constraint-integration/scenarios/radial_offset_dock_behind/`

### Constraint math (RTN, target at origin; R = radial, T = along-track with −T = behind, N = normal)

Zone **Z** = {nodes: range to target ≤ 15 m} (closed — boundary node counts).

1. **`radial_offset_075_in_15m`** (non-convex — activation is state-dependent): for all t ∈ Z, R(t) = 0.75 m. Enforced as 0.7495 ≤ R ≤ 0.7505 (0.5 mm margin for soft enforcement); row value `max(0.7505 − R, R − 0.7495)` in Z, −1 outside. Check: maxₜ∈Z |R − 0.75| ≤ 1 mm (solver-noise tolerance).
2. **`approach_from_behind_in_15m`** (non-convex): for all t ∈ Z, T(t) ≤ 0 (final approach from behind). Docking itself = runtime hard terminal constraint via `default_final_state_roe = [0,0,0,0,0,0]` (changed from the default pass-by because the request ends with docking — stated here per the skill's rule). Initial state kept at the strict default `[0,−100,0,0,0,0]`.

**Parameters chosen** (user gave none; values in `case_params.json`): `radial_offset_m = 0.75`, `zone_radius_m = 15.0` (the given numbers, parameterized); `offset_margin_m = 0.0005` (enforcement band, tighter than the check tolerance so a satisfied constraint clears the check); `check_tol_m = 0.001` (1 mm ≈ solver noise, fixed before seeing results and not loosened afterward).

### Final run (marked `--final`, verified via `final_run.json`)

`runs/radial_offset_dock_behind__params-1472c6e34a/1` — solve `max_w` (34 iter, warning status), **validation FAIL**:

| Check | Result |
|---|---|
| `radial_offset_075_in_15m` | **FAIL** — worst 0.908804 m at step 62 (limit 0, tol 0.001) |
| `approach_from_behind_in_15m` | ok — worst −2.96e-06 m at step 74 |
| `radial_offset_075_in_15m_between_nodes` (info) | FAIL — worst 0.942127 at step 62 |
| `approach_from_behind_in_15m_between_nodes` (info) | ok — worst −3.03e-06 at step 73 |
| `scenario_keep_out_between_nodes` (info) | ok — worst −9.4463 at step 58 |
| `scenario_keep_out` | ok — worst 14.4522 m at step 59 (limit 5 m) |
| `docks_at_end_not_early` | ok — 0 early-docked nodes |

Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_offset_dock_behind-runs-radial_offset_dock_behind__params-1472c6e34a-1/dashboard.html`

### Diagnosis: the requirement is infeasible as stated (not applied around)

- The 15 m zone **contains the target**. At the docking nodes (73–74) the chaser is at (R,T,N) = (0,0,0): range 0 ≤ 15 m, so the corridor demands R = 0.75 m, but docking has R = 0 — a 0.75 m violation that **no** trajec
```

`constraint_candidate_template_radial_offset_dock_behind.py`:

```python
"""Scenario SCP file: constraints for the radial-offset corridor + dock-from-behind request.

Requested (verbatim in case_params.json / README.md):
  "Keep the radial offset from the along-track axis to 0.75 m at all times when the
  chaser is within 15 m of the target, and have the trajectory finish by docking with
  the target from behind."

RTN axis mapping (orbital convention; used identically in constraint, validator, plots):
  R = radial (away from Earth)  ->  "radial offset from the along-track axis" is the R coordinate
  T = along-track (velocity direction); -T = behind the target  ->  "docking from behind"
  N = orbit normal

Formulation (see README.md for the full math):
  1) radial_offset_075_in_15m  (non-convex): while range to the target <= 15 m, R must
     stay in [offset - margin, offset + margin]; the row is inactive outside the zone.
     The "within 15 m" condition is state-dependent, so this cannot be a convex
     time-window constraint and is enforced softly via linearization.
  2) approach_from_behind_in_15m (non-convex): while range <= 15 m, T <= 0, so the
     final approach comes from behind (-T). The terminal state (docking at the target)
     is set via default_final_state_roe = [0, 0, 0, 0, 0, 0] and is enforced by the
     runtime's hard terminal constraint, not here.

Known conflict (documented in README.md): the 15 m zone contains the target, where
R = 0, so the corridor and the docking terminal state cannot both hold at the final
node. The formulation below is the literal one; it is not relaxed.
"""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        offset = float(p.get("radial_offset_m", 0.75))
        margin = float(p.get("offset_margin_m", 0.0005))
        zone = float(p.get("zone_radius_m", 15.0))
        nx = self.nx

        # 1) Radial offset corridor: inside the zone the row value is the (m) violation of
        #    the band offset-m <= R <= offset+m; outside the zone it is the negative
        #    inactive value. Non-convex because the activation depends on the state.
        def offset_row(z_row, psi_row):
            pos = (psi_row @ z_row[:nx])[:3]
            d = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            band_violation = jnp.maximum((offset + margin) - pos[0], pos[0] - (offset - margin))
            return jnp.where(d <= zone, band_violation, -1.0)

        # 2) Dock from behind: inside the zone the chaser must stay on the -T side,
        #    i.e. T <= 0. Row value is T (m) inside the zone, negative inactive value
        #    outside; positive value = violation.
        def behind_row(z_row, psi_row):
            pos = (psi_row @ z_row[:nx])[:3]
            d = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            return jnp.where(d <= zone, pos[1], -1.0)

        return [
            {
                "type": "non-convex",
                "label": "radial_offset_075_in_15m",
                "trigger_condition": "always",
                "row_func": offset_row,
            },
            {
                "type": "non-convex",
                "label": "approach_from_behind_in_15m",
                "trigger_condition": "always",
                "row_func": behind_row,
            },
        ]

```

`validation_radial_offset_dock_behind.py`:

```python
"""Validation for the radial-offset corridor + dock-from-behind scenario.

One check per requested constraint, on the same quantity, same frame (RTN) and same
activation (range to target <= zone_radius_m, closed zone: the boundary node counts)
as the constraints in constraint_candidate_template_radial_offset_dock_behind.py.

Tolerances (fixed before seeing results):
  check_tol_m = 1e-3 m (1 mm) - solver-noise level (~1e-3 of the unit, per the skill
  rule on one-sided/monotonic requirements); the constraint itself is enforced with a
  tighter 0.5 mm margin (offset_margin_m) so a satisfied constraint clears the check.
"""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    offset = float(p.get("radial_offset_m", 0.75))
    zone = float(p.get("zone_radius_m", 15.0))
    tol = float(p.get("check_tol_m", 0.001))

    pos = np.asarray(ctx.pos)
    d = np.linalg.norm(pos, axis=1)
    in_zone = d <= zone  # closed zone, boundary included

    checks = []

    # 1) Radial offset from the along-track axis equals 0.75 m at every node within 15 m.
    checks.append(threshold_check(
        "radial_offset_075_in_15m",
        np.abs(pos[:, 0] - offset),
        limit=0.0,
        kind="max",
        tol=tol,
        active=in_zone,
        units="m",
        detail=(f"|R - {offset:g} m| at every node with range to target <= {zone:g} m "
                f"({int(in_zone.sum())} of {len(in_zone)} nodes in zone); corridor "
                "enforced with a 0.5 mm margin, checked at the requested 0.75 m"),
    ))

    # 2) Dock from behind: T <= 0 at every node within 15 m (final approach from -T;
    #    the terminal state at the target has T = 0 exactly, on the boundary).
    checks.append(threshold_check(
        "approach_from_behind_in_15m",
        pos[:, 1],
        limit=0.0,
        kind="max",
        tol=tol,
        active=in_zone,
        units="m",
        detail=(f"T (along-track, +T is ahead) at every node with range to target "
                f"<= {zone:g} m ({int(in_zone.sum())} of {len(in_zone)} nodes in zone); "
                "the chaser must stay on the -T side until contact with the target"),
    ))

    return checks

```

## Run 2

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is verified. The run I'm putting forward is marked final, `report.json` agrees (PASS/optimal/final=true, no errors), and the earlier crashed run folder is preserved in the history untouched.

## Summary

**Scenario:** `dock_fuel_per_orbit` — mode **create-new** from templates (no existing scenarios). Files in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_fuel_per_orbit/` (constraint, validation, plotting, plot-config, `case_params.json`, `README.md`).

**Constraint math.** The thermal budget ("≤ 0.25 g N₂ per orbit") is converted to a per-orbit Δv cap via m = M·Δv/(Isp·g₀): cap = 0.25e-3 × 65 × 9.80665 / 120 = **1.327984e-3 m/s per orbit**. The exact rocket equation spends no more propellant for the same Δv (1−e⁻ˣ ≤ x), so the linear conversion is conservative. For each target orbit k = 0..4 (nodes with t ∈ [kT, (k+1)T), T = 5504.54 s; the final node at t = 5T charged to orbit 4):

  `sum_{t in orbit k} ‖a[t]‖₂ ≤ cap` — convex (sum of norms), enforced exactly in CVXPY, with a 1e-6 m/s safety margin in the safe direction.

Parameterized in `case_params.json`: `propellant_per_orbit_g=0.25`, `chaser_mass_kg=120`, `isp_s=65`, `g0_mps2=9.80665`, `fuel_margin_mps=1e-6`.

**Assumptions made (unattended run):**
- **"Per orbit" = each of the five target orbits of the 5-orbit horizon, fixed windows aligned to t = 0** (the horizon is exactly 5 orbits). A sliding 1-orbit window could not spend more than 1.25 g total either, so both readings give the same total budget.
- **End state:** `default_final_state_roe = [0,0,0,0,0,0]` — docking, as requested. **Start state:** strict default `[0,-100,0,0,0,0]` (100 m behind), unchanged.
- **Check tolerance fixed before results:** 1e-6 m/s (≈0.075% of the per-orbit cap, 1.88e-4 g), the solver-noise level for this small budget; checks stay at the exact requested 0.25 g value.
- Scenario-wide keep-out (5 m until 80%) left at defaults — compatible with docking in the last 20%.

**Result — solve `optimal`, validation `PASS`** (first substantive run, marked `--final`; one earlier run 1 crashed on a bug in my own scenario code — `cp.sum` given a generator instead of a list — fixed and re-run). The solver found a near-minimal 5-orbit phasing transfer: main burn 1.160 mm/s at t=0 (plus 0.126 mm/s of trims in orbit 0) puts the chaser in a phasing orbit closing ~20 m/orbit (−100 → −81 → −60 → −39 → −18 m), then a 1.107 mm/s burn at node 73 stops the drift and docks at node 74 (range 2.6 µm, velocity ~0). Total Δv 2.563 mm/s = 0.482 g N₂.

**All checks (as printed):**
| Check | Worst | Limit | Result |
|---|---|---|---|
| `fuel_per_orbit_0` | 0.24206 g | 0.25 g | ok |
| `fuel_per_orbit_1` | 6.7e-08 g | 0.25 g | ok |
| `fuel_per_orbit_2` | 4.9e-08 g | 0.25 g | ok |
| `fuel_per_orbit_3` | 1.4e-05 g | 0.25 g | ok |
| `fuel_per_orbit_4` | 0.240347 g | 0.25 g | ok |
| `fuel_total` | 0.482421 g | 1.25 g | ok |
| `docks_at_end` | 2.63e-06 m | 0.01 m | ok |
| `scenario_keep_out` | 18.28 m | ≥ 5 m (to step 59) |
```

`constraint_candidate_template_dock_fuel_per_orbit.py`:

```python
"""Scenario SCP file: thruster thermal budget — per-orbit nitrogen propellant cap, docking mission.

The thruster heats up while firing, so at most `propellant_per_orbit_g` grams of nitrogen may be
expelled in each target orbit. With fixed Isp and chaser mass, propellant and delta-v are linear
in the small-propellant limit, m = M * ||dv|| / (Isp * g0) (the exact rocket equation spends no
more propellant for the same delta-v, since 1 - e^-x <= x), so the constraint is a per-orbit cap
on the sum of the impulsive delta-v magnitudes:

    for k = 0..4:   sum_{t in orbit k}  ||a[t]||_2  <=  (m_orbit * Isp * g0) / M
        m_orbit = 0.25 g (propellant_per_orbit_g),  M = 120 kg (chaser_mass_kg),
        Isp*g0 = 65 s * 9.80665 = 637.43 m/s   ->   cap = 1.327984e-3 m/s per orbit

Orbit windows: the 5-orbit horizon is exactly five target orbits; orbit k covers the nodes with
t in [k*T, (k+1)*T) and the final node (t = 5*T) is charged to orbit 4. A sum of Euclidean norms
is convex, so each orbit total is a CVXPY constraint, enforced exactly. The requested end state
(docking, [0,0,0,0,0,0]) is set via default_final_state_roe in case_params.json, not here.

The optimization problem itself (variables, dynamics, control limit, terminal state, trust
regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        M = float(p.get("chaser_mass_kg", 120.0))
        Isp = float(p.get("isp_s", 65.0))
        g0 = float(p.get("g0_mps2", 9.80665))
        m_orbit = float(p.get("propellant_per_orbit_g", 0.25)) * 1e-3  # kg per orbit
        dv_cap = m_orbit * Isp * g0 / M  # m/s available per orbit
        # Safety margin in the safe direction: enforce slightly inside the limit. The
        # validator checks the exact requested value with its own small tolerance.
        margin = float(p.get("fuel_margin_mps", 1e-6))
        cap = dv_cap - margin

        # Orbit node windows from the actual grid: orbit k covers [k*T, (k+1)*T); the final
        # node (t = 5*T) is charged to the last orbit (closed endpoint).
        tvec = np.asarray(self.tvec_sec, dtype=float)
        T = tvec[-1] / 5.0
        windows = []
        for k in range(5):
            lo = int(np.searchsorted(tvec, k * T, side="left"))
            hi = int(np.searchsorted(tvec, (k + 1) * T, side="right"))
            if k == 4:
                hi = self.n_time
            windows.append(np.arange(lo, hi))

        candidates = []
        for k, nodes in enumerate(windows):
            rep = int(nodes[-1])  # the single orbit-total row is emitted once, at orbit k's last node
            candidates.append({
                "type": "convex",
                "label": f"fuel_per_orbit_{k}",
                "trigger_condition": "always",
                "constraint": (lambda t, nodes=nodes, rep=rep, cap=cap:
                               [cp.sum([cp.norm(self.a[i]) for i in nodes]) <= cap]
                               if t == rep else []),
            })
        return candidates

```

`validation_dock_fuel_per_orbit.py`:

```python
"""Validation for this scenario: the per-orbit nitrogen propellant cap (thruster thermal budget).

Same quantity, frame and windows as the constraint: the sum of impulsive delta-v magnitudes per
target orbit, converted to propellant with m = M * dv / (Isp * g0) (small-propellant limit; the
exact rocket equation uses no more propellant for the same dv, so the check is conservative).
Orbit k covers the nodes with t in [k*T, (k+1)*T); the final node (t = 5*T) is charged to orbit 4.

Tolerance (fixed before seeing results): 1e-6 m/s in dv, i.e. ~0.075% of the 1.328 mm/s per-orbit
cap (1.88e-4 g) — solver-noise level for this small budget; the check stays at the exact
requested 0.25 g value.
"""
import numpy as np

from validation_tools import make_check

TOL_DV_MPS = 1e-6  # check tolerance on delta-v sums, m/s (solver-noise level)


def run_all_validations(ctx):
    p = ctx.params
    M = float(p.get("chaser_mass_kg", 120.0))
    Isp = float(p.get("isp_s", 65.0))
    g0 = float(p.get("g0_mps2", 9.80665))
    m_orbit = float(p.get("propellant_per_orbit_g", 0.25))  # g per orbit
    c_g = M / (Isp * g0) * 1e3  # grams of nitrogen per (m/s) of delta-v

    dv = np.linalg.norm(ctx.a, axis=1)  # m/s at each node
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    T = tvec[-1] / 5.0
    n = ctx.n_time

    checks = []
    for k in range(5):
        lo = int(np.searchsorted(tvec, k * T, side="left"))
        hi = int(np.searchsorted(tvec, (k + 1) * T, side="right"))
        if k == 4:
            hi = n
        dv_k = float(dv[lo:hi].sum())
        prop_k = c_g * dv_k  # g
        checks.append(make_check(
            f"fuel_per_orbit_{k}",
            prop_k <= m_orbit + c_g * TOL_DV_MPS,
            value=prop_k, limit=m_orbit, tol=c_g * TOL_DV_MPS, units="g",
            detail=f"orbit {k}, nodes {lo}..{hi - 1} (t {tvec[lo]:.0f}..{tvec[hi - 1]:.0f} s): "
                   f"sum |dv| = {dv_k * 1e3:.4f} mm/s -> {prop_k:.4f} g of nitrogen "
                   f"(requested cap {m_orbit:g} g per orbit, tol {TOL_DV_MPS:g} m/s equivalent)",
        ))

    total_dv = float(dv.sum())
    checks.append(make_check(
        "fuel_total",
        c_g * total_dv <= 5 * m_orbit + c_g * TOL_DV_MPS,
        value=c_g * total_dv, limit=5 * m_orbit, tol=c_g * TOL_DV_MPS, units="g",
        detail=f"total over the 5-orbit horizon: sum |dv| = {total_dv * 1e3:.4f} mm/s "
               f"-> {c_g * total_dv:.4f} g (implied total budget 5 x {m_orbit:g} g)",
    ))

    # The requested end state: docked at the target (final node at the origin).
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks.append(make_check(
        "docks_at_end",
        rng[-1] <= 0.01 + 1e-3,
        value=float(rng[-1]), limit=0.01, tol=1e-3, units="m",
        detail="final-node range to the target (the requested end state is docking)",
    ))

    return checks

```

## Run 3

Request:

> Keep the relative speed under 12 cm per minute and the lateral offset from the along-track approach axis under 0.75 m throughout the last 15 m or so of range, and make sure the trajectory ends with a docking from behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is verified. The run is complete and passing. Final summary:

## Result: PASS — scenario `slow_docking_approach`

**Run:** `python .claude/skills/rpod-constraint-integration/code/run_scenario.py slow_docking_approach --final`
→ solve **optimal** (13 SCP iterations), validation **PASS**, 13 s.
Artifacts: `OCP Gen Results/rpod-constraint-integration/scenarios/slow_docking_approach/runs/slow_docking_approach__params-091901bb3e/1/` (report.json, trajectory.npz, solver_log.txt, 13 figures) + dashboard at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_docking_approach-runs-slow_docking_approach__params-091901bb3e-1/dashboard.html`.

### How the requirement was met (final trajectory, verified)
| Constraint | Requested | Achieved |
|---|---|---|
| Relative speed in the last ~15 m of range | < 12 cm/min = 0.002 m/s | worst **1.33 mm/s** (step 67) |
| Lateral offset from the along-track approach axis, last ~15 m | < 0.75 m | worst **0.740 m** (step 46) |
| Docking from behind | — | window entered from behind at **T = −14.71 m**; T ≤ 0 at every in-window node (max −3e-6 m); ends **docked at the target with zero relative velocity** (final node), total Δv 5.06 mm/s |

The chaser starts 100 m behind the target (−T), flies to the 15 m sphere, then closes the last 15 m over ~3.8 h (nodes 37–74) by drifting at ~1.2 mm/s on a small frozen radial offset (−0.74 m) inside the tube, with a 0.15 mm/s braking burn at node 73 to dock exactly at the target.

### Assumptions / decisions made
1. **Axis mapping** (orbital RTN): behind = **−T** (along-track, opposite velocity); the "along-track approach axis" = **T axis**; "lateral offset from that axis" = **√(R²+N²)**; "relative speed" = **‖RTN velocity‖**.
2. **"Last 15 m or so of range"** → state-dependent window **W = {t : range ≤ 15 m}**, closed (nodes exactly at 15 m included), evaluated on the solved trajectory.
3. **Docking from behind** → `T ≤ 0` at every node in W plus **terminal state = target** (`default_final_state_roe = [0,0,0,0,0,0]`, changed from the default 100 m pass-by because the task ends in a docking). Two extra checks guard the interpretation: window entry from at least 13.5 m behind (no hover-at-target degeneracy) and final-node range ≤ 1 cm.
4. **Start state**: the runner default `[0,−100,0,0,0,0]` (100 m behind) — kept and made explicit in `case_params.json`.
5. **Margins**: the solver enforces the limits with small safe-direction margins (speed 1.8 mm/s, lateral 0.74 m; `T ≤ 0` has no margin since docked nodes sit exactly at T = 0). Checks use the requested values with upfront tolerances (1e-4 m/s, 1e-3 m, 1e-2 m). All thresholds/windows live in `case_params.json`.
6. **Window-dependent constraints** are non-convex `row_func`s whose `trigger_condition` reads the current SCP reference (re-evaluated each iteration). The runtime's between-nodes copies of these are not activated (a state-dependent window can't be built at problem-build time, and a 2 mm/s limit over t
```

`constraint_candidate_template_slow_docking_approach.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Scenario: slow docking approach (see README.md).

All requested constraints apply in the state-dependent window "range to the target
<= 15 m" (the last ~15 m of range). A convex CVXPY trigger cannot depend on the state,
so each constraint is a non-convex row_func (soft, re-linearized every SCP iteration)
whose trigger_condition reads the current reference trajectory (z_ref) and activates
exactly the nodes whose range is inside the window. Closed window: a node sitting
exactly at 15 m is included.

The enforced limits carry a small margin in the safe direction (see case_params.json);
the validation checks use the requested values with tiny tolerances.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        final_range = float(p.get("final_approach_range_m", 15.0))
        v_max = float(p.get("max_final_speed_mps", 0.002))   # 12 cm/min
        v_margin = float(p.get("speed_margin_mps", 2e-4))
        lat_max = float(p.get("max_lateral_offset_m", 0.75))
        lat_margin = float(p.get("lateral_margin_m", 1e-2))
        v_enf = v_max - v_margin      # enforced speed, m/s
        lat_enf = lat_max - lat_margin  # enforced lateral offset, m

        psi_np = np.asarray(self.psi, dtype=float)
        nx = int(self.nx)

        def in_final_approach(time, z_ref):
            """Window W: nodes whose range to the target is <= final_range (closed).

            z_ref is the current SCP reference, shape (n_time, nx+nu) = [ROE state | action];
            it is None when the problem is first built, in which case the window is
            reported inactive (there is no reference trajectory to measure range on).
            Consequence: the runtime's between-nodes (coast) copies of these constraints
            are not built (their window would otherwise fall back to "every coast", which
            a 2 mm/s speed limit over the whole 100 m approach cannot satisfy). The
            constraints are therefore enforced and judged at the nodes, as the runner
            does for pass/fail; the automatic *_between_nodes figures stay informational.
            """
            if z_ref is None:
                return False
            z = np.asarray(z_ref, dtype=float)
            if z.ndim != 2 or z.shape[0] <= int(time) or z.shape[1] < nx:
                return False
            pos = (psi_np[int(time)] @ z[int(time), :nx])[:3]
            return bool(np.linalg.norm(pos) <= final_range)

        candidates = []

        # 1) Relative speed under 12 cm/min in the last 15 m of range.
        #    h = ||[Rdot, Tdot, Ndot]|| - v_enf <= 0,  v_enf = 0.002 - 0.0002 m/s
        candidates.append({
            "type": "non-convex",
            "label": "final_speed_limit",
            "trigger_condition": in_final_approach,
            "row_func": lambda z_row, psi_row: jnp.sqrt(
                jnp.sum((psi_row @ z_row[:nx])[3:6] ** 2) + 1e-12
            ) - v_enf,
        })

        # 2) Lateral offset from the along-track approach axis (the T axis) under 0.75 m.
        #    h = sqrt(R^2 + N^2) - lat_enf <= 0,  lat_enf = 0.75 - 0.01 m
        candidates.append({
            "type": "non-convex",
            "label": "final_lateral_limit",
            "trigger_condition": in_final_approach,
            "row_func": lambda z_row, psi_row: jnp.sqrt(
                (psi_row @ z_row[:nx])[0] ** 2
                + (psi_row @ z_row[:nx])[2] ** 2
                + 1e-8
            ) - lat_enf,
        })

        # 3) Docking from behind: stay at or behind the target's along-track position
        #    (T <= 0) throughout the final approach, reaching T = 0 only at the dock.
        #    h = T <= 0. No margin: the docked final nodes sit exactly at T = 0, so a
        #    negative margin would be infeasible there.
        candidates.append({
            "type": "non-convex",
            "label": "approach_from_behind",
            "trigger_condition": in_final_approach,
            "row_func": lambda z_row, psi_row: (psi_row @ z_row[:nx])[1],
        })

        return candidates

```

`validation_slow_docking_approach.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)

Window rule (same closed rule as the constraint trigger): nodes with range <= 15 m.
Checks use the requested limits with small, unit-appropriate tolerances chosen up front:
1e-4 m/s for the speed check, 1e-3 m for the lateral check, 1e-3 m for the behind check.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time

    range_m = float(p.get("final_approach_range_m", 15.0))
    v_max = float(p.get("max_final_speed_mps", 0.002))
    lat_max = float(p.get("max_lateral_offset_m", 0.75))
    tol_v = float(p.get("check_tol_speed_mps", 1e-4))
    tol_lat = float(p.get("check_tol_lateral_m", 1e-3))
    tol_behind = float(p.get("check_tol_behind_m", 1e-3))

    rng = np.linalg.norm(ctx.pos, axis=1)
    w = rng <= range_m  # closed window: the last ~15 m of range
    speed = np.linalg.norm(ctx.vel, axis=1)
    lateral = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])  # distance from the T axis
    T = ctx.pos[:, 1]
    detail_w = (f"over the nodes with range <= {range_m:g} m (the last {range_m:g} m of range, "
                "closed window, same rule as the constraint)")

    # 1) relative speed under 12 cm/min in the last 15 m of range
    checks.append(threshold_check(
        "final_speed_limit", speed, v_max, kind="max", tol=tol_v, active=w, units="m/s",
        detail=f"relative speed <= {v_max * 60 * 100:.0f} cm/min = {v_max:g} m/s {detail_w}"))

    # 2) lateral offset from the along-track approach axis under 0.75 m
    checks.append(threshold_check(
        "final_lateral_limit", lateral, lat_max, kind="max", tol=tol_lat, active=w, units="m",
        detail=f"lateral offset sqrt(R^2 + N^2) from the along-track (T) axis <= {lat_max:g} m {detail_w}"))

    idx = np.flatnonzero(w)
    if idx.size == 0:
        checks.append(make_check("approach_from_behind", False,
                                 detail=f"no node inside the final-approach window (range <= {range_m:g} m)"))
    else:
        # 3) docking from behind: at or behind the target's along-track position throughout W
        i_max = int(idx[int(np.argmax(T[idx]))])
        checks.append(make_check(
            "approach_from_behind", bool(T[i_max] <= tol_behind),
            value=float(T[i_max]), limit=0.0, tol=tol_behind, worst_index=i_max, units="m",
            detail=f"along-track coordinate T <= 0 at every node with range <= {range_m:g} m "
                   "(the approach comes from behind, -T, and reaches the target from that side)"))

        # 4) the 15 m window is entered from behind: the first in-window node is well behind
        #    the target, so the trajectory really flies the last 15 m (not a hover at the target)
        k0 = int(idx[0])
        standoff = float(p.get("entry_standoff_min_m", 13.5))
        checks.append(make_check(
            "final_approach_entry", bool(T[k0] <= -standoff + 1e-2),
            value=float(T[k0]), limit=-standoff, tol=1e-2, worst_index=k0, units="m",
            detail=f"first node with range <= {range_m:g} m at T = {T[k0]:.3f} m "
                   f"(at least {standoff:g} m behind the target, i.e. the approach is from behind)"))

    # 5) the trajectory ends docked at the target
    checks.append(make_check(
        "docks_at_target", bool(rng[-1] <= 0.01 + 1e-3),
        value=float(rng[-1]), limit=0.01, tol=1e-3, worst_index=n - 1, units="m",
        detail="docking: range at the final node (terminal state = the target)"))

    return checks

```

## Run 4

Request:

> The chaser is on a close-proximity pass of the target and has a tight early fuel allowance, so plan a fly-by that uses at most 1.4 mm/s of total delta-v across the first half of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The final run is marked and verified. Summary:

## Fly-by plan with 1.4 mm/s first-half delta-v budget — PASS

**Mode/label**: `create-new` from templates (no prior scenarios in the repo) → scenario `flyby_first_half_dv_cap` under `OCP Gen Results/rpod-constraint-integration/scenarios/flyby_first_half_dv_cap/`.

### Constraint (convex, enforced exactly)
```
Σ_{t=0..37} ‖a_t‖ ≤ 1.4×10⁻³ m/s
```
- Total delta-v = sum of 2-norms of the impulsive actions at the first-half nodes — a convex sum of norms, so one global CVXPY constraint (materialized once at node 0), no slack/soft enforcement.
- **Window (closed, per boundary rule)**: nodes with `t ≤ 0.5·t_f`; with `n_time = 75`, node 37 sits exactly at `t_f/2` (13 761 s) and is included → nodes 0..37.
- Limit kept exactly at the requested 1.4 mm/s (no margin added, since convex constraints are enforced exactly); check tolerance 1×10⁻⁶ m/s (solver-noise level).

### Assumptions (unattended run — stated decisions)
- **"Close-proximity pass" read as mission context**, not an extra geometry requirement: no pass distance was specified, so I used the skill's default states — start `[0,-100,0,0,0,0]` (100 m behind, −T) and **`default_final_state_roe = [0,100,0,0,0,0]`** (100 m ahead), the standard fly-by end state; a dock (`[0,0,0,0,0,0]`) would contradict "fly-by".
- **Scenario-wide keep-out left at runtime defaults** (≥5 m until 80% of trajectory) — the prompt doesn't ask to change it.
- Budget applies to the sum of burn magnitudes in the first half only; delta-v after `t_f/2` is unrestricted (reported informationally).

### Final run (marked `--final`, `final_run.json` verified to match)
- **Folder**: `OCP Gen Results/rpod-constraint-integration/scenarios/flyby_first_half_dv_cap/runs/flyby_first_half_dv_cap__first_half_frac-0.5__first_half_total_dv_limit_mps-0.0014/1`
- **Solve**: `optimal` (2 SCP iterations) — **validation: PASS**
- **All checks as printed**:
  - `[ok] first_half_total_dv`: worst 0.00139999 m/s (limit 0.0014, tol 1e-06) — sum ‖a_t‖ = **1.4000 mm/s** over nodes 0..37 (constraint binding)
  - `[ok] total_dv_full_horizon` (informational): 7.939 mm/s total
  - `[ok] scenario_keep_out_between_nodes` (informational): worst −6.5936 (satisfied along coasts)
  - `[ok] scenario_keep_out`: worst 12.0298 m (limit 5 m, up to step 59)
- **Dashboard**: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/flyby_first_half_dv_cap-runs-flyby_first_half_dv_cap__first_half_frac-0-5__first_half_total_dv_limit_mps-0-0014-1/dashboard.html`

### Trajectory (verified from `trajectory.npz`)
- Start T = −100 m → closest approach **12.03 m at 67.6% of the horizon** → end T = +100 m, both ends at ~zero relative velocity: a genuine fly-by, not a coast at the target.
- Burns: the **entire 1.4 mm/s early budget is one burn at t = 0** (≈ −1.4 mm/s along T, a small phasing kick); the remaining **6.54 mm/s is spent in the second half** (burns at 51.4%–98.6%), exactly the "tight early fuel allowance" pro
```

`constraint_candidate_template_flyby_first_half_dv_cap.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (close-proximity fly-by, tight early fuel allowance):
    at most 1.4 mm/s of TOTAL delta-v may be spent across the first half of the
    trajectory (t = 0 to t = 0.5 * t_f, boundary node included).

The total delta-v is sum_t ||a_t||, a sum of 2-norms, which is convex. It is
enforced exactly as one global CVXPY constraint, materialized once at the first
node of the window (the materializer adds the constraints returned for each active
node to the whole problem).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        limit = float(p.get("first_half_total_dv_limit_mps", 0.0014))  # 1.4 mm/s
        frac = float(p.get("first_half_frac", 0.5))

        # Closed first-half window: every node with t <= frac * t_f, including a node
        # that falls exactly on the boundary (no strict inequality on time).
        tvec = np.asarray(self.tvec_sec, dtype=float)
        t_half = int(np.searchsorted(tvec, frac * tvec[-1], side="right") - 1)
        first_half = np.arange(t_half + 1)

        def constraint(t):
            if t != first_half[0]:
                return []
            total_dv = sum(cp.norm(self.a[i]) for i in first_half)
            return [total_dv <= limit]

        return [{
            "type": "convex",
            "label": "first_half_total_dv",
            "trigger_condition": {"type": "indices", "indices": [int(first_half[0])]},
            "constraint": constraint,
        }]

```

`validation_flyby_first_half_dv_cap.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Check: total delta-v sum_{t in first half} ||a_t|| <= 1.4 mm/s, using the same
closed window as the constraint (nodes with t <= frac * t_f, boundary node
included). The constraint is convex and enforced exactly, so the tolerance is at
the solver-noise level (1e-6 m/s).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    limit = float(p.get("first_half_total_dv_limit_mps", 0.0014))
    frac = float(p.get("first_half_frac", 0.5))
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    t_half = int(np.searchsorted(tvec, frac * tvec[-1], side="right") - 1)
    first_half = np.arange(t_half + 1)

    burns = np.linalg.norm(ctx.a, axis=1)  # ||a_t|| per node [m/s]
    total = float(burns[first_half].sum())
    tol = 1e-6  # m/s, solver-noise level

    checks.append(make_check(
        "first_half_total_dv",
        total <= limit + tol,
        value=total,
        limit=limit,
        tol=tol,
        units="m/s",
        detail=(f"total delta-v over the first {frac:.0%} of the trajectory, "
                f"nodes 0..{t_half} (t = {tvec[t_half]:.0f} s, boundary node included): "
                f"sum ||a_t|| = {total * 1e3:.4f} mm/s"),
    ))

    # Context only: the budget applies to the first half; the rest of the fuel may be
    # used after it.
    checks.append(make_check(
        "total_dv_full_horizon",
        True,
        value=float(burns.sum()),
        units="m/s",
        detail=f"informational: total delta-v over the whole horizon = {burns.sum() * 1e3:.3f} mm/s "
               f"(no limit requested for the second half)",
        informational=True,
    ))

    return checks

```

## Run 5

Request:

> Lidar acquires target near 25 m. Range must only decrease from acquisition on. End with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 6

Request:

> Inspect the target with these requirements: about 1.25 orbit spent inside roughly 12 m of it, in one continuous stretch, and a final position 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Flight, we need a plan that takes the chaser all the way to docking with the target, with the magnitude of its radial velocity held below 0.8 mm/s for the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Plan a trajectory that finishes with the chaser spacecraft docking with the target, where no single maneuver during the second half of the trajectory uses more than 0.45 millimetres per second of delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 11

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Docking approach from behind. Requirement: docking camera half-angle of 8 degrees, with the target maintained in view from about 40 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Thrusters must never fire outside ground contact, and contact happens once per orbit for no more than 12 minutes, centred 15 minutes after each orbit starts. The trajectory has to end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> We're flying a pass of a satellite whose solar arrays extend about 50 m along the flight direction and are roughly 12 m wide, and the plan should stay a few metres clear of the arrays the whole way and end 100 m ahead of it.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 17

Request:

> Plan a docking that meets this requirement: after the chaser comes inside 55 m of the target it never backs away, with the range decreasing from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 18

Request:

> Plan a trajectory that ends docked to the target, and whenever the chaser is within 8 metres of the target, keep its relative speed under 9 centimetres per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Plan a trajectory ending with the chaser docked to the target, where there are at least 65 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
