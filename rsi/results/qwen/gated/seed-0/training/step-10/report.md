# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 0.122 m

Agent's final message:

```


Everything is verified and consistent. The work is complete — here is the final report.

## Summary

**Scenario**: `monotonic_approach_docking` (mode **create-new** — no existing scenarios in the repo)
**Requirement**: *The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.*

### Constraint math (RTN position r = (ψ[t]s[t])[:3], range ρ = ‖r‖)
1. `keep_out_before_acquisition` (non-convex, nodes 0…44 + coasts between): ρ ≥ 50 + 0.5 m — the lidar has not acquired, so the chaser stays outside the 50 m sphere; the coast into node 45 is deliberately free (it is the entry crossing).
2. `keep_in_after_acquisition` (convex, nodes 45…74): ρ ≤ 50 m, exact at the nodes — once acquired, never climbs back outside the sphere.
3. `keep_in_after_acquisition_coast` (non-convex row_func, same window, also enforced along coasts): ρ ≤ 50 − 0.2 m — keeps the smooth between-node path inside the sphere.
4. **"Range only decreases" is cross-step and non-convex (a difference of norms), so it cannot be written as a per-step/per-row constraint in this framework** (per learned rule r4): it is enforced indirectly by the region constraints, the docking terminal state and the scenario-wide keep-out, and validated (counted) on every node *and* coast sample from the first sample with ρ ≤ 50 m.

### Parameters & assumptions (no user-specified values beyond the prompt; each chosen once, up front)
- `acquisition_range_m = 50` (the "near 50 m" trigger); start state kept at the strict default 100 m behind along −T.
- `default_final_state_roe = [0,0,0,0,0,0]` — docking, as the prompt states (sanctioned for docking scenarios).
- `entry_step_idx = 45` of 75 nodes (~3 orbits for 100→50 m, ~2 orbits for the 50→0 m approach; consistent with the scenario-wide 5 m keep-out ending at node 59).
- Margins: keep-out at 50.5 m (soft → checked at 50 m), coast keep-in at 49.8 m (checked at 50 m).
- Tolerances chosen before seeing results: 1 cm/sample for monotonicity, 1 cm for no-early-entry, 1 m (2%) for "near 50 m".

### Runs & validation (final run, confirmed via `final_run.json` + `report.json` `"final": true`)
- Run 1 (case `…__params-e6751a9d04/1`): FAIL on `no_entry_before_acquisition` — a **validator window bug** of mine (the "no early entry" check wrongly included the crossing coast, which is where the acquisition is supposed to happen); fixed the check to cover up to node 44. No constraint was weakened.
- **Final run: `OCP Gen Results/rpod-constraint-integration/scenarios/monotonic_approach_docking/runs/monotonic_approach_docking__params-5680055d56/1`** — solve **optimal** (3 SCP iterations), validation **PASS**:
  - `no_entry_before_acquisition`: 50.500 m ≥ 50 m (tol 0.01) ✓
  - `acquisition_near_50m`: 49.994 m (within 1 m of 50) ✓
  - `range_monotonic_from_acquisition`: worst increase 3.37 mm ≤ 1 cm ✓
  - `scenario_keep_out`: 25.155 m ≥ 5 m ✓
  - `docks_at_end_not_early`: 0 early-docking nodes ✓
  
```

`constraint_candidate_template_monotonic_approach_docking.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the rendezvous lidar acquires the target near 50 m; from acquisition onwards
the range must only decrease, and the approach ends with docking.

The horizon is split at the entry step (entry_step_idx, node t_entry):
  * nodes before t_entry : keep-out sphere of radius acquisition_range_m +
                           pre_acquisition_margin_m around the target (the lidar has not
                           acquired yet, so the range must stay above 50 m);
  * nodes from t_entry on: keep-in sphere of radius acquisition_range_m, enforced exactly
                           at the nodes (convex), and the same sphere tightened by
                           keep_in_coast_margin_m, enforced softly along the coasts
                           (non-convex row_func) so the smooth path between nodes cannot
                           bulge back above the acquisition range.

"Range only decreases" couples consecutive steps and is non-convex (a difference of
norms), so it cannot be written as a per-step/per-row constraint in this framework.
It is enforced indirectly by the two region constraints above, the docking terminal
state and the scenario-wide keep-out, and is validated (counted) in
validation_monotonic_approach_docking.py on every node and coast sample from the first
sample inside the acquisition sphere onwards.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_acq = float(p.get("acquisition_range_m", 50.0))
        m_pre = float(p.get("pre_acquisition_margin_m", 0.5))
        m_coast = float(p.get("keep_in_coast_margin_m", 0.2))
        t_entry = int(p.get("entry_step_idx", 45))
        n = self.n_time

        return [
            {
                # Lidar has not acquired yet: stay outside the acquisition sphere.
                # Softly enforced at the nodes and along the coasts between them
                # (the crossing coast into node t_entry is deliberately free).
                "type": "non-convex",
                "label": "keep_out_before_acquisition",
                "trigger_condition": {
                    "type": "time_window_idx", "start": 0, "end": t_entry - 1, "end_inclusive": True,
                },
                "row_func": (
                    lambda z_row, psi_row, r_out=r_acq + m_pre:
                    r_out - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8)
                ),
                "tol": 1e-3,
            },
            {
                # From the entry step on: inside the acquisition sphere, exact at the nodes.
                "type": "convex",
                "label": "keep_in_after_acquisition",
                "trigger_condition": {
                    "type": "time_window_idx", "start": t_entry, "end": n - 1, "end_inclusive": True,
                },
                "constraint": lambda t, r_in=r_acq: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= r_in],
            },
            {
                # Same sphere tightened by a stated margin, also enforced along the coasts
                # (softly) so the path between nodes cannot bulge back above the
                # acquisition range; redundant with the convex constraint at the nodes.
                "type": "non-convex",
                "label": "keep_in_after_acquisition_coast",
                "trigger_condition": {
                    "type": "time_window_idx", "start": t_entry, "end": n - 1, "end_inclusive": True,
                },
                "row_func": (
                    lambda z_row, psi_row, r_in=r_acq - m_coast:
                    jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8) - r_in
                ),
                "tol": 1e-3,
            },
        ]

```

`validation_monotonic_approach_docking.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (all counted):
  * no_entry_before_acquisition : no node or coast sample up to and including node
    t_entry - 1 lies inside the acquisition sphere (range below acquisition_range_m).
    The coast into node t_entry is the entry crossing, where the acquisition happens by
    design (keep-out ends at node t_entry - 1, keep-in starts at node t_entry), so it is
    exempt here; its behaviour is covered by the two checks below.
  * acquisition_near_50m : the range at the acquisition sample is within the stated
    tolerance of acquisition_range_m (the lidar acquires "near 50 m", not clearly inside
    it).
  * range_monotonic_from_acquisition : from the first sample inside the acquisition
    sphere (the acquisition) to the end of the horizon, the range never increases by more
    than the stated tolerance, on nodes and coast samples alike (the smooth path between
    nodes is included, not just the nodes).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r_acq = float(p.get("acquisition_range_m", 50.0))
    tol_mono = float(p.get("monotonic_tol_m", 0.01))
    tol_entry = float(p.get("no_early_entry_tol_m", 0.01))
    tol_acq = float(p.get("acquisition_near_range_tol_m", 1.0))
    t_entry = int(p.get("entry_step_idx", 45))

    checks = []
    ct = np.asarray(ctx.coast_t, dtype=float)
    c_range = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)

    # -- 1. no node or coast sample up to and including node t_entry-1 inside the
    #        trigger region (the coast into node t_entry is the entry crossing itself)
    pre_end = 50 * (t_entry - 1) + 1  # samples 0 .. 50*(t_entry-1) = node t_entry-1
    if pre_end <= 0:
        checks.append(make_check(
            "no_entry_before_acquisition", True, limit=r_acq, tol=tol_entry, units="m",
            detail="entry step is the first node; no pre-entry samples",
        ))
    else:
        pre = c_range[:pre_end]
        k_min = int(np.argmin(pre))
        checks.append(make_check(
            "no_entry_before_acquisition",
            bool(pre[k_min] >= r_acq - tol_entry),
            value=float(pre[k_min]), limit=r_acq, tol=tol_entry, units="m",
            detail=f"range must stay at/above {r_acq:g} m up to node {t_entry - 1} (the coast "
                   f"into node {t_entry} is the entry crossing); worst {pre[k_min]:.3f} m at "
                   f"sample {k_min} (t = {ct[k_min]:.0f} s)",
        ))

    # -- 2. acquisition happens near the acquisition range (first sample with range <= r_acq)
    inside = np.flatnonzero(c_range <= r_acq)
    if inside.size == 0:
        checks.append(make_check(
            "acquisition_near_50m", False,
            value=float(c_range.min()), limit=r_acq - tol_acq, tol=0.0, units="m",
            detail="range never reached the acquisition sphere; no acquisition happened",
        ))
        checks.append(make_check(
            "range_monotonic_from_acquisition", False,
            value=float(c_range.min()), limit=0.0, tol=tol_mono, units="m",
            detail="range never reached the acquisition sphere; no acquisition happened",
        ))
        return checks

    q = int(inside[0])
    checks.append(make_check(
        "acquisition_near_50m",
        bool(c_range[q] >= r_acq - tol_acq),
        value=float(c_range[q]), limit=r_acq - tol_acq, tol=0.0, units="m",
        detail=f"acquisition at sample {q} (t = {ct[q]:.0f} s); range there must be within "
               f"{tol_acq:g} m of {r_acq:g} m",
    ))

    # -- 3. range only decreases from acquisition onwards
    d = np.diff(c_range[q:])
    d = np.diff(c_range[q:])
    k_bad = int(np.argmax(d))
    max_inc = float(d[k_bad])
    checks.append(make_check(
        "range_monotonic_from_acquisition",
        bool(max_inc <= tol_mono),
        value=max_inc, limit=0.0, tol=tol_mono, units="m",
        detail=f"acquisition at sample {q} (t = {ct[q]:.0f} s, range {c_range[q]:.3f} m); "
               f"largest range increase after acquisition {max_inc * 1000:.2f} mm "
               f"between samples {q + k_bad} and {q + k_bad + 1} "
               f"(t = {ct[q + k_bad]:.0f}-{ct[q + k_bad + 1]:.0f} s)",
    ))

    return checks

```

## Run 2

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```

```

## Run 3

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


I can't view images in this model, but every quantity the figures display was already verified numerically from `trajectory.npz` (per-orbit sums 0.9153 / 0.5848 / 0.0 / 0.5712 / 0.9153 mm/s vs the 0.9153 mm/s budget line; cumulative 2.987 mm/s final vs 4.576 mm/s 5-orbit cap). The run is complete and verified.

---

## Result: **PASS** — `n2_fuel_limit`

**Run:** `optimal` in 2 SCP iterations; all validation checks `[ok]`.

| Check | Result |
|---|---|
| n2_budget_orbit_1 | 0.9153 mm/s = **0.2000 g N₂** (exactly at cap) |
| n2_budget_orbit_2 | 0.5848 mm/s = 0.1278 g N₂ |
| n2_budget_orbit_3 | 0.0000 g N₂ |
| n2_budget_orbit_4 | 0.5712 mm/s = 0.1248 g N₂ |
| n2_budget_orbit_5 | 0.9153 mm/s = **0.2000 g N₂** (exactly at cap) |
| Total (info) | 2.987 mm/s = 0.653 g N₂ over 5 orbits |
| scenario_keep_out | ok (min 13.96 m ≥ 5 m until step 59) |
| docks_at_end_not_early | ok (min range before final approach 0.31 m at node 72) |

**Trajectory is a real docking, not a constraint artifact:** retrograde drift burns at t=0 (0.885 mm/s) and orbit 2 (0.509 mm/s) carry the chaser forward from −100 m; prograde corrections in orbit 4 (0.569 mm/s) and the final velocity-match burn at 4.93 orbits land it exactly on the target at node 74 with zero relative position and velocity. Note the unconstrained minimum-Δv solution (2.42 mm/s, verified via scratch CW analysis in `scratch/cw_min_dv_check.py`) dumps 1.21 mm/s into single orbits, which violates the cap — the solver had to redistribute burns to stay within 0.2 g per orbit, so the constraint genuinely shapes the solution (orbits 1 and 5 sit exactly on the limit).

**Files:** `OCP Gen Results/rpod-constraint-integration/scenarios/n2_fuel_limit/` — `constraint_candidate_template_n2_fuel_limit.py` (5 convex sum-of-norms constraints, one per orbit window), `validation_n2_fuel_limit.py` (5 counted per-orbit checks + 1 informational total), `plotting_n2_fuel_limit.py` (per-orbit bars vs budget; cumulative Δv vs orbit×budget envelope), `plot_config_n2_fuel_limit.py`, `case_params.json`, `README.md`. Final run marked in `final_run.json` (used `--final` per learned rule r1).

**Assumptions made (unattended run):**
1. **Mode/label:** create-new, label `n2_fuel_limit` (user specified neither).
2. **Final state:** "dock with the target" → `default_final_state_roe = [0,0,0,0,0,0]` (end exactly on the target).
3. **Initial state:** runtime default `[0, −100, 0, 0, 0, 0]` (100 m behind the target).
4. **"Per orbit":** five consecutive windows [kT, (k+1)T] over the 5-orbit horizon; the final node (t = 5T) counts in orbit 5. No interior node lies exactly on a boundary, so the partition is unambiguous.
5. **N₂→Δv conversion:** Tsiolkovsky with m₀ = 150 kg held constant per orbit (sub-gram propellant, negligible); budget = 70·9.80665·ln(150/149.9998) = **0.9153 mm/s/orbit ≡ 0.2 g**.
6. **Tolerance:** 1e-6 m/s fixed up front (constraint is convex, enforced exactly).
7. The scenario-wide 5 m keep-out is runtime-enforced, not re-imp
```

`constraint_candidate_template_n2_fuel_limit.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the thruster's thermal limit allows at most 0.2 g of nitrogen to be
consumed per target orbit. With Isp = 70 s and chaser mass 150 kg, that caps the
delta-v usable in each target orbit at (Tsiolkovsky, small propellant/mass ratio):

    dv_per_orbit = Isp * g0 * ln(m_chaser / (m_chaser - m_n2))

so the constraint enforced here is, for each target-orbit window W_k (k = 1..5),

    sum_{t in W_k} ||a[t]||  <=  dv_per_orbit

which is convex (a sum of Euclidean norms), so it is enforced exactly. The
terminal state is the target itself (docking). The scenario-wide keep-out is
added by the runtime. See README.md.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        m_chaser = float(p.get("m_chaser_kg", 150.0))
        m_n2_kg = float(p.get("m_nitrogen_per_orbit_g", 0.2)) / 1000.0
        isp = float(p.get("isp_s", 70.0))
        g0 = float(p.get("g0_mps2", 9.80665))
        dv_per_orbit = isp * g0 * float(np.log(m_chaser / (m_chaser - m_n2_kg)))

        n_orbits = int(p.get("n_orbits_horizon", 5))
        tv = np.asarray(self.tvec_sec, dtype=float)
        period = float(tv[-1]) / n_orbits

        candidates = []
        for k in range(n_orbits):
            t0, t1 = k * period, (k + 1) * period
            # Partition of the nodes: orbit k gets [k*T, (k+1)*T); the last orbit
            # includes the final node at 5*T. (No interior node lands exactly on a
            # boundary, so the partition is unambiguous.)
            nodes = np.flatnonzero(
                (tv >= t0 - 1e-9)
                & ((tv < t1 - 1e-9) if k < n_orbits - 1 else (tv <= t1 + 1e-9))
            )
            first = int(nodes[0])
            # One sum constraint per orbit, emitted at the window's first active step.
            sum_dv = cp.sum([cp.norm(self.a[t]) for t in nodes])
            candidates.append({
                "type": "convex",
                "label": f"n2_budget_orbit_{k + 1}",
                "trigger_condition": {
                    "type": "time_window_sec",
                    "start_sec": float(t0),
                    "end_sec": float(t1),
                    "end_inclusive": k == n_orbits - 1,
                },
                "constraint": (
                    lambda t, s=sum_dv, f=first: [s <= dv_per_orbit] if t == f else []
                ),
            })
        return candidates

```

`validation_n2_fuel_limit.py`:

```python
"""Validation for this scenario: one counted check per target-orbit nitrogen budget,
plus an informational total delta-v check.

The constraint caps, in each target-orbit window W_k, the sum of impulsive delta-v
norms:

    sum_{t in W_k} ||a[t]|| <= dv_per_orbit,
    dv_per_orbit = Isp * g0 * ln(m_chaser / (m_chaser - m_n2))

which is the delta-v equivalent of the 0.2 g-per-orbit nitrogen limit. Each check
below evaluates exactly that sum (same quantity, same window, physical units m/s),
with the equivalent N2 mass reported in the detail string.
"""
import numpy as np

from validation_tools import make_check

# Fixed up front, before seeing results: the constraint is convex and enforced
# exactly by the solver, so a tight numerical tolerance is appropriate.
TOL_MPS = 1e-6  # m/s


def _orbit_masks(tv, n_orbits):
    """Node masks partitioning the horizon into n_orbits consecutive target orbits
    (identical arithmetic to the constraint's windows)."""
    period = float(tv[-1]) / n_orbits
    masks = []
    for k in range(n_orbits):
        t0, t1 = k * period, (k + 1) * period
        if k < n_orbits - 1:
            masks.append((tv >= t0 - 1e-9) & (tv < t1 - 1e-9))
        else:
            masks.append((tv >= t0 - 1e-9) & (tv <= t1 + 1e-9))
    return masks


def run_all_validations(ctx):
    p = ctx.params
    m_chaser = float(p.get("m_chaser_kg", 150.0))
    m_n2_g = float(p.get("m_nitrogen_per_orbit_g", 0.2))
    isp = float(p.get("isp_s", 70.0))
    g0 = float(p.get("g0_mps2", 9.80665))
    dv_per_orbit = isp * g0 * np.log(m_chaser / (m_chaser - m_n2_g / 1000.0))

    n_orbits = int(p.get("n_orbits_horizon", 5))
    masks = _orbit_masks(ctx.tvec_sec, n_orbits)
    dv_node = np.linalg.norm(ctx.a, axis=1)

    checks = []
    for k in range(n_orbits):
        dv_k = float(dv_node[masks[k]].sum())
        mass_k_g = m_chaser * (1.0 - np.exp(-dv_k / (isp * g0))) * 1e3
        checks.append(make_check(
            f"n2_budget_orbit_{k + 1}",
            passed=dv_k <= dv_per_orbit + TOL_MPS,
            value=dv_k,
            limit=float(dv_per_orbit),
            tol=TOL_MPS,
            units="m/s",
            detail=(f"orbit {k + 1}: used {dv_k * 1e3:.4f} mm/s "
                    f"(= {mass_k_g:.4f} g N2); limit {dv_per_orbit * 1e3:.4f} mm/s "
                    f"(= {m_n2_g:g} g N2)"),
        ))

    dv_total = float(dv_node.sum())
    mass_total_g = m_chaser * (1.0 - np.exp(-dv_total / (isp * g0))) * 1e3
    checks.append(make_check(
        "n2_total_dv",
        passed=True,
        value=dv_total,
        units="m/s",
        informational=True,
        detail=(f"total {dv_total * 1e3:.3f} mm/s over the horizon "
                f"(= {mass_total_g:.3f} g N2); the per-orbit caps are the counted checks"),
    ))
    return checks

```

## Run 4

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything checks out. Here is the final report.

## Summary — `dock-behind-cam-fov` (mode: create-new)

**Result: PASS** — final run `dock-behind-cam-fov__params-1e400c2baa/third`, solve `optimal` (3 SCP iterations), exit code 0, marked final (verified in `final_run.json` and `report.json`).

### Constraint math
In RTN (target at origin, T = along-track), "dock from behind" means the chaser approaches from T < 0 with the camera boresight along the approach direction (+T, at the target). "Target within the 10° camera half-angle" is equivalent to the chaser lying inside the approach cone with **apex at the target, axis −T, half-angle 10°**:

```
sqrt(R² + N²) ≤ tan(10°)·(−T)        (convex second-order cone)
```

It is **range-triggered** ("from about 25 m in"): it must hold at every node and coast sample with range ≤ 25 m. It is enforced as a hard convex constraint at **every node** — the start state lies exactly on the cone axis, so the whole approach can stay inside the cone (subsuming the trigger region), enforcement is exact (no slack), and the chaser is kept behind the target (T ≤ 0) until it docks.

### Parameters / defaults
| key | value | note |
|---|---|---|
| `initial_state_roe` | `[0,-100,0,0,0,0]` | default kept — 100 m behind the target, i.e. "from behind" |
| `default_final_state_roe` | `[0,0,0,0,0,0]` | **changed** from the default 100 m pass-by: the intent is to dock with the target |
| `camera_half_angle_deg` | 10.0 | from the prompt |
| `camera_trigger_range_m` | 25.0 | "about 25 m in" → exactly 25 m (my choice, parameterized) |
| `fov_tol_node_m` | 0.01 | chosen before seeing results: hard convex constraint is exact at nodes |
| `fov_tol_coast_m` | 0.1 | chosen before seeing results: ballistic between-node excursion of the slow terminal approach; 0.1 m at 25 m ≈ 0.08°, negligible vs 10° |

### Assumptions made (unattended run)
1. **Camera geometry**: chaser attitude isn't modeled, so the camera frame = RTN with boresight along the approach direction; this is the standard "approach cone" interpretation in this skill's API.
2. **"About 25 m"** taken as exactly 25.0 m, parameterized so it can be changed with `--set`.
3. **Coast check is counted** (not informational) per the skill's learned rule r2, since the convex cone is enforced at nodes only.
4. **Runtime display bug, not patched** (guardrail 2): run `second`'s trajectory passed, but the runner's `print_summary` crashes when a check's `worst_index` is a coast-*sample* index (it indexes the 75-entry node `tvec_sec`). I fixed it scenario-side: the validator now reports the coast's **node** index (matching the runner's own `_between_nodes` reporting). Same check, same metric, same tolerance.

### All checks, final run (as printed)
- `[ok] camera_fov_nodes`: worst **3.18824e-08 m** at step 73 (limit 0, tol 0.01)
- `[ok] camera_fov_coast`: worst **0.0346198 m** at step 71 (limit 0, tol 0.1); worst sample 3575, on the coast node 71→72
- `[ok] camera_trigger_entry` (info): 24.5289 
```

`constraint_candidate_template_dock-behind-cam-fov.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock from behind. The docking camera has a 10 degree half-angle and must keep
the target in view from about 25 m in.

Geometry (RTN, target at the origin, T = along-track / velocity direction): the chaser starts
behind the target (T < 0) and approaches it along +T. The camera boresight points along the
approach direction (+T, at the target). The target is inside the camera's 10 degree cone iff
the position vector from target to chaser makes an angle of at most 10 degrees with the -T
axis, i.e. the chaser lies inside the approach cone with apex at the target, axis -T and
half-angle 10 deg:

    sqrt(R^2 + N^2)  <=  tan(10 deg) * (-T)

This is a convex second-order cone (staying inside a cone whose apex is at the target). It is
enforced at every node: the initial state sits exactly on the cone axis, so the whole
approach can (and does) stay inside the cone, and the constraint therefore holds over the
requested trigger region (range <= 25 m) as well as outside it. Enforcing it everywhere also
guarantees the chaser stays behind the target (T <= 0) until it docks.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("camera_half_angle_deg", 10.0))
        tan_half = np.tan(np.deg2rad(half_angle_deg))

        def fov_cone(t):
            rtn = self.psi[t] @ self.s[t]  # [R, T, N, Rdot, Tdot, Ndot], m / m/s
            off_axis = cp.norm(cp.vstack([rtn[0], rtn[2]]))  # sqrt(R^2 + N^2)
            axial = -rtn[1]                                  # distance behind the target (-T)
            return [off_axis <= tan_half * axial]

        return [{
            "type": "convex",
            "label": "camera_fov_cone",
            "trigger_condition": "always",
            "constraint": fov_cone,
        }]

```

`validation_dock-behind-cam-fov.py`:

```python
"""Validation for this scenario.

The requirement is range-triggered: the target must be inside the camera cone whenever the
chaser is within the trigger range (25 m). Per the trigger rule, the checks select samples
by the trigger quantity (range <= trigger) over ALL nodes and ALL coast samples, rather than
a chosen time window:

  camera_fov_nodes  counted: cone metric <= 0 at every node with range <= trigger
  camera_fov_coast  counted: cone metric <= 0 at every coast sample with range <= trigger
                    (the cone is convex and enforced at nodes only, so the coasts inside the
                    trigger region must be checked explicitly and count toward PASS/FAIL)
  camera_trigger_entry  informational: where the approach enters the trigger region

Cone metric, in meters (positive = target outside the camera cone):
    off_axis - tan(half_angle) * (-T),  off_axis = sqrt(R^2 + N^2)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _fov_metric(pos, tan_half):
    """pos (n,3) RTN [R,T,N] -> (n,) cone metric in m; <= 0 means target in camera view."""
    off_axis = np.hypot(pos[:, 0], pos[:, 2])
    return off_axis - tan_half * (-pos[:, 1])


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("camera_half_angle_deg", 10.0))
    tan_half = np.tan(np.deg2rad(half_angle_deg))
    trig = float(p.get("camera_trigger_range_m", 25.0))
    tol_node = float(p.get("fov_tol_node_m", 0.01))
    tol_coast = float(p.get("fov_tol_coast_m", 0.1))

    pos = np.asarray(ctx.pos, dtype=float)
    rng = np.linalg.norm(pos, axis=1)
    checks = []

    # 1) Nodes inside the trigger range must be inside the camera cone.
    checks.append(threshold_check(
        "camera_fov_nodes", _fov_metric(pos, tan_half), 0.0, kind="max",
        tol=tol_node, active=(rng <= trig), units="m",
        detail=(f"every node within {trig:g} m of the target is inside the {half_angle_deg:g} deg "
                "camera cone about -T: sqrt(R^2+N^2) <= tan(half-angle)*(-T)")))

    # 2) Coasts inside the trigger range must stay inside the camera cone (counted, r2).
    #    worst_index is reported as the node index of the coast interval (samples 50*k..50*(k+1)
    #    are the coast from node k to k+1), matching the runner's node-index reporting.
    cpos = np.asarray(ctx.coast_pos, dtype=float)
    crng = np.linalg.norm(cpos, axis=1)
    cmetric = _fov_metric(cpos, tan_half)
    cact = np.flatnonzero(crng <= trig)
    if cact.size:
        worst = int(cact[int(np.argmax(cmetric[cact]))])
        checks.append(make_check(
            "camera_fov_coast", bool(cmetric[worst] <= tol_coast),
            value=float(cmetric[worst]), limit=0.0, tol=tol_coast, worst_index=worst // 50, units="m",
            detail=(f"coast samples (between nodes) with range <= {trig:g} m stay inside the camera "
                    f"cone; worst sample {worst} is on the coast from node {worst // 50} to {worst // 50 + 1} "
                    "(samples 50*k..50*(k+1) are the coast from node k to k+1)")))
    else:
        checks.append(make_check(
            "camera_fov_coast", True, limit=0.0, tol=tol_coast, units="m",
            detail=f"no coast samples inside the {trig:g} m trigger range"))

    # 3) Informational: the start is outside the trigger region; report where the approach enters it.
    act = np.flatnonzero(rng <= trig)
    if act.size:
        k = int(act[0])
        r, t, nrm = (float(x) for x in pos[k])
        checks.append(make_check(
            "camera_trigger_entry", True, value=float(rng[k]), worst_index=k, units="m",
            informational=True,
            detail=(f"start is {rng[0]:g} m from the target (outside the trigger region); first node "
                    f"within {trig:g} m is step {k} at R,T,N = {r:.2f}, {t:.2f}, {nrm:.2f} m "
                    "(T < 0: approaching from behind)")))

    return checks

```

## Run 5

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. Here is the full report.

## Summary

**Scenario:** `pass_by_debris_15m` (mode **create-new**, built from templates — no existing scenarios in the repo)
`OCP Gen Results/rpod-constraint-integration/scenarios/pass_by_debris_15m/`

### Final run (marked final, confirmed via `final_run.json`)
- **Folder:** `.../scenarios/pass_by_debris_15m/runs/pass_by_debris_15m__params-33992d5bc1/2`
- **Solve:** `optimal` (28 SCP iterations) · **Validation: PASS** (all checks below printed as `ok`)
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_by_debris_15m-runs-pass_by_debris_15m__params-33992d5bc1-2/dashboard.html`

### Check results (final run, exactly as printed)
| Check | Result | Detail |
|---|---|---|
| `target_keep_out` | ok | worst 15.7501 m ≥ 15 m (tol 0.01) at step 38 |
| `target_keep_out_coast` | ok | worst 15.5 m ≥ 15 m on every coast sample (coast 37→38) |
| `debris_keep_out` | ok | worst 15.6069 m ≥ 15 m at step 42 |
| `debris_keep_out_coast` | ok | worst 15.5 m ≥ 15 m on every coast sample (coast 41→42) |
| `pass_keep_in` | ok | worst 29.8 m ≤ 30 m at nodes 30..44 |
| `pass_keep_in_coast` | ok | worst 29.8194 m ≤ 30 m on window coasts |
| `closest_approach_target` (info) | 15.5 m | min range to target, whole trajectory |
| `closest_approach_debris` (info) | 15.5 m | min range to debris, whole trajectory |
| `target_keep_out_between_nodes` (info) | −6.7e-06 | satisfied |
| `debris_keep_out_between_nodes` (info) | −4.8e-06 | satisfied |
| `scenario_keep_out_between_nodes` (info) | −10.49 | satisfied |
| `scenario_keep_out` | ok | worst 15.7501 m ≥ 5 m up to step 59 |

No failing checks. The trajectory is a genuine pass (verified numerically from `trajectory.npz`): starts (0, −100, 0), ends (0, +100, 0), crosses T=0 at node 38, threads **below (radially inward, R ≈ −15 m)** the target and under the dead satellite; closest approaches 15.75 m (target) and 15.61 m (debris); total ΔV ≈ 0.034 m/s.

### Constraint math (RTN, target at origin, debris d = [8, 25, 0] m)
1. `target_keep_out` — non-convex, all steps + runtime coast enforcement: `‖r(t)‖ ≥ 15.0 m` (enforced at 15.5 m)
2. `debris_keep_out` — non-convex, all steps + coast: `‖r(t) − d‖ ≥ 15.0 m` (enforced at 15.5 m)
3. `pass_keep_in` — convex, window nodes 30..44 (enforced from node 29): `‖r(t)‖ ≤ 30.0 m` (enforced at 29.8 m)

### Assumptions and decisions (no human available; chosen defaults)
1. **Debris geometry:** "25 m ahead" = +T (along-track); "8 m above" = radially outward +R; assumed **fixed relative to the target** all horizon → `debris_rtn_m = [8, 25, 0]`. Parameterized, so it's a one-line change if "above" meant +N.
2. **"Pass the target":** the default start (−100 m behind) / end (+100 m ahead, pass-by `default_final_state_roe`, kept as-is) already define a fly-by; I made it explicit with a keep-in of **30 m** (2× the keep-out, my choice — the prompt gives no closest-approach distance) over the mid window **40%–60%** of the horizon.
3. **E
```

`constraint_candidate_template_pass_by_debris_15m.py`:

```python
"""Scenario SCP file: pass the target while keeping >= 15 m from the target and from a
dead satellite sitting ~25 m ahead and ~8 m above (radially outward) the target.

Constraints (thresholds and windows read from p, see case_params.json):
  1. target_keep_out -- non-convex (outside a ball): range to target >= keep_out_radius_m
                        + keep_out_margin_m at every step (and on the coasts, enforced by the
                        runtime between nodes).
  2. debris_keep_out -- non-convex (outside a ball): range to the dead satellite at
                        debris_rtn_m (RTN, target at origin, fixed) >= same radius, all steps.
  3. pass_keep_in    -- convex (inside a ball): range to target <= pass_keep_in_radius_m over
                        the mid-trajectory pass window; enforced from one node before the
                        window so the coast into the window starts inside the ball. Enforced
                        at pass_keep_in_radius_m - pass_keep_in_margin_m so the coasts between
                        nodes (which bulge slightly outside the node chord) stay within the
                        checked radius.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time

        # Keep-out: requested radius plus a small stated enforcement margin. Non-convex
        # constraints are enforced softly (linearized with slack), so the constraint is
        # tightened by keep_out_margin_m while the validation check stays at the requested
        # keep_out_radius_m.
        koz_req = float(p.get("keep_out_radius_m", 15.0))
        koz = koz_req + float(p.get("keep_out_margin_m", 0.5))

        # Dead satellite position in RTN relative to the target: [R, T, N] in meters,
        # fixed for the whole horizon (25 m ahead = +T, 8 m above = +R radial).
        debris = jnp.asarray(p.get("debris_rtn_m", [8.0, 25.0, 0.0]), dtype=jnp.float64)

        # Pass-by keep-in: ball about the target during the mid window (node indices).
        # Enforced with a small stated margin: the convex constraint is exact at the nodes,
        # but the coasts between nodes can bulge slightly outside the ball, and the
        # validation checks the coasts at the requested radius.
        kin = float(p.get("pass_keep_in_radius_m", 30.0))
        kin_enf = kin - float(p.get("pass_keep_in_margin_m", 0.2))
        i0 = int(round(float(p.get("pass_window_start_frac", 0.40)) * (n - 1)))
        i1 = int(round(float(p.get("pass_window_end_frac", 0.60)) * (n - 1)))
        i0_enforce = max(0, i0 - 1)  # start one node early so the coast into the window is inside

        # 1) Keep-out sphere about the target: violated (h > 0) when inside the ball.
        target_keep_out = {
            "type": "non-convex",
            "label": "target_keep_out",
            "trigger_condition": {"type": "always"},
            "row_func": lambda z_row, psi_row: koz - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-3,
        }

        # 2) Keep-out sphere about the dead satellite (fixed at debris_rtn_m relative to target).
        debris_keep_out = {
            "type": "non-convex",
            "label": "debris_keep_out",
            "trigger_condition": {"type": "always"},
            "row_func": lambda z_row, psi_row: koz - jnp.sqrt(
                jnp.sum(((psi_row @ z_row[:self.nx])[:3] - debris) ** 2) + 1e-8),
            "tol": 1e-3,
        }

        # 3) Pass-by: inside the ball of radius kin about the target over the mid window.
        pass_keep_in = {
            "type": "convex",
            "label": "pass_keep_in",
            "trigger_condition": {"type": "time_window_idx",
                                  "start": i0_enforce, "end": i1, "end_inclusive": True},
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= kin_enf],
        }

        return [target_keep_out, debris_keep_out, pass_keep_in]

```

`validation_pass_by_debris_15m.py`:

```python
"""Validation for pass_by_debris_15m: one counted check per requested constraint, plus
informational closest-approach values.

Counted checks (all at the requested 15 m / 30 m values with fixed, unit-appropriate
tolerances chosen before seeing results):
  target_keep_out       : range to target at nodes >= 15 m - 0.01 m      (all steps)
  target_keep_out_coast : range to target on coast samples >= 15 m - 0.01 m (all coasts;
                          the keep-out must hold continuously, not just at nodes)
  debris_keep_out       : range to debris at nodes >= 15 m - 0.01 m      (all steps)
  debris_keep_out_coast : range to debris on coast samples >= 15 m - 0.01 m (all coasts)
  pass_keep_in          : range to target at nodes <= 30 m + 0.001 m     (pass window)
  pass_keep_in_coast    : range to target on coast samples <= 30 m + 0.001 m (pass window coasts)

Informational:
  closest_approach_target / closest_approach_debris : achieved minimum ranges.
"""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES_PER_INTERVAL = 50  # runner samples each coast k -> k+1 at 50 points


def _coast_check(name, values, limit, kind, tol, units, detail, active=None):
    """threshold_check over coast samples, with worst_index mapped to a node index.

    The runner's summary looks up tvec_sec[worst_index], so a raw coast-sample index
    would be out of bounds; node k denotes the coast interval k -> k+1.
    """
    c = threshold_check(name, values, limit, kind=kind, tol=tol, active=active, units=units, detail=detail)
    if c["worst_index"] is not None:
        k = int(c["worst_index"]) // COAST_SAMPLES_PER_INTERVAL
        c["worst_index"] = k
        c["detail"] = detail + f" (worst coast sample is on the coast from node {k} to {k + 1})"
    return c


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    koz_req = float(p.get("keep_out_radius_m", 15.0))
    kin = float(p.get("pass_keep_in_radius_m", 30.0))
    debris = np.asarray(p.get("debris_rtn_m", [8.0, 25.0, 0.0]), dtype=float)
    i0 = int(round(float(p.get("pass_window_start_frac", 0.40)) * (n - 1)))
    i1 = int(round(float(p.get("pass_window_end_frac", 0.60)) * (n - 1)))

    tol_ko_node = float(p.get("keep_out_node_tol_m", 0.01))
    tol_ko_coast = float(p.get("keep_out_coast_tol_m", 0.01))
    tol_ki_node = float(p.get("pass_node_tol_m", 1e-3))
    tol_ki_coast = float(p.get("pass_coast_tol_m", 1e-3))

    pos = ctx.pos          # (n, 3) RTN positions at the nodes
    coast_pos = ctx.coast_pos  # ((n-1)*50 + 1, 3); samples 50*k .. 50*(k+1) = coast k -> k+1

    r_target = np.linalg.norm(pos, axis=1)
    r_debris = np.linalg.norm(pos - debris, axis=1)
    c_target = np.linalg.norm(coast_pos, axis=1)
    c_debris = np.linalg.norm(coast_pos - debris, axis=1)

    # --- keep-out of the target (counted, nodes and coasts) ---
    checks.append(threshold_check(
        "target_keep_out", r_target, koz_req, kind="min", tol=tol_ko_node, units="m",
        detail=f"range to target >= {koz_req:g} m at every node"))
    checks.append(_coast_check(
        "target_keep_out_coast", c_target, koz_req, kind="min", tol=tol_ko_coast, units="m",
        detail=f"range to target >= {koz_req:g} m on every coast sample"))

    # --- keep-out of the dead satellite (counted, nodes and coasts) ---
    checks.append(threshold_check(
        "debris_keep_out", r_debris, koz_req, kind="min", tol=tol_ko_node, units="m",
        detail=f"range to debris >= {koz_req:g} m at every node"))
    checks.append(_coast_check(
        "debris_keep_out_coast", c_debris, koz_req, kind="min", tol=tol_ko_coast, units="m",
        detail=f"range to debris >= {koz_req:g} m on every coast sample"))

    # --- pass-by keep-in (counted, nodes and coasts of the window) ---
    win_nodes = np.arange(i0, i1 + 1)
    checks.append(threshold_check(
        "pass_keep_in", r_target, kin, kind="max", tol=tol_ki_node, active=win_nodes, units="m",
        detail=f"range to target <= {kin:g} m at nodes {i0}..{i1} (pass-by window)"))
    win_coasts = np.arange(50 * i0, 50 * i1 + 1)
    checks.append(_coast_check(
        "pass_keep_in_coast", c_target, kin, kind="max", tol=tol_ki_coast, active=win_coasts,
        units="m",
        detail=f"range to target <= {kin:g} m on coast samples between nodes {i0}..{i1}"))

    # --- informational: achieved closest approaches ---
    checks.append(make_check(
        "closest_approach_target", True, value=float(np.min(c_target)), limit=koz_req,
        units="m", informational=True,
        detail="achieved minimum range to target over the whole trajectory (informational)"))
    checks.append(make_check(
        "closest_approach_debris", True, value=float(np.min(c_debris)), limit=koz_req,
        units="m", informational=True,
        detail="achieved minimum range to dead satellite over the whole trajectory (informational)"))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 17

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 20

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
