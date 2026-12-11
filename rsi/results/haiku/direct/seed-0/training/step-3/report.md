# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 1e+03 mm/s

Agent's final message:

```
The scenario runs and validates **PASS** on the final run, with exit code 0.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/approach_40m_10cmmin/runs/approach_40m_10cmmin-b6df338c/2`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/approach_40m_10cmmin-runs-approach_40m_10cmmin-b6df338c-2/dashboard.html`

**Solve status:** `optimal_inaccurate` (2 iterations). CVXPY also warned that the solution may be inaccurate. The checks pass, but this solve is less certain than a clean `optimal`.

**Checks, as printed:**
- `range_nonincreasing_nodes`: worst rise 1.5e-8 m (limit 0, tol 1e-3). OK.
- `range_nonincreasing_coast` (informational): worst rise 0.00032 m, at 1123 s. OK.
- `contact_at_end`: 1.3e-6 m (limit 1 m). OK.
- `avg_closing_rate`: 0.0872 m/min (limit 0.1, tol 1e-3). OK.
- `range_before_contact_time`: min 1.00012 m (limit 1 m, tol 1e-3). OK. This is nearly binding.
- `scenario_keep_out`: 5.50 m (limit 5 m). OK.
- `docks_at_end_not_early`: 0 early nodes. OK.

**Assumptions and choices:**
- **Start state:** `[0, -40, 0, 0, 0, 0]`, about 40 m behind the target along -T. The user gave the starting range, so I overrode the strict default.
- **End state:** `[0, 0, 0, 0, 0, 0]`, contact at the final node. The user asked for contact.
- **Range never increasing:** enforced as a convex sufficient condition, `||r[t+1]|| <= -T[t]`. This fixes the approach axis to -T, so it is stricter than the bare requirement. The validator checks the true range.
- **Average rate:** 40 m at 0.1 m/min needs at least 400 min. I enforced this with a non-convex keep-out, `range >= 1 m` before t = 400 min, so contact cannot happen early.
- **Contact threshold:** 1 m, my choice. The tolerances are 1 mm for range and 1e-3 m/min for rate.
- **Coast monotonicity:** only reported (informational) and within 0.32 mm of the 1 mm tolerance. Between nodes, the requirement is judged on the coast samples, not enforced by the solver.

**Run history:** Run `1` crashed in the runner's summary printer because my first coast check used a sample index the printer maps to node times. I changed that check to report the coast time instead, then ran again as run `2`. Run `1` is kept in the run folder.

**Not done:** No git commit. Git was blocked in this run, and the new scenario files are untracked in the worktree.
```

`constraint_candidate_template_approach_40m_10cmmin.py`:

```python
"""Scenario SCP file: constraints for approach_40m_10cmmin.

Requirement: close from about 40 m to contact at an average rate of at most about 10 cm/min,
with the range never increasing during the approach.

Constraints:
  1. range_nonincreasing (convex, sufficient): ||r[t+1]|| <= -T[t] for t = 0..n-2.
     Since -T[t] = u.r[t] <= ||r[t]|| with u = -T (unit), this implies ||r[t+1]|| <= ||r[t]||.
     The approach axis is fixed to -T (the start is along -T), so this is a sufficient condition.
  2. no_contact_before_tmin (non-convex): range >= contact_range_m for all nodes with t < t_min,
     where t_min = start_range_m / max_rate * 60 s. This stops contact before the time that the
     average rate allows, so the average closing rate is at most max_rate.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        start_range = float(p.get("start_range_m", 40.0))
        max_rate_m_per_min = float(p.get("max_avg_closing_rate_m_per_min", 0.1))
        contact_range = float(p.get("contact_range_m", 1.0))
        # Earliest contact time allowed by the average-rate limit (seconds from t = 0).
        t_min_sec = start_range / max_rate_m_per_min * 60.0

        return [
            {
                "type": "convex",
                "label": "range_nonincreasing",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": n - 2, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t + 1] @ self.s[t + 1])[:3]) <= -(self.psi[t] @ self.s[t])[1]
                ],
            },
            {
                "type": "non-convex",
                "label": "no_contact_before_tmin",
                "trigger_condition": {
                    "type": "time_window_sec",
                    "start_sec": 0.0,
                    "end_sec": t_min_sec,
                    "end_inclusive": False,
                },
                "row_func": lambda z_row, psi_row: contact_range
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
        ]

```

`validation_approach_40m_10cmmin.py`:

```python
"""Validation for approach_40m_10cmmin: one check per requirement, on the true quantities."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start_range = float(p.get("start_range_m", 40.0))
    max_rate = float(p.get("max_avg_closing_rate_m_per_min", 0.1))
    contact_range = float(p.get("contact_range_m", 1.0))
    tol_m = float(p.get("range_monotone_tol_m", 1e-3))
    tol_rate = float(p.get("rate_tol_m_per_min", 1e-3))

    t = np.asarray(ctx.tvec_sec, dtype=float)
    r = np.linalg.norm(np.asarray(ctx.pos, dtype=float), axis=1)
    t_min = start_range / max_rate * 60.0

    checks = []

    # 1. Range never increases between consecutive nodes (true range, not the -T surrogate).
    checks.append(threshold_check(
        "range_nonincreasing_nodes", r[1:] - r[:-1], 0.0, kind="max", tol=tol_m, units="m",
    ))

    # 2. Same, along the coast between nodes (informational: the requirement is judged at nodes).
    # Coast samples are finer than the nodes, so report the worst rise with its coast time
    # (no node index: the runner maps worst_index to node times).
    coast_r = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    coast_t = np.asarray(ctx.coast_t, dtype=float)
    rises = np.diff(coast_r)
    k = int(np.argmax(rises)) if rises.size else 0
    worst_rise = float(rises[k]) if rises.size else 0.0
    checks.append(make_check(
        "range_nonincreasing_coast", passed=bool(worst_rise <= tol_m), value=worst_rise,
        limit=0.0, tol=tol_m, units="m", informational=True,
        detail=f"largest range increase between coast samples, at t = {coast_t[k + 1]:.0f} s" if rises.size else "",
    ))

    # 3. Chaser reaches contact at the end of the horizon.
    checks.append(threshold_check(
        "contact_at_end", r[-1:], contact_range, kind="max", tol=tol_m, units="m",
    ))

    # 4. Average closing rate from the start range to contact, over the elapsed time.
    dt_min = (t[-1] - t[0]) / 60.0
    if dt_min > 0:
        rate_val = (r[0] - r[-1]) / dt_min
    else:
        rate_val = float("inf")
    checks.append(make_check(
        "avg_closing_rate", passed=bool(rate_val <= max_rate + tol_rate), value=float(rate_val),
        limit=max_rate, tol=tol_rate, units="m/min",
        detail="(range at start - range at contact) / (contact time - start time)",
    ))

    # 5. No contact before the time the average-rate limit allows.
    before = np.where(t < t_min)[0]
    checks.append(threshold_check(
        "range_before_contact_time", r, contact_range, kind="min", tol=tol_m, active=before, units="m",
    ))

    return checks

```

## Run 2

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 5.07 deg

Agent's final message:

```
The scenario is written and the final run is marked, but the run failed: the solver does not converge with the cone constraint, so no valid trajectory was produced.

**Result: FAIL (solver failure, not a validated solution)**
- Final run: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone_12deg_20m/runs/dock_cone_12deg_20m-1d72076f/1`, marked final.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_cone_12deg_20m-runs-dock_cone_12deg_20m-1d72076f-1/dashboard.html`
- Solve status: `stopped_unbounded` after 1 iteration. CLARABEL and ECOS both raised solver errors, and SCS reported unbounded.
- Checks as printed:
  - `cone_12deg_within_20m`: FAIL, worst 0.098 m at step 71 (limit 0, tol 1e-3). This is the last accepted iterate of an unconverged solve, not a real trajectory.
  - `scenario_keep_out`: ok (10.43 m vs 5 m).
  - `docks_at_end_not_early`: ok.
- `--diagnose`: the baseline with no scenario constraints solves to optimal in 6 iterations. The cone constraint alone gives `stopped_unbounded` at iteration 1. So the cone row causes the solver failure. The requirement itself is not shown to be infeasible.

**How the requirement was encoded**
- "Within 20 m, inside the cone" is a disjunction (outside 20 m, or inside the cone), so it is non-convex. I wrote it as one row, feasible when `<= 0`: `min(20 m - range, sqrt(R²+N²) + tan(12°)·T)`. The validator checks the cone at every node with range ≤ 20 m.
- `initial_state_roe` kept at the default `[0, -100, 0, 0, 0, 0]`, since no other start was given.
- `default_final_state_roe` set to `[0, 0, 0, 0, 0, 0]` to dock with the target.
- Cone half-angle 12° and activation range 20 m are in `case_params.json`.

**Why I stopped here**
The solver failure is inside the shared runtime's handling of this kind of row, which I can't change from a scenario. The skill says to report rather than patch the runtime or change the constraint's meaning to get a solve through. I did not try variants. The options are:
1. Have the runtime owner look into why a `min(...)` row makes the SCP subproblem unbounded at iteration 1, when the sphere-shaped `scenario_keep_out` row solves fine.
2. Enforce the cone at every node (convex, solvable). This is stronger than asked, since it also constrains the chaser beyond 20 m, so it needs your approval.
3. Reformulate the disjunction differently. This may hit the same failure.

I recommend option 2 if a feasible result matters more than the exact activation, and option 1 if the exact requirement must hold. Nothing was run with git.
```

`constraint_candidate_template_dock_cone_12deg_20m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target. Whenever the chaser is within 20 m of the target, it must stay
inside a 12 degree cone behind the target (apex at the target, axis along -T, the negative
along-track direction).

The cone is only required inside 20 m, so the feasible set is
    {range >= 20 m}  union  {inside the 12 deg cone}
which is not convex. It is written as one non-convex row, feasible when <= 0:
    h = min(20 - range,  cone_excess)
    range        = ||[R, T, N]||                       (distance to the target, m)
    cone_excess  = sqrt(R^2 + N^2) - tan(12 deg) * (-T) (off-axis distance minus allowed, m)
h > 0 only when the chaser is inside 20 m AND outside the cone.
"""
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        half_angle_deg = float(p.get("cone_half_angle_deg", 12.0))
        activation_range_m = float(p.get("cone_activation_range_m", 20.0))
        tan_half = float(np.tan(np.deg2rad(half_angle_deg)))

        def cone_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]  # [R, T, N, Rdot, Tdot, Ndot]
            R, T, N = rtn[0], rtn[1], rtn[2]
            rng = jnp.sqrt(R ** 2 + T ** 2 + N ** 2 + 1e-8)
            off_axis = jnp.sqrt(R ** 2 + N ** 2 + 1e-8)
            cone_excess = off_axis + tan_half * T  # axis is -T: allowed off-axis = tan * (-T)
            return jnp.minimum(activation_range_m - rng, cone_excess)

        return [
            {
                "type": "non-convex",
                "label": "cone_12deg_within_20m",
                "trigger_condition": {"type": "always"},
                "row_func": cone_row,
            },
        ]

```

`validation_dock_cone_12deg_20m.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Check: at every node within 20 m of the target, the chaser is inside the 12 deg cone behind the
target. Value = off-axis distance sqrt(R^2 + N^2) minus tan(12 deg) * (-T), in m; must be <= 0
(tolerance 1e-3 m). Only nodes with range <= 20 m are active.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_angle_deg = float(p.get("cone_half_angle_deg", 12.0))
    activation_range_m = float(p.get("cone_activation_range_m", 20.0))
    tan_half = np.tan(np.deg2rad(half_angle_deg))

    pos = np.asarray(ctx.pos, dtype=float)  # RTN position [m], target at origin
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]
    rng = np.linalg.norm(pos, axis=1)
    cone_excess = np.sqrt(R ** 2 + N ** 2) + tan_half * T  # <= 0 inside the cone

    active = np.where(rng <= activation_range_m)[0]
    checks = [
        threshold_check(
            "cone_12deg_within_20m",
            cone_excess,
            limit=0.0,
            kind="max",
            tol=1e-3,
            active=active,
            units="m",
        )
    ]
    return checks

```

## Run 3

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario solved to optimal and passes both of its new checks, and the run is marked final.

**Scenario:** `burn_spacing_37min`, created as a new scenario (create-new mode) under `OCP Gen Results/rpod-constraint-integration/scenarios/burn_spacing_37min/`.

**Result:** solve `optimal` (1 iteration), validation **PASS**.
- `burn_spacing_min_gap`: smallest gap between maneuvers is 74.4 min (4 maneuvers), limit 37 min. Pass.
- `burns_on_spacing_grid`: largest off-grid maneuver is 4.5e-13 m/s, limit 1e-4 m/s. Pass.
- `scenario_keep_out` (runtime-added): closest approach 8.95 m, limit 5 m. Pass.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/burn_spacing_37min-runs-burn_spacing_37min-3e78449a-t-21c133/dashboard.html`
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/burn_spacing_37min/runs/burn_spacing_37min-3e78449a/t-21c133/`

**Decisions I made without asking:**
- **Mode and label:** create-new with label `burn_spacing_37min`, since the request named no source scenario.
- **End state:** kept the default `[0, 100, 0, 0, 0, 0]`, which already means 100 m ahead. Start state is the default `[0, -100, 0, 0, 0, 0]`.
- **How the spacing is enforced:** the exact rule (any two burns are either 37 min apart or one is zero) is not convex, and the solver has no binary variables. I used a conservative convex grid instead. The time step is about 6.2 min, so 37 min needs a stride of 6 nodes (37.4 min). Burns are allowed only at nodes 0, 6, 12, …, 72, and every other node has `a = 0`. This guarantees the spacing but is stronger than the requirement, so it may cost fuel. I did not measure a fuel penalty.
- **Node 74 excluded:** the grid is anchored at node 0, so a burn at the final node is not allowed. The solve still reached the terminal state, but a final-node burn could have been useful.
- **Maneuver threshold:** a node counts as a maneuver when |a| > 1e-4 m/s. This is a stated choice, not from the request.

Files: `constraint_candidate_template_burn_spacing_37min.py`, `validation_burn_spacing_37min.py`, `plotting_burn_spacing_37min.py`, `plot_config_burn_spacing_37min.py`, `case_params.json`, `README.md`. I did not look at the figures in the dashboard, only the printed checks.
```

`constraint_candidate_template_burn_spacing_37min.py`:

```python
"""Scenario SCP file: burn spacing (no two consecutive maneuvers closer than 37 minutes).

Pairwise "either burn i or burn j is zero" is not convex, so it is enforced with a conservative
convex grid: maneuvers are allowed only at nodes that are multiples of `stride` (the smallest
whole number of steps spanning at least `min_burn_spacing_min`). Any two allowed burns are then
at least stride * dt apart, which is >= the requested spacing. Off-grid actions are fixed to zero.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        spacing_s = float(p.get("min_burn_spacing_min", 37.0)) * 60.0
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        stride = int(np.ceil(spacing_s / dt - 1e-9))
        off_grid = [t for t in range(self.n_time) if t % stride != 0]
        return [
            {
                "type": "convex",
                "label": "burn_spacing_37min",
                "trigger_condition": {"type": "indices", "indices": off_grid},
                "constraint": lambda t: [self.a[t] == 0],
            }
        ]

```

`validation_burn_spacing_37min.py`:

```python
"""Validation for burn_spacing_37min: consecutive maneuvers at least 37 minutes apart."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    spacing_min = float(p.get("min_burn_spacing_min", 37.0))
    thr = float(p.get("maneuver_threshold_mps", 1e-4))
    tol_min = 1e-3
    dt = float(ctx.tvec_sec[1] - ctx.tvec_sec[0])
    stride = int(np.ceil(spacing_min * 60.0 / dt - 1e-9))

    mag = np.linalg.norm(ctx.a, axis=1)
    burn = np.where(mag > thr)[0]
    if burn.size > 1:
        gaps_min = np.diff(burn) * dt / 60.0
        k = int(np.argmin(gaps_min))
        min_gap = float(gaps_min[k])
        worst_gap_idx = int(burn[k])
    else:
        min_gap, worst_gap_idx = float("inf"), None
    checks = [
        make_check(
            "burn_spacing_min_gap",
            passed=bool(min_gap >= spacing_min - tol_min),
            value=min_gap,
            limit=spacing_min,
            tol=tol_min,
            worst_index=worst_gap_idx,
            units="min",
            detail=f"{burn.size} maneuvers (|a| > {thr:g} m/s); smallest gap starts at node {worst_gap_idx}",
        )
    ]

    off = np.array([t for t in range(ctx.n_time) if t % stride != 0], dtype=int)
    off_max = float(mag[off].max()) if off.size else 0.0
    off_idx = int(off[np.argmax(mag[off])]) if off.size else None
    checks.append(
        make_check(
            "burns_on_spacing_grid",
            passed=bool(off_max <= thr),
            value=off_max,
            limit=thr,
            tol=0.0,
            worst_index=off_idx,
            units="m/s",
            detail=f"largest maneuver off the {stride}-node grid (grid used by the solver constraint)",
        )
    )
    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I created the scenario `keepout30_cone10_final15_dock` and its final run passes: solve optimal, validation PASS. The run is marked final.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/keepout30_cone10_final15_dock/runs/keepout30_cone10_final15_dock-9f9c842d/t-7998aa/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/keepout30_cone10_final15_dock-runs-keepout30_cone10_final15_doc-2e5c5239d6/dashboard.html`

**Constraints (RTN, target at origin, n_time = 75, so k0 = round(0.85·74) = 63):**
1. **Keep-out (non-convex), nodes 0..63:** ‖r‖ ≥ 30 m, written as `30 − ‖r‖ ≤ 0`. The runner also enforces it between nodes.
2. **Approach standoff (convex), node 63 only:** −T ≥ 25 m.
3. **Dock cone (convex, apex at target), nodes 63..74:** √(R² + N²) ≤ tan(10°)·(−T).

**Checks from the final run:**
- `keep_out_30m_nodes`: worst 30 m at step 63 (limit 30, tol 0.001 m): ok
- `approach_start_standoff`: worst 29.76 m at step 63 (limit 25): ok
- `dock_cone_behind_10deg`: worst 4.7e-7 m at step 73 (limit 0, tol 0.001 m): ok
- `docks_at_target_end`: final range 3.2e-8 m (limit 0.01 m): ok
- `docks_at_end_not_early`: 0 early nodes: ok
- `scenario_keep_out`: worst 30.04 m (limit 5): ok
- Informational: `keep_out_30m_until_last15_between_nodes` worst −1.4e-4 (satisfied); `scenario_keep_out_between_nodes` worst −25.0 (satisfied)

**Decisions I made without a user to ask:**
- **Window edges:** Both windows are closed at their ends (rule r2), so node 63 belongs to the keep-out and is the first approach node. The 30 m keep-out at that node is stronger than the 25 m standoff, so the 25 m requirement is satisfied there too.
- **Terminal state:** `default_final_state_roe` is `[0,0,0,0,0,0]` (dock with the target), not the runtime's pass-by default, because the intent is to dock.
- **Initial state:** left at the default `[0,-100,0,0,0,0]`.
- **Tolerances:** 1 mm for the geometric checks, 1 cm for the end-position check. I set these before seeing results and did not change them.
- **Parameters** in `case_params.json`: `keep_out_radius_m` 30, `approach_last_frac` 0.15, `approach_standoff_m` 25, `cone_half_angle_deg` 10.

**Things to know:**
- **Cone excursions between nodes:** The cone is convex and is only enforced at nodes. The off-axis angle figure (`figs/dock_cone_angle_10deg.png`) shows the coast between nodes leaving the 10° cone during the approach. It spikes to roughly 100° on the last coast into the target. The node checks pass, so I did not add anything to fix it, as the skill's guidance says for between-node excursions. If you need the cone held along the coast too, that is a change to the requirement and I have not made it.
- **Runner display bug:** My first run errored in `print_summary` (IndexError). I had passed a coast-sample index as a node index in an informational check. I removed that check; the runner's automatic between-node check covers the same thing. The error is in `run_scenario.py`'s summary printi
```

`constraint_candidate_template_keepout30_cone10_final15_dock.py`:

```python
"""Scenario SCP file: keep-out sphere until the last 15%, then docking through a 10 deg cone behind the target.

Node convention: k0 = round((1 - approach_last_frac) * (n_time - 1)). Both windows are closed at their
ends (rule r2), so node k0 belongs to the keep-out window and is the first node of the approach window.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        keep_r = float(p.get("keep_out_radius_m", 30.0))
        approach_frac = float(p.get("approach_last_frac", 0.15))
        standoff = float(p.get("approach_standoff_m", 25.0))
        half_angle = np.deg2rad(float(p.get("cone_half_angle_deg", 10.0)))
        k0 = int(round((1.0 - approach_frac) * (n - 1)))
        tan_half = float(np.tan(half_angle))

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                # Outside a 30 m sphere around the target at every node up to k0 (non-convex, enforced
                # between nodes on the coasts too, on the same window).
                "type": "non-convex",
                "label": "keep_out_30m_until_last15",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k0, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: keep_r
                - jnp.sqrt(jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8),
            },
            {
                # Approach starts at k0 at least `standoff` m behind the target (along -T).
                "type": "convex",
                "label": "approach_start_standoff",
                "trigger_condition": {"type": "indices", "indices": [k0]},
                "constraint": lambda t: [-rtn(t)[1] >= standoff],
            },
            {
                # Inside a cone with apex at the target, axis -T, half-angle 10 deg, over the approach window.
                # Off-axis (R, N) norm <= tan(half) * distance behind the target.
                "type": "convex",
                "label": "dock_cone_behind_10deg",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm(cp.hstack([rtn(t)[0], rtn(t)[2]]), 2) <= tan_half * (-rtn(t)[1])
                ],
            },
        ]

```

`validation_keepout30_cone10_final15_dock.py`:

```python
"""Validation: one check per requested constraint, on the same nodes and tolerances as the solver."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    keep_r = float(p.get("keep_out_radius_m", 30.0))
    approach_frac = float(p.get("approach_last_frac", 0.15))
    standoff = float(p.get("approach_standoff_m", 25.0))
    half_deg = float(p.get("cone_half_angle_deg", 10.0))
    k0 = int(round((1.0 - approach_frac) * (n - 1)))
    tol = 1e-3  # m

    checks = []
    keep_window = np.arange(0, k0 + 1)
    approach_window = np.arange(k0, n)

    range_nodes = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check("keep_out_30m_nodes", range_nodes, keep_r, kind="min", tol=tol,
                                  active=keep_window, units="m"))

    # Between-node coast behaviour is covered by the runner's automatic keep_out_30m_until_last15_between_nodes.

    checks.append(threshold_check("approach_start_standoff", -ctx.pos[:, 1], standoff, kind="min", tol=tol,
                                  active=np.array([k0]), units="m"))

    # Cone: sqrt(R^2 + N^2) - tan(half) * (-T) <= 0 at each approach node (same form as the solver).
    cone_margin = np.sqrt(ctx.pos[:, 0] ** 2 + ctx.pos[:, 2] ** 2) - np.tan(np.deg2rad(half_deg)) * (-ctx.pos[:, 1])
    checks.append(threshold_check("dock_cone_behind_10deg", cone_margin, 0.0, kind="max", tol=tol,
                                  active=approach_window, units="m"))

    end_miss = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check("docks_at_target_end", end_miss <= 1e-2, value=end_miss, limit=1e-2, tol=0.0,
                             worst_index=n - 1, units="m", detail="final node range to target"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `behind20m_waypoint_thrust10pct` solves to optimal in 2 iterations and passes all three of its checks. I marked that run as final.

**Result (final run `behind20m_waypoint_thrust10pct-87c9bd93/1`)**

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `behind_target_until_midpoint` | T = -20 m at step 24 | T ≤ -20 m (tol 1 mm) | ok |
| `pass_waypoint_one_third` | 5 m at step 25 | ≤ 5 m (tol 1 mm) | ok |
| `thrust_off_middle` | 3e-11 m/s at step 62 | 0 (tol 1e-6 m/s) | ok |
| `scenario_keep_out` (runtime, scenario-wide) | 5.06 m at step 39 | ≥ 5 m until 80% | ok |

The runtime keep-out and the informational `scenario_keep_out_between_nodes` check were both satisfied. I did not open the figures, so the trajectory shape is checked only through these numbers.

**Math (RTN, nodes; n_time = 75)**
- Behind until midpoint: T(t) ≤ −20 m for t = 0..37 (convex).
- Waypoint: W = [+30, −25, 0] m (30 m radial above, 25 m along-track behind); ‖r(25) − W‖ ≤ 5 m (convex). Node 25 = round(74/3).
- Thrust-off: a(t) = 0 for t = 8..66. The first 10% is nodes 0..7 and the last is 67..74, so boundary nodes 7 and 67 keep their burns.

**Choices I made**
- "Behind" means along-track (−T). "Above" means radial (+R).
- "At least 20 m behind" is a half-space on T, not a range from the target.
- Start and end states are the defaults, `[0,−100,0,0,0,0]` and `[0,100,0,0,0,0]` (pass-by). Nothing in the prompt asked for a different end state.
- The waypoint check is at the single node, not along the coast. The coast between nodes is not enforced for it.
- The midpoint and window edges are inclusive, using the rounding convention in the skill (node k = round(frac·(n−1))).
- Tolerances were chosen before the run: 1 mm for positions, 1e-6 m/s for thrust.

**Files and outputs**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/behind20m_waypoint_thrust10pct/`
  - SCP, validation, plotting and plot-config modules, `case_params.json`, `README.md`.
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/behind20m_waypoint_thrust10pct/runs/behind20m_waypoint_thrust10pct-87c9bd93/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/behind20m_waypoint_thrust10pct-runs-behind20m_waypoint_thrust10-55a66b8cb8/dashboard.html`

I did not use git in this run. No existing scenarios were touched.
```

`constraint_candidate_template_behind20m_waypoint_thrust10pct.py`:

```python
"""Scenario SCP file: constraints for behind20m_waypoint_thrust10pct.

Window convention (inclusive node ranges, k = round(frac * (n_time - 1))):
  - behind-20 m: nodes 0 .. k_mid
  - waypoint pass: node k_wp
  - thrust-free: nodes k_free_lo + 1 .. k_free_hi - 1 (the first 10% [0, k_free_lo] and last
    10% [k_free_hi, n_time - 1] keep their thrust, and the boundary nodes are allowed to burn)
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _node(frac, n):
    return int(round(frac * (n - 1)))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        behind_m = float(p.get("behind_min_m", 20.0))
        k_mid = _node(float(p.get("behind_until_frac", 0.5)), n)
        k_wp = _node(float(p.get("waypoint_frac", 1.0 / 3.0)), n)
        wp = np.array([
            float(p.get("waypoint_R_m", 30.0)),
            float(p.get("waypoint_T_m", -25.0)),
            float(p.get("waypoint_N_m", 0.0)),
        ])
        wp_radius = float(p.get("waypoint_radius_m", 5.0))
        free_frac = float(p.get("thrust_free_frac", 0.1))
        k_free_lo = _node(free_frac, n)
        k_free_hi = _node(1.0 - free_frac, n)

        return [
            {
                # T <= -20 m: the chaser is at least 20 m behind the target (along-track) up to the midpoint
                "type": "convex",
                "label": "behind_target_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k_mid, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -behind_m],
            },
            {
                # ||r - wp|| <= 5 m at the one-third node: pass within 5 m of the waypoint
                "type": "convex",
                "label": "pass_waypoint_one_third",
                "trigger_condition": {"type": "time_window_idx", "start": k_wp, "end": k_wp, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= wp_radius],
            },
            {
                # no impulses in the middle of the trajectory (nodes k_free_lo+1 .. k_free_hi-1)
                "type": "convex",
                "label": "thrust_off_middle",
                "trigger_condition": {"type": "time_window_idx", "start": k_free_lo + 1, "end": k_free_hi - 1, "end_inclusive": True},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_behind20m_waypoint_thrust10pct.py`:

```python
"""Validation for behind20m_waypoint_thrust10pct: one check per requested constraint."""
import numpy as np

from validation_tools import threshold_check


def _node(frac, n):
    return int(round(frac * (n - 1)))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    behind_m = float(p.get("behind_min_m", 20.0))
    k_mid = _node(float(p.get("behind_until_frac", 0.5)), n)
    k_wp = _node(float(p.get("waypoint_frac", 1.0 / 3.0)), n)
    wp = np.array([
        float(p.get("waypoint_R_m", 30.0)),
        float(p.get("waypoint_T_m", -25.0)),
        float(p.get("waypoint_N_m", 0.0)),
    ])
    wp_radius = float(p.get("waypoint_radius_m", 5.0))
    free_frac = float(p.get("thrust_free_frac", 0.1))
    k_free_lo = _node(free_frac, n)
    k_free_hi = _node(1.0 - free_frac, n)
    pos_tol = float(p.get("pos_tol_m", 1e-3))
    thrust_tol = float(p.get("thrust_tol_mps", 1e-6))

    # 1) along-track T <= -20 m at nodes 0..k_mid (inclusive)
    window_behind = np.arange(0, k_mid + 1)
    checks.append(threshold_check(
        "behind_target_until_midpoint", ctx.rtn[:, 1], -behind_m, kind="max", tol=pos_tol,
        active=window_behind, units="m"))

    # 2) distance to the waypoint at node k_wp <= 5 m
    dist_wp = np.linalg.norm(ctx.rtn[:, :3] - wp[None, :], axis=1)
    checks.append(threshold_check(
        "pass_waypoint_one_third", dist_wp, wp_radius, kind="max", tol=pos_tol,
        active=np.array([k_wp]), units="m"))

    # 3) thrust magnitude zero at nodes k_free_lo+1 .. k_free_hi-1 (inclusive)
    thrust = np.linalg.norm(ctx.a, axis=1)
    window_off = np.arange(k_free_lo + 1, k_free_hi)
    checks.append(threshold_check(
        "thrust_off_middle", thrust, 0.0, kind="max", tol=thrust_tol,
        active=window_off, units="m/s"))

    return checks

```

## Run 6

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 7

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 12

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 19

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
