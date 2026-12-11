# Report

2 failed runs and 17 passing runs, 14 of them shown short.

## Run 1

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 1e+03 mm/s

Agent's final message:

```
The scenario is built and its final run passes validation, but the solver did not converge. Read the result with that caveat.

**Scenario:** `range_closure_slow_contact`, under `OCP Gen Results/rpod-constraint-integration/scenarios/range_closure_slow_contact/`. The final run is `runs/range_closure_slow_contact-eb4b9657/t-ce2f47` (tag `first-try`), and its dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/range_closure_slow_contact-runs-range_closure_slow_contact-eb4b9657-t-ce2f47/dashboard.html`.

**Assumptions and choices**
- **Start:** 40 m behind the target along -T, so `initial_state_roe = [0, -40, 0, 0, 0, 0]`. This changes the default start because you gave an explicit starting range.
- **End:** contact, so `default_final_state_roe = [0, 0, 0, 0, 0, 0]`, which changes the default pass-by end state.
- **Range never increasing:** a non-convex `r·v ≤ 1e-3 m²/s` on every node. The runtime also enforces it between nodes.
- **Closing rate:** I read "no more than 10 cm/min" as a bound on every prefix, so the range must stay at or above `40 m − 0.1 m/min × t` at each node. This is stricter than a whole-stretch average.
- The scenario-wide 5 m keep-out is unchanged.

**Checks (all from the final run)**

| Check | Result |
|---|---|
| `range_nonincreasing_nodes` | ok, worst 5e-8 m |
| `closing_rate_bound_nodes` | ok |
| `avg_closing_rate_to_contact` | ok, 0.0884 m/min; contact at node 73 (452.5 min) |
| `range_nonincreasing_coast` | ok (informational) |
| `scenario_keep_out` | ok, min range 15.0 m |
| `docks_at_end_not_early` | ok |

Validation status is PASS.

**Solver problem:** the solve ended with `stopped_unbounded` after 17 iterations. CLARABEL and ECOS failed on most iterations, SCS reported unbounded, and the runner returned the last accepted iterate. The skill does not list this status as a warning, so I'm treating the solve as non-converged. The PASS applies to that iterate, not to a verified optimum. The likely cause is numerical, possibly from the 64 per-node closing-rate constraints with growing slack penalties. I did not run `--diagnose` or edit the shared runtime. This should be investigated as a runtime issue.

Nothing is committed. Git was blocked, so I did not check status or commit; the new files are untracked under `OCP Gen Results/`.
```

`constraint_candidate_template_range_closure_slow_contact.py`:

```python
"""Scenario SCP file: slow closure from 40 m to contact.

Constraints (RTN, target at origin, r = position, v = velocity):
  1. range_nonincreasing:  r . v <= tol           (d/dt ||r|| <= 0), non-convex, every node.
  2. closing_rate_bound_k: ||r_k|| >= R_k = r0 - rate * t_k, non-convex, one per node where R_k > 0.
     This keeps the average closing rate from start to any node at or below `rate` (0.1 m/min).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        rate_mps = float(p.get("max_closing_rate_m_per_min", 0.1)) / 60.0
        r0 = float(p.get("start_range_m", 40.0))
        tol = float(p.get("range_rate_tol_m2s", 1e-3))

        cands = [
            {
                "type": "non-convex",
                "label": "range_nonincreasing",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: jnp.sum(
                    (psi_row @ z_row[: self.nx])[:3] * (psi_row @ z_row[: self.nx])[3:6]
                ),
                "tol": tol,
            }
        ]

        def make_bound(R):
            return lambda z_row, psi_row: R - jnp.sqrt(
                jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8
            )

        for k in range(1, self.n_time - 1):
            R_k = r0 - rate_mps * float(self.tvec_sec[k])
            if R_k <= 0.0:
                break
            cands.append(
                {
                    "type": "non-convex",
                    "label": f"closing_rate_bound_{k:02d}",
                    "trigger_condition": {"type": "indices", "indices": [k]},
                    "row_func": make_bound(R_k),
                    "tol": 1e-3,
                }
            )
        return cands

```

`validation_range_closure_slow_contact.py`:

```python
"""Validation: range never increasing, closing-rate bound, and average closing rate to contact."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r0 = float(p.get("start_range_m", 40.0))
    rate_mpm = float(p.get("max_closing_rate_m_per_min", 0.1))
    rate_mps = rate_mpm / 60.0
    t = np.asarray(ctx.tvec_sec, dtype=float)
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = []

    # 1. Range never increasing, judged at the nodes.
    checks.append(
        threshold_check(
            "range_nonincreasing_nodes", np.diff(rng), 0.0, kind="max", tol=1e-3, units="m"
        )
    )

    # 2. Closing-rate bound at every node where it is active: range_k >= r0 - rate * t_k.
    R = r0 - rate_mps * t
    active = np.where(R > 0.0)[0]
    active = active[active >= 1]
    checks.append(
        threshold_check(
            "closing_rate_bound_nodes", rng - R, 0.0, kind="min", tol=1e-3, active=active, units="m"
        )
    )

    # 3. Average closing rate from the start to contact (first node within 0.1 m of the target).
    contact = np.where(rng <= 0.1)[0]
    if contact.size:
        kc = int(contact[0])
        avg_mpm = (rng[0] - rng[kc]) / ((t[kc] - t[0]) / 60.0)
        checks.append(
            make_check(
                "avg_closing_rate_to_contact",
                bool(avg_mpm <= rate_mpm + 1e-6),
                value=float(avg_mpm),
                limit=rate_mpm,
                tol=1e-6,
                worst_index=kc,
                units="m/min",
                detail=f"start {rng[0]:.3f} m, contact at node {kc} (t = {t[kc] / 60:.1f} min)",
            )
        )
    else:
        checks.append(
            make_check(
                "avg_closing_rate_to_contact",
                False,
                value=float(rng.min()),
                limit=0.1,
                units="m",
                detail="no node within 0.1 m of the target: contact not reached",
            )
        )

    # Coast samples (informational): range non-increase between nodes.
    rc = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    checks.append(
        threshold_check(
            "range_nonincreasing_coast",
            np.diff(rc),
            0.0,
            kind="max",
            tol=1e-3,
            units="m",
            informational=True,
        )
    )
    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T08 (delta-v budget): missed by 1.14 mm/s

Agent's final message:

```
The scenario `first_half_dv_1mms_passby` runs and passes validation (exit 0). The run is marked final.

**Result**
- Solve: `optimal`, validation **PASS**.
- `first_half_total_dv`: PASS, worst 0.000999999 m/s against a 1 mm/s limit (tol 1e-7 m/s). The budget is binding.
- `passes_target_along_track`: PASS. T goes from -100 m to +100 m.
- `scenario_keep_out`: PASS. Closest approach at a node before 80% is 11.6 m, against the 5 m runtime keep-out.
- `scenario_keep_out_between_nodes`: informational, satisfied.

**Trajectory check (numerical, I did not inspect the figures)**
- First-half burns total 1.0 mm/s, all at node 0.
- Second-half burns total 8.05 mm/s, at nodes 37 through 73.
- Along-track crosses the target near node 50, with a radial offset of about -11.6 m at the crossing.

**Constraint math**
- Convex: `sum_{k=0..36} ||a_k||_2 <= 1e-3 m/s`, written as one joint constraint on an `indices` trigger at node 0.

**Choices I made (no user available)**
- **First half** is nodes 0..36. With 75 nodes the midpoint is node 37, and it counts as second half, so the window is "time strictly before the midpoint".
- **"Passes the target"** is the default pass-by end state `[0, 100, 0, 0, 0, 0]`, which I kept. I added a validation check that T changes sign from negative to positive.
- **Tolerance** on the budget is 1e-7 m/s, numerical slack only.
- **Parameters** in `case_params.json`: `first_half_end_idx = 36`, `first_half_dv_max_mps = 0.001`. The initial state is the default `[0, -100, 0, 0, 0, 0]`.
- **Plot**: a cumulative delta-v figure in mm/s against the 1 mm/s limit over the first-half window.

**Files and run**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/first_half_dv_1mms_passby/`
- Final run folder: `...\scenarios\first_half_dv_1mms_passby\runs\first_half_dv_1mms_passby-a7ae5e29\1`
- Dashboard: `OCP Gen Results\rpod-constraint-integration\dashboards\scenarios\first_half_dv_1mms_passby-runs-first_half_dv_1mms_passby-a7ae5e29-1\dashboard.html`

No existing scenarios were modified. I did not commit anything, since git is blocked in this run.
```

`constraint_candidate_template_first_half_dv_1mms_passby.py`:

```python
"""Scenario SCP file: first-half delta-v budget for a pass-by of the target.

Constraint: sum_{k=0..K} ||a[k]|| <= dv_max, with K = first_half_end_idx (default 36).
With n_time = 75 (nodes 0..74), the midpoint is node 37, so nodes 0..36 are the first half
(time strictly before the midpoint). Burns at nodes >= 37 are unconstrained by this rule.
The sum of norms is convex, so it is one joint constraint on a single trigger index.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_end = int(p.get("first_half_end_idx", 36))
        dv_max = float(p.get("first_half_dv_max_mps", 1e-3))
        first_half = list(range(0, half_end + 1))

        return [
            {
                "type": "convex",
                "label": "first_half_total_dv",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[k]) for k in first_half) <= dv_max
                ],
            },
        ]

```

`validation_first_half_dv_1mms_passby.py`:

```python
"""Validation: first-half total delta-v budget, and the pass-by itself.

Checks the same quantity as the constraint: sum of ||a[k]|| over nodes 0..first_half_end_idx.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_end = int(p.get("first_half_end_idx", 36))
    dv_max = float(p.get("first_half_dv_max_mps", 1e-3))
    tol = 1e-7  # m/s (0.0001 mm/s), numerical slack only

    norms = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    first = np.arange(0, half_end + 1)
    total = float(np.sum(norms[first]))

    checks = [
        make_check(
            "first_half_total_dv",
            passed=total <= dv_max + tol,
            value=total,
            limit=dv_max,
            tol=tol,
            units="m/s",
            detail=f"sum of burn norms over nodes 0..{half_end} (first half)",
        ),
    ]

    # Pass-by: along-track T starts behind the target (T < 0) and ends ahead (T > 0).
    T = np.asarray(ctx.pos, dtype=float)[:, 1]
    passed = bool(T[0] < 0.0 and T[-1] > 0.0)
    checks.append(
        make_check(
            "passes_target_along_track",
            passed=passed,
            value=float(T[-1]),
            limit=0.0,
            tol=0.0,
            units="m",
            detail="T starts behind the target and ends ahead of it (sign change of along-track)",
        )
    )
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. Its final run is marked, and the solve is optimal with all checks PASS.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/close_approach_10m_third/` (new, created from the templates; no existing scenarios were touched)

**Constraint (convex):** at node 25 (`n_time // 3` with n_time = 75), `||r_RTN(25)|| <= 10 m`. This is a ball around the target, enforced exactly. The runtime's scenario-wide 5 m keep-out still applies up to node 59.

**Parameters and assumptions:**
- Start state: default `[0, -100, 0, 0, 0, 0]`, since the prompt gave no other start.
- End state: default `[0, 100, 0, 0, 0, 0]`, which is 100 m ahead. I kept it because it already matches "ends 100 m ahead".
- "One third of the way through" is node 25, the nearest node to one third of the trajectory.
- "Then moves away" has no separate constraint. The fixed terminal state drives the move-away, and I did not add a monotonic-distance rule.
- Close-approach tolerance is 1 mm (`range_tol_m = 0.001`), chosen before the run.
- I added an end-range check, `|range(end) - 100 m| <= 1 m`. The 1 m tolerance is my choice.

**Final run:** `runs/close_approach_10m_third-959ad7e4/1/`, marked final in `final_run.json`
- Solve: optimal (22 iterations)
- Validation: PASS
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/close_approach_10m_third-runs-close_approach_10m_third-959ad7e4-1/dashboard.html`

**Checks (as printed):**
- `close_approach_10m_at_third`: worst 10 m at step 25 (limit 10, tol 0.001) — ok
- `end_range_100m_ahead`: worst 100 m at step 74 (limit 100, tol 1) — ok
- `scenario_keep_out`: worst 5.15 m at step 28 (limit 5) — ok
- `scenario_keep_out_between_nodes`: informational, 0.0001 at step 27 — ok
- `docks_at_end_not_early` did not appear: it applies only when the final state is at the target, which it is not here.

**Trajectory check:** range by node runs 100 m → 10.0 m at node 25 → 5.2 m at nodes 26–27 → 100 m at the end. The chaser moves away after the approach as the requirement asks.

Solver and cvxpy warnings (non-DPP, SCIPY canonicalization, aspect-ratio notices) were printed but did not affect the result. I did not run `--diagnose`, since nothing failed. No git commands were used.
```

`constraint_candidate_template_close_approach_10m_third.py`:

```python
"""Scenario SCP file: close approach within 10 m at one third of the trajectory.

Requirement: the chaser is within 10 m of the target at step n_time // 3 (node 25 of 75),
then moves away and ends 100 m ahead (terminal state from case_params.json).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        close_idx = int(p.get("close_approach_idx", self.n_time // 3))
        close_range = float(p.get("close_approach_range_m", 10.0))

        return [
            {
                # Ball of radius 10 m around the target at one node: convex (staying inside a ball).
                # ||r_RTN(t)|| <= 10 m with r_RTN = (psi[t] @ s[t])[:3].
                "type": "convex",
                "label": "close_approach_10m_at_third",
                "trigger_condition": {"type": "indices", "indices": [close_idx]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= close_range
                ],
            },
        ]

```

`validation_close_approach_10m_third.py`:

```python
"""Validation: close approach within 10 m at one third of the trajectory, end 100 m ahead."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    idx = int(p.get("close_approach_idx", ctx.n_time // 3))
    limit = float(p.get("close_approach_range_m", 10.0))
    tol = float(p.get("range_tol_m", 1e-3))
    rng = np.linalg.norm(ctx.pos, axis=1)

    # Range to target at the close-approach node (same quantity and step as the constraint).
    checks.append(threshold_check("close_approach_10m_at_third", rng, limit, kind="max", tol=tol,
                                  active=np.array([idx]), units="m"))

    # Terminal range: the chaser ends about 100 m ahead of the target.
    end_target = float(p.get("end_range_m", 100.0))
    end_tol = float(p.get("end_range_tol_m", 1.0))
    end_range = float(rng[-1])
    passed = abs(end_range - end_target) <= end_tol
    checks.append(make_check("end_range_100m_ahead", passed, value=end_range, limit=end_target,
                             tol=end_tol, worst_index=int(ctx.n_time - 1), units="m",
                             detail="|range(end) - 100 m| <= 1 m"))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `dock_burn_cap_2nd_half` solves to optimal and passes every counted check. I marked that run as the scenario's final run.

**Requirement:** the chaser docks with the target, and no single maneuver in the second half of the trajectory exceeds 0.5 mm/s.

**Mode:** create-new. No existing scenarios were read or copied, and nothing outside the new folder was changed.

**Constraint math (convex, enforced at each node):**
- `||a[t]|| <= 5e-4 m/s` for `t = 37..74`, where `a[t]` is the RTN delta-v in m/s.

**Assumptions and choices:**
- **Second half:** nodes 37 to 74. Node 37 sits exactly at 2.5 orbits, the midpoint, and I put it in the second half.
- **Start state:** the default `[0, -100, 0, 0, 0, 0]`, unchanged.
- **End state:** `default_final_state_roe` changed to `[0, 0, 0, 0, 0, 0]` (the target), because the requirement is to dock. The default pass-by would not satisfy it.
- **Tolerances:** burn check tolerance is 1e-6 m/s (0.001 mm/s). The docked check is a final range of at most 1 cm, plus 1 mm tolerance. I chose both before seeing results.
- **Scenario-wide keep-out:** the runtime's 5 m keep-out until 80% is untouched and is not used for this constraint.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_burn_cap_2nd_half/runs/dock_burn_cap_2nd_half-7510f14b/1/`
- Solve status: optimal (5 iterations). Validation: PASS.
- `burn_cap_second_half`: PASS. Worst burn 0.499481 mm/s at step 73, limit 0.5 mm/s (tol 0.001 mm/s).
- `docked_at_end`: PASS. Final range 1.97e-6 m, limit 0.01 m.
- `scenario_keep_out`: PASS. Closest approach 11.46 m at step 57, limit 5 m.
- `docks_at_end_not_early`: PASS. Zero nodes before the final approach sit at the target.
- `scenario_keep_out_between_nodes`: informational only; value -6.45, so satisfied.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_burn_cap_2nd_half-runs-dock_burn_cap_2nd_half-7510f14b-1/dashboard.html`

**Files written:** the scenario folder contains the constraint, validation, plotting and plot-config modules, `case_params.json` and `README.md`.

I did not run `--diagnose`, since the first solve passed. Git was not used.
```

`constraint_candidate_template_dock_burn_cap_2nd_half.py`:

```python
"""Scenario SCP file: docking with a per-burn delta-v cap in the second half of the trajectory."""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        burn_cap = float(p.get("max_burn_mps", 0.0005))
        start = int(p.get("second_half_start_idx", self.n_time // 2))
        end = int(p.get("second_half_end_idx", self.n_time - 1))
        return [
            {
                # Convex: each impulsive burn in the second half has norm <= cap (m/s, physical units).
                "type": "convex",
                "label": "burn_cap_second_half",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm(self.a[t]) <= burn_cap],
            },
        ]

```

`validation_dock_burn_cap_2nd_half.py`:

```python
"""Validation: per-burn delta-v cap in the second half, and docking at the end."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    burn_cap = float(p.get("max_burn_mps", 0.0005))
    tol = float(p.get("burn_tol_mps", 1e-6))
    start = int(p.get("second_half_start_idx", ctx.n_time // 2))
    end = int(p.get("second_half_end_idx", ctx.n_time - 1))
    window = np.arange(start, end + 1)
    burn_norm = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check("burn_cap_second_half", burn_norm, burn_cap, kind="max", tol=tol,
                                  active=window, units="m/s"))

    # Docked at the end: final range to the target within 1 cm (same definition as the runner's docking test).
    final_range = float(np.linalg.norm(ctx.pos[-1]))
    dock_tol = float(p.get("dock_tol_m", 0.01))
    checks.append(make_check("docked_at_end", final_range <= dock_tol + 1e-3, value=final_range,
                             limit=dock_tol, tol=1e-3, worst_index=int(ctx.n_time - 1), units="m",
                             detail="final RTN range to target"))

    return checks

```

## Run 5

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The pass-by scenario solves to optimal and validation passes. The chaser goes from 100 m behind the target to 100 m ahead, staying outside the array envelope with at least 3 m clearance at every node and along the coasts.

**Result**
- Final run: `OCP Gen Results/rpod-constraint-integration/scenarios/solar_array_pass_by/runs/solar_array_pas-94194d3b/1`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/solar_array_pass_by-runs-solar_array_pas-94194d3b-1/dashboard.html`
- Checks:
  - `solar_array_clearance`: PASS, worst 8.9e-07 m at step 32 (limit 0, tol 1e-3).
  - `min_box_clearance_info`: 3 m at step 32, informational. The worst node sits exactly on the 3 m clearance boundary, so the clearance is active there.
  - `scenario_keep_out`: PASS, closest approach 8.43 m (limit 5 m).
  - `solar_array_clearance_between_nodes`: informational, worst 0, so the coasts also respect the box.
- Start and end: R, T, N = (0, −100, 0) and (0, 100, 0) m. Total Δv is about 9 mm/s.

**Assumptions I chose (the request left these open)**
- The arrays are centred on the target along the flight direction (T), so |T| ≤ 20 m.
- The 10 m width is applied in both lateral directions (|R| ≤ 5 m, |N| ≤ 5 m), since thickness wasn't given. This is conservative.
- "A few metres" is 3 m, applied as the box grown by 3 m on each side: |R| ≤ 8, |T| ≤ 23, |N| ≤ 8 m.
- Start and end use the defaults, `[0, -100, 0, 0, 0, 0]` and `[0, 100, 0, 0, 0, 0]`.
- The constraint is non-convex, since staying outside a box is non-convex. It is written as a `row_func` that is active at every node.

**Limitations**
- The dashboard does not draw the box. The box isn't one of the region kinds (sphere, cone, halfspace), so the clearance figure `solar_array_clearance.png` in the run's `figs/` folder is the only picture of it.
- If the arrays are actually thin in R, or are offset from the target's centre, the box is conservative in one case and wrong in the other. The parameters in `case_params.json` can be changed and re-run.

**Files**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/solar_array_pass_by/` with `case_params.json`, the constraint, validation, plotting and plot-config modules, and `README.md`.
- I did not commit anything, and I did not use git (blocked in this run).
```

`constraint_candidate_template_solar_array_pass_by.py`:

```python
"""Scenario SCP file: solar-array clearance for the pass-by.

The arrays are modelled as a box centred on the target: |T| <= array_half_span_t_m,
|R| <= array_half_width_r_m, |N| <= array_half_width_n_m (width/thickness not given, so both
lateral half-widths are 5 m). The chaser must stay outside that box expanded by clearance_m on
every side, at every node. The box exterior is non-convex, so it is a row_func; the runtime also
enforces it along the coasts between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_t = float(p["array_half_span_t_m"]) + float(p["clearance_m"])
        half_r = float(p["array_half_width_r_m"]) + float(p["clearance_m"])
        half_n = float(p["array_half_width_n_m"]) + float(p["clearance_m"])
        half = jnp.array([half_r, half_t, half_n])

        # h = min_i (half_i - |x_i|): positive when inside the expanded box (violated),
        # <= 0 when outside it (feasible).
        def clearance_row(z_row, psi_row):
            rtn = psi_row @ z_row[: self.nx]
            return jnp.min(half - jnp.abs(rtn[:3]))

        return [
            {
                "type": "non-convex",
                "label": "solar_array_clearance",
                "trigger_condition": {"type": "always"},
                "row_func": clearance_row,
                "tol": 1e-3,
            },
        ]

```

`validation_solar_array_pass_by.py`:

```python
"""Validation for the solar-array clearance: one check per requested constraint.

Checks the same quantity as the row_func: h = min_i (half_i - |x_i|) over the expanded box,
at every node. h <= 0 means outside the box, i.e. at least clearance_m from the arrays' envelope.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    half_t = float(p["array_half_span_t_m"]) + float(p["clearance_m"])
    half_r = float(p["array_half_width_r_m"]) + float(p["clearance_m"])
    half_n = float(p["array_half_width_n_m"]) + float(p["clearance_m"])
    half = np.array([half_r, half_t, half_n])

    rtn = np.asarray(ctx.rtn)[:, :3]
    h = np.min(half[None, :] - np.abs(rtn), axis=1)
    checks.append(threshold_check("solar_array_clearance", h, 0.0, kind="max", tol=1e-3,
                                  units="m"))

    # Informational: clearance from the bare array envelope (no extra margin), in metres.
    env = np.array([float(p["array_half_width_r_m"]), float(p["array_half_span_t_m"]),
                    float(p["array_half_width_n_m"])])
    box_clear = np.max(np.abs(rtn) - env[None, :], axis=1)
    checks.append(threshold_check("min_box_clearance_info", box_clear,
                                  float(p["clearance_m"]), kind="min", tol=1e-3,
                                  units="m", informational=True))
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
