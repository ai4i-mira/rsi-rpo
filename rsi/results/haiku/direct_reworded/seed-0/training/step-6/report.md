# Report

3 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> We're flying a pass of a satellite whose solar arrays extend about 50 m along the flight direction and are roughly 12 m wide, and the plan should stay a few metres clear of the arrays the whole way and end 100 m ahead of it.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 2.81 m

Agent's final message:

```
The flyby scenario `solar_array_flyby` solves to optimal and passes validation. It is marked as the final run.

**Result**
- Solve status: optimal in 3 iterations. Validation: PASS.
- Closest approach to the arrays is 3.00 m at node 29, exactly the required clearance.
- The chaser ends at (0, 100, 0) m, within 4e-8 m of the target.
- The runner's `scenario_keep_out` check passes at 6.5 m, against the 5 m requirement.
- Between nodes, the coast samples dip to 2.99977 m, which is inside the 1e-3 m tolerance. The informational between-node check for the array keep-out is 2.3e-4 m, also inside tolerance.
- Final run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/solar_array_flyby/runs/solar_array_flyby__params-57a11183cf/second/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/solar_array_flyby-runs-solar_array_flyby__params-57a11183cf-second/dashboard.html`

The trajectory passes radially above the array plate, staying just outside 3 m in R at the array edges and clearing by about 6 m mid-array.

**Assumptions I chose (the request did not specify these)**
- The arrays are a zero-thickness plate at R = 0 in the T–N plane. Along-track (T) is the 50 m length, and the 12 m width is taken along cross-track (N).
- "A few metres" is 3 m. The keep-out is the plate inflated by 3 m: |T| ≤ 28, |N| ≤ 9, |R| ≤ 3 m. Being outside that box guarantees at least 3 m of Euclidean clearance.
- The keep-out applies at every step, and the runtime enforces it along the coasts.
- Start stays at the default 100 m behind the target, since the request gave no start. End stays at the default 100 m ahead, which matches "end 100 m ahead".

If the arrays are actually 12 m wide along R rather than N, the keep-out should be redone with the widths swapped.

**Run history**
- The first run (`--tag first`) solved and passed, but crashed in the summary printer. My informational coast check reported an index into the coast samples, which the printer read as a node index. I fixed the check to report by value only and re-ran as `--tag second`.
- Both run folders are kept, as the skill requires.

**Not done**
- I did not commit anything, since git is blocked in this run and you did not ask for a commit.
```

`constraint_candidate_template_solar_array_flyby.py`:

```python
"""Scenario SCP file: solar-array flyby keep-out (solar_array_flyby).

State order: ROE, psi maps to RTN = [R, T, N, Rdot, Tdot, Ndot]; position indices R = 0, T = 1, N = 2.

The arrays are a zero-thickness plate in the T-N plane at R = 0: |T| <= half_length, |N| <= half_width.
The keep-out is the plate inflated by the clearance, a box:
    |T| <= half_length + clearance   (index 1)
    |N| <= half_width + clearance    (index 2)
    |R| <= clearance                 (index 0)
Staying outside this box keeps the chaser at least `clearance` from the plate (Euclidean), at every node
and, through the runtime's between-node enforcement, along the coasts.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_len = float(p.get("array_half_length_m", 25.0))
        half_wid = float(p.get("array_half_width_m", 6.0))
        clr = float(p.get("array_clearance_m", 3.0))
        box_T = half_len + clr   # |T| bound, index 1
        box_N = half_wid + clr   # |N| bound, index 2
        box_R = clr              # |R| bound, index 0

        def inside_margin(z_row, psi_row):
            # Positive only when the point is inside the keep-out box (all three bounds hold).
            rtn = psi_row @ z_row[:self.nx]
            R, T, N = rtn[0], rtn[1], rtn[2]
            aT = jnp.sqrt(T ** 2 + 1e-8)
            aN = jnp.sqrt(N ** 2 + 1e-8)
            aR = jnp.sqrt(R ** 2 + 1e-8)
            return jnp.minimum(jnp.minimum(box_T - aT, box_N - aN), box_R - aR)

        return [
            {
                "type": "non-convex",
                "label": "array_keep_out",
                "trigger_condition": {"type": "always"},
                # feasible when <= 0 (outside the box)
                "row_func": inside_margin,
                "tol": 1e-3,
            },
        ]

```

`validation_solar_array_flyby.py`:

```python
"""Validation for solar_array_flyby: independent form of the array clearance (Euclidean distance to the plate).

Plate: R = 0, |T| <= array_half_length_m, |N| <= array_half_width_m (named columns, not the constraint's box).
Clearance = Euclidean distance from the point to that plate. The keep-out box in the constraint is a subset
of the points with clearance >= array_clearance_m, so the two agree.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def array_clearance(points, half_len, half_wid):
    """Euclidean distance [m] from RTN points (n,3) to the zero-thickness plate R=0, |T|<=half_len, |N|<=half_wid."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    R = points[:, 0]
    T = points[:, 1]
    N = points[:, 2]
    dT = np.maximum(np.abs(T) - half_len, 0.0)
    dN = np.maximum(np.abs(N) - half_wid, 0.0)
    return np.sqrt(R ** 2 + dT ** 2 + dN ** 2)


def run_all_validations(ctx):
    p = ctx.params
    half_len = float(p.get("array_half_length_m", 25.0))
    half_wid = float(p.get("array_half_width_m", 6.0))
    clr = float(p.get("array_clearance_m", 3.0))
    end_ahead = float(p.get("end_ahead_m", 100.0))
    end_tol = float(p.get("end_ahead_tol_m", 1.0))
    checks = []

    # Probe: hand-picked points classified before trusting the check.
    #   inside the plate (must be closer than clr): plate centre and a point 1 m above it
    #   outside (must be >= clr): 12 m off the plate in N, 5 m above it in R, and 100 m behind
    probe_in = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    probe_out = np.array([[0.0, 0.0, 12.0], [5.0, 0.0, 0.0], [0.0, -100.0, 0.0]])
    d_in = array_clearance(probe_in, half_len, half_wid)
    d_out = array_clearance(probe_out, half_len, half_wid)
    probe_ok = bool(np.all(d_in < clr) and np.all(d_out >= clr))
    checks.append(make_check(
        "array_clearance_probe", probe_ok, value=float(np.min(d_out)), limit=clr, tol=0.0, units="m",
        detail=f"inside probe distances {np.round(d_in, 3).tolist()} m, outside {np.round(d_out, 3).tolist()} m",
        informational=True))

    # Every node: clearance from the arrays >= clr (judged at the nodes).
    d_nodes = array_clearance(ctx.pos, half_len, half_wid)
    checks.append(threshold_check(
        "array_clearance_nodes", d_nodes, clr, kind="min", tol=1e-3, units="m",
        detail=f"Euclidean distance to plate |T|<={half_len:g} m, |N|<={half_wid:g} m at R=0, all nodes"))

    # Coasts between nodes (sampled): informational, the runtime's auto check also covers this.
    if getattr(ctx, "coast_pos", None) is not None and len(ctx.coast_pos) > 0:
        # The coast samples are finer than the nodes, so the worst sample is reported by value only
        # (worst_index would point into the coast-sample array, not the node array).
        d_coast = array_clearance(ctx.coast_pos, half_len, half_wid)
        worst_coast = float(np.min(d_coast))
        checks.append(make_check(
            "array_clearance_coast", worst_coast >= clr - 1e-3, value=worst_coast, limit=clr, tol=1e-3, units="m",
            informational=True, detail=f"worst of {d_coast.size} coast samples between nodes (informational)"))

    # End position: 100 m ahead of the target (along-track T).
    end = np.asarray(ctx.pos[-1], dtype=float)
    err = float(np.linalg.norm(end - np.array([0.0, end_ahead, 0.0])))
    checks.append(make_check(
        "end_100m_ahead", err <= end_tol, value=err, limit=end_tol, tol=0.0, units="m",
        worst_index=int(ctx.n_time - 1),
        detail=f"final RTN position [{end[0]:.3f}, {end[1]:.3f}, {end[2]:.3f}] m, target [0, {end_ahead:g}, 0] m"))

    return checks

```

## Run 2

Request:

> Close from about 60 m to contact, averaging no more than roughly 12 cm per minute, and never let the range increase over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 30.8 mm/s
- T10 (other constraint): missed by 4.2 m

Agent's final message:

```
The `--diagnose` run was stopped after it hit the background time limit. It produced no `diagnose.json` and no output, so I have no per-constraint attribution. It had already used the longest allowed timeout, so I did not restart it.

The scenario's result is unchanged. The final run is `slow_close_60m/runs/slow_close_60m__params-b339a1dc13/coast-check-fixed`, with validation **FAIL**. The closing-pace checks fail: the chaser reaches contact at 452.5 min and averages 13.26 cm/min, against the 12 cm/min limit. The horizon is about 458.7 min, so 12 cm/min over 60 m needs about 500 min and cannot be met. The range-non-increasing check passes at the nodes.

To find out which constraint causes the failure, the diagnosis needs to be re-run with a longer timeout or in a separate session. The likely answer is the closing-pace constraints, but that is not confirmed by a run.
```

`constraint_candidate_template_slow_close_60m.py`:

```python
"""Scenario SCP file: slow close from about 60 m to contact.

Constraints (RTN, target at origin; R = index 0, T = index 1, N = index 2):
  range_non_increasing   : d|r|/dt <= 0 on every node and coast, with rdot = (r . v) / |r|
  closing_pace_node_k    : cumulative average closing rate from the start up to node k is at most
                           rate = closing_rate_cm_per_min / 6000 m/s, i.e.
                           |r_k| >= start_range_m - rate * t_k   (k = 0 .. n_time-2)
"""
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        rate = float(p.get("closing_rate_cm_per_min", 12.0)) / 6000.0  # m/s
        r0 = float(p.get("start_range_m", 60.0))
        nx = self.nx

        def rdot_row(z_row, psi_row):
            rtn = psi_row @ z_row[:nx]
            r = rtn[:3]
            v = rtn[3:6]
            # feasible when <= 0: range does not increase (m/s)
            return jnp.dot(r, v) / jnp.sqrt(jnp.sum(r ** 2) + 1e-8)

        cands = [
            {
                "type": "non-convex",
                "label": "range_non_increasing",
                "trigger_condition": {"type": "always"},
                "row_func": rdot_row,
                "tol": 1e-5,  # m/s, for the automatic between-node check
            }
        ]

        # Cumulative average closing pace: (r0 - |r_k|) / t_k <= rate  <=>  |r_k| >= r0 - rate * t_k.
        # Non-convex rows exist for nodes 0 .. n_time-2 only; the terminal node is checked in validation.
        for k in range(self.n_time - 1):
            r_min_k = r0 - rate * float(self.tvec_sec[k])

            def pace_row(z_row, psi_row, _r=r_min_k):
                pos = (psi_row @ z_row[:nx])[:3]
                # feasible when <= 0: the range is at least _r (m)
                return _r - jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)

            cands.append({
                "type": "non-convex",
                "label": f"closing_pace_node_{k:02d}",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "row_func": pace_row,
                "coast": False,
                "tol": 1e-3,
            })

        return cands

```

`validation_slow_close_60m.py`:

```python
"""Validation for slow_close_60m: range non-increasing, cumulative closing pace, contact average."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    rate = float(p.get("closing_rate_cm_per_min", 12.0)) / 6000.0  # m/s
    r0 = float(p.get("start_range_m", 60.0))
    contact_r = float(p.get("contact_range_m", 0.01))
    t = np.asarray(ctx.tvec_sec, dtype=float)
    rng = np.linalg.norm(ctx.pos, axis=1)
    n = ctx.n_time
    checks = []

    # 1. Range never increases between consecutive nodes (m), counted.
    checks.append(threshold_check("range_non_increasing_nodes", np.diff(rng), 0.0, kind="max",
                                  tol=1e-3, units="m"))

    # 2. Cumulative average closing rate from the start to each node k = 0 .. n-2 (m/s), counted.
    avg_cum = np.zeros(n)
    avg_cum[1:] = (r0 - rng[1:]) / t[1:]
    checks.append(threshold_check("closing_pace_cumulative", avg_cum[:n - 1], rate, kind="max",
                                  tol=1e-6, units="m/s"))

    # 3. Average closing rate over the whole stretch from 60 m to contact (m/s), counted.
    hit = np.nonzero(rng <= contact_r)[0]
    k_c = int(hit[0]) if hit.size else n - 1
    t_c = t[k_c]
    avg_contact = (r0 - rng[k_c]) / t_c if t_c > 0 else np.inf
    checks.append(make_check("closing_pace_to_contact", avg_contact <= rate + 1e-6,
                             value=avg_contact, limit=rate, tol=1e-6, worst_index=k_c,
                             units="m/s",
                             detail=f"contact node {k_c} at {t_c / 60:.1f} min; "
                                    f"average {avg_contact * 6000:.3f} cm/min"))

    # 4. Informational: radial rate on the coast between nodes (m/s), not counted.
    cp = np.asarray(ctx.coast_pos, dtype=float)
    cv = np.asarray(ctx.coast_vel, dtype=float)
    cr = np.linalg.norm(cp, axis=1)
    rdot_coast = np.sum(cp * cv, axis=1) / np.maximum(cr, 1e-8)
    # Coast samples are not node-indexed, so report the worst value without a step index.
    worst_rdot = float(np.max(rdot_coast))
    checks.append(make_check("range_rate_coast", worst_rdot <= 1e-5, value=worst_rdot, limit=0.0,
                             tol=1e-5, units="m/s", informational=True,
                             detail="max radial rate over the 50-sample coasts between nodes"))

    return checks

```

## Run 3

Request:

> Could you please plan a trajectory in which the chaser comes within 16 m of the target one third of the way through, and then moves away to finish 100 m ahead?

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The trajectory is planned and passes: the chaser is at 16 m from the target at one third of the way through, and finishes 100 m ahead.

**Result:** `close_approach_16m_third`, solve status `optimal` (2 SCP iterations), validation PASS.
- `close_approach_16m`: worst range 16 m at step 25 (limit 16 m).
- `final_100m_ahead`: final along-track position 100 m at step 74 (informational).
- `scenario_keep_out`: minimum 7.87 m at step 34, against the 5 m scenario-wide keep-out. It passes.

**Files** (in `OCP Gen Results/rpod-constraint-integration/scenarios/close_approach_16m_third/`):
- `constraint_candidate_template_close_approach_16m_third.py`, `validation_…py`, `plotting_…py`, `plot_config_…py`, `case_params.json`, `README.md`.
- Run output: `runs/close_approach_16m_third__close_approach_idx-25__close_approach_radius_m-16/1/`.
- Dashboard: `dashboards/scenarios/close_approach_16m_third-runs-…/dashboard.html`.

**Decisions I made, since no one was available to ask:**
- **Mode:** create-new, from the templates. There was no source scenario.
- **"One third of the way through":** node 25 of 75, which is `n_time // 3`. The 16 m limit is a ball constraint at that single node. The path is otherwise free, so the chaser may leave the ball afterwards.
- **"Within 16 m":** interpreted as `≤ 16 m` at that node. It is active there, so the optimizer sits on the boundary (worst value exactly 16 m).
- **"100 m ahead":** the default terminal state `[0, 100, 0, 0, 0, 0]` ROE, set explicitly in `case_params.json`. The `final_100m_ahead` check is informational only; the solver enforces the terminal state.
- **Start:** the default 100 m behind the target, `[0, -100, 0, 0, 0, 0]`.
- **Scenario-wide keep-out:** left at its default 5 m until 80% of the trajectory. I did not change it.

I did not mark this as the final run, and I did not use git. The `findfont: Segoe UI` lines in the output are harmless font warnings.
```

`constraint_candidate_template_close_approach_16m_third.py`:

```python
"""Scenario SCP file: close approach to 16 m at one third of the trajectory, then pass-by to 100 m ahead.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. The terminal state (100 m ahead of the
target, along +T) comes from case_params.json via default_final_state_roe.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("close_approach_radius_m", 16.0))
        idx = int(p.get("close_approach_idx", self.n_time // 3))

        return [
            # Convex: the chaser is inside a 16 m ball around the target at node idx.
            # Only that single node is constrained; the rest of the path is free, so the
            # chaser may leave the ball afterwards and continue to the final state.
            {
                "type": "convex",
                "label": "close_approach_16m",
                "trigger_condition": {"type": "indices", "indices": [idx]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= radius
                ],
            },
        ]

```

`validation_close_approach_16m_third.py`:

```python
"""Validation for close_approach_16m_third: one check per requested constraint."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    radius = float(p.get("close_approach_radius_m", 16.0))
    idx = int(p.get("close_approach_idx", ctx.n_time // 3))
    active = np.array([idx])

    # Range to target at the one-third node must be within the radius.
    checks.append(threshold_check(
        "close_approach_16m", np.linalg.norm(ctx.pos, axis=1), radius,
        kind="max", tol=1e-3, active=active, units="m"))

    # Final state: 100 m ahead of the target along +T (informational sanity check).
    final_T = float(ctx.pos[-1, 1])
    target_T = float(p.get("default_final_state_roe", [0, 100, 0, 0, 0, 0])[1])
    checks.append(make_check(
        "final_100m_ahead", abs(final_T - target_T) <= 1.0, value=final_T, limit=target_T,
        tol=1.0, worst_index=ctx.n_time - 1, units="m", informational=True,
        detail="final along-track position vs the requested 100 m ahead"))

    return checks

```

## Run 4

Request:

> Plan a trajectory that finishes with the chaser spacecraft docking with the target, where no single maneuver during the second half of the trajectory uses more than 0.45 millimetres per second of delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The trajectory plans a docking approach with every second-half burn under 0.45 mm/s. The final run passes validation, and the solve status is optimal.

**Result** (scenario `dock_dv_cap_second_half`, run `dock_dv_cap_second_half__params-d65310c961/1`, marked final)

| Check | Result | Limit | Status |
|---|---|---|---|
| `second_half_dv_cap` | worst burn 0.449821 mm/s at step 73 | 0.45 mm/s (+1e-7 m/s tol) | ok |
| `docks_at_end_position` | 3.2e-7 m at step 74 | 0.01 m | ok |
| `docks_at_end_velocity` | 3.5e-13 m/s at step 74 | 1e-4 m/s | ok |
| `scenario_keep_out` | min 12.85 m at step 58 | 5 m | ok |
| `docks_at_end_not_early` | 0 early-docked nodes | 0 | ok |

The run took 27 SCP iterations. The dashboard is at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_dv_cap_second_half-runs-dock_dv_cap_second_half__params-740e0b5d3f/dashboard.html`.

**Decisions I made, since no one was available to ask:**
- **Second half:** nodes with `i/(n-1) >= 0.5`, inclusive, so nodes 37–74 of 75. The node at exactly the midpoint is included, which is the conservative reading.
- **Cap:** a convex `||a_i|| <= 4.5e-4 m/s` on each of those nodes. The impulse `a` is in m/s, so 0.45 mm/s is 4.5e-4 m/s.
- **Docking:** I changed `default_final_state_roe` from the pass-by default `[0,100,0,0,0,0]` to zero, because the requirement is to dock. The start state stays at the default `[0,-100,0,0,0,0]`.
- **Tolerances:** I chose these before running. The cap check uses 1e-7 m/s. The terminal check uses 1 cm in position and 0.1 mm/s in speed.
- **Scope:** the requirement doesn't say how the approach should look, so I added no other constraints. The only ones in effect are the cap, the docking terminal state, and the runtime's built-in 5 m keep-out until 80% of the trajectory.

**Files:** everything is in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_dv_cap_second_half/`: `case_params.json`, the constraint, validation, plotting and plot-config modules, and `README.md`. I did not modify any shared runtime code or templates. Git was not used.
```

`constraint_candidate_template_dock_dv_cap_second_half.py`:

```python
"""Scenario SCP file: per-maneuver delta-v cap in the second half of the trajectory.

Second half = nodes i with i/(n_time-1) >= second_half_start_frac (inclusive), i.e. nodes
i0 .. n_time-1. Each burn in that window satisfies ||a[i]|| <= dv_cap (m/s). The norm bound is convex.
Docking at the end is the terminal state (default_final_state_roe = 0 in case_params.json).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        dv_cap = float(p.get("dv_cap_mm_s", 0.45)) * 1e-3  # mm/s -> m/s (a is in m/s)
        i0 = int(np.ceil(float(p.get("second_half_start_frac", 0.5)) * (self.n_time - 1)))
        last = self.n_time - 1
        return [
            {
                "type": "convex",
                "label": "second_half_dv_cap",
                "trigger_condition": {"type": "time_window_idx", "start": i0, "end": last, "end_inclusive": True},
                "constraint": lambda t: [cp.norm(self.a[t]) <= dv_cap],
            },
        ]

```

`validation_dock_dv_cap_second_half.py`:

```python
"""Validation: per-maneuver delta-v cap in the second half, and docking at the end.

Same node window as the constraint: i0 = ceil(second_half_start_frac * (n_time-1)), nodes i0..n_time-1.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    dv_cap = float(p.get("dv_cap_mm_s", 0.45)) * 1e-3  # m/s
    dv_tol = float(p.get("dv_tol_m_s", 1e-7))
    i0 = int(np.ceil(float(p.get("second_half_start_frac", 0.5)) * (ctx.n_time - 1)))
    active = np.arange(i0, ctx.n_time)

    # Magnitude of each impulsive burn, computed from the actions directly (m/s).
    burn_mag = np.linalg.norm(ctx.a, axis=1)
    checks = [
        threshold_check("second_half_dv_cap", burn_mag, dv_cap, kind="max",
                        tol=dv_tol, active=active, units="m/s",
                        detail=f"every burn from node {i0} to {ctx.n_time - 1} (cap {dv_cap * 1e3:g} mm/s)"),
    ]

    # Docking at the end: final position and velocity at the target.
    final_pos = float(np.linalg.norm(ctx.pos[-1]))
    final_vel = float(np.linalg.norm(ctx.vel[-1]))
    pos_tol = float(p.get("dock_pos_tol_m", 0.01))
    vel_tol = float(p.get("dock_vel_tol_m_s", 1e-4))
    checks.append(make_check("docks_at_end_position", final_pos <= pos_tol, value=final_pos,
                             limit=pos_tol, units="m", worst_index=ctx.n_time - 1,
                             detail="final node distance to target"))
    checks.append(make_check("docks_at_end_velocity", final_vel <= vel_tol, value=final_vel,
                             limit=vel_tol, units="m/s", worst_index=ctx.n_time - 1,
                             detail="final node relative speed to target"))
    return checks

```

## Run 5

Request:

> The chaser is on a close-proximity pass of the target and has a tight early fuel allowance, so plan a fly-by that uses at most 1.4 mm/s of total delta-v across the first half of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The fly-by scenario solved to optimal and passes its validation. The final run is marked with `--final`.

**Result:** `flyby_early_dv_budget`, run folder `OCP Gen Results/rpod-constraint-integration/scenarios/flyby_early_dv_budget/runs/.../1`

- `early_dv_budget`: **PASS**. The first-half delta-v totals 1.4000 mm/s against the 1.4 mm/s limit, within the 0.001 mm/s tolerance. The budget is fully used, so the solver spends all of it.
- `scenario_keep_out` (runtime, 5 m until 80%): **PASS**. Closest node is 12.03 m from the target.
- `closest_node_range` (informational): 12.03 m at node 50 (3.38 orbits).
- Solver log and figures are in the run folder, including `cumulative_dv_vs_early_budget.png`.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/flyby_early_dv_budget-runs-flyby_early_dv_budget__early_dv_bu-6cd2fdd53f/dashboard.html`

**Choices I made, since no one was available to ask:**
- **Budget meaning:** the sum of impulse magnitudes ‖a_i‖ (m/s) over the early nodes. I did not use the net vector change.
- **First half:** nodes with idx/(n−1) ≤ 0.5, so nodes 0–37 of 75, with the boundary node included (per the window rule in the learned rules).
- **Enforcement:** one convex row at node 0 that sums the norms over those nodes. The validator recomputes the sum from the solver's actions, not from the constraint expression.
- **Tolerance:** 0.001 mm/s (1e-6 m/s), chosen before the solve.
- **Fly-by geometry:** I kept the default states (start 100 m behind, end 100 m ahead). The request gave no standoff distance, so I added none. The pass comes out at 12 m, which is not very close. If you want a tighter standoff, that needs its own constraint and a stated distance.

I did not commit anything, and I did not use git in this run.
```

`constraint_candidate_template_flyby_early_dv_budget.py`:

```python
"""Scenario SCP file: fly-by with a tight early delta-v budget.

Constraint (convex, one row): sum over the early nodes of ||a[i]|| <= budget (m/s).
Early nodes: idx/(n_time-1) <= early_window_end_frac (inclusive boundary, see README).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        budget = float(p.get("early_dv_budget_mm_s", 1.4)) * 1e-3  # mm/s -> m/s
        frac = float(p.get("early_window_end_frac", 0.5))
        # node fraction idx/(n_time-1) <= frac, boundary node included
        last = int(np.floor(frac * (self.n_time - 1) + 1e-9))
        early = list(range(0, last + 1))
        return [
            {
                "type": "convex",
                "label": "early_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},  # one row carries the whole sum
                "constraint": lambda t: [sum(cp.norm(self.a[i]) for i in early) <= budget],
            },
        ]

```

`validation_flyby_early_dv_budget.py`:

```python
"""Validation: early delta-v budget (same node set and units as the constraint) plus an informational
closest-approach report for the fly-by."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    budget_mps = float(p.get("early_dv_budget_mm_s", 1.4)) * 1e-3
    tol_mps = float(p.get("early_dv_tol_mm_s", 0.001)) * 1e-3
    frac = float(p.get("early_window_end_frac", 0.5))

    node_frac = np.arange(ctx.n_time) / (ctx.n_time - 1)
    early = np.flatnonzero(node_frac <= frac + 1e-9)
    dv_norm = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)  # independent of the solver's expression
    total = float(np.sum(dv_norm[early]))

    checks = [
        make_check(
            "early_dv_budget",
            total <= budget_mps + tol_mps,
            value=total,
            limit=budget_mps,
            tol=tol_mps,
            units="m/s",
            detail=f"sum of ||a|| over nodes 0..{int(early[-1])} (idx/(n-1) <= {frac:g}); "
                   f"total {total * 1e3:.4f} mm/s vs {budget_mps * 1e3:g} mm/s",
        )
    ]

    rng = np.linalg.norm(np.asarray(ctx.pos, dtype=float), axis=1)
    k = int(np.argmin(rng))
    checks.append(
        make_check(
            "closest_node_range",
            True,
            value=float(rng[k]),
            units="m",
            worst_index=k,
            detail=f"closest node to target at node {k} (t = {ctx.tvec_sec[k] / ctx.tvec_sec[-1] * 5:.2f} orbits), "
                   f"range {rng[k]:.2f} m; informational",
            informational=True,
        )
    )
    return checks

```

## Run 6

Request:

> The chaser must never leave a small box about 7 m across while holding roughly 30 m behind the target for about one orbit somewhere in the middle of the trajectory, and after that hold it should dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes: the chaser holds inside a 7 m box centred 30 m behind the target through orbit 2 to orbit 3, then docks. The final run is `coast_enforced_checked`, marked final, with solve status optimal (3 iterations) and validation PASS.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/hold_box_30m_then_dock/runs/hold_box_30m_then_dock__params-bcd9fc2b30/coast_enforced_checked/`
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/hold_box_30m_then_dock-runs-hold_box_30m_then_dock__params-bc-29469ac28a/dashboard.html`

**Checks as printed by the final run:**
- `hold_box_inside_nodes`: ok, worst 3.5 m at step 30 (limit 3.5 m, tol 1e-3)
- `hold_box_inside_coast`: ok (informational), worst 3.5 m on the coasts inside the window
- `hold_box_coast_between_nodes`: ok (informational), worst −0.0037 m
- `scenario_keep_out_between_nodes`: ok (informational), worst −8.17
- `scenario_keep_out`: ok, closest approach 13.17 m (limit 5 m)
- `docks_at_end_not_early`: ok, 0 early-docked nodes

**Interpretation and choices:**
- "Small box about 7 m across" is a cube of edge 7 m (half-width 3.5 m per axis).
- "Roughly 30 m behind" puts the box centre at T = −30 m (behind = −T, index 1).
- "Middle, about one orbit" is orbit 2 to orbit 3 of the 5-orbit horizon. The window is node-based: nodes 30 through 44.
- The default final state is changed from a 100 m pass-by to `[0,0,0,0,0,0]`, the target itself, so the chaser docks.
- The initial state is the default `[0,-100,0,0,0,0]`.

**Constraint form:**
- A convex box constraint on the hold nodes, `|R| ≤ 3.5`, `|T+30| ≤ 3.5`, `|N| ≤ 3.5`.
- A non-convex row `hold_box_coast`, enforced along each coast from node 30 to node 44, so the chaser does not leave the box between nodes either.

**Run history:** three runs were made and all are kept.
- `params-bcd9fc2b30/1`: convex box only. It passed, but the coast sampled 3.65 m from the centre, so I added the coast row.
- `params-bcd9fc2b30/coast_enforced`: added the coast row. Its informational coast check still read 3.66 m, which I traced to a bug in my validator. It included a partial coast from node 29 to node 30, which the constraint does not cover.
- `params-bcd9fc2b30/coast_enforced_checked`: validator fixed to use the constraint's own node span. This is the final run.

**Limitation:** the hold window starts at node 30 (2.027 orbits), not exactly at 2.0 orbits, because node 30 is the first node at or after 2 orbits. The window ends at node 44 (2.973 orbits).

Files are in `OCP Gen Results/rpod-constraint-integration/scenarios/hold_box_30m_then_dock/`. Nothing was committed, and git was not used.
```

`constraint_candidate_template_hold_box_30m_dock.py`:

```python
"""Scenario SCP file: hold box about 30 m behind the target during one mid-trajectory orbit.

Frame: RTN, target at the origin. Index mapping: R = pos[0], T = pos[1], N = pos[2];
behind = -T = index 1, so the hold centre is at T = -hold_center_behind_m.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        behind = float(p.get("hold_center_behind_m", 30.0))   # hold centre at T = -behind
        half = 0.5 * float(p.get("hold_box_edge_m", 7.0))      # half-width of the cube
        period = float(self.tvec_sec[-1]) / 5.0                # horizon is five target orbits
        t_start = float(p.get("hold_start_orbit", 2.0)) * period
        t_end = float(p.get("hold_end_orbit", 3.0)) * period

        # Convex: the box is an intersection of slabs |R| <= h, |T + behind| <= h, |N| <= h.
        # Enforced exactly at the nodes inside the hold window.
        def box_excursion(z_row, psi_row):
            # Non-convex row (feasible when <= 0): the largest per-axis excursion from the hold
            # centre minus the half-width. Its max over three slabs is convex, and the runtime
            # enforces it along each coast between hold nodes as well.
            x = psi_row @ z_row[:self.nx]
            return jnp.max(jnp.stack([
                jnp.abs(x[0]) - half,          # R
                jnp.abs(x[1] + behind) - half,  # T (behind = -T)
                jnp.abs(x[2]) - half,          # N
            ]))

        return [
            {
                "type": "convex",
                "label": "hold_box_inside",
                "trigger_condition": {
                    "type": "time_window_sec",
                    "start_sec": t_start,
                    "end_sec": t_end,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.abs((self.psi[t] @ self.s[t])[0]) <= half,            # R
                    cp.abs((self.psi[t] @ self.s[t])[1] + behind) <= half,   # T (behind = -T)
                    cp.abs((self.psi[t] @ self.s[t])[2]) <= half,            # N
                ],
            },
            {
                # Rows are coasts: row k is the coast from node k to k+1. The last hold node's
                # row would run past the window, so the window end is exclusive here.
                "type": "non-convex",
                "label": "hold_box_coast",
                "trigger_condition": {
                    "type": "time_window_sec",
                    "start_sec": t_start,
                    "end_sec": t_end,
                    "end_inclusive": False,
                },
                "row_func": box_excursion,
            },
        ]

```

`validation_hold_box_30m_dock.py`:

```python
"""Validation: the chaser stays inside the 7 m hold box during orbit 2 to orbit 3 (nodes),
plus an informational check of the coast samples between those nodes.

Computed from ctx.pos directly (R = pos[:, 0], T = pos[:, 1], N = pos[:, 2]), not from the
constraint's expression. Box: |R| <= h, |T + behind| <= h, |N| <= h, i.e. the infinity-norm
distance from the centre (0, -behind, 0) is <= h.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _window_mask(tvec, t0, t1):
    return (tvec >= t0 - 1e-6) & (tvec <= t1 + 1e-6)


def run_all_validations(ctx):
    p = ctx.params
    behind = float(p.get("hold_center_behind_m", 30.0))
    half = 0.5 * float(p.get("hold_box_edge_m", 7.0))
    period = float(ctx.tvec_sec[-1]) / 5.0
    t0 = float(p.get("hold_start_orbit", 2.0)) * period
    t1 = float(p.get("hold_end_orbit", 3.0)) * period

    checks = []
    centre = np.array([0.0, -behind, 0.0])  # R, T, N of the hold centre (behind = -T)

    # Node check (counts toward PASS/FAIL): worst per-axis excursion from the centre.
    node_mask = _window_mask(ctx.tvec_sec, t0, t1)
    node_idx = np.where(node_mask)[0]
    dev_nodes = np.max(np.abs(ctx.pos - centre), axis=1)
    checks.append(threshold_check(
        "hold_box_inside_nodes", dev_nodes, half, kind="max", tol=1e-3,
        active=node_idx, units="m"))

    # Coast check (informational): samples on the coasts from the first hold node to the last
    # hold node, the same span the hold_box_coast row enforces (not the partial coast before the
    # first node, which starts outside the window).
    coast_t = np.asarray(ctx.coast_t, dtype=float)
    if len(node_idx) > 0:
        ta, tb = float(ctx.tvec_sec[node_idx[0]]), float(ctx.tvec_sec[node_idx[-1]])
        coast_mask = (coast_t >= ta - 1e-6) & (coast_t <= tb + 1e-6)
    else:
        coast_mask = np.zeros(coast_t.shape, dtype=bool)
    if np.any(coast_mask):
        dev_coast = np.max(np.abs(ctx.coast_pos[coast_mask] - centre), axis=1)
        worst = float(np.max(dev_coast))
        checks.append(make_check(
            "hold_box_inside_coast", worst <= half + 1e-3, value=worst, limit=half, tol=1e-3,
            units="m", informational=True,
            detail="worst coast-sample excursion from the hold centre inside the hold window"))

    return checks

```

## Run 7

Request:

> New scenario requirements: the chaser passes within 6 m of a point 20 m above the target a quarter of the way through the trajectory, it stays at least 8 m out of the orbital plane on either side from 40% to 60% of the way through, and its total delta-v in the last quarter before passing by the target is no more than 0.6 mm/s.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Keeping the chaser inside a 20 degree cone around the cross-track direction above the orbital plane for the last 20% of the trajectory, with that approach beginning at least 40 m above the orbital plane and closing in gradually so contact only happens at the very end, bring the chaser spacecraft to dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Trajectory planner, we have two debris fragments sitting roughly 15 m ahead of and behind the target along-track, so route the pass to hold at least 10 m from each of them and bring the vehicle to rest 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Never let the delta-v spent from 75% of the trajectory onward go beyond 35% of the delta-v of the whole trajectory, and have the chaser finish 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Because of thruster wear and limited propellant margin, I need a scenario in which the chaser still ends up docked with the target, with delta-v held to no more than 1.5 mm/s during any single orbit.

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

> No more than 30% of your total delta-v may be spent after 75% of the way through the trajectory; the trajectory should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Could you please plan a docking in which the chaser never backs away after it comes inside 55 m of the target, so that the range decreases from each node to the next?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> During a station-keeping and capture exercise, have the chaser stay within 25 m of the target for the second half of the trajectory, dock with it at the end, and keep relative speed below 6 mm/s over the last third.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Use no more than 25% of your total delta-v once you are past 50% of the way through the trajectory, and finish 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Flight, we need the thruster to rest at least 25 minutes after each burn before it fires again; plan the approach through to docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Could you please plan an approach from nadir that ends in docking? The final approach should start at least 5 m below the target 45 minutes or so before contact, stay within 12 degrees of the local vertical from then on, and keep the relative speed under 12 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: max_w

## Run 19

Request:

> Finish 100 m ahead of the target, and keep every pair of consecutive burns at least 38 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
