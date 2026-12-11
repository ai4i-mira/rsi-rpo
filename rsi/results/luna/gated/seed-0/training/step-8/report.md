# Report

8 failed runs and 12 passing runs, 9 of them shown short.

## Run 1

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal_inaccurate

- T10 (other constraint): missed by 3.74 m

Agent's final message:

```
Created the **monotone_lidar_docking** scenario. The final run is [run 3](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/monotone_lidar_docking/runs/monotone_lidar_doc-6563f877/3/report.json), with its [dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/monotone_lidar_docking-runs-monotone_lidar_doc-6563f877-3/dashboard.html). The solver returned `optimal_inaccurate`; validation is **FAIL**.

I assumed acquisition occurs at node 35, halfway through the 75-node horizon, because no acquisition time was specified. The scenario constrains range to a linearly shrinking envelope from 50 m at acquisition to 0 m at the horizon, requires a 50 m standoff along −T at acquisition, and prevents docking before the final approach. The terminal ROE state is `[0, 0, 0, 0, 0, 0]` to require docking.

Final checks:

- **PASS** `range_envelope_after_acquisition`: worst excess 3.50×10⁻⁷ m; limit 0 m, tolerance 0.01 m.
- **PASS** `acquisition_range_near_50m`: difference 2.99×10⁻⁷ m; tolerance 0.01 m.
- **FAIL** `range_nonincreasing_from_acquisition`: range rises 0.248399 m between steps 45 and 46; allowed 0.01 m.
- **PASS** `docked_at_end`: final range 3.50×10⁻⁷ m; tolerance 0.01 m.
- **PASS · informational** `no_docking_before_final_approach_between_nodes`: −0.455082; limit 0, tolerance 0.001.
- **PASS · informational** `scenario_keep_out_between_nodes`: −3.79486; limit 0, tolerance 0.001.
- **PASS** `scenario_keep_out`: minimum range 8.81055 m; required 5 m, tolerance 0.001 m.
- **PASS** `docks_at_end_not_early`: no early docking.

The prescribed diagnosis found that the range increase also occurs without scenario constraints, and the full constraint set still fails only the monotonicity check. So the current per-node shrinking envelope does not guarantee that actual range decreases at every step. The diagnosis also flagged constraint pairings as conflicts in some variants; its full output is in [diagnose.json](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/monotone_lidar_docking/diagnose.json).

The scenario definition and formulas are in [README.md](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/monotone_lidar_docking/README.md).
```

`constraint_candidate_template_monotone_lidar_docking.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        acquire = int(p["acquisition_idx"])
        acquire_range = float(p["acquisition_range_m"])
        tol = float(p["range_tolerance_m"])
        final = self.n_time - 1

        def range_limit(t):
            fraction = (t - acquire) / (final - acquire)
            return acquire_range * (1.0 - fraction)

        return [
            {
                "type": "convex",
                "label": "range_envelope_after_acquisition",
                "trigger_condition": {"type": "time_window_idx", "start": acquire, "end": final, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= range_limit(t)],
            },
            {
                "type": "convex",
                "label": "acquisition_standoff_on_minus_T",
                "trigger_condition": {"type": "indices", "indices": [acquire]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= acquire_range],
            },
            {
                "type": "non-convex",
                "label": "no_docking_before_final_approach",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": final - 3, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: 0.02 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
        ]

```

`validation_monotone_lidar_docking.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
Evaluate each check on the same quantity the constraint constrains.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    start = int(p["acquisition_idx"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    tol = float(p["range_tolerance_m"])
    final = ctx.n_time - 1
    limits = np.linspace(float(p["acquisition_range_m"]), 0.0, final - start + 1)
    excess = ranges[start:] - limits
    worst_excess_idx = int(np.argmax(excess))
    checks.append(make_check(
        "range_envelope_after_acquisition", float(np.max(excess)) <= tol,
        value=float(np.max(excess)), limit=0.0, tol=tol,
        worst_index=start + worst_excess_idx, units="m",
        detail="Range must remain below a linearly decreasing 50 m to 0 m envelope."))
    acquire_error = float(ranges[start] - float(p["acquisition_range_m"]))
    checks.append(make_check(
        "acquisition_range_near_50m", abs(acquire_error) <= tol,
        value=acquire_error, limit=0.0, tol=tol,
        worst_index=start, units="m from acquisition range",
        detail="Absolute difference from the specified acquisition range."))
    deltas = np.diff(ranges[start:])
    worst_increase = float(np.max(deltas)) if deltas.size else 0.0
    checks.append(make_check(
        "range_nonincreasing_from_acquisition", worst_increase <= tol,
        value=worst_increase, limit=0.0, tol=tol,
        worst_index=start + int(np.argmax(deltas)) if deltas.size else start,
        units="m per step", detail="Largest consecutive node range increase."))
    checks.append(make_check(
        "docked_at_end", ranges[-1] <= tol,
        value=float(ranges[-1]), limit=0.0, tol=tol,
        worst_index=final, units="m"))

    return checks

```

## Run 2

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 11.8 mm/s

Agent's final message:

```
The scenario is saved at [trailing_dock_15deg](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C10/OCP Gen Results/rpod-constraint-integration/scenarios/trailing_dock_15deg/>).

The final run **failed validation**. The trailing 15° cone, 20 m entry standoff, scenario keep-out, and no-early-docking checks passed. The plume check failed: the worst outward burn projection was **0.01185 m/s**. The solver reported `stopped_unbounded`.

The diagnostic run also reported that the cone and standoff conflict when solved together, and that the plume constraint conflicts with each of those constraints in pairwise runs. It found the same plume check failing with all constraints active. No constraint changes were made after diagnosis.

Assumptions used: “behind” means the trailing `-T` direction; the last orbit is the final 20% of the five-orbit horizon; 20 m is measured along `-T` at orbit entry; and “directed away” means a burn with positive projection along the outward position direction. The terminal contact burn is exempt. A 0.002 m/s inward margin was added to the plume constraint; validation stayed at the requested zero outward projection. The final run is [1](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C10/OCP Gen Results/rpod-constraint-integration/scenarios/trailing_dock_15deg/runs/trailing_dock_15deg-13a17db2/1/>); dashboard: [scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C10/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/trailing_dock_15deg-runs-trailing_dock_15deg-13a17db2-1/dashboard.html>).
```

`constraint_candidate_template_trailing_dock_15deg.py`:

```python
"""Constraints for a trailing approach and docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle = float(p["approach_half_angle_deg"])
        start_sec = float(self.tvec_sec[-1]) * float(p["approach_start_fraction"])
        window = {"type": "time_window_sec", "start_sec": start_sec,
                  "end_sec": float(self.tvec_sec[-1]), "end_inclusive": True}
        standoff_idx = int(np.argmin(np.abs(np.asarray(self.tvec_sec) - start_sec)))
        cone = {
            "type": "convex", "label": "trailing_approach_cone",
            "trigger_condition": window,
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[[0, 2]])
                <= np.tan(np.deg2rad(half_angle)) * (-(self.psi[t] @ self.s[t])[1])
            ],
        }
        entry = {
            "type": "convex", "label": "entry_standoff_20m",
            "trigger_condition": {"type": "indices", "indices": [standoff_idx]},
            "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= float(p["entry_standoff_m"])],
        }
        plume_radius = float(p["plume_exclusion_radius_m"])
        def plume_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            action = z_row[self.nx:self.nx + 3]
            distance = jnp.sqrt(jnp.sum(pos * pos) + 1e-8)
            away_component = jnp.dot(pos, action) / distance
            # Within radius, require outward thrust projection <= 0.
            return jnp.minimum(distance - plume_radius, away_component + float(p["plume_margin_mps"]))
        plume = {
            "type": "non-convex", "label": "no_outward_burn_within_30m",
            "trigger_condition": "always", "row_func": plume_row, "tol": 1e-5,
        }
        return [cone, entry, plume]

```

`validation_trailing_dock_15deg.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    checks = []
    period_end = float(ctx.tvec_sec[-1])
    approach_start = period_end * float(p["approach_start_fraction"])
    active = np.flatnonzero((ctx.tvec_sec >= approach_start - 1e-6) & (ctx.tvec_sec <= period_end + 1e-6))
    angle = np.deg2rad(float(p["approach_half_angle_deg"]))
    # Cone geometry around -T: transverse radius in R-N versus trailing distance.
    transverse = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    trailing = -ctx.pos[:, 1]
    cone_error = transverse - np.tan(angle) * trailing
    checks.append(threshold_check("trailing_approach_cone", cone_error, 0.0, kind="max", tol=1e-3, active=active, units="m"))
    entry_idx = int(np.argmin(np.abs(ctx.tvec_sec - approach_start)))
    checks.append(threshold_check("entry_standoff_20m", trailing, float(p["entry_standoff_m"]), kind="min", tol=1e-3, active=[entry_idx], units="m"))
    # Actions are impulses at their matching node; last-node action is exempt as contact burn.
    nonterminal = np.arange(max(0, ctx.n_time - 1))
    ranges = np.linalg.norm(ctx.pos[nonterminal], axis=1)
    outward = np.sum(ctx.pos[nonterminal] * ctx.a[nonterminal], axis=1) / np.maximum(ranges, 1e-8)
    near = nonterminal[ranges <= float(p["plume_exclusion_radius_m"]) + 1e-6]
    near_outward = outward[ranges <= float(p["plume_exclusion_radius_m"]) + 1e-6]
    worst = float(np.max(near_outward)) if len(near_outward) else 0.0
    checks.append(make_check("no_outward_burn_within_30m", worst <= 1e-5, value=worst, limit=0.0, tol=1e-5, units="m/s", detail="Terminal contact burn excluded; checked all earlier burn nodes within the exclusion radius."))
    return checks

```

## Run 3

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 3.14 mm/s
- T10 (other constraint): missed by 0.116 m

Agent's final message:

```
The final run is **FAIL**. It did not establish that the docking requirements are feasible.

I created a new scenario with the default initial state and a zero relative state at the target for the terminal state. I interpreted “last 10 m or so” as the interval in which target-relative range is at most 10 m. In that interval, the requirements are relative speed ≤ 0.0016667 m/s (0.10 m/min) and lateral offset √(R² + N²) ≤ 0.5 m.

The final solve stopped as `stopped_unbounded`. Its checks were:

- **FAIL** `terminal_approach_speed`: 0.00480248 m/s at step 71; limit 0.00166667 m/s.
- **FAIL** `terminal_approach_lateral_offset`: 0.631349 m at step 72; limit 0.5 m.
- **INFO** `terminal_approach_speed_between_nodes`: 0.00325317; informational.
- **INFO** `terminal_approach_lateral_offset_between_nodes`: 0.423388; informational.
- **INFO** `scenario_keep_out_between_nodes`: −48.4682; informational.
- **PASS** `scenario_keep_out`: 53.2718 m; minimum 5 m.
- **PASS** `docks_at_end_not_early`: 0 early docking nodes.

The diagnostic found that the baseline without scenario constraints solves, while the full set and the speed-only variant stop as `stopped_unbounded`. It also reports that the lateral-only and without-speed variants reach `max_iter`, and the requested checks still fail in those variants. This points to solver difficulty with the non-convex conditional constraints; it does not establish infeasibility of the physical requirements.

The scenario files are in [dock_from_behind](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C12/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/README.md>). The final run is recorded at [final_run.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C12/OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/final_run.json>), and its dashboard is [here](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C12/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind-runs-dock_from_behind__params-2cd4d21e-4/dashboard.html>).
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Dock from behind: conditional terminal approach constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate = float(p["range_gate_m"])
        speed = float(p["max_relative_speed_mps"])
        lateral = float(p["max_lateral_offset_m"])
        def rtn(z, psi):
            return psi @ z[:self.nx]
        return [
            {"type":"non-convex", "label":"terminal_approach_speed", "trigger_condition":"always",
             "row_func":lambda z, psi: jnp.minimum(gate - jnp.linalg.norm((psi @ z[:self.nx])[0:3]),
                                                    jnp.linalg.norm((psi @ z[:self.nx])[3:6]) - speed),
             "tol":1e-5},
            {"type":"non-convex", "label":"terminal_approach_lateral_offset", "trigger_condition":"always",
             "row_func":lambda z, psi: jnp.minimum(gate - jnp.linalg.norm((psi @ z[:self.nx])[0:3]),
                                                    jnp.sqrt((psi @ z[:self.nx])[0]**2 + (psi @ z[:self.nx])[2]**2 + 1e-8) - lateral),
             "tol":1e-3},
        ]

```

`validation_dock_from_behind.py`:

```python
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p=ctx.params
    active=np.flatnonzero(np.linalg.norm(ctx.pos,axis=1) <= float(p["range_gate_m"]) + 1e-3)
    speed=np.linalg.norm(ctx.vel,axis=1)
    lateral=np.sqrt(ctx.pos[:,0]**2 + ctx.pos[:,2]**2)
    return [
      threshold_check("terminal_approach_speed", speed, float(p["max_relative_speed_mps"]), kind="max", tol=1e-5, active=active, units="m/s"),
      threshold_check("terminal_approach_lateral_offset", lateral, float(p["max_lateral_offset_m"]), kind="max", tol=1e-3, active=active, units="m"),
    ]

```

## Run 4

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created **`dock_min_62min_burn_gap`** from the repository templates. The terminal ROE is `[0, 0, 0, 0, 0, 0]` for docking; the default initial ROE is unchanged. To implement burn spacing with the available per-node constraints, the scenario permits burns only at sampled nodes at least 3,720 seconds apart and forces actions to zero at other nodes. This guarantees the spacing, with a more restrictive burn schedule than the request alone requires.

The final run is **FAIL**. The solver returned `max_w` after 29 iterations. Its checks were:

- **PASS** `minimum_burn_gap`: 4,091.21 s minimum; burns detected at nodes 0, 11, 22, 33, 44, 55, 66.
- **PASS** `terminal_docking`: terminal RTN state norm `1.1147e-06`, under the `0.01` limit.
- **FAIL** `avoid_early_docking`: minimum range `9.72217e-07 m` at step 67, below the 1 m limit.
- **INFO** `avoid_early_docking_between_nodes`: worst value `0.9999` at step 67.
- **INFO** `scenario_keep_out_between_nodes`: worst value `-78.149` at step 1.
- **PASS** `scenario_keep_out`: minimum `85.6021 m`, above the 5 m limit.
- **FAIL** `docks_at_end_not_early`: reports docking from step 66, seven nodes before the final approach.

The prescribed diagnosis found that the burn-gap constraint passes on its own, while the early-docking check still fails when the preterminal keep-out is active. It identifies incomplete enforcement of that soft nonconvex keep-out as a likely cause; it did not establish overall feasibility.

Assumptions and chosen defaults: burns are detected above `1e-6 m/s`; the preterminal clearance is 1 m through node `n_time - 3`, leaving the final two nodes for approach. The 1 m margin was selected after the initial 2 cm keep-out did not prevent early docking.

- Scenario files: [README.md](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min_62min_burn_gap/README.md)
- Final run folder: [runs/dock_min_62min_bu-cd8dec5b/1](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_min_62min_burn_gap/runs/dock_min_62min_bu-cd8dec5b/1)
- Dashboard: [final run dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-G03/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_min_62min_burn_gap-runs-dock_min_62min_bu-cd8dec5b-1/dashboard.html)
```

`constraint_candidate_template_dock_min_62min_burn_gap.py`:

```python
"""Burn opportunity grid for a terminal docking scenario."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap_sec = float(p["min_burn_gap_sec"])
        times = self.tvec_sec
        allowed = []
        last_time = None
        for i, time_sec in enumerate(times):
            if last_time is None or time_sec - last_time >= gap_sec - 1e-8:
                allowed.append(i)
                last_time = time_sec
        allowed_set = set(allowed)
        return [{
            "type": "convex",
            "label": "minimum_burn_gap",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "avoid_early_docking",
            "trigger_condition": {
                "type": "time_window_idx", "start": 0,
                "end": self.n_time - 3, "end_inclusive": True,
            },
            "row_func": lambda z_row, psi_row: float(p["preterminal_min_range_m"]) - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
            ),
            "tol": 1e-3,
        }]

```

`validation_dock_min_62min_burn_gap.py`:

```python
"""Independent checks for burn spacing and terminal docking."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    dv_tol = float(p["burn_detection_tol_mps"])
    gap = float(p["min_burn_gap_sec"])
    burn_mag = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.flatnonzero(burn_mag > dv_tol)
    gaps = np.diff(ctx.tvec_sec[burn_idx])
    min_gap = float(np.min(gaps)) if gaps.size else None
    gap_pass = bool(gaps.size == 0 or np.all(gaps >= gap - 1e-6))
    dock_err = float(np.linalg.norm(ctx.rtn[-1]))
    dock_tol = float(p["dock_state_tol_m_and_mps"])
    preterminal = np.arange(0, ctx.n_time - 2)
    checks = [
        make_check("minimum_burn_gap", gap_pass, value=min_gap, limit=gap,
                   tol=1e-6, units="s",
                   detail=f"Detected burns at nodes {burn_idx.tolist()} using {dv_tol:g} m/s cutoff."),
        make_check("terminal_docking", dock_err <= dock_tol,
                   value=dock_err, limit=dock_tol, tol=1e-6,
                   units="combined RTN state norm (m and m/s)",
                   detail="Terminal ROE is constrained by the runtime to the target state."),
    ]
    checks.append(threshold_check(
        "avoid_early_docking", np.linalg.norm(ctx.pos, axis=1),
        float(p["preterminal_min_range_m"]), kind="min", tol=1e-3,
        active=preterminal, units="m",
    ))
    return checks

```

## Run 5

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new `dock_slow_approach` scenario. It represents the request at every trajectory node as:

`separation ≥ 6 m OR relative speed ≤ 0.001 m/s`

The constraint uses small conservative margins because non-convex constraints are enforced softly. I kept the default initial state and set the final ROE to zero to represent docking. The runtime’s default 5 m keep-out through 80% of the trajectory remains active.

**Final run:** `dock_slow_approach__pa-6e4f975f/1`  
**Solve:** FAIL — unbounded at iteration 0; no validation checks were returned.  
**Checks:** none computed.  
**Diagnosis:** the baseline solved, but `slow_when_close` alone produced the same unbounded result. Clarabel and ECOS errored before SCS reported unbounded, so this points to a solver/numerical issue with this constraint formulation; it does not establish that the physical request is infeasible.

Dashboard: [scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-G09/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_slow_approach-runs-dock_slow_approach__pa-6e4f975f-1/dashboard.html>)

Scenario files are in [dock_slow_approach](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-G09/OCP Gen Results/rpod-constraint-integration/scenarios/dock_slow_approach>).
```

`constraint_candidate_template_dock_slow_approach.py`:

```python
"""Scenario-specific SCP constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["proximity_radius_m"])
        speed = float(p["max_relative_speed_mps"])
        range_margin = float(p["constraint_range_margin_m"])
        speed_margin = float(p["constraint_speed_margin_mps"])

        def proximity_speed_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            distance = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            relative_speed = jnp.sqrt(jnp.sum(rtn[3:6] ** 2) + 1e-12)
            return jnp.minimum(distance - (radius + range_margin),
                               (speed - speed_margin) - relative_speed)

        return [{
            "type": "non-convex",
            "label": "slow_when_close",
            "trigger_condition": "always",
            "row_func": proximity_speed_row,
            "tol": 1e-5,
        }]

```

`validation_dock_slow_approach.py`:

```python
"""Checks the requested conditional speed limit and terminal docking state."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["proximity_radius_m"])
    speed_limit = float(p["max_relative_speed_mps"])
    range_tol = float(p["validation_tolerance_m"])
    speed_tol = float(p["validation_tolerance_mps"])
    distance = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    active = distance < radius
    checks = []
    if np.any(active):
        idx = np.flatnonzero(active)
        worst = idx[int(np.argmax(speed[active]))]
        checks.append(make_check(
            "relative_speed_within_6m", speed[worst] <= speed_limit + speed_tol,
            value=speed[worst], limit=speed_limit, tol=speed_tol,
            worst_index=worst, units="m/s",
            detail=f"checked {len(idx)} nodes with separation < {radius:g} m",
        ))
    else:
        checks.append(make_check("relative_speed_within_6m", True, value=0.0,
                                 limit=speed_limit, tol=speed_tol, units="m/s",
                                 detail="no nodes inside the proximity radius"))
    final_distance = float(distance[-1])
    checks.append(make_check("docked_at_terminal", final_distance <= 0.01 + range_tol,
                             value=final_distance, limit=0.01, tol=range_tol,
                             worst_index=ctx.n_time - 1, units="m"))
    return checks

```

## Run 6

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t run the scenario: this workspace contains the skill documentation and templates, but no existing scenarios or runtime runner. The required path, `.claude/skills/rpod-constraint-integration/code/run_scenario.py`, is absent, and `OCP Gen Results/rpod-constraint-integration/scenarios/` does not exist.

I didn’t create scenario files without the runner and runtime needed to solve and mark a final run. I assumed “50 m ahead” means 50 m along the target’s direction of travel (+T); the skill’s default initial state remains 100 m behind the target.
```

## Run 7

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 17.3 mm/s

Agent's final message:

```
Created the new `early_dv_share_docking` scenario. It preserves the default initial state and sets the terminal ROE state to `[0,0,0,0,0,0]` to represent docking.

The solver uses a conservative convex approximation of the 70% rule: late burn magnitude must be at most `3/7` of early burns’ fixed `+T` projections. The validator checks the original rule, counting burns at exactly 50% as early.

**Final run:** `early_dv_share_doc-ee5203c3/3`  
**Validation:** PASS  
**Solver status:** `stopped_unbounded` after 8 iterations, despite the passing trajectory checks.

- Early delta-v share: **0.9961**, limit 0.70 — PASS
- Terminal position: **1.03×10⁻⁶ m**, limit 0.01 m; speed: **1.16×10⁻¹⁰ m/s**, limit 0.0001 m/s — PASS
- Scenario keep-out: **6.24 m**, minimum 5 m — PASS
- Docked early: **0 nodes** — PASS
- Between-node keep-out check: **−1.24**, informational

The runner did not produce a diagnosis artifact, so the solver status remains unexplained. The final run is recorded in [final_run.json](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-G40/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/early_dv_share_docking/final_run.json); the scenario files are in [its folder](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-G40/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/early_dv_share_docking/).
```

`constraint_candidate_template_early_dv_share_docking.py`:

```python
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # A fixed +T reference direction represents the dominant along-track transfer
        # direction from the prescribed initial state toward the target. The convex
        # projection is a lower bound on early burn magnitude.
        early_end = int(np.searchsorted(self.tvec_sec, float(self.tvec_sec[-1]) * 0.5, side="right") - 1)
        early_end = max(0, min(early_end, self.n_time - 1))
        t_hat = np.array([0.0, 1.0, 0.0])
        share = float(p.get("early_dv_fraction", 0.70))
        late_ratio = (1.0 - share) / share
        def share_constraint(t):
            if t != 0:
                return []
            early_projected = cp.sum([t_hat @ self.a[i] for i in range(early_end + 1)])
            late_total = cp.sum([cp.norm(self.a[i], 2) for i in range(early_end + 1, self.n_time)]) if early_end + 1 < self.n_time else 0.0
            return [late_total <= late_ratio * early_projected]
        return [{"type": "convex", "label": "early_delta_v_share", "constraint": share_constraint}]

```

`validation_early_dv_share_docking.py`:

```python
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    midpoint = float(ctx.tvec_sec[-1]) * 0.5
    early = ctx.tvec_sec <= midpoint + 1e-9
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    total = float(np.sum(magnitudes))
    early_total = float(np.sum(magnitudes[early]))
    fraction = early_total / total if total > 1e-12 else 1.0
    checks = [make_check("early_delta_v_share", fraction >= float(p.get("early_dv_fraction", 0.70)) - 1e-6,
                         value=fraction, limit=float(p.get("early_dv_fraction", 0.70)), tol=1e-6,
                         units="fraction", detail="Original magnitude share; burns at exactly 50% count as early.")]
    end_range = float(np.linalg.norm(ctx.pos[-1]))
    end_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("dock_at_target", end_range <= 0.01 and end_speed <= 1e-4,
                             value=max(end_range / 0.01, end_speed / 1e-4),
                             limit=1.0, tol=1e-3, units="normalized position/speed tolerance",
                             detail=f"terminal position {end_range:.6g} m (limit 0.01 m); speed {end_speed:.6g} m/s (limit 0.0001 m/s)"))
    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the **midcourse-low-speed-pass** scenario at [the scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midcourse-low-speed-pass>).

I interpreted “passes the target” as a change in along-track position from behind to ahead during the middle third, with at least 5 m standoff at the nearest nodes to the third’s boundaries. The speed cap applies at nodes in the middle third. The first-half delta-v budget sums impulse magnitudes through the half-duration node; the last-quarter coast sets actions to zero from the 75% time boundary onward.

The final run is [midcourse-low-sp-d28c21d7/1](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midcourse-low-speed-pass/runs/midcourse-low-sp-d28c21d7/1>); it is marked final. **Solve: unbounded (0 iterations). Validation: FAIL.** No trajectory was returned, so the run had no scenario checks to report. The solver log records CLARABEL returning infeasible, ECOS failing, and SCS returning unbounded.

The required diagnosis found the baseline optimal, while the all-constraints solve was unbounded. Its pairwise results included `optimal` and `optimal_inaccurate` solves, but the validators still checked requirements for constraints omitted from each diagnostic variant, so those pair results do not establish which requirements are incompatible. The dashboard is [here](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midcourse-low-speed-pass-runs-midcourse-low-sp-d28c21d7-1/dashboard.html>).
```

`constraint_candidate_template_midcourse_low_speed_pass.py`:

```python
"""Constraints for a low-speed midcourse pass-by scenario."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        times = self.tvec_sec
        duration = float(times[-1])
        middle_start = duration / 3.0
        middle_end = 2.0 * duration / 3.0
        first_half = [i for i, t in enumerate(times) if t <= duration / 2.0]
        last_quarter = [i for i, t in enumerate(times) if t >= 3.0 * duration / 4.0]
        mid_start_idx = min(range(n), key=lambda i: abs(times[i] - middle_start))
        mid_end_idx = min(range(n), key=lambda i: abs(times[i] - middle_end))
        speed_limit = float(p["max_mid_speed_mps"])
        dv_limit = float(p["max_first_half_dv_mps"])
        pass_standoff = float(p["pass_standoff_m"])

        return [
            {
                "type": "convex",
                "label": "mid_third_speed_cap",
                "trigger_condition": {"type": "time_window_sec", "start_sec": middle_start,
                                      "end_sec": middle_end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= speed_limit],
            },
            {
                "type": "convex",
                "label": "middle_third_pass_by",
                "trigger_condition": {"type": "indices", "indices": [mid_start_idx, mid_end_idx]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -pass_standoff if t == mid_start_idx
                    else (self.psi[t] @ self.s[t])[1] >= pass_standoff
                ],
            },
            {
                "type": "convex",
                "label": "first_half_total_delta_v",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in first_half])) <= dv_limit],
            },
            {
                "type": "convex",
                "label": "last_quarter_coast",
                "trigger_condition": {"type": "indices", "indices": last_quarter},
                "constraint": lambda t: [cp.norm(self.a[t], 2) <= 1e-10],
            },
        ]

```

`validation_midcourse_low_speed_pass.py`:

```python
"""Node validations for the low-speed pass-by requirements."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    times = ctx.tvec_sec
    duration = float(times[-1])
    middle = np.flatnonzero((times >= duration / 3.0 - 1e-8) & (times <= 2.0 * duration / 3.0 + 1e-8))
    first = np.flatnonzero(times <= duration / 2.0 + 1e-8)
    last = np.flatnonzero(times >= 3.0 * duration / 4.0 - 1e-8)

    checks = [threshold_check(
        "mid_third_speed_cap", np.linalg.norm(ctx.vel, axis=1), float(p["max_mid_speed_mps"]),
        kind="max", tol=1e-5, active=middle, units="m/s")]

    # A pass is a negative-to-positive along-track crossing within the middle third.
    # The constraints place opposite-sign standoff points at the nearest nodes to its boundaries.
    signed_t = ctx.pos[:, 1]
    mid_start = duration / 3.0
    mid_end = 2.0 * duration / 3.0
    i0 = int(np.argmin(np.abs(times - mid_start)))
    i1 = int(np.argmin(np.abs(times - mid_end)))
    pass_ok = signed_t[i0] <= -float(p["pass_standoff_m"]) + 1e-3 and signed_t[i1] >= float(p["pass_standoff_m"]) - 1e-3
    checks.append(make_check("middle_third_pass_by", pass_ok, value=float(signed_t[i1] - signed_t[i0]),
                             limit=2.0 * float(p["pass_standoff_m"]), tol=1e-3,
                             worst_index=i1, units="m", detail="along-track position changes from behind to ahead"))

    first_dv = float(np.linalg.norm(ctx.a[first], axis=1).sum())
    checks.append(make_check("first_half_total_delta_v", first_dv <= float(p["max_first_half_dv_mps"]) + 1e-8,
                             value=first_dv, limit=float(p["max_first_half_dv_mps"]), tol=1e-8,
                             worst_index=int(first[-1]), units="m/s", detail="sum of impulse magnitudes at nodes through half duration"))

    last_burn = float(np.max(np.linalg.norm(ctx.a[last], axis=1))) if last.size else 0.0
    checks.append(make_check("last_quarter_coast", last_burn <= 1e-9, value=last_burn, limit=0.0,
                             tol=1e-9, worst_index=int(last[np.argmax(np.linalg.norm(ctx.a[last], axis=1))]) if last.size else None,
                             units="m/s", detail="action magnitude at every node from 75% of elapsed time onward"))
    return checks

```

## Run 9

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

Agent's final message:

```
Created and ran the `inspect_target_orbit_10m` scenario. It **passes validation** with solver status `optimal_inaccurate` (32 iterations).

Assumptions: “roughly 10 m” means a 9.5–10.5 m range band. The continuous inspection interval is 0.5–1.5 target orbits. “100 m ahead” means +T, using the documented default pass-by terminal state. The initial state remains the documented default.

During the inspection interval, the scenario enforces `9.5 m ≤ ||[R,T,N]||₂ ≤ 10.5 m`. The outer bound is convex; the inner keep-out is non-convex and is also enforced along coasts. The reported worst inner-bound range was 9.56914 m at step 20; the outer-bound worst was 10.5 m at step 14.

All printed checks passed:

- `inspection_range_min`: 9.56914 m, limit 9.5 m, tolerance 0.02 m.
- `inspection_range_max`: 10.5 m, limit 10.5 m, tolerance 0.02 m.
- `inspection_range_min_between_nodes`: 1.90735e-06, tolerance 0.001 (informational).
- `scenario_keep_out_between_nodes`: −2.55567, tolerance 0.001 (informational).
- `scenario_keep_out`: 7.57822 m, minimum 5 m.

Run folder: [final run](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C11/OCP Gen Results/rpod-constraint-integration/scenarios/inspect_target_orbit_10m/runs/inspect_target_o-e099e894/1>)

Dashboard: [scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C11/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/inspect_target_orbit_10m-runs-inspect_target_o-e099e894-1/dashboard.html>)
```

`constraint_candidate_template_inspect_target_orbit_10m.py`:

```python
"""Constraints for a one-orbit inspection at 10 m range."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        inner = float(p["inspection_range_min_m"])
        outer = float(p["inspection_range_max_m"])
        start = float(p["inspection_start_orbit"])
        end = float(p["inspection_end_orbit"])

        def active(t):
            orbit = float(self.tvec_sec[t]) / (float(self.tvec_sec[-1]) / 5.0)
            return start - 1e-9 <= orbit <= end + 1e-9

        window = lambda: {"type": "time_window_sec", "start_sec": start * float(self.tvec_sec[-1]) / 5.0,
                          "end_sec": end * float(self.tvec_sec[-1]) / 5.0, "end_inclusive": True}
        return [
            {
                "type": "convex",
                "label": "inspection_range_max",
                "trigger_condition": window(),
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= outer],
            },
            {
                "type": "non-convex",
                "label": "inspection_range_min",
                "trigger_condition": window(),
                "row_func": lambda z_row, psi_row: inner - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
        ]

```

`validation_inspect_target_orbit_10m.py`:

```python
"""Node checks for the continuous one-orbit inspection band."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    period = float(ctx.tvec_sec[-1]) / 5.0
    start_sec = float(p["inspection_start_orbit"]) * period
    end_sec = float(p["inspection_end_orbit"]) * period
    active = np.flatnonzero((ctx.tvec_sec >= start_sec - 1e-6) & (ctx.tvec_sec <= end_sec + 1e-6))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    return [
        threshold_check("inspection_range_min", ranges, float(p["inspection_range_min_m"]), kind="min", tol=0.02, active=active, units="m"),
        threshold_check("inspection_range_max", ranges, float(p["inspection_range_max_m"]), kind="max", tol=0.02, active=active, units="m"),
    ]

```

## Run 10

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
**Final run: PASS** — solver status `optimal` in 3 iterations.

The scenario enforces zero thrust during each 35 minute eclipse, centered 60 minutes into each orbit, and sets the terminal state to the target for docking. I derived the orbit period from the five orbit horizon and kept the required default initial state.

All checks passed:

- `no_thrust_during_eclipse`: worst burn `1.71507e-13 m/s`; limit `0`, tolerance `1e-7 m/s`.
- `scenario_keep_out_between_nodes`: worst `-5.99188` (informational).
- `scenario_keep_out`: worst distance `11.0093 m`; minimum `5 m`.
- `docks_at_end_not_early`: 0 early docking nodes.

Run folder: [final run](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C05/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/eclipse_docking/runs/eclipse_docking__params-187e10f55c/1)

Dashboard: [scenario dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-C05/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/eclipse_docking-runs-eclipse_docking__params-187e10f55c-1/dashboard.html)
```

`constraint_candidate_template_eclipse_docking.py`:

```python
"""Eclipse coast and terminal docking constraints."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = float(p["eclipse_center_sec"])
        duration = float(p["eclipse_duration_sec"])
        period = float(self.tvec_sec[-1]) / 5.0
        half = duration / 2.0

        def in_eclipse(time_sec):
            phase = float(time_sec) % period
            # Inclusive eclipse boundaries, including wrap across the orbit boundary.
            delta = (phase - center + period / 2.0) % period - period / 2.0
            return abs(delta) <= half + 1e-7

        return [{
            "type": "convex",
            "label": "no_thrust_during_eclipse",
            "trigger_condition": lambda time_sec: in_eclipse(time_sec),
            "constraint": lambda t: [self.a[t] == np.zeros(3)],
        }]

```

`validation_eclipse_docking.py`:

```python
"""Node validation for eclipse thrust prohibition."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    center = float(p["eclipse_center_sec"])
    duration = float(p["eclipse_duration_sec"])
    period = float(ctx.tvec_sec[-1]) / 5.0
    half = duration / 2.0
    phase = np.mod(ctx.tvec_sec, period)
    delta = np.mod(phase - center + period / 2.0, period) - period / 2.0
    active = np.flatnonzero(np.abs(delta) <= half + 1e-7)
    burn = np.linalg.norm(ctx.a, axis=1)
    return [threshold_check(
        "no_thrust_during_eclipse", burn, 0.0, kind="max", tol=1e-7,
        active=active, units="m/s",
    )]

```

## Run 11

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `behind_target_20deg_docking` scenario. The trajectory stays within a convex cone centered on −T at every node:

\[
\sqrt{R^2+N^2}\le\tan(20^\circ)(-T)
\]

I used the required default initial ROE `[0, -100, 0, 0, 0, 0]` and a zero terminal ROE to represent docking.

**Final run: PASS** (`optimal`, 5 iterations)

- Cone check: PASS; worst residual −6.52549e−07 m at step 73 (limit 0 m, tolerance 0.001 m).
- Scenario keep-out between nodes: PASS, informational.
- Scenario-wide keep-out: PASS; minimum 5.01002 m at step 59.
- `docks_at_end_not_early`: PASS; 0 early-docked nodes.

Scenario files are in [the scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/behind_target_20deg_docking/>). The final run is [here](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/behind_target_20deg_docking/runs/behind_target-7ade18e0/1/>), and the [dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-8-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/behind_target_20deg_docking-runs-behind_target-7ade18e0-1/dashboard.html>) shows the trajectory and checks.
```

`constraint_candidate_template_behind_target_20deg_docking.py`:

```python
"""Convex all-trajectory approach cone for docking behind the target."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        tangent = float(np.tan(half_angle))
        return [{
            "type": "convex",
            "label": "behind_target_approach_cone",
            "trigger_condition": "always",
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[[0, 2]], 2)
                <= tangent * (-(self.psi[t] @ self.s[t])[1])
            ],
        }]

```

`validation_behind_target_20deg_docking.py`:

```python
"""Node validation for the full-trajectory behind-target cone."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    half_angle = np.deg2rad(float(ctx.params["cone_half_angle_deg"]))
    # Signed cone residual: nonpositive means inside the -T cone.
    residual = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1) - np.tan(half_angle) * (-ctx.pos[:, 1])
    return [threshold_check(
        "behind_target_approach_cone",
        residual,
        0.0,
        kind="max",
        tol=1e-3,
        active=np.arange(ctx.n_time),
        units="m",
    )]

```

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded
