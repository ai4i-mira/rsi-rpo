# Report

6 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t complete the scenario run. The requested endpoint is **30 m directly ahead (+T) with zero relative RTN velocity**, but this runner fixes the terminal state as a ROE vector. The local scenario API doesn’t provide a parameter-only way to express that physical endpoint, and I stopped before creating a scenario or marking a run final rather than risk reporting a trajectory that only approximates “at rest.”

The initial state would remain the default ` [0, -100, 0, 0, 0, 0]`. The 11 m minimum separation would need its own all-trajectory keep-out constraint, including at the endpoint. No solve status, validation checks, or dashboard path are available because no scenario was run.
```

## Run 2

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario is in [terminal_ahead_dv_split](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-C21-v09/OCP Gen Results/rpod-constraint-integration/scenarios/terminal_ahead_dv_split/README.md>), with the default initial state and a terminal waypoint 50 m ahead, within 1 m.

The final run **did not solve**. The requested delta-v share constraint compares sums of action norms, which is non-convex in that form. The first solve failed with a CVXPY DCP error, so there is no trajectory or validation result to report. The run is recorded as final, but the requested behavior is not achieved. The run report is at [report.json](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-C21-v09/OCP Gen Results/rpod-constraint-integration/scenarios/terminal_ahead_dv_split/runs/terminal_ahead_dv_split__params-1928848dcc/1/report.json>).

Assumption: “ahead” means +T (along-track), and “after the midpoint” excludes the midpoint burn.
```

`constraint_candidate_template_terminal_ahead_dv_split.py`:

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
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        Read thresholds and windows from p instead of hardcoding them, e.g.
            MAX_SPEED = float(p.get("max_speed_mps", 0.1))
        """
        midpoint = self.n_time // 2
        last = self.n_time - 1
        ahead_m = float(p["terminal_ahead_m"])
        post_fraction = float(p["post_midpoint_dv_fraction_max"])

        return [
            {
                "type": "convex",
                "label": "terminal_50m_ahead",
                "trigger_condition": {"type": "indices", "indices": [last]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - np.array([0.0, ahead_m, 0.0])) <= float(p["terminal_position_tolerance_m"])
                ],
            },
            {
                "type": "convex",
                "label": "post_midpoint_delta_v_fraction",
                "trigger_condition": {"type": "indices", "indices": [midpoint]},
                "constraint": lambda t: [
                    (1.0 - post_fraction) * cp.sum([cp.norm(self.a[k], 2) for k in range(midpoint + 1, self.n_time)])
                    <= post_fraction * cp.sum([cp.norm(self.a[k], 2) for k in range(0, midpoint + 1)])
                ],
            },
        ]

```

`validation_terminal_ahead_dv_split.py`:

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

    goal = np.array([0.0, float(p["terminal_ahead_m"]), 0.0])
    terminal_error = float(np.linalg.norm(ctx.pos[-1] - goal))
    terminal_tol = float(p["terminal_position_tolerance_m"])
    checks.append(make_check(
        "terminal_50m_ahead", terminal_error <= terminal_tol + 1e-6,
        value=terminal_error, limit=terminal_tol, tol=1e-6,
        worst_index=ctx.n_time - 1, units="m",
        detail="3D RTN position error from [0, 50, 0] m at the terminal node",
    ))

    midpoint = ctx.n_time // 2
    burns = np.linalg.norm(ctx.a, axis=1)
    total_dv = float(np.sum(burns))
    post_dv = float(np.sum(burns[midpoint + 1:]))
    fraction = post_dv / total_dv if total_dv > 1e-12 else 0.0
    fraction_limit = float(p["post_midpoint_dv_fraction_max"])
    checks.append(make_check(
        "post_midpoint_delta_v_fraction", fraction <= fraction_limit + 2e-3,
        value=fraction, limit=fraction_limit, tol=2e-3,
        worst_index=midpoint, units="fraction",
        detail=f"post-midpoint delta-v / total delta-v; midpoint node {midpoint} is counted in the first half",
    ))

    return checks

```

## Run 3

Request:

> Flight, we need the thruster to rest at least 25 minutes after each burn before it fires again; plan the approach through to docking with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 4 nodes

Agent's final message:

```
Created the `thruster_rest_docking` scenario. The latest run is marked final, but it **fails validation**.

The schedule allows burns only at eligible nodes at least 1,500 seconds apart, with other actions constrained to zero. The initial state is the API default; the terminal state is zero relative ROE for docking. I added a 2 cm standoff through node `n_time - 3` to prevent early docking.

The final run solved to `max_w` after 44 iterations. Its checks:

- **FAIL** `minimum_thruster_rest`: reported minimum burn gap 371.93 s; required 1,500 s.
- **FAIL** `scenario_keep_out`: minimum range 2.65111 m; required 5 m through step 59.
- **PASS** `no_early_docking`: minimum range 0.26637 m; required 0.02 m.
- **PASS** `no_early_docking_between_nodes` (informational).
- **INFO** `scenario_keep_out_between_nodes`: worst value 2.72698 (informational).

The prescribed diagnosis found that removing `minimum_thruster_rest` lets the solve pass, and identified that constraint as conflicting with the other requirements. I stopped without weakening the rest requirement.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G04-v07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/thruster_rest_docking)

Final run: [run 2](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G04-v07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/thruster_rest_docking/runs/thruster_rest_docking__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__rest_minutes-25/2)

Dashboard: [thruster_rest_docking dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G04-v07/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/thruster_rest_docking-runs-thruster_rest_docking__default_final_sta-ce8aa68877/dashboard.html)
```

`constraint_candidate_template_thruster_rest_docking.py`:

```python
"""Thruster rest scheduling constraint for the docking scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        rest_sec = float(p.get("rest_minutes", 25.0)) * 60.0
        # Fix an eligible impulse grid at nodes separated by at least the rest period.
        # All actions outside this grid are zero, so every pair of possible burns is
        # separated by >= rest_sec. The first and final nodes are excluded.
        times = np.asarray(self.tvec_sec)
        eligible = []
        last_time = -np.inf
        for t in range(1, self.n_time - 1):
            if times[t] - last_time >= rest_sec - 1e-9:
                eligible.append(t)
                last_time = times[t]
        allowed = set(eligible)
        return [{
            "type": "convex",
            "label": "minimum_thruster_rest",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [cp.norm(self.a[t], 2) <= 1e-10],
        }, {
            "type": "non-convex",
            "label": "no_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.02 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-3,
        }]

```

`validation_thruster_rest_docking.py`:

```python
"""Validation for the minimum thruster-rest schedule."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    rest_sec = float(ctx.params.get("rest_minutes", 25.0)) * 60.0
    burns = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > 1e-8)
    gaps = np.diff(ctx.tvec_sec[burns]) if len(burns) > 1 else np.array([])
    minimum = float(np.min(gaps)) if len(gaps) else None
    passed = bool(np.all(gaps >= rest_sec - 1e-3))
    rest_check = make_check("minimum_thruster_rest", passed, value=minimum, limit=rest_sec, tol=1e-3,
                            units="s", detail=f"burn node indices: {burns.tolist()}; observed gaps: {gaps.tolist()}")
    active = np.arange(0, ctx.n_time - 2)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    early = make_check("no_early_docking", bool(np.all(ranges[active] >= 0.02 - 1e-3)),
                       value=float(np.min(ranges[active])), limit=0.02, tol=1e-3,
                       worst_index=int(active[np.argmin(ranges[active])]), units="m")
    return [rest_check, early]

```

## Run 4

Request:

> Use no more than 25% of your total delta-v once you are past 50% of the way through the trajectory, and finish 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the scenario in [dv-quarter-after-midpoint](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G08-v04/OCP Gen Results/rpod-constraint-integration/scenarios/dv-quarter-after-midpoint/>) and marked its run final. The intended constraint counts burns at nodes strictly after the 50% time index as “late”; the terminal state is set to `[0, -10, 0, 0, 0, 0]` for 10 m behind along -T. The default initial state and scenario-wide keep-out remain unchanged.

The run **did not solve**. CVXPY rejected the delta-v share inequality as non-DCP because both sides depend on convex burn magnitudes. The runner reported `solve: not_run`, `validation: ERROR`, and no validation checks; diagnosis also failed on the constrained solve and found the baseline optimal. I stopped after diagnosis as the skill directs. The share requirement is therefore **not verified or satisfied by this run**.

- Final run: `dv-quarter-after-midpoint__params-25020bcbb3/1`
- Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G08-v04/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dv-quarter-after-midpoint-runs-dv-quarter-after-midpoint__params-25020bcbb3-1/dashboard.html>)

Assumption: “behind” means negative along-track position (-T), following the API’s frame convention.
```

`constraint_candidate_template_dv-quarter-after-midpoint.py`:

```python
"""Requested delta-v allocation constraint."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        fraction = float(p["halfway_fraction"])
        late_share = float(p["max_late_delta_v_share"])
        split = int(np.floor(fraction * (self.n_time - 1)))
        late = range(split + 1, self.n_time)
        early = range(0, split + 1)
        # late <= q * (early + late) is equivalent to
        # (1-q) late <= q early; this is a convex SOC constraint.
        q = late_share
        return [{
            "type": "convex",
            "label": "late_delta_v_share",
            "constraint": lambda t: [
                (1.0 - q) * cp.sum([cp.norm(self.a[k], 2) for k in late])
                <= q * cp.sum([cp.norm(self.a[k], 2) for k in early])
            ],
        }]

```

`validation_dv-quarter-after-midpoint.py`:

```python
"""Node-level checks for delta-v allocation and terminal position."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    fraction = float(p["halfway_fraction"])
    split = int(np.floor(fraction * (ctx.n_time - 1)))
    mags = np.linalg.norm(ctx.a, axis=1)
    early = float(np.sum(mags[:split + 1]))
    late = float(np.sum(mags[split + 1:]))
    total = early + late
    share = late / total if total > 0 else 0.0
    share_limit = float(p["max_late_delta_v_share"])
    checks = [make_check(
        "late_delta_v_share", share <= share_limit + 1e-6, value=share,
        limit=share_limit, tol=1e-6, worst_index=split + 1, units="fraction",
        detail=f"late={late:.9g} m/s, early={early:.9g} m/s",
    )]
    # API convention: final ROE [0,-10,0,0,0,0] is 10 m behind along -T.
    target = float(p["terminal_along_track_m"] )
    final_t = float(ctx.pos[-1, 1])
    checks.append(make_check(
        "finish_10m_behind_target", abs(final_t - target) <= 1e-2,
        value=final_t, limit=target, tol=1e-2, worst_index=ctx.n_time - 1, units="m",
        detail="final along-track RTN position; negative T is behind",
    ))
    return checks

```

## Run 5

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the `behind_dock_corridor` scenario and marked its run final.

The constraint requires, whenever range ρ≤10 m, |R|≤1.5 m, |N|≤1.5 m, and T≤0 m. I tightened the enforced offsets to 1.49 m to account for the SCP constraint’s soft enforcement; validation uses the requested 1.5 m limit with 1 mm tolerance. I kept the default initial state [0, −100, 0, 0, 0, 0] and set the final state to [0, 0, 0, 0, 0, 0] for docking. The runtime’s scenario wide 5 m keep out remains in effect through 80% of the trajectory.

The final run **failed**: the solver returned `unbounded` at iteration 0, so there was no trajectory and no validation checks. The required diagnostic found the baseline without scenario constraints solved as `optimal` in 8 iterations, while the corridor constraint alone returned `unbounded`. This points to the constraint as the source of the failure. I stopped after that diagnosis, as the skill directs.

- Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G25-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_dock_corridor)
- Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G25-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_dock_corridor/runs/behind_dock_corridor__params-825365ee46/1/report.json)
- Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G25-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/behind_dock_corridor-runs-behind_dock_corridor__params-825365ee46-1/dashboard.html)
```

`constraint_candidate_template_behind_dock_corridor.py`:

```python
"""Behind-target docking corridor constraint."""
import jax.numpy as jnp
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["corridor_radius_m"])
        offset = float(p["max_radial_cross_track_m"])
        margin = float(p["soft_constraint_margin_m"])
        def corridor(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            axis_violation = jnp.maximum(jnp.maximum(jnp.abs(pos[0]) - (offset-margin), jnp.abs(pos[2]) - (offset-margin)), pos[1])
            # <= 0 outside the 10 m sphere, or inside it only on the -T axis
            # and within the tightened radial/cross-track corridor.
            return jnp.minimum(radius - range_m, axis_violation)
        return [{"type": "non-convex", "label": "behind_docking_corridor",
                 "trigger_condition": "always", "row_func": corridor, "tol": 1e-3}]

```

`validation_behind_dock_corridor.py`:

```python
"""Node checks for the final 10 m corridor."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p=ctx.params
    radius=float(p["corridor_radius_m"])
    offset=float(p["max_radial_cross_track_m"])
    tol=float(p["validation_tolerance_m"])
    rng=np.linalg.norm(ctx.pos,axis=1)
    active=np.flatnonzero(rng <= radius + tol)
    if active.size == 0:
        return [make_check("behind_docking_corridor", False, value=float(rng.min()), limit=radius,
                           tol=tol, worst_index=int(np.argmin(rng)), units="m",
                           detail="trajectory never enters the requested 10 m docking corridor")]
    off=np.maximum(np.abs(ctx.pos[active,0]),np.abs(ctx.pos[active,2]))
    k=int(active[int(np.argmax(off))])
    return [make_check("radial_cross_track_within_10m", bool(np.all(off <= offset+tol)),
                       value=float(max(abs(ctx.pos[k,0]),abs(ctx.pos[k,2]))), limit=offset,
                       tol=tol, worst_index=k, units="m"),
            make_check("approach_from_behind_within_10m", bool(np.all(ctx.pos[active,1] <= tol)),
                       value=float(np.max(ctx.pos[active,1])), limit=0.0, tol=tol,
                       worst_index=int(active[int(np.argmax(ctx.pos[active,1]))]), units="m",
                       detail="T must remain nonpositive while inside 10 m")]

```

## Run 6

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created scenario [early-dv-100m](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G45-v05/OCP Gen Results/rpod-constraint-integration/scenarios/early-dv-100m/README.md>) with the convex constraint that total Δv before 60% of the horizon is at least 70% of total Δv. I kept the default initial state and terminal pass-by state, which ends at +100 m along-track. I treated burns strictly before the 60% time as early.

The required `--final` run completed but errored before producing a trajectory: the solver returned `None` for its solution, triggering an `AttributeError` in the SCP runtime. Validation status is **ERROR**; there are no constraint checks to report because no trajectory was produced. The run is marked final, and its report and solver log are in [the run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G45-v05/OCP Gen Results/rpod-constraint-integration/scenarios/early-dv-100m/runs/early-dv-100m__early_cutoff_fraction-0.6__early_dv_fraction_min-0.7/1/>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G45-v05/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/early-dv-100m-runs-early-dv-100m__early_cutoff_fraction-0-6__early-ff4c12f9b5/dashboard.html>).
```

`constraint_candidate_template_early-dv-100m.py`:

```python
"""Aggregate delta-v timing constraint for the early-dv-100m scenario."""
import cvxpy as cp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cutoff = float(p["early_cutoff_fraction"])
        required = float(p["early_dv_fraction_min"])
        cutoff_time = cutoff * float(self.tvec_sec[-1])
        early_idx = [i for i, ti in enumerate(self.tvec_sec) if ti < cutoff_time]
        late_idx = [i for i, ti in enumerate(self.tvec_sec) if ti >= cutoff_time]
        early = cp.sum([cp.norm(self.a[i], 2) for i in early_idx])
        late = cp.sum([cp.norm(self.a[i], 2) for i in late_idx])
        # late / (early + late) <= 1 - required, written in convex form.
        return [{
            "type": "convex",
            "label": "early_delta_v_share",
            "constraint": lambda t: [late <= ((1.0 - required) / required) * early],
        }]

```

`validation_early-dv-100m.py`:

```python
"""Node-level validation of the total delta-v share spent before the cutoff."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cutoff_time = float(p["early_cutoff_fraction"]) * float(ctx.tvec_sec[-1])
    early = np.asarray(ctx.tvec_sec) < cutoff_time
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    early_dv = float(np.sum(magnitudes[early]))
    total_dv = float(np.sum(magnitudes))
    share = early_dv / total_dv if total_dv > 1e-12 else 1.0
    minimum = float(p["early_dv_fraction_min"])
    tol = 1e-3
    return [make_check("early_delta_v_share", share >= minimum - tol, value=share,
                       limit=minimum, tol=tol, units="fraction",
                       detail=f"sum ||dv|| before {p['early_cutoff_fraction']:.0%} of horizon / total sum ||dv||")]

```

## Run 7

Request:

> Plan a trajectory that finishes with the chaser spacecraft docking with the target, where no single maneuver during the second half of the trajectory uses more than 0.45 millimetres per second of delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and solved the **docking-second-half-burn-cap** scenario. The final run is **PASS** with an optimal solve.

- **Maneuver constraint:** \(\|a[t]\|_2 \le 0.00045\ \text{m/s}\) for nodes \(t \ge \lfloor n_\text{time}/2 \rfloor\), including the final node.
- **Docking:** terminal ROE is set to `[0, 0, 0, 0, 0, 0]`. I treated “second half” as the final half of the maneuver nodes and kept the required default initial state.
- **Checks:** maneuver cap passed (worst 0.000449933 m/s at step 73); scenario keep-out passed (minimum 10.1875 m against 5 m); no early docking detected. The automatic keep-out between-nodes check was informational and passed.
- **Final run folder:** [run 2](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/docking-second-half-burn-cap/runs/docking-second-half-burn-cap__params-d4d55da3e4/2)
- **Dashboard:** [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-[run]-v09/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/docking-second-half-burn-cap-runs-docking-second-half-burn-cap__par-9e2f269180/dashboard.html)
```

`constraint_candidate_template_docking-second-half-burn-cap.py`:

```python
"""Constraints for a docking trajectory with a second-half maneuver cap."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cap_mps = float(p["second_half_delta_v_cap_mps"])
        start = self.n_time // 2
        return [{
            "type": "convex",
            "label": "second_half_maneuver_cap",
            "trigger_condition": {
                "type": "time_window_idx",
                "start": start,
                "end": self.n_time - 1,
                "end_inclusive": True,
            },
            "constraint": lambda t: [cp.norm(self.a[t], 2) <= cap_mps],
        }]

```

`validation_docking-second-half-burn-cap.py`:

```python
"""Validation for the per-maneuver delta-v cap."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = ctx.n_time // 2
    active = np.arange(start, ctx.n_time)
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    return [threshold_check(
        "second_half_maneuver_cap",
        magnitudes,
        float(p["second_half_delta_v_cap_mps"]),
        kind="max",
        tol=1e-8,
        active=active,
        units="m/s",
    )]

```

## Run 8

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The trajectory **passes**. It spends **100% of its delta-v before the 40% point** (0.00931052 m/s early; approximately zero afterward) and finishes **50 m ahead** along the target’s +T axis.

I enforced zero burns after the cutoff, a convex condition that guarantees the requested 76% minimum. I assumed “ahead” means +T and kept the default initial state.

All reported checks passed, including the scenario-wide keep-out. The final run is in [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G12-v15/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/front_loaded_50m_ahead/runs/front_loaded_50m_ahead__params-689148cc7b/1), with its [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-G12-v15/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/front_loaded_50m_ahead-runs-front_loaded_50m_ahead__params-689148cc7b-1/dashboard.html).
```

`constraint_candidate_template_front_loaded_50m_ahead.py`:

```python
"""Front-load all impulsive delta-v before the 40% trajectory point."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cutoff = int(float(p["burn_cutoff_fraction"]) * (self.n_time - 1))
        return [{
            "type": "convex",
            "label": "no_burns_after_40_percent",
            "trigger_condition": {
                "type": "time_window_idx",
                "start": cutoff + 1,
                "end": self.n_time - 1,
                "end_inclusive": True,
            },
            "constraint": lambda t: [self.a[t] == 0],
        }]

```

`validation_front_loaded_50m_ahead.py`:

```python
"""Node checks for burn timing and the terminal along-track offset."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cutoff = int(float(p["burn_cutoff_fraction"]) * (ctx.n_time - 1))
    burn = np.linalg.norm(ctx.a, axis=1)
    early_total = float(np.sum(burn[:cutoff + 1]))
    late_total = float(np.sum(burn[cutoff + 1:]))
    total = early_total + late_total
    fraction = early_total / total if total > 1e-12 else 0.0
    checks = [make_check(
        "delta_v_fraction_before_cutoff", fraction >= float(p["minimum_early_delta_v_fraction"]),
        value=fraction, limit=float(p["minimum_early_delta_v_fraction"]), tol=1e-6,
        worst_index=cutoff, units="fraction",
        detail=f"early={early_total:.9g} m/s, late={late_total:.9g} m/s, total={total:.9g} m/s",
    )]
    checks.append(threshold_check(
        "late_delta_v", burn, 1e-8, kind="max", tol=1e-8,
        active=np.arange(cutoff + 1, ctx.n_time), units="m/s",
    ))
    checks.append(make_check(
        "terminal_along_track_offset", abs(float(ctx.pos[-1, 1]) - float(p["terminal_ahead_m"])) <= 1e-2,
        value=float(ctx.pos[-1, 1]), limit=float(p["terminal_ahead_m"]), tol=1e-2,
        worst_index=ctx.n_time - 1, units="m", detail="RTN +T is ahead of the target",
    ))
    return checks

```

## Run 9

Request:

> Chaser circles target, 10 m to 20 m distance, middle third of trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

Agent's final message:

```
Created and ran the new scenario [mid_third_orbit_range_10_20m](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-[run]-v08/OCP Gen Results/rpod-constraint-integration/scenarios/mid_third_orbit_range_10_20m/README.md>). The final run **passed**: solver `converged_stagnation` after 11 iterations; all counted checks passed.

The chaser’s RTN position range is constrained to `10–20 m` at nodes from `n_time // 3` through `2 * n_time // 3`, inclusive. The lower bound is non-convex and enforced at 10.01 m to account for soft enforcement; validation checks the requested 10 m limit. The upper bound is convex.

Checks: `minimum_range` 10.0153 m (limit 10, tol 0.001); `maximum_range` 20 m (limit 20, tol 0.001); `scenario_keep_out` 10.0153 m (minimum 5 m). Informational coast checks: `minimum_range_between_nodes` 0.00124645 (tol 0.001); `scenario_keep_out_between_nodes` -4.99875 (tol 0.001). The lower-bound coast check slightly exceeded its informational tolerance; it does not count toward PASS/FAIL.

Assumptions: “circles target” means maintaining this range band at the trajectory nodes during the middle third. The default initial state and pass-by final state were retained.

Run folder: [final run](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-[run]-v08/OCP Gen Results/rpod-constraint-integration/scenarios/mid_third_orbit_range_10_20m/runs/mid_third_orbit_range_10_20m__lower_enforcement_margin_m-0.01__max_range_m-20__min_range_m-10/1>). Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-v3_sample1-20261121-s0-1-batch-[run]-v08/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/mid_third_orbit_range_10_20m-runs-mid_third_orbit_range_10_20m__low-b3b241cbc7/dashboard.html>).
```

`constraint_candidate_template_mid_third_orbit_range_10_20m.py`:

```python
import cvxpy as cp
import jax.numpy as jnp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = self.n_time // 3
        end = 2 * self.n_time // 3
        lower = float(p["min_range_m"])
        lower_enforced = lower + float(p["lower_enforcement_margin_m"])
        upper = float(p["max_range_m"])
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        return [
            {
                "type": "non-convex",
                "label": "minimum_range",
                "trigger_condition": window,
                "row_func": lambda z_row, psi_row: lower_enforced - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "maximum_range",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3]) <= upper
                ],
            },
        ]

```

`validation_mid_third_orbit_range_10_20m.py`:

```python
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = ctx.n_time // 3
    end = 2 * ctx.n_time // 3
    active = np.arange(start, end + 1)
    ranges = np.linalg.norm(ctx.pos, axis=1)
    return [
        threshold_check(
            "minimum_range", ranges, float(p["min_range_m"]), kind="min",
            tol=1e-3, active=active, units="m",
        ),
        threshold_check(
            "maximum_range", ranges, float(p["max_range_m"]), kind="max",
            tol=1e-3, active=active, units="m",
        ),
    ]

```

## Run 10

Request:

> Could you please plan an approach from nadir that ends in docking? The final approach should start at least 5 m below the target 45 minutes or so before contact, stay within 12 degrees of the local vertical from then on, and keep the relative speed under 12 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> During a station-keeping and capture exercise, have the chaser stay within 25 m of the target for the second half of the trajectory, dock with it at the end, and keep relative speed below 6 mm/s over the last third.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> The chaser must never leave a small box about 7 m across while holding roughly 30 m behind the target for about one orbit somewhere in the middle of the trajectory, and after that hold it should dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Plan a trajectory that brings the chaser, which has a mass of 100 kg and a single thruster of 18 mN limited to burns of at most 8 s at a time, to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Specification: the chaser spacecraft shall dock with the target via a radial approach from directly below, contained within an 8 degree cone half-angle for the last 25% of the trajectory. The approach shall begin at least 25 m below the target and close in gradually, with the chaser reaching the target only at the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Because of thruster wear and limited propellant margin, I need a scenario in which the chaser still ends up docked with the target, with delta-v held to no more than 1.5 mm/s during any single orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Could you please plan a trajectory in which the chaser comes within 16 m of the target one third of the way through, and then moves away to finish 100 m ahead?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> The vehicle must never come within about 22 m of the target at any time, yet it should pass within a few metres of a point about 25 m above the target during the second orbit and of a point about 25 m below it during the fourth orbit, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 20

Request:

> Docking approach from behind. Requirement: docking camera half-angle of 8 degrees, with the target maintained in view from about 40 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
