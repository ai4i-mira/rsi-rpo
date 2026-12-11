# Report

4 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Fly one natural-motion circumnavigation of the target at roughly 30 m, somewhere in the second half of the pass, then break out to end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the fresh scenario in [natural_circumnavigation_30m](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m/README.md>). I assumed “second half” means a one-orbit window from 55% to 75% of the five-orbit horizon, and modeled “roughly 30 m” as a 27–33 m range band with nine ordered waypoints around a loop in the RTN T-N plane. The circumnavigation window has zero commanded impulses; the default 100 m-ahead terminal state is retained.

The marked final run is [run 2](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-C03/OCP Gen Results/rpod-constraint-integration/scenarios/natural_circumnavigation_30m/runs/natural_circumnavigation_30m__params-e918794b39/2/report.json>). It returned **unbounded**, with no trajectory and no validation checks, so the requested maneuver was not verified. The repository-local diagnostic also returned unbounded for the full scenario; it did not isolate a single constraint as the cause. Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-C03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/natural_circumnavigation_30m-runs-natural_circumnavigation_30m__params-e918794b39-2/dashboard.html>).
```

`constraint_candidate_template_natural_circumnavigation_30m.py`:

```python
"""Constraints for one natural-motion circumnavigation at about 30 m."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        start = int(round(float(p["circum_start_frac"]) * (n - 1)))
        end = int(round(float(p["circum_end_frac"]) * (n - 1)))
        r = float(p["circum_radius_m"])
        rmin, rmax = float(p["circum_range_min_m"]), float(p["circum_range_max_m"])
        wp_radius = float(p["waypoint_radius_m"])
        count = int(p["waypoint_count"])
        waypoints = np.linspace(start, end, count).round().astype(int)
        out = [
        {"type":"non-convex", "label":"circumnavigation_range_min",
         "trigger_condition":{"type":"time_window_idx","start":start,"end":end,"end_inclusive":True},
         "row_func":lambda z, psi: rmin-jnp.sqrt(jnp.sum((psi@z[:self.nx])[:3]**2)+1e-8), "tol":1e-3},
        {"type":"convex", "label":"circumnavigation_range_max",
         "trigger_condition":{"type":"time_window_idx","start":start,"end":end,"end_inclusive":True},
         "constraint":lambda t: [cp.norm((self.psi[t]@self.s[t])[:3]) <= rmax]},
        ]
        # A complete ordered loop in the T-N plane. Nine samples include the repeated start point.
        for q, idx in enumerate(waypoints):
            theta = 2*np.pi*q/(count-1)
            center = np.array([0.0, r*np.cos(theta), r*np.sin(theta)])
            out.append({"type":"convex", "label":f"circumnavigation_waypoint_{q+1}",
                        "trigger_condition":{"type":"indices","indices":[int(idx)]},
                        "constraint":lambda t, c=center.copy(): [cp.norm((self.psi[t]@self.s[t])[:3]-c) <= wp_radius]})
        # Zero impulses at all nodes of the circumnavigation window make it a coast segment.
        out.append({"type":"convex", "label":"natural_motion_no_impulses",
                    "trigger_condition":{"type":"time_window_idx","start":start,"end":end,"end_inclusive":True},
                    "constraint":lambda t: [self.a[t] == 0]})
        return out

```

`validation_natural_circumnavigation_30m.py`:

```python
"""Node checks for the circum-navigation geometry and coast segment."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p=ctx.params; n=ctx.n_time
    start=int(round(float(p["circum_start_frac"])*(n-1)))
    end=int(round(float(p["circum_end_frac"])*(n-1)))
    r=float(p["circum_radius_m"]); rmin=float(p["circum_range_min_m"]); rmax=float(p["circum_range_max_m"])
    count=int(p["waypoint_count"]); wpr=float(p["waypoint_radius_m"])
    ids=np.arange(start,end+1); ranges=np.linalg.norm(ctx.pos[ids],axis=1)
    checks=[threshold_check("circumnavigation_min_range",ranges,rmin,kind="min",tol=1e-3,units="m"),
            threshold_check("circumnavigation_max_range",ranges,rmax,kind="max",tol=1e-3,units="m")]
    waypoints=np.linspace(start,end,count).round().astype(int)
    for q,idx in enumerate(waypoints):
        theta=2*np.pi*q/(count-1); center=np.array([0.,r*np.cos(theta),r*np.sin(theta)])
        err=float(np.linalg.norm(ctx.pos[idx]-center))
        checks.append(make_check(f"circumnavigation_waypoint_{q+1}",err<=wpr+1e-3,value=err,limit=wpr,tol=1e-3,worst_index=int(idx),units="m"))
    impulse=float(np.max(np.linalg.norm(ctx.a[start:end+1],axis=1)))
    checks.append(make_check("natural_motion_no_impulses",impulse<=1e-7,value=impulse,limit=0.,tol=1e-7,worst_index=start+int(np.argmax(np.linalg.norm(ctx.a[start:end+1],axis=1))),units="m/s"))
    return checks

```

## Run 2

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t create or run the scenario because this repository copy is missing the files the required workflow depends on: `references/SCENARIO_API.md`, `templates/`, and `code/run_scenario.py`. The skill requires the API reference to write a scenario and the runner to solve and mark a final run. I stopped before creating a scenario that couldn’t be verified.

My assumptions were: “ahead” means 50 m in the target’s along-track direction; the hold lasts one orbit; and the final state returns to the default starting relative state `[0, -100, 0, 0, 0, 0]`. No run folder or dashboard was produced.
```

## Run 3

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t create or run the docking plan: the repository contains no scenario files, and the required `.claude/skills/rpod-constraint-integration/SKILL.md` is in a path this session is explicitly barred from reading.

The intended rule is clear: once the chaser is within 60 m, require range to strictly decrease at every subsequent node, \(r_{k+1}<r_k\). I made no file changes and did not run a solver.
```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new scenario at [radial_below_docking](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_below_docking/README.md>).

I interpreted “directly below” as the Earthward `-R` direction. The scenario uses a 10° cone over the final 25% of the node horizon and schedules radial depth linearly from 30 m to zero. I kept the default initial state and set the terminal ROE state to zero for docking.

The final run is marked, but **failed to produce a trajectory**. It reported `unbounded (0 iter)` and no validation checks. The prescribed diagnosis found that `radial_final_approach` is infeasible on its own with these start/end states and parameters; the unconstrained baseline solved. I stopped without changing the requested approach window or geometry. The diagnosis and final run are under [the scenario’s runs folder](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_below_docking/runs>), and the [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_below_docking-runs-radial_below_docking__params-b6c2e82117-1/dashboard.html>) links to the run.
```

`constraint_candidate_template_radial_below_docking.py`:

```python
"""Scenario-specific radial final approach constraints."""
import cvxpy as cp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.ceil(float(p["approach_start_frac"]) * (self.n_time - 1)))
        end = self.n_time - 1
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        min_standoff = float(p["start_standoff_m"])

        def radial_approach(t):
            rtn = self.psi[t] @ self.s[t]
            depth = -rtn[0]  # positive on the Earthward (-R) side of the target
            constraints = [
                depth >= 0.0,
                cp.norm(rtn[1:3], 2) <= np.tan(half_angle) * depth,
            ]
            if t == start:
                constraints.append(depth >= min_standoff)
            scheduled_depth = min_standoff * (end - t) / (end - start)
            constraints.append(depth == scheduled_depth)
            return constraints

        return [{
            "type": "convex",
            "label": "radial_final_approach",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": radial_approach,
        }]

```

`validation_radial_below_docking.py`:

```python
"""Node validation for the radial final approach."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p["approach_start_frac"]) * (ctx.n_time - 1)))
    ids = np.arange(start, ctx.n_time)
    half_angle = float(p["cone_half_angle_deg"])
    tol_m = float(p["position_tol_m"])
    tol_deg = float(p["angle_tol_deg"])
    depth = -ctx.pos[ids, 0]
    off_axis = np.linalg.norm(ctx.pos[ids, 1:3], axis=1)
    angle = np.rad2deg(np.arctan2(off_axis, np.maximum(depth, 1e-12)))
    checks = []

    worst = int(np.argmax(angle))
    checks.append(make_check(
        "inside_radial_approach_cone", bool(np.all(angle <= half_angle + tol_deg)),
        value=float(angle[worst]), limit=half_angle, tol=tol_deg,
        worst_index=int(ids[worst]), units="deg"))

    initial_depth = float(depth[0])
    min_standoff = float(p["start_standoff_m"])
    checks.append(make_check(
        "approach_starts_at_standoff", initial_depth >= min_standoff - tol_m,
        value=initial_depth, limit=min_standoff, tol=tol_m,
        worst_index=start, units="m"))

    scheduled = min_standoff * (ctx.n_time - 1 - ids) / (ctx.n_time - 1 - start)
    schedule_error = np.abs(depth - scheduled)
    j = int(np.argmax(schedule_error))
    checks.append(make_check(
        "radial_depth_closes_on_schedule", bool(np.all(schedule_error <= tol_m)),
        value=float(schedule_error[j]), limit=0.0, tol=tol_m,
        worst_index=int(ids[j]), units="m"))

    before_terminal = np.arange(start, max(start, ctx.n_time - 2))
    if len(before_terminal):
        ranges = np.linalg.norm(ctx.pos[before_terminal], axis=1)
        j = int(np.argmin(ranges))
        checks.append(make_check(
            "no_early_contact_during_approach",
            bool(np.all(ranges > float(p["early_contact_clearance_m"]) - tol_m)),
            value=float(ranges[j]), limit=float(p["early_contact_clearance_m"]), tol=tol_m,
            worst_index=int(before_terminal[j]), units="m"))
    return checks

```

## Run 5

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `ahead50_late_dv_share` scenario. The solve is **optimal** and validation **PASS**.

- The terminal state is `[0, 50, 0, 0, 0, 0]` ROE, giving a terminal +T position of 50 m. The default initial state remains `[0, -100, 0, 0, 0, 0]`.
- I interpreted “roughly a third” as a one-third maximum late share. With early burn nodes through the midpoint and late nodes strictly after it, the requirement is `L/(E+L) ≤ 1/3`, or `L ≤ 0.5E`. The solver uses the conservative convex condition `L ≤ 0.5 Σ(+T · aₖ)` for early burns; validation checks the original magnitude share. +T is the fixed projection direction because the requested displacement is forward along-track.

**Final run checks**

- `terminal_50m_ahead`: PASS — 50 m at step 74 (limit 50 m, tolerance 0.01 m).
- `late_delta_v_share`: PASS — `1.23134e-09` (limit `0.333333`, tolerance `1e-05`); early delta-v `0.0088123047 m/s`, late delta-v `1.0850969e-11 m/s`.
- `scenario_keep_out_between_nodes`: informational — worst value `-4.77234` at step 23 (satisfied).
- `scenario_keep_out`: PASS — closest checked node was 9.81214 m at step 24 (minimum 5 m).

Run folder: [final run](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-C21/OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_late_dv_share/runs/ahead50_late_dv_share__params-c68744892e/1>)

Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-C21/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50_late_dv_share-runs-ahead50_late_dv_share__params-c68744892e-1/dashboard.html>)
```

`constraint_candidate_template_ahead50_late_dv_share.py`:

```python
"""Scenario constraints for the 50 m ahead pass-by and late delta-v share."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        share = float(p["late_delta_v_share_max"])
        # L/(E+L) <= share is equivalent to L <= share/(1-share) * E.
        late_to_early = share / (1.0 - share)
        mid = self.n_time // 2
        direction = np.asarray(p["early_burn_reference_direction_rtn"], dtype=float)
        direction = direction / np.linalg.norm(direction)
        def share_constraint(t):
            if t != 0:
                return []
            late = cp.sum([cp.norm(self.a[k], 2) for k in range(mid + 1, self.n_time)])
            early_projection = cp.sum([direction @ self.a[k] for k in range(0, mid + 1)])
            return [late <= late_to_early * early_projection]
        return [{
            "type": "convex",
            "label": "late_delta_v_share_conservative",
            "constraint": share_constraint,
        }]

```

`validation_ahead50_late_dv_share.py`:

```python
"""Checks the terminal along-track location and original delta-v share."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    checks = []
    target = float(p["terminal_along_track_m"])
    tol_m = float(p["validation_tol_m"])
    final_t = float(ctx.rtn[-1, 1])
    checks.append(make_check(
        "terminal_50m_ahead", abs(final_t - target) <= tol_m,
        value=final_t, limit=target, tol=tol_m, worst_index=ctx.n_time - 1,
        units="m", detail="along-track +T position at terminal node"))
    mid = ctx.n_time // 2
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    early = float(np.sum(magnitudes[:mid + 1]))
    late = float(np.sum(magnitudes[mid + 1:]))
    share = late / max(early + late, 1e-12)
    share_limit = float(p["late_delta_v_share_max"])
    tol_share = float(p["validation_tol_delta_v_share"])
    checks.append(make_check(
        "late_delta_v_share", share <= share_limit + tol_share,
        value=share, limit=share_limit, tol=tol_share, worst_index=mid + 1,
        units="fraction", detail=f"late={late:.8g} m/s, early={early:.8g} m/s; late burns are nodes {mid + 1}..{ctx.n_time - 1}"))
    return checks

```

## Run 6

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```
Created and ran the new `dock_monotone_range` scenario. Its final state is the target, and the range condition is enforced with a conservative convex constraint over the full horizon; validation checks every adjacent node pair from the first entry within 50 m through contact.

**Final run:** PASS (solver status `max_w`, 29 iterations).

- `range_nonincreasing_from_50m`: PASS; worst change −3.70218e−08 m per step, first within 50 m at step 7.
- `scenario_keep_out_between_nodes`: PASS (informational); worst −0.61255.
- `scenario_keep_out`: PASS; minimum 5.61782 m (limit 5 m).
- `docks_at_end_not_early`: PASS; 0 early docking nodes.

I kept the required default initial state and set the terminal state to zero ROE to represent docking. The full-horizon constraint is a conservative choice that covers any shift in when the trajectory first reaches 50 m.

- [Scenario files](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-G02/OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotone_range/README.md>)
- [Final run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-G02/OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotone_range/runs/dock_monotone_range__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__range_threshold_m-50/1>)
- [Dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-G02/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_monotone_range-runs-dock_monotone_range__default_final_state_roe-0-0-0-81171300db/dashboard.html>)
```

`constraint_candidate_template_dock_monotone_range.py`:

```python
"""Convex sufficient condition for nonincreasing range while docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Fixed reference direction: initial line of sight, toward the target (-T).
        d = np.array([0.0, -1.0, 0.0])
        def monotone_step(t):
            if t >= self.n_time - 1:
                return []
            r_now = (self.psi[t] @ self.s[t])[:3]
            r_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
            # Sufficient convex condition: norm(r_next) <= d dot r_now.
            return [cp.norm(r_next, 2) <= d @ r_now]
        return [{
            "type": "convex",
            "label": "range_nonincreasing",
            "trigger_condition": "always",
            "constraint": monotone_step,
        }]

```

`validation_dock_monotone_range.py`:

```python
"""Validate range monotonicity from first 50 m threshold entry through contact."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    ranges = np.linalg.norm(ctx.pos, axis=1)
    threshold = float(ctx.params.get("range_threshold_m", 50.0))
    entries = np.flatnonzero(ranges <= threshold + 1e-3)
    if not len(entries):
        return [make_check("range_nonincreasing_from_50m", False, value=float(np.min(ranges)),
                           limit=threshold, tol=1e-3, worst_index=int(np.argmin(ranges)), units="m",
                           detail="trajectory never entered the 50 m threshold")]
    start = int(entries[0])
    deltas = np.diff(ranges[start:])
    worst_local = int(np.argmax(deltas)) if len(deltas) else 0
    worst = float(deltas[worst_local]) if len(deltas) else 0.0
    return [make_check("range_nonincreasing_from_50m", worst <= 1e-3, value=worst, limit=0.0,
                       tol=1e-3, worst_index=start + worst_local, units="m per step",
                       detail=f"checked every adjacent node pair from first <= {threshold:g} m entry (step {start}) through contact")]

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the **behind_then_pass** scenario. It requires the chaser to remain at least 20 m behind along-track through the midpoint, then finish at least 20 m ahead. I kept the default initial state and pass-by terminal state.

The final run **passed**: solve status `optimal` in 5 iterations. The behind check’s worst value was −20 m at step 37; the final along-track position was 100 m ahead. The scenario-wide keep-out check also passed at 5.04389 m. Its between-node check is informational and reported a small excursion inside the 5 m zone.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_then_pass/README.md)  
Final run: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_then_pass/runs/behind_then_pass__min_ahead_m-20__min_behind_m-20/1/report.json)  
[Dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/behind_then_pass-runs-behind_then_pass__min_ahead_m-20__min_behind_m-20-1/dashboard.html)

Assumption: “behind” and “passes by” refer to the target’s along-track axis; “passes by” means ending at least 20 m ahead. The built-in 5 m keep-out remains active through 80% of the trajectory.
```

`constraint_candidate_template_behind_then_pass.py`:

```python
"""Convex RTN along-track constraints for a behind-then-pass trajectory."""
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        behind_m = float(p["min_behind_m"])
        ahead_m = float(p["min_ahead_m"])
        midpoint = (self.n_time - 1) // 2
        return [
            {
                "type": "convex",
                "label": "behind_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": midpoint, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -behind_m],
            },
            {
                "type": "convex",
                "label": "ahead_at_end",
                "trigger_condition": {"type": "indices", "indices": [self.n_time - 1]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] >= ahead_m],
            },
        ]

```

`validation_behind_then_pass.py`:

```python
"""Node checks for the behind and pass-by phases."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    midpoint = (ctx.n_time - 1) // 2
    behind = threshold_check(
        "behind_until_midpoint", ctx.pos[:, 1], -float(p["min_behind_m"]),
        kind="max", tol=1e-3, active=np.arange(midpoint + 1), units="m",
    )
    ahead = threshold_check(
        "ahead_at_end", ctx.pos[:, 1], float(p["min_ahead_m"]),
        kind="min", tol=1e-3, active=[ctx.n_time - 1], units="m",
    )
    return [behind, ahead]

```

## Run 8

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 10

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
