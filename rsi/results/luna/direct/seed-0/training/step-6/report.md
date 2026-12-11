# Report

8 failed runs and 12 passing runs, 9 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 1.64 m

Agent's final message:

```
The final run **passes**: the solver returned `optimal` in 12 iterations, and both validation checks passed.

- **Array clearance:** minimum node distance was **3.00333 m** at step 30, against the 3 m requirement. The runtime also enforced clearance along coast segments.
- **Scenario keep out:** minimum distance was **6.67754 m**, against the 5 m requirement through 80% of the trajectory.
- Both between node checks passed and are informational.

I assumed the 10 m width is cross track (N) and modeled the arrays as a zero thickness rectangle centered on the target, spanning ±20 m along track and ±5 m cross track. The initial state stayed at the prescribed default; the final state is 100 m ahead along track.

Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C01/OCP Gen Results/rpod-constraint-integration/scenarios/array_clearance_pass/runs/array_clearance_pass-431db4c2/1>)  
Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C01/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/array_clearance_pass-runs-array_clearance_pass-431db4c2-1/dashboard.html>)
```

`constraint_candidate_template_array_clearance_pass.py`:

```python
"""Solar-array envelope clearance scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_t = float(p["array_half_length_along_track_m"])
        half_n = float(p["array_half_width_cross_track_m"])
        clearance = float(p["array_clearance_m"])
        def outside_box_clearance(z_row, psi_row):
            r = psi_row @ z_row[:self.nx]
            # Distance to the closed, zero-thickness rectangular panel envelope in RTN.
            excess = jnp.maximum(jnp.abs(r[:3]) - jnp.array([0.0, half_t, half_n]), 0.0)
            return clearance - jnp.sqrt(jnp.sum(excess * excess) + 1e-8)
        return [{
            "type": "non-convex",
            "label": "solar_array_clearance",
            "trigger_condition": "always",
            "row_func": outside_box_clearance,
            "tol": 1e-3,
        }]

```

`validation_array_clearance_pass.py`:

```python
"""Independent node validation for panel-envelope clearance."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p=ctx.params
    ht=float(p["array_half_length_along_track_m"]); hn=float(p["array_half_width_cross_track_m"]); c=float(p["array_clearance_m"])
    excess=np.maximum(np.abs(ctx.pos)-np.array([0.0,ht,hn]),0.0)
    distance=np.linalg.norm(excess,axis=1)
    margin=distance-c
    i=int(np.argmin(margin))
    return [make_check("solar_array_clearance", margin[i] >= -1e-3, value=float(distance[i]), limit=c, tol=1e-3, worst_index=i, units="m", detail="minimum Euclidean distance to rectangular solar-array envelope at trajectory nodes") ]

```

## Run 2

Request:

> Fly one natural-motion circumnavigation of the target at roughly 30 m, somewhere in the second half of the pass, then break out to end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The final run is marked, but **it failed**. The first solve was optimal and met the 27–33 m radius band and 100 m ahead endpoint, but its angular change was only −0.011 rad, so it did not circumnavigate. I added quarter-turn phase sectors; the revised solve returned **unbounded** with no trajectory.

The diagnosis found the coast and phase-sector constraints conflict. Several combinations involving the annular bounds also produced solver issues. This setup therefore does not demonstrate a feasible natural-motion circumnavigation.

Assumptions: the orbit is in the R–T plane, runs from 55% to 75% of the five-orbit horizon (one target orbit), and “roughly 30 m” means 27–33 m. The default initial state and 100 m ahead terminal state were retained.

- Final run: `natural_motion_circumnavigation-6510d264/2`
- Checks: no checks ran because the solver returned no trajectory.
- Diagnosis: [diagnose.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C03/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/natural_motion_circumnavigation/diagnose.json)
- Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C03/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/natural_motion_circumnavigation-runs-natural_motion_circumnavigation-6510d264-2/dashboard.html)

The diagnosis points to the zero-burn coast and imposed phase sectors as a conflicting pair. A different orbit window or phase schedule would need to be specified before another attempt.
```

`constraint_candidate_template_natural_motion_circumnavigation.py`:

```python
"""Natural-motion circumnavigation scenario constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        start = int(round(float(p["orbit_start_frac"]) * (n - 1)))
        end = int(round(float(p["orbit_end_frac"]) * (n - 1)))
        r = float(p["orbit_radius_m"])
        tol = float(p["orbit_radial_tolerance_m"])
        quarter_nodes = [int(round(start + (end-start)*k/4)) for k in range(5)]
        axis = [(1,0),(0,1),(-1,0),(0,-1),(1,0)]
        phase_constraints = []
        for idx, (ar, at) in zip(quarter_nodes, axis):
            def sector(t, idx=idx, ar=ar, at=at):
                if t != idx:
                    return []
                xy = (self.psi[t] @ self.s[t])[:2]
                along = ar*xy[0] + at*xy[1]
                cross = -at*xy[0] + ar*xy[1]
                tan_half = np.tan(np.deg2rad(30.0))
                return [along >= (r-tol)*np.cos(np.deg2rad(30.0)), cp.abs(cross) <= tan_half*along]
            phase_constraints.append(sector)
        return [
            {"type":"convex", "label":"coast_during_orbit",
             "trigger_condition":{"type":"time_window_idx","start":start,"end":end-1,"end_inclusive":True},
             "constraint":lambda t: [cp.norm(self.a[t], 2) <= 1e-9]},
            {"type":"convex", "label":"circumnavigation_phase_sectors",
             "constraint":lambda t: sum((fn(t) for fn in phase_constraints), [])},
            {"type":"non-convex", "label":"circumnavigation_outer_radius",
             "trigger_condition":{"type":"time_window_idx","start":start,"end":end,"end_inclusive":True},
             "row_func":lambda z, psi: jnp.linalg.norm((psi @ z[:self.nx])[:3]) - (r + tol), "tol":1e-3},
            {"type":"non-convex", "label":"circumnavigation_inner_radius",
             "trigger_condition":{"type":"time_window_idx","start":start,"end":end,"end_inclusive":True},
             "row_func":lambda z, psi: (r - tol) - jnp.linalg.norm((psi @ z[:self.nx])[:3]), "tol":1e-3},
        ]

```

`validation_natural_motion_circumnavigation.py`:

```python
"""Node checks for the natural-motion orbit and final pass-by."""
import numpy as np
from validation_tools import threshold_check, make_check

def run_all_validations(ctx):
    p=ctx.params
    n=ctx.n_time
    i0=int(round(float(p["orbit_start_frac"])*(n-1)))
    i1=int(round(float(p["orbit_end_frac"])*(n-1)))
    rad=np.linalg.norm(ctx.pos,axis=1)
    active=np.arange(i0,i1+1)
    r=float(p["orbit_radius_m"]); tol=float(p["orbit_radial_tolerance_m"])
    checks=[threshold_check("circumnavigation_radius_max",rad,r+tol,kind="max",tol=1e-3,active=active,units="m"),
            threshold_check("circumnavigation_radius_min",rad,r-tol,kind="min",tol=1e-3,active=active,units="m")]
    xy=ctx.pos[i0:i1+1,:2]
    ang=np.unwrap(np.arctan2(xy[:,1],xy[:,0]))
    winding=float(ang[-1]-ang[0]) if len(ang)>1 else 0.0
    target=2*np.pi*np.sign(winding if abs(winding)>1e-9 else 1.0)
    err=min(abs(winding-target),abs(winding+target))
    checks.append(make_check("one_circumnavigation_winding",err<=float(p["winding_tolerance_rad"]),value=err,limit=float(p["winding_tolerance_rad"]),tol=0.0,worst_index=i1,units="rad",detail=f"signed angular change={winding:.6g} rad"))
    checks.append(make_check("terminal_100m_ahead",abs(ctx.pos[-1,1]-100.0)<=0.1 and np.linalg.norm(ctx.pos[-1,[0,2]])<=0.1,value=float(ctx.pos[-1,1]),limit=100.0,tol=0.1,worst_index=n-1,units="m",detail=f"terminal RTN position={ctx.pos[-1].tolist()}"))
    return checks

```

## Run 3

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 1e+03 mm/s

Agent's final message:

```
The final run is **FAIL**. It reached contact and met the average closing-rate limit, but range increased by **0.527244 m** between nodes 12 and 13, exceeding the 0.001 m tolerance.

I assumed “average rate” means total range closed divided by the full five-orbit horizon. I set the initial ROE state to `[0, -40, 0, 0, 0, 0]` and the final state to zero. The shrinking range envelope shaped the approach, but it did not ensure monotonic range. Diagnosis found the same monotonicity failure both without scenario constraints and with the envelope alone; the solver reported `max_w` for those constrained runs.

**Final run checks**

- `range_never_increases`: **FAIL** — worst increase 0.527244 m at step 12; limit 0, tolerance 0.001 m.
- `average_closing_rate`: **PASS** — 0.0872007 m/min; limit 0.10 m/min, tolerance 0.00001 m/min.
- `contact_at_end`: **PASS** — final range 4.85738×10⁻⁷ m; limit 0.01 m.
- `scenario_keep_out_between_nodes`: informational — worst 0.00436258 at step 22.
- `scenario_keep_out`: **PASS** — worst range 5.01019 m; minimum 5 m.
- `docks_at_end_not_early`: **PASS** — no early docking.

The diagnostic’s baseline also failed `range_never_increases` (solve `optimal`, 8 iterations); the envelope only run failed the same check (`max_w`, 33 iterations). The requirement is therefore **not demonstrated as satisfied**.

Scenario files: [README.md](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C23/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/slow_monotone_contact/README.md), [case_params.json](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C23/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/slow_monotone_contact/case_params.json). Final run folder: `.../scenarios/slow_monotone_contact/runs/slow_monotone_contact-5f1ef68a/1/`. Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C23/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/slow_monotone_contact-runs-slow_monotone_contact-5f1ef68a-1/dashboard.html).
```

`constraint_candidate_template_slow_monotone_contact.py`:

```python
import cvxpy as cp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        initial_range = float(p["initial_range_m"])
        return [{"type": "convex", "label": "shrinking_range_envelope",
                 "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= initial_range * (1.0 - t / (self.n_time - 1))]}]

```

`validation_slow_monotone_contact.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    ranges = np.linalg.norm(ctx.pos, axis=1)
    dr = np.diff(ranges)
    tol_range = float(p.get("monotonicity_tol_m", 1e-3))
    wi = int(np.argmax(dr)) if dr.size else 0
    checks = [make_check("range_never_increases", bool(np.all(dr <= tol_range)), value=float(np.max(dr)) if dr.size else 0.0, limit=0.0, tol=tol_range, worst_index=wi, units="m per node", detail="maximum consecutive-node range increase")]
    duration_min = float(ctx.tvec_sec[-1] - ctx.tvec_sec[0]) / 60.0
    mean_rate = (ranges[0] - ranges[-1]) / duration_min if duration_min > 0 else float("inf")
    checks.append(threshold_check("average_closing_rate", np.asarray([mean_rate]), float(p["max_average_rate_m_per_min"]), kind="max", tol=float(p.get("average_rate_tol_m_per_min", 1e-5)), units="m/min"))
    contact_tol = float(p.get("contact_tolerance_m", 0.01))
    checks.append(make_check("contact_at_end", bool(ranges[-1] <= contact_tol), value=float(ranges[-1]), limit=contact_tol, tol=0.0, worst_index=ctx.n_time - 1, units="m"))
    return checks

```

## Run 4

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The final run is **FAIL**. The solver returned `unbounded` at iteration 0, so there is no trajectory and no validation checks to report. The run is marked final at:

- Run: [run folder](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-G01/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/end_100m_gap_37min/runs/end_100m_gap_37min-333c645c/1)
- Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-G01/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/end_100m_gap_37min-runs-end_100m_gap_37min-333c645c-1/dashboard.html)

Diagnosis found that `maneuver_spacing` alone causes the failure; the unconstrained baseline solves. I encoded spacing by limiting the combined burn magnitude of every pair of nodes less than 2,220 seconds apart to `1e-5 m/s`, and defined a maneuver as a burn greater than `1e-5 m/s`. The endpoint is `[0, 100, 0, 0, 0, 0]` ROE, representing 100 m ahead along-track; the default initial state and scenario-wide keep-out were retained.

I did not search for looser spacing parameters. The constraint needs a different formulation or an approved adjustment to be feasible.
```

`constraint_candidate_template_end_100m_gap_37min.py`:

```python
"""Terminal pass-by and minimum maneuver spacing scenario constraints."""
import cvxpy as cp
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap = float(p["minimum_maneuver_separation_sec"])
        cap = float(p["pair_burn_sum_cap_mps"])
        pairs = [(i, j) for i in range(self.n_time) for j in range(i + 1, self.n_time)
                 if float(self.tvec_sec[j] - self.tvec_sec[i]) < gap]
        return [{
            "type": "convex",
            "label": "maneuver_spacing",
            "trigger_condition": "always",
            "constraint": lambda t: ([cp.norm(self.a[i], 2) + cp.norm(self.a[j], 2) <= cap
                                      for i, j in pairs] if t == 0 else []),
        }]

```

`validation_end_100m_gap_37min.py`:

```python
"""Node validation for maneuver spacing."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    gap = float(p["minimum_maneuver_separation_sec"])
    threshold = float(p["maneuver_threshold_mps"])
    burns = np.linalg.norm(ctx.a, axis=1)
    active = np.flatnonzero(burns > threshold)
    violations = [(int(i), int(j), float(ctx.tvec_sec[j] - ctx.tvec_sec[i]))
                  for n, i in enumerate(active) for j in active[n+1:]
                  if ctx.tvec_sec[j] - ctx.tvec_sec[i] < gap]
    min_sep = min((v[2] for v in violations), default=float("inf"))
    return [make_check("maneuver_spacing", not violations, value=min_sep, limit=gap, tol=0.0,
                       worst_index=(violations[0][1] if violations else None), units="s",
                       detail=(f"violating maneuver pairs: {violations}" if violations else
                               f"{len(active)} maneuver(s) above {threshold:g} m/s; all are separated by at least {gap:g} s"))]

```

## Run 5

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The final run is **FAIL**. The solver returned `unbounded` at iteration 0, so it produced no trajectory and no validation checks. Its run folder is [runs/cooldown_dock_18min-86b3185a/1](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-G04/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown_dock_18min/runs/cooldown_dock_18min-86b3185a/1>); the dashboard is [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-G04/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cooldown_dock_18min-runs-cooldown_dock_18b5f4-1/dashboard.html>).

Diagnosis found that the cooldown and late docking approach solve separately, but together return `unbounded`. The earlier run, before adding the late approach guard, solved optimally: cooldown passed with a minimum 1,115.79-second gap, and the scenario keep-out checks passed. However, `docks_at_end_not_early` failed because docking occurred by step 72. I stopped after the prescribed diagnosis rather than searching for another constraint schedule.

I assumed the thruster cooldown applies between consecutive nonzero impulsive burns. Since burns are only available at discrete nodes, I used a conservative schedule that permits firing at node times at least 1,080 seconds apart and forces intervening actions to zero. Docking uses the target state `[0, 0, 0, 0, 0, 0]`; the default initial state was retained. The added late approach guard requires T ≤ −0.01 m through node `n_time−3`; diagnosis indicates it conflicts with the cooldown schedule in the combined solve.
```

`constraint_candidate_template_cooldown_dock_18min.py`:

```python
"""Convex discrete firing schedule and late docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p["cooldown_sec"])
        standoff = float(p["late_approach_standoff_m"])
        allowed = set()
        last_time = -np.inf
        for i, t in enumerate(np.asarray(self.tvec_sec, dtype=float)):
            if t - last_time >= cooldown - 1e-9:
                allowed.add(i)
                last_time = t
        candidates = [{
            "type": "convex",
            "label": "thruster_cooldown",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }]
        # Hold T behind the target until the final approach nodes. Initial T is -100 m.
        approach_end = self.n_time - 3
        candidates.append({
            "type": "convex",
            "label": "late_docking_approach",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": approach_end, "end_inclusive": True},
            "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -standoff],
        })
        return candidates

```

`validation_cooldown_dock_18min.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    cooldown = float(ctx.params["cooldown_sec"])
    burn_eps = float(ctx.params["burn_zero_tol_mps"])
    fired = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_eps)
    gaps = np.diff(ctx.tvec_sec[fired])
    min_gap = float(gaps.min()) if len(gaps) else None
    passed = bool(np.all(gaps >= cooldown - 1e-6))
    return [make_check(
        "thruster_cooldown", passed=passed, value=min_gap, limit=cooldown,
        tol=1e-6, worst_index=int(fired[np.argmin(gaps) + 1]) if len(gaps) else None,
        units="s", detail=f"Firing nodes: {fired.tolist()}; each consecutive pair must be at least {cooldown:g} s apart.",
    )]

```

## Run 6

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I can’t produce the requested scenario in this run. The skill’s API supports non-convex constraints as per-node functions of the current state and action, but “range decreases from each node to the next” depends on two consecutive states. Its convex constraint form can’t express that comparison either, and substituting a fixed range schedule would change the requirement.

I read the required `SCENARIO_API.md` and templates, and did not create a scenario or run a solve. The skill says not to change a requested constraint’s meaning to force a solve. The repository’s documented scenario interface does not show a way to express this node-to-node condition faithfully.
```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T08 (delta-v budget): missed by 0.722 mm/s

Agent's final message:

```
Created and solved the new docking scenario. The solver returned **optimal** and validation **PASS**.

- Each orbit’s impulsive delta-v is constrained to \(\|a_t\|_2 \le 0.0008\) m/s. The largest burn was **0.000799956 m/s**.
- The chaser starts at the default state, 100 m behind the target, and ends at the target’s state. The default 5 m keep-out through 80% of the trajectory remains active.
- Checks: per-orbit delta-v **PASS**; scenario keep-out **PASS**; early docking **PASS**. The between-node keep-out check also passed and is informational.
- Assumption: “per orbit” means each discrete impulsive action node in the five-orbit horizon, since the scenario API defines actions at those nodes.

Scenario files: [scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock-0p8mms-per-orbit>)

Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock-0p8mms-per-orbit/runs/dock-0p8mms-per-orbit-116a91eb/1>)

Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock-0p8mms-per-orbit-runs-dock-0p8mms-per-orbit-116a91eb-1/dashboard.html>)
```

`constraint_candidate_template_dock-0p8mms-per-orbit.py`:

```python
"""Per-orbit impulsive delta-v cap for the docking scenario."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_dv = float(p["max_delta_v_per_orbit_mps"])
        return [{
            "type": "convex",
            "label": "per_orbit_delta_v_cap",
            "constraint": lambda t: [cp.norm(self.a[t], 2) <= max_dv],
        }]

```

`validation_dock-0p8mms-per-orbit.py`:

```python
"""Node-wise validation for the per-orbit impulsive delta-v cap."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    limit = float(ctx.params["max_delta_v_per_orbit_mps"])
    burn_norms = np.linalg.norm(ctx.a, axis=1)
    return [threshold_check(
        "per_orbit_delta_v_cap", burn_norms, limit, kind="max",
        tol=1e-7, units="m/s",
    )]

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I read the skill and identified the constraint math, assuming “above” means +R and the orbital plane is the RT plane. I wasn’t able to finish creating the scenario files or run and mark a final solve, so there is no completed scenario to report.
```

`validation_quarter_waypoint_plane_dv.py`:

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

    # Example: position magnitude stays under a limit inside an index window.
    # limit = float(p.get("max_range_m", 30.0))
    # window = np.arange(int(p.get("window_start_idx", 0)), int(p.get("window_end_idx", ctx.n_time - 1)) + 1)
    # checks.append(threshold_check("max_range", np.linalg.norm(ctx.pos, axis=1), limit,
    #                               kind="max", tol=1e-3, active=window, units="m"))

    return checks

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new docking scenario and its **final run passed**. The chaser docks with the target, and the largest individual maneuver in the second half is **0.000499481 m/s** (0.499481 mm/s), below the 0.5 mm/s cap.

The second half begins at 50% of the trajectory. The scenario uses the required default initial state and a zero terminal ROE state for docking.

All checks passed: `late_individual_burn_cap`, `scenario_keep_out_between_nodes` (informational), `scenario_keep_out`, and `docks_at_end_not_early`. The solver status was `optimal` after 5 iterations.

- Scenario files: [scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock_late_burn_cap_0p5mms>)
- Final run: [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/dock_late_burn_cap_0p5mms/runs/dock_late_burn_cap_0p5mms-3a7c61d7/1>)
- Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_late_burn_cap_0p5mms-runs-dock_late_burn_cap_0p5mms-3a7c61d7-1/dashboard.html>)
```

`constraint_candidate_template_dock_late_burn_cap_0p5mms.py`:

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
        limit = float(p["max_late_burn_mps"])
        start_sec = float(p["late_window_start_frac"]) * float(self.tvec_sec[-1])
        return [{
            "type": "convex",
            "label": "late_individual_burn_cap",
            "trigger_condition": {"type": "time_window_sec", "start_sec": start_sec,
                                  "end_sec": float(self.tvec_sec[-1]), "end_inclusive": True},
            "constraint": lambda t: [cp.norm(self.a[t], 2) <= limit],
        }]

```

`validation_dock_late_burn_cap_0p5mms.py`:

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

    limit = float(p["max_late_burn_mps"])
    start_sec = float(p["late_window_start_frac"]) * float(ctx.tvec_sec[-1])
    active = np.flatnonzero(ctx.tvec_sec >= start_sec - 1e-9)
    checks.append(threshold_check("late_individual_burn_cap", np.linalg.norm(ctx.a, axis=1), limit,
                                  kind="max", tol=1e-7, active=active, units="m/s"))

    return checks

```

## Run 10

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `mid_orbit_stationkeep_dock` scenario. The final run **passed** with solver status `optimal`.

I interpreted the 5 m box as a 5 m side length in each RTN axis, centered at `[0, -20, 0]` m. The box constraint is active from 40% to 60% of the five-orbit horizon, covering one orbit around its midpoint. I kept the default initial ROE and set the terminal ROE to zero to represent docking.

All reported checks passed:

- `midpoint_stationkeep_box`: **PASS** — maximum axis deviation 2.5000009 m; limit 2.5 m, tolerance 0.001 m.
- `scenario_keep_out_between_nodes`: **PASS** — informational.
- `scenario_keep_out`: **PASS** — minimum required range 5 m; reported 8.6946 m.
- `docks_at_end_not_early`: **PASS**.

The small box-boundary excess is within the stated tolerance. The final run is at `scenarios/mid_orbit_stationkeep_dock/runs/mid_orbit_stationkeep_dock-2cc1411b/1/`. The scenario dashboard is [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-C13/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/mid_orbit_stationkeep_dock/dashboard.html).
```

`constraint_candidate_template_mid_orbit_stationkeep_dock.py`:

```python
"""SCP constraints for midpoint station keeping followed by terminal docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        center = np.asarray(p["stationkeep_center_rtn_m"], dtype=float)
        half_side = float(p["stationkeep_box_side_m"]) / 2.0
        start = int(round(float(p["stationkeep_window_start_frac"]) * (self.n_time - 1)))
        end = int(round(float(p["stationkeep_window_end_frac"]) * (self.n_time - 1)))
        return [{
            "type": "convex",
            "label": "midpoint_stationkeep_box",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": lambda t: [
                (self.psi[t] @ self.s[t])[:3] >= center - half_side,
                (self.psi[t] @ self.s[t])[:3] <= center + half_side,
            ],
        }]

```

`validation_mid_orbit_stationkeep_dock.py`:

```python
"""Node validation for the RTN station-keeping box."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    center = np.asarray(p["stationkeep_center_rtn_m"], dtype=float)
    half_side = float(p["stationkeep_box_side_m"]) / 2.0
    start = int(round(float(p["stationkeep_window_start_frac"]) * (ctx.n_time - 1)))
    end = int(round(float(p["stationkeep_window_end_frac"]) * (ctx.n_time - 1)))
    active = np.arange(start, end + 1)
    deviations = np.abs(ctx.pos[active] - center)
    worst_flat = int(np.argmax(deviations))
    local_idx, axis = np.unravel_index(worst_flat, deviations.shape)
    worst = float(deviations[local_idx, axis])
    return [make_check(
        "midpoint_stationkeep_box",
        passed=worst <= half_side + 1e-3,
        value=worst,
        limit=half_side,
        tol=1e-3,
        worst_index=int(active[local_idx]),
        units="m",
        detail=f"maximum absolute RTN-axis deviation from box center; axis {('R', 'T', 'N')[axis]}, active nodes {start}..{end}",
    )]

```

## Run 11

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the **cross-track final approach** scenario and marked its passing run as final.

The chaser approaches along +N, within a 15° cone, starting at least 20 m above the orbital plane at the start of the final 20%. Its +N distance is constrained to decrease or stay constant and remain at least 2 cm through the last pre-dock approach node. I kept the default initial ROE and set terminal ROE to zero to represent docking.

**Final run:** [run folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/cross_track_final_approach/runs/cross_track_final_approach-34528e35/t-4bb262>)  
**Dashboard:** [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-6-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cross_track_final_approach-runs-cross_track_final_approach-34528e35-t-4bb262/dashboard.html>)

The solver status was **optimal** (3 iterations), and validation **passed**. All checks printed by the runner:

- `approach_cone_excess`: passed; worst −0.0000619 m (limit 0 m, tolerance 0.001 m)
- `approach_start_cross_track`: passed; 20 m (minimum 20 m, tolerance 0.01 m)
- `pre_dock_cross_track_clearance`: passed; worst 0.0200009 m (minimum 0.02 m, tolerance 0.001 m)
- `gradual_cross_track_closure`: passed; worst −2.37×10⁻⁷ m/step (maximum 0, tolerance 0.001 m)
- `scenario_keep_out_between_nodes`: passed, informational
- `scenario_keep_out`: passed; minimum 7.24075 m (required 5 m)
- `docks_at_end_not_early`: passed; zero early-docked nodes
```

`constraint_candidate_template_cross_track_final_approach.py`:

```python
"""Cross-track final approach constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.ceil(float(p["approach_start_frac"]) * (self.n_time - 1)))
        end = self.n_time - 3  # leave the final two nodes for the docking terminal maneuver
        angle = np.deg2rad(float(p["approach_half_angle_deg"]))
        standoff = float(p["approach_start_standoff_m"])
        min_clearance = float(p["pre_dock_clearance_m"])

        def approach(t):
            if t < start or t > end:
                return []
            rtn = self.psi[t] @ self.s[t]
            constraints = [cp.norm(rtn[[0, 1]]) <= np.tan(angle) * rtn[2]]
            if t == start:
                constraints.append(rtn[2] >= standoff)
            else:
                previous_n = (self.psi[t - 1] @ self.s[t - 1])[2]
                constraints.extend([rtn[2] <= previous_n, rtn[2] >= min_clearance])
            return constraints

        return [{
            "type": "convex",
            "label": "cross_track_approach_and_gradual_closure",
            "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
            "constraint": approach,
        }]

```

`validation_cross_track_final_approach.py`:

```python
"""Node checks for the cross-track approach geometry and closure."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p["approach_start_frac"]) * (ctx.n_time - 1)))
    end = ctx.n_time - 3
    active = np.arange(start, end + 1)
    angle = np.deg2rad(float(p["approach_half_angle_deg"]))
    off_axis = np.linalg.norm(ctx.pos[active, :2], axis=1)
    cone_excess = off_axis - np.tan(angle) * ctx.pos[active, 2]
    checks = [threshold_check("approach_cone_excess", cone_excess, 0.0, kind="max", tol=1e-3,
                              active=np.arange(len(active)), units="m")]
    checks.append(threshold_check("approach_start_cross_track", ctx.pos[:, 2],
                                  float(p["approach_start_standoff_m"]), kind="min", tol=1e-2,
                                  active=[start], units="m"))
    checks.append(threshold_check("pre_dock_cross_track_clearance", ctx.pos[:, 2],
                                  float(p["pre_dock_clearance_m"]), kind="min", tol=1e-3,
                                  active=active[1:], units="m"))
    closure = ctx.pos[active[1:], 2] - ctx.pos[active[:-1], 2]
    checks.append(threshold_check("gradual_cross_track_closure", closure, 0.0, kind="max", tol=1e-3,
                                  active=np.arange(len(closure)), units="m per step"))
    return checks

```

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded
