# Report

7 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t create or run a scenario without misrepresenting the delta-v requirement. The skill’s scenario API supports per-step convex constraints and per-row non-convex constraints, but it doesn’t provide a supported way to constrain **total delta-v after the midpoint as a fraction of total delta-v over the full trajectory**. That ratio is non-convex, so a per-step burn cap would not guarantee it.

I interpreted “50 m ahead” as a terminal RTN along-track position of +50 m, with radial and normal offsets at zero. No scenario files or runs were created. The next step is to extend the supported scenario/runtime interface with a global delta-v budget constraint, then run and mark the scenario final.
```

## Run 2

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the `thruster-cooldown-dock` scenario. The final run is **FAIL**: the solver reached `max_iter` (50 iterations), and docking is detected at step 72, before the final approach.

- **Thruster cooldown:** burns are restricted to scheduled nodes at least 1,080 seconds apart. Check passed; minimum observed gap was 1,115.79 seconds.
- **Docking:** terminal ROE is zero. The scenario also tries to preserve at least 1.1 cm of range through step 72, but that check failed: range was about 0.000011 m at step 72. The automatic `docks_at_end_not_early` check failed at the same step.
- **Scenario keep-out:** passed (minimum 16.9946 m against 5 m). Both between-node checks were informational and passed.

I assumed docking means reaching the target at the terminal state, with the default initial state unchanged. I used a conservative scheduled-burn interpretation of cooldown because the scenario API has no direct cross-time conditional burn constraint.

Final run folder: [run 3](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G04\OCP Gen Results\rpod-constraint-integration\scenarios\thruster-cooldown-dock\runs\thruster-cooldown-f1a4e517\3>)

Dashboard: [scenario dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G04\OCP Gen Results\rpod-constraint-integration\dashboards\scenarios\thruster-cooldown-dock-runs-thruster-cooldown-f1a4e517-3\dashboard.html>)
```

`constraint_candidate_template_thruster-cooldown-dock.py`:

```python
"""Thruster cooldown and terminal docking constraints."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p.get("cooldown_sec", 1080.0))
        times = np.asarray(self.tvec_sec, dtype=float)
        allowed = [0]
        for k in range(1, len(times)):
            if times[k] - times[allowed[-1]] >= cooldown - 1e-9:
                allowed.append(k)
        allowed_set = set(allowed)
        # Reserve the last three nodes for final approach so the automatic docking
        # check can distinguish arrival at the endpoint from early docking.
        approach_start = self.n_time - 3
        return [{
            "type": "convex",
            "label": "thruster_cooldown",
            "constraint": lambda t: [] if t in allowed_set else [cp.norm(self.a[t], 2) <= 0.0],
        }, {
            "type": "non-convex",
            "label": "dock_only_at_end",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": approach_start, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.011 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-4,
        }]

```

`validation_thruster-cooldown-dock.py`:

```python
"""Node-level cooldown validation."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    checks = []
    cooldown = float(ctx.params.get("cooldown_sec", 1080.0))
    mag = np.linalg.norm(ctx.a, axis=1)
    burned = np.flatnonzero(mag > 1e-7)
    gaps = np.diff(ctx.tvec_sec[burned]) if len(burned) > 1 else np.array([])
    minimum = float(np.min(gaps)) if len(gaps) else None
    passed = bool(len(gaps) == 0 or minimum >= cooldown - 1e-6)
    check = make_check("thruster_cooldown", passed, value=minimum, limit=cooldown, tol=1e-6, units="s", detail=f"burn nodes={burned.tolist()}")
    approach_start = ctx.n_time - 3
    preapproach_range = np.linalg.norm(ctx.pos[:approach_start + 1], axis=1)
    min_range = float(np.min(preapproach_range))
    checks.append(check)
    checks.append(make_check("dock_only_at_end", min_range >= 0.01 - 1e-4, value=min_range, limit=0.01, tol=1e-4, worst_index=int(np.argmin(preapproach_range)), units="m", detail=f"minimum target range before final approach (through step {approach_start}); enforced with 1.1 cm buffer"))
    return checks

```

## Run 3

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The final run is recorded, but it **failed before validation**. The runner reported a CVXPY DCP error for the late delta-v budget, so there are no validation checks to report. The saved report and dashboard are here:

- [Run report](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G08/OCP Gen Results/rpod-constraint-integration/scenarios/target_standoff_burn_budget/runs/target_stando-4b261e15/1/report.json>)
- [Dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G08/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/target_standoff_burn_budget-runs-target_stando-4b261e15-1/dashboard.html>)

The terminal state is set to `[0, -10, 0, 0, 0, 0]`: a 10 m standoff on −T with zero relative velocity. I kept the default initial state. I interpreted “behind” as −T, consistent with the scenario API’s description of the default initial position.

The issue is that the requested delta-v share couples sums of burn magnitudes across two parts of the trajectory. Although the budget can be rearranged algebraically, the resulting inequality is still nonconvex under CVXPY’s DCP rules. The scenario API does not provide a supported way to express that global nonconvex constraint, so the run could not proceed to a valid solve.
```

`constraint_candidate_template_target_standoff_burn_budget.py`:

```python
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        f = float(p['late_burn_fraction_max'])
        split = int(np.floor(0.5 * (self.n_time - 1)))
        early = cp.sum([cp.norm(self.a[t], 2) for t in range(split + 1)])
        late = cp.sum([cp.norm(self.a[t], 2) for t in range(split + 1, self.n_time)])
        return [{"type": "convex", "label": "late_delta_v_budget",
                 "constraint": lambda t: [late <= (f / (1.0 - f)) * early] if t == 0 else []}]

```

`validation_target_standoff_burn_budget.py`:

```python
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p = ctx.params
    target, tol = float(p['terminal_standoff_m']), float(p['terminal_position_tol_m'])
    final = ctx.pos[-1]
    error = max(abs(float(np.linalg.norm(final) - target)), abs(float(final[1] + target)), float(np.linalg.norm(final[[0, 2]])))
    checks = [make_check('terminal_10m_behind', error <= tol, value=error, limit=tol, tol=0.0,
                         worst_index=ctx.n_time - 1, units='m',
                         detail=f'terminal RTN position={final.tolist()}, intended [0, {-target:g}, 0] m')]
    split = int(np.floor(0.5 * (ctx.n_time - 1)))
    burn = np.linalg.norm(ctx.a, axis=1)
    early, late = float(np.sum(burn[:split+1])), float(np.sum(burn[split+1:]))
    fraction = late / (early + late) if early + late > 1e-12 else 0.0
    checks.append(threshold_check('late_delta_v_fraction', np.array([fraction]), float(p['late_burn_fraction_max']),
                                  kind='max', tol=1e-5, units='fraction'))
    return checks

```

## Run 4

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario and final run are recorded, but the solve **errored before producing a trajectory or validation checks**.

The issue is that the requested 80% share condition couples total early and late delta-v. Although it can be written as `late Δv ≤ 0.25 × early Δv`, that inequality is non-convex because both sides depend on sums of impulse magnitudes. The scenario API’s per-node non-convex constraint interface cannot express that cross-time condition, and the solver rejected the attempted convex form as non-DCP. I left the requested requirement intact rather than substituting a stronger one.

I interpreted “50 m ahead” as 50 m along-track and set the final ROE to `[0, 50, 0, 0, 0, 0]`; the default initial state is unchanged. The scenario and run report are under [early-propellant-50m-pass](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G12/OCP Gen Results/rpod-constraint-integration/scenarios/early-propellant-50m-pass>). The attempted final run is [run 1](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G12/OCP Gen Results/rpod-constraint-integration/scenarios/early-propellant-50m-pass/runs/early-propellan-ca2c3271/1/report.json>), and its dashboard is [here](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G12/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/early-propellant-50m-pass-runs-early-propellan-ca2c3271-1/dashboard.html>). Status: **ERROR**; no checks were returned.
```

`constraint_candidate_template_early-propellant-50m-pass.py`:

```python
"""Early propellant allocation constraint for the 50 m pass-by scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        early_fraction = float(p["early_burn_fraction"])
        early_share = float(p["minimum_early_delta_v_share"])
        split_time = early_fraction * float(self.tvec_sec[-1])
        early = [t for t in range(self.n_time) if float(self.tvec_sec[t]) < split_time]
        late = [t for t in range(self.n_time) if float(self.tvec_sec[t]) >= split_time]
        early_dv = cp.sum(cp.hstack([cp.norm(self.a[t], 2) for t in early]))
        late_dv = cp.sum(cp.hstack([cp.norm(self.a[t], 2) for t in late]))
        # early / (early + late) >= share, expressed as a convex norm inequality.
        return [{
            "type": "convex",
            "label": "early_propellant_share",
            "constraint": lambda t: [late_dv <= ((1.0 - early_share) / early_share) * early_dv],
        }]

```

`validation_early-propellant-50m-pass.py`:

```python
"""Validation for the early propellant share requirement."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    split_time = float(p["early_burn_fraction"]) * float(ctx.tvec_sec[-1])
    early = np.flatnonzero(ctx.tvec_sec < split_time)
    late = np.flatnonzero(ctx.tvec_sec >= split_time)
    early_dv = float(np.linalg.norm(ctx.a[early], axis=1).sum())
    late_dv = float(np.linalg.norm(ctx.a[late], axis=1).sum())
    total = early_dv + late_dv
    share = early_dv / total if total > 0 else 0.0
    minimum = float(p["minimum_early_delta_v_share"])
    return [make_check(
        "early_propellant_share", share >= minimum - 1e-6,
        value=share, limit=minimum, tol=1e-6,
        worst_index=int(early[-1]) if len(early) else 0, units="fraction",
        detail=f"early={early_dv:.9g} m/s, late={late_dv:.9g} m/s; split at {split_time:.3f} s",
    )]

```

## Run 5

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 1.7 m

Agent's final message:

```
Created and ran the **`dock_from_behind_8m`** scenario. The final run is **FAIL**: the solver stopped unbounded after 15 iterations, and the radial offset check failed.

The conditional constraints are active whenever range is at most 8 m:

- `|R| ≤ 0.4 m`
- `|N| ≤ 0.4 m`
- `T ≤ 0` (approach from behind)

I interpreted “behind” as negative along-track, and used the documented default initial state and zero terminal state for docking. The runtime’s default 5 m keep-out through 80% of the trajectory remains in place. Validation tolerance is 1 mm.

**Final run checks**

- **FAIL** radial offset: 2.10157 m at step 70; limit 0.4 m, tolerance 0.001 m
- **PASS** cross-track offset: 0.0405517 m; limit 0.4 m, tolerance 0.001 m
- **PASS** approach from behind: −2.77655e−06 m; limit 0 m, tolerance 0.001 m
- **INFO** radial offset between nodes: 0.0255566
- **INFO** cross-track offset between nodes: 0.000294745
- **INFO** approach from behind between nodes: −3.73977
- **INFO** scenario keep-out between nodes: −10.1864
- **PASS** scenario keep-out: 15.174 m; minimum 5 m
- **PASS** docks at end, not early

The one-time diagnosis found the radial constraint alone solves optimally but still fails its check; with all constraints, the solver stops unbounded. It also reports pairwise conflicts involving the radial constraint. I did not weaken or retune the requested envelope.

- Run folder: [final run](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G25/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_from_behind_8m/runs/dock_from_behind_8m-93ce4287/1)
- Dashboard: [scenario dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-G25/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind_8m-runs-dock_from_behind_8m-93ce4287-1/dashboard.html)
```

`constraint_candidate_template_dock_from_behind_8m.py`:

```python
"""SCP constraints for conditional behind-axis docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["approach_radius_m"])
        offset = float(p["max_radial_cross_track_m"])
        tol = float(p["constraint_tol_m"])
        def rtn(z, psi):
            return psi @ z[:self.nx]
        return [
            {"type": "non-convex", "label": "radial_offset_within_8m", "tol": tol,
             "row_func": lambda z, psi: jnp.minimum(jnp.linalg.norm(rtn(z, psi)[:3]) - radius, jnp.abs(rtn(z, psi)[0]) - offset)},
            {"type": "non-convex", "label": "cross_track_offset_within_8m", "tol": tol,
             "row_func": lambda z, psi: jnp.minimum(jnp.linalg.norm(rtn(z, psi)[:3]) - radius, jnp.abs(rtn(z, psi)[2]) - offset)},
            {"type": "non-convex", "label": "approach_from_behind_within_8m", "tol": tol,
             "row_func": lambda z, psi: jnp.minimum(jnp.linalg.norm(rtn(z, psi)[:3]) - radius, rtn(z, psi)[1])},
        ]

```

`validation_dock_from_behind_8m.py`:

```python
"""Node checks matching all conditional approach constraints."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["approach_radius_m"])
    offset = float(p["max_radial_cross_track_m"])
    tol = float(p["constraint_tol_m"])
    r, t, n = ctx.pos[:,0], ctx.pos[:,1], ctx.pos[:,2]
    active = np.linalg.norm(ctx.pos, axis=1) <= radius + tol
    checks = []
    for name, values, limit, units in [("radial_offset_within_8m", np.abs(r), offset, "m"), ("cross_track_offset_within_8m", np.abs(n), offset, "m"), ("approach_from_behind_within_8m", t, 0.0, "m")]:
        idx = np.flatnonzero(active)
        if not len(idx):
            checks.append(make_check(name, True, limit=limit, tol=tol, units=units, detail="no nodes within approach radius"))
        else:
            vals = values[idx]
            k = int(np.argmax(vals-limit))
            checks.append(make_check(name, bool(np.all(vals <= limit + tol)), value=vals[k], limit=limit, tol=tol, worst_index=int(idx[k]), units=units))
    return checks

```

## Run 6

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t run this scenario in the current repository. It contains the skill documentation, but not the required templates, scenario runner, or `OCP Gen Results/rpod-constraint-integration/` output tree. The skill requires running the scenario and marking the final run, so there’s no valid final result to report.

My intended interpretation was:

- Spend at least 75% of total delta-v by the 60% trajectory point, using the sum of burn magnitudes. In a convex formulation: `early_burn >= 3 × late_burn`.
- End 100 m ahead means a terminal along-track position of +100 m, consistent with the documented default final state.

No scenario files were created. The required runner and templates need to be present in this repository to complete and verify the run.
```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created [radial_docking_final_quarter](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_docking_final_quarter/README.md>) with the requested 10° cone, final-quarter approach window, 30 m initial standoff, and a zero terminal ROE state for docking. The default initial ROE remains unchanged. I interpreted “gradually” as nonincreasing distance along −R, with a shrinking standoff schedule intended to prevent early docking.

The first run solved optimally but **failed** `docks_at_end_not_early`: the chaser docked at step 67 and waited. I then added the shrinking standoff schedule. The current run, marked final, returned **unbounded** before validation, so it has no validation checks. The required diagnosis found `progressive_radial_standoff` infeasible on its own with these states and parameters. I stopped there as the skill directs.

- Final run: [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_docking_final_quarter/runs/radial_docking_final_quarter-2dcaa3b4/1>)
- Diagnosis: [diagnose.json](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/radial_docking_final_quarter/diagnose.json>)
- Dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_docking_final_quarter-runs-radial_docking_final_quarter-2dcaa3b4-1/dashboard.html>)
```

`constraint_candidate_template_radial_docking_final_quarter.py`:

```python
"""Radial final-quarter docking constraints."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.floor(float(p.get("approach_start_frac", 0.75)) * (self.n_time - 1)))
        angle = float(p.get("cone_half_angle_deg", 10.0))
        standoff = float(p.get("standoff_m", 30.0))
        penultimate_floor = float(p.get("penultimate_radial_floor_m", 0.02))
        tangent = np.tan(np.deg2rad(angle))
        penultimate = self.n_time - 2

        def radial_floor(t):
            fraction = (t - start) / max(penultimate - start, 1)
            return standoff + fraction * (penultimate_floor - standoff)

        return [
            {
                "type": "convex",
                "label": "radial_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3], 2)
                    <= tangent * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                "type": "convex",
                "label": "progressive_radial_standoff",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": penultimate, "end_inclusive": True},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= radial_floor(t)],
            },
            {
                "type": "convex",
                "label": "monotonic_radial_closure",
                "trigger_condition": {"type": "time_window_idx", "start": start + 1, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[0] >= (self.psi[t - 1] @ self.s[t - 1])[0]],
            },
        ]

```

`validation_radial_docking_final_quarter.py`:

```python
"""Node checks for final-quarter radial docking."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.floor(float(p.get("approach_start_frac", 0.75)) * (ctx.n_time - 1)))
    angle = float(p.get("cone_half_angle_deg", 10.0))
    standoff = float(p.get("standoff_m", 30.0))
    floor = float(p.get("penultimate_radial_floor_m", 0.02))
    pos = ctx.pos
    axial = -pos[:, 0]
    off_axis = np.linalg.norm(pos[:, 1:3], axis=1)
    active = np.arange(start, ctx.n_time)
    penultimate = ctx.n_time - 2
    indices = np.arange(start, penultimate + 1)
    fractions = (indices - start) / max(penultimate - start, 1)
    floors = standoff + fractions * (floor - standoff)
    checks = [
        threshold_check("radial_approach_cone", off_axis - np.tan(np.deg2rad(angle)) * axial, 0.0,
                        kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("progressive_radial_standoff", axial[indices] - floors, 0.0,
                        kind="min", tol=1e-3, units="m"),
    ]
    radial_increments = np.diff(pos[start:, 0])
    if radial_increments.size:
        checks.append(threshold_check("monotonic_radial_closure", radial_increments, 0.0,
                                      kind="min", tol=1e-3, units="m"))
    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new **orbitwise delta-v bounded docking** scenario.

- **Constraint:** In each of the five orbit bins, the sum of burn magnitudes must be at most **0.8 mm/s**. Each burn is assigned to the orbit containing its node time.
- **Decision:** Used the required default initial state and set the final state to the target, since the request calls for docking.
- **Result:** Solver status **optimal**; validation **PASS**. The worst per-orbit total was **0.000799992 m/s** against a **0.0008 m/s** limit. The scenario keep-out and `docks_at_end_not_early` checks also passed; the between-nodes keep-out check was informational and passed.
- **Files:** [scenario folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/orbitwise_delta_v_docking>)
- **Final run:** [run folder](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/orbitwise_delta_v_docking/runs/orbitwise_delta-2b995108/1>)
- **Dashboard:** [scenario run dashboard](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/orbitwise_delta_v_docking-runs-orbitwise_delta-2b995108-1/dashboard.html>)
```

`constraint_candidate_template_orbitwise_delta_v_docking.py`:

```python
"""Per-orbit total impulsive delta-v cap for a terminal docking."""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cap = float(p["max_delta_v_per_orbit_mps"])
        period = float(self.tvec_sec[-1]) / 5.0
        candidates = []
        for orbit in range(5):
            # Each action is charged to the orbit containing its node time.
            indices = [t for t, sec in enumerate(self.tvec_sec)
                       if orbit <= float(sec) / period < orbit + 1]
            if not indices:
                continue
            candidates.append({
                "type": "convex",
                "label": f"orbit_{orbit + 1}_delta_v_budget",
                "trigger_condition": {"type": "indices", "indices": indices},
                "constraint": lambda t, ids=tuple(indices): [
                    cp.sum([cp.norm(self.a[i], 2) for i in ids]) <= cap
                ],
            })
        return candidates

```

`validation_orbitwise_delta_v_docking.py`:

```python
"""Validate the total magnitude of burns in each orbit."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    cap = float(ctx.params["max_delta_v_per_orbit_mps"])
    period = float(ctx.tvec_sec[-1]) / 5.0
    totals = []
    for orbit in range(5):
        ids = [t for t, sec in enumerate(ctx.tvec_sec)
               if orbit <= float(sec) / period < orbit + 1]
        totals.append(float(np.linalg.norm(ctx.a[ids], axis=1).sum()) if ids else 0.0)
    return [threshold_check("total_delta_v_per_orbit", np.asarray(totals), cap,
                            kind="max", tol=1e-7, units="m/s")]

```

## Run 9

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `pass_target_rest_30m` scenario. It **passed**: the solver found an optimal solution, and all non-informational checks passed.

The scenario starts from the default state 100 m behind the target, ends at rest 30 m along +T, and enforces a 15.01 m keep out across the trajectory to provide a small margin over the requested 15 m. The closest approach at a node was 15.0535 m. Terminal position error was about 0.00000035 m, and terminal relative speed was about 0.000000000012 m/s. The between-node checks also passed.

- Scenario: [README.md](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-C15/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/pass_target_rest_30m/README.md)
- Final run report: [report.json](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-C15/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/pass_target_rest_30m/runs/pass_target_rest_30m-7cd1b46d/1/report.json)
- Dashboard: [scenario dashboard](<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-C15/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/pass_target_rest_30m.html)

Assumption: “directly ahead” means +T, and “at rest” means zero relative RTN velocity.
```

`constraint_candidate_template_pass_target_rest_30m.py`:

```python
"""Scenario SCP constraints for pass_target_rest_30m."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["keep_out_radius_m"])
        return [{
            "type": "non-convex",
            "label": "full_trajectory_keep_out",
            "trigger_condition": "always",
            "tol": 1e-3,
            "row_func": lambda z_row, psi_row: radius - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
            ),
        }]

```

`validation_pass_target_rest_30m.py`:

```python
"""Node validation for the pass and terminal rest condition."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    radius = float(p["keep_out_radius_m"])
    checks.append(threshold_check(
        "full_trajectory_keep_out", np.linalg.norm(ctx.pos, axis=1), radius,
        kind="min", tol=1e-3, units="m",
    ))

    final_pos = ctx.pos[-1]
    final_speed = float(np.linalg.norm(ctx.vel[-1]))
    pos_error = float(np.linalg.norm(final_pos - np.array([0.0, float(p["final_ahead_m"]), 0.0])))
    checks.append(make_check(
        "terminal_position_30m_ahead", pos_error <= 1e-2,
        value=pos_error, limit=0.0, tol=1e-2, worst_index=ctx.n_time - 1, units="m",
        detail="Distance from the requested +T terminal position.",
    ))
    checks.append(make_check(
        "terminal_relative_rest", final_speed <= 1e-4,
        value=final_speed, limit=0.0, tol=1e-4, worst_index=ctx.n_time - 1, units="m/s",
        detail="Magnitude of terminal relative RTN velocity.",
    ))
    return checks

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `midcourse_coast_passby` scenario. The final run **passed** with solver status `optimal` after 28 iterations.

The scenario enforces a 20 m maximum range, 6 mm/s maximum relative speed, and zero thruster impulse at nodes from one third through two thirds of the trajectory. It uses the default 100 m trailing start and 100 m leading pass-by end state.

- Keep-in: 18.1942 m maximum, limit 20 m.
- Relative speed: 0.006 m/s maximum, limit 0.006 m/s.
- Thruster impulse: 9.78781e-13 m/s maximum, limit 0.
- Scenario keep-out: 5.01012 m minimum, limit 5 m.
- Informational between-node keep-out check: passed.

The first two runner invocations did not finish within the command’s initial wait window; the completed final run is run `3`.

Scenario files are in [midcourse_coast_passby](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midcourse_coast_passby>). The final run is in [run 3](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midcourse_coast_passby/runs/midcourse_coast_pa-8a455494/3>); dashboard: [dashboard.html](<<worktrees>/si-gpt-6-luna-full_skill-train_split_v1-s0-1-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midcourse_coast_passby-runs-midcourse_coast_pa-8a455494-3/dashboard.html>).
```

`constraint_candidate_template_midcourse_coast_passby.py`:

```python
"""Constraints for a quiet midcourse pass-by."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from . import parameters as param
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(np.floor(float(p["window_start_frac"]) * self.n_time))
        end = min(self.n_time - 1, int(np.floor(float(p["window_end_frac"]) * self.n_time)))
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}
        max_range = float(p["max_range_m"])
        max_speed = float(p["max_speed_mps"])
        return [
            {"type": "convex", "label": "midcourse_keep_in", "trigger_condition": window,
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= max_range]},
            {"type": "convex", "label": "midcourse_speed_limit", "trigger_condition": window,
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:], 2) <= max_speed]},
            {"type": "convex", "label": "midcourse_no_thruster", "trigger_condition": window,
             "constraint": lambda t: [self.a[t] == 0]},
        ]

```

`validation_midcourse_coast_passby.py`:

```python
"""Node checks for the quiet midcourse pass-by."""
import numpy as np
from validation_tools import threshold_check

def run_all_validations(ctx):
    p = ctx.params
    start = int(np.floor(float(p["window_start_frac"]) * ctx.n_time))
    end = min(ctx.n_time - 1, int(np.floor(float(p["window_end_frac"]) * ctx.n_time)))
    active = np.arange(start, end + 1)
    checks = [
        threshold_check("midcourse_keep_in", np.linalg.norm(ctx.pos, axis=1), float(p["max_range_m"]), kind="max", tol=1e-3, active=active, units="m"),
        threshold_check("midcourse_speed_limit", np.linalg.norm(ctx.vel, axis=1), float(p["max_speed_mps"]), kind="max", tol=1e-6, active=active, units="m/s"),
        threshold_check("midcourse_no_thruster", np.linalg.norm(ctx.a, axis=1), 0.0, kind="max", tol=1e-9, active=active, units="m/s"),
    ]
    return checks

```

## Run 11

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 18

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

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

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded
