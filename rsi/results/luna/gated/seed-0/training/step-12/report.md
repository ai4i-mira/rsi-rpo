# Report

6 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 9 nodes

Agent's final message:

```
Created [the docking scenario](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G03/OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_62min_burn_gap/README.md>) with terminal ROE `[0, 0, 0, 0, 0, 0]` and the default initial ROE `[0, -100, 0, 0, 0, 0]`.

Burn timing is implemented as a discrete schedule that permits burns only at solver nodes spaced at least 3,720 seconds apart. I also added a 2 cm pre-terminal docking margin to prevent the chaser from reaching the target early and waiting.

The final run is **FAIL** (`max_iter`, 50 iterations). Its checks were:

- Burn separation: **FAIL**, minimum 371.928 s (limit 3,720 s).
- No early docking: **PASS**, minimum range 0.0272 m (limit 0.02 m).
- Scenario keep-out: **FAIL**, minimum range 4.72479 m (limit 5 m).
- Docked at end, not early: **PASS**, 0 early-docked nodes.
- Keep-out between nodes: informational check only; worst value 0.273158.

The diagnostic found that the combined constraints still fail the burn-separation and scenario keep-out checks. I marked run `dock_min_62min_burn_gap__params-96c5bc6666/2` final. Its dashboard is [here](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G03/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_min_62min_burn_gap-runs-dock_min_62min_burn_gap__params-96c5bc6666-2/dashboard.html>).
```

`constraint_candidate_template_dock_min_62min_burn_gap.py`:

```python
"""Burn-spacing and terminal docking constraints for this scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap = float(p["min_burn_gap_sec"])
        eligible = []
        last_time = -float("inf")
        for i, time_sec in enumerate(self.tvec_sec):
            if float(time_sec) - last_time >= min_gap:
                eligible.append(i)
                last_time = float(time_sec)

        def enforce_schedule(t):
            return [] if t in eligible else [self.a[t] == 0]

        candidates = [{
            "type": "convex",
            "label": "burns_at_least_62min_apart",
            "trigger_condition": "always",
            "constraint": enforce_schedule,
        }]
        # Keep a 2 cm margin until the last approach nodes to avoid reaching and
        # waiting at the target; this exceeds the runner's 1 cm early-docking test.
        candidates.append({
            "type": "non-convex",
            "label": "no_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 4, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.02 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "coast": False,
            "tol": 1e-3,
        })
        return candidates

```

`validation_dock_min_62min_burn_gap.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p.get("burn_detection_threshold_mps", 1e-7))
    min_gap = float(p["min_burn_gap_sec"])
    burn_mag = np.linalg.norm(ctx.a, axis=1)
    burn_times = ctx.tvec_sec[burn_mag > threshold]
    if burn_times.size < 2:
        gap = float("inf")
        passed = True
        detail = f"{burn_times.size} burn(s) above {threshold:g} m/s; no pair violates spacing"
        idx = None
    else:
        gaps = np.diff(burn_times)
        j = int(np.argmin(gaps))
        gap = float(gaps[j])
        passed = gap >= min_gap - 1e-6
        detail = f"minimum separation among burns > {threshold:g} m/s"
        idx = j + 1
    checks = [make_check("burn_separation_min_62min", passed, value=gap, limit=min_gap,
                         tol=1e-6, worst_index=idx, units="s", detail=detail)]

    no_early_radius = float(p.get("no_early_docking_radius_m", 0.02))
    active = np.arange(max(0, ctx.n_time - 3))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    worst_i = int(active[np.argmin(ranges[active])]) if active.size else None
    worst_range = float(ranges[worst_i]) if worst_i is not None else float("inf")
    checks.append(make_check("no_early_docking", worst_range >= no_early_radius - 1e-3,
                              value=worst_range, limit=no_early_radius, tol=1e-3,
                              worst_index=worst_i, units="m",
                              detail="minimum target range through node n_time-4"))
    return checks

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
Created and ran `dock_18min_cooldown`. The scenario keeps the required initial state, targets zero ROE for docking, and schedules burns at nodes at least 1,080 seconds apart. That schedule is a conservative approximation of the thruster cooldown.

The final run is **FAIL**. Burn spacing passed (minimum 1,115.79 s), terminal position passed (about 1.6 μm from the target), and the scenario keep-out passed. The no-early-docking check failed: the chaser was already at the target at node 72, even with a 2 cm keep-out through `n_time - 3`. The solver reached `max_iter` after 50 iterations.

The diagnostic found that the cooldown schedule conflicts with the other constraints: removing it allowed the rest to solve and pass. I stopped further tuning as directed by the skill.

- Scenario: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G04/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_18min_cooldown/README.md)
- Final run: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G04/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_18min_cooldown/runs/dock_18min_cooldown__cooldown_sec-1080__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0/2/report.json)
- Dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G04/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_18min_cooldown-runs-dock_18min_cooldown__cooldown_sec-1080__default_fi-0996c248c7/dashboard.html)

Assumption: because the request gave no start state, I used the skill’s required default initial state.
```

`constraint_candidate_template_dock_18min_cooldown.py`:

```python
"""Burn scheduling and terminal docking constraints."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_sec = float(p["cooldown_sec"])
        # Greedy slots ensure that every pair of permitted burn nodes is separated
        # by at least the physical cooldown. The first slot is the earliest node.
        slots = []
        for t, time_sec in enumerate(self.tvec_sec):
            if not slots or time_sec - self.tvec_sec[slots[-1]] >= cooldown_sec:
                slots.append(t)
        slot_set = set(slots)
        return [{
            "type": "convex",
            "label": "cooldown_burn_slots",
            "constraint": lambda t: [] if t in slot_set else [self.a[t] == 0],
        }, {
            "type": "non-convex",
            "label": "no_early_docking",
            "trigger_condition": {"type": "time_window_idx", "start": 0,
                                  "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: 0.02 - jnp.sqrt(
                jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-4,
        }]

```

`validation_dock_18min_cooldown.py`:

```python
"""Validation for the 18-minute burn cooldown schedule."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    cooldown = float(ctx.params["cooldown_sec"])
    burn_norm = np.linalg.norm(ctx.a, axis=1)
    burned = np.flatnonzero(burn_norm > 1e-8)
    gaps = np.diff(ctx.tvec_sec[burned]) if burned.size > 1 else np.array([])
    min_gap = float(np.min(gaps)) if gaps.size else cooldown
    gap_pass = bool(np.all(gaps >= cooldown - 1e-6))
    preterminal_range = np.linalg.norm(ctx.pos[:ctx.n_time - 2], axis=1)
    preterminal_min = float(np.min(preterminal_range))
    return [
        make_check("burns_respect_cooldown", gap_pass, value=min_gap,
                   limit=cooldown, tol=1e-6, units="s",
                   detail=f"burn node indices: {burned.tolist()}"),
        make_check("terminal_docking", bool(np.linalg.norm(ctx.pos[-1]) <= 0.01),
                   value=float(np.linalg.norm(ctx.pos[-1])), limit=0.01,
                   tol=1e-6, units="m"),
        make_check("no_early_docking", bool(preterminal_min >= 0.02 - 1e-4),
                   value=preterminal_min, limit=0.02, tol=1e-4, units="m"),
    ]

```

## Run 3

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created and ran the new `dock-early-dv70` scenario. The final run is **FAIL**; it is recorded at `runs/dock-early-dv70__params-3063260461/2`.

- **Delta-v rule:** spend at least 70% by the physical midpoint; a burn at the midpoint counts as early. The SCP uses the documented conservative convex approximation, with fixed +T RTN reference directions. Validation checks the original share using actual burn magnitudes.
- **Docking:** terminal state set to `[0, 0, 0, 0, 0, 0]`. I kept the default initial state and scenario-wide 5 m keep-out through 80% of the trajectory.
- **Checks:** `early_delta_v_share` PASS (1.0, limit 0.7); `scenario_keep_out` FAIL (0.000153642 m, minimum 5 m); `docks_at_end_not_early` FAIL (docked from step 37); `scenario_keep_out_between_nodes` INFO (worst value 5.00983, informational).
- **Diagnosis:** the share constraint alone also produces the keep-out failure; without scenario constraints, the early-share check fails. The solver reports `stopped_unbounded` at 17 iterations. I left the requested constraints unchanged.

Dashboard: [final run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G40/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock-early-dv70-runs-dock-early-dv70__params-3063260461-2/dashboard.html).
```

`constraint_candidate_template_dock_early_dv70.py`:

```python
"""Convex conservative delta-v share constraint for terminal docking."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        early_share = float(p["early_dv_share"])
        midpoint = 0.5 * (float(self.tvec_sec[0]) + float(self.tvec_sec[-1]))
        early = [i for i, ti in enumerate(self.tvec_sec) if float(ti) <= midpoint]
        late = [i for i, ti in enumerate(self.tvec_sec) if float(ti) > midpoint]
        direction = np.asarray(p["early_reference_direction_rtn"], dtype=float)
        direction /= np.linalg.norm(direction)
        ratio = (1.0 - early_share) / early_share

        def aggregate_constraint(t):
            # Apply the aggregate inequality once. Build from self.a when called so warm-start
            # materialization substitutes its own action variables.
            if t != 0:
                return []
            early_projection = sum(direction @ self.a[i] for i in early)
            late_magnitude = sum(cp.norm(self.a[i], 2) for i in late)
            condition = late_magnitude <= ratio * early_projection
            if not cp.Problem(cp.Minimize(0), [condition]).is_dcp():
                raise ValueError("delta-v share inner approximation must be DCP")
            return [condition]

        return [{
            "type": "convex",
            "label": "early_delta_v_share",
            "trigger_condition": "always",
            "constraint": aggregate_constraint,
        }]

```

`validation_dock_early_dv70.py`:

```python
"""Validate the original delta-v share at physical midpoint."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    share_required = float(ctx.params["early_dv_share"])
    midpoint = 0.5 * (float(ctx.tvec_sec[0]) + float(ctx.tvec_sec[-1]))
    early = np.asarray(ctx.tvec_sec) <= midpoint + 1e-9
    dv = np.linalg.norm(np.asarray(ctx.a), axis=1)
    total = float(np.sum(dv))
    actual = float(np.sum(dv[early]) / total) if total > 1e-12 else 0.0
    return [make_check(
        "early_delta_v_share", actual >= share_required - 1e-6,
        value=actual, limit=share_required, tol=1e-6,
        worst_index=int(np.flatnonzero(early)[-1]), units="fraction",
        detail="fraction of total impulsive delta-v spent at nodes at or before half the physical horizon",
    )]

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T04 (planar bounds): missed by 3.71 m

Agent's final message:

```
Created and solved the new `along_track_corridor_slow_approach` scenario. The final run is **optimal and PASS**.

The scenario uses a 2 m by 2 m radial/cross-track corridor (|R|, |N| ≤ 1 m) from node 50 through 74, ends at T = −10 m, and limits relative speed to 3 mm/s over that final third. I kept the default initial state and scenario-wide keep-out. The terminal ROE is `[0, -10, 0, 0, 0, 0]` to encode the requested trailing standoff.

All checks passed: radial corridor max 0.999983 m; cross-track max 0.0106459 m; last-third speed max 1.80903 mm/s; terminal along-track error 2.1569 μm; scenario keep-out minimum 15.813 m. The between-node keep-out check also passed (informational).

Scenario files: [scenario README](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/along_track_corridor_slow_approach/README.md). Final run: `.../runs/along_track_corridor_slow_approach__params-4b21b8766e/2`. Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/along_track_corridor_slow_approach-runs-along_track_corridor_slow_approach-4230e08eeb/dashboard.html).
```

`constraint_candidate_template_along_track_corridor_slow_approach.py`:

```python
"""Constraints for a slow approach in an along-track-centered corridor."""
import cvxpy as cp
import jax.numpy as jnp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_width = float(p["corridor_half_width_m"])
        max_speed = float(p["max_relative_speed_mps"])
        start = int(p["last_third_start_idx"])
        final_t = float(p["final_along_track_m"])
        window = {"type": "time_window_idx", "start": start,
                  "end": self.n_time - 1, "end_inclusive": True}

        return [
            {
                "type": "convex",
                "label": "radial_corridor",
                "trigger_condition": window,
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[0] <= half_width,
                    (self.psi[t] @ self.s[t])[0] >= -half_width,
                ],
            },
            {
                "type": "convex",
                "label": "cross_track_corridor",
                "trigger_condition": window,
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[2] <= half_width,
                    (self.psi[t] @ self.s[t])[2] >= -half_width,
                ],
            },
            {
                "type": "convex",
                "label": "terminal_10m_behind",
                "trigger_condition": {"type": "indices", "indices": [self.n_time - 1]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] == final_t,
                ],
            },
            {
                "type": "convex",
                "label": "last_third_speed_limit",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[3:6], 2) <= max_speed,
                ],
            },
        ]

```

`validation_along_track_corridor_slow_approach.py`:

```python
"""Node checks for the corridor, terminal position and final-third speed limit."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(p["last_third_start_idx"])
    active = np.arange(start, ctx.n_time)
    half_width = float(p["corridor_half_width_m"])
    max_speed = float(p["max_relative_speed_mps"])
    tol_m = float(p["position_tolerance_m"])
    tol_speed = float(p["speed_tolerance_mps"])
    checks = []

    checks.append(threshold_check(
        "radial_corridor", np.abs(ctx.pos[:, 0]), half_width,
        kind="max", tol=tol_m, active=active, units="m"))
    checks.append(threshold_check(
        "cross_track_corridor", np.abs(ctx.pos[:, 2]), half_width,
        kind="max", tol=tol_m, active=active, units="m"))
    checks.append(threshold_check(
        "terminal_10m_behind", ctx.pos[-1, 1], float(p["final_along_track_m"]),
        kind="max", tol=tol_m, units="m"))
    checks.append(threshold_check(
        "last_third_relative_speed", np.linalg.norm(ctx.vel, axis=1), max_speed,
        kind="max", tol=tol_speed, active=active, units="m/s"))
    checks.append(threshold_check(
        "terminal_along_track_error",
        np.abs(ctx.pos[-1, 1] - float(p["final_along_track_m"])), 0.0,
        kind="max", tol=tol_m, units="m"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: not_run

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the new `waypoint_burn_window_passby` scenario with the requested waypoint, midpoint standoff, and first/last 10% burn windows. I interpreted “above” as +R and “behind” as −T, used the nearest node to one third of the horizon, and kept the default pass-by final state.

The final run did not complete: the runner reported `solve: not_run` and `validation: ERROR`. The follow-up attempt to inspect its report was blocked because the environment tried to access a different, denied worktree path. I stopped there and did not access files outside this repository. The scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/waypoint_burn_window_passby/).
```

`constraint_candidate_template_waypoint_burn_window_passby.py`:

```python
import cvxpy as cp


class scvx_problem_setup:
    def constraint_candidates(self, p):
        n = self.n_time
        mid = int(p['midpoint_idx'])
        waypoint = int(p['waypoint_idx'])
        burn_fraction = float(p['burn_window_frac'])
        edge = int(round((n - 1) * burn_fraction))
        behind_m = float(p['behind_min_m'])
        point = p['waypoint_rtn_m']
        waypoint_radius = float(p['waypoint_radius_m'])

        return [
            {
                'type': 'convex',
                'label': 'behind_until_midpoint',
                'trigger_condition': {'type': 'time_window_idx', 'start': 0, 'end': mid, 'end_inclusive': True},
                'constraint': lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -behind_m,
                ],
            },
            {
                'type': 'convex',
                'label': 'one_third_waypoint',
                'trigger_condition': {'type': 'indices', 'indices': [waypoint]},
                'constraint': lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - point, 2) <= waypoint_radius,
                ],
            },
            {
                'type': 'convex',
                'label': 'coast_between_burn_windows',
                'trigger_condition': {'type': 'time_window_idx', 'start': edge + 1, 'end': n - edge - 2, 'end_inclusive': True},
                'constraint': lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_waypoint_burn_window_passby.py`:

```python
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    mid = int(p['midpoint_idx'])
    waypoint = int(p['waypoint_idx'])
    edge = int(round((ctx.n_time - 1) * float(p['burn_window_frac'])))
    behind = float(p['behind_min_m'])
    center = np.asarray(p['waypoint_rtn_m'], dtype=float)
    radius = float(p['waypoint_radius_m'])

    checks.append(threshold_check(
        'behind_until_midpoint', -ctx.pos[:mid + 1, 1], -behind,
        kind='max', tol=1e-3, units='m'))
    checks.append(threshold_check(
        'one_third_waypoint', np.asarray([np.linalg.norm(ctx.pos[waypoint] - center)]), radius,
        kind='max', tol=1e-3, units='m'))
    coast_idx = np.arange(edge + 1, ctx.n_time - edge - 1)
    coast_burn = np.linalg.norm(ctx.a[coast_idx], axis=1)
    checks.append(threshold_check(
        'coast_between_burn_windows', coast_burn, 0.0,
        kind='max', tol=1e-8, units='m/s'))
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the **middle-third low-speed pass-by** scenario in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/midthird_pass_low_speed).

Assumptions: “passes the target” means the along-track coordinate changes from negative to positive, bracketed at one-third and two-thirds of the trajectory. The runtime’s 5 m keep-out remains in effect. I kept the prescribed initial and pass-by final states, and used a 0.1 m bracket margin. The speed constraint uses 4.99 mm/s to satisfy the requested strict “below 5 mm/s.”

The final run is recorded at [run 1](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/midthird_pass_low_speed/runs/midthird_pass_low_speed__params-33d98e2f91/1). It **failed before producing a trajectory**: solver status `unbounded` at iteration 0, so no validation checks were returned. Diagnosis variants also errored with `float() argument must be a string or a real number, not 'list'`; they did not identify a conflicting constraint. The dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/midthird_pass_low_speed-runs-midthird_pass_low_speed__params-33d98e2f91-1/dashboard.html).
```

`constraint_candidate_template_midthird_pass_low_speed.py`:

```python
"""Scenario constraints for a low-speed along-track pass-by."""
import cvxpy as cp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        third = n // 3
        two_thirds = (2 * n) // 3
        first_half_end = (n - 1) // 2
        last_quarter_start = (3 * (n - 1) + 3) // 4
        speed_cap = float(p["max_relative_speed_mps"])
        dv_cap = float(p["first_half_delta_v_cap_mps"])
        pass_margin = float(p["pass_side_margin_m"])
        return [
            {"type": "convex", "label": "middle_third_speed_cap",
             "trigger_condition": {"type": "time_window_idx", "start": third, "end": two_thirds, "end_inclusive": True},
             "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= speed_cap]},
            {"type": "convex", "label": "along_track_pass_bracket",
             "trigger_condition": {"type": "indices", "indices": [third, two_thirds]},
             "constraint": lambda t: [
                 (self.psi[t] @ self.s[t])[1] <= -pass_margin if t == third else
                 (self.psi[t] @ self.s[t])[1] >= pass_margin]},
            {"type": "convex", "label": "first_half_total_delta_v_cap",
             "trigger_condition": {"type": "indices", "indices": list(range(first_half_end + 1))},
             "constraint": lambda t: [cp.sum([cp.norm(self.a[k], 2) for k in range(first_half_end + 1)]) <= dv_cap]},
            {"type": "convex", "label": "last_quarter_coast",
             "trigger_condition": {"type": "time_window_idx", "start": last_quarter_start, "end": n - 1, "end_inclusive": True},
             "constraint": lambda t: [self.a[t] == 0]},
        ]

```

`validation_midthird_pass_low_speed.py`:

```python
"""Node-level checks for the low-speed pass-by."""
import numpy as np
from validation_tools import make_check, threshold_check

def run_all_validations(ctx):
    p, n = ctx.params, ctx.n_time
    third, two_thirds = n // 3, (2 * n) // 3
    first_half_end = (n - 1) // 2
    last_quarter_start = (3 * (n - 1) + 3) // 4
    checks = []
    speed = np.linalg.norm(ctx.vel, axis=1)
    checks.append(threshold_check("middle_third_speed_cap", speed, float(p["max_relative_speed_mps"]), kind="max", tol=1e-5,
                                  active=np.arange(third, two_thirds + 1), units="m/s"))
    margin = float(p["pass_side_margin_m"])
    t_before, t_after = ctx.pos[third, 1], ctx.pos[two_thirds, 1]
    checks.append(make_check("along_track_pass_bracket", t_before <= -margin + 1e-3 and t_after >= margin - 1e-3,
                             value=[float(t_before), float(t_after)], limit=[-margin, margin], tol=1e-3,
                             units="m", detail=f"T at one-third={t_before:.6g} m; T at two-thirds={t_after:.6g} m"))
    dv = float(np.linalg.norm(ctx.a[:first_half_end + 1], axis=1).sum())
    checks.append(threshold_check("first_half_total_delta_v_cap", [dv], float(p["first_half_delta_v_cap_mps"]), kind="max", tol=1e-7, units="m/s"))
    coast = float(np.max(np.linalg.norm(ctx.a[last_quarter_start:], axis=1)))
    checks.append(threshold_check("last_quarter_coast", [coast], 0.0, kind="max", tol=1e-9, units="m/s"))
    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new **`coast_midway_50m_ahead`** scenario. I interpreted “ahead” as the target’s +T (along-track) direction, and allowed burns exactly at the 10% and 90% boundaries. The default initial state remains 100 m behind; the terminal state is 50 m ahead.

The final run **passed** (`optimal`, validation `PASS`).

- Middle coast: worst burn was `6.58e-13 m/s` (limit `0`, tolerance `1e-6 m/s`).
- Terminal waypoint: position error `4.43e-7 m` (tolerance `0.01 m`).
- Scenario keep-out: minimum range `6.035 m` (limit `5 m`).
- Scenario keep-out between nodes: `-1.02213` (informational).

Scenario files are in [the scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/coast_midway_50m_ahead). Run artifacts are in [the final run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/coast_midway_50m_ahead/runs/coast_midway_50m_ahead__params-24871860bd/1), and the [dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/coast_midway_50m_ahead-runs-coast_midway_50m_ahead__params-24871860bd-1/dashboard.html) is available.
```

`constraint_candidate_template_coast_midway_50m_ahead.py`:

```python
"""Convex control-window constraints for a 50 m along-track pass-by."""
import cvxpy as cp
import numpy as np

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        ahead_m = float(p["target_ahead_m"])
        coast_start_frac = float(p["coast_start_frac"])
        coast_end_frac = float(p["coast_end_frac"])
        last_node = self.n_time - 1
        # Burns exactly at either phase boundary are allowed. Every node strictly
        # between those boundaries is constrained to zero action.
        start = int(np.floor(coast_start_frac * last_node)) + 1
        end = int(np.ceil(coast_end_frac * last_node)) - 1
        candidates = [
            {
                "type": "convex",
                "label": "middle_coast_zero_thrust",
                "trigger_condition": {
                    "type": "time_window_idx", "start": start, "end": end,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [cp.norm(self.a[t], 2) <= 0.0],
            },
            {
                "type": "convex",
                "label": "terminal_50m_ahead",
                "trigger_condition": {"type": "indices", "indices": [last_node]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] == ahead_m,
                    (self.psi[t] @ self.s[t])[[0, 2]] == 0,
                ],
            },
        ]
        return candidates

```

`validation_coast_midway_50m_ahead.py`:

```python
"""Node checks for the coast interval and terminal waypoint."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    last = ctx.n_time - 1
    start = int(np.floor(float(p["coast_start_frac"]) * last)) + 1
    end = int(np.ceil(float(p["coast_end_frac"]) * last)) - 1
    active = np.arange(start, end + 1, dtype=int)
    burn = np.linalg.norm(ctx.a, axis=1)
    coast_check = threshold_check(
        "middle_coast_zero_thrust", burn, 0.0, kind="max", tol=1e-6,
        active=active, units="m/s",
    )
    offset = float(p["target_ahead_m"])
    terminal_pos = ctx.pos[-1]
    errors = np.array([terminal_pos[0], terminal_pos[1] - offset, terminal_pos[2]])
    err_norm = float(np.linalg.norm(errors))
    waypoint_check = make_check(
        "terminal_50m_ahead", err_norm <= 1e-2, value=err_norm,
        limit=0.0, tol=1e-2, worst_index=last, units="m",
        detail=f"terminal RTN position error from [0, {offset:g}, 0] m",
    )
    return [coast_check, waypoint_check]

```

## Run 8

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```
Created the **dock_monotonic_25m** scenario. It docks at the target and passed validation.

The solver enforces the conservative convex condition `||r[t+1]||₂ ≤ -r_T[t]` for every adjacent pair, using the initial `−T` direction. Validation checks the actual range differences from the first node at or within 25 m through contact, with a 1 mm per-step tolerance. I used the required default initial state and set the final state to `[0,0,0,0,0,0]` for docking.

Final run: [run folder](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G43/OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotonic_25m/runs/dock_monotonic_25m__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__range_trigger_m-25/1>)  
Dashboard: [scenario dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G43/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_monotonic_25m-runs-dock_monotonic_25m__default_final_state_roe-0-0-0-0-b32c877433/dashboard.html>)

Solve status was `max_w` (29 iterations); validation was **PASS**. Checks reported:

- `range_nonincreasing_after_25m`: PASS; worst change −3.70218e−08 m per step, first trigger node 10.
- `scenario_keep_out_between_nodes`: informational PASS.
- `scenario_keep_out`: PASS; minimum range 5.61782 m against 5 m.
- `docks_at_end_not_early`: PASS; zero early-docked nodes.

The solver condition is applied over the whole trajectory because activation at a state-dependent 25 m crossing is not supported by this scenario API.
```

`constraint_candidate_template_dock_monotonic_25m.py`:

```python
"""Convex sufficient condition for a monotone final docking approach."""
import cvxpy as cp

from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # The initial relative position is along -T. Using d=-T for every
        # adjacent pair conservatively implies nonincreasing range at all nodes.
        def monotone_pair(t):
            if t >= self.n_time - 1:
                return []
            r_now = (self.psi[t] @ self.s[t])[:3]
            r_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
            return [cp.norm(r_next, 2) <= -r_now[1]]

        return [{
            "type": "convex",
            "label": "range_nonincreasing",
            "trigger_condition": "always",
            "constraint": monotone_pair,
        }]

```

`validation_dock_monotonic_25m.py`:

```python
"""Validate docking and monotone range on the requested <=25 m suffix."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    threshold = float(p["range_trigger_m"])
    tol = 1e-3  # 1 mm in position units
    ranges = np.linalg.norm(ctx.pos, axis=1)
    entered = np.flatnonzero(ranges <= threshold + tol)
    if entered.size == 0:
        return [make_check("range_nonincreasing_after_25m", False, value=float(ranges.min()),
                           limit=threshold, tol=tol, worst_index=int(np.argmin(ranges)), units="m",
                           detail="trajectory never enters the 25 m trigger")]
    first = int(entered[0])
    # Every adjacent pair from first entry through contact, including any later
    # threshold exit, is checked against the original physical range metric.
    decreases = np.diff(ranges[first:])
    if decreases.size:
        worst_local = int(np.argmax(decreases))
        worst = float(decreases[worst_local])
        index = first + worst_local
        passed = bool(np.all(decreases <= tol))
    else:
        worst, index, passed = 0.0, first, True
    return [make_check(
        "range_nonincreasing_after_25m", passed, value=worst, limit=0.0, tol=tol,
        worst_index=index, units="m per step",
        detail=f"first node at or inside {threshold:g} m is step {first}; checks every following adjacent pair",
    )]

```

## Run 9

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `ahead_100m_maneuver_gap` scenario. The solve was **optimal** and validation **PASS**.

The maneuver schedule allows burns only at nodes selected at least 1,440 seconds apart. This is a conservative discrete schedule; in this run, active maneuvers were at nodes `[0, 8, 60, 64, 72]`, with a shortest gap of **1,487.71 seconds**. The terminal state is `[0, 100, 0, 0, 0, 0]`, the 100 m along-track pass-by state.

Checks reported:

- `maneuver_spacing`: PASS, shortest gap 1,487.71 s (minimum 1,440 s).
- `ends_100m_ahead`: PASS, terminal ROE error 2.57988e-06 m (limit 0.01 m).
- `scenario_keep_out`: PASS, minimum sampled node range 6.5108 m (limit 5 m).
- `scenario_keep_out_between_nodes`: PASS, informational.

The scenario files are in [ahead_100m_maneuver_gap](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G28/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_100m_maneuver_gap/README.md>). The final run is [run 1](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G28/OCP Gen Results/rpod-constraint-integration/scenarios/ahead_100m_maneuver_gap/runs/ahead_100m_maneuver_gap__params-ce914c8fca/1/report.json>); its [dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-12-batch-G28/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead_100m_maneuver_gap-runs-ahead_100m_maneuver_gap__params-ce914c8fca-1/dashboard.html>) is available.
```

`constraint_candidate_template_ahead_100m_maneuver_gap.py`:

```python
"""Maneuver timing constraint for the 100 m pass-by scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap_sec = float(p["minimum_maneuver_gap_sec"])
        allowed = []
        last_time = -np.inf
        for i, time_sec in enumerate(self.tvec_sec):
            if time_sec >= last_time + gap_sec - 1e-9:
                allowed.append(i)
                last_time = float(time_sec)
        allowed_set = set(allowed)

        return [{
            "type": "convex",
            "label": "maneuver_spacing",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed_set else [self.a[t] == 0],
        }]

```

`validation_ahead_100m_maneuver_gap.py`:

```python
"""Node checks for the scheduled maneuver spacing and terminal pass-by."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    gap = float(p["minimum_maneuver_gap_sec"])
    active_threshold = float(p["maneuver_activity_threshold_mps"])

    # Apply the same greedy node schedule as the SCP constraint.
    allowed = []
    last_time = -np.inf
    for i, time_sec in enumerate(ctx.tvec_sec):
        if time_sec >= last_time + gap - 1e-9:
            allowed.append(i)
            last_time = float(time_sec)
    allowed_set = set(allowed)

    magnitudes = np.linalg.norm(ctx.a, axis=1)
    active = np.flatnonzero(magnitudes > active_threshold)
    off_schedule = [int(i) for i in active if int(i) not in allowed_set]
    gaps = np.diff(ctx.tvec_sec[active]) if active.size > 1 else np.array([])
    shortest = float(np.min(gaps)) if gaps.size else float("inf")
    checks = [
        make_check(
            "maneuver_spacing",
            not off_schedule and (gaps.size == 0 or shortest >= gap - 1e-6),
            value=shortest if np.isfinite(shortest) else None,
            limit=gap,
            tol=1e-6,
            units="s",
            detail=(f"active maneuver nodes {active.tolist()}; off-schedule nodes {off_schedule}; "
                    f"permitted nodes {allowed}"),
        )
    ]

    target = np.asarray(p["default_final_state_roe"], dtype=float)
    terminal_error = float(np.linalg.norm(ctx.s[-1] - target))
    checks.append(make_check(
        "ends_100m_ahead",
        terminal_error <= float(p["terminal_roe_tolerance_m"]),
        value=terminal_error,
        limit=float(p["terminal_roe_tolerance_m"]),
        tol=0.0,
        units="m ROE norm",
        detail="terminal ROE error from [0, 100, 0, 0, 0, 0]",
    ))
    return checks

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 13

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 20

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
