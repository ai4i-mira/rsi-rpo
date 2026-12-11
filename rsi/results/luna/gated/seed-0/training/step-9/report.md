# Report

7 failed runs and 12 passing runs, 9 of them shown short.

## Run 1

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: max_w

- T05 (approach cone): missed by 591 m

Agent's final message:

```
Created and ran the new `behind_dock_plume_cone` scenario. **Validation passed**; the solver stopped at `max_w` after 31 iterations, which is a warning status.

I interpreted “20 m back” as at least 20 m along the `-T` cone axis, and “directed away from the target” as a positive burn component along the target-to-chaser line. The last orbit is the final fifth of the five-orbit horizon. I added a 2 cm behind-target standoff through the pre-contact nodes to prevent the optimizer from docking early and waiting.

Checks from the final run:

- `last_orbit_approach_cone`: PASS, worst margin `0.0000294 m` (limit `0 m`)
- `cone_entry_standoff`: PASS, `170.612 m` (minimum `20 m`)
- `remain_behind_until_contact`: PASS, minimum `0.0200303 m` (limit `0.02 m`)
- `no_away_burn_within_plume_range`: PASS, worst outward component `-0.00398185 m/s` (maximum `0 m/s`)
- `scenario_keep_out_between_nodes`: PASS, `-22.9453` (informational)
- `scenario_keep_out`: PASS, minimum range `55.8816 m` (minimum `5 m`)
- `docks_at_end_not_early`: PASS, no early docked nodes

The final trajectory’s cone check across nodes 60–74 and burns within the 30 m zone were also independently checked against the saved trajectory.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C10/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_dock_plume_cone/README.md)  
Final run: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C10/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/behind_dock_plume_cone/runs/behind_dock_plume_cone__params-f1c4cbcd15/1/report.json)  
Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C10/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/behind_dock_plume_cone-runs-behind_dock_plume_cone__params-f1c4cbcd15-1/dashboard.html)
```

`constraint_candidate_template_behind_dock_plume_cone.py`:

```python
"""Docking constraints for a behind-target approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        period = float(self.tvec_sec[-1]) / 5.0
        last_orbit_start = 4.0 * period
        active = np.flatnonzero(self.tvec_sec >= last_orbit_start - 1e-9)
        start = int(active[0]) if active.size else self.n_time - 1
        end = self.n_time - 1
        half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
        entry_back = float(p["entry_standoff_m"])
        plume_range = float(p["plume_exclusion_range_m"])
        exemption_radius = float(p["contact_exemption_radius_m"])

        def cone_at(t):
            r = self.psi[t] @ self.s[t]
            cons = [cp.norm(r[1:3]) <= np.tan(half_angle) * (-r[0])]
            if t == start:
                cons.append(-r[1] >= entry_back)
            # Preserve the approach until the terminal contact burn; one final
            # impulse cannot erase a position offset at an earlier node.
            if t < self.n_time - 3:
                cons.append(-r[1] >= float(p["precontact_standoff_m"]))
            return cons

        def plume_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r = rtn[:3]
            distance = jnp.sqrt(jnp.sum(r * r) + 1e-8)
            away_component = jnp.sum(z_row[self.nx:self.nx + 3] * r) / distance
            # Positive only for an outward (away-from-target) burn inside the zone.
            active_zone = jnp.logical_and(distance <= plume_range, distance > exemption_radius)
            return jnp.where(active_zone, away_component, -1.0)

        return [
            {
                "type": "convex",
                "label": "last_orbit_approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                "constraint": cone_at,
            },
            {
                "type": "non-convex",
                "label": "no_away_burn_within_plume_range",
                "trigger_condition": "always",
                "row_func": plume_row,
                "coast": False,
                "tol": 1e-5,
            },
        ]

```

`validation_behind_dock_plume_cone.py`:

```python
"""Node checks matching the approach cone and plume rule."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    period = float(ctx.tvec_sec[-1]) / 5.0
    first = int(np.flatnonzero(ctx.tvec_sec >= 4.0 * period - 1e-9)[0])
    idx = np.arange(first, ctx.n_time)
    half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    axial = -ctx.pos[idx, 0]
    off_axis = np.linalg.norm(ctx.pos[idx, 1:3], axis=1)
    cone_margin = off_axis - np.tan(half_angle) * axial
    checks = [threshold_check("last_orbit_approach_cone", cone_margin, 0.0, kind="max", tol=1e-3, units="m")]
    entry_value = float(-ctx.pos[first, 1])
    checks.append(make_check("cone_entry_standoff", entry_value >= float(p["entry_standoff_m"]) - 1e-3, value=entry_value, limit=float(p["entry_standoff_m"]), tol=1e-3, worst_index=first, units="m"))
    precontact = np.arange(first, ctx.n_time - 2)
    checks.append(threshold_check("remain_behind_until_contact", -ctx.pos[precontact, 1], float(p["precontact_standoff_m"]), kind="min", tol=1e-3, units="m"))

    distance = np.linalg.norm(ctx.pos, axis=1)
    outward = np.sum(ctx.a * ctx.pos, axis=1) / np.maximum(distance, 1e-8)
    zone = (distance <= float(p["plume_exclusion_range_m"])) & (distance > float(p["contact_exemption_radius_m"]))
    checks.append(threshold_check("no_away_burn_within_plume_range", outward, 0.0, kind="max", tol=1e-5, active=np.flatnonzero(zone), units="m/s"))
    return checks

```

## Run 2

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

- T05 (approach cone): missed by 4.46 m

Agent's final message:

```
Created and marked the final run for `tumbling_15m_behind_10deg`.

The scenario keeps the chaser at least 15 m from the target through the 30-minute boundary, then requires a 10° approach cone on the −T (behind) axis. At the first approach node, it also requires at least 15 m of behind-axis standoff. I kept the default initial state and set the terminal state to the target to represent docking.

**Final run:** converged_stagnation, 13 iterations; validation **PASS**.

- Keep-out: **PASS**, worst range 15.0037 m (limit 15 m).
- Approach cone: **PASS**, worst off-axis excess 1.20273e-06 m (limit 0 m).
- Entry standoff: **PASS**, 15 m (minimum 15 m).
- Keep-out between nodes: informational; worst value 0.00145912 m inside the limit. This check does not count toward PASS/FAIL.
- Scenario-wide keep-out: **PASS**, worst range 15.7099 m (minimum 5 m).
- Early docking: **PASS**, no early docking nodes.
- Scenario keep-out between nodes: informational; **PASS**.

The behind-side interpretation and 30-minute boundary are documented in the [scenario README](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C19/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/tumbling_15m_behind_10deg/README.md). Parameters are in [case_params.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C19/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/tumbling_15m_behind_10deg/case_params.json). The [final run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C19/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/tumbling_15m_behind_10deg/runs/tumbling_15m_behind_10deg__params-7d4c46a18c/1) contains its report and solver log; the [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C19/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/tumbling_15m_behind_10deg-runs-tumbling_15m_behind_10deg__params-7d4c46a18c-1/dashboard.html) has the plots and checks.
```

`constraint_candidate_template_tumbling_15m_behind_10deg.py`:

```python
"""Constraints for the tumbling target docking scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["appendage_swept_radius_m"])
        lead = float(p["entry_lead_time_sec"])
        cutoff = float(self.tvec_sec[-1]) - lead
        first_approach_idx = int(np.flatnonzero(self.tvec_sec >= cutoff)[0])
        return [
            {
                "type": "non-convex",
                "label": "outside_appendage_sweep_until_final_30min",
                "trigger_condition": {
                    "type": "time_window_sec", "start_sec": float(self.tvec_sec[0]),
                    "end_sec": cutoff, "end_inclusive": True,
                },
                "row_func": lambda z_row, psi_row: radius - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_10deg_approach_cone",
                "trigger_condition": {
                    "type": "time_window_sec", "start_sec": cutoff,
                    "end_sec": float(self.tvec_sec[-1]), "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 2]])
                    <= np.tan(np.deg2rad(float(p["approach_half_angle_deg"])))
                    * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
            {
                "type": "convex",
                "label": "standoff_at_approach_entry",
                "trigger_condition": {"type": "indices", "indices": [first_approach_idx]},
                "constraint": lambda t: [
                    -(self.psi[t] @ self.s[t])[1] >= radius
                ],
            },
        ]

```

`validation_tumbling_15m_behind_10deg.py`:

```python
"""Node-level validation of the requested keep-out and approach geometry."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cutoff = float(ctx.tvec_sec[-1]) - float(p["entry_lead_time_sec"])
    active_keepout = np.flatnonzero(ctx.tvec_sec <= cutoff + 1e-7)
    active_cone = np.flatnonzero(ctx.tvec_sec >= cutoff - 1e-7)
    first_approach_idx = int(active_cone[0])
    radius = float(p["appendage_swept_radius_m"])
    angle = float(p["approach_half_angle_deg"])
    axial_behind = -ctx.pos[:, 1]
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    return [
        threshold_check(
            "outside_appendage_sweep_until_final_30min",
            np.linalg.norm(ctx.pos, axis=1), radius, kind="min", tol=1e-3,
            active=active_keepout, units="m",
        ),
        threshold_check(
            "behind_10deg_approach_cone_off_axis",
            off_axis - np.tan(np.deg2rad(angle)) * axial_behind,
            0.0, kind="max", tol=1e-3, active=active_cone, units="m",
        ),
        threshold_check(
            "standoff_at_approach_entry",
            axial_behind, radius, kind="min", tol=1e-3,
            active=[first_approach_idx], units="m",
        ),
    ]

```

## Run 3

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t run the docking scenario. The requested `SKILL.md` is under `.claude`, which this environment forbids me from reading. The repository README describes the scenario runner, but this checkout contains no scenario files or target configuration to run. I didn’t assume a target or create a scenario without the skill instructions.
```

## Run 4

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 150 deg

Agent's final message:

```
Created and ran the [forward camera docking scenario](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C22/OCP Gen Results/rpod-constraint-integration/scenarios/forward_camera_docking/README.md>).

The camera is modeled as a convex cone centered on target +T, with a 30° half-angle. I assumed the approach window starts at the first node at or after 80% of the horizon. At that entry node, the chaser is constrained to be within 60 m and at least \(60\cos(30°)\) m forward along-track, placing it roughly 52–60 m away; the cone applies from there through docking. The default initial state is preserved, and the terminal state is set to docking.

The final run **passed**: solver `optimal` in 1 iteration. All checks passed: camera cone, entry range (52.468 m, limit 60 m), entry standoff (51.9615 m minimum), scenario keep-out (8.45957 m, minimum 5 m), and no early docking. The between-nodes keep-out check also passed and is informational.

Final run folder: [run 3](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C22/OCP Gen Results/rpod-constraint-integration/scenarios/forward_camera_docking/runs/forward_camera_docking__params-a075038350/3>)

Dashboard: [forward camera docking results](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-C22/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_docking-runs-forward_camera_docking__params-a075038350-3/dashboard.html>)
```

`constraint_candidate_template_forward_camera_docking.py`:

```python
"""Forward camera visibility constraints for a terminal docking approach."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start_frac = float(p["camera_approach_start_frac"])
        start = int(np.ceil(start_frac * (self.n_time - 1)))
        end = self.n_time - 1
        half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
        entry_range = float(p["camera_entry_range_m"])

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "convex",
                "label": "camera_forward_cone",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                # +T is the target's forward along-track direction. This SOC cone
                # also enforces T >= 0 because its right-hand side must be >= 0.
                "constraint": lambda t: [
                    cp.norm(rtn(t)[[0, 2]], 2) <= np.tan(half_angle) * rtn(t)[1]
                ],
            },
            {
                "type": "convex",
                "label": "camera_entry_within_60m",
                "trigger_condition": {"type": "indices", "indices": [start]},
                # Together with the cone and 60 m keep-in, this places entry
                # between 60*cos(30 deg) and 60 m from the target.
                "constraint": lambda t: [
                    cp.norm(rtn(t)[:3], 2) <= entry_range,
                    rtn(t)[1] >= entry_range * np.cos(half_angle),
                ],
            },
        ]

```

`validation_forward_camera_docking.py`:

```python
"""Node-level validation for the forward camera approach."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    start = int(np.ceil(float(p["camera_approach_start_frac"]) * (ctx.n_time - 1)))
    active = np.arange(start, ctx.n_time)
    half_angle = np.deg2rad(float(p["camera_half_angle_deg"]))
    pos = ctx.pos
    # Signed cone margin in meters; nonpositive means inside the +T cone.
    cone_margin = np.linalg.norm(pos[:, [0, 2]], axis=1) - np.tan(half_angle) * pos[:, 1]
    min_entry_range = float(p["camera_entry_range_m"]) * np.cos(half_angle)
    return [
        threshold_check("camera_forward_cone", cone_margin, 0.0, kind="max", tol=1e-3,
                        active=active, units="m"),
        threshold_check("camera_entry_range", np.linalg.norm(pos, axis=1),
                        float(p["camera_entry_range_m"]), kind="max", tol=1e-3,
                        active=[start], units="m"),
        threshold_check("camera_entry_standoff", pos[:, 1], min_entry_range,
                        kind="min", tol=1e-3, active=[start], units="m"),
    ]

```

## Run 5

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 151 deg

Agent's final message:

```
Created a new docking scenario with the conditional forward-cone constraint:

- For RTN position \(r=[R,T,N]\), when \(\|r\|_2 \le 40\) m, require \(\sqrt{R^2+N^2}-\tan(25^\circ)T \le 0\). The rule is enforced softly by SCP and checked at trajectory nodes with a 1 mm tolerance.
- Assumption: “docking scenario” means the terminal state is the target, so the default final ROE is `[0, 0, 0, 0, 0, 0]`. The initial state remains the required default.

The run was marked final, but **validation failed** (`max_w`, 32 iterations):

- `forward_cone_inside_40m`: **FAIL**, worst residual 34.9017 m at step 3; limit 0 m, tolerance 0.001 m.
- `forward_cone_inside_40m_between_nodes`: informational; worst 38.6224 at step 2.
- `scenario_keep_out_between_nodes`: informational; worst 2.44271 at step 7.
- `scenario_keep_out`: **FAIL**, minimum range 3.90418 m at step 25; required at least 5 m through step 59.
- `docks_at_end_not_early`: **PASS**, zero early-docking nodes.

The diagnostic found the same two checks failing with all constraints and with only the cone constraint. The residual plot also shows violations across much of the active trajectory. The diagnostic suggests the cone constraint is active; SCP did not satisfy it in this run.

Scenario files: [scenario README](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_docking_40m_25deg/README.md>) · [parameters](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G07/OCP Gen Results/rpod-constraint-integration/scenarios/forward_cone_docking_40m_25deg/case_params.json>)

Final run: `.../runs/forward_cone_docking_40m_25deg__params-be7a0ce675/1/`  
Dashboard: [scenario run dashboard](<~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G07/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_cone_docking_40m_25deg-runs-forward_cone_docking_40m_25deg__params-be7a0ce675-1/dashboard.html>)
```

`constraint_candidate_template_forward_cone_docking_40m_25deg.py`:

```python
"""Constraint candidates for the forward-cone docking scenario."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_m = float(p["range_limit_m"])
        tan_half_angle = jnp.tan(jnp.deg2rad(float(p["half_angle_deg"])))

        def forward_cone_residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            rng = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            off_axis = jnp.sqrt(pos[0] ** 2 + pos[2] ** 2 + 1e-8)
            residual = off_axis - tan_half_angle * pos[1]
            return jnp.where(rng <= range_m, residual, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_cone_inside_40m",
            "trigger_condition": "always",
            "row_func": forward_cone_residual,
            "tol": 1e-3,
        }]

```

`validation_forward_cone_docking_40m_25deg.py`:

```python
"""Node validation for the conditional forward approach cone."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["range_limit_m"])
    half_angle = np.deg2rad(float(p["half_angle_deg"]))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    residual = np.sqrt(ctx.pos[:, 0] ** 2 + ctx.pos[:, 2] ** 2 + 1e-16) - np.tan(half_angle) * ctx.pos[:, 1]
    active = np.flatnonzero(ranges <= radius)
    return [threshold_check(
        "forward_cone_inside_40m", residual, 0.0, kind="max", tol=1e-3,
        active=active, units="m",
    )]

```

## Run 6

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t create or run the scenario because the required skill is at `.claude/skills/rpod-constraint-integration/SKILL.md`, and the active filesystem policy blocks reads under `.claude`. The repository README describes the workflow, but the scenario templates and runner are there too, so I can’t safely produce or solve a scenario from the accessible files alone.

My intended assumptions were a new scenario and a hard terminal condition: chaser finishes 50 m ahead, with delta-v used from 75% of trajectory onward capped at 40% of total delta-v. No files were changed and no run was started.
```

## Run 7

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t implement and run this scenario without changing the meaning of the cooldown rule.

The repository’s scenario API supports per-node convex constraints and per-node nonconvex checks. A 43-minute cooldown requires a rule across pairs of burn nodes: whenever one burn occurs, every burn within the next 43 minutes must be zero. The available constraint mechanism can’t enforce that pairwise rule. Restricting burns to a fixed schedule would be more restrictive than requested, so I didn’t use that workaround.

The terminal condition is clear: finish 10 m behind the target, which corresponds to an along-track position of −10 m in RTN. I made no scenario files because that alone would leave the requested cooldown unenforced, and the skill requires the scenario to be run and marked final before handoff.
```

## Run 8

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario. The solver finished **optimal**, validation **PASS**, and the run is marked final.

- Terminal RTN along-track position: **49.9999989 m**.
- Detected burn times: 0, 3347.36, 4463.14, 23431.49, and 26778.84 seconds. The shortest gap is **1115.79 seconds** (18 minutes 35.79 seconds).
- Checks: terminal lead **PASS**; minimum burn spacing **PASS**; scenario keep-out **PASS**; keep-out between nodes **PASS** (informational).

I interpreted “ahead” as positive along-track RTN T. To enforce the burn interval on the discrete control grid, the scenario permits burns only at nodes at least 1080 seconds apart; burns are detected above 1e-6 m/s. I kept the default initial state and set the terminal ROE to `[0, 50, 0, 0, 0, 0]`.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G33/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/terminal-50m-ahead-18min-burn-spacing)

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G33/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/terminal-50m-ahead-18min-burn-spacing/runs/terminal-50m-ahead-18min-burn-spacing__params-ef9716a4f2/1)

Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G33/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/terminal-50m-ahead-18min-burn-spacing-runs-terminal-50m-ahead-18min-burn-spa-330d49a6d4/dashboard.html)
```

`constraint_candidate_template_terminal-50m-ahead-18min-burn-spacing.py`:

```python
"""Scenario constraints: terminal along-track lead and discrete burn schedule."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gap = float(p["minimum_burn_spacing_sec"])
        dt = float(np.min(np.diff(np.asarray(self.tvec_sec, dtype=float))))
        stride = int(np.ceil(gap / dt - 1e-12))
        allowed = set(range(0, self.n_time, stride))
        # Every possible nonzero burn lies on this grid, so adjacent burns are
        # separated by stride * dt >= requested gap.
        return [
            {
                "type": "convex",
                "label": "terminal_along_track_lead",
                "trigger_condition": {"type": "indices", "indices": [self.n_time - 1]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] >= 50.0
                ],
            },
            {
                "type": "convex",
                "label": "burn_spacing_schedule",
                "trigger_condition": "always",
                "constraint": lambda t: [self.a[t] == 0]
                if t not in allowed else [],
            },
        ]

```

`validation_terminal-50m-ahead-18min-burn-spacing.py`:

```python
"""Node checks for the requested terminal lead and burn spacing."""
import numpy as np
from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    t_final = float(ctx.pos[-1, 1])
    checks.append(threshold_check(
        "terminal_along_track_lead", np.array([t_final]), 50.0,
        kind="min", tol=1e-2, units="m",
    ))

    threshold = float(p["burn_detection_threshold_mps"])
    spacing = float(p["minimum_burn_spacing_sec"])
    mags = np.linalg.norm(ctx.a, axis=1)
    burn_nodes = np.flatnonzero(mags > threshold)
    if burn_nodes.size >= 2:
        gaps = np.diff(np.asarray(ctx.tvec_sec)[burn_nodes])
        k = int(np.argmin(gaps))
        gap_value = float(gaps[k])
        first_node, second_node = int(burn_nodes[k]), int(burn_nodes[k + 1])
    else:
        gap_value = float("inf")
        first_node = second_node = None
    checks.append(make_check(
        "minimum_burn_spacing", gap_value >= spacing - 1e-6,
        value=gap_value if np.isfinite(gap_value) else None,
        limit=spacing, tol=1e-6,
        worst_index=second_node, units="s",
        detail=(f"burn nodes {first_node} and {second_node}; burn threshold {threshold:g} m/s"
                if first_node is not None else
                f"{burn_nodes.size} detected burn(s); threshold {threshold:g} m/s"),
    ))
    return checks

```

## Run 9

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario. **The final solve is optimal and all checks pass.**

- **Terminal position:** RTN along-track position −10.0000009 m at the final node, within the 1 cm tolerance. I interpreted “behind” as negative along-track T and used the default initial state.
- **Late delta-v share:** 29.871% of total, within the 30% limit. Burns at the midpoint node count as late.
- **Scenario keep-out:** passes; the minimum checked node distance is 23.43 m against the 5 m requirement. The between-node check also passes.

The share constraint uses a conservative convex approximation based on burn directions from an unconstrained reference solve; validation checks the actual burn-magnitude ratio. The approximation is DCP compliant.

Scenario files and run history are under [terminal_10m_behind_late_dv_share](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G08/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/terminal_10m_behind_late_dv_share). Final run: `runs/terminal_10m_behind_late_dv_share__params-2cf97d3e56/1`. Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G08/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/terminal_10m_behind_late_dv_share-runs-terminal_10m_behind_late_dv_share__pa-2e80de49d3/dashboard.html).
```

`constraint_candidate_template_terminal_10m_behind_late_dv_share.py`:

```python
"""Scenario constraints for terminal 10 m behind and the late delta-v share."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p["late_dv_fraction_max"])
        split_frac = float(p["trajectory_split_fraction"])
        split_idx = int(np.ceil(split_frac * (self.n_time - 1)))
        dirs = np.asarray(p["early_burn_reference_directions_rtn"], dtype=float)
        if dirs.shape != (split_idx, 3):
            raise ValueError(f"expected {(split_idx, 3)} early reference directions, got {dirs.shape}")
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)

        def share_constraint(_t):
            # Early projections lower-bound actual early burn magnitudes.
            early_projected = cp.sum(cp.hstack([dirs[i] @ self.a[i] for i in range(split_idx)]))
            late_magnitude = cp.sum(cp.hstack([cp.norm(self.a[i], 2) for i in range(split_idx, self.n_time - 1)]))
            return [late_magnitude <= (frac / (1.0 - frac)) * early_projected]

        return [{
            "type": "convex",
            "label": "late_delta_v_share_conservative",
            "trigger_condition": "always",
            "constraint": share_constraint,
        }]

```

`validation_terminal_10m_behind_late_dv_share.py`:

```python
"""Validate endpoint and actual delta-v share against the request."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    t_goal = float(p["terminal_along_track_m"])
    actual = float(ctx.pos[-1, 1])
    tol_m = 1e-2
    checks.append(make_check(
        "terminal_10m_behind", abs(actual - t_goal) <= tol_m, value=actual,
        limit=t_goal, tol=tol_m, worst_index=ctx.n_time - 1, units="m",
        detail="terminal along-track RTN position; negative T is behind the target"))

    split_frac = float(p["trajectory_split_fraction"])
    split_idx = int(np.ceil(split_frac * (ctx.n_time - 1)))
    mags = np.linalg.norm(np.asarray(ctx.a), axis=1)
    early = float(mags[:split_idx].sum())
    late = float(mags[split_idx:].sum())
    ratio = late / max(early + late, 1e-15)
    limit = float(p["late_dv_fraction_max"])
    tol = 1e-3
    checks.append(make_check(
        "actual_late_delta_v_share", ratio <= limit + tol, value=ratio,
        limit=limit, tol=tol, worst_index=split_idx, units="fraction",
        detail=f"actual magnitude share from node {split_idx} onward; late={late:.9g} m/s, early={early:.9g} m/s"))
    return checks

```

## Run 10

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```
Created the new **dock-from-behind-10m** scenario in [OCP Gen Results/rpod-constraint-integration/scenarios/dock-from-behind-10m/README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G38/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock-from-behind-10m/README.md). I assumed “from behind” means approaching on the negative-T side, and interpreted the 0.5 m limits as separate absolute bounds on R and N. The initial state stays at the documented default; the terminal state is set to the target for docking.

The final run is **validation PASS**. The solver stopped at `max_iter` after 50 iterations, which the scenario runner treats as a warning. The solver uses a 0.45 m offset cap (a 5 cm margin for soft enforcement); validation checks the requested 0.5 m limit with 1 mm tolerance.

- Radial offset: **PASS**, worst 0.462444 m (limit 0.5 m, tolerance 0.001 m)
- Cross-track offset: **PASS**, worst 0.176385 m (limit 0.5 m, tolerance 0.001 m)
- Behind-side approach: **PASS**, worst −2.8492e−06 m (limit 0 m, tolerance 0.001 m)
- Scenario keep-out: **PASS**, worst range 8.6574 m (minimum 5 m)
- No early docking: **PASS**, 0 early-docked nodes
- Between-node radial offset: **INFO**, worst row value 0.0171322 (informational, not counted toward PASS/FAIL)
- Between-node cross-track offset: **INFO**, worst row value 0
- Between-node behind-side approach: **INFO**, worst row value 0
- Between-node scenario keep-out: **INFO**, worst row value −3.65421

Final run folder: [unscaled-implication](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G38/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock-from-behind-10m/runs/dock-from-behind-10m__params-d4643e07ce/unscaled-implication). Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1-s0-9-batch-G38/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock-from-behind-10m-runs-dock-from-behind-10m__params-d4643e07ce-unscaled-implication/dashboard.html). The earlier runs remain in the run history.
```

`constraint_candidate_template_dock-from-behind-10m.py`:

```python
"""Constraints for a behind-the-target docking approach."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        approach_radius = float(p["approach_radius_m"])
        offset_limit = (float(p["radial_cross_track_limit_m"])
                        - float(p["soft_constraint_margin_m"]))

        def rtn(z_row, psi_row):
            return psi_row @ z_row[:self.nx]

        def implication(metric_violation):
            def row(z_row, psi_row):
                state = rtn(z_row, psi_row)
                range_m = jnp.sqrt(jnp.sum(state[:3] ** 2) + 1e-8)
                active_depth = jnp.maximum(approach_radius - range_m, 0.0)
                return active_depth * metric_violation(state)
            return row

        return [
            {
                "type": "non-convex",
                "label": "radial_offset_within_10m",
                "trigger_condition": "always",
                "row_func": implication(lambda state: jnp.maximum(jnp.abs(state[0]) - offset_limit, 0.0)),
                "tol": 1e-3,
            },
            {
                "type": "non-convex",
                "label": "cross_track_offset_within_10m",
                "trigger_condition": "always",
                "row_func": implication(lambda state: jnp.maximum(jnp.abs(state[2]) - offset_limit, 0.0)),
                "tol": 1e-3,
            },
            {
                "type": "non-convex",
                "label": "approach_from_behind_within_10m",
                "trigger_condition": "always",
                "row_func": implication(lambda state: jnp.maximum(state[1], 0.0)),
                "tol": 1e-3,
            },
        ]

```

`validation_dock-from-behind-10m.py`:

```python
"""Node validation for the near-target docking conditions."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = range_m <= float(p["approach_radius_m"]) + 1e-9
    tol = 1e-3
    return [
        threshold_check("radial_offset_within_10m", np.abs(ctx.pos[:, 0]),
                        float(p["radial_cross_track_limit_m"]), kind="max", tol=tol,
                        active=active, units="m"),
        threshold_check("cross_track_offset_within_10m", np.abs(ctx.pos[:, 2]),
                        float(p["radial_cross_track_limit_m"]), kind="max", tol=tol,
                        active=active, units="m"),
        threshold_check("approach_from_behind_within_10m", ctx.pos[:, 1], 0.0,
                        kind="max", tol=tol, active=active, units="m"),
    ]

```

## Run 11

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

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

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
