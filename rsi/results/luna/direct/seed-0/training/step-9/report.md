# Report

7 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- the chaser reaches the target too early and waits there

Agent's final message:

```
Created the `cooldown_dock` scenario with a 1,200-second minimum between permitted burn nodes and a terminal target state of `[0, 0, 0, 0, 0, 0]`. I kept the required default initial state. Because burns are impulsive and the solver uses discrete nodes, I chose a conservative schedule that forces actions to zero at nodes outside the permitted slots.

The cooldown and terminal position checks passed. The final run did **not** pass overall: it reached `max_iter`, and `docks_at_end_not_early` still failed at step 72. The 2 cm preterminal standoff constraint did not resolve early docking. Diagnosis found that each constraint solves alone, while the combined case reaches `max_iter`; the cooldown schedule is binding.

The `--final` run is [cooldown_dock-b1783ac1/2](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C20/OCP Gen Results/rpod-constraint-integration/scenarios/cooldown_dock/runs/cooldown_dock-b1783ac1/2/report.json>). The skill requires a current run marked final; this run is marked final, but it remains a FAIL. Dashboard: [cooldown_dock dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C20/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/cooldown_dock-runs-cooldown_dock-b1783ac1-2/dashboard.html>).
```

`constraint_candidate_template_cooldown_dock.py`:

```python
"""Cooldown-constrained docking scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p.get("cooldown_sec", 1200.0))
        standoff = float(p.get("preterminal_standoff_m", 0.02))
        times = np.asarray(self.tvec_sec, dtype=float)
        allowed = []
        last_time = -np.inf
        for i, t_sec in enumerate(times):
            if t_sec - last_time >= cooldown - 1e-9:
                allowed.append(i)
                last_time = t_sec
        allowed = set(allowed)
        candidates = [{
            "type": "convex",
            "label": "burn_cooldown_schedule",
            "trigger_condition": "always",
            "constraint": lambda t: [] if t in allowed else [self.a[t] == 0],
        }]
        candidates.append({
            "type": "non-convex",
            "label": "preterminal_standoff",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 3, "end_inclusive": True},
            "row_func": lambda z_row, psi_row: standoff - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            "tol": 1e-3,
        })
        return candidates

```

`validation_cooldown_dock.py`:

```python
"""Independent node-level validation of cooldown burn spacing."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p.get("cooldown_sec", 1200.0))
    zero_tol = float(p.get("burn_zero_tol_mps", 1e-6))
    magnitudes = np.linalg.norm(np.asarray(ctx.a), axis=1)
    burn_nodes = np.flatnonzero(magnitudes > zero_tol)
    if len(burn_nodes) < 2:
        min_spacing = float("inf")
        passed = True
        worst = None
    else:
        spacings = np.diff(np.asarray(ctx.tvec_sec)[burn_nodes])
        k = int(np.argmin(spacings))
        min_spacing = float(spacings[k])
        worst = int(burn_nodes[k + 1])
        passed = min_spacing >= cooldown - 1e-6
    checks = [make_check(
        "burn_cooldown_spacing", passed, value=min_spacing, limit=cooldown,
        tol=1e-6, worst_index=worst, units="s",
        detail=f"burn nodes (|delta-v| > {zero_tol:g} m/s): {burn_nodes.tolist()}",
    )]
    terminal_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(make_check(
        "docks_at_target_terminal", terminal_range <= 0.01,
        value=terminal_range, limit=0.0, tol=0.01,
        worst_index=ctx.n_time - 1, units="m",
        detail="terminal RTN position relative to target",
    ))
    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 149 deg

Agent's final message:

```
Created the `chaser_forward_camera_docking` scenario. I assumed “around 60 m in” means the camera rule activates when range is **≤60 m**, including the boundary. The camera points along **+T** with a **30° half-angle**. The initial state remains the repository default; the terminal state is zero ROE because the request ends at docking.

The constraint is `sqrt(R²+N²) − tan(30°)·T ≤ 0` at every active node. The final solve **failed**: it reached `max_iter` after 50 iterations. The camera residual was **40.1455 m** at step 3, and the scenario-wide keep-out check was **4.92844 m** against a 5 m minimum. The early-docking check passed. The diagnostic found the same failures with the camera constraint alone; the baseline without scenario constraints was optimal.

The condition is implemented as a state-gated non-convex constraint, which the solver enforces softly. The final run is marked final, but it does not satisfy the requested rule.

- Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/chaser_forward_camera_docking/README.md)
- Final run: `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_forward_camera_docking/runs/chaser_forward_camera_docking-363cdac0/1`
- Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/chaser_forward_camera_docking-runs-chaser_forward_camera_docking-363cdac0-1/dashboard.html)
- Diagnostic: [diagnose.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C22/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/chaser_forward_camera_docking/diagnose.json)
```

`constraint_candidate_template_chaser_forward_camera_docking.py`:

```python
"""Forward camera field of view while the chaser is within 60 m."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["camera_activation_range_m"])
        tan_half = jnp.tan(jnp.deg2rad(float(p["camera_half_angle_deg"])))
        # Camera boresight is +T. Inside the activation sphere require the
        # position vector to lie in the forward cone: hypot(R,N) <= tan(a)*T.
        def residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            pos = rtn[:3]
            distance = jnp.linalg.norm(pos)
            cone = jnp.sqrt(pos[0]**2 + pos[2]**2 + 1e-12) - tan_half * pos[1]
            return jnp.where(distance <= radius, cone, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_camera_fov_within_60m",
            "trigger_condition": "always",
            "row_func": residual,
            "inactive_con_value": -1.0,
            "coast": False,
            "tol": float(p["camera_cone_tolerance_m"]),
        }]

```

`validation_chaser_forward_camera_docking.py`:

```python
"""Validate forward-camera cone at every node in activation range."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p = ctx.params
    pos = np.asarray(ctx.pos)
    ranges = np.linalg.norm(pos, axis=1)
    active = ranges <= float(p["camera_activation_range_m"])
    tangent = np.tan(np.deg2rad(float(p["camera_half_angle_deg"])))
    residual = np.sqrt(pos[:, 0]**2 + pos[:, 2]**2) - tangent * pos[:, 1]
    if not np.any(active):
        return [make_check("forward_camera_fov_within_60m", False, value=None, limit=0.0, tol=float(p["camera_cone_tolerance_m"]), detail="trajectory never entered camera activation range")]
    vals = residual[active]
    worst_local = int(np.argmax(vals))
    idx = int(np.flatnonzero(active)[worst_local])
    tol = float(p["camera_cone_tolerance_m"])
    return [make_check("forward_camera_fov_within_60m", bool(np.max(vals) <= tol), value=float(np.max(vals)), limit=0.0, tol=tol, worst_index=idx, units="m", detail=f"checked {int(active.sum())} nodes with range <= {float(p['camera_activation_range_m']):g} m; cone boresight +T, half-angle {float(p['camera_half_angle_deg']):g} deg")]

```

## Run 3

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
I couldn’t complete the scenario run. The skill requires a tagged baseline solve to derive the fixed directions for a convex monotonic-range schedule, followed by the constrained solve and a final run. I stopped before creating scenario files or running anything, so there is no solve status, validation summary, or dashboard to report.
```

## Run 4

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created the docking scenario. The requested condition is \(\sqrt{R^2+N^2}\le\tan(25^\circ)T\) whenever range is at most 40 m, with the target-to-chaser vector measured from the target along \(+T\). The terminal state is set to the target, and the scenario uses a baseline-derived standoff schedule through node 64 with the cone enforced from node 65.

The final run is **FAIL**: the solver returned `unbounded` at iteration 0, so it produced no trajectory and no validation checks. Diagnosis found the unconstrained baseline optimal, but the full set of constraints returned `unbounded`; individual constraints and pairs had mixed `optimal` and `max_w` results. The final run is recorded at [run report](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target_forward_cone_40m_25deg/runs/target_forward_cone_40m_25deg-89936588/1/report.json), and the [dashboard](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G07/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/target_forward_cone_40m_25deg-runs-target_forward_cone_40m_25deg-89936588-1/dashboard.html) is available.

The scenario files are [case parameters](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target_forward_cone_40m_25deg/case_params.json), [constraint implementation](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target_forward_cone_40m_25deg/constraint_candidate_template_target_forward_cone_40m_25deg.py), and [README](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G07/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/target_forward_cone_40m_25deg/README.md).
```

`constraint_candidate_template_target_forward_cone_40m_25deg.py`:

```python
"""Range-gated target-forward cone with baseline-derived convex branch schedule."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("enable_approach_constraint", True)):
            return []
        radius = float(p["activation_radius_m"])
        tangent = float(np.tan(np.deg2rad(float(p["half_angle_deg"]))))
        inactive = float(p["inactive_residual_m"])
        suffix = int(p["approach_suffix_start_idx"])
        margin = float(p["standoff_margin_m"])
        directions = np.asarray(p["standoff_directions_rtn"], dtype=float)

        def residual(z_row, psi_row):
            r = (psi_row @ z_row[:self.nx])[:3]
            transverse = jnp.sqrt(r[0] ** 2 + r[2] ** 2 + 1e-8)
            cone_residual = transverse - tangent * r[1]
            range_m = jnp.sqrt(jnp.sum(r ** 2) + 1e-8)
            return jnp.where(range_m <= radius, cone_residual, -inactive)

        def standoff(t):
            r = (self.psi[t] @ self.s[t])[:3]
            return [directions[t] @ r >= radius + margin] if t < suffix else []

        def forward_cone(t):
            r = (self.psi[t] @ self.s[t])[:3]
            return [cp.norm(r[[0, 2]], 2) <= tangent * r[1]] if t >= suffix else []

        return [
            {"type": "non-convex", "label": "target_forward_cone_inside_range",
             "trigger_condition": {"type": "always"}, "row_func": residual,
             "inactive_con_value": -inactive, "tol": 1e-3},
            {"type": "convex", "label": "baseline_derived_standoff_branch",
             "trigger_condition": {"type": "always"}, "constraint": standoff},
            {"type": "convex", "label": "baseline_derived_forward_cone_branch",
             "trigger_condition": {"type": "always"}, "constraint": forward_cone},
        ]

```

`validation_target_forward_cone_40m_25deg.py`:

```python
"""Node validation for the in-range target-forward approach cone."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["activation_radius_m"])
    half_angle = float(p["half_angle_deg"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    transverse = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    angles = np.degrees(np.arctan2(transverse, ctx.pos[:, 1]))
    active = ranges <= radius
    values = angles[active]
    worst_local = int(np.argmax(values)) if values.size else None
    worst_index = int(np.flatnonzero(active)[worst_local]) if values.size else None
    maximum = float(values[worst_local]) if values.size else 0.0
    return [make_check(
        "target_forward_cone_inside_range",
        bool(maximum <= half_angle + 0.01),
        value=maximum,
        limit=half_angle,
        tol=0.01,
        worst_index=worst_index,
        units="deg",
        detail=f"checked {int(np.count_nonzero(active))} nodes with range <= {radius:g} m, including the boundary",
    )]

```

## Run 5

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 138 deg

Agent's final message:

```
Created the `dock_ahead_cone_50m` scenario. It targets zero relative ROE at the end and enforces the range gated cone condition

\[
\|r\|\le 50\text{ m}\ \Rightarrow\ \sqrt{R^2+N^2}\le \tan(35^\circ)\,T
\]

where \(T\) is positive along track. I kept the default initial state, 100 m behind the target. The cone check uses actual range at every in range node and a 1 mm residual tolerance.

The final run is **FAIL** (`max_w`, 30 iterations). Checks from the final report:

- `forward_cone_within_50m`: **FAIL**, worst residual 35.4655 m at step 4.
- `forward_cone_within_50m_between_nodes`: **FAIL**, informational, worst residual 60.4112 at step 3.
- `scenario_keep_out_between_nodes`: **FAIL**, informational, worst value 3.67209 at step 55.
- `scenario_keep_out`: **FAIL**, range 1.39342 m at step 56; the runtime requires at least 5 m through step 59.
- `docks_at_end_not_early`: **PASS**.

The prescribed diagnosis found the cone check also fails with no scenario constraints (`optimal`, 6 iterations), and fails when the cone is the only scenario constraint (`max_w`, 30 iterations). This points to the soft range gated cone enforcement as the main issue; the combined run also violates the built in keep out. I stopped after the diagnosis rather than changing the requested geometry or activation.

- Scenario: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G21/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_ahead_cone_50m/README.md)
- Final run report: [report.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G21/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_ahead_cone_50m/runs/dock_ahead_cone_50m-ca70ded5/2/report.json)
- Dashboard: [scenario dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G21/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_ahead_cone_50m/dashboard.html)

No feasibility assumption beyond the requested values was added.
```

`constraint_candidate_template_dock_ahead_cone_50m.py`:

```python
"""Docking scenario with an in-range forward along-track cone."""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p["cone_activation_radius_m"])
        half_angle = float(p["cone_half_angle_deg"])
        tan_angle = jnp.tan(jnp.deg2rad(half_angle))

        def cone_residual(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            position = rtn[:3]
            range_m = jnp.sqrt(jnp.sum(position ** 2) + 1e-8)
            outside_cone = jnp.sqrt(position[0] ** 2 + position[2] ** 2 + 1e-8) - tan_angle * position[1]
            return jnp.where(range_m <= radius, outside_cone, -1.0)

        return [{
            "type": "non-convex",
            "label": "forward_cone_within_50m",
            "trigger_condition": "always",
            "row_func": cone_residual,
            "inactive_con_value": -1.0,
            "tol": 1e-3,
        }]

```

`validation_dock_ahead_cone_50m.py`:

```python
"""Validate the requested forward cone at every actually in-range node."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    radius = float(p["cone_activation_radius_m"])
    half_angle = np.deg2rad(float(p["cone_half_angle_deg"]))
    ranges = np.linalg.norm(ctx.pos, axis=1)
    active = ranges <= radius
    residual = np.sqrt(ctx.pos[:, 0] ** 2 + ctx.pos[:, 2] ** 2) - np.tan(half_angle) * ctx.pos[:, 1]
    checked = residual[active]
    if checked.size == 0:
        return [make_check("forward_cone_within_50m", False, detail="trajectory never enters the activation radius")]
    worst_local = int(np.argmax(checked))
    worst_step = int(np.flatnonzero(active)[worst_local])
    tol = 1e-3
    return [make_check("forward_cone_within_50m", bool(np.max(checked) <= tol),
                       value=float(np.max(checked)), limit=0.0, tol=tol, worst_index=worst_step,
                       units="m", detail=f"checked {int(active.sum())} nodes with range <= {radius:g} m")]

```

## Run 6

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
Created and ran the new `cooldown_43min_end_10m_behind` scenario. The final run is **FAIL**: the solver returned `unbounded` before producing a trajectory, so no validation checks could be evaluated.

The constraint requires every pair of burn nodes less than 2,580 seconds apart to satisfy `||aᵢ||₂ + ||aⱼ||₂ ≤ 1e-7 m/s`. The diagnostic found the cooldown constraint alone also returns `unbounded`; the baseline without scenario constraints was `optimal_inaccurate`. I made one code adjustment to emit the pairwise constraints once, but the final run remained unbounded.

Assumption: “behind” means −T, so the requested terminal ROE is `[0, −10, 0, 0, 0, 0]`; the start remains the prescribed default. The 1e-7 m/s threshold defines a numerical burn/no-burn cutoff.

- Scenario: [README.md](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G35/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/cooldown_43min_end_10m_behind/README.md)
- Final run: `.../runs/cooldown_43min_end_10m_behind-9396903a/2`
- Dashboard: [dashboard.html](/~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G35/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/cooldown_43min_end_10m_behind-runs-cooldown_43min_end_10m_behind-9396903a-2/dashboard.html)

The run was marked final.
```

`constraint_candidate_template_cooldown_43min_end_10m_behind.py`:

```python
"""Cooldown and terminal standoff constraints."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown = float(p["cooldown_sec"])
        burn_floor = float(p["burn_pair_sum_tol_mps"])
        pairs = [(i, j) for i in range(self.n_time) for j in range(i + 1, self.n_time)
                 if self.tvec_sec[j] - self.tvec_sec[i] < cooldown]

        def cooldown_constraints(t):
            # Whole-horizon pairwise rule: emit it once to avoid duplicating
            # cross-time constraints in the per-step callback expansion.
            if t != 0:
                return []
            return [cp.norm(self.a[i], 2) + cp.norm(self.a[j], 2) <= burn_floor
                    for i, j in pairs]

        return [{
            "type": "convex", "label": "thruster_cooldown",
            "trigger_condition": "always", "constraint": cooldown_constraints,
        }]

```

`validation_cooldown_43min_end_10m_behind.py`:

```python
"""Independent node-level checks for burn cooldown and terminal position."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p["cooldown_sec"])
    threshold = float(p["burn_pair_sum_tol_mps"])
    magnitudes = np.linalg.norm(ctx.a, axis=1)
    fired = np.flatnonzero(magnitudes > threshold)
    violations = [(int(i), int(j), float(ctx.tvec_sec[j] - ctx.tvec_sec[i]))
                  for k, i in enumerate(fired) for j in fired[k + 1:]
                  if ctx.tvec_sec[j] - ctx.tvec_sec[i] < cooldown]
    checks = [make_check(
        "thruster_cooldown", not violations,
        value=min((x[2] for x in violations), default=cooldown), limit=cooldown,
        tol=1e-6, units="s",
        detail=(f"violating burn-node pairs: {violations[:5]}" if violations else
                f"all burns above {threshold:g} m/s are separated by at least {cooldown:g} s"))]

    desired = np.asarray(p["default_final_state_roe"], dtype=float)
    # Independently evaluate the requested physical endpoint in RTN.
    endpoint_err = float(np.linalg.norm(ctx.rtn[-1, :3] - np.array([0.0, -10.0, 0.0])))
    checks.append(make_check("end_10m_behind", endpoint_err <= float(p["endpoint_tol_m"]),
                             value=endpoint_err, limit=0.0, tol=float(p["endpoint_tol_m"]),
                             units="m", detail="terminal RTN position error from [0, -10, 0] m"))
    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 12.3 m

Agent's final message:

```
Created [midpoint_behind_below_waypoint_passby](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_behind_below_waypoint_passby/README.md>) and marked its run final.

I interpreted “behind” as −T and “below” as −N, with zero radial offset. At the midpoint node (step 37), the chaser must be within 1 m of `[R,T,N] = [0,−20,−10] m`. The pass-by endpoint is `[0,100,0,0,0,0]` in ROE; the default initial state and scenario-wide keep-out remain in place.

**Result:** solve `optimal` (1 iteration), validation `PASS`.

- `midpoint_waypoint_distance`: 1 m at step 37; limit 1 m, tolerance 0.001 m — pass.
- `scenario_keep_out`: worst range 11.5392 m at step 46; minimum 5 m through step 59 — pass.
- `scenario_keep_out_between_nodes`: worst function value −6.10574 — informational, pass.

Run folder: `.../scenarios/midpoint_behind_below_waypoint_passby/runs/midpoint_behind_below_waypoint_passby-4c559c17/1`

Dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/midpoint_behind_below_waypoint_passby-runs-midpoint_behind_below_wayp-9074fc3229/dashboard.html>)
```

`constraint_candidate_template_midpoint_behind_below_waypoint_passby.py`:

```python
"""SCP constraints for midpoint waypoint pass-by."""
import cvxpy as cp
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        target = [float(v) for v in p["waypoint_rtn_m"]]
        radius = float(p["waypoint_radius_m"])
        midpoint_fraction = float(p["midpoint_fraction"])

        def at_midpoint(t):
            midpoint_idx = int(round(midpoint_fraction * (self.n_time - 1)))
            if t != midpoint_idx:
                return []
            position = (self.psi[t] @ self.s[t])[:3]
            return [cp.norm(position - target, 2) <= radius]

        return [{
            "type": "convex",
            "label": "midpoint_waypoint_within_radius",
            "trigger_condition": lambda time, n_time: time == int(round(midpoint_fraction * (n_time - 1))),
            "constraint": at_midpoint,
        }]

```

`validation_midpoint_behind_below_waypoint_passby.py`:

```python
"""Independent validation of the midpoint waypoint requirement."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    idx = int(round(float(p["midpoint_fraction"]) * (ctx.n_time - 1)))
    waypoint = np.asarray(p["waypoint_rtn_m"], dtype=float)
    radius = float(p["waypoint_radius_m"])
    distance = np.linalg.norm(ctx.pos - waypoint[None, :], axis=1)
    active = np.zeros(ctx.n_time, dtype=bool)
    active[idx] = True
    return [threshold_check("midpoint_waypoint_distance", distance, radius,
                            kind="max", tol=1e-3, active=active, units="m")]

```

## Run 8

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new scenario. It **passes**: the chaser finishes at RTN position approximately `[0, 50, 0]` m, and the shortest gap between nonzero burns is **1,115.79 s** (18 min 35.79 s).

I interpreted “50 m ahead” as +50 m along-track, with zero radial and normal offset. The initial state remains the documented default. Since burns occur at discrete nodes, the scenario schedules eligible burn nodes at least 1,080 s apart and constrains intervening actions to zero.

**Checks**

- `burn_gap_at_least_18min`: PASS — 1,115.79 s minimum; burn nodes `[0, 9, 12, 63, 72]`.
- `terminal_position_50m_ahead`: PASS — 1.12×10⁻⁶ m position error.
- `scenario_keep_out`: PASS — minimum 5.16558 m at step 49.
- `scenario_keep_out_between_nodes`: PASS, informational — worst value −1.43051×10⁻⁵.

The run is marked final. Scenario files are in [the scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G33/OCP Gen Results/rpod-constraint-integration/scenarios/chaser_50m_ahead_18min_burn_gap/>). The [final run](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G33/OCP Gen Results/rpod-constraint-integration/scenarios/chaser_50m_ahead_18min_burn_gap/runs/chaser_50m_ahead_18min_burn_gap-030d0373/1/>) and [dashboard](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G33/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/chaser_50m_ahead_18min_burn_gap-runs-chaser_50m_ahead_18min_burn_gap-030d0373-1/dashboard.html>) are available here.
```

`constraint_candidate_template_chaser_50m_ahead_18min_burn_gap.py`:

```python
"""Constraints for the 50 m ahead, separated-burn scenario."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p["min_burn_gap_sec"])
        min_gap = int(np.ceil(min_gap_sec / np.min(np.diff(np.asarray(self.tvec_sec, dtype=float)))))
        allowed = set(range(0, self.n_time, min_gap))
        allowed.add(self.n_time - 1)

        def scheduled_burns(t):
            return [] if t in allowed else [self.a[t] == np.zeros(3)]

        return [{
            "type": "convex",
            "label": "burns_at_least_18min_apart",
            "constraint": scheduled_burns,
        }]

```

`validation_chaser_50m_ahead_18min_burn_gap.py`:

```python
"""Independent checks of the scheduled burn gap and terminal separation."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    gap = float(p["min_burn_gap_sec"])
    burn_tol = float(p["burn_zero_tol_mps"])
    burn_nodes = np.flatnonzero(np.linalg.norm(ctx.a, axis=1) > burn_tol)
    if len(burn_nodes) >= 2:
        intervals = np.diff(ctx.tvec_sec[burn_nodes])
        worst = int(np.argmin(intervals))
        min_interval = float(intervals[worst])
        passed = min_interval >= gap - 1e-6
        idx = int(burn_nodes[worst + 1])
    else:
        min_interval, passed, idx = float("inf"), True, None
    checks = [make_check("burn_gap_at_least_18min", passed, value=min_interval,
                         limit=gap, tol=1e-6, worst_index=idx, units="s",
                         detail=f"nonzero burn nodes={burn_nodes.tolist()}; zero threshold={burn_tol:g} m/s")]

    target_t = float(p["target_terminal_T_m"])
    pos_error = float(np.linalg.norm(ctx.pos[-1] - np.array([0.0, target_t, 0.0])))
    checks.append(make_check("terminal_position_50m_ahead", pos_error <= float(p["terminal_position_tol_m"]),
                             value=pos_error, limit=0.0, tol=float(p["terminal_position_tol_m"]),
                             worst_index=ctx.n_time - 1, units="m",
                             detail=f"terminal RTN position={ctx.pos[-1].tolist()} m; required [0, {target_t:g}, 0] m"))
    return checks

```

## Run 9

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the `terminal_50m_late_dv40` scenario. It ends 50 m ahead along-track and limits delta-v used from the 75% point onward to 40% of total. The final-quarter boundary is node 56 of 75, computed from the trajectory time grid. I kept the default initial state and used `[0, 50, 0, 0, 0, 0]` as the terminal state.

The SCP enforces a conservative convex form of the delta-v share constraint using early-burn directions from a tagged baseline. Validation checks the requested share against actual burn magnitudes.

**Final run:** optimal, validation PASS.

- `terminal_50m_ahead`: PASS — terminal position error `5.76217e-07 m` (tolerance `0.05 m`).
- `late_delta_v_share`: PASS — `0.399654` (limit `0.40`); late delta-v `0.00163014771 m/s`, total `0.00407889686 m/s`.
- `scenario_keep_out`: PASS — minimum `5.08773 m` (limit `5 m`).
- `scenario_keep_out_between_nodes`: informational — worst `-0.000470161`, satisfied.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G32/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/terminal_50m_late_dv40/README.md) and [case_params.json](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G32/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/terminal_50m_late_dv40/case_params.json). The final run is under `.../runs/terminal_50m_late_dv40-9364635f/2`; dashboard: [dashboard.html](~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-G32/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/terminal_50m_late_dv40-runs-terminal_50m_late_dv40-9364635f-2/dashboard.html).
```

`constraint_candidate_template_terminal_50m_late_dv40.py`:

```python
"""Late trajectory delta-v share constraint."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np
from .scenario_base import ScenarioSCP

class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start = int(p["late_dv_start_idx"])
        share = float(p["late_dv_share_max"])
        directions = np.asarray(p["late_dv_directions"], dtype=float)
        ratio = share / (1.0 - share)
        def total_share_constraint(t):
            if t != 0:
                return []
            late = cp.sum([cp.norm(self.a[i], 2) for i in range(start, self.n_time)])
            early_projected = cp.sum([directions[i] @ self.a[i] for i in range(start)])
            return [late <= ratio * early_projected]
        return [{
            "type": "convex",
            "label": "late_delta_v_share",
            "trigger_condition": {"type": "indices", "indices": [0]},
            "constraint": total_share_constraint,
        }]

```

`validation_terminal_50m_late_dv40.py`:

```python
"""Independent physical validation of endpoint and late delta-v share."""
import numpy as np
from validation_tools import make_check

def run_all_validations(ctx):
    p=ctx.params
    checks=[]
    expected=np.asarray(p["default_final_state_roe"],dtype=float)
    actual=np.asarray(ctx.rtn[-1,:3],dtype=float)
    # RTN terminal condition is along-track 50 m ahead; radial and normal offsets are zero.
    target=np.array([0.0, float(expected[1]), 0.0])
    err=float(np.linalg.norm(actual-target))
    checks.append(make_check("terminal_50m_ahead", err <= 0.05, value=err, limit=0.0, tol=0.05,
                             worst_index=ctx.n_time-1, units="m", detail="3D terminal RTN position error"))
    start=int(p["late_dv_start_idx"]); share=float(p["late_dv_share_max"])
    mags=np.linalg.norm(np.asarray(ctx.a,dtype=float),axis=1)
    total=float(np.sum(mags)); late=float(np.sum(mags[start:]))
    fraction=late/total if total>1e-12 else float("inf")
    checks.append(make_check("late_delta_v_share", fraction <= share+1e-4, value=fraction, limit=share, tol=1e-4,
                             worst_index=start, units="fraction",
                             detail=f"late delta-v {late:.9g} m/s / total delta-v {total:.9g} m/s; start node {start}"))
    return checks

```

## Run 10

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

Agent's final message:

```
Created and ran the `tumbling_behind_15m` scenario. The final run **passed** with solver status `converged_stagnation` (13 iterations).

The scenario models the appendage sweep as a 15 m target-centered sphere. It requires the chaser to stay outside that sphere until 1,800 seconds before terminal time, then approach inside a 10° cone along \(-T\) and dock at the target. I interpreted “behind” as negative along-track, and “about half an hour” as exactly 1,800 seconds. The initial state remains the default \([0,-100,0,0,0,0]\); the terminal state is \([0,0,0,0,0,0]\) to require docking.

**Checks printed by the final run:**

- `outside_swept_sphere_until_30min`: passed; worst range 15 m at step 69 (25,663 s), limit 15 m, tolerance 0.001 m.
- `behind_approach_cone_residual`: passed; worst residual \(7.00126\times10^{-7}\) m, limit 0, tolerance 0.001 m.
- `outside_swept_sphere_until_30min_between_nodes`: passed, informational; worst value \(-1.90735\times10^{-6}\).
- `scenario_keep_out_between_nodes`: passed, informational; worst value \(-20.7958\).
- `scenario_keep_out`: passed; worst range 25.7447 m, limit 5 m.
- `docks_at_end_not_early`: passed; no early-docking nodes.

Scenario files are in [the scenario folder](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_behind_15m/>). The final run is [here](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C19/OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_behind_15m/runs/tumbling_behind_15m-aac91f19/1/>); dashboard: [dashboard.html](</~/rpod-wt/si-gpt-6-luna-full_skill-train_split_v1_no_gate_one_rule-s0-9-batch-C19/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/tumbling_behind_15m-runs-tumbling_behind_15m-aac91f19-1/dashboard.html>).
```

`constraint_candidate_template_tumbling_behind_15m.py`:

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
        radius = float(p["swept_radius_m"])
        entry_lead = float(p["entry_lead_sec"])
        half_angle = np.deg2rad(float(p["approach_half_angle_deg"]))
        entry_time = float(self.tvec_sec[-1]) - entry_lead
        return [
            {
                "type": "non-convex",
                "label": "outside_swept_sphere_until_30min",
                "trigger_condition": lambda time_sec: time_sec < entry_time,
                "row_func": lambda z_row, psi_row: radius - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8
                ),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_approach_cone",
                "trigger_condition": {"type": "time_window_sec", "start_sec": entry_time,
                                      "end_sec": float(self.tvec_sec[-1]), "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[[0, 2]]) <=
                    np.tan(half_angle) * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
        ]

```

`validation_tumbling_behind_15m.py`:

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

    entry_time = float(ctx.tvec_sec[-1]) - float(p["entry_lead_sec"])
    early = np.flatnonzero(ctx.tvec_sec < entry_time)
    checks.append(threshold_check("outside_swept_sphere_until_30min",
                                  np.linalg.norm(ctx.pos, axis=1), float(p["swept_radius_m"]),
                                  kind="min", tol=1e-3, active=early, units="m"))
    approach = np.flatnonzero(ctx.tvec_sec >= entry_time)
    lateral = np.linalg.norm(ctx.pos[approach][:, [0, 2]], axis=1)
    axis = -ctx.pos[approach, 1]
    cone_residual = lateral - np.tan(np.deg2rad(float(p["approach_half_angle_deg"]))) * axis
    checks.append(threshold_check("behind_approach_cone_residual", cone_residual, 0.0,
                                  kind="max", tol=1e-3, active=np.arange(len(approach)), units="m"))

    return checks

```

## Run 11

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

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

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
