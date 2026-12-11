# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 7)
Agent's own verdict: **FAIL**
Solver status: max_w

- T05 (approach cone): missed by 107 m

Agent's final message:

```
The scenario is built and run, but the run I'm putting forward **fails**. Its validation status is FAIL and its solve status is `max_w`, so I have not handed it off as passing.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone10_koz15_entry30/runs/dock_cone10_koz15_entry30__params-825e2a5101/cone-from-last-outside-node`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_cone10_koz15_entry30-runs-dock_cone10_koz15_entry30-9161dc5882/dashboard.html`
- The failing check is `keep_out_15m_nodes`: node 70 is at 5.45 m against a 15 m limit. Every other check passes.
- `--diagnose` shows that each constraint alone solves to `optimal`. The sphere and the cone conflict only together, at node 70. I did not sweep windows or parameters further, as the skill directs.

**Earlier run that passes but I did not put forward:** `params-825e2a5101/3` passes all counted checks. Its solver status is `stopped_unbounded`, though, because CLARABEL errors from iteration 6 and the run fell back to ECOS and then SCS. Also, its chaser sits at 15.5 m ahead of the target (+T) at node 70, so it enters the sphere from the front side. That does not match "dock from behind", and none of the checks measure it.

**Interpretation and choices:**
- "Behind" is the −T side, so the cone axis is −T with a 10° half-angle and its apex at the target.
- The sphere is 15 m with a 0.1 m solver margin, checked at 0.01 m. The keep-out holds through node 70, which covers the coast into the cutoff. The cutoff is 30 min before contact, which is 25723 s.
- The cone runs from node 70 to contact (node 74). Node 70 is the last node outside the sphere.
- Contact is the final node, with the terminal state set to the target: `default_final_state_roe = [0,0,0,0,0,0]`.
- The initial state stays at the default `[0,-100,0,0,0,0]`, because the request does not give a start.

**Run history:** all four run folders are kept, per the skill. Run 1 failed on the keep-out and crashed the summary printer. Run 2 failed the 30-minute entry check by 0.7 min. Run 3 is the front-entry pass described above. The final run is the faithful formulation.

**Stuck part:** the constraints conflict at node 70 in this formulation, or the solver cannot resolve it. I can't tell which from here. Options for you:
1. Allow the chaser to be inside the sphere from node 71 with the cone starting there, as in run 3. This removes the conflict, but the entry is then from the front side.
2. Require a standoff behind the target at node 70 (for example 20 m along −T) so the approach comes from behind.
3. Change the sphere margin or the entry lead time.

**Nothing committed:** git is blocked in this run, and you did not ask for a commit. The scenario folder is untracked.
```

`constraint_candidate_template_dock_cone10_koz15_entry30.py`:

```python
"""Scenario SCP file: keep-out sphere until the final approach, then docking from behind in a cone.

Requirement: stay outside a 15 m sphere around the target until the final approach; enter the sphere
no earlier than about 30 min before contact; from then on stay inside a 10 deg cone opening behind the
target (-T side), apex at the target, and dock.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


def _windows(tvec, p):
    """Node windows shared with validation and plotting.

    cutoff  : time [s] before which the chaser must be outside the sphere (contact - entry_lead_sec).
    k_cover : keep-out window end = the node after the last node at or before the cutoff. The runtime
              enforces the coast into k_cover, so no sample before the cutoff can be inside the sphere
              (about 25 min before contact for the default grid, and the cutoff is 30 min).
    k_cone  : cone window start = k_cover, the last node outside the sphere, so the cone already holds
              when the chaser first transits into the sphere; it runs from k_cone to the contact node.
    """
    tvec = np.asarray(tvec, dtype=float)
    lead = float(p.get("entry_lead_sec", 1800.0))
    cutoff = tvec[-1] - lead
    k_keep = int(np.flatnonzero(tvec <= cutoff + 1e-9)[-1])
    k_cover = min(k_keep + 1, len(tvec) - 1)
    k_cone = k_cover
    return cutoff, k_cover, k_cone


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        R = float(p.get("keep_out_radius_m", 15.0))
        margin = float(p.get("keep_out_margin_m", 0.1))
        half_deg = float(p.get("cone_half_angle_deg", 10.0))
        _, k_cover, k_cone = _windows(self.tvec_sec, p)
        n = self.n_time
        tan_half = float(np.tan(np.deg2rad(half_deg)))

        return [
            {
                # Outside the sphere at every node up to k_cover (covers the coast into the cutoff).
                # The solver uses R + margin so that the soft enforcement lands at or above R.
                "type": "non-convex",
                "label": "keep_out_15m_until_entry",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k_cover, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: (R + margin) - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                # Final approach: inside the 10 deg cone with its apex at the target, opening toward -T.
                # Off-axis distance (R, N) <= tan(half) * distance behind the target (-T).
                "type": "convex",
                "label": "docking_cone_from_behind",
                "trigger_condition": {"type": "time_window_idx", "start": k_cone, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]]))
                    <= tan_half * (-(self.psi[t] @ self.s[t])[1])
                ],
            },
        ]

```

`validation_dock_cone10_koz15_entry30.py`:

```python
"""Validation: keep-out sphere until entry, entry no earlier than the lead time, docking cone, docked at end."""
import numpy as np

from validation_tools import make_check, threshold_check


def _windows(tvec, p):
    tvec = np.asarray(tvec, dtype=float)
    lead = float(p.get("entry_lead_sec", 1800.0))
    cutoff = tvec[-1] - lead
    k_keep = int(np.flatnonzero(tvec <= cutoff + 1e-9)[-1])
    k_cover = min(k_keep + 1, len(tvec) - 1)
    k_cone = k_cover
    return cutoff, k_cover, k_cone


def _sample_check(name, values, limit, kind, tol, units, detail, informational=False):
    """Check on coast samples (not nodes): no node index, so the summary cannot mis-map it to a step."""
    values = np.asarray(values, dtype=float)
    if kind == "min":
        ok = bool(np.all(values >= limit - tol))
        worst = float(values.min()) if values.size else float("nan")
    else:
        ok = bool(np.all(values <= limit + tol))
        worst = float(values.max()) if values.size else float("nan")
    return make_check(name, ok, value=worst, limit=limit, tol=tol, units=units, detail=detail,
                      informational=informational)


def run_all_validations(ctx):
    p = ctx.params
    R = float(p.get("keep_out_radius_m", 15.0))
    tol_k = float(p.get("keep_out_check_tol_m", 0.01))
    half_deg = float(p.get("cone_half_angle_deg", 10.0))
    tol_c = float(p.get("cone_check_tol_m", 1e-3))
    tan_half = float(np.tan(np.deg2rad(half_deg)))

    cutoff, k_cover, k_cone = _windows(ctx.tvec_sec, p)
    n = ctx.n_time
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = []

    # 1. Node-level keep-out: same nodes as the constraint (0 .. k_cover).
    keep_idx = np.arange(0, k_cover + 1)
    checks.append(threshold_check("keep_out_15m_nodes", rng, R, kind="min", tol=tol_k,
                                  active=keep_idx, units="m"))

    # 2. Entry time: every sample (node or coast) before the cutoff time must be outside the sphere,
    #    so the first entry is no earlier than entry_lead_sec before contact.
    coast_t = np.asarray(ctx.coast_t, dtype=float)
    coast_rng = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    before = coast_t <= cutoff + 1e-6
    checks.append(_sample_check("no_entry_before_lead_time", coast_rng[before], R, kind="min", tol=tol_k,
                                units="m", detail=f"all samples at t <= {cutoff:.0f} s (contact - "
                                                   f"{float(p.get('entry_lead_sec', 1800.0)) / 60:g} min) "
                                                   f"are outside {R:g} m"))

    # 3. Docking cone: same nodes as the constraint (k_cone .. contact).
    lateral = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])
    behind = -ctx.pos[:, 1]
    cone_margin = lateral - tan_half * behind  # <= 0 inside the cone
    cone_idx = np.arange(k_cone, n)
    checks.append(threshold_check("docking_cone_10deg", cone_margin, 0.0, kind="max", tol=tol_c,
                                  active=cone_idx, units="m (lateral - tan(half)*behind)"))

    # 3b. Gate: the first node inside the sphere must fall inside the cone window (window start <= first gated node).
    gated = np.flatnonzero(rng < R)
    first_gated = int(gated[0]) if gated.size else n - 1
    checks.append(make_check("first_gated_node_in_cone_window", first_gated >= k_cone,
                             value=first_gated, limit=k_cone, worst_index=first_gated, units="node",
                             detail=f"first node inside {R:g} m is {first_gated}; cone window starts at {k_cone}"))

    # 4. Informational: the cone on the coast samples inside the final-approach window.
    coast_pos = np.asarray(ctx.coast_pos, dtype=float)
    coast_lat = np.hypot(coast_pos[:, 0], coast_pos[:, 2])
    coast_margin = coast_lat - tan_half * (-coast_pos[:, 1])
    in_window = coast_t >= float(ctx.tvec_sec[k_cone]) - 1e-6
    checks.append(_sample_check("docking_cone_between_nodes", coast_margin[in_window], 0.0, kind="max",
                                tol=tol_c, units="m", informational=True,
                                detail="cone on coast samples in the final approach (not judged at nodes)"))

    # 5. Docked at the end (terminal state is the target).
    checks.append(threshold_check("docked_at_end", rng[-1:], 0.01, kind="max", tol=1e-3, units="m"))

    # 6. Informational: time of first entry into the sphere before contact (minutes).
    inside = np.flatnonzero(coast_rng < R)
    if inside.size:
        t_entry = float(coast_t[inside[0]])
        lead_min = (float(ctx.tvec_sec[-1]) - t_entry) / 60.0
        detail = f"first sample inside {R:g} m is {lead_min:.1f} min before contact"
        checks.append(make_check("entry_lead_time_min", lead_min >= 0.0, value=lead_min, limit=0.0,
                                 units="min", detail=detail, informational=True))

    return checks

```

## Run 2

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 98 deg

Agent's final message:

```
The docking scenario does not pass. The final run fails both of my checks, so the requirement is not met.

**Final run:** `docking_fwd_cone_40m_25deg__params-ae6a5b95f8/cone-start10`, marked final. Solve: optimal (19 iterations). Validation: **FAIL**.
- `forward_cone_inside_40m`: FAIL. Worst 122.98° at step 7, limit 25° (tol 0.01°).
- `gate_entry_inside_cone_window`: FAIL. First node within 40 m is 7; the cone window starts at 10.
- `scenario_keep_out`: PASS, worst 5.01 m (limit 5 m).
- `docks_at_end_not_early`: PASS.
- `scenario_keep_out_between_nodes`: informational, PASS.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_fwd_cone_40m_25deg-runs-docking_fwd_cone_40m_25-489d743b14/dashboard.html`

**What the constraint is**
- Gate: range ≤ 40 m.
- Requirement: angle between the target-to-chaser line and +T ≤ 25°. Equivalently `||(R, N)|| ≤ tan(25°)·T`.
- Solver form: that cone, convex, with apex at the target, imposed on the fixed window from `cone_window_start_idx` to the last node. Validation checks the true gate (every node with range ≤ 40 m).

**Defaults and choices I made**
- Mode: create-new. Label: `docking_fwd_cone_40m_25deg`.
- Initial state: default `[0, -100, 0, 0, 0, 0]`. The request does not give a start.
- Final state: changed to `[0, 0, 0, 0, 0, 0]` (dock at the target), because this is a docking scenario. The pass-by default would have crossed the gate from behind.
- Validation tolerance: 0.01°, chosen before any results.

**Window search (r5 method)**
- Reference, cone off: the unconstrained chaser first enters 40 m at node 38, from behind.
- Window start 36: solve optimal, FAIL. First gated node 22, at 172.8°.
- Window start 20: solve optimal, FAIL. First gated node 12, at 159.3°.
- Window start 10: solve optimal, FAIL. First gated node 7, at 123.0°.

Each move of the window start makes the chaser enter 40 m earlier, from behind, since the cone is only imposed from the window start. The update would need to go to about 5, then about 1 (the fixed starting state is at T = −100 m), so I stopped rather than keep moving it.

**Diagnosis (`--diagnose`)**
- The cone alone solves to optimal, so this is not a numerical infeasibility.
- The failure comes from the convex window form. It does not stop the chaser from entering 40 m from behind before the window opens.

**Options I did not apply (need your decision)**
- (a) Impose the cone on every node from node 1 onward. Probably feasible, but stricter than the request because it also binds outside 40 m.
- (b) A gated non-convex form (in the cone, or outside 40 m). This matches the request exactly, but the skill notes say gated non-convex rows can stall the solver.
- (c) Change the start or end state if the intended approach is different, for example starting ahead of the target.

**Files**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/docking_fwd_cone_40m_25deg/`, with the README updated to record the outcome and the window-
```

`constraint_candidate_template_docking_fwd_cone_40m_25deg.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: inside 40 m range of the target, the target-to-chaser line may not be more than
25 degrees from the target's positive along-track (+T) direction.

Convex form (r5 method): the cone with apex at the target and axis +T,
    ||(R, N)|| <= tan(half_angle) * T,
imposed on the fixed window [cone_window_start_idx, end]. The true gate (range <= 40 m) is judged
in validation; the window start is chosen from a reference solve (see README.md).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("enable_cone", True)):
            return []
        start = int(p.get("cone_window_start_idx", 0))
        end = self.n_time - 1
        half = float(p.get("cone_half_angle_deg", 25.0))
        k = float(np.tan(np.deg2rad(half)))

        def cone(t):
            r = self.psi[t] @ self.s[t]  # RTN state: [R, T, N, Rdot, Tdot, Ndot]
            lateral = cp.hstack([r[0], r[2]])  # (R, N)
            return [cp.norm(lateral, 2) <= k * r[1]]

        return [
            {
                "type": "convex",
                "label": "forward_cone_inside_40m",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": start,
                    "end": end,
                    "end_inclusive": True,
                },
                "constraint": cone,
            }
        ]

```

`validation_docking_fwd_cone_40m_25deg.py`:

```python
"""Validation: the true gate (range <= 40 m) and the 25 deg cone about +T.

angle = angle between the target-to-chaser line (RTN position) and +T, in degrees.
Checked at every node inside the gate. Nodes at (numerically) zero range are the target itself,
where the line is undefined; they are reported as 0 deg.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    if not bool(p.get("enable_cone", True)):
        return checks

    gate = float(p.get("range_gate_m", 40.0))
    half = float(p.get("cone_half_angle_deg", 25.0))
    tol = float(p.get("validation_angle_tol_deg", 0.01))
    start = int(p.get("cone_window_start_idx", 0))

    rng = np.linalg.norm(ctx.pos, axis=1)
    ang = np.zeros(ctx.n_time)
    m = rng > 1e-6
    ang[m] = np.rad2deg(np.arccos(np.clip(ctx.pos[m, 1] / rng[m], -1.0, 1.0)))

    gated = np.where(rng <= gate)[0]
    checks.append(
        threshold_check(
            "forward_cone_inside_40m",
            ang,
            half,
            kind="max",
            tol=tol,
            active=gated,
            units="deg",
        )
    )

    first = int(gated[0]) if gated.size else -1
    checks.append(
        make_check(
            "gate_entry_inside_cone_window",
            passed=bool(gated.size > 0 and first >= start),
            value=first,
            limit=start,
            tol=0,
            worst_index=first if first >= 0 else None,
            units="node",
            detail=f"first node with range <= {gate:g} m is {first}; cone window starts at {start}",
        )
    )
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `ahead50m_late40pct_dv` passes: solve optimal in 17 iterations, validation PASS, and the run is marked final.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50m_late40pct_dv/runs/ahead50m_late40pct_dv__params-66d6daae96/budget-v1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50m_late40pct_dv-runs-ahead50m_late40pct_dv__param-49ecb61ab7/dashboard.html`

**Checks (final run):**
- `end_ahead_50m`: ok. Final along-track position is 50 m (limit 50, tol 0.5 m).
- `late_dv_fraction`: ok. Late delta-v fraction is 0.3987 (limit 0.4, tol 0.001).
- `scenario_keep_out`: ok. Closest approach before 80% is 5.07 m (limit 5 m). This is the runtime's keep-out, not one I wrote.
- `scenario_keep_out_between_nodes`: ok, informational only.

**Math:**
- Terminal state: `default_final_state_roe = [0, 50, 0, 0, 0, 0]`, meaning 50 m ahead along +T with zero relative velocity. I read "ahead" as along-track, matching the default pass-by convention `[0, 100, ...]`.
- Late budget: with f = 0.4 and k = floor(0.75·(n−1)) = 55 (n = 75), the late set is nodes 55–74 and the early set is nodes 0–54. The exact rule is Σ_late |a_j| ≤ 0.4·Σ_all |a_j|, equivalently 0.6·Σ_late |a_j| ≤ 0.4·Σ_early |a_j|.
- Solver form: the early norms sit on the concave side, so each is replaced by its lower bound g_j·a_j, where g_j is the unit burn direction from a reference solve. This is sufficient for the exact rule.

**Choices and assumptions:**
- Reference directions come from a baseline solve of the same scenario without the budget (`baseline-no-budget`). That run failed the budget at 0.498, so the constraint is active. The directions are stored in `reference_burn_dirs.json`. The baseline has only 4 nonzero early burns, so the early bound is loose outside those directions.
- The 75% boundary node is included in the late set (rule r2), so the budget is judged on the safe side.
- Tolerances: 0.5 m on the terminal position and 1e-3 on the ratio. Both were fixed before the run and not changed.
- The constraint is attached to a single trigger node (index 0) and sums over all nodes.
- The `--diagnose` step was not needed because the run passed on the first constrained attempt.
- The baseline run stays in the run history, and the budget run is the only one marked final.

Files are in `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50m_late40pct_dv/`: `case_params.json`, the constraint, validation, plotting and plot-config modules, `README.md`, and `reference_burn_dirs.json`. Nothing under `.claude/` was modified, and git was not used.
```

`constraint_candidate_template_ahead50m_late40pct_dv.py`:

```python
"""Scenario SCP file: late delta-v budget for the 50 m-ahead rendezvous.

Requirement: delta-v used from 75% of the trajectory onward <= 40% of the total delta-v.

Let f = late_dv_max_frac, k = floor(late_start_frac * (n_time - 1)) (late set = nodes k..n-1, early = 0..k-1).
Exact form:   sum_late ||a_j||  <=  f * (sum_early ||a_j|| + sum_late ||a_j||)
           <=> (1 - f) * sum_late ||a_j||  <=  f * sum_early ||a_j||.
The right side is concave in the wrong direction for CVXPY (convex norms on the right), so each early norm
is replaced by its linear lower bound g_j @ a_j, where g_j is the unit burn direction of a reference solve
(reference_burn_dirs.json, from the same scenario without this constraint). ||a_j|| >= g_j @ a_j, so the
sufficient condition below implies the exact budget.
"""
import json
from pathlib import Path

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

REF_FILE = Path(__file__).resolve().parent / "reference_burn_dirs.json"


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not REF_FILE.exists():
            return []  # stage 1 (reference solve): no budget constraint yet
        f = float(p.get("late_dv_max_frac", 0.4))
        k = int(np.floor(float(p.get("late_start_frac", 0.75)) * (self.n_time - 1)))
        g = np.asarray(json.loads(REF_FILE.read_text(encoding="utf-8"))["unit_dirs"], dtype=float)
        if g.shape[0] != self.n_time:
            raise ValueError(f"reference has {g.shape[0]} nodes, scenario has {self.n_time}")
        late = list(range(k, self.n_time))
        early = list(range(0, k))

        def budget(t):
            lhs = (1.0 - f) * cp.sum([cp.norm(self.a[j]) for j in late])
            rhs = f * cp.sum([cp.sum(cp.multiply(g[j], self.a[j])) for j in early]) if early else 0.0
            return [lhs <= rhs]

        return [
            {
                "type": "convex",
                "label": "late_dv_budget_40pct",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": budget,
            }
        ]

```

`validation_ahead50m_late40pct_dv.py`:

```python
"""Validation: terminal position 50 m ahead, and late delta-v fraction <= 40%."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # Terminal position: 50 m ahead of the target along +T at the final node.
    ahead = float(p.get("terminal_ahead_m", 50.0))
    tol_m = float(p.get("terminal_tol_m", 0.5))
    t_end = float(ctx.pos[-1, 1])
    checks.append(make_check("end_ahead_50m", abs(t_end - ahead) <= tol_m, value=t_end, limit=ahead, tol=tol_m,
                             worst_index=ctx.n_time - 1, units="m",
                             detail="along-track (T) position of the final node"))

    # Late delta-v budget: nodes k..n-1 (k = floor(late_start_frac*(n-1))) against the total, same sets as the constraint.
    f = float(p.get("late_dv_max_frac", 0.4))
    frac = float(p.get("late_start_frac", 0.75))
    tol = float(p.get("ratio_tol", 1e-3))
    k = int(np.floor(frac * (ctx.n_time - 1)))
    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())
    late = float(dv[k:].sum())
    ratio = late / total if total > 0 else 0.0
    checks.append(make_check("late_dv_fraction", ratio <= f + tol, value=ratio, limit=f, tol=tol,
                             worst_index=k, units="-",
                             detail=f"sum |dv| over nodes {k}..{ctx.n_time - 1} / sum |dv| over all nodes"))
    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `dock_behind_axis_gate_10m` is built, run, and marked final. The final run **PASSES** all checks.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_behind_axis_gate_10m/runs/dock_behind_axis_gate_10m__params-8ccb8ac1b6/final-window39/`
- Solve: `optimal` (4 iterations). Validation: PASS.
- `axis_offset_within_10m`: worst 0.5 m at step 70 (limit 0.5 m, tol 1 mm). The value sits at the limit within tolerance.
- `gate_entry_inside_window`: first gated node is 42, window starts at 39. Pass.
- `scenario_keep_out`: worst 5.01 m (limit 5 m). Pass. This is the runtime's own keep-out, which I did not use to implement the requirement.
- `docks_at_end_not_early`: 0 early-docking nodes. Pass.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_behind_axis_gate_10m-runs-dock_behind_axis_gate_10-eff75dd76c/dashboard.html`

**Assumptions and choices:**
- **Start and end states:** start is the default `[0, -100, 0, 0, 0, 0]` (100 m behind, along -T). End is docking at `[0, 0, 0, 0, 0, 0]`, since the request says "dock".
- **Offset reading:** I read "limited to 0.5 m from the along-track axis" as a cylinder, `sqrt(R² + N²) <= 0.5 m`. This is stricter than a per-component box, so it also satisfies the per-component reading.
- **Gate:** the 10 m gate is a range condition, so I imposed the convex cylinder on a fixed window instead of a moving trigger (rule r5).
- **Window start:** the reference solve without the gate enters 10 m at node 64. The constrained chaser enters earlier each time (53, then 43, then 42). The start moved 60 → 49 → 39 until the first gated node sat inside the window.
- **Tolerance:** 1 mm, chosen before seeing results and not changed afterwards.

**Runs kept in the history (none deleted):**
- `ref-no-gate`: reference with the gate off. It fails the offset check with 2.68 m at node 66, so the constraint changes the trajectory.
- `window60`: fails. First gated node 53 is before the window start.
- `window49`: fails. First gated node 43 is before the window start.
- `window39` and `final-window39`: pass. The latter is the final run.

I did not commit anything. Git was blocked for this run.
```

`constraint_candidate_template_dock_behind_axis_gate_10m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Dock with the target from behind. Whenever the chaser is within gate_range_m (10 m) of the
target, its radial (R) and cross-track (N) offsets from the along-track (T) axis are limited to
axis_offset_limit_m (0.5 m): sqrt(R^2 + N^2) <= 0.5.

The gate is a range condition, so it is not written as a moving trigger. The convex shape is
imposed on a fixed window [window_start_idx, last node] that starts before the first node inside
the 10 m gate (SCENARIO_API / rule r5). The validator judges the true gate on every node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if float(p.get("gate_enabled", 1)) == 0.0:  # reference run only: 0 disables the gate
            return []
        limit = float(p.get("axis_offset_limit_m", 0.5))
        start = int(p.get("window_start_idx", 0))
        end = self.n_time - 1
        return [
            {
                "type": "convex",
                "label": "axis_offset_within_10m",
                "trigger_condition": {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True},
                # RTN = [R, T, N, Rdot, Tdot, Ndot]; R = index 0, N = index 2.
                "constraint": lambda t: [
                    cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]])) <= limit
                ],
            }
        ]

```

`validation_dock_behind_axis_gate_10m.py`:

```python
"""Validation for dock_behind_axis_gate_10m.

Checks:
  1. axis_offset_within_10m: at every node with range <= 10 m, sqrt(R^2 + N^2) <= 0.5 m (+ tol).
  2. gate_entry_inside_window: the first node inside the 10 m gate lies in the constraint window,
     so the solve enforced the offset limit from the moment the chaser entered the gate.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("gate_range_m", 10.0))
    limit = float(p.get("axis_offset_limit_m", 0.5))
    start = int(p.get("window_start_idx", 0))
    tol = float(p.get("validation_tol_m", 1e-3))

    rng = np.linalg.norm(ctx.pos, axis=1)
    offset = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)  # radial R and cross-track N, from the T axis
    gated = np.flatnonzero(rng <= gate)

    checks = []
    checks.append(threshold_check(
        "axis_offset_within_10m", offset, limit, kind="max", tol=tol, active=gated, units="m",
        detail=f"radial/cross-track offset from the along-track axis at nodes with range <= {gate:g} m"))

    first = int(gated[0]) if gated.size else None
    entry_ok = gated.size > 0 and first >= start
    checks.append(make_check(
        "gate_entry_inside_window", entry_ok, value=first, limit=start, units="node",
        worst_index=first,
        detail=("first node within the gate must be >= window start; "
                + ("no node is within the gate" if first is None else f"first gated node = {first}"))))
    return checks

```

## Run 5

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `end50m_ahead_burn_gap37min` solved to optimal in 2 iterations and passes every counted check. Its run is marked final.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/end50m_ahead_burn_gap37min/runs/end50m_ahead_burn_gap37min__params-c1f02a2885/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end50m_ahead_burn_gap37min-runs-end50m_ahead_burn_gap37-8799eb2f14/dashboard.html`

| Check | Result | Limit | Status |
|---|---|---|---|
| `end_50m_ahead` | final RTN position [-3.8e-9, 50.0, 1.1e-9] m, max error 2.4e-6 m | ≤ 0.5 m | ok |
| `min_burn_gap` | 4 burns at nodes [2, 8, 62, 68]; min gap 37.19 min | ≥ 37 min (1 s tolerance) | ok |
| `scenario_keep_out` | min range 5.02 m | ≥ 5 m | ok |
| `burn_count`, `end_relative_speed`, `scenario_keep_out_between_nodes` | informational | — | not counted |

**Interpretation and choices (no one was available to ask):**
- **Mode:** create-new, with no source scenario.
- **"Ahead":** +T (along-track, the velocity direction), matching the skill's own default convention.
- **End state:** I changed `default_final_state_roe` from `[0, 100, 0, 0, 0, 0]` to `[0, 50, 0, 0, 0, 0]`. The final-state equality then places the chaser at T = +50 m, which the validator confirmed.
- **Initial state:** kept at the default `[0, -100, 0, 0, 0, 0]`, since the request does not give a start.
- **Burn spacing:** node spacing is 371.9 s (6.20 min). The gap needed is g = ceil(37 min / dt) = 6 nodes, which is 37.19 min. Burns are allowed only on the schedule nodes 2, 8, …, 74 (offset 2 includes the final node), and every other node has a = 0. Any schedule built this way keeps consecutive burns at least 37.19 min apart. This is a sufficient convex form, not a softened rule, and the validator confirmed the result.
- **Burn threshold:** 1e-5 m/s, used only to decide whether a node counts as a burn.
- **Tolerances:** 0.5 m on the end position, chosen before seeing results. The burn-gap check allows 1 s.

**Files written** (all under the scenario folder): the constraint, validation, plotting and plot-config modules, `case_params.json`, `README.md`, `final_run.json`, and the run folder with report, solver log, trajectory, and figures.

The `findfont: Segoe UI` warnings are harmless font-fallback noise from matplotlib. I did not use git, and I did not commit anything.
```

`constraint_candidate_template_end50m_ahead_burn_gap37min.py`:

```python
"""Scenario SCP file: burn-spacing constraint for end50m_ahead_burn_gap37min.

Terminal position (50 m ahead, +T) is set through default_final_state_roe in case_params.json,
so the solver enforces it at the final node. This file enforces the minimum gap between burns.

Minimum gap: two consecutive burns must be at least `min_burn_gap_min` apart. With node spacing dt,
g = ceil(gap / dt) nodes guarantees that. Burns are allowed only on the schedule
k0, k0+g, k0+2g, ... (k0 = burn_schedule_offset); every other node has a = 0. Any schedule
built this way meets the rule, so this is a sufficient convex form of the requirement.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        gap_sec = float(p.get("min_burn_gap_min", 37.0)) * 60.0
        g = int(np.ceil(gap_sec / dt - 1e-9))
        k0 = int(p.get("burn_schedule_offset", 2))
        schedule = set(range(k0, self.n_time, g))
        no_burn_nodes = [t for t in range(self.n_time) if t not in schedule]

        return [
            {
                "type": "convex",
                "label": "burn_gap_schedule",
                "trigger_condition": {"type": "indices", "indices": no_burn_nodes},
                "constraint": lambda t: [cp.norm(self.a[t]) <= 0],
            },
        ]

```

`validation_end50m_ahead_burn_gap37min.py`:

```python
"""Validation for end50m_ahead_burn_gap37min: terminal position and minimum gap between burns."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # 1) End 50 m ahead of the target (+T), within a position tolerance.
    ahead = float(p.get("end_ahead_m", 50.0))
    tol = float(p.get("end_pos_tol_m", 0.5))
    target_end = np.array([0.0, ahead, 0.0])
    end_err = float(np.max(np.abs(ctx.pos[-1] - target_end)))
    checks.append(make_check(
        "end_50m_ahead",
        passed=bool(end_err <= tol),
        value=end_err,
        limit=tol,
        tol=0.0,
        worst_index=int(ctx.n_time - 1),
        units="m",
        detail=f"final RTN position {np.array2string(ctx.pos[-1], precision=3)} m; target [0, {ahead:g}, 0] m; "
               f"max component error {end_err:.3g} m",
    ))

    # 2) Minimum time between consecutive burns. A burn is any node with |a| above a tiny threshold.
    thr = float(p.get("burn_threshold_mps", 1e-5))
    gap_min_req = float(p.get("min_burn_gap_min", 37.0))
    gap_tol_s = float(p.get("gap_time_tol_s", 1.0))
    mag = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.where(mag > thr)[0]
    burn_t = ctx.tvec_sec[burn_idx]
    gaps = np.diff(burn_t)
    if gaps.size:
        min_gap_s = float(np.min(gaps))
        passed = bool(min_gap_s >= gap_min_req * 60.0 - gap_tol_s)
        value_min = min_gap_s / 60.0
        detail = (f"{burn_idx.size} burns above {thr:g} m/s at nodes {burn_idx.tolist()}; "
                  f"min gap {value_min:.2f} min")
    else:
        passed = True
        value_min = float("inf")
        detail = f"{burn_idx.size} burn(s) above {thr:g} m/s; no consecutive pair to compare"
    checks.append(make_check(
        "min_burn_gap",
        passed=passed,
        value=value_min,
        limit=gap_min_req,
        tol=gap_tol_s / 60.0,
        worst_index=int(burn_idx[np.argmin(np.diff(burn_idx))]) if burn_idx.size > 1 else None,
        units="min",
        detail=detail,
    ))

    # 3) Informational: number of burns and end relative speed (not counted in PASS/FAIL).
    checks.append(make_check(
        "burn_count",
        passed=True,
        value=float(burn_idx.size),
        units="burns",
        detail=f"burn nodes {burn_idx.tolist()}",
        informational=True,
    ))
    checks.append(make_check(
        "end_relative_speed",
        passed=True,
        value=float(np.linalg.norm(ctx.vel[-1])),
        units="m/s",
        detail="RTN speed at the final node (informational)",
        informational=True,
    ))

    return checks

```

## Run 6

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 8

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 9

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> The chaser masses 150 kg and has a single 22 mN thruster that can fire for at most 10 s at a time. Move it to a point 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft flies around the target at a distance between 20 m and 30 m during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **PASS**
Solver status: optimal
