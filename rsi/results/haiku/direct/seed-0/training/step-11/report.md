# Report

3 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario did not pass. The requested 1/3 late delta-v budget makes the solve fail, and I stopped there as the skill's rules require.

**What I built:** a new scenario, `reach_50m_ahead_late_dv_third`, under `OCP Gen Results/rpod-constraint-integration/scenarios/`. The interpretation I took:
- **Terminal state:** `[0, 50, 0, 0, 0, 0]` (50 m ahead along-track), following the default's "about 100 m ahead" convention. The start stays at the default `[0, -100, 0, 0, 0, 0]`.
- **Midpoint:** node 37 of 75 nodes, so the budget covers nodes 37..74 inclusive.
- **Budget:** sum of late delta-v ≤ 1/3 of total delta-v, checked on the true ratio with a 0.001 tolerance.
- **Solver cap:** the reference run's total D = 0.00384066 (no budget), capped at `0.99 · (1/3) · D` as a convex constraint. The 1% margin is my choice.

**Results:**
- **Reference run** (no budget constraint, `reference-no-dv-budget`): solves to `optimal`, but its late share is 0.498, so the budget binds and the requirement is not met as written. Terminal and initial states are met.
- **Budget-capped run** (`budget-cap-v1`): CLARABEL and ECOS both failed, then SCS returned `unbounded` at iteration 0. It produced no trajectory and no checks.
- **`--diagnose`:** the budget constraint alone is reported as infeasible or unbounded. The baseline fails only `late_dv_share`.

I marked the capped run as the final run (validation FAIL, solve unbounded). I did not tune the cap, the margin, the midpoint, or the share.

**Open question:** a fuel-minimizing problem with bounded thrust should not be truly unbounded, so this may be a trust-region or numerical issue in the runtime rather than true infeasibility. I did not separate those. Relaxing the 1/3 share is the obvious next decision for you; I did not test any alternative share value.

Nothing was committed, and git was not used.
```

`constraint_candidate_template_reach_50m_ahead_late_dv_third.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: reach 50 m ahead of the target, spending no more than roughly a third of the total
delta-v after the midpoint (rule r1 of the skill: a reference run supplies the total delta-v D,
and the late window is capped by share * D, with a small stated solver margin).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def late_start_index(n_time, p):
    """First node of the 'after the midpoint' window, closed at both ends (rule r2)."""
    return int(round(float(p.get("late_dv_start_frac", 0.5)) * (n_time - 1)))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Reference run (no share constraint yet): the total delta-v D is not known, so no cap.
        ref_total = p.get("reference_total_dv_mps")
        if ref_total is None:
            return []

        k0 = late_start_index(self.n_time, p)
        share = float(p.get("late_dv_share_limit", 1.0 / 3.0))
        margin = float(p.get("late_dv_solver_margin", 0.01))
        # Cap = (1 - margin) * share * D. Total delta-v >= D (fuel-optimal reference), so the true
        # ratio late / total <= late / D <= share.
        cap = (1.0 - margin) * share * float(ref_total)
        late_nodes = list(range(k0, self.n_time))

        return [
            {
                "type": "convex",
                "label": "late_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [k0]},
                "constraint": lambda t: [cp.sum([cp.norm(self.a[i]) for i in late_nodes]) <= cap],
            }
        ]

```

`validation_reach_50m_ahead_late_dv_third.py`:

```python
"""Validation for reach_50m_ahead_late_dv_third: the requirement as written, on the final trajectory."""
import numpy as np

from validation_tools import make_check


def _late_start_index(n_time, p):
    return int(round(float(p.get("late_dv_start_frac", 0.5)) * (n_time - 1)))


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # Delta-v share after the midpoint, over the total, on the nodes (closed window, rule r2).
    k0 = _late_start_index(ctx.n_time, p)
    share = float(p.get("late_dv_share_limit", 1.0 / 3.0))
    tol = float(p.get("late_dv_check_tol", 1e-3))
    norms = np.linalg.norm(ctx.a, axis=1)
    total = float(norms.sum())
    late = float(norms[k0:].sum())
    ratio = late / total if total > 0 else 0.0
    checks.append(make_check(
        "late_dv_share", ratio <= share + tol, value=ratio, limit=share, tol=tol, worst_index=k0,
        units="fraction",
        detail=f"sum ||a|| over nodes {k0}..{ctx.n_time - 1} divided by sum ||a|| over all nodes "
               f"(total {total:.4g} m/s, after midpoint {late:.4g} m/s)",
    ))

    # The trajectory starts and ends at the requested states (ROE in m).
    tol_state = float(p.get("state_check_tol_m", 0.05))
    init = np.asarray(p["initial_state_roe"], dtype=float)
    final = np.asarray(p["default_final_state_roe"], dtype=float)
    err0 = float(np.max(np.abs(ctx.s[0] - init)))
    errf = float(np.max(np.abs(ctx.s[-1] - final)))
    checks.append(make_check(
        "starts_at_initial_state", err0 <= tol_state, value=err0, limit=0.0, tol=tol_state, worst_index=0,
        units="m", detail="max abs ROE error at the first node against initial_state_roe",
    ))
    checks.append(make_check(
        "reaches_50m_ahead", errf <= tol_state, value=errf, limit=0.0, tol=tol_state, worst_index=ctx.n_time - 1,
        units="m", detail="max abs ROE error at the last node against default_final_state_roe (along-track 50 m)",
    ))

    # Informational: along-track position at the end, in RTN, for the record.
    t_end = float(ctx.rtn[-1, 1])
    checks.append(make_check(
        "end_along_track", True, value=t_end, limit=50.0, tol=None, worst_index=ctx.n_time - 1, units="m",
        detail="informational: RTN T (along-track) of the final node, m (requirement 50 m ahead)",
        informational=True,
    ))
    checks.append(make_check(
        "total_dv", True, value=total, limit=None, tol=None, worst_index=None, units="m/s",
        detail="informational: total delta-v sum ||a|| over all nodes",
        informational=True,
    ))
    return checks

```

## Run 2

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 78 deg

Agent's final message:

```
The scenario `dock_cone12_within20m` runs and docks, but **validation FAILS** on the cone requirement. The final run solves to optimal, and the failure comes from the constant-bound form the skill's rules require, not from a validator bug.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone12_within20m/runs/dock_cone12_within20m-5d3d9b87/t-d1ab41/` (marked final; dashboard under `OCP Gen Results/rpod-constraint-integration/dashboards/`)

Checks as printed:
- `start_state_roe`: ok (1.1e-9 m)
- `docked_at_end_position`: ok (2.6e-6 m, limit 1 cm)
- `docked_at_end_velocity`: ok (1.3e-12 m/s, limit 1 mm/s)
- **`cone_within_20m`: FAIL**, worst 1.13 m at step 66 (limit 0, tol 1 mm), 25 nodes within 20 m
- `first_in_gate_not_before_start`: ok (first gate node 50, k0 = 49)
- `pre_entry_guard_axial`: ok (min 23.07 m, limit 20 m)
- `scenario_keep_out`: ok (min 9.51 m, limit 5 m)
- `docks_at_end_not_early`: ok

**Why the cone check fails:** The skill's rule r8 forbids a constraint whose bound vanishes at zero range, so a cone with its apex at the target can't be written in a docking scenario. I enforced a constant-bound cylinder instead: off-axis ≤ tan(12°)·20 m = 4.25 m, plus −T ≥ 0, from node 49 to the end. Near the target that cylinder is looser than the cone. Nodes 63–72 (0–7 m behind, 0.04–1.9 m off-axis) pass the cylinder but break the cone, with the worst excess at step 66.

**Choices I made:**
- **Final state:** docking `[0,0,0,0,0,0]` instead of the pass-by default, because the request says to dock.
- **Reference run:** an unconstrained run (`ref-unconstrained`, not final) entered the 20 m gate at node 52.
- **Enforced start:** k0 = 49, three nodes (about 19 min) earlier than the reference entry, per rule r9.
- **Pre-entry guard:** −T ≥ 20 m before node 49, which keeps the chaser outside the gate.

**Not done:** I did not run `--diagnose`, because the solve is optimal and the failure is validation, not infeasibility. Nothing is committed.

**Options for you:** the true cone (second-order constraint on the gate nodes) would likely pass, but it breaks rule r8 and risks the degenerate final-node solve the rule warns about. Making the cylinder tighter by hand would be tuning to pass. I did not do either without your approval.
```

`constraint_candidate_template_dock_cone12_within20m.py`:

```python
"""Scenario SCP file: constraints for dock_cone12_within20m.

Requirement: dock with the target; whenever the chaser is within 20 m of the target it must stay
inside a 12 degree cone behind the target (cone axis -T, apex at the target).

The cone itself has a bound that vanishes at zero range, which is not allowed in a docking scenario
(SKILL.md rule r8). So the solver enforces constant-bound forms from an entry start node k0 onward:
  - before k0: the chaser stays outside the 20 m gate by a half-space guard (-T >= 20 m), which
    implies range >= 20 m (rule r9b);
  - from k0 to the end (final nodes included): off-axis norm sqrt(R^2 + N^2) <= tan(12 deg) * 20 m
    and -T >= 0 (behind the target).
The requested cone is checked on the nodes actually within 20 m in validation.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("cone_enabled", True)):
            return []

        gate = float(p.get("gate_range_m", 20.0))
        half_deg = float(p.get("cone_half_angle_deg", 12.0))
        k0 = int(p.get("gate_entry_start_idx", 0))
        pre_axial = float(p.get("pre_entry_axial_m", gate))
        c_off = float(np.tan(np.deg2rad(half_deg))) * gate  # plain off-axis limit at the gate edge
        last = self.n_time - 1

        cands = []
        if k0 > 0:
            # Before k0: keep the chaser beyond the gate. -T >= 20 m implies range >= 20 m.
            cands.append({
                "type": "convex",
                "label": "pre_entry_outside_gate",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[1] >= pre_axial],
            })

        # From k0 to the end: constant-bound cylinder inside the cone's behind half-space.
        cands.append({
            "type": "convex",
            "label": "cone_enforced_from_entry",
            "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True},
            "constraint": lambda t: [
                cp.norm(cp.hstack([(self.psi[t] @ self.s[t])[0], (self.psi[t] @ self.s[t])[2]])) <= c_off,
                -(self.psi[t] @ self.s[t])[1] >= 0.0,
            ],
        })
        return cands

```

`validation_dock_cone12_within20m.py`:

```python
"""Validation for dock_cone12_within20m.

Checks (all on the nodes):
  - cone_within_20m: the ORIGINAL requirement. On every node with range <= 20 m, the off-axis norm
    sqrt(R^2 + N^2) must be <= tan(12 deg) * (-T), i.e. inside the cone behind the target.
  - first_in_gate_not_before_start: the first node within 20 m is >= the enforced start node k0 (r9).
  - pre_entry_guard: before k0 the chaser is at -T >= 20 m (the guard that keeps it outside the gate).
  - start_state / docking: the first node equals the start ROE; the final node is at the target
    (position and velocity within tolerance).
Tolerances were fixed before the results were seen (see case_params.json).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # Start and docking consistency (guards against an inaccurate solve, rule r3).
    s0_target = np.asarray(p.get("initial_state_roe", [0.0, -100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    s0_err = float(np.max(np.abs(ctx.s[0] - s0_target)))
    checks.append(make_check("start_state_roe", s0_err <= 1e-3, value=s0_err, limit=0.0, tol=1e-3,
                             worst_index=0, units="m"))

    pos_tol = float(p.get("pos_tol_m", 0.01))
    vel_tol = float(p.get("vel_tol_mps", 0.001))
    end_pos = float(np.linalg.norm(ctx.pos[-1]))
    end_vel = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("docked_at_end_position", end_pos <= pos_tol, value=end_pos, limit=0.0, tol=pos_tol,
                             worst_index=ctx.n_time - 1, units="m"))
    checks.append(make_check("docked_at_end_velocity", end_vel <= vel_tol, value=end_vel, limit=0.0, tol=vel_tol,
                             worst_index=ctx.n_time - 1, units="m/s"))

    if not bool(p.get("cone_enabled", True)):
        return checks

    gate = float(p.get("gate_range_m", 20.0))
    half_deg = float(p.get("cone_half_angle_deg", 12.0))
    tol = float(p.get("cone_tol_m", 1e-3))
    k0 = int(p.get("gate_entry_start_idx", 0))
    pre_axial = float(p.get("pre_entry_axial_m", gate))
    tan_h = float(np.tan(np.deg2rad(half_deg)))

    rng = np.linalg.norm(ctx.pos, axis=1)
    in_gate = np.flatnonzero(rng <= gate)
    axial = -ctx.rtn[:, 1]                      # distance behind the target along -T
    off_axis = np.hypot(ctx.rtn[:, 0], ctx.rtn[:, 2])  # R, N components
    cone_excess = off_axis - tan_h * axial      # <= 0 means inside the cone

    # Original requirement, on the nodes actually within 20 m.
    checks.append(threshold_check("cone_within_20m", cone_excess, 0.0, kind="max", tol=tol, active=in_gate,
                                  units="m", detail=f"nodes within {gate:g} m: {in_gate.size}"))

    # Enforced start node is not later than the first node inside the gate (rule r9).
    if in_gate.size:
        first_in = int(in_gate[0])
        checks.append(make_check("first_in_gate_not_before_start", first_in >= k0, value=first_in, limit=k0,
                                 tol=0, worst_index=first_in, units="node"))

    # Guard before the enforced start: beyond the gate.
    if k0 > 0:
        checks.append(threshold_check("pre_entry_guard_axial", -ctx.rtn[:, 1], pre_axial, kind="min", tol=1e-3,
                                      active=np.arange(0, k0), units="m"))

    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario does not pass. The solver returns `unbounded` on the current version, so there is no trajectory to check. I stopped after the two fix rounds and the diagnosis, as the workflow requires.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/radial_below_dock_cone10/`. This is a new folder (the `scenarios/` folder did not exist before), so no existing scenario was touched.

**Constraints (RTN, target at origin; "below" = −R; window = nodes k0..N with k0 = round(0.75·(n_time−1)), N = n_time−1):**
1. `radial_below_cone` (convex): `‖(T,N)‖ ≤ tan(10°)·(−R)`. Enforced on nodes k0..N−1; the check still covers k0..N.
2. `standoff_below_at_start` (convex): `−R ≥ 30 m` at node k0.
3. `closing_monotone` (convex): `R[t+1] ≥ R[t]` for t in k0..N−1, so the distance below the target never grows.
4. `closing_ramp` (convex): `−R[t] ≥ 30·(N−t)/(N−k0)` for t in k0..N−1. This ramp is my interpretation of "closes in gradually and reaches the target only at the end."

**Defaults and assumptions:**
- Initial state is the default `[0, −100, 0, 0, 0, 0]`.
- Final state is `[0, 0, 0, 0, 0, 0]` (docking), since the prompt asks to dock.
- `cone_half_angle_deg = 10`, `window_start_frac = 0.75`, `standoff_m = 30` are in `case_params.json`.
- Tolerance is 1e-3 m (1e-3 m/s for end velocity), chosen before any results.

**Run history:**
1. `fb589711/1` (constraints 1–3 only): solver `max_w`, validation FAIL. The cone, standoff, monotone and end-position/velocity checks all passed, but `docks_at_end_not_early` failed: the chaser reached the target at step 67 and waited there. This is why the ramp was added.
2. `fb589711/t-05ba94` (with the ramp): solver `unbounded` at 0 iterations.
3. `fb589711/t-49e182` (cone moved to nodes k0..N−1): still `unbounded`. This is the run marked final (`final_run.json`), with validation FAIL and no checks returned.

**Diagnosis (`--diagnose`):** the baseline with no scenario constraints solves (6 iterations), and each of the three constraints is feasible alone. `closing_ramp` alone is `unbounded` at 0 iterations, and removing it alone gives `max_w` with only `closing_ramp` failing. So the ramp is the conflicting constraint. The likely cause is that the ramp requires the chaser to be about 1.6 m below the target at the last-but-one node (30/19 m) and then reach the target in one coast, which the solver does not handle. I did not verify that cause beyond the diagnosis.

**Options (not applied):**
- Replace the ramp with a schedule that reaches the target only at the end without the 1.6 m step at N−1, for example a ramp that ends at zero at node N−2 is not allowed (it would dock early), so a different end-phase form is needed.
- Drop the ramp and accept early docking, which requires `allow_early_docking` and contradicts "reaches the target only at the end."
- Relax the requirement to allow a standoff at the final node, which changes the requested docking.

I did not sweep ramp shapes or windows to get a pass, as the workflow
```

`constraint_candidate_template_radial_below_dock_cone10.py`:

```python
"""Scenario SCP file: radial-below approach cone and docking.

Constraints (RTN, target at origin; R radial, T along-track, N orbit normal):
  1. radial_below_cone:  ||(T, N)|| <= tan(10 deg) * (-R)   for nodes k0..N   (convex, apex at target)
  2. standoff_at_start:  -R >= 30 m                          at node k0       (convex)
  3. closing_monotone:   R[t+1] >= R[t]                      for t in k0..N-1 (convex; -R never grows)
where k0 = round(0.75 * (n_time - 1)) and N = n_time - 1 (inclusive last quarter).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        last = n - 1
        half_deg = float(p.get("cone_half_angle_deg", 10.0))
        tan_half = float(np.tan(np.deg2rad(half_deg)))
        standoff = float(p.get("standoff_m", 30.0))
        k0 = int(round(float(p.get("window_start_frac", 0.75)) * last))

        return [
            {
                "type": "convex",
                "label": "radial_below_cone",
                # Nodes k0..N-1: the target itself (node N) lies in the cone trivially, and a cone bound
                # that is zero at the apex makes the SOC subproblem degenerate (solver 'unbounded').
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3]) <= tan_half * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                "type": "convex",
                "label": "standoff_below_at_start",
                "trigger_condition": {"type": "indices", "indices": [k0]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= standoff],
            },
            {
                "type": "convex",
                "label": "closing_monotone",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last - 1, "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t + 1] @ self.s[t + 1])[0] >= (self.psi[t] @ self.s[t])[0]],
            },
            {
                # Closing ramp: -R[t] >= standoff * (N - t) / (N - k0) for t in k0..N-1. It falls linearly
                # from the standoff at k0 to 0 at the last node, so the chaser cannot reach the target
                # before the end (no early docking), and the closing is spread over the window.
                "type": "convex",
                "label": "closing_ramp",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    -(self.psi[t] @ self.s[t])[0] >= standoff * (last - t) / float(last - k0)
                ],
            },
        ]

```

`validation_radial_below_dock_cone10.py`:

```python
"""Validation: one check per requested constraint, on the nodes of the final-quarter window."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    last = n - 1
    half_deg = float(p.get("cone_half_angle_deg", 10.0))
    tan_half = float(np.tan(np.deg2rad(half_deg)))
    standoff = float(p.get("standoff_m", 30.0))
    k0 = int(round(float(p.get("window_start_frac", 0.75)) * last))
    tol = 1e-3  # m (position), chosen once before results
    tol_vel = 1e-3  # m/s

    R = ctx.pos[:, 0]
    T = ctx.pos[:, 1]
    N = ctx.pos[:, 2]
    window = np.arange(k0, last + 1)

    checks = []

    # 1. Cone: off-axis distance (T, N) <= tan(half) * (-R) on every node of the window.
    cone_excess = np.hypot(T, N) - tan_half * (-R)
    checks.append(threshold_check(
        "radial_below_cone_10deg", cone_excess, 0.0, kind="max", tol=tol, active=window, units="m",
        detail="value = |(T,N)| - tan(10 deg)*(-R) over nodes k0..N"))

    # 2. Standoff: chaser at least 30 m below the target (-R >= 30 m) at the window start.
    checks.append(threshold_check(
        "standoff_below_at_start", -R, standoff, kind="min", tol=tol, active=[k0], units="m",
        detail=f"-R at node k0={k0}"))

    # 3. Gradual closing: -R never increases over the window (R[t+1] - R[t] >= 0).
    dR = np.full(n, np.nan)
    dR[k0:last] = R[k0 + 1:last + 1] - R[k0:last]
    checks.append(threshold_check(
        "closing_monotone", dR, 0.0, kind="min", tol=tol, active=np.arange(k0, last), units="m",
        detail="step change of R over the window (must be >= 0)"))

    # 4. Closing ramp: -R >= standoff * (N - t) / (N - k0) on nodes k0..N-1 (no early arrival).
    ramp = standoff * (last - np.arange(n)) / float(last - k0)
    ramp_margin = np.full(n, np.nan)
    ramp_margin[k0:last] = -R[k0:last] - ramp[k0:last]
    checks.append(threshold_check(
        "closing_ramp", ramp_margin, 0.0, kind="min", tol=tol, active=np.arange(k0, last), units="m",
        detail="-R minus the linear ramp from 30 m at k0 to 0 at N (must be >= 0)"))

    # 5. Docking at the end: target reached at the last node (position and relative velocity).
    end_pos = float(np.linalg.norm(ctx.pos[last]))
    end_vel = float(np.linalg.norm(ctx.vel[last]))
    checks.append(make_check(
        "docks_at_end_position", end_pos <= tol, value=end_pos, limit=0.0, tol=tol, worst_index=last,
        units="m", detail="|r| at final node"))
    checks.append(make_check(
        "docks_at_end_velocity", end_vel <= tol_vel, value=end_vel, limit=0.0, tol=tol_vel, worst_index=last,
        units="m/s", detail="|v| at final node"))

    return checks

```

## Run 4

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. The solver reached `optimal` in 4 iterations, and all checks passed.

**Result:** PASS, marked as the final run.
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50m_hold_return/runs/ahead50m_hold_return-d13bdd37/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50m_hold_return-runs-ahead50m_hold_return-d13bdd37-1/dashboard.html`

| Check | Result | Limit |
|---|---|---|
| `hold_ball_50m_ahead` (nodes 29–44) | worst 2.85 m at node 43 | 5 m |
| `waypoint_at_orbit_2` (node 29) | 1.80 m | 5 m |
| `returns_to_start_position` (node 74) | 3e-9 m | 1 m |
| `scenario_keep_out` (runtime's) | min 14.7 m at node 52 | 5 m |

The distance-to-point figure matches the intent: the chaser reaches the 50 m point near 2 orbits, stays within about 3 m of it through orbit 3, and returns to 150 m from the point by the end.

**Decisions I made, since no one was available to ask:**
- **"50 m ahead"** is +T (along-track, velocity direction) in RTN, at (0, 50, 0) m.
- **"Near"** is a 5 m ball. It is a convex constraint, enforced at the nodes. Between nodes the path is not held to the ball, though the figure shows it stayed close.
- **Timing** uses floor rounding of node indices (75 nodes over 5 orbits). "By the end of orbit 2" gives node 29, and "about an orbit" of hold gives nodes 29–44.
- **Return:** the start was not given, so I used the default start `[0, -100, 0, 0, 0, 0]` (100 m behind the target). I set the end state to the same vector, replacing the runtime's default +100 m pass-by.
- **Tolerances** were chosen once before the run: 1e-3 m on the ball checks, and 1 m for "returns to start."
- No velocity requirement was added during the hold, so only position is constrained.

Scenario files are in `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50m_hold_return/`. Git was not used, and nothing was committed.
```

`constraint_candidate_template_ahead50m_hold_return.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: fly out to about 50 m ahead of the target (+T) by the end of the second orbit, hold near
that point for about one orbit, then return to the starting position by the end of the run.

The return is enforced by the terminal state (default_final_state_roe in case_params.json, set equal to
the start state). The constraints here are one convex hold ball active from the waypoint node to the end of
the hold window.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def node_at_orbit(orbit, n_time, horizon_orbits):
    """Node index for a time given in target orbits: the latest node at or before that time (floor).

    For "by the end of orbit 2" the arrival must be no later than orbit 2, so the node is rounded down.
    """
    return int(np.floor(orbit / horizon_orbits * (n_time - 1) + 1e-9))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """One convex hold ball around the 50 m ahead point, active from the waypoint node to the hold end."""
        ahead = float(p.get("ahead_m", 50.0))
        radius = float(p.get("ball_radius_m", 5.0))
        horizon = float(p.get("horizon_orbits", 5.0))
        k_wp = node_at_orbit(float(p.get("waypoint_orbit", 2.0)), self.n_time, horizon)
        k_hold_end = node_at_orbit(float(p.get("hold_end_orbit", 3.0)), self.n_time, horizon)
        center = np.array([0.0, ahead, 0.0])  # RTN: R, T (along-track, ahead), N

        return [
            {
                "type": "convex",
                "label": "hold_ball_50m_ahead",
                "trigger_condition": {"type": "time_window_idx", "start": k_wp, "end": k_hold_end, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - center) <= radius],
            },
        ]

```

`validation_ahead50m_hold_return.py`:

```python
"""Validation for ahead50m_hold_return: one check per requirement, at the nodes.

1. hold_ball_50m_ahead: distance from (R,T,N) = (0, 50, 0) m stays within the ball radius at every node from the
   waypoint node (end of orbit 2, rounded down) to the hold end node (end of orbit 3, rounded down).
2. waypoint_at_orbit_2: the same ball at the waypoint node alone (arrival by the end of orbit 2).
3. returns_to_start_position: the final node is within return_tol_m of the first node (RTN position).
"""
import numpy as np

from validation_tools import threshold_check


def _node_at_orbit(orbit, n_time, horizon_orbits):
    return int(np.floor(orbit / horizon_orbits * (n_time - 1) + 1e-9))


def run_all_validations(ctx):
    p = ctx.params
    horizon = float(p.get("horizon_orbits", 5.0))
    ahead = float(p.get("ahead_m", 50.0))
    radius = float(p.get("ball_radius_m", 5.0))
    return_tol = float(p.get("return_tol_m", 1.0))
    tol = float(p.get("pos_tol_m", 0.001))

    k_wp = _node_at_orbit(float(p.get("waypoint_orbit", 2.0)), ctx.n_time, horizon)
    k_hold_end = _node_at_orbit(float(p.get("hold_end_orbit", 3.0)), ctx.n_time, horizon)
    center = np.array([0.0, ahead, 0.0])

    dist_to_point = np.linalg.norm(ctx.pos - center, axis=1)
    hold_steps = np.arange(k_wp, k_hold_end + 1)

    checks = []
    checks.append(threshold_check(
        "hold_ball_50m_ahead", dist_to_point, radius, kind="max", tol=tol,
        active=hold_steps, units="m",
        detail=f"nodes {k_wp}..{k_hold_end} (orbit 2 to orbit 3, rounded down)"))
    checks.append(threshold_check(
        "waypoint_at_orbit_2", dist_to_point, radius, kind="max", tol=tol,
        active=[k_wp], units="m",
        detail=f"node {k_wp} (end of orbit 2, rounded down)"))
    return_gap = np.linalg.norm(ctx.pos - ctx.pos[0], axis=1)
    checks.append(threshold_check(
        "returns_to_start_position", return_gap, return_tol, kind="max", tol=tol,
        active=[ctx.n_time - 1], units="m",
        detail="final node distance from the first node (RTN position)"))
    return checks

```

## Run 5

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario is built and its final run passes. The chaser docks with the target, and once it is within 50 m its range never increases.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_range_monotone_50m/runs/dock_range_monotone_50m-753a4b5b/1/`, marked final. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_range_monotone_50m-runs-dock_range_monotone_50m-753a4b5b-1/dashboard.html`. Solve status is `optimal` (2 iterations), and validation is PASS:

- `range_nonincreasing_once_in_gate`: worst rise is about −4e-8 m (limit 0.05 m).
- `first_gate_entry_not_before_start`: the chaser enters 50 m at node 28, equal to the start node.
- `outside_gate_before_start`: range stays at 50.0 m or more before node 28.
- `on_axis_from_start` and `T_monotone_from_start`: both hold to solver precision.
- `start_state_ok` and `end_state_ok`: the first node matches the start state and the last node reaches the target, within 1e-6 m.
- `docks_at_end_not_early`: the chaser does not sit at the target before the final approach.
- `scenario_keep_out`: minimum distance 7.9 m, against the 5 m scenario keep-out.

**Choices I made without asking (this was an unattended run):**

- **Reading of the request:** the chaser starts at the default state (100 m behind the target, along −T) and must end at the target, so the final state is `[0,0,0,0,0,0]`. "Within 50 m" is the 50 m gate, and "only decrease until contact" is non-increasing range from entry to contact.
- **Constraint form:** range-rate and `|r|` constraints are non-convex and vanish at the target, which the skill's learned rules forbid for docking. I used a convex sufficient form instead:
  - Before node 28: T ≤ −50 m. This keeps the chaser outside the gate.
  - From node 28 on: R = N = 0 and T non-decreasing node to node. Range is then −T, which cannot increase.
- **Start node:** the unconstrained reference run enters 50 m at node 33 and its range rises by 0.40 m at node 44. I moved the start node 5 nodes earlier, to node 28.
- **Tolerances:** 0.05 m for range and axis checks, and 0.01 m for start and end state equality. I set these before seeing results and did not change them.

**Caveat:** the enforced form is stronger than the request. From node 28 the chaser is held on the along-track axis, with no lateral motion allowed. A cheaper trajectory that only shrinks range would also satisfy the request, but I could not express that in a convex form. The coast between nodes is informational only. Its largest range increase after entry is about 4e-10 m, so it looks clean, but it is not enforced.

**Other runs:** the unconstrained reference run (`--tag ref-unconstrained`) is kept in the run history. It fails the requirement, as expected, and is not final.
```

`constraint_candidate_template_dock_range_monotone_50m.py`:

```python
"""Scenario SCP file: this scenario's constraints only (dock_range_monotone_50m).

Requirement: dock with the target; once within 50 m, range to target only decreases until contact.

Convex sufficient form used (see README):
  * before start index k0: T <= -gate  (outside the 50 m gate on the -T side; implies range >= gate)
  * from k0 on: R = 0, N = 0 and T non-decreasing node to node, ending at the target.
    Then range = -T is non-increasing from k0 to contact.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not float(p.get("enforce_monotone_range", 1.0)):
            return []  # reference run: no scenario constraints

        gate = float(p.get("range_gate_m", 50.0))
        k0 = int(p.get("monotone_start_idx", 0))
        n = self.n_time

        def rtn(t):
            return self.psi[t] @ self.s[t]

        cands = []
        if k0 >= 1:
            cands.append({
                "type": "convex",
                "label": "outside_gate_before_start",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True},
                "constraint": lambda t: [rtn(t)[1] <= -gate],
            })
        cands.append({
            "type": "convex",
            "label": "on_axis_monotone_approach",
            "trigger_condition": {"type": "time_window_idx", "start": k0, "end": n - 1, "end_inclusive": True},
            "constraint": lambda t: [rtn(t)[0] == 0, rtn(t)[2] == 0]
                                    + ([rtn(t)[1] >= rtn(t - 1)[1]] if t > k0 else []),
        })
        return cands

```

`validation_dock_range_monotone_50m.py`:

```python
"""Validation for dock_range_monotone_50m.

Requirement: once within the gate (50 m), range to target must only decrease until contact.
Checks on nodes (counted):
  * range_nonincreasing_once_in_gate: for every node t with range(t-1) <= gate, range(t) <= range(t-1) + tol
  * first_gate_entry_not_before_start: first node within gate is >= monotone_start_idx
  * outside_gate_before_start: range >= gate - tol at nodes before monotone_start_idx
  * on_axis_from_start / T_monotone_from_start: the enforced convex form (R, N = 0; T non-decreasing)
  * start_state_ok / end_state_ok: first node equals the start ROE, last node equals the end ROE (r3)
Informational: range along the coast between nodes after entry (not counted).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p.get("range_gate_m", 50.0))
    k0 = int(p.get("monotone_start_idx", 0))
    tol = float(p.get("check_tol_m", 0.05))
    state_tol = float(p.get("state_tol_roe_m", 0.01))
    n = ctx.n_time

    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = []

    # Requirement on nodes: a pair (t-1, t) with the chaser inside the gate at t-1 must not increase range.
    rise = np.zeros(n)
    rise[1:] = rng[1:] - rng[:-1]
    active_pairs = np.array([t for t in range(1, n) if rng[t - 1] <= gate], dtype=int)
    if active_pairs.size:
        checks.append(threshold_check("range_nonincreasing_once_in_gate", rise, 0.0, kind="max", tol=tol,
                                      active=active_pairs, units="m"))
    else:
        checks.append(make_check("range_nonincreasing_once_in_gate", False, detail="chaser never within gate"))

    # Entry node: first node within the gate must not precede the enforced start.
    inside = np.where(rng <= gate)[0]
    entry = int(inside[0]) if inside.size else n
    checks.append(make_check("first_gate_entry_not_before_start", entry >= k0, value=entry, limit=k0,
                             units="node", detail=f"first node within {gate:g} m = {entry}, start = {k0}"))

    # Guard before the start: stays outside the gate at the nodes.
    if k0 >= 1:
        checks.append(threshold_check("outside_gate_before_start", rng, gate, kind="min", tol=tol,
                                      active=np.arange(0, k0), units="m"))

    # Enforced convex form from the start: on-axis (R, N = 0) and T non-decreasing node to node.
    after = np.arange(k0, n)
    off_axis = np.maximum(np.abs(ctx.rtn[:, 0]), np.abs(ctx.rtn[:, 2]))
    checks.append(threshold_check("on_axis_from_start", off_axis, 0.0, kind="max", tol=tol,
                                  active=after, units="m"))
    dT = np.zeros(n)
    dT[1:] = ctx.rtn[1:, 1] - ctx.rtn[:-1, 1]
    t_pairs = np.arange(k0 + 1, n)
    if t_pairs.size:
        checks.append(threshold_check("T_monotone_from_start", -dT, 0.0, kind="max", tol=tol,
                                      active=t_pairs, units="m"))

    # Start and end states (r3): first node = start ROE, last node = end ROE.
    s0 = np.asarray(p["initial_state_roe"], dtype=float)
    send = np.asarray(p["default_final_state_roe"], dtype=float)
    err0 = float(np.max(np.abs(ctx.s[0] - s0)))
    errN = float(np.max(np.abs(ctx.s[-1] - send)))
    checks.append(make_check("start_state_ok", err0 <= state_tol, value=err0, limit=state_tol, units="m",
                             detail="max |s[0] - initial_state_roe| (ROE, m)"))
    checks.append(make_check("end_state_ok", errN <= state_tol, value=errN, limit=state_tol, units="m",
                             detail="max |s[-1] - default_final_state_roe| (ROE, m)"))

    # Informational: range along the coast after entry (between nodes).
    coast_rng = np.linalg.norm(ctx.coast_pos, axis=1)
    if inside.size:
        t_entry = float(ctx.tvec_sec[entry]) if entry < n else float(ctx.tvec_sec[-1])
        sel = np.where(ctx.coast_t >= t_entry)[0]
        if sel.size > 1:
            coast_rise = np.diff(coast_rng[sel])
            worst = float(coast_rise.max())
            checks.append(make_check("coast_range_nonincreasing_after_entry", worst <= tol, value=worst,
                                     limit=0.0, tol=tol, units="m", informational=True,
                                     detail="largest range increase between coast samples after entry"))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `behind20m_midpoint_passby` solved to optimal and passes validation on its first run, which I marked as final.

**Result**
- Solve status: `optimal` (5 SCP iterations).
- Validation: PASS.
- `behind_target_until_midpoint`: worst value -20 m at step 37 (13761 s), limit -20 m, tolerance 1 mm. The constraint is active at the midpoint.
- `scenario_keep_out`: worst 5.04 m at step 43, limit 5 m. This passes, but the pass-by runs close to the 5 m scenario-wide keep-out.
- `scenario_keep_out_between_nodes`: informational only, worst -0.031 (satisfied).
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/behind20m_midpoint_passby/runs/behind20m_midpoint_passby-96fba015/t-4f2bf2`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/behind20m_midpoint_passby-runs-behind20m_midpoint_passby-96fba-0ec4406773/dashboard.html`

**Constraint math (RTN, target at origin)**
- For nodes t = 0 … k_mid, where k_mid = round(0.5·(n_time−1)): T_chaser(t) ≤ −20 m.
- This is a convex half-space, enforced exactly at the nodes.
- After k_mid there is no constraint. The default final state [0, 100, 0, 0, 0, 0] (100 m ahead along T) makes the chaser pass the target.

**Choices I made without the user's input**
- "Behind" means the negative along-track direction (−T). A distance-based reading (|r| ≥ 20 m on the behind side) would be a different, non-convex constraint; I did not use it.
- "Until the midpoint" is node 0 through round(0.5·(n−1)), inclusive. This is the midpoint node, so the constraint covers it.
- The initial state is the default [0, −100, 0, 0, 0, 0] and the final state is the default. Neither was specified, so neither was changed.
- Validation tolerance is 1 mm, chosen before the run and kept.

**Files written** (all in the new folder; no existing scenarios or runtime code were touched)
- `constraint_candidate_template_behind20m_midpoint_passby.py`
- `validation_behind20m_midpoint_passby.py`
- `plotting_behind20m_midpoint_passby.py`
- `plot_config_behind20m_midpoint_passby.py`
- `case_params.json`
- `README.md`

I did not run `--diagnose`, since nothing failed. Git was not used.
```

`constraint_candidate_template_behind20m_midpoint_passby.py`:

```python
"""Scenario SCP file: chaser stays at least 20 m behind the target until the trajectory midpoint.

Along-track (T) half-space, convex, on nodes 0 .. k_mid inclusive:
    T_chaser(t) <= -standoff_behind_m        for t in [0, k_mid]
with k_mid = round(midpoint_frac * (n_time - 1)) (round to nearest node; midpoint_frac = 0.5).
After k_mid no constraint is added; the default final state (+100 m ahead along T) makes the
chaser pass by the target.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        standoff = float(p.get("standoff_behind_m", 20.0))
        frac = float(p.get("midpoint_frac", 0.5))
        k_mid = int(round(frac * (self.n_time - 1)))

        return [
            {
                "type": "convex",
                "label": "behind_target_until_midpoint",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k_mid, "end_inclusive": True},
                # RTN position T (index 1) at most -standoff, i.e. behind the target along-track.
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -standoff],
            },
        ]

```

`validation_behind20m_midpoint_passby.py`:

```python
"""Validation: chaser at least 20 m behind the target (along-track T <= -20 m) on nodes 0..k_mid."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    standoff = float(p.get("standoff_behind_m", 20.0))
    frac = float(p.get("midpoint_frac", 0.5))
    k_mid = int(round(frac * (ctx.n_time - 1)))
    window = np.arange(0, k_mid + 1)
    tol = float(p.get("validation_tol_m", 1e-3))

    checks = [
        threshold_check(
            "behind_target_until_midpoint",
            ctx.pos[:, 1],
            -standoff,
            kind="max",
            tol=tol,
            active=window,
            units="m",
        ),
    ]
    return checks

```

## Run 7

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
