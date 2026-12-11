# Report

1 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.58 mm/s

Agent's final message:

```
The scenario does not pass. The constrained solve returns `stopped_unbounded` and the validation is FAIL. The unconstrained reference solves cleanly, and the diagnosis points to the three constraints taken together.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind_10m/runs/dock_from_behind_10m-ffd7fe7a/t-bfa67d/` (marked final). Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind_10m-runs-dock_from_behind_10m-ffd7fe7a-t-bfa67d/dashboard.html`.

**Checks from the final run (FAIL):**
- FAIL `rel_speed_in_gate`: 2.25 mm/s at step 73, limit 1.67 mm/s.
- FAIL `rel_speed_enforced_window`: same node and value.
- ok: `gate_reached`, `lateral_offset_in_gate` (0.500002 m at step 62, within tol), `lateral_enforced_window`, `gate_guard_before_window`, `first_gate_node_not_before_window`, `first_node_equals_start`, `last_node_equals_dock_state`, `last_node_rel_speed_zero`, `coast_matches_nodes_pos`, `coast_matches_nodes_vel`, `scenario_keep_out` (10.5 m), `docks_at_end_not_early`.
- Informational (not counted): `rel_speed_between_nodes_in_gate` 2.31 mm/s at step 70; `lateral_between_nodes_in_gate` 0.553 m at step 66.

The solver says `stopped_unbounded` after 2 iterations. The log shows the warm start with the convex constraints is infeasible. The subproblem goes infeasible, then ECOS errors and SCS reports unbounded.

**Diagnosis (`--diagnose`):** each constraint alone is optimal, and each pair is optimal. Only the full triple fails. The guard alone is not the cause; without it, the chaser cheats by entering the gate before node 62, which the guard prevents. The tool's "conflict" lines are heuristic and I'm not treating them as evidence. The unconstrained reference reaches the 10 m range at node 64.

**Choices I made (unattended defaults):**
- Create-new scenario, label `dock_from_behind_10m`, with the start state at the default `[0,-100,0,0,0,0]`.
- End state changed to `[0,0,0,0,0,0]` (docking). The prompt says "dock", so I did not keep the pass-by default.
- Gate 10 m, speed limit 10 cm/min = 1.6667 mm/s, lateral limit sqrt(R²+N²) ≤ 0.5 m with the along-track axis as T.
- Window start k0 = node 62, two nodes earlier than the reference entry at node 64. Before k0, the half-space T ≤ −10 m keeps the chaser outside the gate (the r9 pattern). The enforced window is larger than the requested 10 m region (nodes 62–63 are still outside 10 m).
- Tolerances fixed before the results: speed 1e-5 m/s, lateral 1e-4 m, guard 1e-3 m, endpoints 1e-3 m.

**Not done:** I did not try a later window start or a different gate, because the skill says to stop and report after the diagnosis. Options for you to choose: (a) a later window start, which the diagnosis suggests might be feasible; (b) relaxing the lateral or speed limit, which would change the requirement and needs your approval; (c) a longer horizon, which would give the chaser more nodes to close the 10 m, which is a runtime change. The 
```

`constraint_candidate_template_dock_from_behind_10m.py`:

```python
"""Scenario SCP file: dock from behind (constraints only).

Requirement: over the last ~10 m of range, relative speed < 10 cm/min and lateral offset from the
along-track approach axis (T) < 0.5 m.

Convex form used (see README.md):
  * speed limit    ||v[t]|| <= max_rel_speed_mps          on nodes t >= k0 (k0 = enforce_start_idx)
  * lateral limit  sqrt(R^2 + N^2) <= max_lateral_m       on nodes t >= k0
  * gate guard     T[t] <= -gate_range_m                  on nodes t < k0 (keeps the chaser outside the
                   10 m range before the enforced window starts; a half-space on the side the start
                   state and the reference approach come from, behind the target along -T)
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("constraints_enabled", True)):
            return []  # reference run: unconstrained solve (exploration only)

        n = self.n_time
        gate = float(p.get("gate_range_m", 10.0))
        v_max = float(p.get("max_rel_speed_mps", 0.1 / 60.0))
        lat_max = float(p.get("max_lateral_m", 0.5))
        k0 = int(p.get("enforce_start_idx", 0))
        k0 = min(max(k0, 0), n - 1)

        def rtn(t):
            return self.psi[t] @ self.s[t]

        guard_trigger = {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True} \
            if k0 > 0 else "never"
        window_trigger = {"type": "time_window_idx", "start": k0, "end": n - 1, "end_inclusive": True}

        return [
            {
                "type": "convex",
                "label": "gate_guard_behind",
                "trigger_condition": guard_trigger,
                "constraint": lambda t: [rtn(t)[1] <= -gate],
            },
            {
                "type": "convex",
                "label": "rel_speed_cap_in_gate",
                "trigger_condition": window_trigger,
                "constraint": lambda t: [cp.norm(rtn(t)[3:]) <= v_max],
            },
            {
                "type": "convex",
                "label": "lateral_offset_cap_in_gate",
                "trigger_condition": window_trigger,
                "constraint": lambda t: [cp.norm(cp.hstack([rtn(t)[0], rtn(t)[2]])) <= lat_max],
            },
        ]

```

`validation_dock_from_behind_10m.py`:

```python
"""Validation for dock_from_behind_10m.

Requirement, judged on the nodes within the gate range (range < gate_range_m):
  * relative speed <= max_rel_speed_mps (10 cm/min)
  * lateral offset sqrt(R^2 + N^2) <= max_lateral_m (0.5 m) from the along-track (T) axis
Supporting checks: the same limits on the enforced window (nodes >= enforce_start_idx, the solver's
constraint rows), the guard before the window, the entry-node rule, endpoints and burn consistency.
Tolerances are set in case_params.json (speed_tol_mps, lateral_tol_m, range_tol_m) and are fixed.
"""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES = 50  # samples per coast interval (see run_scenario.py build_ctx)


def _coast_check(name, values, limit, tol, active, units, detail):
    """Informational coast-sample check; worst_index is reported as the node the coast starts from."""
    chk = threshold_check(name, values, limit, kind="max", tol=tol, active=active, units=units,
                          detail=detail, informational=True)
    if chk["worst_index"] is not None:
        chk["worst_index"] = chk["worst_index"] // COAST_SAMPLES
    return chk


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    gate = float(p.get("gate_range_m", 10.0))
    v_max = float(p.get("max_rel_speed_mps", 0.1 / 60.0))
    lat_max = float(p.get("max_lateral_m", 0.5))
    k0 = min(max(int(p.get("enforce_start_idx", 0)), 0), n - 1)
    speed_tol = float(p.get("speed_tol_mps", 1e-5))
    lat_tol = float(p.get("lateral_tol_m", 1e-4))
    range_tol = float(p.get("range_tol_m", 1e-3))
    state_tol = 1e-3  # ROE endpoint tolerance [m]

    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    lateral = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    in_gate = rng < gate
    gate_idx = np.flatnonzero(in_gate)
    window = np.arange(k0, n)
    checks = []

    # Requested requirement, on the nodes actually within the gate range.
    checks.append(make_check(
        "gate_reached", gate_idx.size > 0, value=float(rng.min()), limit=gate, units="m",
        worst_index=int(np.argmin(rng)),
        detail="the chaser comes within the gate range at some node (otherwise the requirement is vacuous)"))
    checks.append(threshold_check(
        "rel_speed_in_gate", speed, v_max, kind="max", tol=speed_tol, active=in_gate, units="m/s",
        detail="relative speed |v| at nodes with range < gate_range_m (10 cm/min = 1.667e-3 m/s)"))
    checks.append(threshold_check(
        "lateral_offset_in_gate", lateral, lat_max, kind="max", tol=lat_tol, active=in_gate, units="m",
        detail="lateral offset sqrt(R^2+N^2) from the T axis at nodes with range < gate_range_m"))

    # The enforced window (solver rows: nodes >= enforce_start_idx); the requirement sits inside it.
    checks.append(threshold_check(
        "rel_speed_enforced_window", speed, v_max, kind="max", tol=speed_tol, active=window, units="m/s",
        detail=f"solver constraint rows: |v| <= {v_max:g} m/s on nodes {k0}..{n - 1}"))
    checks.append(threshold_check(
        "lateral_enforced_window", lateral, lat_max, kind="max", tol=lat_tol, active=window, units="m",
        detail=f"solver constraint rows: sqrt(R^2+N^2) <= {lat_max:g} m on nodes {k0}..{n - 1}"))

    # Guard before the window: T <= -gate on nodes < k0 (same quantity the solver enforces).
    if k0 > 0:
        checks.append(threshold_check(
            "gate_guard_before_window", ctx.pos[:, 1], -gate, kind="max", tol=range_tol, active=np.arange(k0),
            units="m", detail="solver guard: along-track T <= -gate_range_m on nodes before enforce_start_idx"))
    first_in_gate = int(gate_idx[0]) if gate_idx.size else None
    checks.append(make_check(
        "first_gate_node_not_before_window", first_in_gate is None or first_in_gate >= k0,
        value=None if first_in_gate is None else float(first_in_gate), limit=float(k0),
        worst_index=first_in_gate, units="node",
        detail="the first node with range < gate_range_m is at or after enforce_start_idx"))

    # Endpoints: the trajectory starts at the start state and docks at the end state (ROE, m).
    s0 = np.asarray(p.get("initial_state_roe"), dtype=float)
    sf = np.asarray(p.get("default_final_state_roe"), dtype=float)
    err0 = float(np.max(np.abs(ctx.s[0] - s0)))
    errf = float(np.max(np.abs(ctx.s[-1] - sf)))
    checks.append(make_check("first_node_equals_start", err0 <= state_tol, value=err0, limit=0.0, tol=state_tol,
                             worst_index=0, units="m", detail="max |s[0] - initial_state_roe|"))
    checks.append(make_check("last_node_equals_dock_state", errf <= state_tol, value=errf, limit=0.0, tol=state_tol,
                             worst_index=n - 1, units="m",
                             detail="max |s[-1] - default_final_state_roe| (position and velocity)"))
    checks.append(make_check(
        "last_node_rel_speed_zero", float(speed[-1]) <= speed_tol, value=float(speed[-1]), limit=0.0,
        tol=speed_tol, worst_index=n - 1, units="m/s", detail="relative speed at contact"))

    # Burn consistency: the coast from node k (after its burn) ends at node k+1's state.
    end_idx = COAST_SAMPLES * np.arange(1, n)
    if ctx.coast_pos.shape[0] > end_idx[-1]:
        dpos = np.linalg.norm(ctx.coast_pos[end_idx] - ctx.pos[1:], axis=1)
        dvel = np.linalg.norm(ctx.coast_vel[end_idx] - ctx.vel[1:], axis=1)
        checks.append(threshold_check(
            "coast_matches_nodes_pos", dpos, 0.01, kind="max", tol=0.0, units="m",
            detail="propagating each node's burn reproduces the next node's RTN position (within 1 cm)"))
        checks.append(threshold_check(
            "coast_matches_nodes_vel", dvel, speed_tol, kind="max", tol=0.0, units="m/s",
            detail="propagating each node's burn reproduces the next node's RTN velocity (within speed_tol_mps)"))

    # Coast samples between nodes: informational only (constraints are ju
```

## Run 2

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `thermal_budget_dock` solves to optimal and passes validation. The chaser docks at the target within the 0.2 g per orbit nitrogen limit.

**Final run:** `scenarios/thermal_budget_dock/runs/thermal_budget_dock-87f5fa23/2`, marked final in `final_run.json`.
- Solve: `optimal`, 1 iteration. Validation: PASS.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thermal_budget_dock-runs-thermal_budget_dock-87f5fa23-2/dashboard.html`

**Checks, as printed:**

| Check | Worst value | Limit | Result |
|---|---|---|---|
| thermal_budget_orbit_1 | 0.915287 mm/s (0.2000 g N2) | 0.915288 mm/s | ok |
| thermal_budget_orbit_2 | 0.68087 mm/s (0.1488 g) | 0.915288 mm/s | ok |
| thermal_budget_orbit_3 | ~0 (0.0000 g) | 0.915288 mm/s | ok |
| thermal_budget_orbit_4 | 0.687115 mm/s (0.1501 g) | 0.915288 mm/s | ok |
| thermal_budget_orbit_5 | 0.915284 mm/s (0.2000 g) | 0.915288 mm/s | ok |
| dock_position_at_end | 1.36e-6 m | 0.01 m | ok |
| dock_velocity_at_end | 1.3e-11 m/s | 0.001 m/s | ok |
| scenario_keep_out | 14.01 m | 5 m | ok |
| docks_at_end_not_early | 0 early nodes | 0 | ok |

The total delta-v is 3.20 mm/s. Orbits 1 and 5 use the full budget, and orbit 3 uses none.

**Decisions I made:**
- **Propellant to delta-v:** 0.2 g per orbit becomes Δv = Isp·g0·ln(m0/(m0−dm)), about 0.9153 mm/s per orbit, using the 150 kg mass. The mass is at its maximum there, so the budget is slightly conservative.
- **Orbits:** the horizon is 5 target periods, with 75 nodes. Orbit j covers the nodes from floor((j−1)·74/5) to ceil(j·74/5), and both ends are included. A shared boundary node counts toward both neighbouring orbits.
- **Constraint form:** each orbit is a convex cap on the sum of ‖a[t]‖ over its window, and validation checks the same sums at 1e-6 m/s tolerance.
- **Start and end states:** the start is the default [0, −100, 0, 0, 0, 0], since the request gave none. The end is the target, [0, 0, 0, 0, 0, 0], because the request says to dock.
- **Docking tolerances:** I chose 1 cm for position and 1 mm/s for relative velocity at the last node. These are my choices, not from the request.
- **Not checked:** the trajectory consistency beyond these checks. The solve converged in one iteration, so I have not independently verified it.

**Issues along the way:**
- The first run (`runs/.../1`) failed validation. My validation, plotting and plot-config modules used relative imports, which the loader rejects. I made each module self-contained and re-ran. The failed run stays in the record, as the skill requires.

No git commands were run, and I did not touch shared runtime code or templates.
```

`constraint_candidate_template_thermal_budget_dock.py`:

```python
"""Scenario SCP file for thermal_budget_dock: one convex delta-v budget per target orbit.

Requirement: thruster thermal limit of 0.2 g nitrogen per orbit, Isp 70 s, chaser mass 150 kg.
The propellant limit is converted to a delta-v budget per orbit with the rocket equation:
    dv_budget = Isp * g0 * ln(m0 / (m0 - dm)),  dm = 0.2 g,  m0 = 150 kg   (about 0.915 mm/s)
Each orbit's budget is a convex cap on the sum of ||a[t]|| over that orbit's nodes.
Orbit j covers nodes floor(j*(n-1)/5) .. ceil((j+1)*(n-1)/5), both ends included (a shared node
counts toward both neighbouring orbits, so the cap is never looser than the requirement).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

G0 = 9.80665     # m/s^2
N_ORB = 5        # the horizon is five target orbits (parameters.tf_sec = 5 * period)


def orbit_windows(n_time, n_orbits=N_ORB):
    """Closed node windows [k0, k1] for each orbit, from the node count (integer arithmetic)."""
    out = []
    for j in range(n_orbits):
        k0 = (j * (n_time - 1)) // n_orbits
        k1 = -((-(j + 1) * (n_time - 1)) // n_orbits)   # ceiling division
        out.append((k0, k1))
    return out


def dv_budget_mps(p):
    """Delta-v (m/s) that spends the per-orbit propellant allowance, from the rocket equation."""
    isp = float(p.get("isp_s", 70.0))
    m0 = float(p.get("chaser_mass_kg", 150.0))
    dm = float(p.get("n2_budget_g_per_orbit", 0.2)) * 1e-3   # g -> kg
    return isp * G0 * np.log(m0 / (m0 - dm))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        B = dv_budget_mps(p)
        cands = []
        for j, (k0, k1) in enumerate(orbit_windows(self.n_time)):
            cands.append({
                "type": "convex",
                "label": f"thermal_budget_orbit_{j + 1}",
                # one trigger node per orbit: the constraint sums the whole orbit window
                "trigger_condition": {"type": "indices", "indices": [k0]},
                "constraint": (lambda t, k0=k0, k1=k1, B=B:
                               [sum(cp.norm(self.a[k]) for k in range(k0, k1 + 1)) <= B]),
            })
        return cands

```

`validation_thermal_budget_dock.py`:

```python
"""Validation for thermal_budget_dock: per-orbit delta-v budget (0.2 g N2 per orbit) and docking at the end.

Each budget check sums ||a|| over the same closed node window as the solver constraint and compares
it with the budget (tolerance validation_tol_mps). Docking checks use the final node.
"""
import numpy as np

from validation_tools import make_check

G0 = 9.80665     # m/s^2 (same as the solver file)


def orbit_windows(n_time, n_orbits=5):
    """Closed node windows [k0, k1] per orbit (same as the solver file)."""
    out = []
    for j in range(n_orbits):
        k0 = (j * (n_time - 1)) // n_orbits
        k1 = -((-(j + 1) * (n_time - 1)) // n_orbits)
        out.append((k0, k1))
    return out


def dv_budget_mps(p):
    """Per-orbit delta-v budget from the rocket equation (same as the solver file)."""
    isp = float(p.get("isp_s", 70.0))
    m0 = float(p.get("chaser_mass_kg", 150.0))
    dm = float(p.get("n2_budget_g_per_orbit", 0.2)) * 1e-3
    return isp * G0 * np.log(m0 / (m0 - dm))


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    B = dv_budget_mps(p)
    tol = float(p.get("validation_tol_mps", 1e-6))
    m0 = float(p.get("chaser_mass_kg", 150.0))
    ve = float(p.get("isp_s", 70.0)) * G0

    total = 0.0
    for j, (k0, k1) in enumerate(orbit_windows(ctx.n_time)):
        norms = np.linalg.norm(ctx.a[k0:k1 + 1], axis=1)
        used = float(np.sum(norms))
        total += used
        n2_g = m0 * (1.0 - np.exp(-used / ve)) * 1e3
        worst = k0 + int(np.argmax(norms))
        checks.append(make_check(
            f"thermal_budget_orbit_{j + 1}", used <= B + tol,
            value=used, limit=B, tol=tol, worst_index=worst, units="m/s",
            detail=f"nodes {k0}-{k1}; N2 used {n2_g:.4f} g of 0.2 g allowed"))

    # Docking: the final node is at the target (position and relative velocity).
    pos_lim = float(p.get("dock_position_limit_m", 0.01))
    vel_lim = float(p.get("dock_velocity_limit_mps", 0.001))
    dtol = float(p.get("dock_tol", 1e-6))
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("dock_position_at_end", pos_end <= pos_lim + dtol,
                             value=pos_end, limit=pos_lim, tol=dtol, worst_index=ctx.n_time - 1, units="m"))
    checks.append(make_check("dock_velocity_at_end", vel_end <= vel_lim + dtol,
                             value=vel_end, limit=vel_lim, tol=dtol, worst_index=ctx.n_time - 1, units="m/s"))

    checks.append(make_check("total_delta_v_info", True, value=total * 1e3, limit=None, units="mm/s",
                             detail=f"sum of ||a|| over all nodes (budget {B * 1e3:.4f} mm/s per orbit)",
                             informational=True))
    return checks

```

## Run 3

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

Agent's final message:

```
The pass is not verified. The solver never converged, so this scenario does not show that a 25 m pass with a 1.5 mm/s burn cap and a final-orbit thrust ban is achievable.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/safety_pass_25m/`)
- `keep_out_25m`: range ≥ 25 m at every node, as a non-convex row. The runtime also checks it between nodes.
- `no_thrust_final_orbit`: `a[t] = 0` for nodes 59–74. That is the last 20% of the 5-orbit horizon, with node 59 included.
- `burn_limit_1p5mms`: `‖a[t]‖ ≤ 1.5 mm/s` at every node.
- Start at the default −100 m along-track, since the request gives none. End at the default +100 m along-track.

**Result:** the final run (`runs/safety_pass_25m-74fe6efa/2`, marked final) is **FAIL** (exit 1).
- The solve returned `stopped_unbounded` after 8 iterations. CLARABEL failed on every iteration and the SCP steps were repeatedly rejected.
- The returned iterate passes the range, thrust-ban, burn and end-state checks. Under rule r3 that does not count, because the solve is not `optimal`. I added a `solver_status_optimal` check so the verdict says so.
- Between nodes the coast dips to about 24.99 m (8.6 mm inside 25 m). This is informational.

**Diagnosis** (`--diagnose`, `diagnose.json`):
- Keep-out alone converges (optimal, 23 iterations).
- Burn cap alone and thrust ban alone each converge.
- Keep-out with the burn cap fails, and keep-out with the thrust ban fails.

**Likely causes (not confirmed):**
- The problem may be infeasible or nearly so. My rough estimate is that the transfer needs about 0.05–0.1 m/s total Δv. The 59 burning nodes at 1.5 mm/s allow at most about 0.089 m/s, so the budget is marginal. I did not verify this with the solver.
- Or it is numerical. The default warm start passes through the target, where the sphere's gradient is ill-defined. That would be a runtime issue, and I did not edit the runtime.

**Choices I made, for you to check:**
- "Final orbit" is the last 20% of the horizon, with the boundary node included (rule r2).
- The 1.5 mm/s cap is per node impulse, in m/s.
- The 25 m clearance is measured from the target's centre.

**Options before a rerun:**
1. Confirm with the client whether the 1.5 mm/s cap is per impulse or a total budget, and whether the thrust ban can be shorter.
2. Allow a convex sufficient condition, such as a radial standoff of at least 25 m during the crossing. That needs a crossing window that you pick.
3. Have the runtime owners check the warm-start and sphere-gradient behaviour at zero range.

I did not sweep parameters, because the skill forbids it without a request. Runner bug: `print_summary` raises `IndexError` when an informational check reports a coast-sample index. My coast check triggered it and I removed that check. The first run (`/1`) shows PASS only because it had no status check. It stays in the history.
```

`constraint_candidate_template_safety_pass_25m.py`:

```python
"""Scenario SCP file: safety pass constraints (25 m keep-out, final-orbit thrust ban, 1.5 mm/s burn cap)."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_range = float(p.get("min_range_m", 25.0))
        max_burn = float(p.get("max_burn_mps", 0.0015))
        # Final orbit of the 5-orbit horizon: closed window, node k included (rule r2).
        k_final = int(round(float(p.get("final_orbit_start_frac", 0.8)) * (self.n_time - 1)))
        final_window = {"type": "time_window_idx", "start": k_final, "end": self.n_time - 1, "end_inclusive": True}

        return [
            {
                # Keep-out sphere: range to target >= min_range at every node (outside a ball is non-convex).
                "type": "non-convex",
                "label": "keep_out_25m",
                "trigger_condition": {"type": "always"},
                "row_func": lambda z_row, psi_row: min_range - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[: self.nx])[:3] ** 2) + 1e-8
                ),
            },
            {
                # No thrusting in the final orbit: a[t] = 0 for nodes k_final..n_time-1.
                "type": "convex",
                "label": "no_thrust_final_orbit",
                "trigger_condition": final_window,
                "constraint": lambda t: [self.a[t] == 0],
            },
            {
                # Single burn (impulse at a node) at most max_burn.
                "type": "convex",
                "label": "burn_limit_1p5mms",
                "trigger_condition": {"type": "always"},
                "constraint": lambda t: [cp.norm(self.a[t]) <= max_burn],
            },
        ]

```

`validation_safety_pass_25m.py`:

```python
"""Validation for the safety pass scenario: one check per requested constraint."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time
    min_range = float(p.get("min_range_m", 25.0))
    max_burn_mm = float(p.get("max_burn_mps", 0.0015)) * 1e3
    frac = float(p.get("final_orbit_start_frac", 0.8))
    k_final = int(round(frac * (n - 1)))
    final_idx = np.arange(k_final, n)
    all_idx = np.arange(n)

    # 1. Range to target >= 25 m at every node (tolerance 1 mm).
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check("min_range_25m", rng, min_range, kind="min", tol=1e-3,
                                  active=all_idx, units="m"))

    # Solver status must be a clean "optimal" (rule r3): a stopped_* return is an unverified iterate.
    status = str(ctx.sol.get("status", "unknown")) if isinstance(ctx.sol, dict) else "unknown"
    checks.append(make_check("solver_status_optimal", status == "optimal", detail=f"solver status: {status}"))

    # 2. No thrust at nodes k_final..n-1 (tolerance 1e-3 mm/s = 1e-6 m/s).
    a_mm = np.linalg.norm(ctx.a, axis=1) * 1e3
    checks.append(threshold_check("no_thrust_final_orbit", a_mm, 0.0, kind="max", tol=1e-3,
                                  active=final_idx, units="mm/s"))

    # 3. Every single burn <= 1.5 mm/s (tolerance 1e-3 mm/s).
    checks.append(threshold_check("max_burn_1p5mms", a_mm, max_burn_mm, kind="max", tol=1e-3,
                                  active=all_idx, units="mm/s"))

    # 4. End state: final ROE equals the requested end state (100 m ahead, along-track), tolerance 1 mm.
    end_req = np.asarray(p.get("default_final_state_roe", [0, 100, 0, 0, 0, 0]), dtype=float)
    end_err = float(np.max(np.abs(ctx.s[-1] - end_req)))
    checks.append(make_check("end_state_100m_ahead", end_err <= 1e-3, value=end_err, limit=1e-3, tol=0.0,
                             worst_index=n - 1, units="m",
                             detail="max abs ROE error of the last node vs default_final_state_roe"))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I created the scenario `pass_by_first_half_dv_1mms` and marked its run as final. The run passes all checks; the solve is optimal.

**Final run:** `t-5fd79c` (folder `OCP Gen Results/rpod-constraint-integration/scenarios/pass_by_first_half_dv_1mms/runs/pass_by_first_half_dv_1mms-025dfad9/t-5fd79c`)
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_by_first_half_dv_1mms-runs-pass_by_first_half_dv_1mms-025-b1a4cda502/dashboard.html`

**Checks, as printed:**
- `first_half_dv_budget`: ok, worst 0.998999 mm/s against the 1 mm/s limit (tol 1e-6 m/s)
- `passes_target_along_track`: ok, the along-track coordinate crosses the target at step 51, range 12.09 m
- `scenario_keep_out`: ok, worst 12.09 m against the 5 m limit
- `scenario_keep_out_between_nodes`: ok, informational only

**Constraint:** sum over nodes 0..37 of ‖a[k]‖ ≤ 1 mm/s. The window is closed at both ends: k = round(0.5 × 74) = 37, so nodes 0 to 37 inclusive.

**Decisions I made, since no one was available to ask:**
- **"Passes the target"** is the default pass-by terminal state: start [0, −100, 0, 0, 0, 0], end [0, +100, 0, 0, 0, 0]. I added no extra constraint for the pass; `passes_target_along_track` checks that the along-track coordinate crosses zero.
- **"Total delta-v"** is the sum of burn magnitudes over the window, not a per-burn cap.
- **Solver margin:** the first run (`t-5fd79c` is the second; the first was tagged by the runner's default, not `--tag`) landed on the limit at 0.999999 mm/s. Following the skill's rule, I tightened the solver row by 1e-6 m/s (0.999 mm/s) and kept the validation at the requested 1 mm/s. The final run's budget is 0.998999 mm/s, so the check passes with margin.
- **Parameters** in `case_params.json`: `first_half_frac = 0.5`, `first_half_dv_budget_mps = 0.001`, `solver_margin_mps = 1e-6`.

**Solution shape:** the optimizer spends the whole first-half budget in one burn at node 0. The rest of the transfer is coasting; I did not inspect the solution further.

**Notes:**
- The scenario folder is new, so no existing scenarios were touched.
- Git was blocked for this run, so I did not commit anything.
- The runner's `--tag` argument did not apply to the first run, which was recorded under the default run name. I did not delete it, per the run-history rule.
```

`constraint_candidate_template_pass_by_first_half_dv_1mms.py`:

```python
"""Scenario SCP file: this scenario's constraints only (pass-by with a first-half delta-v budget).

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
        budget = float(p.get("first_half_dv_budget_mps", 0.001))
        # Solver row is tightened by a stated margin so it does not land exactly on the limit (rule r2);
        # the validation keeps the requested budget.
        solver_budget = budget - float(p.get("solver_margin_mps", 1e-6))
        frac = float(p.get("first_half_frac", 0.5))
        # Closed window (rule r2): nodes 0..k inclusive, k = round(frac * (n_time - 1)).
        k_end = int(round(frac * (self.n_time - 1)))
        window = list(range(0, k_end + 1))

        return [
            {
                # Total delta-v over the first-half nodes: sum_k ||a[k]|| <= budget (convex).
                # One row for the whole window, so it is attached to a single trigger index.
                "type": "convex",
                "label": "first_half_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [sum(cp.norm(self.a[k]) for k in window) <= solver_budget],
            },
        ]

```

`validation_pass_by_first_half_dv_1mms.py`:

```python
"""Validation: first-half total delta-v budget, plus the pass-by itself.

Checks are on the same nodes as the solver row: k = 0..k_end inclusive, k_end = round(frac * (n_time - 1)).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    budget = float(p.get("first_half_dv_budget_mps", 0.001))
    frac = float(p.get("first_half_frac", 0.5))
    tol = 1e-6  # m/s (1e-3 mm/s), chosen before results; well above solver noise, far below the budget
    k_end = int(round(frac * (ctx.n_time - 1)))

    dv_norm = np.linalg.norm(ctx.a, axis=1)  # m/s per node
    total_first_half = float(dv_norm[: k_end + 1].sum())
    worst = int(np.argmax(dv_norm[: k_end + 1]))

    checks = [
        make_check(
            "first_half_dv_budget",
            total_first_half <= budget + tol,
            value=total_first_half,
            limit=budget,
            tol=tol,
            worst_index=worst,
            units="m/s",
            detail=f"sum of ||a[k]|| over nodes 0..{k_end} (total delta-v of the first half); worst single burn at node {worst}",
        )
    ]

    # Pass-by: the along-track coordinate T must change sign (chaser crosses the target's along-track position).
    T = ctx.pos[:, 1]
    crossings = np.where((T[:-1] < 0.0) & (T[1:] >= 0.0))[0]
    crossed = crossings.size > 0
    cross_idx = int(crossings[0] + 1) if crossed else None
    range_at_cross = float(np.linalg.norm(ctx.pos[cross_idx])) if crossed else float("nan")
    checks.append(
        make_check(
            "passes_target_along_track",
            crossed,
            value=range_at_cross,
            limit=None,
            worst_index=cross_idx,
            units="m",
            detail="T changes from negative to non-negative between nodes; value = range to target at the first node after the crossing",
        )
    )
    return checks

```

## Run 5

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 6

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
