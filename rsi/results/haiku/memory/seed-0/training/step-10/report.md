# Report

1 failed runs and 19 passing runs, 16 of them shown short.

## Run 1

Request:

> Dock from behind. Over the last 10 m or so of range the relative speed must stay under 10 cm per minute and the lateral offset from the along-track approach axis under 0.5 m.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The docking scenario did **not** pass. I built it and ran it, but no constrained solve converged to a trajectory that meets both limits, so the final run is a FAIL.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/`, create-new mode)

- Starts 100 m behind the target (the default) and ends docked at the target (`default_final_state_roe` = zero, since the request is to dock).
- Inside the last 10 m of range (nodes with range ≤ 10 m):
  - relative speed ≤ 10 cm/min (1.667 mm/s)
  - lateral offset sqrt(R²+N²) ≤ 0.5 m
- Approach from behind, which I read as T ≤ 0 over the approach window.
- Gate method from the skill's rule r5: convex limits on a fixed window of nodes 62–74 (two nodes before the reference's first entry at node 64). Before the window, T ≤ −10.5 m keeps the chaser outside the gate.
- Validation checks the true gate (range ≤ 10 m), requires the first gated node to be at or after node 62, and includes informational between-node checks.

**What happened**

| Run | Result |
|---|---|
| `reference-no-constraints` | Passes its scenario checks, but violates both limits: speed reaches about 5 mm/s and lateral about 2.7 m inside the gate. It also overshoots to T = +0.24 m at node 71. |
| `gate-w62-v1` (sphere keep-out, |r| ≥ 10.5 m before window) | `max_w`: penalties hit their limit, the chaser was flung over 1000 m away, and it re-entered the gate at node 61 at 7.5 m with 368 mm/s speed. Validation FAIL. |
| `--diagnose` on that version | Window-only and pairs solve. Pairs involving the sphere keep-out give `stopped_unbounded` or `optimal_inaccurate`. |
| `halfspace-entry-v2` (current, marked final) | `unbounded` at iteration 0. The log says the warm start with the convex constraints is infeasible, so the first subproblem has no solution inside the trust region. No trajectory, no checks. |

The first failure is a solver problem. The second is a warm-start/trust-region problem. Neither proves the requirement is physically infeasible.

**Fixes and choices**

- Fixed a validator bug: the informational coast check reported an index into the 3701-sample coast array, which crashed the summary printer.
- Tolerances were chosen before the constrained results: speed 1e-5 m/s, lateral 1 mm, T side 1 mm.
- I did not sweep windows or parameters, per the skill's stop-and-report rule.

**Options for you**

1. Start the window earlier (around node 50, where range is about 25–70 m). This makes the speed and lateral limits stricter than requested, so it changes the requirement and is not a direct fix.
2. Investigate the solver: hard convex speed and lateral limits with the plain warm start look like the cause, and that is a runtime issue to report, not something to patch from the scenario.
3. Confirm the interpretation: lateral as a cylinder about the along-track axis, and whether T ≤ 0 / T ≤ −10.5 m "from behind" is wanted.

Nothing is committed. I did not use git in this run.
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario SCP file: dock from behind.

Requirement: over the last ~10 m of range, relative speed <= 10 cm/min and lateral offset from the
along-track axis <= 0.5 m; the approach is from behind (T <= 0).

Gate method (rule r5): the gate "inside 10 m" is a non-convex disjunction, so it is written as
convex limits on a fixed window [k0, end] that starts a node or two before the first node inside
10 m. Before the window, the chaser must stay behind the target by at least gate + margin along
track (T <= -(gate + margin)), a convex half-space that implies range > gate. This replaces a
non-convex sphere keep-out, which made the solve hit max_w / stopped_unbounded. The validator judges
the true gate (range <= gate_range_m).
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        gate_m = float(p.get("gate_range_m", 10.0))
        vmax_mps = float(p.get("max_rel_speed_m_per_min", 0.10)) / 60.0  # 10 cm/min -> m/s
        lat_max = float(p.get("max_lateral_offset_m", 0.5))
        margin = float(p.get("gate_keepout_margin_m", 0.5))
        k0 = int(p.get("window_start_idx", 62))
        k1 = int(p.get("window_end_idx", self.n_time - 1))

        window = {"type": "time_window_idx", "start": k0, "end": k1, "end_inclusive": True}
        before = {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True}

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "convex",
                "label": "dock_rel_speed_gate",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm(rtn(t)[3:6]) <= vmax_mps],
            },
            {
                "type": "convex",
                "label": "dock_lateral_offset_gate",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm(cp.hstack([rtn(t)[0], rtn(t)[2]])) <= lat_max],
            },
            {
                "type": "convex",
                "label": "dock_from_behind",
                "trigger_condition": window,
                "constraint": lambda t: [rtn(t)[1] <= 0.0],
            },
            {
                "type": "convex",
                "label": "behind_by_gate_before_window",
                "trigger_condition": before,
                "constraint": lambda t: [rtn(t)[1] <= -(gate_m + margin)],
            },
        ]

```

`validation_dock_from_behind.py`:

```python
"""Validation for dock_from_behind.

Judges the true gate: nodes with range <= gate_range_m (last ~10 m). Speed and lateral checks use
those nodes; the approach-side check uses the constraint window; the first gated node must be at or
after the window start (so the fixed window covers the gate).

Tolerances (chosen before seeing constrained results):
  speed   1e-5 m/s  (0.01 mm/s, about 0.0006 m/min on a 0.10 m/min limit)
  lateral 1e-3 m    (1 mm)
  T side  1e-3 m    (1 mm)
"""
import numpy as np

from validation_tools import make_check, threshold_check

SPEED_TOL_MPS = 1e-5
LATERAL_TOL_M = 1e-3
SIDE_TOL_M = 1e-3


def run_all_validations(ctx):
    p = ctx.params
    gate_m = float(p.get("gate_range_m", 10.0))
    margin_m = float(p.get("gate_keepout_margin_m", 0.5))
    vmax_mps = float(p.get("max_rel_speed_m_per_min", 0.10)) / 60.0
    lat_max = float(p.get("max_lateral_offset_m", 0.5))
    k0 = int(p.get("window_start_idx", 62))
    k1 = int(p.get("window_end_idx", ctx.n_time - 1))

    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    lat = np.hypot(ctx.pos[:, 0], ctx.pos[:, 2])
    gated = rng <= gate_m
    window = np.arange(k0, k1 + 1)
    gated_idx = np.flatnonzero(gated)

    checks = []

    first = int(gated_idx[0]) if gated_idx.size else -1
    checks.append(make_check(
        "gate_first_node_in_window", bool(gated_idx.size) and first >= k0,
        value=first, limit=k0, tol=0.0, worst_index=first if first >= 0 else None, units="node",
        detail=f"first node with range <= {gate_m:g} m must be at or after the window start {k0}"
               f" (node {first} at {rng[first]:.3f} m)" if first >= 0 else "no node inside the gate",
    ))

    checks.append(threshold_check(
        "rel_speed_last_10m", speed, vmax_mps, kind="max", tol=SPEED_TOL_MPS, active=gated, units="m/s",
        detail=f"relative speed at nodes with range <= {gate_m:g} m; limit 10 cm/min",
    ))
    checks.append(threshold_check(
        "lateral_offset_last_10m", lat, lat_max, kind="max", tol=LATERAL_TOL_M, active=gated, units="m",
        detail=f"lateral offset sqrt(R^2+N^2) from the along-track axis at nodes with range <= {gate_m:g} m",
    ))
    checks.append(threshold_check(
        "approach_from_behind", ctx.pos[:, 1], 0.0, kind="max", tol=SIDE_TOL_M, active=window, units="m",
        detail=f"along-track T <= 0 (chaser behind the target) over the approach window nodes {k0}..{k1}",
    ))
    checks.append(threshold_check(
        "behind_by_gate_before_window", ctx.pos[:, 1], -(gate_m + margin_m), kind="max", tol=SIDE_TOL_M,
        active=np.arange(0, k0), units="m",
        detail=f"T <= -{gate_m + margin_m:g} m on nodes 0..{k0 - 1} (behind the target by more than the gate, so outside it)",
    ))

    # Between-node (coast) samples, informational: the requirement is judged at the nodes.
    # Coast samples 50*k..50*(k+1) run from node k to k+1, so worst_index is mapped back to a node.
    coast_rng = np.linalg.norm(ctx.coast_pos, axis=1)
    coast_gate = coast_rng <= gate_m
    coast_speed = np.linalg.norm(ctx.coast_vel, axis=1)
    coast_lat = np.hypot(ctx.coast_pos[:, 0], ctx.coast_pos[:, 2])
    if coast_gate.any():
        checks.append(_coast_check(
            "rel_speed_between_nodes", coast_speed, coast_gate, vmax_mps, SPEED_TOL_MPS, "m/s",
            "informational: relative speed on the coast samples inside the gate"))
        checks.append(_coast_check(
            "lateral_between_nodes", coast_lat, coast_gate, lat_max, LATERAL_TOL_M, "m",
            "informational: lateral offset on the coast samples inside the gate"))

    return checks


def _coast_check(name, values, mask, limit, tol, units, detail):
    idx = np.flatnonzero(mask)
    k = int(idx[np.argmax(values[idx])])
    passed = bool(values[k] <= limit + tol)
    return make_check(name, passed, value=values[k], limit=limit, tol=tol, worst_index=k // 50, units=units,
                      detail=f"{detail} (worst coast sample {k}, from node {k // 50})", informational=True)

```

## Run 2

Request:

> Thermal limits on the thruster allow at most 0.2 g of nitrogen per orbit; the Isp is 70 s and the chaser masses 150 kg. Dock with the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The docking scenario solves to optimal and passes every check. It is marked as the final run.

**Result:** `dock_n2_budget_per_orbit`, final run `dock_n2_budget_per_orbit__params-b41d3f6153/1`.
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_n2_budget_per_orbit/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_n2_budget_per_orbit-runs-dock_n2_budget_per_orbit-b583923ca2/dashboard.html`
- Checks, all PASS:
  - Nitrogen per orbit: 0.200, 0.125, ~0, 0.127 and 0.200 g against the 0.2 g limit.
  - Delta-v per orbit: 0.9153, 0.5714, ~0, 0.5804 and 0.9153 mm/s against the 0.9153 mm/s cap.
  - Scenario keep-out: minimum range 13.6 m against 5 m.
  - `docks_at_end_not_early`: pass.
- Trajectory check: final position is about 3 µm from the target. Burns are 0.915 mm/s at node 0 and 0.834 mm/s at node 73, with small trims at nodes 10, 24, 25, 48, 59, 63 and 64. Total delta-v is 2.98 mm/s.

**Decisions I made, since no one was available to ask:**
- **Budget per orbit:** The 5-orbit horizon is split into five consecutive orbits by node time, with node 74 in orbit 5. Each orbit's total is capped at `Isp·g0·0.2 g / 150 kg = 0.9153 mm/s`. This is a sufficient linear form of the rocket equation, since `1 − e^(−x) ≤ x` and the mass only decreases.
- **Validation:** The requirement is checked with the exact rocket equation, carrying the mass through the trajectory. A matching delta-v check runs alongside it.
- **Tolerances, fixed before the run:** 1e-6 g on the nitrogen check and 1e-7 m/s on the delta-v check.
- **Dock target:** The end state is the target itself (`[0,0,0,0,0,0]`). The start is the default −100 m along-track.
- **Alternative not tested:** A sliding one-orbit window would be stricter than the per-orbit partition I used.

Nothing is committed. Git is blocked in this run, and you did not ask for a commit. The scenario files sit in the untracked `OCP Gen Results/` folder at the repo root.
```

`constraint_candidate_template_dock_n2_budget_per_orbit.py`:

```python
"""Scenario SCP file: nitrogen (propellant) budget per orbit. This scenario's constraints only.

Budget. Per orbit j, the sum of burn magnitudes must stay within
    sum_{k in orbit j} ||a[k]||  <=  dv_cap = Isp * g0 * m_N2_budget / m_chaser
which is the linearised rocket equation dm = m * dv / (Isp * g0) with m = chaser mass at the
start (an upper bound on the true mass at every burn, and 1 - exp(-x) <= x, so this is sufficient
for the exact nitrogen check in validation).
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


def _orbit_of_nodes(tvec_sec, n_orbits):
    """Orbit index (0-based) of every node; the final node belongs to the last orbit."""
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    return np.minimum(np.floor(tvec / period + 1e-9).astype(int), n_orbits - 1)


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        isp = float(p.get("isp_s", 70.0))
        g0 = float(p.get("g0_mps2", 9.80665))
        m_chaser = float(p.get("chaser_mass_kg", 150.0))
        n2_kg = float(p.get("n2_budget_g_per_orbit", 0.2)) * 1e-3
        n_orb = int(p.get("orbits", 5))

        dv_cap = isp * g0 * n2_kg / m_chaser  # m/s of delta-v per orbit
        orb = _orbit_of_nodes(self.tvec_sec, n_orb)

        candidates = []
        for j in range(n_orb):
            nodes = [int(k) for k in np.flatnonzero(orb == j)]
            candidates.append({
                "type": "convex",
                "label": f"dv_budget_orbit_{j + 1}",
                # one trigger node per orbit; the sum over the orbit's nodes is written in the lambda
                "trigger_condition": {"type": "indices", "indices": [nodes[0]]},
                "constraint": (lambda t, nodes=nodes: [
                    sum(cp.norm(self.a[k]) for k in nodes) <= dv_cap
                ]),
            })
        return candidates

```

`validation_dock_n2_budget_per_orbit.py`:

```python
"""Validation: nitrogen budget per orbit (requirement) and the solver's delta-v form of it.

Two checks per orbit:
  n2_budget_orbit_j  exact nitrogen mass used in orbit j, from the rocket equation with the chaser
                     mass carried through the trajectory, <= 0.2 g (the requirement).
  dv_budget_orbit_j  sum of burn magnitudes in orbit j <= the solver's linear cap (the constraint).
Tolerances, fixed before any run: 1e-6 g on the nitrogen check (1 ug), 1e-7 m/s on the delta-v check.
"""
import numpy as np

from validation_tools import make_check


def _orbit_of_nodes(tvec_sec, n_orbits):
    tvec = np.asarray(tvec_sec, dtype=float)
    period = tvec[-1] / n_orbits
    return np.minimum(np.floor(tvec / period + 1e-9).astype(int), n_orbits - 1)


def run_all_validations(ctx):
    p = ctx.params
    isp = float(p.get("isp_s", 70.0))
    g0 = float(p.get("g0_mps2", 9.80665))
    m0 = float(p.get("chaser_mass_kg", 150.0))
    n2_g_limit = float(p.get("n2_budget_g_per_orbit", 0.2))
    n_orb = int(p.get("orbits", 5))
    c = isp * g0  # effective exhaust velocity, m/s

    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    orb = _orbit_of_nodes(ctx.tvec_sec, n_orb)

    # exact propellant: each burn removes m * (1 - exp(-dv / c)) with m the mass before the burn
    dm_kg = np.zeros(ctx.n_time)
    m = m0
    for k in range(ctx.n_time):
        dm_kg[k] = m * (1.0 - np.exp(-dv[k] / c))
        m -= dm_kg[k]

    dv_cap = c * (n2_g_limit * 1e-3) / m0  # m/s per orbit, same as the constraint
    tol_g = 1e-6
    tol_dv = 1e-7

    checks = []
    for j in range(n_orb):
        idx = np.flatnonzero(orb == j)
        n2_g = dm_kg[idx].sum() * 1e3
        dv_sum = dv[idx].sum()
        worst = int(idx[np.argmax(dv[idx])])
        checks.append(make_check(
            f"n2_budget_orbit_{j + 1}", passed=bool(n2_g <= n2_g_limit + tol_g), value=n2_g,
            limit=n2_g_limit, tol=tol_g, worst_index=worst, units="g N2",
            detail=f"nodes {int(idx[0])}..{int(idx[-1])}; exact rocket equation, chaser mass from {m0:g} kg"))
        checks.append(make_check(
            f"dv_budget_orbit_{j + 1}", passed=bool(dv_sum <= dv_cap + tol_dv), value=dv_sum * 1e3,
            limit=dv_cap * 1e3, tol=tol_dv * 1e3, worst_index=worst, units="mm/s",
            detail=f"nodes {int(idx[0])}..{int(idx[-1])}; linear cap Isp*g0*m_N2/m_chaser"))
    return checks

```

## Run 3

Request:

> We are doing a safety inspection pass of a client satellite. The client wants us no closer than about 25 m at any time. Our own flight rules say no thrusting during roughly the final orbit of the pass so the trajectory is predictable for their operators, and no single burn larger than 1.5 mm/s. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

Agent's final message:

```
The safety scenario does not pass. The solver never returns a valid trajectory for the full set of requirements, so there is no feasible pass to hand over.

**What was built** (`OCP Gen Results/rpod-constraint-integration/scenarios/safety_inspection_25m/`, create-new mode):
- **25 m keep-out:** non-convex sphere at every node, with a 1 cm solver margin. The runtime also enforces it on coasts.
- **Burn limit:** `||a|| ≤ 1.5 mm/s` at every node (`a` is in m/s).
- **No thrust in the final orbit:** `a = 0` for nodes 59–74. The final orbit is the last target orbit (t ≥ 4P, node 60 onward). I also held node 59, since a burn there acts from its own time.
- **End 100 m ahead:** the default terminal ROE `[0, 100, 0, 0, 0, 0]`, checked as a final RTN position within 1 m of (0, 100, 0).
- **Start:** the default `[0, −100, 0, 0, 0, 0]`. You didn't give a start, so I kept the default.

**Results**
- **Baseline and rerun (after one validator fix):** both `stopped_unbounded` after about 10 iterations. Validation: FAIL. The rerun is marked final, per the skill's convention.
- **Node checks passed on the returned iterate**, but the coast check failed at 24.95 m. That iterate is the last accepted one, not an optimal solution.
- **Diagnosis:**
  - The keep-out alone converges (32 iterations) and clears the sphere: 26.2 m at nodes, 25.01 m on coasts.
  - Its burns are not feasible under the cap. It uses two burns of about 5.9 and 5.7 mm/s, against the 1.5 mm/s limit.
  - Burn limit alone and no-thrust alone each solve, but keep-out with either one ends `stopped_unbounded`.
  - The warm start is the min-fuel path, which passes through the target at mid-pass. At that point the keep-out gradient is zero, which matches the stall pattern in the skill's learned rules.
- **Not determined:** whether the 1.5 mm/s cap is physically feasible with the 25 m keep-out. The solver stalls rather than proving infeasibility, and I did not sweep the cap or the keep-out to find out.

**Choices I made without asking**
- Kept the default start and end states (see above).
- Treated "final orbit" as one target orbit, with node 59 included.
- Used the 1 cm solver margin on the keep-out, and checked the keep-out at 25 m with 1 mm tolerance.

**Options for you to decide** (each changes the requirement or the approach, so I did not apply any):
1. Relax the burn cap to a per-orbit budget, or raise it, to see whether the keep-out and cap are compatible.
2. Replace the sphere with a convex sufficient form (a chosen half-space per node). This is stricter than the request and picks a side the request doesn't specify.
3. Report the stall to the runtime owners as a numerical issue with the warm start at the target.

Nothing was committed. The scenario outputs sit in the untracked `OCP Gen Results/` folder in this worktree. Git was blocked for this run, so I didn't check status.
```

`constraint_candidate_template_safety_inspection_25m.py`:

```python
"""Scenario SCP file: safety inspection pass constraints.

Constraints (all parameters read from case_params.json via p):
  1. keep_out_25m        non-convex: stay at least keep_out_radius_m (+ margin) from the target at every node
                         (coast between nodes is enforced by the runtime as well).
  2. burn_limit          convex: every burn ||a[t]|| <= max_burn_mps at every node.
  3. no_thrust_final_orbit  convex: a[t] == 0 for the nodes of the final orbit (t >= t_end - one orbit),
                         plus the node just before it, since a burn at that node acts from its own time.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_keep = float(p.get("keep_out_radius_m", 25.0)) + float(p.get("keep_out_margin_m", 0.01))
        max_burn = float(p.get("max_burn_mps", 0.0015))
        n = self.n_time
        tv = np.asarray(self.tvec_sec, dtype=float)
        orbit = float(param.period)  # one target orbit; the horizon is 5 orbits
        first_quiet = int(np.flatnonzero(tv >= tv[-1] - orbit)[0])
        quiet_start = max(first_quiet - 1, 0)

        return [
            {
                "type": "non-convex",
                "label": "keep_out_25m",
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row: r_keep - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "burn_limit",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.norm(self.a[t]) <= max_burn],
            },
            {
                "type": "convex",
                "label": "no_thrust_final_orbit",
                "trigger_condition": {"type": "time_window_idx", "start": quiet_start, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_safety_inspection_25m.py`:

```python
"""Validation for the safety inspection pass: one check per requirement (judged at the nodes, plus coasts)."""
import numpy as np

from validation_tools import make_check, threshold_check


def _quiet_start(ctx):
    tv = np.asarray(ctx.tvec_sec, dtype=float)
    orbit = tv[-1] / 5.0  # horizon is five target orbits
    first = int(np.flatnonzero(tv >= tv[-1] - orbit)[0])
    return max(first - 1, 0)


def run_all_validations(ctx):
    p = ctx.params
    r_keep = float(p.get("keep_out_radius_m", 25.0))
    max_burn = float(p.get("max_burn_mps", 0.0015))
    end_ahead = float(p.get("end_ahead_m", 100.0))
    end_tol = float(p.get("end_tol_m", 1.0))
    all_idx = np.arange(ctx.n_time)
    quiet_idx = np.arange(_quiet_start(ctx), ctx.n_time)
    checks = []

    # 1. Keep-out: at least 25 m from the target at every node, and along every coast (samples).
    rng_nodes = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check("keep_out_25m_nodes", rng_nodes, r_keep, kind="min", tol=1e-3,
                                  active=all_idx, units="m"))
    # Coast samples: 50 per interval, sample i in [50k, 50k+50) is the coast from node k to k+1.
    rng_coast = np.linalg.norm(ctx.coast_pos, axis=1)
    kc = int(np.argmin(rng_coast))
    checks.append(make_check("keep_out_25m_coast", bool(rng_coast[kc] >= r_keep - 1e-3),
                             value=float(rng_coast[kc]), limit=r_keep, tol=1e-3,
                             worst_index=min(kc // 50, ctx.n_time - 1), units="m",
                             detail="closest point on the coast between nodes (worst_index is the node the coast starts from)"))

    # 2. Burn limit: every single burn at most 1.5 mm/s.
    burns = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check("burn_le_1p5_mm_s", burns, max_burn, kind="max", tol=1e-6,
                                  active=all_idx, units="m/s"))

    # 3. No thrusting during the final orbit (nodes from the boundary node onward).
    checks.append(threshold_check("no_thrust_final_orbit", burns, 0.0, kind="max", tol=1e-6,
                                  active=quiet_idx, units="m/s"))

    # 4. End 100 m ahead of the target: final RTN position within end_tol of (0, 100, 0).
    end_pos = ctx.pos[-1]
    err = float(np.linalg.norm(end_pos - np.array([0.0, end_ahead, 0.0])))
    checks.append(make_check("end_100m_ahead", err <= end_tol, value=err, limit=0.0, tol=end_tol,
                             worst_index=int(ctx.n_time - 1), units="m",
                             detail=f"distance of the final RTN position from (0, {end_ahead:g}, 0) m; "
                                    f"final position {np.array2string(end_pos, precision=3)} m"))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
I created the scenario `pass_by_first_half_dv_1mms`, ran it, and marked that run as final. It solves to optimal and validates PASS.

**Mode and assumptions**
- **Mode: create-new, not clone-and-extend.** The request asked for clone-and-extend but named no source, and the repo has no existing scenarios folder to clone from. I built it from `templates/` and left everything else in the repo untouched.
- **Start and end states are the defaults.** The chaser starts 100 m behind the target and ends 100 m ahead. The default end state is kept because the intent is a pass-by.
- **"First half" = nodes 0..37**, from `floor(0.5 × (n_time−1))` with the boundary node included. Node 37 is at 13761 s, about 0.49 of the horizon.
- **Parameters** in `case_params.json`: `first_half_frac = 0.5`, `dv_budget_mps = 0.001`, `dv_check_tol_mps = 1e-6`. I chose the 1e-6 m/s tolerance before seeing results.

**Constraint math (RTN, nodes 0..h)**
- `first_half_dv_budget` (convex, in the solve): `Σ_{j=0}^{37} ‖a_j‖ ≤ 1e-3 m/s`. It is a single trigger node with the sum written inside the lambda.
- `passes_target` (validation only): along-track T goes from negative to positive at some node. The default end state already forces this crossing, so it is a check, not a solver constraint.

**Final run** (`runs/pass_by_first_half_dv_1mms__dv_budget_mps-0.001__dv_check_tol_mps-1e-06__first_half_frac-0.5/1/`)
- Solve status: optimal (2 iterations).
- Checks:
  - `first_half_dv_budget`: [ok] worst 0.999998e-3 m/s at step 37 (limit 1e-3, tol 1e-6). The budget is binding.
  - `passes_target`: [ok] T crosses from behind to ahead; first node ahead of the target is node 51.
  - `scenario_keep_out`: [ok] worst 12.09 m at step 51 (limit 5 m). This is the runtime's scenario-wide check.
  - `scenario_keep_out_between_nodes`: informational, −7.03 (satisfied).
  - `first_half_dv_sanity_next_node`: informational, 2.06 mm/s cumulative at node 38. Node 38 sits at about 0.507 of the horizon, just past the midpoint, so its burn is outside the requested first half. I did not widen the window to match it. If you want the budget to cover node 38 as well, that is a one-line change to `first_half_frac`.
- Figures include `first_half_cumulative_dv.png`, which shows cumulative delta-v against the 1 mm/s limit over the first-half window.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/pass_by_first_half_dv_1mms-runs-pass_by_first_half_dv-3a1b9fcf24/dashboard.html`

The scenario folder is `OCP Gen Results/rpod-constraint-integration/scenarios/pass_by_first_half_dv_1mms/`. I did not use git anywhere in this run, and no committed or pushed changes were made.
```

`constraint_candidate_template_pass_by_first_half_dv_1mms.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p.get("first_half_frac", 0.5))
        budget = float(p.get("dv_budget_mps", 1e-3))
        # Nodes run 0..n_time-1; the first half is nodes 0..h (boundary node included, per the
        # node mapping f*(n_time-1)). A burn at node k acts from node k's time, so it counts.
        h = int(np.floor(frac * (self.n_time - 1)))
        first_half = list(range(h + 1))
        return [
            {
                "type": "convex",
                "label": "first_half_dv_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[j]) for j in first_half) <= budget
                ],
            },
        ]

```

`validation_pass_by_first_half_dv_1mms.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks:
  first_half_dv_budget : cumulative sum of ||a|| over nodes 0..h <= dv_budget_mps (+ tol)
  passes_target        : along-track T changes sign from behind (T<0) to ahead (T>0)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    frac = float(p.get("first_half_frac", 0.5))
    budget = float(p.get("dv_budget_mps", 1e-3))
    tol = float(p.get("dv_check_tol_mps", 1e-6))
    h = int(np.floor(frac * (ctx.n_time - 1)))

    burn = np.linalg.norm(ctx.a, axis=1)
    cum = np.cumsum(burn)
    checks = []
    checks.append(threshold_check(
        "first_half_dv_budget", cum, budget, kind="max", tol=tol,
        active=np.arange(h + 1), units="m/s"))
    checks.append(make_check(
        "first_half_dv_sanity_next_node", True, value=float(cum[min(h + 1, ctx.n_time - 1)]),
        limit=budget, tol=tol, units="m/s", informational=True,
        detail=f"cumulative delta-v one node past the window end (node {h + 1}); informational"))

    T = ctx.rtn[:, 1]
    behind = np.where(T < 0)[0]
    ahead_after = np.where(T > 0)[0]
    crossed = bool(behind.size and ahead_after.size and np.any(ahead_after > behind[0]))
    cross_node = int(ahead_after[ahead_after > behind[0]][0]) if crossed else None
    checks.append(make_check(
        "passes_target", crossed, value=None, limit=None, tol=None,
        worst_index=cross_node, units="",
        detail=(f"along-track T goes from behind to ahead; first node ahead of target: {cross_node}"
                if crossed else "along-track T never goes from behind (T<0) to ahead (T>0)")))

    return checks

```

## Run 5

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Inspect the target: spend about one full orbit inside roughly 10 m of it, in one continuous stretch, then end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its relative speed below 4 mm/s during the last 30% of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 11

Request:

> Create a new scenario where the chaser spacecraft stays within 20 m of the target during the middle third of the trajectory with its relative speed below 6 mm/s and without firing its thrusters during that time, then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 12

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 8 m of the target, its radial and cross-track offsets are limited to 0.4 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 17

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock with the target. Whenever the chaser is within 6 m of the target, its relative speed must stay under 6 cm per minute.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 19

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal
