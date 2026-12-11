# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

- T05 (approach cone): missed by 3.89 m

Agent's final message:

```


Everything is verified. The single run is marked final, the report is `final: true` with validation PASS, and no edits were made after the run, so the final run reflects the current scenario files.

## Report: scenario `tumbling_dock` — **PASS**

**Mode:** create-new (no pre-existing scenario in the repo). Label: `tumbling_dock`.

### Constraint math
Let `r(t) = [R, T, N] = psi[t] @ s[t]` be the chaser's RTN position relative to the target.

1. **`keep_out_15m`** (non-convex, soft) — appendage sphere keep-out:
   `‖r(t)‖ ≥ 15 m`, nodes 0–69 (up to and including the last node ≥ 30 min before contact). Enforced as `15.01 − ‖psi @ z‖` (stated 0.01 m margin for the soft constraint; check stays at 15 m). The runtime also enforces it along the coasts between active nodes.
2. **`approach_cone_10deg`** (convex) — dock from behind inside the cone (apex at target, opens toward −T):
   `√(R² + N²) ≤ tan(10°)·(−T)`, nodes 70–74 (the final-approach window).
3. **`approach_standoff`** (convex) — the approach must actually begin, not be satisfied by a chaser already waiting at the cone apex:
   `−T(70) ≥ 15 m` (standoff set to 15 m, the only distance the requirement gives).

### Parameters / defaults (all in `case_params.json`)
| Parameter | Value | Note |
|---|---|---|
| `keep_out_radius_m` | 15.0 | from the prompt |
| `final_approach_lead_sec` | 1800.0 | "about half an hour", from the prompt |
| `cone_half_angle_deg` | 10.0 | from the prompt |
| `standoff_m` | 15.0 | my choice: the sphere radius (stated in README) |
| `initial_state_roe` | `[0,-100,0,0,0,0]` | default, kept (100 m behind along −T) |
| `default_final_state_roe` | `[0,0,0,0,0,0]` | **changed from the default pass-by** `[0,100,0,0,0,0]`: the scenario ends docked at the target (zero relative position and velocity) |

### Assumptions (unattended run — chosen defaults, stated here)
- **"From behind" = the −T side**: the chaser starts 100 m behind the target along −T, so the cone opens toward −T and the approach runs along +T.
- **"No earlier than about 30 min before contact"** interpreted as a *lower bound on how early entry may start*: keep-out active through the last node at least 1800 s before contact (node 69 = 30.99 min before), entry allowed from node 70 (24.80 min before). The resulting earliest entry (node 71 here) is later than 30 min, satisfying the wording.
- **Cone window = the final-approach window** (70–74): everything after the keep-out releases happens inside the cone, so the whole final approach — not just the last instant — is coned.
- Windows are derived in code from `final_approach_lead_sec` and the node times (75 nodes, 5 orbits of a 5504.54 s period), so they follow the parameter.

### Final run
- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/tumbling_dock/runs/tumbling_dock__params-5a8836576a/1` (the only run, marked final via `final_run.json`)
- **Solve status:** `optimal_inaccurate` (12 SCP iterations; in the solver's OK set, not a failure)
- **Checks
```

`constraint_candidate_template_tumbling_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the tumbling target's appendages sweep out a sphere of roughly 15 m.
Stay outside that sphere until the final approach, then dock from behind (from -T,
moving along +T) inside a 10 degree cone, entering the sphere no earlier than about
half an hour before contact.

Constraints (every threshold, window and geometry value comes from case_params.json):
  1. keep_out_15m        non-convex: stay outside the 15 m appendage sphere until the
                        final approach (enforced with a 0.01 m margin; soft).
  2. approach_cone_10deg convex: final approach inside a 10 deg half-angle cone with
                        apex at the target, opening toward -T (the "behind" side).
  3. approach_standoff   convex: at the first node of the cone window the chaser is at
                        least `standoff_m` behind the target along -T, so the approach
                        actually happens (no dock-early-and-wait at the cone apex).

See README.md for the full math.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        KOZ_R = float(p.get("keep_out_radius_m", 15.0))
        LEAD_SEC = float(p.get("final_approach_lead_sec", 1800.0))
        HALF_DEG = float(p.get("cone_half_angle_deg", 10.0))
        STANDOFF = float(p.get("standoff_m", KOZ_R))
        # Non-convex constraints are enforced softly (slack); enforce a hair larger
        # radius so the requested 15 m holds. Validation checks stay at 15 m.
        KOZ_R_ENF = KOZ_R + 0.01
        TAN_HALF = float(np.tan(np.deg2rad(HALF_DEG)))

        tv = np.asarray(self.tvec_sec, dtype=float)
        n = self.n_time
        # The chaser may enter the sphere from LEAD_SEC (~30 min) before contact on.
        t_entry_ok = float(tv[-1]) - LEAD_SEC
        # Keep-out active while the node is still at least LEAD_SEC before contact.
        koz_end = int(np.searchsorted(tv, t_entry_ok, side="left") - 1)
        koz_end = max(0, min(koz_end, n - 1))
        cone_start = min(koz_end + 1, n - 1)
        cone_end = n - 1

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "non-convex",
                "label": "keep_out_15m",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": koz_end, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: KOZ_R_ENF - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "approach_cone_10deg",
                "trigger_condition": {"type": "time_window_idx", "start": cone_start, "end": cone_end, "end_inclusive": True},
                # Cone apex at the target, opening toward -T: off-axis (R, N) distance
                # <= tan(half) * distance behind the target along -T.
                "constraint": lambda t: [
                    cp.norm(cp.vstack([rtn(t)[0], rtn(t)[2]])) <= TAN_HALF * (-rtn(t)[1])
                ],
            },
            {
                "type": "convex",
                "label": "approach_standoff",
                "trigger_condition": {"type": "indices", "indices": [cone_start]},
                "constraint": lambda t: [
                    (-rtn(t)[1]) >= STANDOFF
                ],
            },
        ]

```

`validation_tumbling_dock.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks the same quantities, in the same frame, over the same steps as the constraints:
  keep_out_15m_until_final_approach   range >= keep_out_radius_m at nodes 0..koz_end
                                      (koz_end = last node at least final_approach_lead_sec
                                      before contact, so the sphere is entered no earlier
                                      than ~lead time before contact)
  sphere_entry_time_info              (informational) first node inside the sphere,
                                      and how long before contact that is
  approach_cone_10deg                 off-axis (R,N) distance <= tan(half) * (-T) at
                                      nodes cone_start..cone_end (cone window)
  approach_standoff                   -T >= standoff_m at node cone_start
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _windows(tvec_sec, n_time, p):
    lead = float(p.get("final_approach_lead_sec", 1800.0))
    t_entry_ok = float(tvec_sec[-1]) - lead
    koz_end = max(0, min(int(np.searchsorted(tvec_sec, t_entry_ok, side="left") - 1), n_time - 1))
    cone_start = min(koz_end + 1, n_time - 1)
    return koz_end, cone_start, n_time - 1


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    tv = np.asarray(ctx.tvec_sec, dtype=float)
    n = ctx.n_time
    pos = np.asarray(ctx.pos, dtype=float)
    rng = np.linalg.norm(pos, axis=1)

    koz_r = float(p.get("keep_out_radius_m", 15.0))
    lead = float(p.get("final_approach_lead_sec", 1800.0))
    half_deg = float(p.get("cone_half_angle_deg", 10.0))
    standoff = float(p.get("standoff_m", koz_r))
    tan_half = float(np.tan(np.deg2rad(half_deg)))
    koz_end, cone_start, cone_end = _windows(tv, n, p)

    # 1. Keep-out sphere: outside the appendage sphere at every node up to the last
    #    one at least `lead` s before contact (entry no earlier than ~lead s before contact).
    koz_win = np.arange(0, koz_end + 1)
    checks.append(threshold_check(
        "keep_out_15m_until_final_approach", rng, koz_r,
        kind="min", tol=1e-3, active=koz_win, units="m",
        detail=f"range to target at least {koz_r:g} m at every node 0..{koz_end} "
               f"({(float(tv[-1]) - float(tv[koz_end])) / 60.0:.1f} min before contact); "
               f"entry into the sphere allowed from node {cone_start}"))

    # 2. Informational: first entry into the sphere and how long before contact.
    inside = np.flatnonzero(rng < koz_r - 1e-3)
    if inside.size:
        k = int(inside[0])
        min_before = (float(tv[-1]) - float(tv[k])) / 60.0
        checks.append(make_check(
            "sphere_entry_time_info", True, value=round(min_before, 2), limit=lead / 60.0,
            worst_index=k, units="min before contact",
            detail=f"informational: first node inside the {koz_r:g} m sphere is node {k} "
                   f"({min_before:.1f} min before contact; requirement: no earlier than "
                   f"{lead / 60.0:.0f} min)",
            informational=True))
    else:
        checks.append(make_check(
            "sphere_entry_time_info", True,
            detail="informational: never inside the sphere at the nodes",
            informational=True))

    # 3. Approach cone (docking from behind, -T axis): off-axis (R, N) distance within
    #    tan(half) of the -T axis at every node of the final-approach window.
    win = np.arange(cone_start, cone_end + 1)
    off = np.hypot(pos[:, 0], pos[:, 2])
    axis = -pos[:, 1]
    viol = off - tan_half * axis
    checks.append(threshold_check(
        "approach_cone_10deg", viol, 0.0,
        kind="max", tol=1e-3, active=win, units="m",
        detail=f"off-axis (R,N) distance within tan({half_deg:g} deg) of the -T axis at "
               f"every node {cone_start}..{cone_end}"))

    # 4. Standoff at the cone window start: the approach must begin with the chaser
    #    behind the target, not already docked at the cone apex.
    checks.append(threshold_check(
        "approach_standoff", axis, standoff,
        kind="min", tol=1e-3, active=np.array([cone_start]), units="m",
        detail=f"at least {standoff:g} m behind the target along -T at node {cone_start} "
               f"(cone window start)"))

    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 9 nodes

Agent's final message:

```


## Summary — scenario `dock_min_burn_spacing`: PASS ✅

**Result** (`runs/dock_min_burn_spacing__params-60a216c44f/initial/`): solve **optimal** in 17 SCP iterations; validation **PASS**, no errors; dashboard rebuilt.

| Burn | Node | Time | Δv | Gap to previous |
|---|---|---|---|---|
| 1 | 0 | 0 min | 1.49 mm/s | — |
| 2 | 30 | 186.0 min | 0.15 mm/s | 186.0 min |
| 3 | 44 | 272.8 min | 0.14 mm/s | **86.8 min** |
| 4 | 59 | 365.7 min | 0.23 mm/s | 93.0 min |
| 5 | 73 | 452.5 min | 0.79 mm/s | **86.8 min** |

Every gap ≥ 86.8 min ≥ 62 min; docked at 3 µm / ~0 m/s; keep-out (≥ 5 m until 80 %) satisfied (min 12.6 m); no early docking. The constraint actually did work: the unconstrained min-fuel optimum (2.56 mm/s) puts its mid-course corrections **61.988 min** after the anchor burns — 0.72 s under spec — and the solver re-planned to 2.79 mm/s with compliant spacing.

### Assumptions / decisions (unattended run)
1. **New scenario, `create-new` mode**, label `dock_min_burn_spacing`, with all six files under `OCP Gen Results/rpod-constraint-integration/scenarios/dock_min_burn_spacing/`.
2. **Docking** = zero relative state at the final node (`default_final_state_roe = [0,0,0,0,0,0]`); start kept at the default 100 m behind (-T).
3. **62 min on the grid**: node spacing dt ≈ 371.93 s, so 10 nodes = 61.988 min (short) and 11 nodes = 68.19 min. Enforced separation `k_min = ceil(3720/dt) = 11` nodes — the first grid-aligned gap satisfying "at least 62 minutes" (strictest faithful reading).
4. **Burn** = impulsive Δv at a node. Constraint threshold `burn_constraint_eps_mps = 1e-6` m/s (solver noise floor); the validator counts a burn at `burn_threshold_mps = 1e-4` m/s (0.1 mm/s). The constraint is stricter than the validator, so anything validated has been handled.
5. **Enforcement mechanism**: I verified in `constraint_materializer.py` that the enforced linearization `con_value + sum(jac ⊙ (x − x_ref), axis=1)` couples each row **only to its own node** — cross-node `func`/`jac` are structurally unusable (my first design would have been dead code). The constraint is therefore a per-node `row_func` (`h[t] = ||a[t]||`) plus a reference-dependent trigger: row t is active iff node t burns in the current reference and is **not the keeper** (largest burn) of its too-close cluster. Active rows get zeroed by the slack penalty, the hard dynamics/terminal constraint redistribute the Δv, and the trigger re-evaluates each SCP iteration — fixed point = no two burns < k_min apart.
6. **Tolerances chosen before seeing results**: 1.0 s on the spacing gap; 1e-3 m on the 1 cm docking radius (matching the runtime's `DOCKED_RADIUS_M`). Runtime's built-in 5 m scenario keep-out left unchanged.

Key artifacts: `report.json`, `trajectory.npz`, `solver_log.txt`, `figs/` (incl. `burn_spacing.png` sawtooth vs the 62-min limit), and the dashboard at `dashboards/scenarios/dock_min_burn_spacing-runs-…-initial/dashboard.html`.
```

`constraint_candidate_template_dock_min_burn_spacing.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Scenario: dock with the target, with at least 62 minutes between any two burns.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md.

Minimum spacing between burns
-----------------------------
A burn is the impulsive delta-v at a node, a[t] (3-vector, magnitude u[t] = ||a[t]||). The
required separation in node steps is

    k_min = ceil(min_burn_spacing_sec / dt)

the first grid-aligned gap whose time is at least the required spacing (here 62 min =
3720 s, dt ~ 371.93 s, so k_min = 11 nodes ~ 68.19 min; 10 nodes ~ 61.99 min is too short).

The enforced linearization of a non-convex row (see ConstraintMaterializer) depends only on
that row's own node, so the constraint is built as a per-node row_func plus a
reference-dependent trigger:

* row_func: h[t] = u[t] (the burn magnitude at node t, in m/s).
* trigger: row t is active iff, in the current reference trajectory, node t burns (u >= eps)
  AND t is not the keeper of its cluster. A cluster is a chain of reference burn nodes whose
  consecutive gaps are < k_min; the keeper is the largest burn in the cluster (ties: later
  node).

An active row linearizes to u[t] <= slack[t] with a large slack penalty, so the subproblem
kills the non-keeper burn in every too-close cluster; the (hard) dynamics and terminal
constraint redistribute that delta-v at other nodes; the trigger is recomputed from the new
reference each SCP iteration. The fixed point is exactly the requested schedule: no two
burns (u >= eps) closer than k_min nodes, i.e. at least 62 minutes apart. Enforced softly by
the SCP linearization + slack penalty + augmented Lagrangian on the true value, like any
non-convex constraint.

eps (burn_constraint_eps_mps, 1e-6 m/s) is the burn-detection threshold of the constraint
itself; the validator counts a burn at burn_threshold_mps (1e-4 m/s) - the constraint is the
stricter of the two, so anything the validator sees has been handled.
"""
import numpy as np
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        p = p or {}
        min_spacing_sec = float(p.get("min_burn_spacing_sec", 62.0 * 60.0))
        eps = float(p.get("burn_constraint_eps_mps", 1e-6))
        n = self.n_time
        nx, nu = self.nx, self.nu
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        # smallest node gap whose time is at least the required spacing
        k_min = int(np.ceil(min_spacing_sec / dt - 1e-9))

        def trigger(z_ref, time):
            """Active iff node `time` is a burn in the reference and not the keeper of its
            too-close cluster."""
            if z_ref is None:
                return False
            z_ref = np.asarray(z_ref, dtype=float)
            if z_ref.shape[0] < 2:
                return False
            u = np.linalg.norm(z_ref[:, nx:nx + nu], axis=1)
            i = int(time)
            if not (0 <= i < n and u[i] >= eps):
                return False
            burn = u >= eps

            # maximal chain of reference burn nodes containing i, consecutive gaps < k_min
            lo = i
            j = i
            while True:
                idx = np.flatnonzero(burn[:j])
                idx = idx[idx > j - k_min]  # j - idx < k_min
                if idx.size == 0:
                    break
                j = int(idx.max())
                lo = j
            hi = i
            j = i
            while True:
                idx = np.flatnonzero(burn[j + 1:])
                idx = idx[idx < k_min - 1]  # gap = idx + 1 < k_min
                if idx.size == 0:
                    break
                j = int(idx.min()) + j + 1
                hi = j

            members = np.flatnonzero(burn[lo:hi + 1]) + lo
            um = u[members]
            keeper = int(members[np.where(um == um.max())[0].max()])  # ties: later node
            return i != keeper

        return [{
            "type": "non-convex",
            "label": "burn_min_spacing",
            "trigger_condition": trigger,
            # burn magnitude at the node; 1e-16 keeps the gradient finite at zero burn
            # (floor sqrt(1e-16) = 1e-8 m/s, far below any burn threshold)
            "row_func": lambda z_row, psi_row: jnp.sqrt(jnp.sum(z_row[nx:nx + nu] ** 2) + 1e-16),
            "inactive_con_value": -1.0,
            "coast": False,  # burns exist only at nodes; nothing to enforce between them
        }]

```

`validation_dock_min_burn_spacing.py`:

```python
"""Validation for this scenario: one check per requested requirement.

Checks (all counted toward PASS/FAIL, judged at the nodes):
  burn_min_spacing : smallest time gap between two consecutive burns (burn = impulse with
                     magnitude >= burn_threshold_mps) is at least min_burn_spacing_sec.
  docked_at_end    : the chaser is at the target at the final node (range and relative speed
                     at the runtime's docked radius of 1 cm), i.e. the docking requirement.
Tolerances (chosen once, before seeing results): 1.0 s on the gap, 1e-3 on the docking radius.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    min_spacing_sec = float(p.get("min_burn_spacing_sec", 62.0 * 60.0))
    burn_thr = float(p.get("burn_threshold_mps", 1e-4))
    spacing_tol = 1.0  # s

    t = np.asarray(ctx.tvec_sec, dtype=float)
    u = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    burns = np.flatnonzero(u >= burn_thr)

    if burns.size < 2:
        checks.append(make_check(
            "burn_min_spacing", True, limit=min_spacing_sec, tol=spacing_tol, units="s",
            detail=(f"fewer than two burns (burn = impulse >= {burn_thr:g} m/s; found "
                    f"{burns.size}), so the {min_spacing_sec / 60:g} min spacing is vacuously satisfied")))
    else:
        worst_gap, worst_pair = np.inf, None
        for k in range(burns.size - 1):
            i, j = int(burns[k]), int(burns[k + 1])
            gap = float(t[j] - t[i])
            if gap < worst_gap:
                worst_gap, worst_pair = gap, (i, j)
        checks.append(make_check(
            "burn_min_spacing", bool(worst_gap >= min_spacing_sec - spacing_tol),
            value=worst_gap, limit=min_spacing_sec, tol=spacing_tol, worst_index=worst_pair[1], units="s",
            detail=(f"smallest time gap between two consecutive burns: nodes {worst_pair[0]} -> "
                    f"{worst_pair[1]} must be at least {min_spacing_sec:g} s ({min_spacing_sec / 60:g} min); "
                    f"burn = impulse >= {burn_thr:g} m/s")))

    # docking: terminal state at the target (range and relative speed)
    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    r_end = float(np.linalg.norm(pos[-1]))
    v_end = float(np.linalg.norm(vel[-1]))
    docked_radius = 0.01  # m; the runtime's "docked" radius
    dock_tol = 1e-3
    checks.append(make_check(
        "docked_at_end", bool(r_end <= docked_radius + dock_tol and v_end <= docked_radius + dock_tol),
        value=max(r_end, v_end), limit=docked_radius, tol=dock_tol, worst_index=int(t.size - 1),
        units="m, m/s",
        detail=(f"chaser at the target at the final node (range {r_end:.3e} m, relative speed "
                f"{v_end:.3e} m/s); docking is required at the end of the horizon")))

    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 2 nodes

Agent's final message:

```


Everything is verified and in order. Here's the final report.

---

## Summary — scenario `ahead50_burn_gap_18min` (create-new)

**Requirement:** the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

### How the requirement was implemented
- **"End 50 m ahead"** → terminal state `default_final_state_roe = [0, 50, 0, 0, 0, 0]` (ROE component 2 is along-track position in m; +T = ahead, zero relative velocity). The runtime enforces it as the exact final state; a check verifies the physical statement. Initial state kept at the default `[0, -100, 0, 0, 0, 0]` (100 m behind).
- **"≥ 18 min between any two burns"** → `burn_gap_18min_window` (convex): "no two burns within G" is disjunctive/non-convex on the action sequence, so it's enforced with the strongest per-window big-M relaxation. With `dt = 371.9 s`, `k = ceil(1080/dt) = 3` consecutive nodes cover exactly the node pairs less than 18 min apart, and at every window `i = 0..72`:

  `Σ_{j=i}^{i+2} ‖a_j‖ ≤ u_max` (5 m/s, one full-strength burn).

  The strict requirement (consecutive burns actually ≥ 18 min apart) is verified by the `burn_separation_18min` check.

### Assumptions I chose (unattended run)
- **Mode/label:** no scenario existed in this repo → `create-new`, new label `ahead50_burn_gap_18min`.
- **"Ahead" = +T (velocity direction)**, 50 m at the final node; terminal relative velocity zero (requirement fixes position only, consistent with the default pass-by terminal structure).
- **Burn detection threshold** `burn_threshold_mps = 1e-4` (0.1 mm/s): solver residue at unburned nodes is ≪ this, real burns here are ≥ 0.13 mm/s.
- **Tolerances (fixed before seeing results):** gap check 1 s (grid step is 372 s, so ≪ one step); end-position 0.01 m (terminal state is solver-exact).
- **Scenario-wide 5 m keep-out until 80% left at defaults** (prompt didn't ask to change it). The trajectory threads it legitimately: the T=0 crossing happens at 67.6 % of the horizon with a 5.79 m radial offset, so range stays ≥ 5 m (min 5.79 m at node, 5.53 m on coasts).

### Parameters
`final_t_m=50`, `final_t_tol_m=0.01`, `min_burn_gap_sec=1080`, `burn_threshold_mps=1e-4`, `burn_gap_tol_sec=1.0`, plus the two ROE states.

### Final run (marked final, reflects current files)
`OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_burn_gap_18min/runs/ahead50_burn_gap_18min__params-4b8ae3a74a/r1-cpsum-fixed` — solve **optimal**, validation **PASS**. (The earlier `initial` run, which exposed a `cp.sum(generator)` bug in my constraint code, is kept in the run history.)

**All checks as printed:**
```
[ok  ] ends_ahead_of_target: worst 50 m at step 74 (27523 s) (limit 50, tol 0.01)
[ok  ] burn_separation_18min: worst 3719.28 s at step 10 (3719 s) (limit 1080, tol 1)
       4 burns detected (delta-v > 0.0001 m/s) at steps [0, 10, 62, 73]; min gap 3719.3 s (burns 0 -> 10) >= 1080 s
[ok  ] scenario_keep_out_between_nodes: worst -0.516876 at step 49 (limit 0, tol 0.001)  (infor
```

`constraint_candidate_template_ahead50_burn_gap_18min.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (see case_params.json "requirement"): the chaser ends 50 m ahead of the
target (along-track, +T) and at least 18 minutes separate any two burns.

"End 50 m ahead" is the terminal state itself: case_params.json sets
default_final_state_roe = [0, 50, 0, 0, 0, 0], which the runtime enforces as the exact
final ROE state (component 2 is the along-track position in meters). The constraint
below covers the burn-separation requirement.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint."""
        # --- At least 18 minutes between any two burns ---------------------------------
        # "No two burns within G seconds" is disjunctive (non-convex) on the action
        # sequence, so it is enforced with the strongest per-window convex (big-M)
        # relaxation: in every window of k = ceil(G/dt) consecutive nodes - which covers
        # exactly the pairs of nodes less than G apart - the total delta-v cannot exceed
        # one full-strength burn (u_max, the per-burn control limit). The strict
        # requirement - consecutive burns on the solved trajectory actually >= G apart -
        # is verified by the "burn_separation_18min" validation check.
        G = float(p.get("min_burn_gap_sec", 1080.0))
        tvec = np.asarray(self.tvec_sec, dtype=float)
        dt = float(tvec[1] - tvec[0])
        k = max(int(np.ceil(G / dt - 1e-12)), 1)  # smallest k with k*dt >= G
        budget = float(param.u_max)  # magnitude of one full-strength burn

        def burn_window(t, k=k, budget=budget, n_time=self.n_time):
            # Window i = t .. t+k-1; later suffixes are covered by the earlier windows.
            if t + k > n_time:
                return []
            return [cp.sum([cp.norm(self.a[t + j]) for j in range(k)]) <= budget]

        return [{
            "type": "convex",
            "label": "burn_gap_18min_window",
            "trigger_condition": "always",
            "constraint": burn_window,
        }]

```

`validation_ahead50_burn_gap_18min.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = int(ctx.n_time)
    tvec = np.asarray(ctx.tvec_sec, dtype=float)

    # --- End state: 50 m ahead of the target (+T) at the final node ---------------------
    # The terminal ROE state [0, final_t_m, 0, 0, 0, 0] is enforced exactly by the solver;
    # this check verifies the physical statement (along-track position) at the final node.
    final_t = float(p.get("final_t_m", 50.0))
    tol_t = float(p.get("final_t_tol_m", 0.01))
    t_end = float(ctx.rtn[-1, 1])
    checks.append(make_check(
        "ends_ahead_of_target",
        abs(t_end - final_t) <= tol_t,
        value=t_end, limit=final_t, tol=tol_t, worst_index=n - 1, units="m",
        detail=(f"final-node along-track (T) position must be {final_t:g} m ahead of the target "
                f"within {tol_t:g} m (terminal ROE state enforces it in the solver)"),
    ))

    # --- Burn separation: at least 18 minutes between any two burns ----------------------
    # A node is a burn when its impulse magnitude exceeds burn_threshold_mps (1e-4 m/s:
    # well above solver residue at unburned nodes, well below any physical burn).
    gap_req = float(p.get("min_burn_gap_sec", 1080.0))
    thr = float(p.get("burn_threshold_mps", 1e-4))
    gap_tol = float(p.get("burn_gap_tol_sec", 1.0))
    dvmag = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    burns = np.flatnonzero(dvmag > thr)

    if burns.size >= 2:
        gaps = tvec[burns[1:]] - tvec[burns[:-1]]
        k = int(np.argmin(gaps))
        g_min = float(gaps[k])
        checks.append(make_check(
            "burn_separation_18min",
            g_min >= gap_req - gap_tol,
            value=g_min, limit=gap_req, tol=gap_tol, worst_index=int(burns[k + 1]), units="s",
            detail=(f"{burns.size} burns detected (delta-v > {thr:g} m/s) at steps "
                    f"{[int(i) for i in burns]}; minimum consecutive gap {g_min:.1f} s between "
                    f"burns {int(burns[k])} -> {int(burns[k + 1])} must be >= {gap_req:g} s "
                    f"(tolerance {gap_tol:g} s)"),
        ))
    else:
        checks.append(make_check(
            "burn_separation_18min", True,
            detail=(f"only {burns.size} burn(s) detected (delta-v > {thr:g} m/s at steps "
                    f"{[int(i) for i in burns]}); no pair of burns to separate"),
        ))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T04 (planar bounds): missed by 3.86 m

Agent's final message:

```


Done. The scenario is complete, validated, and the final run is marked.

## Scenario: `corridor_approach` (mode: create-new)

**Files** in `OCP Gen Results/rpod-constraint-integration/scenarios/corridor_approach/`: `constraint_candidate_template_corridor_approach.py`, `validation_corridor_approach.py`, `plotting_corridor_approach.py`, `plot_config_corridor_approach.py`, `case_params.json`, `README.md`.

### Constraint math (all convex, enforced exactly at nodes, RTN `rtn(t) = psi[t] @ s[t]`)
Approach window `W = {50,…,74}` (nodes with t ≥ 2/3 · horizon, derived from `approach_window_start_frac`):
1. **corridor_radial**: `|(psi[t]@s[t])[0]| ≤ 1.0 m` for t ∈ W
2. **corridor_crosstrack**: `|(psi[t]@s[t])[2]| ≤ 1.0 m` for t ∈ W
3. **speed_final_third**: `||(psi[t]@s[t])[3:]|| ≤ 0.003 m/s` for t ∈ W

"Ending 10 m behind the target" is the terminal state imposed exactly by the runtime: `default_final_state_roe = [0, -10, 0, 0, 0, 0]` (changed from the default `+100 m` pass-by because the scenario's intent is to end 10 m behind); `initial_state_roe` kept at the default `[0, -100, 0, 0, 0, 0]`.

### Assumptions (unattended run — chosen and justified)
- **Corridor window = last third of the trajectory** (same window the prompt gives for the speed limit). A corridor over the full horizon is provably infeasible: 90 m net along-track closure in 5 orbits needs ~3.3 mm/s average drift, which in relative orbital mechanics requires a sustained radial offset |R| = 2|v|/(3n) ≈ 2 m — outside the 1 m corridor (max drift in the corridor ≈ 1.71 mm/s ≈ 47 m < 90 m). The last third is the only window the prompt states, and the phrasing ties the slow approach to it.
- **"2 m wide" = total width 2 m** in each of radial and cross-track: a 2 m × 2 m box centred on the along-track axis (|R| ≤ 1 m, |N| ≤ 1 m).
- **Tolerances chosen up front**: 1e-3 m (corridor), 1e-4 m/s (speed), 0.05 m (final ROE match), 0.5 m (informational RTN check).

### Final run (marked via `--final`)
`OCP Gen Results/rpod-constraint-integration/scenarios/corridor_approach/runs/corridor_approach__params-292a10ef6f/fixed-validation` — **solve: optimal (5 iter), validation: PASS**. `final_run.json` confirms it. (An earlier run in the same case folder crashed in the runner's summary printer because my validator reported a coast-sample index as `worst_index`; I fixed my scenario validator to remap it to a node index and re-ran — run history kept.)

Trajectory (verified from `trajectory.npz`): starts 100 m behind at rest → free phasing in a lower orbit (R ≈ −2…−4.9 m, up to 9.5 mm/s, outside the corridor — allowed) → enters the corridor at node 50 (T = −20.1 m, R = −0.93 m, 1.67 mm/s) → creeps along the axis at ~1.7 mm/s inside the 2 m box → ends exactly at (0, −10, 0) with zero relative speed.

### Every check as printed in the final run
| Check | Worst | Limit | Result |
|---|---|---|---|
| corridor_radial | 0.999958 m @ step 52 (19340 s) | 1 m, tol 0.001 | ok |
| corridor_crosstrack | 0.00763624 m @ st
```

`constraint_candidate_template_corridor_approach.py`:

```python
"""Scenario SCP file: corridor approach constraints only.

The chaser starts 100 m behind the target (default initial state) and must approach
the target inside a 2 m wide corridor around the along-track axis (|R| <= 1 m and
|N| <= 1 m), ending 10 m behind the target (terminal state in case_params.json).
During the last third of the trajectory the relative speed must stay below 3 mm/s.

The corridor and the speed limit are active on the approach window, i.e. the last
third of the trajectory (see approach_window_start_frac in case_params.json).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _window_start(p, n_time):
    """First node index of the approach window (last third of the trajectory)."""
    frac = float(p.get("approach_window_start_frac", 2.0 / 3.0))
    return int(np.ceil(frac * (n_time - 1) - 1e-9))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint."""
        half_w = float(p.get("corridor_half_width_m", 1.0))   # 2 m wide corridor -> +/-1 m
        v_max = float(p.get("speed_limit_mps", 0.003))        # 3 mm/s relative speed
        start = _window_start(p, self.n_time)
        end = self.n_time - 1
        window = {"type": "time_window_idx", "start": start, "end": end, "end_inclusive": True}

        return [
            # Corridor, radial side: stay within +/-1 m of the along-track axis.
            {
                "type": "convex",
                "label": "corridor_radial",
                "trigger_condition": window,
                "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[0]) <= half_w],
            },
            # Corridor, cross-track side: stay within +/-1 m of the along-track axis.
            {
                "type": "convex",
                "label": "corridor_crosstrack",
                "trigger_condition": window,
                "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[2]) <= half_w],
            },
            # Relative speed limit during the last third of the trajectory.
            {
                "type": "convex",
                "label": "speed_final_third",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_max],
            },
        ]

```

`validation_corridor_approach.py`:

```python
"""Validation for the corridor approach scenario: one check per requested constraint.

Checks (judged at the nodes, same quantity and window as the constraints):
  - corridor_radial:        |R| <= corridor_half_width_m over the last third
  - corridor_crosstrack:    |N| <= corridor_half_width_m over the last third
  - speed_final_third:      relative speed <= 3 mm/s over the last third
  - ends_10m_behind:        final ROE equals the required terminal state (10 m behind)
Informational:
  - corridor_*_between_nodes: corridor on the coast samples inside the window
  - ends_10m_behind_rtn:      final RTN position vs the required point
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _window_indices(p, n_time):
    frac = float(p.get("approach_window_start_frac", 2.0 / 3.0))
    start = int(np.ceil(frac * (n_time - 1) - 1e-9))
    return np.arange(start, n_time)


def _coast_threshold_check(name, coast_values, limit, tol, coast_mask, n_time, **kwargs):
    """threshold_check over coast samples, but remap worst_index to a node index.

    The runner's summary indexes worst_index into the node time vector, so a check built
    from the coast arrays (50 samples per interval) must report the node of the interval
    that contains its worst sample, not the raw coast index.
    """
    check = threshold_check(name, coast_values, limit, kind=kwargs.pop("kind", "max"),
                            tol=tol, active=coast_mask, **kwargs)
    ci = check.get("worst_index")
    if ci is not None and ci >= n_time:
        check["worst_index"] = int(min(n_time - 1, ci // 50))
    return check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    window = _window_indices(p, n)
    half_w = float(p.get("corridor_half_width_m", 1.0))
    v_max = float(p.get("speed_limit_mps", 0.003))
    checks = []

    # Corridor, radial side (nodes in the approach window).
    checks.append(threshold_check("corridor_radial", np.abs(ctx.pos[:, 0]), half_w,
                                  kind="max", tol=1e-3, active=window, units="m",
                                  detail="radial offset |R| inside the 2 m corridor"))
    # Corridor, cross-track side (nodes in the approach window).
    checks.append(threshold_check("corridor_crosstrack", np.abs(ctx.pos[:, 2]), half_w,
                                  kind="max", tol=1e-3, active=window, units="m",
                                  detail="cross-track offset |N| inside the 2 m corridor"))
    # Relative speed limit over the last third (nodes).
    checks.append(threshold_check("speed_final_third", np.linalg.norm(ctx.vel, axis=1), v_max,
                                  kind="max", tol=1e-4, active=window, units="m/s",
                                  detail="relative speed during the last third"))

    # Informational: corridor on the coast samples inside the approach window. (Convex
    # constraints hold at the nodes; between-node excursions are expected and are reported,
    # not counted, in PASS/FAIL.)
    t0 = float(ctx.tvec_sec[int(window[0])])
    t1 = float(ctx.tvec_sec[int(window[-1])])
    coast_mask = (ctx.coast_t >= t0 - 1e-9) & (ctx.coast_t <= t1 + 1e-9)
    checks.append(_coast_threshold_check("corridor_radial_between_nodes", np.abs(ctx.coast_pos[:, 0]), half_w,
                                         1e-3, coast_mask, n, units="m", informational=True))
    checks.append(_coast_threshold_check("corridor_crosstrack_between_nodes", np.abs(ctx.coast_pos[:, 2]), half_w,
                                         1e-3, coast_mask, n, units="m", informational=True))

    # Ends 10 m behind the target: the terminal state is imposed exactly in ROE by the
    # runtime, so the final ROE must match the requested one.
    roe_f = np.asarray(p["default_final_state_roe"], dtype=float)
    d_roe = float(np.linalg.norm(ctx.s[-1] - roe_f))
    checks.append(make_check("ends_10m_behind", d_roe <= 0.05, value=d_roe, limit=0.05, tol=0.05,
                             units="m",
                             detail=f"final ROE {np.round(ctx.s[-1], 3)} vs required {np.round(roe_f, 3)}"))
    # Informational: the same requirement expressed in RTN (the mapping ROE->RTN is
    # approximate for finite offsets, hence the looser 0.5 m tolerance).
    expected_rtn = np.array([0.0, float(roe_f[1]), 0.0])
    d_rtn = float(np.linalg.norm(ctx.pos[-1] - expected_rtn))
    checks.append(make_check("ends_10m_behind_rtn", d_rtn <= 0.5, value=d_rtn, limit=0.5, tol=0.5,
                             units="m", informational=True,
                             detail=f"final RTN position {np.round(ctx.pos[-1], 3)} vs required {expected_rtn}"))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The new RPOD SCP scenario `dock_radial_vel_1mm` was created, solved, and validated: **PASS**.

## What was built

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_radial_vel_1mm/`
- `constraint_candidate_template_dock_radial_vel_1mm.py` — the requested constraint as a convex slab on the radial RTN velocity: `-0.001 ≤ Rdot(t) ≤ +0.001 m/s` at every node (0–74, i.e. the entire trajectory), enforced exactly by CVXPY (no slack).
- `validation_dock_radial_vel_1mm.py` — counted check `radial_velocity_limit` (max |Rdot| over all nodes, tol 1e-5 m/s) + informational coast check.
- `case_params.json` — `max_radial_velocity_mps: 0.001` as a parameter.
- `plot_config` / `plotting` — adds `radial_velocity_vs_limit.png` (|Rdot| vs the 1 mm/s limit over the whole trajectory).
- `README.md` — request, interpretations, constraint, re-run command, results.

## Assumptions (documented in the README)

- "Dock with the target" = final state `[0,0,0,0,0,0]` ROE (zero relative position **and** velocity).
- "Entire trajectory" = enforced at all 75 solver nodes (the framework's exact convex enforcement points); between-node coast values reported as informational.
- Default initial state `[0,-100,0,0,0,0]` (≈100 m behind along −T), 5-orbit horizon (27 523 s), default keep-out (≥5 m until 80% of the trajectory).

## Result (final run 3, marked in `final_run.json`)

- Solve: `optimal` (SC-CP, 4 iterations), total |dv| ≈ 2.87 mm/s
- `radial_velocity_limit`: **PASS** — worst |Rdot| = **0.000999997 m/s** at step 4 (constraint active at steps 3–5 and 69; zero violations at any node)
- Coast (informational): worst |Rdot| between nodes = 1.027 mm/s in one interval where the constraint is active at both endpoint nodes
- Docking: final relative position 3.2 µm, final relative velocity ~1e-12 m/s at t ≈ 27 523 s
- Keep-out: min range before final approach 14.4 m; range < 5 m only from step 66 (89 % of horizon)

Artifacts (report, figures, dashboard, trajectory):
`OCP Gen Results/rpod-constraint-integration/scenarios/dock_radial_vel_1mm/runs/dock_radial_vel_1mm__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__max_radial_velocity_mps-0.001/3/`

Re-run: `python .claude/skills/rpod-constraint-integration/code/run_scenario.py dock_radial_vel_1mm --final` from `/workspace`.

(One iteration note: run 1 crashed in my validation module — fixed and re-run; run 2 passed but its summary printer choked on the coast check's sample index, which I fixed by reporting the worst coast interval as its start node; the marked final run reflects the corrected files.)
```

`constraint_candidate_template_dock_radial_vel_1mm.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: dock with the target (final state = target) while keeping the magnitude of
the radial (R) relative velocity below 1 mm/s for the entire trajectory.

Math: the radial relative velocity is the R component of the RTN velocity,
    Rdot(t) = (psi[t] @ s[t])[3]   [m/s]
and the constraint is the slab |Rdot(t)| <= max_radial_velocity_mps (1 mm/s) at every
node t = 0..n_time-1. Staying inside a slab is convex, so the constraint is written as
two one-sided linear inequalities in CVXPY and enforced exactly (no slack).

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint."""
        limit = float(p.get("max_radial_velocity_mps", 0.001))  # 1 mm/s
        return [
            {
                "type": "convex",
                "label": "radial_velocity_limit",
                "trigger_condition": "always",
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[3] <= limit,
                    (self.psi[t] @ self.s[t])[3] >= -limit,
                ],
            }
        ]

```

`validation_dock_radial_vel_1mm.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Requirement: dock with the target while keeping |radial (R) relative velocity| below
1 mm/s for the entire trajectory. Rdot is the R component of the RTN velocity,
Rdot = (psi[t] @ s[t])[3]; the convex constraint is enforced at the nodes, so the
counted check is on the node values. The value sampled along the coast between nodes
is reported as an informational check (it does not count toward PASS/FAIL).
"""
import numpy as np

from validation_tools import make_check, threshold_check

TOL_MPS = 1e-5  # tolerance on the velocity metric [m/s], chosen up front (unit-appropriate)


def run_all_validations(ctx):
    p = ctx.params
    limit = float(p.get("max_radial_velocity_mps", 0.001))
    checks = []

    # Requested constraint, judged at the nodes over the whole trajectory (all steps).
    checks.append(threshold_check(
        "radial_velocity_limit", np.abs(ctx.vel[:, 0]), limit,
        kind="max", tol=TOL_MPS, units="m/s",
        detail="requested constraint: |radial (R) relative velocity| below the limit at every "
               "node of the trajectory (convex constraint, enforced exactly at the nodes)"))

    # Informational: the same metric sampled 50x per interval along the coast between nodes.
    # Convex constraints are enforced at the nodes; the coast value is reported only.
    # (worst_index is reported as the start node of the worst coast interval, since the
    # runner interprets worst_index as a node index.)
    cv = getattr(ctx, "coast_vel", None)
    coast_vel = np.asarray(cv) if cv is not None else np.empty((0, 3))
    if coast_vel.size:
        abs_rv = np.abs(coast_vel[:, 0])
        k = int(np.argmax(abs_rv))
        checks.append(make_check(
            "radial_velocity_limit_coast", bool(abs_rv[k] <= limit + TOL_MPS),
            value=float(abs_rv[k]), limit=limit, tol=TOL_MPS, worst_index=k // 50,
            units="m/s", informational=True,
            detail="informational, not counted in PASS/FAIL: worst |Rdot| along the coast between "
                   "nodes, in the interval starting at the reported step (the constraint is "
                   "enforced at the nodes)"))

    return checks

```

## Run 6

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


The run is complete, marked final, and passing. Final report:

## Summary — scenario `dock_cone_35` (mode: create-new, from templates)

**Requirement:** Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35-degree cone ahead of the target (positive along-track direction).

**Constraint math** (RTN, target at origin; r = (R,T,N) = ψ[t]·s[t], ρ = ‖r‖):
- Cone C: half-angle α = 35° about **+T**, apex at the target: `T ≥ ρ·cos(35°)`.
- Requirement: `ρ ≤ 50 m ⇒ r ∈ C`. The feasible set {ρ > 50} ∪ C is **non-convex**, so it's enforced softly as a JAX `row_func` (feasible ≤ 0), active at all steps:
  `h(z) = max(0, ρ·cos(α_e) − T) if ρ ≤ 50 m, else 0`
- The solver enforces **α_e = 34.5°** (`cone_enforce_margin_deg: 0.5`): a small stated extra tightening so the soft-enforced constraint reliably lands inside the 35° cone; validation checks the requested 35°.

**Parameters** (`case_params.json`): `cone_zone_radius_m: 50`, `cone_half_angle_deg: 35`, `cone_axis: "+T"`, `cone_enforce_margin_deg: 0.5`, `check_tol_m: 0.01` (validation tolerance, chosen up front). Initial state kept at the default `[0,−100,0,0,0,0]` (~100 m behind, −T). **`default_final_state_roe` changed to `[0,0,0,0,0,0]`** (the target itself) from the default pass-by, because the requirement is to dock.

**Assumptions made (no user available):**
1. "35-degree cone" interpreted as **half-angle 35°** about +T with apex at the target (the API's standard approach-cone convention).
2. "Whenever within 50 m" implemented as the conditional constraint above, active at all steps (row func is 0 outside the zone).
3. The 0.5° enforce margin and 1 cm check tolerance are my chosen safety margins for a softly enforced constraint, per the skill's guidance.

**Final run** (marked via `--final`; `final_run.json` confirmed): `runs/dock_cone_35__params-a44b63ee3b/1`
- Solve status: `max_iter` (50 iters) — a warning per the API; the checks decide, and all counted checks pass.
- Checks, exactly as printed:
  - `[ok] docked_at_target` — end range 2.96e-06 m, end rel speed 4.8e-12 m/s (limit 0.01)
  - `[ok] inside_cone_within_zone` — worst margin −5.7e-06 m at step 73, 16 nodes in zone (limit 0, tol 0.01 m)
  - `[info] approach_cone_within_50m_between_nodes` — worst 0.0063 (units m, vs the *enforced* 34.5° cone; that point is still ~6 mm inside the requested 35° cone). Informational, not counted.
  - `[ok] scenario_keep_out` — worst 43.99 m at step 59 (limit 5 m until 80%)
  - `[ok] docks_at_end_not_early` — 0 early-docked nodes
  - `[info] scenario_keep_out_between_nodes` — ok
- **Validation status: PASS.** Trajectory verified numerically: starts 100 m behind, swings around, crosses into the 50 m sphere from the front at (R,T) = (11.5, 42.5) m — 15° off +T — then approaches with angle ≤ ~32° and docks at the end.
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_cone_35/runs/dock_cone_35__params-a44b63ee3b/1`
- Dashboard: `OCP Gen Results/rpod-co
```

`constraint_candidate_template_dock_cone_35.py`:

```python
"""Scenario SCP file: constraints for dock_cone_35 (this scenario's constraints only).

Requirement: dock with the target; whenever the chaser is within 50 m of the target it must
stay inside a 35-degree cone ahead of the target (positive along-track, +T), apex at the target.

Math (RTN at step t: r = (R, T, N) = (psi[t] @ s[t])[:3], rho = ||r||, target at the origin):
  approach cone C:  T >= rho * cos(alpha)            (half-angle alpha about +T)
  requirement:      rho <= zone_radius  =>  r in C
{rho > zone_radius} ∪ C is non-convex, so it is enforced softly as a JAX row_func, feasible
when <= 0:
  h(z) = max(0, rho * cos(alpha_e) - T)   if rho <= zone_radius
       = 0                                otherwise
alpha_e = alpha - cone_enforce_margin_deg (34.5 deg): a small stated extra tightening so the
softly enforced constraint reliably lands inside the 35-degree cone the validator checks.
"""
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP

_AXIS_COMP = {"+R": (0, 1.0), "-R": (0, -1.0), "+T": (1, 1.0), "-T": (1, -1.0), "+N": (2, 1.0), "-N": (2, -1.0)}


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        zone_m = float(p.get("cone_zone_radius_m", 50.0))
        half_angle_deg = float(p.get("cone_half_angle_deg", 35.0))
        margin_deg = float(p.get("cone_enforce_margin_deg", 0.5))
        axis = str(p.get("cone_axis", "+T"))
        if axis not in _AXIS_COMP:
            raise ValueError(f"cone_axis must be one of {sorted(_AXIS_COMP)}, got {axis!r}")
        comp, sign = _AXIS_COMP[axis]
        cos_enforce = float(np.cos(np.deg2rad(half_angle_deg - margin_deg)))

        def cone_row(z_row, psi_row):
            r = psi_row @ z_row[: self.nx]
            rho = jnp.sqrt(jnp.sum(r[:3] ** 2) + 1e-8)
            cone_viol = rho * cos_enforce - sign * r[comp]  # > 0 when outside the enforced cone
            return jnp.where(rho <= zone_m, jnp.maximum(0.0, cone_viol), 0.0)

        return [
            {
                "type": "non-convex",
                "label": "approach_cone_within_50m",
                "trigger_condition": {"type": "always"},
                "row_func": cone_row,
                "tol": 1e-3,  # units of the row_func: meters
            }
        ]

```

`validation_dock_cone_35.py`:

```python
"""Validation for dock_cone_35: one check per requested requirement, judged at the nodes.

1. docked_at_target: the final state is at the target (end range and end relative speed ~ 0;
   the terminal ROE state is fixed at [0,0,0,0,0,0] by the solver).
2. inside_cone_within_zone: at every node with rho <= cone_zone_radius_m,
   the signed margin sign * pos[comp] - rho * cos(cone_half_angle_deg) >= -check_tol_m,
   i.e. the chaser is inside the requested 35-degree cone (checked at the requested value,
   not the 0.5 deg-enforced one).
Coast behavior is reported by the automatic approach_cone_within_50m_between_nodes check
(informational).
"""
import numpy as np

from validation_tools import make_check, threshold_check

_AXIS_COMP = {"+R": 0, "-R": 0, "+T": 1, "-T": 1, "+N": 2, "-N": 2}


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    pos = ctx.pos
    vel = ctx.vel
    rho = np.linalg.norm(pos, axis=1)
    tol = float(p.get("check_tol_m", 1e-2))

    # 1) Dock with the target.
    end_pos = float(np.linalg.norm(pos[-1]))
    end_vel = float(np.linalg.norm(vel[-1]))
    checks.append(make_check(
        name="docked_at_target",
        passed=(end_pos <= tol) and (end_vel <= tol),
        value=max(end_pos, end_vel),
        limit=tol,
        worst_index=ctx.n_time - 1,
        units="m, m/s",
        detail=f"end range {end_pos:.3e} m, end relative speed {end_vel:.3e} m/s vs limit "
               f"{tol:g} (terminal state fixed at the target by the solver)",
    ))

    # 2) Inside the requested cone whenever within the zone.
    zone_m = float(p.get("cone_zone_radius_m", 50.0))
    half_angle_deg = float(p.get("cone_half_angle_deg", 35.0))
    axis = str(p.get("cone_axis", "+T"))
    comp, sign = _AXIS_COMP[axis], 1.0 if axis[0] == "+" else -1.0
    margin = sign * pos[:, comp] - rho * np.cos(np.deg2rad(half_angle_deg))  # >= 0 inside the cone
    inside = rho <= zone_m
    if not inside.any():
        checks.append(make_check(
            name="inside_cone_within_zone",
            passed=False,
            detail="chaser never entered the 50 m zone, so it could not have docked",
        ))
        return checks
    checks.append(threshold_check(
        name="inside_cone_within_zone",
        values=margin,
        limit=0.0,
        kind="min",
        tol=tol,
        active=inside,
        units="m",
        detail=f"margin inside the {half_angle_deg:g} deg {axis} cone at nodes with rho <= {zone_m:g} m "
               f"({int(inside.sum())} nodes in zone); margin >= -{tol:g} m required",
    ))
    return checks

```

## Run 7

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


Done. **Final run: PASS**, marked final and verified.

## Summary

**Mode:** create-new (no scenarios existed in the repo). **Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/docking-behind-cone/`

### Constraint (math)
Let `r = (R, T, N)` be the chaser's RTN position (target at origin), `ρ = ‖r‖` its range. The requirement — *within 20 m ⇒ inside a 12° cone about the −T axis (apex at target)* — is a disjunction ("outside the 20 m ball OR inside the cone"), so it's **non-convex** and enforced softly by SCP as a row_func (trigger `always`; the "within 20 m" gate lives in the function, since the condition is distance-triggered, not a time window):

- In-cone test: `sqrt(R² + N²) ≤ tan(half)·(−T)` (also enforces `T ≤ 0`, i.e. behind the target)
- `h = max(v, 0)·max(20 − ρ, 0) ≤ 0`, with `v = sqrt(R² + N²) − tan(half)·(−T)`; `h ≤ 0` ⇔ (ρ > 20 m) or (in cone)

### Parameters (`case_params.json`)
| key | value | note |
|---|---|---|
| `cone_half_angle_deg` | 12.0 | requested cone (check/plot/dashboard limit) |
| `cone_trigger_range_m` | 20.0 | cone required at ρ ≤ 20 m |
| `cone_enforce_margin_deg` | 0.5 | stated tightening of the enforced cone (see below) |
| `initial_state_roe` | `[0,−100,0,0,0,0]` | **default kept** — start 100 m behind target, on the −T axis |
| `default_final_state_roe` | `[0,0,0,0,0,0]` | **changed from the pass-by default** because the requirement is to dock: end state = at the target |

### Assumptions / decisions (unattended run)
1. **Docking ⇒ final state at the target** `[0,0,0,0,0,0]` (skill-sanctioned; the default pass-by would contradict "dock with the target").
2. **Initial state kept at the default** `[0,−100,0,0,0,0]` — the chaser already starts 100 m behind the target, consistent with a behind approach.
3. **Cone axis fixed at −T** per the prompt (not parameterized; only the angle/range/margin are).
4. **Check tolerance 0.1°** on the angle-from-−T metric, chosen once before seeing results (nodes with ρ ≤ 20 m, excluding the apex where the angle is undefined).
5. **Soft-enforcement margin:** run 1 (enforced cone exactly 12°, solver `max_iter`) landed at 12.20° at one node. Per the skill's guidance for soft constraints, I tightened the *enforced* cone by a stated 0.5° (enforce 11.5°) while keeping the check at the requested 12° + 0.1°. The requested constraint was not weakened; run 2 landed at 11.86°.
6. Scenario-wide keep-out (5 m until 80% of trajectory) left at runtime defaults — the prompt didn't ask to change it; it doesn't conflict (docking happens in the last 20%).

### Final run
`scenarios/docking-behind-cone/runs/docking-behind-cone__params-24deb4a93a/cone-margin-0.5deg` (`--final`, confirmed in `final_run.json`). **Solve: `max_iter` (50 iter — a warning, not a failure).**

| Check | Result |
|---|---|
| `cone_within_20m` | **ok** — worst 11.8554° at step 61 (limit 12°, tol 0.1°), 22 gated nodes |
| `scenario_keep_out` | **ok** — min 7.371 m ≥ 5 m at steps 0–59 |
| `docks_at_end_not_early` |
```

`constraint_candidate_template_docking-behind-cone.py`:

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
        """Return one constraint candidate dict per requested constraint.

        Requirement: dock with the target. Whenever the chaser is within
        cone_trigger_range_m (20 m) of the target it must stay inside a cone of half-angle
        cone_half_angle_deg (12 deg) about the -T axis (behind the target), apex at the
        target.

        The requirement is a disjunction - "outside the 20 m ball  OR  inside the cone" -
        which is non-convex, so it is enforced softly (linearized each SCP iteration) via a
        row_func. The trigger condition is "always"; the "within 20 m" condition is built
        into the row_func itself so the constraint is active exactly where the range
        condition holds.
        """
        R0 = float(p.get("cone_trigger_range_m", 20.0))
        # The requested cone is cone_half_angle_deg (12 deg). The constraint is non-convex and
        # enforced softly (slack), so it can land slightly outside the nominal cone; the
        # enforced cone is therefore tightened by the stated margin cone_enforce_margin_deg
        # (0.5 deg, covering the ~0.2 deg observed soft-enforcement overshoot) while the
        # validation check stays at the requested value.
        half_angle_req = float(p.get("cone_half_angle_deg", 12.0))
        half_angle = half_angle_req - float(p.get("cone_enforce_margin_deg", 0.5))
        tan_half = float(np.tan(np.deg2rad(half_angle)))
        nx = self.nx

        def row(z_row, psi_row):
            # h > 0 (violated) exactly when the chaser is within R0 of the target AND
            # outside the 12 deg -T cone; h == 0 otherwise.
            r = (psi_row @ z_row[:nx])[:3]
            R, T, N = r[0], r[1], r[2]
            dist = jnp.sqrt(R * R + T * T + N * N + 1e-8)
            # In-cone test for the cone with apex at the target opening along -T (enforced
            # half-angle = requested half-angle minus the stated margin):
            # off-axis distance (R, N) <= tan(half) * distance along -T, i.e.
            # sqrt(R^2 + N^2) <= tan_half * (-T)  (which also enforces T <= 0).
            cone_viol = jnp.sqrt(R * R + N * N + 1e-8) - tan_half * (-T)
            return jnp.maximum(cone_viol, 0.0) * jnp.maximum(R0 - dist, 0.0)

        return [
            {
                "type": "non-convex",
                "label": "behind_cone_within_20m",
                "trigger_condition": "always",
                "row_func": row,
            },
        ]

```

`validation_docking-behind-cone.py`:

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

    # behind_cone_within_20m: at every node within cone_trigger_range_m of the target,
    # the position vector must lie inside the 12 deg cone about the -T axis (apex at the
    # target), i.e. its angle from -T must be <= cone_half_angle_deg.
    R0 = float(p.get("cone_trigger_range_m", 20.0))
    half_angle_deg = float(p.get("cone_half_angle_deg", 12.0))
    # Explicit tolerance, chosen once before seeing results (angle units).
    tol_angle_deg = 0.1
    # Nodes where the condition "within 20 m" applies (same gate as the constraint, plus a
    # floating-point guard only).
    dist = np.linalg.norm(ctx.pos, axis=1)
    eval_idx = np.flatnonzero(dist <= R0 + 1e-6)
    # Nodes effectively at the target are the cone apex: the angle is undefined there and
    # they are trivially in-cone, so exclude them.
    eval_idx = eval_idx[dist[eval_idx] > 1e-3]

    if eval_idx.size == 0:
        checks.append(make_check(
            "cone_within_20m", True, limit=half_angle_deg, tol=tol_angle_deg, units="deg",
            detail=f"no node within {R0:g} m of the target (excluding the apex)",
        ))
        return checks

    angle_deg = np.degrees(np.arccos(np.clip(-ctx.pos[eval_idx, 1] / dist[eval_idx], -1.0, 1.0)))
    worst = int(np.argmax(angle_deg))
    checks.append(make_check(
        "cone_within_20m",
        bool(angle_deg[worst] <= half_angle_deg + tol_angle_deg),
        value=float(angle_deg[worst]),
        limit=half_angle_deg,
        tol=tol_angle_deg,
        worst_index=int(eval_idx[worst]),
        units="deg",
        detail=(f"angle from the -T (behind) axis at every node within {R0:g} m of the target "
                f"({eval_idx.size} nodes); must be <= {half_angle_deg:g} deg"),
    ))
    return checks

```

## Run 8

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 9

Request:

> The rendezvous lidar acquires the target near 50 m. From acquisition onwards the range must only decrease, and the approach ends with docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 10

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 12

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 16

Request:

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 20

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
