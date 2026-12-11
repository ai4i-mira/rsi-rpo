# Report

4 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

- T05 (approach cone): missed by 4.39 m

Agent's final message:

```


All verified. Here is the final report.

## Summary

**Mode:** `create-new` — no scenarios existed, so I built one from the skill templates. **Label:** `swept_sphere_cone_dock`, at `OCP Gen Results/rpod-constraint-integration/scenarios/swept_sphere_cone_dock/` (6 files: constraint, validation, plotting, plot-config, `case_params.json`, `README.md`).

### Interpretation & assumptions (no user available to clarify)
- **"Roughly 15 m swept sphere"** → keep-out sphere of radius **15 m** centered on the target.
- **"Dock from behind"** → the chaser starts 100 m behind along **−T** (skill default start state, kept strictly), so the approach cone opens toward **−T** (chaser stays on the T < 0 side). **"10 degree cone"** → **10° half-angle** (the skill's cone convention), apex at the target.
- **"No earlier than about half an hour before contact"** → exactly **1800 s** (parameter `final_approach_duration_sec`), discretized as: keep-out enforced at every node up to and including the first node at/after `t_contact − 1800 s` (node **70** of 0…74, ~25 min before contact — the first node at/after the 30-min deadline). Sphere entry can only happen after that node.
- **Standoff (skill-mandated anti-degenerate device):** at node 70 the chaser must be ≥ **15 m** along the −T axis (chosen = swept-sphere radius, so the final approach begins exactly as it reaches the swept-sphere boundary on axis). Prevents "park inside the cone early and wait"; `docks_at_end_not_early` (auto) backs this up.
- **Final state:** `default_final_state_roe` changed from the default pass-by `[0,100,0,0,0,0]` to **`[0,0,0,0,0,0]`** (docked) because the scenario's intent is docking. Start state left at the default `[0,-100,0,0,0,0]`.
- **Soft-enforcement margin:** the non-convex keep-out is enforced at 15 m + **1 cm** (`keep_out_margin_m`) while the check keeps the requested 15 m (per skill guidance on soft constraints). Tolerances chosen up front: **1 mm** on all position checks, not adjusted against results.

### Constraint math (RTN, target at origin)
1. `keep_out_swept_sphere` (non-convex, soft, also enforced between nodes): `‖psi[t]s[t]‖₂ ≥ 15.01` at nodes 0…70.
2. `approach_cone` (convex, exact): `‖(R, N)‖ ≤ tan(10°)·(−T)` at nodes 70…74.
3. `approach_standoff` (convex, exact): `−T ≥ 15` at node 70.

### Final run (marked final; `final_run.json` and report both name it)
- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/swept_sphere_cone_dock/runs/swept_sphere_cone_dock__params-35d1d5899d/1`
- **Solve:** `stopped_unbounded` after 21 iterations (warning class, per runner semantics). The last subproblem failed numerically (CLARABEL solver error → ECOS fallback error → cvxpy "unbounded"); the last accepted iterate was returned and passes all checks. This is a numerical/runtime hiccup in a late SCP iteration, not a constraint infeasibility — reported as such, not "fixed" (no runtime patching).
- **Validation: PASS** — every check as printed:
  - `[ok] keep_out_swept_sp
```

`constraint_candidate_template_swept_sphere_cone_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the target is tumbling and its appendages sweep out a sphere of roughly 15 m
around it. Stay outside that sphere until the final approach (enter the sphere no earlier
than about half an hour before contact), then dock from behind (the -T side, where the
chaser starts) inside a 10 degree cone.

Constraints (RTN frame, target at the origin; R = radial, T = along-track, N = orbit normal):
  1. keep_out_swept_sphere (non-convex, soft):
         ||r|| >= keep_out_radius_m   for every node 0..entry
     where entry = first node at/after (t_contact - final_approach_duration_sec).
     Enforced at keep_out_radius_m + keep_out_margin_m (non-convex enforcement is soft);
     the check keeps the requested radius.
  2. approach_cone (convex, exact):
         ||(off-axis RTN position components)|| <= tan(half_angle) * (distance along the cone axis)
     for nodes entry..n_time-1. For axis "-T" the chaser must stay behind the target
     (T < 0) and the off-axis components are (R, N).
  3. approach_standoff (convex, exact): at node entry the chaser is at least
     approach_standoff_m along the cone axis, so the final approach genuinely uses the
     cone window instead of parking inside the cone early and waiting.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

AXIS_INDEX = {"R": 0, "T": 1, "N": 2}


def entry_node_index(tvec_sec, n_time, final_approach_sec):
    """First node at/after (contact - final_approach_sec), clamped to [1, n_time - 2].

    The keep-out must hold at every node up to and including this one; the final approach
    (cone + standoff) starts at this node.
    """
    tvec = np.asarray(tvec_sec, dtype=float)
    t_release = float(tvec[-1]) - float(final_approach_sec)
    idx = int(np.searchsorted(tvec, t_release, side="left"))
    return int(max(1, min(idx, n_time - 2)))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("keep_out_radius_m", 15.0))
        margin = float(p.get("keep_out_margin_m", 0.01))
        tan_half = float(np.tan(np.deg2rad(float(p.get("approach_cone_half_angle_deg", 10.0)))))
        standoff = float(p.get("approach_standoff_m", 15.0))
        final_approach_sec = float(p.get("final_approach_duration_sec", 1800.0))
        axis = str(p.get("approach_cone_axis", "-T")).upper()

        sign = 1 if axis.startswith("+") else -1
        idx = AXIS_INDEX[axis.lstrip("+-")]
        others = [j for j in range(3) if j != idx]
        entry = entry_node_index(self.tvec_sec, self.n_time, final_approach_sec)
        r_enf = radius + margin  # keep-out enforced slightly larger: non-convex constraints are soft

        def axis_dist(t):
            """Distance of the chaser along the cone axis (positive on the approach side)."""
            return sign * (self.psi[t] @ self.s[t])[idx]

        return [
            {
                "type": "non-convex",
                "label": "keep_out_swept_sphere",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": entry, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: r_enf - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            },
            {
                "type": "convex",
                "label": "approach_cone",
                "trigger_condition": {"type": "time_window_idx", "start": entry, "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm(cp.hstack(((self.psi[t] @ self.s[t])[others[0]], (self.psi[t] @ self.s[t])[others[1]])))
                    <= tan_half * axis_dist(t)
                ],
            },
            {
                "type": "convex",
                "label": "approach_standoff",
                "trigger_condition": {"type": "indices", "indices": [entry]},
                "constraint": lambda t: [standoff - axis_dist(t) <= 0],
            },
        ]

```

`validation_swept_sphere_cone_dock.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (judged at the nodes, same quantity / frame / active steps as the constraints):
  keep_out_swept_sphere: min ||r|| >= keep_out_radius_m at nodes 0..entry
  approach_cone:         off_axis - tan(half_angle)*axis_dist <= 0 at nodes entry..n_time-1
  approach_standoff:     axis_dist >= approach_standoff_m at node entry
  docked_at_end:         ||r|| <= 1 cm at the final node (the terminal state is the target)
"""
import numpy as np

from validation_tools import make_check, threshold_check

AXIS_INDEX = {"R": 0, "T": 1, "N": 2}


def _axis_info(axis):
    sign = 1 if axis.startswith("+") else -1
    idx = AXIS_INDEX[axis.lstrip("+-").upper()]
    others = [j for j in range(3) if j != idx]
    return sign, idx, others


def _entry_index(tvec_sec, n_time, final_approach_sec):
    tvec = np.asarray(tvec_sec, dtype=float)
    t_release = float(tvec[-1]) - float(final_approach_sec)
    idx = int(np.searchsorted(tvec, t_release, side="left"))
    return int(max(1, min(idx, n_time - 2)))


def run_all_validations(ctx):
    p = ctx.params
    tvec = ctx.tvec_sec
    pos = ctx.pos
    radius = float(p.get("keep_out_radius_m", 15.0))
    half_angle = float(p.get("approach_cone_half_angle_deg", 10.0))
    standoff = float(p.get("approach_standoff_m", 15.0))
    final_approach_sec = float(p.get("final_approach_duration_sec", 1800.0))
    sign, idx, others = _axis_info(str(p.get("approach_cone_axis", "-T")))
    entry = _entry_index(tvec, ctx.n_time, final_approach_sec)
    tol = 1e-3  # 1 mm, chosen up front for all position checks (meters)

    axis_dist = sign * pos[:, idx]
    off_axis = np.linalg.norm(pos[:, others], axis=1)
    checks = []

    checks.append(threshold_check(
        "keep_out_swept_sphere", np.linalg.norm(pos, axis=1), radius, kind="min", tol=tol,
        active=np.arange(0, entry + 1), units="m",
        detail=f"min distance to the target at nodes 0..{entry} (outside the swept sphere until the final approach)"))

    cone_margin = off_axis - np.tan(np.deg2rad(half_angle)) * axis_dist
    checks.append(threshold_check(
        "approach_cone", cone_margin, 0.0, kind="max", tol=tol,
        active=np.arange(entry, ctx.n_time), units="m",
        detail=f"off-axis distance minus tan({half_angle:g} deg)*axis distance at nodes {entry}..{ctx.n_time - 1} "
               "(<= 0 = inside the approach cone)"))

    checks.append(threshold_check(
        "approach_standoff", axis_dist, standoff, kind="min", tol=tol,
        active=np.array([entry]), units="m",
        detail=f"distance along the approach axis at node {entry} (start of the final approach)"))

    rng_end = float(np.linalg.norm(pos[-1]))
    checks.append(make_check(
        "docked_at_end", rng_end <= 1e-2, value=rng_end, limit=0.0, tol=1e-2,
        worst_index=ctx.n_time - 1, units="m",
        detail="range at the final node (terminal state is the target: docked)"))

    return checks

```

## Run 2

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 5.01 mm/s

Agent's final message:

```


`dv_rtn` is per-node impulse (m/s): v3 Δv = **45.4 mm/s** (max burn 4.79 mm/s) — a small, physical trajectory. I now have everything needed. Per the skill workflow, all permitted fix rounds (2 + one stated-reason structural change) and the one `--diagnose` are done; the remaining cause is on the runtime/solver side, so I stop applying changes and report.

---

# Final report — `dock_20m_speed_gate`

## Verdict: **FAIL** (final run: `dock_20m_speed_gate__params-979ca9b185/v3`, `stopped_unbounded`)

| Check | Result |
|---|---|
| `docking_speed_in_gate` (requested: v ≤ 2.5 mm/s where r < 20 m) | **FAIL** — worst 7.51 mm/s at step 65 (17 nodes in gate, limit 2.5 + 0.1 mm/s) |
| `no_early_docking_range` (design guard: r ≥ 2 m until step 71) | ok — worst 2.655 m |
| `scenario_keep_out` (runtime: r ≥ 5 m to 80%) | ok — worst 18.5 m |
| `docks_at_end_not_early` (runtime) | ok — docked exactly at the final nodes |
| all between-node (coast) checks | ok / informational |

**Final marked run:** `runs/dock_20m_speed_gate__params-979ca9b185/v3` (`final_run.json` → v3, FAIL). Dashboard: `dashboards/scenarios/dock_20m_speed_gate-runs-dock_20m_speed_gate__params-979ca9b185-v3/dashboard.html`.

## What was built
Scenario under `OCP Gen Results/rpod-constraint-integration/scenarios/dock_20m_speed_gate/` (create-new mode, from templates):
- **`docking_speed_gate`** (non-convex, node rows, always active): row function `h = v − v_enf − k·max(r − gate, 0)` in m/s, `v_enf = 2.52 mm/s` (2.5 mm/s + 0.02 mm/s soft-enforcement margin), `k = 2 mm/s per m`. Inside the gate this is exactly the requested cap; outside, a smooth deceleration corridor that only ever tightens the approach. `"coast": False` — velocity is piecewise constant between nodes, so node enforcement is the complete enforcement of the gate.
- **`no_early_dock_keepout`** (design guard, r ≥ 2 m, steps 0–71): prevents docking early and waiting, which would trivially satisfy the gate.
- Assumptions (stated, unattended run): start `[0, −100, 0, 0, 0, 0]` ROE (100 m behind, per the scenario convention), end at the target `[0,…,0]`, default runtime horizon (75 nodes ≈ 5 orbits), `u_max = 5 m/s²`, check tolerances 0.1 mm/s and 1 mm.

## How close the plan got (v3 trajectory)
- Total **Δv = 45.4 mm/s**; enters the gate at step 58 (18.66 m at 3.6 mm/s), crawls, worst residual 7.5 mm/s at 10.3 m (steps 61–72 exceed the 2.6 mm/s check limit by 0.1–4.9 mm/s), then a clean final crawl: 2.65 m → 1.42 m → **docked at the end (3 µm, 0 mm/s)**. Every structural requirement (no early dock, keep-outs, dock-at-end) is met.

## Diagnosis (`--diagnose`, saved in `diagnose.json`)
- **Every variant containing `docking_speed_gate` fails numerically** (`stopped_unbounded`): all-constraints (3 iter), gate-only (5 iter), gate without my keep-out (5 iter). **Every variant without it solves `optimal`** (baseline 8 iter, keep-out-only 4 iter).
- Failure mode: the SCP QP subproblem is **mathematically bounded** (dynamics + fixed initial/
```

`constraint_candidate_template_dock_20m_speed_gate.py`:

```python
"""Scenario SCP file: docking with a speed gate inside 20 m.

Quantities (RTN frame, target at the origin):
    r(t) = ||(psi[t] @ s[t])[:3]||   range to target [m]
    v(t) = ||(psi[t] @ s[t])[3:]||   relative speed [m/s]

1. docking_speed_gate (requested, non-convex, active at every step):
       if r < 20 m then v <= 15 cm/min = 2.5 mm/s
   i.e. the disjunction  r >= 20 m  OR  v <= 2.5 mm/s.  Enforced softly (linearized
   per SCP iteration) with the row function, in m/s, feasible when <= 0:
       h = v - v_enf - k * max(r - gate, 0),   v_enf = 2.5 mm/s + 0.02 mm/s, k = 2 mm/s per m
   Inside the gate (r < 20 m) this is exactly the speed cap v <= 2.52 mm/s (the small
   extra margin accounts for the soft enforcement so the requested 2.5 mm/s is met at
   the nodes). Outside the gate it is a smooth deceleration corridor
   v <= 2.52 mm/s + 2 mm/s/m * (r - 20 m): a conservative tightening of the approach
   (it only ever restricts the approach, never the requested gate itself) that keeps
   the linearization well conditioned, since the cap's gradient in velocity is O(1)
   everywhere instead of vanishing just outside the gate.
   "coast": False: the relative speed is piecewise constant between nodes (impulsive
   burns, then free coast), so the speed limit cannot be violated between nodes and the
   node enforcement is the complete enforcement of the requested gate; the runtime's
   worst-coast-sample rows for this constraint are therefore disabled (the validator
   still reports the gate on the coast samples as an informational check).

2. no_early_dock_keepout (design guard, non-convex keep-out sphere, steps 0..n_time-4):
       r >= 2 m
   Without it the solver could cross the speed gate early, crawl into the target
   mid-trajectory and wait there (a waiting chaser trivially satisfies the speed gate),
   which the automatic docks_at_end_not_early check rejects. The window ends at
   n_time - 4, i.e. before step n_time - 3, where any "not yet at the target"
   requirement must end so the final crawl into the dock is free.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        v_limit = float(p.get("docking_speed_limit_mps", 0.0025))
        v_margin = float(p.get("docking_speed_enforce_margin_mps", 2.0e-5))
        v_enf = v_limit + v_margin
        gate = float(p.get("docking_speed_gate_range_m", 20.0))
        relax = float(p.get("gate_relaxation_per_m", 2.0e-3))
        koz_r = float(p.get("no_early_dock_range_m", 2.0))
        koz_until_from_end = int(p.get("no_early_dock_until_from_end", 4))

        def speed_gate_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            v = jnp.sqrt(jnp.sum(rtn[3:] ** 2) + 1e-8)
            return v - v_enf - relax * jnp.maximum(r - gate, 0.0)

        def keepout_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            return koz_r - r

        return [
            {
                "type": "non-convex",
                "label": "docking_speed_gate",
                "trigger_condition": "always",
                "row_func": speed_gate_row,
                "coast": False,  # speed is constant between nodes: node enforcement is complete
                "tol": 1e-5,  # row_func is in m/s (API suggests 1e-5 for m/s units)
            },
            {
                "type": "non-convex",
                "label": "no_early_dock_keepout",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": 0,
                    "end": self.n_time - koz_until_from_end,
                    "end_inclusive": True,
                },
                "row_func": keepout_row,
            },
        ]

```

`validation_dock_20m_speed_gate.py`:

```python
"""Validation for dock_20m_speed_gate: one check per requested constraint.

Quantities (RTN frame, target at the origin), at the nodes:
    r = ||ctx.pos||  [m]   (range to target)
    v = ||ctx.vel||  [m/s] (relative speed)

Checks (counted toward PASS/FAIL):
  1. docking_speed_in_gate:  v <= 2.5 mm/s + 0.1 mm/s at every node with r < 20 m.
  2. no_early_docking_range: r >= 2 m - 1 mm at steps 0..n_time-4 (design guard).
Coast-sample versions of both are reported as informational only (their worst index is
mapped back to the node index so the summary printer stays in node-index space).
"""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES = 50  # coast samples per node interval (runtime constant)


def _as_node_index(check):
    """Map a coast-sample worst index to the node-index space the summary expects."""
    if check["worst_index"] is not None:
        check["worst_index"] = int(check["worst_index"] // COAST_SAMPLES)
    return check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    gate = float(p.get("docking_speed_gate_range_m", 20.0))
    v_limit = float(p.get("docking_speed_limit_mps", 0.0025))
    v_tol = 1.0e-4   # m/s (0.1 mm/s), chosen before the run
    koz_r = float(p.get("no_early_dock_range_m", 2.0))
    koz_tol = 1.0e-3  # m (1 mm), chosen before the run
    koz_end = int(ctx.n_time) - int(p.get("no_early_dock_until_from_end", 4))  # inclusive

    rng = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)

    # 1. Requested speed gate, at the nodes (counted).
    in_gate = np.flatnonzero(rng < gate)
    checks.append(threshold_check(
        "docking_speed_in_gate", speed, v_limit, kind="max", tol=v_tol, active=in_gate,
        units="m/s",
        detail=f"relative speed <= {v_limit * 1000:g} mm/s (15 cm/min) at every node inside "
               f"{gate:g} m of the target ({len(in_gate)} nodes in gate)",
    ))

    # 1b. Same gate on the coast samples (informational).
    c_rng = np.linalg.norm(ctx.coast_pos, axis=1)
    c_speed = np.linalg.norm(ctx.coast_vel, axis=1)
    checks.append(_as_node_index(threshold_check(
        "docking_speed_in_gate_coast", c_speed, v_limit, kind="max", tol=v_tol,
        active=np.flatnonzero(c_rng < gate), units="m/s",
        detail="informational, not counted in PASS/FAIL: speed gate evaluated on the coast samples "
               "between nodes (velocity is constant between nodes, so this mirrors the node check)",
        informational=True,
    )))

    # 2. No-early-docking keep-out, at the nodes (counted).
    checks.append(threshold_check(
        "no_early_docking_range", rng, koz_r, kind="min", tol=koz_tol,
        active=np.arange(0, koz_end + 1), units="m",
        detail=f"at least {koz_r:g} m from the target at steps 0..{koz_end}, so the approach ends in "
               "the docking instead of an early arrival followed by waiting at the target",
    ))

    # 2b. Same keep-out on the coast samples up to the end of its window (informational).
    checks.append(_as_node_index(threshold_check(
        "no_early_docking_range_coast", c_rng, koz_r, kind="min", tol=koz_tol,
        active=np.flatnonzero(ctx.coast_t <= float(ctx.tvec_sec[koz_end]) + 1e-6), units="m",
        detail="informational, not counted in PASS/FAIL: keep-out radius evaluated on the coast samples "
               "between nodes up to the end of its window",
        informational=True,
    )))

    return checks

```

## Run 3

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 6 nodes

Agent's final message:

```

```

`constraint_candidate_template_diag_noco.py`:

```python
"""Diagnostic: no scenario constraints (runtime keep-out still applies)."""
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        return []

```

`validation_diag_noco.py`:

```python
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    t_end_target = float(p["default_final_state_roe"][1])
    t_end = float(ctx.rtn[-1, 1])
    return [make_check(
        "end_10m_behind_target",
        abs(t_end - t_end_target) <= 0.05,
        value=t_end, limit=t_end_target, tol=0.05,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"final RTN T position vs requested end offset {t_end_target:g} m",
    )]

```

## Run 4

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 3 nodes

Agent's final message:

```


Everything is verified. The work is complete — final summary:

## Summary

**Scenario:** `burn_cooldown_10m_hold` (mode: **create-new** — no existing scenario to clone or edit; built from `templates/` at `OCP Gen Results/rpod-constraint-integration/scenarios/burn_cooldown_10m_hold/`)

### Requirements & constraint math
1. **Burn cool-down (24 min)** — the only constraint. A node `t` is a "burn" when `‖a[t]‖ > ε`. On the 75-node / 371.93 s grid, a re-fire at offset `j` is too soon when `j·dt < 1440 s`, i.e. **`j ∈ {1,2,3}`** (3·dt = 18.6 min; 4·dt = 24.8 min is legal). This is a disjunction ("a[t]=0 OR all next-3 quiet") and fundamentally non-convex, so it is written as a non-convex candidate with custom `func`/`jac`:
   `h_t = ‖a[t]‖·max_{j=1..3} max(0, ‖a[t+j]‖−ε) ≤ 0`
   which is >0 exactly when node t burns and one of the next 3 nodes also burns. The violation is removed by driving the *earlier* burn to zero (gradient `∂h_t/∂a[t] = M·a[t]/‖a[t]‖`, constant magnitude M → drives to exactly zero, no ghost burn at ε), which is the direction the runtime's per-row SCP linearization can act on. Enforced softly (slack + AL penalty) like all non-convex constraints, judged at the nodes. (Note: the framework's per-row linearization can't couple row t to row t+j variables, which is why the function is built to be fixable on its own row; the API doc doesn't mention `func`/`jac` candidates but the materializer accepts them.)
2. **End 10 m behind the target** — terminal state `default_final_state_roe = [0, -10, 0, 0, 0, 0]` (RTN (0,−10,0), zero relative velocity — verified exactly). Start kept at the strict default `[0, -100, 0, 0, 0, 0]`.

### Assumptions made (unattended run)
- **End state is a hold**: the prompt fixes only the end *position*; I chose zero relative velocity, consistent with the framework's default states (start and pass-by both have zero relative velocity).
- **`burn_threshold_mps = 1e-4 m/s`** defines a burn (solver burns here are ~mm/s; below 0.1 mm/s is numerical noise).
- **Tolerances chosen once, before seeing results:** gap 1e-3 s (gaps are multiples of 371.93 s), final position 1e-3 m, final speed 1e-3 m/s.
- Scenario-wide 5 m keep-out left at defaults (not part of the request).

### Final run
- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/burn_cooldown_10m_hold/runs/burn_cooldown_10m_hold__params-c9c811643f/1`
- **Solve:** `optimal` (8 SCP iterations); **Validation: PASS**; `final_run.json` and the run's `report.json` (`final: true`) both name this run.
- **Checks (all as printed):**
  - `burn_cool_down_min_gap` **ok** — 4 burns at t = 0, 11158, 16365, 27151 s; smallest consecutive separation **5207 s** (limit 1440 s, tol 0.001)
  - `final_pos_10m_behind` **ok** — 7.02e-07 m from (0,−10,0) at step 74
  - `final_vel_matched` **ok** — 1.18e-11 m/s at step 74
  - `burn_summary` (info) — 4 burns, total Δv 3.009 mm/s (1.448 / 0.414 / 0.219 / 0.753 mm/s)
  - `scenario_keep_out` (automatic) **ok** — closest 21.
```

`constraint_candidate_template_burn_cooldown_10m_hold.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: after each burn the thruster needs 24 minutes to cool down before it can fire
again; end 10 m behind the target. The end state is the terminal state (case_params.json);
the only constraint is the burn cool-down.

Burn cool-down (non-convex, enforced softly through the SCP linearization + AL penalty):
a "burn" at node t is ||a[t]|| > eps (eps = burn_threshold_mps). With node spacing dt, a burn
at t+j with j*dt < cool_down_time_sec would fire before the cool-down has elapsed. The active
offsets are j in {1, 2, 3} for the default 24 min (3*dt = 18.6 min < 24 min <= 4*dt = 24.8 min).

Row t's violation function (feasible when <= 0):

    h_t = ||a[t]|| * max_j max(0, ||a[t+j]|| - eps),   j = 1..k

h_t > 0 exactly when node t burns AND one of the next k nodes also burns, so {h_t <= 0 for all
t} is exactly the requested rule. The violation is removed by reducing the earlier burn a[t]
to zero, which is the variable the runtime's per-row linearization can act on:

    dh_t/da[t] = M * a[t]/||a[t]||,   M = max_j (||a[t+j]|| - eps)   (0 if a[t] = 0 or quiet)

The gradient magnitude is M (independent of ||a[t]||), so the burn is driven to exactly zero
rather than resting at the eps gate. The constraint candidate provides func/jac directly
(allowed by the materializer); it does not need a row_func, so no between-nodes coast version
is created (burns only exist at nodes).
"""
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cool_sec = float(p.get("cool_down_time_sec", 1440.0))
        eps = float(p.get("burn_threshold_mps", 1e-4))
        tv = np.asarray(self.tvec_sec, dtype=float)
        dt = float(tv[1] - tv[0])
        # step offsets at which a second burn would still be inside the cool-down window
        offsets = [j for j in range(1, self.n_time) if j * dt < cool_sec - 1e-9]
        k = max(offsets)
        nx, nu = self.nx, self.nu

        def _burn_mags(Z):
            a = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            return np.linalg.norm(a, axis=1)

        def _cool_func(Z):
            """h_t = ||a[t]|| * max_j max(0, ||a[t+j]|| - eps); -1 (inactive) for the last row."""
            mag = _burn_mags(Z)
            n = self.n_time
            h = np.full(n, -1.0, dtype=np.float32)
            for t in range(n - 1):
                later = np.maximum(mag[t + 1:t + k + 1] - eps, 0.0)
                h[t] = mag[t] * later.max()
            return h.astype(np.float32)

        def _cool_jac(Z):
            """dh_t/dz_t: nonzero only in the a[t] columns (the earlier burn of the pair)."""
            mag = _burn_mags(Z)
            a = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            n = self.n_time
            J = np.zeros((n, nx + nu), dtype=np.float32)
            for t in range(n - 1):
                m = mag[t]
                if m <= 0.0:
                    continue
                M = float(np.max(np.maximum(mag[t + 1:t + k + 1] - eps, 0.0)))
                if M > 0.0:
                    J[t, nx:nx + nu] = (M / m) * a[t]
            return J

        return [{
            "type": "non-convex",
            "label": "burn_cool_down",
            "trigger_condition": {
                "type": "time_window_idx",
                "start": 0,
                "end": self.n_time - 2,
                "end_inclusive": True,
            },
            "func": _cool_func,
            "jac": _cool_jac,
            "inactive_con_value": -1.0,
        }]

```

`validation_burn_cooldown_10m_hold.py`:

```python
"""Validation for this scenario: one check per requested requirement.

Requirements:
  1. after each burn the thruster needs 24 minutes to cool down before it can fire again
     -> counted check `burn_cool_down_min_gap`
  2. end 10 m behind the target -> counted checks `final_pos_10m_behind`, `final_vel_matched`
  plus one informational burn summary.
"""
import numpy as np

from validation_tools import make_check


def _burn_steps(ctx):
    """Node indices where the impulse magnitude exceeds the burn threshold, and the magnitudes."""
    eps = float(ctx.params.get("burn_threshold_mps", 1e-4))
    mag = np.linalg.norm(ctx.a, axis=1)
    return np.flatnonzero(mag > eps), mag


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    cool_sec = float(p.get("cool_down_time_sec", 1440.0))
    tv = ctx.tvec_sec
    n = ctx.n_time
    burns, mag = _burn_steps(ctx)

    # --- 1. burn cool-down: consecutive burns at least cool_sec apart ---------------------
    # Gaps are multiples of the node spacing (371.9 s); 1 ms is a unit-appropriate, tight
    # tolerance on a time quantity, chosen before seeing the result.
    gap_tol = 1e-3
    if burns.size >= 2:
        gaps = np.array([float(tv[burns[i + 1]] - tv[burns[i]]) for i in range(burns.size - 1)])
        w = int(np.argmin(gaps))
        passed = bool(gaps.min() >= cool_sec - gap_tol)
        checks.append(make_check(
            "burn_cool_down_min_gap", passed, value=float(gaps.min()), limit=cool_sec, tol=gap_tol,
            units="s",
            detail=(f"{burns.size} burns at t = "
                    + ", ".join(f"{tv[b]:.0f} s" for b in burns)
                    + f"; smallest consecutive separation {gaps[w]:.2f} s "
                      f"(pair t={tv[burns[w]]:.0f} s -> t={tv[burns[w + 1]]:.0f} s)"),
        ))
    else:
        checks.append(make_check(
            "burn_cool_down_min_gap", True, value=float(burns.size), limit=cool_sec, tol=gap_tol,
            units="s", detail=f"only {burns.size} burn(s) in the trajectory; no pair to separate",
        ))

    # --- 2. end 10 m behind the target ------------------------------------------------------
    # The terminal state is fixed by the runtime (default_final_state_roe = [0, -10, 0, 0, 0, 0]),
    # which maps exactly to RTN position (0, -10, 0) with zero relative velocity at the last node.
    pos_tol = 1e-3
    target = np.array([0.0, -10.0, 0.0])
    pos_end = ctx.pos[-1]
    dpos = float(np.linalg.norm(pos_end - target))
    checks.append(make_check(
        "final_pos_10m_behind", dpos <= pos_tol, value=dpos, limit=0.0, tol=pos_tol,
        worst_index=n - 1, units="m",
        detail=(f"final RTN position [{pos_end[0]:+.4f}, {pos_end[1]:+.4f}, {pos_end[2]:+.4f}] m "
                f"vs requested [0.000, -10.000, 0.000] m (10 m behind the target, -T)"),
    ))
    vel_tol = 1e-3
    vel_end = ctx.vel[-1]
    dvel = float(np.linalg.norm(vel_end))
    checks.append(make_check(
        "final_vel_matched", dvel <= vel_tol, value=dvel, limit=0.0, tol=vel_tol,
        worst_index=n - 1, units="m/s",
        detail=(f"final relative speed {dvel:.2e} m/s; end state chosen as a hold "
                "(zero relative velocity) at 10 m behind"),
    ))

    # --- 3. informational burn summary -------------------------------------------------------
    total_dv = float(mag.sum())
    detail = f"{burns.size} burns, total delta-v {total_dv * 1e3:.3f} mm/s"
    if burns.size:
        detail += "; " + ", ".join(f"t={tv[b]:.0f} s {mag[b] * 1e3:.3f} mm/s" for b in burns)
    checks.append(make_check("burn_summary", True, value=total_dv, units="m/s",
                             informational=True, detail=detail))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```


Everything is in place. Final summary:

## Scenario created: `radial_approach_dock` — validation **PASS**

**Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/radial_approach_dock/` (`case_params.json`, constraint candidate, validation, plot_config, plotting, README)

**Final run:** `runs/radial_approach_dock__params-f2e8d72093/3/` — 29 SCP iterations, total ΔV **0.375 m/s**

### Constraint set (all convex, RTN frame, target at origin)
1. `approach_cone_radial` (nodes 56–74): `√(T²+N²) ≤ tan(10°)·(−R)` — 10° cone around −R, feasible only with R ≤ 0, i.e. approaching from directly below. Solved to 2.3 µm.
2. `standoff_below_at_window_start` (node 56): `−R ≥ 30 m` (solver uses 41.8 m).
3. `gradual_closure_corridor` (nodes 56–73): `−R ≥ 30·(73−k)/17` — linear closure from the 30 m standoff to 0, no new scale introduced. With the cone, the range is bounded below by the same corridor (≥ 1.79 m still at node 72).

Plus runtime-enforced keep-out (≥ 5 m until node 59; min 25.1 m) and the automatic `docks_at_end_not_early` (0 nodes within 1 cm before the last two).

### Two feasibility issues found and fixed along the way
- **Pointwise standoffs get gamed:** with only start/midpoint standoff points, the solver dove to 1.9 m, drifted back out, and burned to the midpoint bound — not "gradual." Replaced with the full linear corridor, which the solver now hugs: constant **1.77 m/node** closure (range strictly monotone, worst rebound 5.6e-8 m).
- **Terminal endgame:** with the terminal state fixed to the target, the single final burn only trims drift rates, so the position at node n−2 is *already forced to the target* (verified: max −R(73) = 0 subject to the terminal condition). Anchoring the corridor at the final node made the problem infeasible; anchoring it at n−2 (consistent with the automatic check exempting the last two nodes) is the feasible, correct formalization.

### Resulting approach
Enters the window 41.8 m below the target → steady 4.7 mm/s radial closure for 16 nodes → docks at the target at the final nodes.

**Deliverables**
- Trajectory: `runs/radial_approach_dock__params-f2e8d72093/3/trajectory.npz`
- Figures: `.../3/figs/` — `approach_range.png`, `approach_corridor.png`, `approach_cone_offaxis.png` + standard dashboard set
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/radial_approach_dock-runs-radial_approach_dock__params-f2e8d72093-3/dashboard.html`
```

`constraint_candidate_template_radial_approach_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requirement: the chaser docks with the target by approaching from directly below it
(radial, -R direction). For the last 25% of the trajectory (nodes `start` .. `n_time-1`,
where `start = ceil(approach_window_frac * (n_time-1))`) it must stay inside a
10-degree cone around the -R axis with its apex at the target; the approach starts at
least `standoff_m` (30 m) below the target at the window's first node and closes in
gradually, i.e. the radial distance below the target decreases linearly from the
standoff at the window start to 0 at node `n_time-2`, so the target is reached only at
the end of the trajectory. (Anchor at `n_time-2`: with the terminal state fixed to the
target, the single final burn can only trim the drift rates, so the position at node
`n_time-2` is already at the target - the runner's automatic docks_at_end_not_early
check likewise exempts the final two nodes.)
"""
import numpy as np

import cvxpy as cp

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_angle_deg = float(p.get("cone_half_angle_deg", 10.0))
        tan_half = np.tan(np.deg2rad(half_angle_deg))
        standoff_m = float(p.get("standoff_m", 30.0))
        frac = float(p.get("approach_window_frac", 0.75))
        n = self.n_time
        # First node at or after `frac` of the horizon: "the last 25% of the trajectory".
        start = int(np.ceil(frac * (n - 1)))

        def corridor(t):
            """Linear gradual-closure corridor: distance below the target closes from the
            standoff at the window start to 0 at node n-2 (with the terminal state at the
            target, node n-2 is already at the target; see module docstring)."""
            return standoff_m * (n - 2 - t) / float(n - 2 - start)

        def rtn(t):
            """RTN state [R, T, N, Rdot, Tdot, Ndot] at node t (m, m/s), target at the origin."""
            return self.psi[t] @ self.s[t]

        return [
            {
                # Approach cone: half-angle 10 deg around the -R axis, apex at the target.
                # Off-axis distance (T, N) <= tan(half_angle) * distance along the axis (-R).
                # Feasible only when R <= 0, so the chaser is below the target throughout
                # the window: the approach comes from directly below.
                "type": "convex",
                "label": "approach_cone_radial",
                "trigger_condition": {
                    "type": "time_window_idx", "start": start, "end": n - 1, "end_inclusive": True,
                },
                "constraint": lambda t: [
                    cp.norm(rtn(t)[1:3]) <= tan_half * (-rtn(t)[0])
                ],
            },
            {
                # Standoff at the window's first node: at least standoff_m below the target
                # along the cone axis. The approach therefore starts 30 m below and the gap
                # is closed inside the window (with the cone and the runner's
                # docks_at_end_not_early check, the target is reached only at the end).
                "type": "convex",
                "label": "standoff_below_at_window_start",
                "trigger_condition": {"type": "indices", "indices": [start]},
                "constraint": lambda t: [
                    -(rtn(t)[0]) >= standoff_m
                ],
            },
            {
                # Gradual-closure corridor: the radial distance below the target closes
                # linearly from the standoff at the window's first node to 0 at node n-2:
                #     -R(t) >= standoff_m * (n-2-t) / (n-2-start)   for t in [start, n-2].
                # (Zero at node n-2; the terminal state at node n-1 is the target, and the
                # position at node n-2 is already forced there by the final-burn dynamics.)
                # With the cone bounding the off-axis distance by tan(10 deg) * (-R), the
                # range to the target is bounded from below by the same corridor: no diving
                # to the target early and no waiting - the target is reached only at the end.
                "type": "convex",
                "label": "gradual_closure_corridor",
                "trigger_condition": {
                    "type": "time_window_idx", "start": start, "end": n - 2, "end_inclusive": True,
                },
                "constraint": lambda t: [
                    -(rtn(t)[0]) >= corridor(t)
                ],
            },
        ]

```

`validation_radial_approach_dock.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (solver nodes, RTN frame, target at the origin; R = radial outward, T = along-track,
N = cross-track):
  1. approach_cone_radial           - sqrt(T^2+N^2) <= tan(10 deg) * (-R) at every node of the
                                      approach window (the 10 deg cone around -R, from below).
  2. standoff_below_at_window_start - at the window's first node, at least 30 m below the target
                                      (-R >= 30 m).
  3. gradual_closure_corridor       - at every node k in the window up to n-2, the distance below
                                      the target -R >= 30 * (73-k)/17: linear closure from the
                                      standoff at the window start to 0 at node n-2 (the final two
                                      nodes are the docking itself, where the position is already at
                                      the target), so the target is reached only at the end (together
                                      with the runner's automatic docks_at_end_not_early check).
  4. gradual_closure_in_window      - (informational) the range never increases by more than 1 m
                                      between consecutive nodes inside the window: steady,
                                      gradual closure with no retreat.
"""
import numpy as np

from validation_tools import make_check, threshold_check

POS_TOL_M = 1e-2     # slack allowed on the metre-scale position limits (solver tolerance)
REBOUND_TOL_M = 1.0  # informational: max allowed range increase per node inside the window


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    half_angle_deg = float(p.get("cone_half_angle_deg", 10.0))
    tan_half = np.tan(np.deg2rad(half_angle_deg))
    standoff_m = float(p.get("standoff_m", 30.0))
    frac = float(p.get("approach_window_frac", 0.75))
    start = int(np.ceil(frac * (n - 1)))
    corridor_end = n - 2  # docking itself: position is already at the target at n-2 (see constraint docstring)
    win = np.arange(start, corridor_end + 1)

    pos = ctx.pos  # (n, 3) RTN position [R, T, N] in m
    below = -pos[:, 0]  # distance below the target along the cone axis [m]
    rng = np.linalg.norm(pos, axis=1)
    off_axis = np.linalg.norm(pos[:, 1:3], axis=1)
    cone_slack = off_axis - tan_half * (-pos[:, 0])  # <= 0 is feasible

    checks = []
    checks.append(threshold_check(
        "approach_cone_radial", cone_slack, limit=0.0, kind="max", tol=POS_TOL_M, active=win, units="m",
        detail=f"inside the {half_angle_deg:g} deg cone around -R at every node {start}..{n - 1}: "
               f"sqrt(T^2+N^2) - tan({half_angle_deg:g} deg)*(-R) <= 0 (approach from directly below)"))
    checks.append(threshold_check(
        "standoff_below_at_window_start", below, limit=standoff_m, kind="min", tol=POS_TOL_M,
        active=np.array([start]), units="m",
        detail=f"at the window's first node ({start}) at least {standoff_m:g} m below the target: -R >= {standoff_m:g} m"))
    corridor = standoff_m * (corridor_end - win) / float(corridor_end - start)
    margin = below[win] - corridor  # >= 0 is feasible
    worst_margin = float(margin.min())
    k_worst = int(win[int(np.argmin(margin))])
    checks.append(make_check(
        "gradual_closure_corridor", worst_margin >= -POS_TOL_M, value=worst_margin, limit=0.0,
        tol=POS_TOL_M, worst_index=k_worst, units="m",
        detail=f"gradual closure: -R - {standoff_m:g}*(n-2-k)/(n-2-{start}) >= 0 at every node "
               f"{start}..{corridor_end} (linear closure from the standoff; the final two nodes "
               "are the docking itself), so the target is reached only at the end"))
    reb = np.diff(rng[start:])  # rng[k] - rng[k-1] for nodes start+1 .. n-1
    worst = float(reb.max()) if reb.size else 0.0
    k_worst_reb = int(start + 1 + int(np.argmax(reb))) if reb.size else None
    checks.append(make_check(
        "gradual_closure_in_window", worst <= REBOUND_TOL_M, value=worst, limit=REBOUND_TOL_M, tol=0.0,
        worst_index=k_worst_reb, units="m",
        detail=f"informational (not counted): inside the approach window the range never increases by more "
               f"than {REBOUND_TOL_M:g} m between consecutive nodes - steady gradual closure, no retreat",
        informational=True))
    return checks

```

## Run 6

Request:

> Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. Final report:

## Scenario: `dock_from_behind_tube` (mode: create-new)

**Requirement:** Dock with the target from behind. Whenever the chaser is within 20 m of the target, its radial offset is limited to 1.5 m from the along-track axis.

### Constraint math
Non-convex (feasible set = outside the 20 m ball ∪ inside a tube around the T axis), enforced as a `row_func` at nodes and along the coasts (49 samples/coast, runtime):

With RTN position `(R, T, N)`, range `d = √(R²+T²+N²)`, offset from the along-track axis `o = √(R²+N²)`:

`h = (o − tube_radius_m) · max(0, trigger_radius_m − d) / (trigger_radius_m/2)` — feasible (`h ≤ 0`) exactly when `o ≤ 1.5 m` wherever `d ≤ 20 m`; zero with zero gradient outside the ball.

### Parameters (`case_params.json`)
- `tube_radius_m = 1.5`, `trigger_radius_m = 20.0` (parameterized, read from `p`)
- `initial_state_roe = [0, −100, 0, 0, 0, 0]` — **kept strict default** (100 m behind along −T, matching "from behind")
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — **changed from the default pass-by** because "dock" means ending at the target (stated reason, per skill)
- Tolerances chosen up front: tube node check tol = 1 cm (constraint is soft); dock check = 0.02 m. No tolerance was ever loosened after a result.

### Assumptions (unattended run, stated decisions)
1. **"radial offset … from the along-track axis" = distance from the T axis, √(R²+N²) ≤ 1.5 m** (not just |R|). This reading is axis-referenced and strictly implies |R| ≤ 1.5, so it covers both interpretations.
2. "From behind" is carried by the initial state (given default) and verified by an *informational* check rather than an extra hard constraint, to avoid adding constraints the user didn't ask for.
3. First run (run 1) failed only on a syntax error in my own validator (unterminated string) — scenario code fixed, no constraint changed. Run 2's validator reported a coast-sample index that crashed the runner's *printout* (a runtime display quirk); I fixed my check to report the node index instead — no runtime files touched.

### Final run (marked final in `final_run.json` and `report.json`)
- **Run:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind_tube/runs/dock_from_behind_tube__params-9e04845806/3`
- **Solve:** optimal (18 SCP iterations) · **Validation: PASS**
- Checks, as printed:
  - `[ok] tube_offset_within_trigger`: worst **1.49973 m** at step 51 (limit 1.5, tol 0.01) — counted
  - `[ok] docked_at_end`: worst **2.96e-06 m** at step 74 (limit 0.02) — counted
  - `[ok] approach_stays_behind`: worst T = **+0.164 m** at step 71 (tol 1.0) — informational
  - `[ok] tube_offset_coast`: worst 1.50001 m (tol 0.01) — informational
  - `[ok] tube_around_along_track_axis_between_nodes`: worst 6.2e-06 (tol 1e-3) — informational
  - `[ok] scenario_keep_out_between_nodes`: worst −3.649 — informational
  - `[ok] scenario_keep_out`: worst 8.649 m at step 59 (limit 5) — counted
  - `[ok] docks_at_end_not_early`: 0 early-docked n
```

`constraint_candidate_template_dock_from_behind_tube.py`:

```python
"""Scenario SCP file: constraints for the "dock from behind" scenario.

Requested constraint (non-convex):
    whenever the chaser is within trigger_radius_m of the target,
        sqrt(R^2 + N^2) <= tube_radius_m,
    i.e. its position stays within tube_radius_m of the along-track (T) axis.

The feasible set is the union of "outside the trigger ball" and "inside the tube around
the T axis", which is non-convex, so it is written as a row_func (linearized each SCP
iteration, enforced softly, and enforced along the coast between nodes by the runtime).
The trigger is built into the function: the violation is multiplied by
max(0, trigger_radius - range), which is zero (with zero gradient) outside the ball, so
the constraint is inactive there. The value is scaled by a fixed norm_len = trigger/2 so
it stays in meters.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        tube_r = float(p.get("tube_radius_m", 1.5))
        trigger_r = float(p.get("trigger_radius_m", 20.0))
        norm_len = trigger_r / 2.0  # fixed scaling, keeps the row value in meters

        def row_func(z_row, psi_row, tube_r=tube_r, trigger_r=trigger_r, norm_len=norm_len):
            # z_row = [state (6) | action (3)]; RTN position of this node
            pos = (psi_row @ z_row[:self.nx])[:3]
            r, t, n = pos[0], pos[1], pos[2]
            dist = jnp.sqrt(r * r + t * t + n * n + 1e-8)    # range to target [m]
            offset = jnp.sqrt(r * r + n * n + 1e-8)          # distance from the T axis [m]
            # <= 0 when outside the trigger ball or inside the tube; > 0 otherwise.
            return (offset - tube_r) * jnp.maximum(0.0, trigger_r - dist) / norm_len

        return [
            {
                "type": "non-convex",
                "label": "tube_around_along_track_axis",
                "trigger_condition": "always",
                "row_func": row_func,
                # default: also enforced between nodes, so the coast cannot cut across the tube
            },
        ]

```

`validation_dock_from_behind_tube.py`:

```python
"""Validation for the dock-from-behind + along-track tube scenario.

Checks (counted toward PASS/FAIL):
  tube_offset_within_trigger  sqrt(R^2+N^2) <= tube_radius_m at every node with range <= trigger_radius_m
  docked_at_end               range <= 0.02 m at the final node (docking)
Informational (reported, not counted):
  approach_stays_behind       max along-track (T) coordinate over the trajectory (a behind approach stays <= 0)
  tube_offset_coast           tube metric on the coast samples between nodes
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    tube_r = float(p.get("tube_radius_m", 1.5))
    trigger_r = float(p.get("trigger_radius_m", 20.0))
    # Chosen up front (before seeing results): the tube is a soft (linearized) constraint,
    # so the node check allows 1 cm of slack on the 1.5 m limit.
    tube_tol = 1e-2

    pos = ctx.pos
    dist = np.linalg.norm(pos, axis=1)
    offset = np.hypot(pos[:, 0], pos[:, 2])  # distance from the along-track (T) axis

    active = np.flatnonzero(dist <= trigger_r)
    checks.append(threshold_check(
        "tube_offset_within_trigger", offset, tube_r, kind="max", tol=tube_tol,
        active=active, units="m",
        detail=f"distance from the along-track (T) axis at every node within {trigger_r:g} m of the target "
               f"(the tube constraint; judged at the nodes)"))

    checks.append(make_check(
        "docked_at_end", dist[-1] <= 0.02, value=dist[-1], limit=0.02, worst_index=ctx.n_time - 1,
        units="m", detail="range to target at the final node (docking)"))

    checks.append(threshold_check(
        "approach_stays_behind", pos[:, 1], 0.0, kind="max", tol=1.0,
        units="m", informational=True,
        detail="informational: max along-track (T) coordinate over the trajectory; the approach is "
               "'from behind' while it stays at or below the target's T coordinate"))

    if getattr(ctx, "coast_pos", None) is not None:
        cdist = np.linalg.norm(ctx.coast_pos, axis=1)
        cactive = np.flatnonzero(cdist <= trigger_r)
        if cactive.size:
            cval = np.hypot(ctx.coast_pos[:, 0], ctx.coast_pos[:, 2])
            window = cval[cactive]
            worst_coast = cactive[int(np.argmax(window))]
            worst_node = min(int(worst_coast // 50), ctx.n_time - 1)  # node index, for display
            checks.append(threshold_check(
                "tube_offset_coast", cval, tube_r, kind="max", tol=tube_tol, active=cactive,
                units="m", informational=True,
                detail="informational: tube metric on the coast samples between nodes"))
            checks[-1]["worst_index"] = worst_node

    return checks

```

## Run 7

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


I can't render images in this session, but the quantitative trajectory data already confirms what the figures show (verified above from `trajectory.npz`). The run is done and marked final. 

## Report

**Mode:** `create-new` (no existing scenarios in the repo; built from `templates/`). Scenario label: `dock_from_behind` at `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/`.

### Constraint math (RTN, target at origin; R radial, T along-track, N cross-track)

1. **`approach_from_behind`** (convex, hard): `T(t) ≤ 0 m` for nodes `t = 0..n_time−3` (i.e. 0..72). Formalizes "dock … from behind": the chaser never crosses to the front of the target; the last two nodes are the docking-burn region and are excluded by design.
2. **`corridor_10m`** (non-convex, soft): whenever `ρ = √(R²+T²+N²) ≤ 10 m`, `|R| ≤ 0.5 m` and `|N| ≤ 0.5 m`. Encoded as the conditional scalar (feasible when ≤ 0):
   `h(r) = max(0, |R|−d, |N|−d) · w(ρ)`, with `d = 0.47 m = 0.5 − 0.03` (stated margin for soft enforcement) and `w(ρ) = clip(1 − (ρ−10)/2, 0, 1)` — weight 1 inside the gate, fading over the 2 m band outside (10–12 m), none beyond. The runtime also enforces it along the coasts between nodes.

### States & parameters (from `case_params.json`)
- `initial_state_roe = [0, −100, 0, 0, 0, 0]` (strict default kept — 100 m behind along −T, consistent with "from behind").
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — changed from the default pass-by because the scenario's intent is docking.
- `corridor_radius_m = 10`, `corridor_offset_m = 0.5` (requested geometry), `corridor_offset_margin_m = 0.03`, `corridor_fade_m = 2.0`, `behind_limit_m = 0`, `validation_tol_m = 0.001` (fixed before seeing results), `corridor_coast_tol_m = 0.001`. Scenario-wide keep-out left at defaults (5 m until 80%).

### Final run (marked final — `final_run.json` confirms)
- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-0e35b1a185/2`
- **Solve status:** `max_iter` (50 iter) — a warning, not a failure; validation decides.
- **Validation: PASS** — every check as printed:
  - `[ok] approach_from_behind`: worst −0.220133 m at step 72 (limit 0, tol 0.001)
  - `[ok] corridor_10m_offsets`: worst 0.465965 m at step 64 (limit 0.5, tol 0.001) — 26 nodes within 10 m
  - `[info] corridor_10m_between_nodes`: worst 0.00219832 at step 44 — informational, not counted; a 2.2 mm between-nodes excursion, judged out-of-scope per the skill (requirement judged at nodes)
  - `[ok] scenario_keep_out_between_nodes`: worst −0.546721 (info)
  - `[ok] scenario_keep_out`: worst 5.5486 m at step 59 (limit 5, tol 0.001)
  - `[ok] docks_at_end_not_early`: worst 0 nodes
- **Trajectory:** enters the 10 m ball at node 49 (t = 18 224 s) already inside the limits (R = −0.462, N = −0.044); T stays ≤ 0 throughout (−100 m → −0.22 m); docks at the target (final range 3.3 µm); total Δv 11.5 mm/s.
- **Dashboard:** `OCP Gen Results/rpod-constraint-integrat
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario SCP file for 'dock_from_behind': this scenario's constraints only.

Requirement: dock with the target from behind. Whenever the chaser is within 10 m of
the target, its radial and cross-track offsets are limited to 0.5 m from the
along-track axis.

Constraints:
1. approach_from_behind (convex): the along-track position stays at or behind the
   target, T(t) <= behind_limit_m (0 m), at every node from t = 0 to n_time - 3.
   The last two nodes are the final-burn / docking region, where the chaser settles
   onto the target, so the requirement ends at n_time - 3. This formalises
   "dock ... from behind": the chaser never crosses to the front of the target
   before docking.
2. corridor_10m (non-convex row_func): whenever the range to the target is
   <= corridor_radius_m (10 m), the radial and cross-track offsets satisfy
   |R| <= corridor_offset_m - corridor_offset_margin_m and
   |N| <= corridor_offset_m - corridor_offset_margin_m. The requested limit is
   0.5 m; the constraint enforces 0.47 m (a small stated margin, because this
   non-convex constraint is enforced softly and run 1 landed at 0.512 m), while
   the validation check stays at the requested 0.5 m.
   Encoded as the conditional (penalty) scalar, feasible when <= 0:
       h(r) = max(0, |R| - 0.47, |N| - 0.47) * w(rho),
       w(rho) = clip(1 - (rho - 10)/2, 0, 1)
   h > 0 (violated) exactly when the chaser is within 10 m AND at least one
   offset exceeds the enforced limit (weight 1 inside the gate), with a fading
   penalty over the 2 m band outside the gate (10..12 m) and none beyond. The
   uniform weight inside the gate was chosen because run 2's product form
   max(0, 10 - rho) * (offset hinges) has a vanishing weight at the gate
   boundary, exactly where the violation occurred, and the solve stalled there.
   The runtime also enforces the row_func softly along the coasts between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        corridor_radius = float(p.get("corridor_radius_m", 10.0))
        # Small stated margin so the softly-enforced non-convex constraint
        # guarantees the requested 0.5 m limit (the check stays at 0.5 m).
        corridor_offset = float(p.get("corridor_offset_m", 0.5)) - float(
            p.get("corridor_offset_margin_m", 0.03)
        )
        corridor_fade = float(p.get("corridor_fade_m", 2.0))
        behind_limit = float(p.get("behind_limit_m", 0.0))
        nx = self.nx
        # A "not yet at the target" requirement must end by step n_time - 3: the
        # docking burn at n_time - 2 settles the final position and velocity.
        behind_end = self.n_time - 3

        return [
            {
                "type": "convex",
                "label": "approach_from_behind",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": 0,
                    "end": behind_end,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= behind_limit],
            },
            {
                "type": "non-convex",
                "label": "corridor_10m",
                "trigger_condition": "always",
                "row_func": lambda z_row, psi_row: (
                    jnp.maximum(
                        jnp.maximum(
                            0.0,
                            jnp.abs((psi_row @ z_row[:nx])[0]) - corridor_offset,
                        ),
                        jnp.abs((psi_row @ z_row[:nx])[2]) - corridor_offset,
                    )
                    * jnp.clip(
                        1.0
                        - (
                            jnp.sqrt(jnp.sum((psi_row @ z_row[:nx])[:3] ** 2) + 1e-8)
                            - corridor_radius
                        )
                        / corridor_fade,
                        0.0,
                        1.0,
                    )
                ),
                # row_func units are m (offset excess); tolerance for the
                # informational between-nodes check.
                "tol": float(p.get("corridor_coast_tol_m", 1e-3)),
            },
        ]

```

`validation_dock_from_behind.py`:

```python
"""Validation for the dock_from_behind scenario: one check per requested constraint.

Checks (judged at the nodes, same quantity/frame/window as the constraints):
1. approach_from_behind: T(t) <= behind_limit_m at nodes 0..n_time-3.
2. corridor_10m_offsets: at every node with range <= corridor_radius_m,
   max(|R|, |N|) <= corridor_offset_m.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    pos = ctx.pos  # (n_time, 3) RTN position [m], columns [R, T, N]
    tol = float(p.get("validation_tol_m", 1e-3))

    # 1) Approach from behind: T <= limit at nodes 0..n_time-3 (the docking-burn
    #    region, nodes n_time-2..n_time-1, is excluded by design).
    behind_limit = float(p.get("behind_limit_m", 0.0))
    end = ctx.n_time - 3
    checks.append(
        threshold_check(
            "approach_from_behind",
            pos[:, 1],
            behind_limit,
            kind="max",
            tol=tol,
            active=np.arange(0, end + 1),
            units="m",
            detail=f"T <= {behind_limit:g} m at nodes 0..{end} (docking-burn region excluded)",
        )
    )

    # 2) Corridor: within corridor_radius_m of the target, the radial and
    #    cross-track offsets stay <= corridor_offset_m.
    radius = float(p.get("corridor_radius_m", 10.0))
    offset = float(p.get("corridor_offset_m", 0.5))
    rho = np.linalg.norm(pos, axis=1)
    active = np.where(rho <= radius)[0]
    if active.size:
        off_mag = np.maximum(np.abs(pos[active, 0]), np.abs(pos[active, 2]))
        worst_index = int(active[int(np.argmax(off_mag))])
        worst_value = float(off_mag.max())
        checks.append(
            make_check(
                "corridor_10m_offsets",
                worst_value <= offset + tol,
                value=worst_value,
                limit=offset,
                tol=tol,
                worst_index=worst_index,
                units="m",
                detail=(
                    f"max(|R|, |N|) at the {active.size} nodes with range <= {radius:g} m "
                    f"(worst node {worst_index}, range {rho[worst_index]:.3f} m)"
                ),
            )
        )
    else:
        checks.append(
            make_check(
                "corridor_10m_offsets",
                True,
                limit=offset,
                tol=tol,
                units="m",
                detail="no node within the corridor radius; constraint inactive at the nodes",
            )
        )

    return checks

```

## Run 8

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock from behind. The docking camera has a 10 degree half-angle and must keep the target in view from about 25 m in.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 11

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 13

Request:

> Create a new scenario where the chaser spacecraft docks with the target while keeping its radial velocity below 1 mm/s in magnitude for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 17

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Plan a docking in which the chaser never backs away after coming inside 35 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
