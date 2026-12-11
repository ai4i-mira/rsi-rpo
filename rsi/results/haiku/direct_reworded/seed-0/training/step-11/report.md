# Report

0 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. The final run has both requirements met, and it is marked final.

**Result** (`dv_late_share_10pct`, final run `late-dv-restricted`, solve optimal, 1 iteration)
- **Late delta-v share:** 9.88% against a 10% limit (tolerance 0.001). Late delta-v is 0.0009 m/s of 0.0094 m/s total.
- **Final position:** RTN `[0.0, 100.0, -0.0]` m, which is 100 m ahead along +T (error 3e-6 m against a 0.5 m tolerance).
- **Other checks:** scenario-wide keep-out passes (closest approach 12.5 m against 5 m). The informational `scenario_keep_out_between_nodes` check is also satisfied.
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dv_late_share_10pct-runs-dv_late_share_10pct__params-f315119-07a9887400/dashboard.html`
- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/dv_late_share_10pct/runs/dv_late_share_10pct__params-f31511950e/late-dv-restricted/`

**Reference run:** Without the delta-v constraint, the late share was 49.9% (FAIL). The run is kept as `reference-no-dv-constraint` and is not marked final. Its burns supplied the unit directions in `dv_reference_directions.json`.

**Decisions I made (no one was available to ask):**
- **Mode:** create-new. No source scenario was involved.
- **Initial and final states:** both kept at the defaults. `[0, -100, 0, 0, 0, 0]` is the start and `[0, 100, 0, 0, 0, 0]` is the terminal state, which already means 100 m ahead along +T.
- **Late window:** nodes with index/(n−1) ≥ 0.5 are late (nodes 37–74). The boundary node is included. The early window is the strict complement.
- **Math:** share ≤ 10% is equivalent to late ≤ (1/9)·early. The early norms are replaced by their affine underestimates g_i·a_i, which gives a convex constraint that implies the requirement. This is the method from the skill's rule r1.
- **Tolerances, chosen before results:** 0.001 on the share and 0.5 m on the terminal position.

**Trade-off to note:** the convex restriction is sufficient, not exact. The solution spends less late delta-v than required (9.88%, not 10%), and the total delta-v rose from 0.0051 m/s in the reference to 0.0094 m/s. The requirement is met, but the solution is not minimum-delta-v.

Nothing was committed. Git is blocked in this run.
```

`constraint_candidate_template_dv_late_share_10pct.py`:

```python
"""Scenario SCP file: late delta-v share (last 50% of the trajectory <= 10% of total delta-v).

Axis / index mapping: none (delta-v is a norm, no direction is constrained).

Math (f_i = i / (n_time - 1), E = {f_i < 0.5}, L = {f_i >= 0.5}, a_i = impulsive burn at node i):
    share = sum_L ||a_i|| / sum_all ||a_i|| <= 0.10
    <=> sum_L ||a_i|| <= c * sum_E ||a_i||,  c = f / (1 - f) = 1/9
The right-hand side is concave, so it is replaced by a convex restriction that implies the requirement:
    ||a_i|| >= g_i . a_i  (g_i a fixed unit vector, or [1, 0, 0] for a zero burn)
    sum_L ||a_i|| <= c * sum_E g_i . a_i
g_i comes from the tagged reference run (dv_reference_directions.json), i.e. a_i / ||a_i|| from a solve
without this constraint. Set dv_restriction_on=false to produce that reference run.
"""
import json
from pathlib import Path

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

_DIRECTIONS_FILE = Path(__file__).resolve().parent / "dv_reference_directions.json"


def _truthy(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _load_directions(n):
    data = json.loads(_DIRECTIONS_FILE.read_text(encoding="utf-8"))
    G = np.asarray(data["directions"], dtype=float)
    if G.shape != (n, 3):
        raise ValueError(f"dv_reference_directions.json has shape {G.shape}, expected ({n}, 3)")
    return G


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not _truthy(p.get("dv_restriction_on", True)):
            return []

        n = self.n_time
        f0 = float(p.get("dv_window_start_frac", 0.5))
        f = float(p.get("max_late_dv_share", 0.10))
        c = f / (1.0 - f)
        late = [i for i in range(n) if i / (n - 1) >= f0 - 1e-12]
        early = [i for i in range(n) if i / (n - 1) < f0 - 1e-12]
        G = _load_directions(n)

        def late_share(t):
            late_norm = sum(cp.norm(self.a[i]) for i in late)
            early_lin = sum(self.a[i] @ G[i] for i in early)
            return [late_norm <= c * early_lin]

        return [
            {
                "type": "convex",
                "label": "late_dv_share",
                "trigger_condition": {"type": "indices", "indices": [0]},  # one row carries the whole sum
                "constraint": late_share,
            }
        ]

```

`validation_dv_late_share_10pct.py`:

```python
"""Validation: terminal position 100 m ahead (+T) and late delta-v share <= 10%.

Computed independently from ctx.a and ctx.pos (not from the constraint's expression).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    f0 = float(p.get("dv_window_start_frac", 0.5))
    f = float(p.get("max_late_dv_share", 0.10))
    share_tol = float(p.get("dv_share_tol", 1e-3))
    ahead = float(p.get("final_ahead_m", 100.0))
    pos_tol = float(p.get("final_position_tol_m", 0.5))

    checks = []

    # Late delta-v share: nodes with i/(n-1) >= 0.5 against the total over all nodes.
    dv = np.linalg.norm(ctx.a, axis=1)
    frac = np.arange(n) / (n - 1)
    late_mask = frac >= f0 - 1e-12
    total = float(dv.sum())
    late = float(dv[late_mask].sum())
    share = late / total if total > 0.0 else 0.0
    first_late = int(np.argmax(late_mask))
    checks.append(make_check(
        "late_dv_share", share <= f + share_tol, value=share, limit=f, tol=share_tol, units="fraction",
        detail=(f"late nodes {first_late}..{n - 1} (f >= {f0}); late dv {late:.4f} m/s of total {total:.4f} m/s"),
    ))

    # Terminal position: RTN target-frame position at the last node, expected at [0, ahead, 0] (+T is ahead).
    target = np.array([0.0, ahead, 0.0])
    err = float(np.linalg.norm(ctx.pos[-1] - target))
    checks.append(make_check(
        "final_position_100m_ahead", err <= pos_tol, value=err, limit=0.0, tol=pos_tol, units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m, target {target.tolist()} m",
    ))
    return checks

```

## Run 2

Request:

> Plan a trajectory that ends with the chaser docking with the target. Once the chaser is within 40 metres of the target, its range must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The trajectory passes every counted check and is marked as the final run. The solve itself needs one caveat: CLARABEL errored on the first subproblem and ECOS completed the solve, and the solver reported `optimal` after one iteration.

**Result:** `range_monotone_dock_40m__params-1ddf1b8f48/monotone-k38-rerun` (marked final in `final_run.json`). Solve status `optimal (1 iter)`, validation PASS.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/range_monotone_dock_40m/`
- Start: `[0, -100, 0, 0, 0, 0]` (default). End: `[0, 0, 0, 0, 0, 0]`, changed from the pass-by default because the requirement ends in docking.
- Zone entry node `k0 = 38`, taken from a tagged baseline solve without the constraint (`--tag baseline`). The baseline first enters 40 m at node 38 (36.99 m) and is not monotone afterwards, so the constraint is active.
- Constraints, following the skill's rules r2 and r8:
  - Non-convex: range ≥ 40 m on nodes 0–37, so 38 is the real entry node.
  - Convex: range ≤ 40 m on nodes 38–74.
  - Convex: `||r_{k+1}|| ≤ g_k·r_k` for each pair from 38 onward, with `g_k` the baseline unit direction. This implies the range cannot increase. It is a sufficient restriction, not the exact condition.

**Checks in the final run (tolerance 1 mm, set before solving):**
- `range_zone_pre_entry`: worst 43.15 m at node 37 — PASS.
- `range_zone_keep_in`: worst 40.00 m at node 38 — PASS.
- `range_nonincrease_in_zone`: largest increase is −2.3e-8 m — PASS.
- `range_docked_at_end`: 2.3e-6 m — PASS.
- `docks_at_end_not_early`, `scenario_keep_out` (min 13.3 m, limit 5 m) — PASS.

**Caveats:**
- **Solver:** the log shows a CLARABEL `solver_error` on the first subproblem, with ECOS as fallback. The reported status is `optimal`. I did not verify the dynamics defect at convergence beyond the log. The baseline log has no solver error.
- **Between nodes:** the informational `range_nonincrease_coast` check shows a range increase of 1.7 mm along the coast from node 43. This is not judged, because the constraint applies at nodes only.
- **Run history:** `monotone-k38` is the first final attempt. Its printer crashed on an informational check that reported a coast-sample index instead of a node index. I fixed the validator and re-ran as `monotone-k38-rerun`, which is the final run. The earlier folder is kept as the record.
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/range_monotone_dock_40m-runs-range_monotone_dock_40m__params-033be1660c/dashboard.html`.

**Choices I made without asking:**
- Docking end state, as above.
- Entry node from one baseline solve.
- The pre-entry keep-out (range ≥ 40 m before node 38). This is needed so the monotone restriction starts at the actual entry node. The requirement does not state it.
- Monotone restriction as a sufficient convex form, using baseline reference directions.
- Validation tolerance of 1 mm.

`OCP Gen Results/` is new and untracked. Git was not used.
```

`constraint_candidate_template_range_monotone_dock_40m.py`:

```python
"""Scenario SCP file: range must only decrease once the chaser is within 40 m; dock at the end.

Requirement: "Once the chaser is within 40 m of the target, its range must only decrease until contact."

Quantities (RTN, target at the origin; state order R, T, N = indices 0, 1, 2):
    r_k   = (psi[k] @ s[k])[:3]          RTN position of the chaser at node k [m]
    range = ||r_k||                       [m]
    zone  = 40 m                          (range_zone_m)

Zone entry node k0 (range_zone_entry_node): the first node whose range is <= 40 m in one tagged
baseline solve without this constraint (monotone_range_enabled = false). Chosen once, see README.

Constraints (rules r2 and r8 of SKILL.md):
  (a) non-convex keep-out: range >= 40 m on nodes 0 .. k0-1, so the zone is first entered at k0.
  (b) convex keep-in:      range <= 40 m on nodes k0 .. n-1 (stays inside once entered).
  (c) convex monotone restriction for each node pair k -> k+1, k0 <= k <= n-2:
          ||r_{k+1}|| <= g_k . r_k
      with g_k a fixed unit vector (the baseline direction r_k / ||r_k||). Since g_k . r_k <= ||r_k||,
      this implies ||r_{k+1}|| <= ||r_k||: the range cannot increase. Once docked (range 0) it stays 0.
      Any unit g_k gives a valid restriction; the baseline direction makes it feasible.
"""
import json
from pathlib import Path

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

SCENARIO_DIR = Path(__file__).resolve().parent


def _monotone_pair(owner, k, g_k):
    """Convex restriction ||r_{k+1}|| <= g_k . r_k for the node pair k -> k+1."""
    def constraint(t):
        r_next = (owner.psi[k + 1] @ owner.s[k + 1])[:3]
        r_cur = (owner.psi[k] @ owner.s[k])[:3]
        return [cp.norm(r_next) <= cp.sum(cp.multiply(g_k, r_cur))]

    return {
        "type": "convex",
        "label": f"range_nonincrease_{k:02d}",
        "trigger_condition": {"type": "indices", "indices": [k]},
        "constraint": constraint,
    }


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not p.get("monotone_range_enabled", True):
            return []  # reference (baseline) solve: no constraint

        zone = float(p.get("range_zone_m", 40.0))
        k0 = p.get("range_zone_entry_node")
        if k0 is None:
            raise ValueError("range_zone_entry_node must be set in case_params.json (from the baseline run)")
        k0 = int(k0)
        n = self.n_time
        if not (0 <= k0 <= n - 1):
            raise ValueError(f"range_zone_entry_node={k0} outside 0..{n - 1}")

        ref_file = SCENARIO_DIR / str(p.get("reference_directions_file", "reference_directions.json"))
        g = np.asarray(json.loads(ref_file.read_text(encoding="utf-8"))["unit_vectors"], dtype=float)
        if g.shape != (n, 3):
            raise ValueError(f"reference directions shape {g.shape}, expected {(n, 3)}")

        cands = []

        # (a) before the zone is entered: outside 40 m (non-convex keep-out, as a plain row).
        if k0 > 0:
            cands.append({
                "type": "non-convex",
                "label": "range_outside_zone_before_entry",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k0 - 1, "end_inclusive": True},
                "row_func": lambda z_row, psi_row: zone - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
            })

        # (b) from the entry node on: inside 40 m (convex keep-in).
        cands.append({
            "type": "convex",
            "label": "range_inside_zone_after_entry",
            "trigger_condition": {"type": "time_window_idx", "start": k0, "end": n - 1, "end_inclusive": True},
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= zone],
        })

        # (c) from the entry node on: range never increases (convex restriction per node pair).
        for k in range(k0, n - 1):
            cands.append(_monotone_pair(self, k, g[k]))

        return cands

```

`validation_range_monotone_dock_40m.py`:

```python
"""Validation: range only decreases once the chaser is within 40 m, and the chaser docks at the end.

Independent of the constraint's own expressions: range is computed from the RTN position columns
(R = pos[:, 0], T = pos[:, 1], N = pos[:, 2]) of the node trajectory, and the zone entry node is read
from case_params (range_zone_entry_node), not recomputed from the solver.

Checks (counted):
  range_zone_pre_entry     range >= 40 m at nodes 0 .. k0-1 (chaser outside the zone before entry)
  range_zone_keep_in       range <= 40 m at nodes k0 .. n-1
  range_nonincrease_in_zone  for every node j with range_j <= 40 m: range_{j+1} - range_j <= tol
  range_docked_at_end      range at the last node <= docked_tol (docking at the end)
Informational:
  range_zone_reference_entry   (baseline run only) first node with range <= 40 m
  range_nonincrease_coast      range along the coast between nodes, once within 40 m (not judged)
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    zone = float(p.get("range_zone_m", 40.0))
    tol = float(p.get("monotone_tol_m", 1e-3))
    docked_tol = float(p.get("docked_tol_m", 1e-3))
    n = int(ctx.n_time)

    pos = np.asarray(ctx.pos, dtype=float)
    rng = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + pos[:, 2] ** 2)

    checks = []
    k0 = p.get("range_zone_entry_node")
    if not p.get("monotone_range_enabled", True) or k0 is None:
        inside = np.flatnonzero(rng <= zone)
        first = int(inside[0]) if inside.size else -1
        checks.append(make_check(
            "range_zone_reference_entry", True, value=first if first >= 0 else None, worst_index=first if first >= 0 else None,
            units="node", informational=True,
            detail=f"baseline (no range constraint): first node with range <= {zone:g} m is {first}; "
                   f"range at that node {rng[first]:.3f} m" if first >= 0 else "baseline never enters the zone",
        ))
        return checks

    k0 = int(k0)

    # Before entry: outside the zone.
    pre = np.arange(0, k0)
    checks.append(threshold_check(
        "range_zone_pre_entry", rng, limit=zone, kind="min", tol=tol, active=pre, units="m",
        detail=f"range >= {zone:g} m at nodes 0..{k0 - 1} (before the zone entry node {k0})"))

    # From entry on: inside the zone.
    post = np.arange(k0, n)
    checks.append(threshold_check(
        "range_zone_keep_in", rng, limit=zone, kind="max", tol=tol, active=post, units="m",
        detail=f"range <= {zone:g} m at nodes {k0}..{n - 1}"))

    # Once within the zone, the range never increases from one node to the next.
    diffs = np.diff(rng)                     # diffs[j] = range_{j+1} - range_j
    within = rng[:-1] <= zone                # node j is within 40 m
    active = np.flatnonzero(within)
    checks.append(threshold_check(
        "range_nonincrease_in_zone", diffs, limit=0.0, kind="max", tol=tol, active=active, units="m",
        detail=f"for every node j with range <= {zone:g} m, range_(j+1) - range_j <= 0 (tol {tol:g} m); "
               "worst value is the largest increase, worst_index is the node j"))

    # Docking at the end.
    checks.append(make_check(
        "range_docked_at_end", bool(rng[-1] <= docked_tol), value=rng[-1], limit=0.0, tol=docked_tol,
        worst_index=n - 1, units="m", detail="range at the last node (contact with the target)"))

    # Informational: between nodes, using the coast samples.
    coast = np.asarray(ctx.coast_pos, dtype=float)
    cn = np.sqrt(coast[:, 0] ** 2 + coast[:, 1] ** 2 + coast[:, 2] ** 2)
    step = (cn.size - 1) // max(n - 1, 1)
    if step > 0 and cn.size > 1:
        start = step * k0
        idx = np.arange(start, cn.size - 1)
        cd = np.diff(cn)                       # cd[i] = cn[i+1] - cn[i]
        mask = idx[cn[idx] <= zone]
        coast_check = threshold_check(
            "range_nonincrease_coast", cd, limit=0.0, kind="max", tol=tol, active=mask, units="m", informational=True,
            detail="informational: change of range between consecutive coast samples once within 40 m; "
                   "worst_index is the node the coast starts from")
        if coast_check["worst_index"] is not None:  # report a node index, not a coast-sample index
            coast_check["worst_index"] = int(coast_check["worst_index"] // step)
        checks.append(coast_check)

    return checks

```

## Run 3

Request:

> Flight, we need a plan where the chaser holds at least 25 m behind the target until the midpoint of the trajectory, and after that the chaser goes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The plan is built, solved, and passes. The chaser stays at least 25 m behind the target up to the trajectory midpoint, then goes by it.

**Result (final run, PASS)**
- Scenario: `chaser_behind_25m_to_midpoint`
- Run: `runs/chaser_behind_25m_to_midpoint__behind_offset_m-25__behind_tol_m-0.001__midpoint_frac-0.5/1/`
- Solver status: `optimal` (4 iterations). Marked final, and the runner confirms exactly one final run.
- Checks:
  - `behind_at_least_25m_until_midpoint`: PASS. Worst value 25.0000005 m against the 25 m limit, at node 37 (the midpoint node).
  - `scenario_keep_out` (runtime-added, 5 m until 80%): PASS, worst 5.08 m.
  - Informational only: the coast-sample minimum behind-distance up to the midpoint is 25.0000005 m, and the midpoint window description.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/master_dashboard.html`
- Constraint figure: `.../figs/behind_offset_vs_limit.png`. It shows the offset above the 25 m line through the shaded window, then crossing the target and ending 100 m ahead.

**Files written** (under `OCP Gen Results/rpod-constraint-integration/scenarios/chaser_behind_25m_to_midpoint/`): the constraint, validation, plotting and plot-config modules, `case_params.json`, and `README.md`.

**Assumptions and choices**
- **"25 m behind"** is read as an along-track offset, −T ≥ 25 m (T is index 1), not a range. A range reading would also allow the chaser beside the target.
- **"Until the midpoint"** is time fraction 0.5, mapped to nodes by idx/(n−1) ≤ 0.5. The boundary node is included, so the window is nodes 0–37 of 74.
- **After the midpoint** there is no constraint. The default final state (+100 m ahead, a pass-by) is kept, so the chaser goes by the target.
- **Initial state** is the default (100 m behind). It satisfies the constraint by construction.
- **Tolerance** is 1 mm, chosen before the solve.
- The constraint is linear, so it is convex and enforced exactly at the nodes. Between nodes it is only reported as informational.
- Mode was create-new, since no source scenario was named.

**Checks run before the solve:** the validator classifies a point 30 m straight behind as passing, and points straight above or ahead as failing.

Git was not used in this run, and I did not commit anything. The new `OCP Gen Results/` folder is untracked.
```

`constraint_candidate_template_chaser_behind_25m_to_midpoint.py`:

```python
"""Scenario SCP file: the chaser holds at least 25 m behind the target until the trajectory midpoint.

RTN mapping (psi[t] @ s[t] = [R, T, N, Rdot, Tdot, Ndot]):
    R = index 0 (radial), T = index 1 (along-track), N = index 2 (orbit normal)
    behind = -T = index 1, so "behind by at least d" is  -T >= d, i.e.  T <= -d.

Window: nodes t with t/(n_time-1) <= midpoint_frac (inclusive, so the midpoint node is included).
After the midpoint there is no constraint, so the chaser may go by the target.
This constraint is linear in the state, hence convex: it is enforced exactly at the nodes.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        behind_m = float(p.get("behind_offset_m", 25.0))
        mid_frac = float(p.get("midpoint_frac", 0.5))
        last = int(np.floor(mid_frac * (self.n_time - 1) + 1e-9))  # last node with t/(n-1) <= mid_frac
        window = list(range(0, last + 1))
        return [
            {
                "type": "convex",
                "label": "hold_behind_25m_until_midpoint",
                "trigger_condition": {"type": "indices", "indices": window},
                # -T >= behind_m  <=>  T <= -behind_m  (behind = -T = index 1)
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -behind_m],
            }
        ]

```

`validation_chaser_behind_25m_to_midpoint.py`:

```python
"""Validation: the chaser is at least 25 m behind the target (-T >= 25 m) at every node up to the midpoint.

Computed independently from the RTN position columns: behind = -ctx.pos[:, 1] (T is column 1).
Window: nodes with t/(n_time-1) <= midpoint_frac, inclusive (same node set as the constraint).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _last_node(n_time, mid_frac):
    return int(np.floor(mid_frac * (n_time - 1) + 1e-9))


def run_all_validations(ctx):
    p = ctx.params
    behind_m = float(p.get("behind_offset_m", 25.0))
    mid_frac = float(p.get("midpoint_frac", 0.5))
    tol = float(p.get("behind_tol_m", 1e-3))

    last = _last_node(ctx.n_time, mid_frac)
    window = np.arange(0, last + 1)
    behind = -ctx.pos[:, 1]  # behind = -T

    checks = []
    checks.append(threshold_check(
        "behind_at_least_25m_until_midpoint", behind, behind_m, kind="min", tol=tol,
        active=window, units="m",
        detail=f"nodes 0..{last} (t/(n-1) <= {mid_frac:g}); t_last={ctx.tvec_sec[last]:.1f} s"))

    # Informational: the same quantity along the coast samples inside the window (not judged).
    n_samples = 50 * last
    if ctx.coast_pos is not None and n_samples > 0:
        coast_behind = -np.asarray(ctx.coast_pos)[:n_samples + 1, 1]
        worst = float(np.min(coast_behind))
        checks.append(make_check(
            "behind_on_coast_min_until_midpoint", worst >= behind_m - tol, value=worst, limit=behind_m,
            tol=tol, units="m", informational=True,
            detail="minimum behind-distance over the coast samples up to the midpoint (reported only)"))

    checks.append(make_check(
        "midpoint_window", True, informational=True, worst_index=last, units="",
        detail=f"window nodes 0..{last} of {ctx.n_time - 1}; time fraction at node {last} = {last / (ctx.n_time - 1):.4f}"))
    return checks

```

## Run 4

Request:

> Specification: the chaser spacecraft shall dock with the target via a radial approach from directly below, contained within an 8 degree cone half-angle for the last 25% of the trajectory. The approach shall begin at least 25 m below the target and close in gradually, with the chaser reaching the target only at the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 5

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 6

Request:

> Keep the radial and cross-track offsets within 0.75 m of the along-track axis whenever the chaser is within 20 m of the target, and bring the chaser in to dock with the target from behind.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Could you please plan a trajectory in which the chaser passes the target while staying outside an ellipsoidal keep-out zone centered on the target, with semi-axes of 50 m, 6 m, and 6 m and the long axis tilted 25 degrees from the along-track direction toward the radial direction?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Could you please plan a docking in which the chaser never backs away after it comes inside 55 m of the target, so that the range decreases from each node to the next?

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Trajectory planner, we have two debris fragments sitting roughly 15 m ahead of and behind the target along-track, so route the pass to hold at least 10 m from each of them and bring the vehicle to rest 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Flight, we need the plan to hold a minimum of 38 minutes between burns so the thruster can cool, and to end up 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> During a station-keeping and capture exercise, have the chaser stay within 25 m of the target for the second half of the trajectory, dock with it at the end, and keep relative speed below 6 mm/s over the last third.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Because plume impingement and sensor glare are concerns near the target, the chaser must remain outside a 40 m keep-out sphere around it until the last 15% of the trajectory, after which it should dock inside a 12 degree cone behind the target (around the negative along-track direction), with that approach starting at least 35 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 16

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation
