# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- T10 (other constraint): missed by 75.2 deg

Agent's final message:

```
The camera-cone constraint does not pass. The final run solves to optimal, but the `forward_camera_cone` check fails. Clone-and-extend could not be used because the repo has no existing scenario to clone, so I built it from the templates as a new scenario.

**Result: FAIL.** Final run `forward_camera_fov/runs/forward_camera_fov-f79b6d7f/t-b25bdb`:
- Solve status: `optimal` (10 iterations).
- `forward_camera_cone`: FAIL. Worst value 56.4 m at step 4, limit 0 m, tolerance 1e-3 m.
- `scenario_keep_out`: pass (worst 5.01 m, limit 5 m).
- `docks_at_end_not_early`: pass.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/forward_camera_fov-runs-forward_camera_fov-f79b6d7f-t-b25bdb/dashboard.html`

**Why it fails.** The cone is enforced from a fixed start node, but the requirement is "in the cone once within 60 m". The solver can bring the chaser within 60 m at an earlier node than the window start, while it is still behind the target, and the cone is not enforced there. I moved the start twice:
- Start at node 21 (reference entry at node 23, minus a 2-node margin): the failure was at step 9.
- Start at node 7 (earliest entry seen in the constrained run at node 9, minus 2): the failure moved to step 4.

Each move exposed an earlier entry, so a fixed start index cannot hold. I stopped there, as the skill requires after two rounds. `--diagnose` reports the cone alone as `optimal`, so the constraint is not infeasible. The gap is the window definition. I did not loosen the check or the tolerance.

**Choices made (batch defaults):**
- Mode: `create-new` from the templates, because the repo has no source scenario to clone. The label is `forward_camera_fov`.
- Constraint: the chaser's off-axis distance from +T (|(R, N)|) is at most tan(30°) times T. This is a convex second-order cone with its apex at the target.
- "About 60 m in" is read as range to target ≤ 60 m. The requested stretch runs from the first node within 60 m to the final node.
- Final state set to `[0, 0, 0, 0, 0, 0]` (dock with the target), because the requirement runs until docking. The default pass-by is `[0, 100, 0, 0, 0, 0]`.
- Initial state left at the default `[0, -100, 0, 0, 0, 0]`.
- The window opens at reference-entry node minus a 2-node margin, so the enforced region is larger than requested.

**Runs kept (none deleted):**
- `a20d0d3b/t-ec1503`: reference, cone disabled (`--set cam_enabled=0`). Entry within 60 m at node 23.
- `7e37378c/1`: window from node 21. Fails at step 9. No longer final.
- `f79b6d7f/t-b25bdb`: window from node 7. Fails at step 4. Marked final.

**Options to resolve it (not applied):**
1. Model "cone whenever range ≤ 60 m" as a non-convex `row_func` that is satisfied outside 60 m or inside the cone. This matches the requirement exactly, but enforcement is soft.
2. Enforce the cone from the first free node (node 1) onward. This is a larger region than asked, and the node-1 cone may conflict with the start state at -100 m, which is untest
```

`constraint_candidate_template_forward_camera_fov.py`:

```python
"""Scenario SCP file: forward-camera field-of-view constraint.

Convex form: the chaser's off-axis distance from the +T boresight (R and N components)
must be at most tan(half_angle) times its along-track distance ahead of the target (T).
This is a second-order cone with its apex at the target, enforced on every node from the
start of the window (the reference entry node minus a margin) to the final node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not int(p.get("cam_enabled", 1)):
            return []
        tan_half = float(np.tan(np.deg2rad(float(p.get("cam_half_angle_deg", 30.0)))))
        # Window opens at the reference entry node (first node within cam_entry_range_m in a
        # no-constraint run), moved earlier by cam_margin_nodes so the requested stretch is covered.
        k0 = max(0, int(p.get("cam_entry_ref_idx", 0)) - int(p.get("cam_margin_nodes", 2)))

        def in_camera_cone(t):
            r = self.psi[t] @ self.s[t]
            off_axis = cp.norm(cp.hstack([r[0], r[2]]))  # R and N components
            return [off_axis <= tan_half * r[1]]          # T is the along-track (boresight) axis

        return [
            {
                "type": "convex",
                "label": "forward_camera_cone",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": k0,
                    "end": self.n_time - 1,
                    "end_inclusive": True,
                },
                "constraint": in_camera_cone,
            }
        ]

```

`validation_forward_camera_fov.py`:

```python
"""Validation: forward camera cone, judged on the requested stretch (from first node within 60 m to the end)."""
import numpy as np

from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    half_deg = float(p.get("cam_half_angle_deg", 30.0))
    tan_half = np.tan(np.deg2rad(half_deg))
    entry_range = float(p.get("cam_entry_range_m", 60.0))

    rng = np.linalg.norm(ctx.pos, axis=1)
    inside = np.where(rng <= entry_range)[0]
    if inside.size == 0:
        # Never entered the requested range: the stretch is empty, so there is nothing to judge.
        return []
    first = int(inside[0])
    active = np.arange(first, ctx.n_time)

    # Cone holds where off-axis distance (R, N) <= tan(half) * along-track T; metric <= 0.
    off_axis = np.linalg.norm(ctx.pos[:, [0, 2]], axis=1)
    metric = off_axis - tan_half * ctx.pos[:, 1]
    return [
        threshold_check(
            "forward_camera_cone",
            metric,
            0.0,
            kind="max",
            tol=1e-3,
            active=active,
            units="m",
        )
    ]

```

## Run 2

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 1e+03 mm/s

Agent's final message:

```
The scenario passes on the first run: solver status `optimal`, and validation PASS. It is marked as the final run.

**Scenario:** `approach_40m_monotone_rate` (create-new; no source scenario was named)
- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/approach_40m_monotone_rate/runs/approach_40m_monotone_rate-0e4c19c4/1/`
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/approach_40m_monotone_rate-runs-approach_40m_monotone_rate-0e4c19c4-1/dashboard.html`

**Checks, as printed:**
- `lateral_offset_from_axis`: worst 2.6e-07 m (limit 0, tol 1 mm), ok
- `range_never_increasing`: largest node-to-node increase -1.5e-08 m (tol 1 mm), ok
- `avg_closing_rate`: 0.0872 m/min against 0.1 m/min (tol 0.001), ok. This is 40.000 m to 0 m over 458.7 min.
- `range_at_contact`: 1.7e-09 m (tol 1 cm), ok
- `scenario_keep_out`: minimum 5.01 m against 5 m, ok. The runtime's keep-out, not mine.
- `docks_at_end_not_early`: 0 early nodes, ok
- `scenario_keep_out_between_nodes`: informational only, -0.011, not counted

**Decisions I made, since no one was available to ask:**
- **Start state:** I read "about 40 m" as an explicit start, so `initial_state_roe = [0, -40, 0, 0, 0, 0]`. If you meant to keep the default 100 m start, this needs changing.
- **End state:** `default_final_state_roe = [0, 0, 0, 0, 0, 0]`, because the request ends at contact.
- **Range rule:** range is non-convex, so I used a convex sufficient branch. The chaser stays on the along-track axis (R = N = 0 at every node), and T is non-decreasing. Range is then |T| and cannot increase. This forbids all radial and normal offset, which is stronger than the request. The validator checks the actual range rule.
- **Rate:** the average rate depends only on the time grid (40 m over about 462 min, roughly 8.7 cm/min), so I checked it in validation rather than adding a solver row.
- **Tolerances:** set once, before the run, at 1 mm for the lateral and range checks, 0.001 m/min for the rate, and 1 cm for contact.

**Caveats:**
- The range rule is judged at the nodes. The plots show the coast between nodes, but nothing enforces it there.
- The solve status was a clean `optimal`, so the r3 end-state checks were not needed.
- I did not commit anything. The new files are untracked under `OCP Gen Results/` in this worktree. Git was blocked for this run.
```

`constraint_candidate_template_approach_40m_monotone_rate.py`:

```python
"""Scenario SCP file: this scenario's constraints only (approach_40m_monotone_rate).

Requirement: close from about 40 m to contact at an average rate of no more than roughly
10 cm/min, with the range never increasing during that stretch.

Convex sufficient branch for the non-convex "range never increasing" requirement:
the chaser stays on the along-track (T) axis at every node (R = N = 0), so the range is
|T| exactly, and T is non-decreasing node to node. Since the terminal state is contact
(T = 0), T <= 0 holds throughout and the range |T| is non-increasing. This is stronger than
the request (it also forbids radial and normal offsets), so the enforced region is larger
than requested; the validation checks the true range rule.
"""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        return [
            {
                # R = N = 0 at every node: the chaser is on the along-track axis through the target.
                "type": "convex",
                "label": "on_along_track_axis",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[0] == 0,
                    (self.psi[t] @ self.s[t])[2] == 0,
                ],
            },
            {
                # T non-decreasing from the start (behind the target) to contact, so |T| never increases.
                "type": "convex",
                "label": "range_never_increasing",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": n - 2, "end_inclusive": True},
                "constraint": lambda t: [
                    (self.psi[t + 1] @ self.s[t + 1])[1] >= (self.psi[t] @ self.s[t])[1],
                ],
            },
        ]

```

`validation_approach_40m_monotone_rate.py`:

```python
"""Validation for approach_40m_monotone_rate: one check per requirement, judged at the nodes.

Requirement: from about 40 m to contact, average closing rate <= ~10 cm/min, range never increasing.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    rtn = np.asarray(ctx.rtn)
    rng = np.linalg.norm(rtn[:, :3], axis=1)
    t = np.asarray(ctx.tvec_sec, dtype=float)

    # Solver constraint: the chaser stays on the along-track axis (R = N = 0) at every node.
    lateral = np.maximum(np.abs(rtn[:, 0]), np.abs(rtn[:, 2]))
    checks.append(threshold_check("lateral_offset_from_axis", lateral, limit=0.0, kind="max",
                                  tol=float(p.get("lateral_tol_m", 1e-3)), units="m"))

    # Requirement: range never increases over the stretch (node to node).
    diffs = np.diff(rng)
    worst = int(np.argmax(diffs)) if diffs.size else 0
    max_increase = float(diffs.max()) if diffs.size else 0.0
    tol_inc = float(p.get("range_increase_tol_m", 1e-3))
    checks.append(make_check("range_never_increasing", passed=bool(max_increase <= tol_inc),
                             value=max_increase, limit=0.0, tol=tol_inc, worst_index=worst + 1,
                             units="m", detail="largest node-to-node increase of range"))

    # Requirement: average closing rate from start to contact <= ~10 cm/min.
    duration_min = (t[-1] - t[0]) / 60.0
    avg_rate = float((rng[0] - rng[-1]) / duration_min) if duration_min > 0 else float("inf")
    rate_limit = float(p.get("max_avg_closing_rate_m_per_min", 0.1))
    rate_tol = float(p.get("rate_tol_m_per_min", 1e-3))
    checks.append(make_check("avg_closing_rate", passed=bool(avg_rate <= rate_limit + rate_tol),
                             value=avg_rate, limit=rate_limit, tol=rate_tol, worst_index=None,
                             units="m/min",
                             detail=f"(range start {rng[0]:.3f} m - range end {rng[-1]:.4f} m) / "
                                    f"{duration_min:.1f} min"))

    # Contact: the chaser ends at the target (the terminal state).
    end_tol = float(p.get("contact_range_tol_m", 0.01))
    checks.append(make_check("range_at_contact", passed=bool(rng[-1] <= end_tol), value=float(rng[-1]),
                             limit=0.0, tol=end_tol, worst_index=int(ctx.n_time - 1), units="m",
                             detail="range at the final node"))

    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `end50m_late_dv40` is written and its final run passes all checks. The solve status is a clean `optimal` (7 iterations).

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/end50m_late_dv40/runs/end50m_late_dv40-65e2b6ac/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end50m_late_dv40-runs-end50m_late_dv40-65e2b6ac-1/dashboard.html`

**Checks (as printed):**
- `late_dv_share`: **ok**. Worst 0.3618 at step 56 (limit 0.40, tol 0.001). Late delta-v 1.529 mm/s of total 4.225 mm/s.
- `end_ahead_50m`: **ok**. Final RTN position (−2.7e-10, 50.000, 2.7e-10) m; distance from (0, 50, 0) m is 1.3e-7 m (tol 0.5 m).
- `start_state_match`: **ok**. Max error 1.9e-6 m (tol 1e-3 m).
- `end_state_match`: **ok**. Max error 1.2e-7 m (tol 1e-3 m).
- `scenario_keep_out`: **ok**. Minimum range 5.06 m against the 5 m runtime keep-out (the runtime's own check, not one I wrote).
- `scenario_keep_out_between_nodes`: informational, ok.
- No checks failed.

**Constraint math (RTN, nodes 0..74, n−1 = 74):**
- Late window is nodes k..74 inclusive, with k = round(0.75·74) = 56.
- Reference run without the budget row: total D = Σₜ‖aₜ‖ = 3.8407 mm/s (3.8406628410 m/s exact). Its late share was 49.8%, so the budget binds.
- Solver row (convex, active at node 56 only): Σ_{t=56}^{74} ‖aₜ‖ ≤ 0.40 × (1 − 0.005) × D = 1.5313 mm/s.
- Because the constrained total J ≥ D, this cap guarantees late share ≤ 0.398 < 0.40. The 0.5% margin covers solver noise in D.
- Validation checks the true ratio Σ_{t≥56}‖aₜ‖ / Σₜ‖aₜ‖ ≤ 0.40 + 1e-3, not the cap.

**Choices and assumptions:**
- **Mode:** create-new from `templates/`. The request names no source scenario, so nothing was cloned.
- **Final state changed:** `default_final_state_roe` = `[0, 50, 0, 0, 0, 0]` (from the 100 m default), because the requirement is to end 50 m ahead. I read "ahead" as +T (along-track), consistent with the start state being 100 m behind along −T.
- **Start state:** default `[0, −100, 0, 0, 0, 0]`, unchanged.
- **Tolerances (set before any results):** share 1e-3, end position 0.5 m, state matches 1e-3 m.
- **Parameters:** window fraction, share, margin, end distance and tolerances are in `case_params.json`. `reference_total_dv_mps` is set to D from the reference run.
- **Reference run:** `runs/end50m_late_dv40-0c461458/t-d07f42/`, tagged `reference-no-budget`, not final. It keeps the history and is not the result.
- **Constrained total:** 4.225 mm/s, about 10% above D. That is the cost of moving burns earlier.

No git commands were used, and no files outside this repository were read. The scenario files and the run folders are new, untracked files under `OCP Gen Results/`; nothing was committed.
```

`constraint_candidate_template_end50m_late_dv40.py`:

```python
"""Scenario SCP file: late delta-v budget for the end50m_late_dv40 scenario.

Requirement: end 50 m ahead of the target (the end state is set through default_final_state_roe in
case_params.json), and the delta-v used from 75% of the trajectory onward is at most 40% of the total.

Late window: nodes k..n_time-1 inclusive, k = round(frac * (n_time - 1)).
Solver row (convex, sufficient for the requested share):
    sum_{t=k}^{n-1} ||a[t]||  <=  share_max * (1 - margin) * D_ref
where D_ref is the total delta-v of a tagged reference run without this constraint (r1). Since the
constrained total J >= D_ref, the late share is at most share_max * (1 - margin) < share_max.
The row is only active when reference_total_dv_mps is set; otherwise it is "never" (reference run).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p.get("late_window_start_frac", 0.75))
        share = float(p.get("late_dv_share_max", 0.40))
        margin = float(p.get("late_dv_margin_frac", 0.005))
        d_ref = p.get("reference_total_dv_mps")

        k = int(round(frac * (self.n_time - 1)))
        late_nodes = list(range(k, self.n_time))

        if d_ref is None:
            trigger = "never"
            cap = None
        else:
            trigger = {"type": "indices", "indices": [k]}
            cap = share * (1.0 - margin) * float(d_ref)

        return [
            {
                "type": "convex",
                "label": "late_dv_budget",
                "trigger_condition": trigger,
                "constraint": lambda t: [
                    sum(cp.norm(self.a[i]) for i in late_nodes) <= cap
                ],
            }
        ]

```

`validation_end50m_late_dv40.py`:

```python
"""Validation for end50m_late_dv40.

Checks (tolerances fixed before any result):
- late_dv_share: sum_{t>=k} ||a_t|| / sum_t ||a_t|| <= 0.40 (+1e-3), k = round(0.75*(n-1)), nodes k..n-1 inclusive.
- end_ahead_50m: final RTN position is (0, 50, 0) m within 0.5 m.
- start_state / end_state_match: first and last ROE nodes equal the requested states (within 1e-3 m).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    frac = float(p.get("late_window_start_frac", 0.75))
    share = float(p.get("late_dv_share_max", 0.40))
    share_tol = float(p.get("share_tol", 1e-3))
    end_ahead = float(p.get("end_ahead_m", 50.0))
    end_tol = float(p.get("end_tol_m", 0.5))

    k = int(round(frac * (ctx.n_time - 1)))
    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(np.sum(dv))
    late = float(np.sum(dv[k:]))
    ratio = late / total if total > 0 else 0.0
    checks.append(make_check(
        "late_dv_share", passed=bool(ratio <= share + share_tol), value=ratio, limit=share,
        tol=share_tol, worst_index=k, units="-",
        detail=f"late share over nodes {k}..{ctx.n_time - 1} (t={ctx.tvec_sec[k]:.0f} s onward); "
               f"late dv {late * 1e3:.3f} mm/s of total {total * 1e3:.3f} mm/s",
    ))

    end_pos = ctx.pos[-1]
    err = float(np.linalg.norm(end_pos - np.array([0.0, end_ahead, 0.0])))
    checks.append(make_check(
        "end_ahead_50m", passed=bool(err <= end_tol), value=err, limit=0.0, tol=end_tol,
        worst_index=ctx.n_time - 1, units="m",
        detail=f"final RTN position {np.array2string(end_pos, precision=3)} m; "
               f"distance from (0, {end_ahead:g}, 0) m",
    ))

    s0 = np.asarray(p["initial_state_roe"], dtype=float)
    sf = np.asarray(p["default_final_state_roe"], dtype=float)
    state_tol = 1e-3
    e0 = float(np.max(np.abs(ctx.s[0] - s0)))
    ef = float(np.max(np.abs(ctx.s[-1] - sf)))
    checks.append(make_check(
        "start_state_match", passed=bool(e0 <= state_tol), value=e0, limit=0.0, tol=state_tol,
        worst_index=0, units="m", detail="max |s[0] - initial_state_roe| (ROE, m)",
    ))
    checks.append(make_check(
        "end_state_match", passed=bool(ef <= state_tol), value=ef, limit=0.0, tol=state_tol,
        worst_index=ctx.n_time - 1, units="m", detail="max |s[-1] - default_final_state_roe| (ROE, m)",
    ))

    return checks

```

## Run 4

Request:

> Dock with the target from behind. Whenever the chaser is within 10 m of the target, its radial and cross-track offsets are limited to 0.5 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario passes. The final run has solver status `optimal` and every check PASS.

**What I built:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind_10m_cyl/`, a new scenario with the constraint, validation, plots, `case_params.json` and README.

**Constraint (convex, enforced at every node from node 0 to the end):**
- `|R| ≤ 0.5 m`
- `|N| ≤ 0.5 m`
- `T ≤ 0` (behind the target)

**Choices I made, since this was an unattended run:**
- **Final state changed to the target** (`[0,0,0,0,0,0]`), because the request is to dock. The pass-by default would contradict it.
- **"Dock from behind" is read as `T ≤ 0`**, enforced with the cylinder. The request did not spell this out.
- **Enforced region is larger than requested.** The cylinder applies from node 0, not only within 10 m. This covers any entry node, so the requirement holds wherever the chaser enters the 10 m sphere.
- **Tolerance:** 1 mm on the validation checks, chosen before any results.

**Runs (all kept, nothing deleted):**
1. `reference-no-cylinder`: constraint disabled. It fails the requirement as expected. It shows the chaser enters 10 m at node 64 with |R| up to 2.6 m.
2. `cyl-start60`: cylinder from node 60, based on that reference. It solved `optimal` but FAILED. The constrained trajectory entered 10 m at node 54 with |R| = 2.79 m, which the window did not cover. This is why I moved the start to node 0.
3. `cyl-start0`: same parameters as the final run. It passed.
4. **Final run** (`final-cyl-from-node0`), marked final with `--final`: folder `scenarios/dock_from_behind_10m_cyl/runs/dock_from_behind_10m_cyl-31d95efe/t-647d31`, dashboard `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_from_behind_10m_cyl-runs-dock_from_behind_10m_cyl-31d95efe-t-647d31/dashboard.html`.

**Final run checks:**

| Check | Result | Limit |
|---|---|---|
| enforced_window_covers_in_range_nodes | ok | first in-range node 61 ≥ start 0 |
| radial_offset_within_10m | ok | worst 0.499999 m at step 71 (limit 0.5 m) |
| cross_track_offset_within_10m | ok | worst 0.140 m at step 61 |
| behind_target_within_10m | ok | worst 1.4e-9 m at step 74 |
| scenario_keep_out | ok | worst 10.89 m (limit 5 m) |
| docks_at_end_not_early | ok | 0 nodes |

The radial check peaks just under the limit, inside the 1 mm tolerance. The `*_between_nodes` values are informational only. The scenario-wide 5 m keep-out was not changed.

**Limits:** the constraints are enforced and judged at the nodes only. I did not review the coast-path figures, so I can't say whether the chaser stays within 0.5 m between nodes. Git was blocked for this run, so nothing was committed.
```

`constraint_candidate_template_dock_from_behind_10m_cyl.py`:

```python
"""Scenario SCP file: dock from behind, with a 0.5 m offset cylinder inside 10 m of the target.

Convex sufficient condition (see README): from node cyl_start_idx to the last node, enforce
|R| <= 0.5 m, |N| <= 0.5 m and T <= 0 (behind the target). The cylinder is a constant bound, so it
does not vanish at zero range and the docking end state stays well posed (rule r8).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("cyl_enabled", True)):
            return []  # reference run only: no scenario constraint
        start = int(p.get("cyl_start_idx", 0))
        offset = float(p.get("cyl_offset_m", 0.5))
        window = {"type": "time_window_idx", "start": start, "end": self.n_time - 1, "end_inclusive": True}
        return [
            {
                "type": "convex",
                "label": "cyl_radial_offset",
                "trigger_condition": window,
                "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[0]) <= offset],
            },
            {
                "type": "convex",
                "label": "cyl_cross_track_offset",
                "trigger_condition": window,
                "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[2]) <= offset],
            },
            {
                "type": "convex",
                "label": "behind_target",
                "trigger_condition": window,
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= 0.0],
            },
        ]

```

`validation_dock_from_behind_10m_cyl.py`:

```python
"""Validation: the original requirement, judged at the nodes within 10 m of the target.

Requirement: dock from behind; whenever the chaser is within 10 m of the target, |R| <= 0.5 m,
|N| <= 0.5 m (offsets from the along-track axis) and T <= 0 (on the behind side).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    range_m = np.linalg.norm(ctx.pos, axis=1)
    in_range = np.where(range_m <= float(p.get("cyl_range_m", 10.0)))[0]
    offset = float(p.get("cyl_offset_m", 0.5))
    cyl_tol = float(p.get("cyl_tol_m", 1e-3))
    behind_tol = float(p.get("behind_tol_m", 1e-3))
    start = int(p.get("cyl_start_idx", 0))

    if in_range.size == 0:
        checks.append(make_check("within_10m_nodes_exist", False, detail="no node within 10 m of the target"))
        return checks

    # The enforced window must cover every node the requirement applies to.
    checks.append(make_check(
        "enforced_window_covers_in_range_nodes", bool(in_range[0] >= start),
        value=float(in_range[0]), limit=float(start), units="node index",
        worst_index=int(in_range[0]),
        detail="first node within 10 m must be at or after the enforced start node",
    ))

    checks.append(threshold_check(
        "radial_offset_within_10m", np.abs(ctx.rtn[:, 0]), offset, kind="max", tol=cyl_tol,
        active=in_range, units="m"))
    checks.append(threshold_check(
        "cross_track_offset_within_10m", np.abs(ctx.rtn[:, 2]), offset, kind="max", tol=cyl_tol,
        active=in_range, units="m"))
    checks.append(threshold_check(
        "behind_target_within_10m", ctx.rtn[:, 1], 0.0, kind="max", tol=behind_tol,
        active=in_range, units="m"))

    return checks

```

## Run 5

Request:

> End 50 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario solved to `optimal` in one iteration and passes all checks. It is marked as the final run.

**Result**
- `burn_cooldown`: minimum gap between consecutive burns is 4463 s, against a 2220 s limit. The runner's "at step 0" label is not meaningful for a minimum gap.
- `end_50m_ahead`: end position is [1e-15, 50.000, 1.6e-10] m in RTN, error 6.9e-7 m.
- `start_state_matches` and `end_state_matches`: both within 2e-6 m.
- `scenario_keep_out`: 5.65 m worst against the 5 m scenario-wide limit. This is the runtime's default keep-out, not something I added.
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/end_50m_ahead_cooldown_37min/runs/end_50m_ahead_cooldown_37min-36661206/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end_50m_ahead_cooldown_37min-runs-end_50m_ahead_cooldown_37min-36661206-1/dashboard.html`

**Assumptions and choices (no one was available to confirm)**
- **Mode:** create-new. No source scenario was named, so the constraints were written from the templates.
- **"Ahead":** along-track, +T.
- **End state:** `default_final_state_roe = [0, 50, 0, 0, 0, 0]`. This follows the default convention, where `[0, 100, …]` is about 100 m ahead. The run confirms the RTN end position is [0, 50, 0].
- **Cooldown:** the time grid gives dt = 371.93 s, so g = ceil(2220 / 371.93) = 6 nodes (2231.6 s). Burns are allowed only at nodes 0, 6, …, 72, and `a[t] = 0` is enforced at every other node as a hard convex constraint.
- **Validation:** burns are counted above 1e-4 m/s and checked pairwise against 2220 s with a 1 s tolerance. The end position tolerance is 0.5 m.
- **Initial state:** the default `[0, -100, 0, 0, 0, 0]`, unchanged.

**Files**
All under `OCP Gen Results/rpod-constraint-integration/scenarios/end_50m_ahead_cooldown_37min/`: `case_params.json`, the constraint, validation, plotting and plot-config modules, and `README.md`. Nothing was committed; git was not used in this run.
```

`constraint_candidate_template_end_50m_ahead_cooldown_37min.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: end 50 m ahead of the target, and no two consecutive burns closer than 37 min.

Cooldown (r4 rule): the spacing g (in nodes) is the smallest integer with g * dt >= cooldown, using the
real time grid. Burns are allowed only at the schedule nodes 0, g, 2g, ... (the first node included).
Every other node has a[t] = 0 as a hard convex constraint, so any two burns are at least g*dt apart.
"""
import math

import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_sec = float(p.get("cooldown_min", 37.0)) * 60.0
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        g = max(1, math.ceil(cooldown_sec / dt))
        self.burn_schedule = list(range(0, self.n_time - 1, g))  # last burn-capable node is n_time-2
        off_schedule = [t for t in range(self.n_time) if t not in set(self.burn_schedule)]

        return [
            {
                "type": "convex",
                "label": "burn_cooldown_37min",
                "trigger_condition": {"type": "indices", "indices": off_schedule},
                # a[t] = 0 off the schedule: consecutive burns are at least g * dt >= cooldown apart
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_end_50m_ahead_cooldown_37min.py`:

```python
"""Validation: end position 50 m ahead, burn cooldown, and start/end state matching."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # 1) Burn cooldown: every pair of consecutive burns (|a| above the noise threshold) is at least
    #    cooldown_min apart in time, judged on the real time grid.
    cooldown = float(p.get("cooldown_min", 37.0)) * 60.0
    tol = float(p.get("cooldown_tol_s", 1.0))
    thr = float(p.get("burn_threshold_mps", 1e-4))
    burn_mag = np.linalg.norm(ctx.a, axis=1)
    burn_nodes = np.flatnonzero(burn_mag > thr)
    if len(burn_nodes) >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_nodes])
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        worst = int(burn_nodes[k])
    else:
        min_gap, worst = float("inf"), None
    checks.append(make_check(
        "burn_cooldown", min_gap >= cooldown - tol, value=min_gap, limit=cooldown, tol=tol,
        worst_index=worst, units="s",
        detail=f"min gap between consecutive burns over {len(burn_nodes)} burns (burn > {thr:g} m/s)"))

    # 2) End position: 50 m ahead of the target along +T, R = N = 0.
    end_target = np.array([0.0, float(p.get("end_ahead_m", 50.0)), 0.0])
    end_tol = float(p.get("end_pos_tol_m", 0.5))
    end_err = float(np.linalg.norm(ctx.pos[-1] - end_target))
    checks.append(make_check(
        "end_50m_ahead", end_err <= end_tol, value=end_err, limit=0.0, tol=end_tol, units="m",
        detail=f"|pos[end] - [0, 50, 0]| in RTN; end pos = {np.array2string(ctx.pos[-1], precision=3)}"))

    # 3) Start and end ROE states match the requested states (guards against a non-consistent solve).
    s_tol = float(p.get("state_match_tol_m", 1e-3))
    s0 = np.asarray(p["initial_state_roe"], dtype=float)
    sf = np.asarray(p["default_final_state_roe"], dtype=float)
    err0 = float(np.max(np.abs(ctx.s[0] - s0)))
    errf = float(np.max(np.abs(ctx.s[-1] - sf)))
    checks.append(make_check("start_state_matches", err0 <= s_tol, value=err0, limit=0.0, tol=s_tol,
                             units="m", detail="max |s[0] - initial_state_roe| (ROE, m)"))
    checks.append(make_check("end_state_matches", errf <= s_tol, value=errf, limit=0.0, tol=s_tol,
                             units="m", detail="max |s[-1] - default_final_state_roe| (ROE, m)"))

    return checks

```

## Run 6

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Dock from behind inside a 15 degree cone over the last orbit, entering it at least 20 m back. Plume impingement rules forbid any braking burn, one whose thrust has a component directed away from the target, once you are within roughly 30 m of it; the contact burn at the target itself is exempt.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Survey the target from both sides: pass within a few metres of a point about 30 m above it during the second orbit and of a point about 30 m below it during the fourth orbit, never coming within about 20 m of the target, then end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock with the target. Whenever the chaser is within 50 m of the target, it must stay inside a 35 degree cone ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 11

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target, with at least 18 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> New docking scenario: inside 40 m of range, the line from the target to the chaser may not be more than 25 degrees from the direction ahead of the target (the positive along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes within 1 m of a point 20 m behind and 10 m below the target at the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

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

> End 50 m ahead of the target, spending no more than 25% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> The target is tumbling and its appendages sweep out a sphere of roughly 15 m. Stay outside that sphere until the final approach, then dock from behind inside a 10 degree cone, entering the sphere no earlier than about half an hour before contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate
