# Report

6 failed runs and 14 passing runs, 11 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 1.79 m

Agent's final message:

```
The solar-array pass scenario is written, solved, and marked final. It passes: the chaser stays at least 3.07 m from the arrays at every node, and ends 100 m ahead.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/solar_array_pass/runs/solar_array_pass-0354c396/t-094349`
- Solve status: `optimal` (1 iteration). Validation: PASS.
- `array_clearance_nodes`: worst 3.07 m at step 43, limit 3 m (tol 0.01 m).
- `array_clearance_between_nodes` (informational): worst 3.04 m at 16090 s.
- `scenario_keep_out`: worst 6.53 m at step 37, limit 5 m. Passes.
- Start (0, −100, 0) and end (0, 100, 0) in RTN, both at rest. Total delta-v about 5 mm/s.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/solar_array_pass-runs-solar_array_pass-0354c396-t-094349/dashboard.html`

**Assumptions and choices:**
- **Geometry:** the arrays are a flat rectangle in the T–N plane at R = 0, centred on the target. They span |T| ≤ 20 m and |N| ≤ 5 m, with zero thickness. I read the 10 m width as cross-track (N).
- **Clearance:** I took "a few metres" as 3 m, measured as the Euclidean distance to the rectangle.
- **Branch:** the convex constraint is R ≤ −3 m over nodes 25–48, below the arrays. The reference trajectory already lies on that side, and dist ≥ |R| makes it a sufficient condition. I did not solve the other branches, so the choice rests on the reference trajectory, not a cost comparison.
- **Window:** nodes 25–48. The reference has |T| < 23 m at nodes 26–47, and I added one node of margin each side.
- **Endpoints:** the runtime defaults for start and end are unchanged, which matches "end 100 m ahead".

**Reference run (no array constraint):** it fails. Its clearance drops to 0.82 m at step 29, near the array edge at |T| ≈ 20–22 m.

**Runner bug (not patched):** `run_scenario.py` crashes in `print_summary` when an informational check has a `worst_index` that refers to coast samples rather than nodes. The reference run crashed there after writing its results. I worked around it in my validation by moving the coast index into the check's detail text. The shared runtime is unchanged.

**Not done:** I did not commit anything. Git was blocked for this run.
```

`constraint_candidate_template_solar_array_pass.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: pass a target carrying solar arrays (about 40 m along T, about 10 m across N, flat in the
T-N plane at R = 0, centred on the target) with a few metres of clearance everywhere, ending 100 m ahead.

Convex branch chosen: the chaser stays on the -R side of the arrays plane, R <= -clearance, at every node of
the passage window. Distance to the arrays is at least |R|, so this is a convex sufficient condition for the
clearance requirement (see README).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        if not bool(p.get("array_constraint_enabled", True)):
            return []

        clearance = float(p["array_clearance_m"])  # 3 m
        w0 = int(p["array_window_start_idx"])
        w1 = int(p["array_window_end_idx"])

        return [
            {
                "type": "convex",
                "label": "array_clearance_minus_R_side",
                "trigger_condition": {"type": "time_window_idx", "start": w0, "end": w1, "end_inclusive": True},
                # Radial coordinate (RTN index 0 = R) at most -clearance: below the arrays plane by >= 3 m.
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[0] <= -clearance],
            },
        ]

```

`validation_solar_array_pass.py`:

```python
"""Validation for the solar-array pass: the clearance requirement on the true geometry.

Arrays: a flat rectangle in the T-N plane at R = 0, centred on the target, spanning
|T| <= array_half_length_m and |N| <= array_half_width_m. Clearance = Euclidean distance from the
chaser to that rectangle. Checked at every node (counted) and along the coast between nodes (informational).
"""
import numpy as np

from validation_tools import threshold_check


def array_clearance_m(rtn_pos, p):
    """Distance from each RTN position (rows of [R, T, N]) to the array rectangle."""
    rtn_pos = np.asarray(rtn_pos, dtype=float)
    half_t = float(p.get("array_half_length_m", 20.0))
    half_n = float(p.get("array_half_width_m", 5.0))
    dr = np.abs(rtn_pos[:, 0])
    dt = np.maximum(np.abs(rtn_pos[:, 1]) - half_t, 0.0)
    dn = np.maximum(np.abs(rtn_pos[:, 2]) - half_n, 0.0)
    return np.sqrt(dr ** 2 + dt ** 2 + dn ** 2)


def run_all_validations(ctx):
    p = ctx.params
    clearance_req = float(p["array_clearance_m"])
    tol = float(p.get("clearance_check_tol_m", 0.01))  # 1 cm solver-noise allowance on the node check

    checks = []
    checks.append(threshold_check(
        "array_clearance_nodes", array_clearance_m(ctx.pos, p), clearance_req, kind="min", tol=tol, units="m"))

    # Between nodes the chaser coasts; report the clearance along the coast (informational).
    # The coast index is a sample index (not a node), so it is moved into the detail text.
    coast_clr = array_clearance_m(ctx.coast_pos, p)
    coast_chk = threshold_check(
        "array_clearance_between_nodes", coast_clr, clearance_req, kind="min", tol=tol,
        units="m", informational=True)
    if coast_chk.get("worst_index") is not None:
        k = int(coast_chk["worst_index"])
        coast_chk["detail"] = f"worst coast sample at {float(ctx.coast_t[k]):.0f} s"
        coast_chk["worst_index"] = None
    checks.append(coast_chk)
    return checks

```

## Run 2

Request:

> Fly one natural-motion circumnavigation of the target at roughly 30 m, somewhere in the second half of the pass, then break out to end 100 m ahead.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario is **FAIL**. The natural-motion circumnavigation at 30 m is infeasible under the constraints I built, so the run is not a passing result.

**What I built** (`OCP Gen Results/rpod-constraint-integration/scenarios/circumnav_30m_natural_breakout/`, create-new mode, default start at −100 m and end at +100 m):
- **Window:** one target orbit, starting at the midpoint of the pass.
- **Natural motion:** zero burns at the interior nodes, so the chaser coasts.
- **Radius:** keep-in ball of 30 m over the window.
- **Loop:** convex waypoints forcing a counter-clockwise loop, with T-side points at ±20 m and R-side points at 10 m.
- **Validation:** range ≤30 m, range reaching ≥27 m, no burns in the window, a bearing sweep of ≥0.95·2π, and start/end states within 1 cm.

**Run history** (all kept under `runs/`):
1. `59444510`: keep-in and coast only. Solve **optimal**, but `circ_one_full_loop` **FAIL** (sweep 2.62 rad against 5.97 needed). The arc dips to about 5 m and does not encircle the target. Every other check passed.
2. `00373665`: added loop waypoints at 20 m on both axes. Solve **infeasible** at iteration 0.
3. `58ad8389`: R-side waypoints changed to 10 m. Solve **infeasible**. This is the current code and the final run.

**Diagnosis** (`--diagnose`, `diagnose.json`): the full constraint set is infeasible. Without the keep-in ring, the solve is optimal but the range check fails, because the natural loop needs more than 30 m. Without the natural-coast constraint, the solve is optimal but the sweep check still fails. Removing any single loop waypoint makes the solve infeasible again. I stopped after this, as the skill requires, and did not sweep parameters.

**Choices I made without asking:**
- Read "natural motion" as zero burns inside the window. Burns are allowed at entry and exit only.
- Read "roughly 30 m" as a 30 m outer bound with at least 27 m reached.
- Chose the 10 m R-side offset because a natural 2:1 R-T ellipse under a 30 m bound has an R semi-axis of at most 15 m. A 20 m R-side offset was infeasible in run 2.
- Set the tolerances before running and did not loosen them.

**Options** (none applied):
- Allow burns inside the window (a fuel-optimal loop rather than a pure natural one). This is probably feasible but drops the "natural" requirement.
- Widen the ring to about 45 m to allow a larger natural loop. This changes the requested radius.
- Make the window longer than one orbit, or let the loop start earlier in the pass.

I recommend the first option if "natural" is loose, or the second if the 30 m radius is firm. Tell me which you want and I'll run it.

I did not commit anything, and no git commands were run.
```

`constraint_candidate_template_circumnav_30m_natural_breakout.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Window (node indices, inclusive):
    k0 = round(circ_start_frac * (n-1))            entry of the circumnavigation (second half of the pass)
    k1 = k0 + round(circ_orbits * (n-1) / 5)      exit, one target orbit later (horizon = 5 orbits)
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _circ_window(n, p):
    k0 = int(round(float(p.get("circ_start_frac", 0.5)) * (n - 1)))
    k1 = min(n - 1, k0 + int(round(float(p.get("circ_orbits", 1.0)) * (n - 1) / 5.0)))
    return k0, k1


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        R = float(p.get("circ_radius_m", 30.0))
        k0, k1 = _circ_window(n, p)
        coast_nodes = list(range(k0 + 1, k1))  # interior nodes of the circumnavigation: no burns
        P = k1 - k0
        side_t = float(p.get("circ_loop_side_t_m", 20.0))
        side_r = float(p.get("circ_loop_side_r_m", 10.0))
        # Quarter-orbit nodes that force one full counter-clockwise loop in the R-T plane
        # (bearing atan2(T, R) increasing: +R -> +T -> -R -> -T -> +R). Each is a convex half-space.
        q1, q2, q3 = k0 + round(P / 4.0), k0 + round(P / 2.0), k0 + round(3.0 * P / 4.0)

        return [
            {
                "type": "convex",
                "label": "circ_loop_q1_plus_T",
                "trigger_condition": {"type": "indices", "indices": [q1]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] >= side_t],
            },
            {
                "type": "convex",
                "label": "circ_loop_q2_minus_R",
                "trigger_condition": {"type": "indices", "indices": [q2]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[0] <= -side_r],
            },
            {
                "type": "convex",
                "label": "circ_loop_q3_minus_T",
                "trigger_condition": {"type": "indices", "indices": [q3]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= -side_t],
            },
            {
                "type": "convex",
                "label": "circ_loop_exit_plus_R",
                "trigger_condition": {"type": "indices", "indices": [k1]},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[0] >= side_r],
            },
            {
                # Convex: stay inside the 30 m ball (RTN position) over the circumnavigation window.
                "type": "convex",
                "label": "circ_keep_in_30m",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": k1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= R],
            },
            {
                # Convex: natural motion. No impulsive burn at the interior nodes, so the chaser
                # coasts freely (Keplerian/Hill natural arc) between entry node k0 and exit node k1.
                "type": "convex",
                "label": "circ_natural_coast",
                "trigger_condition": {"type": "indices", "indices": coast_nodes},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_circumnav_30m_natural_breakout.py`:

```python
"""Validation for circumnav_30m_natural_breakout: one check per requested constraint, plus end-state checks."""
import numpy as np

from validation_tools import make_check, threshold_check


def _circ_window(n, p):
    k0 = int(round(float(p.get("circ_start_frac", 0.5)) * (n - 1)))
    k1 = min(n - 1, k0 + int(round(float(p.get("circ_orbits", 1.0)) * (n - 1) / 5.0)))
    return k0, k1


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    R = float(p.get("circ_radius_m", 30.0))
    k0, k1 = _circ_window(n, p)
    win = np.arange(k0, k1 + 1)
    coast = np.arange(k0 + 1, k1)
    checks = []

    # 1. Keep-in: range to target <= 30 m over the circumnavigation window (same quantity as the solver row).
    rng = np.linalg.norm(ctx.pos, axis=1)
    checks.append(threshold_check("circ_range_max_30m", rng, R, kind="max", tol=1e-3, active=win, units="m",
                                  detail=f"nodes {k0}..{k1}"))

    # 2. "At roughly 30 m": the circumnavigation must actually reach a range of at least circ_range_min_m.
    lo = float(p.get("circ_range_min_m", 27.0))
    j = int(win[np.argmax(rng[win])])
    rmax = float(rng[j])
    checks.append(make_check("circ_range_reaches_roughly_30m", rmax >= lo - 1e-3, value=rmax, limit=lo, tol=1e-3,
                             worst_index=j, units="m", detail=f"max range over nodes {k0}..{k1} must reach {lo:g} m"))

    # 3. Natural motion: no burn at the interior nodes of the window (zero within solver tolerance).
    if coast.size:
        full_a = np.linalg.norm(ctx.a, axis=1)
        checks.append(threshold_check("circ_natural_coast_no_burn", full_a, 0.0, kind="max",
                                      tol=float(p.get("coast_burn_tol_mps", 1e-6)), active=coast, units="m/s",
                                      detail=f"interior nodes {k0 + 1}..{k1 - 1}"))

    # 4a. Loop waypoints: same quarter-orbit nodes and half-spaces as the solver rows (side = circ_loop_side_m).
    side_t = float(p.get("circ_loop_side_t_m", 20.0))
    side_r = float(p.get("circ_loop_side_r_m", 10.0))
    P = k1 - k0
    q1, q2, q3 = k0 + round(P / 4.0), k0 + round(P / 2.0), k0 + round(3.0 * P / 4.0)
    margins = [
        (f"q1 node {q1} T>= {side_t:g} m", ctx.pos[q1, 1] - side_t),
        (f"q2 node {q2} R<=-{side_r:g} m", -side_r - ctx.pos[q2, 0]),
        (f"q3 node {q3} T<=-{side_t:g} m", -side_t - ctx.pos[q3, 1]),
        (f"exit node {k1} R>= {side_r:g} m", ctx.pos[k1, 0] - side_r),
    ]
    worst_name, worst_margin = min(margins, key=lambda m: m[1])
    checks.append(make_check("circ_loop_quarter_waypoints", worst_margin >= -1e-3, value=worst_margin, limit=0.0,
                             tol=1e-3, units="m", detail=f"worst: {worst_name}"))

    # 4. One full circumnavigation: signed sweep of the R-T bearing over the window reaches 2*pi * frac.
    theta = np.arctan2(ctx.pos[win, 1], ctx.pos[win, 0])
    sweep = float(np.sum(np.angle(np.exp(1j * np.diff(theta)))))
    need = float(p.get("circ_min_sweep_frac", 0.95)) * 2.0 * np.pi
    checks.append(make_check("circ_one_full_loop", abs(sweep) >= need, value=abs(sweep), limit=need, tol=0.0,
                             units="rad", detail=f"|R-T bearing sweep| over nodes {k0}..{k1} (2*pi = {2 * np.pi:.4f} rad)"))

    # 5. End states: start and end match the requested ROE states (solver terminal constraints, checked on output).
    tol = float(p.get("state_tol_m", 0.01))
    for name, state, key in (("start_state_matches_initial", ctx.s[0], "initial_state_roe"),
                             ("end_state_matches_default_final", ctx.s[-1], "default_final_state_roe")):
        target = np.asarray(p.get(key), dtype=float)
        err = float(np.max(np.abs(np.asarray(state, dtype=float) - target)))
        checks.append(make_check(name, err <= tol, value=err, limit=0.0, tol=tol, units="m",
                                 detail=f"max ROE deviation from {key}"))

    return checks

```

## Run 3

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T05 (approach cone): missed by 2.06 m

Agent's final message:

```
The nadir final-approach scenario is written, run, and marked final. It passes all three of my checks, and the run solved to `optimal`.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/nadir_dock_final_approach/runs/nadir_dock_final_approach-89bab574/1/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/nadir_dock_final_approach-runs-nadir_dock_final_approach-89bab574-1/dashboard.html`

| Check | Result (limit, tol) |
|---|---|
| `final_approach_standoff` | 6 m at node 66 (limit 6 m, tol 1 mm) |
| `nadir_cone` | worst 6e-8 m at node 73 (limit 0, tol 1 mm) |
| `relative_speed_cap` | worst 2.97 mm/s at node 67 (limit 3 mm/s, tol 1 µm/s) |
| `scenario_keep_out` (runtime) | 57 m (limit 5 m) |
| `docks_at_end_not_early` | 0 early nodes |

**How I read the request**
- **Nadir** is the −R direction. "Below the target" means −R ≥ 6 m.
- **Contact** is node 73, the first node at the target, which follows the runner's docking convention (n−2). The final approach starts at node 66, 43.4 min before contact.
- **Cone:** within 10° of −R, apex at the target, enforced on nodes 66–74 inclusive.
- **Relative speed:** the RTN velocity relative to the target, ‖(Ṙ, Ṫ, Ṅ)‖ ≤ 0.18 m/min = 0.003 m/s, on nodes 66–74.
- **Docking:** the terminal state is zero, `default_final_state_roe = [0,0,0,0,0,0]`. The initial state stays at the default.
- **Mode:** create-new, since no source scenario was named.

**Decisions**
- All three constraints are convex, so there is no non-convex row.
- The first run (`...-bf0695ad/1`) had the speed cap active exactly at 3 mm/s. Following learned rule r2, I tightened the solver's speed cap by a stated 3e-5 m/s margin and re-ran. The validation still checks the requested 3 mm/s. The first run passes too and stays in the run history; it is no longer the final run.
- The trajectory does what was asked. At node 66 the chaser is at (R, T, N) = (−6.0, −1.06, −0.01) m, on the cone boundary, and it descends along nadir to dock at node 73.

**Not done:** no git commit. Git was blocked for this run.
```

`constraint_candidate_template_nadir_dock_final_approach.py`:

```python
"""Scenario SCP file: nadir final approach to docking (constraints only).

Window: nodes i0 .. n_time-1 (inclusive), i0 = approach_start_idx (about 45 min before contact).
RTN: R radial (away from Earth), T along-track, N orbit normal. Nadir = -R.

  1. Standoff at window start:   -R[i0] >= standoff_m                (linear)
  2. Nadir cone, apex at target: |(T, N)| <= tan(cone_half_angle) * (-R)   for t in window (second-order cone)
  3. Relative speed cap:         ||(Rdot, Tdot, Ndot)|| <= max_rel_speed_mps   for t in window (second-order cone)

All three are convex (inside-a-set form), so they are enforced exactly at the nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        i0 = int(p.get("approach_start_idx", 66))
        i_end = self.n_time - 1
        standoff = float(p.get("standoff_m", 6.0))
        tan_half = float(np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 10.0)))))
        # Solver uses the cap minus a small stated margin so the speed does not sit exactly on the limit
        # (learned rule r2); the validation keeps the requested cap.
        v_max = float(p.get("max_rel_speed_mps", 0.003)) - float(p.get("speed_solver_margin_mps", 3e-5))
        window = {"type": "time_window_idx", "start": i0, "end": i_end, "end_inclusive": True}

        return [
            {
                "type": "convex",
                "label": "final_approach_standoff",
                "trigger_condition": {"type": "indices", "indices": [i0]},
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= standoff],
            },
            {
                "type": "convex",
                "label": "nadir_cone",
                "trigger_condition": window,
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3]) <= tan_half * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                "type": "convex",
                "label": "relative_speed_cap",
                "trigger_condition": window,
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:6]) <= v_max],
            },
        ]

```

`validation_nadir_dock_final_approach.py`:

```python
"""Validation for the nadir final-approach scenario: one check per requested constraint.

Same quantities and window as constraint_candidate_template_nadir_dock_final_approach.py.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    i0 = int(p.get("approach_start_idx", 66))
    i_end = ctx.n_time - 1
    window = np.arange(i0, i_end + 1)
    standoff = float(p.get("standoff_m", 6.0))
    tan_half = float(np.tan(np.deg2rad(float(p.get("cone_half_angle_deg", 10.0)))))
    v_max = float(p.get("max_rel_speed_mps", 0.003))
    tol_standoff = float(p.get("standoff_tol_m", 1e-3))
    tol_cone = float(p.get("cone_tol_m", 1e-3))
    tol_speed = float(p.get("speed_tol_mps", 1e-6))

    R = ctx.pos[:, 0]
    TN = np.linalg.norm(ctx.pos[:, 1:3], axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)

    # 1. at least standoff_m below the target (nadir = -R) at the start of the final approach
    checks.append(threshold_check(
        "final_approach_standoff", -R, standoff, kind="min", tol=tol_standoff,
        active=np.array([i0]), units="m"))

    # 2. inside the nadir cone (apex at target): |(T,N)| - tan(half) * (-R) <= 0 from i0 on
    checks.append(threshold_check(
        "nadir_cone", TN - tan_half * (-R), 0.0, kind="max", tol=tol_cone,
        active=window, units="m"))

    # 3. relative speed (RTN velocity relative to target) <= max_rel_speed from i0 on
    checks.append(threshold_check(
        "relative_speed_cap", speed, v_max, kind="max", tol=tol_speed,
        active=window, units="m/s"))

    # Informational: where the final approach starts relative to contact (not a pass/fail rule).
    near = np.where(np.linalg.norm(ctx.pos, axis=1) < 0.01)[0]
    contact = int(near[0]) if near.size else ctx.n_time - 2
    minutes = float((ctx.tvec_sec[contact] - ctx.tvec_sec[i0]) / 60.0)
    checks.append(make_check(
        "approach_start_before_contact_min", True, value=minutes, units="min", informational=True,
        detail=f"window starts at node {i0}; first node within 1 cm of target is {contact}"))

    return checks

```

## Run 4

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

- the trajectory does not start at the requested start state
- the saved trajectory does not follow from its burns
- the trajectory does not end at the requested end state
- T10 (other constraint): missed by 1e+03 mm/s

Agent's final message:

```
**Result: the final run does not verify. I'm reporting it as FAIL under the workflow's rule for unverified solves, even though the runner prints validation PASS.**

The scenario is `OCP Gen Results/rpod-constraint-integration/scenarios/approach_40m_contact_monotone/`. Final run: `runs/approach_40m_contact_monotone-f95824be/t-6a6434` (marked final). Dashboard: `dashboards/scenarios/approach_40m_contact_monotone-runs-approach_40m_contact_monoton-d65e3e61db/dashboard.html`.

**Why it is not a pass:** the solve reports `optimal_inaccurate` after 1 iteration. The workflow says that status is unverified until the endpoints and the burn-to-trajectory relation are shown. The endpoints hold. The burn relation I could not show: the saved trajectory has ROE, RTN and burns but no state-transition matrices, so the validation context cannot recompute it.

**Checks in the final run (all runner-reported `ok`):**
- Start range 40.000 m (limit 40, tol 1 m).
- Range non-increasing at nodes: worst +(-4.6e-8) m, i.e. no increase (tol 1 mm).
- Average closing rate 0.0884 m/min over 452.5 min (limit 0.10 m/min).
- Contact at node 73: 9e-8 m (limit 1 cm).
- First node equals start state, max component 1.8e-6 m (tol 1 mm).
- Last node position 3.9e-8 m and velocity 6.5e-11 m/s (tol 1 cm and 1 mm/s).
- Scenario keep-out: 7.1 m at step 59 (limit 5 m).
- Docks-not-early: 0 nodes.
- Informational: range non-increasing between nodes, worst increase 4.3e-4 m.

**Choices I made (unattended defaults):**
- **Start:** `initial_state_roe = [0, -40, 0, 0, 0, 0]`, taken as the explicit 40 m start. The default was 100 m.
- **End:** `default_final_state_roe = [0, 0, 0, 0, 0, 0]` (contact).
- **Contact node:** 73 (`n_time - 2`, the runtime's docking convention).
- **Range condition:** enforced in the solver as a convex sufficient condition. For each step, ‖r(t+1)‖² ≤ 2·r̄(t)·r(t) − ‖r̄(t)‖², where r̄ follows a straight-line schedule from 40 m to zero at contact. This implies the range never increases, but it is conservative.
- **Average rate:** a validation check, not a solver constraint. Over the 5-orbit horizon it is automatically met (40 m over about 452 min).
- **Between-node monotonicity:** informational only, because the condition is judged at nodes.

**Solver history (all kept under `runs/`):**
1. `f95824be/1`: solve `stopped_unbounded`. The schedule reached zero at the contact step, which made the cone degenerate. I dropped that step; the terminal state already forces it.
2. `t-432ff7`: still `stopped_unbounded`. `--diagnose` found the baseline with no scenario constraints solves to `optimal` in 8 iterations, and my constraint alone causes the failure.
3. `t-c9f561`: I rewrote the same inequality in units of the start range (same inequality, divided by r0²). This gave `optimal_inaccurate`.
4. `t-6a6434`: added the endpoint checks. This is the final run.

**Runtime issue (not patched):** `run_scenario.py` crashed in `print_summary` with `IndexError` when an informational check's 
```

`constraint_candidate_template_approach_40m_contact_monotone.py`:

```python
"""Scenario SCP file: range never increases during the approach from 40 m to contact.

Requirement: the range to the target never increases from the start to contact.

Convex sufficient condition (r5 pattern, no reference run needed):
    ||r_{t+1}||^2 <= ||r_t||^2 is non-convex in general, but for any reference point rbar_t
        ||r_t||^2 >= 2 rbar_t . r_t - ||rbar_t||^2        (tangent lower bound, always true)
    so the convex constraint
        ||r_{t+1}||^2 <= 2 rbar_t . r_t - ||rbar_t||^2
    implies ||r_{t+1}|| <= ||r_t||. It is conservative: it is enforced at every step t = 0..n-2.
Reference: a straight-line schedule along -T from the start range to zero at the contact node,
    rbar_t = (0, -R(t), 0),  R(t) = R0 * max(0, 1 - t / contact_node),
so 2 rbar_t . r_t - ||rbar_t||^2 = -2 R(t) T_t - R(t)^2 (T is the along-track component, negative behind).
Contact node = n_time - 2 (docking is reached there, as the runtime requires).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        r0 = float(p.get("start_range_m", 40.0))
        contact = int(p.get("contact_node", n - 2))
        # Reference range schedule R(t): linear from the start range to zero at the contact node.
        ref_range = [r0 * max(0.0, 1.0 - t / float(contact)) for t in range(n)]

        def pos(t):
            return (self.psi[t] @ self.s[t])[:3]

        def monotone_step(t):
            rb = ref_range[t]
            # ||r_{t+1}||^2 <= 2 rbar_t . r_t - ||rbar_t||^2, with rbar_t = (0, -rb, 0) so rbar_t . r_t = -rb * T_t.
            # Written in units of the start range r0 (u = r / r0) so the quadratic terms are O(1) for the solver.
            # This is the same inequality divided by r0^2.
            u_next = pos(t + 1) / r0
            u_t_T = pos(t)[1] / r0
            rb_n = rb / r0
            return [cp.sum_squares(u_next) <= -2.0 * rb_n * u_t_T - rb_n ** 2]

        return [
            {
                "type": "convex",
                "label": "range_nonincreasing",
                # Steps t = 0..contact-1: at the contact node the reference radius is zero, which makes the
                # cone degenerate (solver failure). The step into contact is already fixed by the terminal
                # state (range 0), and 0 <= range_contact is automatic, so nothing is lost.
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": contact - 1, "end_inclusive": True},
                "constraint": monotone_step,
            }
        ]

```

`validation_approach_40m_contact_monotone.py`:

```python
"""Validation for the 40 m approach to contact: range never increases, average closing rate <= 10 cm/min.

Checks are on the true range ||r|| (RTN position), at the nodes. Tolerances are in params (chosen before results).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    contact = int(p.get("contact_node", n - 2))
    r0 = float(p.get("start_range_m", 40.0))
    start_tol = float(p.get("start_range_tol_m", 1.0))
    mono_tol = float(p.get("monotone_tol_m", 1e-3))
    max_rate = float(p.get("max_avg_rate_m_per_min", 0.10))
    rate_tol = float(p.get("rate_tol_m_per_min", 1e-3))
    contact_tol = float(p.get("contact_tol_m", 0.01))

    rng = np.linalg.norm(ctx.pos, axis=1)
    checks = []

    # Start at about 40 m from the target.
    checks.append(make_check("start_range", passed=abs(rng[0] - r0) <= start_tol, value=float(rng[0]),
                             limit=r0, tol=start_tol, units="m"))

    # Range never increases between consecutive nodes, from the start through contact (and to the end).
    increments = np.diff(rng)
    checks.append(threshold_check("range_nonincreasing", increments, limit=0.0, kind="max", tol=mono_tol,
                                  units="m"))

    # Average closing rate over the stretch from the start to contact.
    elapsed_min = (ctx.tvec_sec[contact] - ctx.tvec_sec[0]) / 60.0
    avg_rate = (rng[0] - rng[contact]) / elapsed_min if elapsed_min > 0 else float("inf")
    checks.append(make_check("avg_closing_rate", passed=avg_rate <= max_rate + rate_tol, value=float(avg_rate),
                             limit=max_rate, tol=rate_tol, units="m/min",
                             detail=f"(range {rng[0]:.3f} m -> {rng[contact]:.4f} m over {elapsed_min:.1f} min)"))

    # Contact is reached at the contact node.
    checks.append(make_check("contact_at_contact_node", passed=rng[contact] <= contact_tol,
                             value=float(rng[contact]), limit=contact_tol, tol=0.0, units="m"))

    # Endpoint checks (required because the solver status is not a clean 'optimal'): the first node equals the
    # start state in ROE, and the last node equals the docking state in both position and velocity.
    # Tolerances chosen before results: 1 mm (ROE, m), 1 cm (position, m), 1 mm/s (velocity, m/s).
    start_roe = np.asarray(p.get("initial_state_roe", [0, -40, 0, 0, 0, 0]), dtype=float)
    start_err = float(np.max(np.abs(ctx.s[0] - start_roe)))
    checks.append(make_check("first_node_equals_start_state", passed=start_err <= 1e-3, value=start_err,
                             limit=0.0, tol=1e-3, units="m (ROE, max component)"))
    end_pos =float(np.linalg.norm(ctx.pos[-1]))
    end_vel = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check("last_node_position_at_contact", passed=end_pos <= 1e-2, value=end_pos,
                             limit=0.0, tol=1e-2, units="m"))
    checks.append(make_check("last_node_velocity_at_contact", passed=end_vel <= 1e-3, value=end_vel,
                             limit=0.0, tol=1e-3, units="m/s"))

    # Informational: the same monotone rule on the coast samples between nodes (not judged at the nodes).
    coast_rng = np.linalg.norm(ctx.coast_pos, axis=1)
    coast_worst = float(np.max(np.diff(coast_rng))) if coast_rng.size > 1 else 0.0
    checks.append(make_check("range_nonincreasing_between_nodes", passed=coast_worst <= mono_tol,
                             value=coast_worst, limit=0.0, tol=mono_tol, units="m", informational=True,
                             detail="largest range increase between consecutive coast samples"))

    return checks

```

## Run 5

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- the chaser reaches the target too early and waits there

Agent's final message:

```
The scenario ran to an optimal solve, but validation **FAILS** on one check, so I'm reporting it as FAIL and not as passing.

**Result:** solve `optimal` (3 iterations), validation `FAIL`. The run is marked final.

Checks (from the printed summary):
- `burn_off_schedule`: ok. Worst value 4.4e-14 m/s, limit 1e-6.
- `thruster_cooldown_18min`: ok. 5 burns; smallest gap between burns 2231.6 s, limit 1080 s.
- `start_state_matches`: ok. Worst 3.4e-8 m.
- `end_state_matches`: ok. Worst 2.3e-6 m.
- `end_at_target_zero_relvel`: ok. Worst 3.9e-11 m/s.
- `scenario_keep_out`: ok. Minimum range 5.07 m, limit 5 m.
- `docks_at_end_not_early`: **FAIL**. The chaser reaches the target at step 69 and waits there until step 74.

The cooldown itself is satisfied by construction. The failing check is about docking timing. The prompt says "dock with the target" but does not say when. Two reasonable fixes exist, and I did not apply either, because each changes the requirement:
- Add a standoff so the chaser cannot sit at the target before the final approach. This is a constraint you did not request.
- Set `allow_early_docking: true`. This accepts dock-and-hold as the outcome.

Tell me which you want, and I'll re-run.

**Approach:** Rule r4 from the skill, which enforces the cooldown in the solver rather than only in validation.
- Node step is about 372 s, so the cooldown is 3 nodes.
- Burns are allowed only at nodes 0, 3, …, 69 and 74, and `a[t] = 0` everywhere else.
- Consecutive allowed nodes are at least 3 apart; the solver code raises an error if not.

**Assumptions I chose:**
- Mode `create-new`, label `thruster_cooldown_18min_dock`.
- "Cooldown" means the smallest gap between consecutive burns is at least 18 min.
- Start state is the default `[0, -100, 0, 0, 0, 0]`, because you did not give one.
- End state is `[0, 0, 0, 0, 0, 0]` (the target itself), because the request is to dock.
- Burn threshold is 1e-4 m/s and the cooldown tolerance is 1 s, both chosen before results.
- The last burn is at node 74, and I did not add an extra burn at node 73.

**Files:** all under `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_18min_dock/`. This includes the solver, validation, plotting, plot-config, `case_params.json` and `README.md` files.
- Run folder: `runs/thruster_cooldown_18min_dock-5f23c3de/t-6d008b/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_18min_dock-runs-thruster_cooldown_18min_dock-917457eb22/dashboard.html`

I did not commit anything, and I did not use git.
```

`constraint_candidate_template_thruster_cooldown_18min_dock.py`:

```python
"""Scenario SCP file: thruster cooldown (18 min between burns) and docking.

Convex sufficient condition (learned rule r4): burns are allowed only at the schedule nodes
in case_params.json ("burn_nodes"), which are spaced at least g = ceil(cooldown / dt) nodes
apart. Every other node has a[t] = 0. Consecutive burns are therefore at least g*dt >= cooldown
apart, so the requested cooldown holds without softening it.
"""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_sec = float(p.get("cooldown_min", 18.0)) * 60.0
        burn_nodes = sorted(int(k) for k in p["burn_nodes"])
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        g = int(np.ceil(cooldown_sec / dt - 1e-9))
        gaps = np.diff(burn_nodes)
        if burn_nodes[0] < 0 or burn_nodes[-1] > self.n_time - 1:
            raise ValueError("burn_nodes outside 0..n_time-1")
        if np.any(gaps < g):
            raise ValueError(f"burn_nodes spacing {gaps.min()} is below g={g} nodes (cooldown {cooldown_sec} s, dt {dt:.3f} s)")

        allowed = set(burn_nodes)
        forbidden = [t for t in range(self.n_time) if t not in allowed]
        return [
            {
                "type": "convex",
                "label": "thruster_cooldown_18min",
                "trigger_condition": {"type": "indices", "indices": forbidden},
                "constraint": lambda t: [self.a[t] == 0],
            }
        ]

```

`validation_thruster_cooldown_18min_dock.py`:

```python
"""Validation for the thruster cooldown and docking scenario.

Checks:
- thruster_cooldown_18min: the smallest gap between consecutive burns (|a| > burn threshold)
  is at least the cooldown (18 min = 1080 s), with a 1 s tolerance chosen before any results.
  For sorted burn times, the consecutive gaps are the pairwise minimum.
- burn_off_schedule: no burn at a node that is not in burn_nodes (|a| <= 1e-6 m/s there).
- start_state_matches / end_state_matches: ROE at node 0 and node n-1 equal the start and end
  states within 1 mm (r3 guard against inconsistent trajectories).
- end_at_target_zero_relvel: for docking (zero final state), the RTN relative velocity at the
  last node is within 0.1 mm/s.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    cooldown_sec = float(p.get("cooldown_min", 18.0)) * 60.0
    burn_thr = float(p.get("burn_threshold_mps", 1e-4))
    tol_s = float(p.get("cooldown_tol_s", 1.0))
    burn_nodes = set(int(k) for k in p["burn_nodes"])

    mag = np.linalg.norm(ctx.a, axis=1)

    # Burns only at scheduled nodes.
    off = np.array([t for t in range(ctx.n_time) if t not in burn_nodes], dtype=int)
    checks.append(threshold_check("burn_off_schedule", mag, 0.0, kind="max", tol=1e-6,
                                  active=off, units="m/s"))

    # Cooldown between consecutive real burns.
    burning = np.where(mag > burn_thr)[0]
    if len(burning) >= 2:
        times = ctx.tvec_sec[burning]
        gaps = np.diff(times)
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        passed = bool(min_gap >= cooldown_sec - tol_s)
        checks.append(make_check(
            "thruster_cooldown_18min", passed, value=min_gap, limit=cooldown_sec, tol=tol_s,
            worst_index=int(burning[k]), units="s",
            detail=f"{len(burning)} burns above {burn_thr:g} m/s; value = smallest gap between "
                   f"consecutive burns, must be >= cooldown (limit)"))
    else:
        checks.append(make_check(
            "thruster_cooldown_18min", True, value=None, limit=cooldown_sec, tol=tol_s, units="s",
            detail=f"{len(burning)} burn(s) above {burn_thr:g} m/s; no pair to space"))

    # Boundary states (r3): the trajectory starts and ends where the problem says.
    init = np.asarray(p["initial_state_roe"], dtype=float)
    final = np.asarray(p["default_final_state_roe"], dtype=float)
    d0 = float(np.linalg.norm(ctx.s[0] - init))
    checks.append(make_check("start_state_matches", d0 <= 1e-3, value=d0, limit=0.0, tol=1e-3,
                             worst_index=0, units="m", detail="ROE at node 0 vs initial_state_roe"))
    dn = float(np.linalg.norm(ctx.s[-1] - final))
    checks.append(make_check("end_state_matches", dn <= 1e-3, value=dn, limit=0.0, tol=1e-3,
                             worst_index=ctx.n_time - 1, units="m", detail="ROE at last node vs default_final_state_roe"))

    if np.allclose(final, 0.0):
        vn = float(np.linalg.norm(ctx.vel[-1]))
        checks.append(make_check("end_at_target_zero_relvel", vn <= 1e-4, value=vn, limit=0.0, tol=1e-4,
                                 worst_index=ctx.n_time - 1, units="m/s",
                                 detail="RTN relative velocity at the last node (docking)"))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario does not pass. With all five per-orbit budgets, the solver returns no trajectory, so the requirement as written is not met by any solution this run found.

**Mode:** create-new. There was no existing `scenarios/` folder and no source named, so I started from `templates/`.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/docking_dv_0p8mms_per_orbit/`

**Final run:** `runs/docking_dv_0p8mms_per_orbit-65d443d8/1`, marked final. Solve status `unbounded` at 0 iterations, validation FAIL, no trajectory. Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_dv_0p8mms_per_orbit-runs-docking_dv_0p8mms_per_orbit-65d443d8-1/dashboard.html`

**Constraint math (RTN-free, in terms of solver actions):**
For each orbit j = 1..5, with nodes k = round((j-1)·(n-1)/5) through round(j·(n-1)/5), inclusive:
Σ ‖a_k‖ ≤ 0.8 mm/s.
Shared edge nodes count toward both neighbouring orbits. Each constraint is a sum of norms, so it is convex.

**Choices I made:**
- **Interpretation:** "in any single orbit" means each of the five target-orbit windows, each capped at 0.8 mm/s.
- **End state:** `default_final_state_roe` is set to all zeros (dock with the target), not the pass-by default. The start state stays at the default `[0, -100, 0, 0, 0, 0]`.
- **Solver margin:** the solver uses 0.79 mm/s. Validation checks the requested 0.8 mm/s with a 1e-6 m/s tolerance.
- **Extra checks:** range and relative speed at the final node (1 cm and 1 mm/s), and the start and end ROE states (1 mm tolerance). These were chosen before results and did not run in this case.

**Checks as printed:** the run produced no validation checks, so none were evaluated. The checks written are `dv_orbit_1` through `dv_orbit_5`, `docking_range_at_end`, `docking_rel_speed_at_end`, `final_state_matches`, and `start_state_matches`.

**Diagnosis (`--diagnose`, saved to `diagnose.json`):**
- Baseline with no scenario constraints is optimal and fails `dv_orbit_1` and `dv_orbit_5`, so the budget binds in those orbits.
- Each single orbit constraint solves optimal.
- Every pair solves optimal. The tool's "conflict" lines for pairs are artifacts: each pair leaves some other orbit over budget, so the check fails, but the solve itself is fine.
- All five together fail. The solver logs say the warm start with the constraints is infeasible, then CLARABEL, ECOS and SCS all fail, and the status reads unbounded.

**What this does and does not show:** the full five-orbit set is most likely infeasible at 0.8 mm/s per orbit, but the diagnosis does not prove it. The solver failure could partly be numerical. I did not get per-orbit delta-v values from the baseline, so I cannot quote how far over budget it is.

**Options (not applied):**
1. Raise the per-orbit budget. This needs your approval, since it changes the requirement.
2. Lengthen the horizon, if the runtime allows it. I did not check this.
3. Run a tagged sweep of the budget to find the smallest feasible per-orb
```

`constraint_candidate_template_docking_dv_0p8mms_per_orbit.py`:

```python
"""Scenario SCP file: docking with at most 0.8 mm/s of delta-v in any single orbit.

Each orbit j (j = 0..n_orbits-1) gets one convex constraint: the sum of burn magnitudes
||a[k]|| over its inclusive node range [k_j, k_{j+1}] is at most the solver budget. Both edge
nodes count toward both neighbouring orbits (shared-node rule). The constraint is triggered once,
at the first node k_j of the orbit, and it sums the orbit's burns from there.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def orbit_node_bounds(n_time, n_orbits):
    """Inclusive node range [k_j, k_{j+1}] for each of the n_orbits orbits (k = round(frac*(n_time-1)))."""
    edges = [int(round(j * (n_time - 1) / n_orbits)) for j in range(n_orbits + 1)]
    return [(edges[j], edges[j + 1]) for j in range(n_orbits)]


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n_orbits = int(p.get("n_orbits", 5))
        budget = float(p.get("dv_budget_mps", 0.8e-3))
        margin = float(p.get("dv_solver_margin_mps", 0.01e-3))
        limit = budget - margin  # solver tightened by a small stated margin; validation keeps the requested budget

        cands = []
        for j, (k0, k1) in enumerate(orbit_node_bounds(self.n_time, n_orbits)):
            cands.append({
                "type": "convex",
                "label": f"dv_orbit_{j + 1}",
                "trigger_condition": {"type": "indices", "indices": [k0]},
                "constraint": lambda t, k0=k0, k1=k1: [
                    sum(cp.norm(self.a[k]) for k in range(k0, k1 + 1)) <= limit
                ],
            })
        return cands

```

`validation_docking_dv_0p8mms_per_orbit.py`:

```python
"""Validation: per-orbit delta-v budget (requested 0.8 mm/s) plus docking and start-state checks."""
import numpy as np

from validation_tools import make_check, threshold_check


def orbit_node_bounds(n_time, n_orbits):
    edges = [int(round(j * (n_time - 1) / n_orbits)) for j in range(n_orbits + 1)]
    return [(edges[j], edges[j + 1]) for j in range(n_orbits)]


def run_all_validations(ctx):
    p = ctx.params
    n_orbits = int(p.get("n_orbits", 5))
    budget = float(p.get("dv_budget_mps", 0.8e-3))
    dv_tol = float(p.get("dv_tol_mps", 1e-6))
    pos_tol = float(p.get("docking_pos_tol_m", 0.01))
    vel_tol = float(p.get("docking_vel_tol_mps", 0.001))
    state_tol = float(p.get("state_tol_m", 1e-3))
    start = np.asarray(p["initial_state_roe"], dtype=float)
    final = np.asarray(p["default_final_state_roe"], dtype=float)

    mag = np.linalg.norm(ctx.a, axis=1)
    last = np.array([ctx.n_time - 1])
    checks = []

    # 1) Delta-v in each orbit: sum of burn magnitudes over the orbit's inclusive node range.
    for j, (k0, k1) in enumerate(orbit_node_bounds(ctx.n_time, n_orbits)):
        total = float(np.sum(mag[k0:k1 + 1]))
        checks.append(make_check(
            f"dv_orbit_{j + 1}",
            passed=total <= budget + dv_tol,
            value=total,
            limit=budget,
            tol=dv_tol,
            worst_index=k0,
            units="m/s",
            detail=f"sum of ||a|| over nodes {k0}..{k1} (inclusive); requested {budget * 1e3:g} mm/s "
                   f"= {total * 1e3:.4f} mm/s",
        ))

    # 2) Docking: chaser at the target at the final node (position and relative velocity).
    checks.append(threshold_check("docking_range_at_end", np.linalg.norm(ctx.pos, axis=1), pos_tol,
                                  kind="max", tol=0.0, active=last, units="m"))
    checks.append(threshold_check("docking_rel_speed_at_end", np.linalg.norm(ctx.vel, axis=1), vel_tol,
                                  kind="max", tol=0.0, active=last, units="m/s"))

    # 3) End state and start state in ROE (solver variables) match the requested states.
    end_err = float(np.max(np.abs(ctx.s[-1] - final)))
    checks.append(make_check("final_state_matches", passed=end_err <= state_tol, value=end_err,
                             limit=state_tol, tol=0.0, units="m", detail="max |s[-1] - final ROE|"))
    start_err = float(np.max(np.abs(ctx.s[0] - start)))
    checks.append(make_check("start_state_matches", passed=start_err <= state_tol, value=start_err,
                             limit=state_tol, tol=0.0, units="m", detail="max |s[0] - initial ROE|"))

    return checks

```

## Run 7

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The station-keep and docking scenario is written, run as the final run, and passes all checks: solve `optimal` in one iteration, validation PASS.

**Result:** `OCP Gen Results/rpod-constraint-integration/scenarios/station_keep_box_20m_behind/runs/station_keep_box_20m_behind-f099bed3/1/`
Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/station_keep_box_20m_behind-runs-station_keep_box_20m_behind-f099bed3-1/dashboard.html`

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `station_keep_box_R` | 1.46 m (step 30) | 2.5 m (+1 mm) | ok |
| `station_keep_box_T` | 2.50 m (step 44) | 2.5 m (+1 mm) | ok, at the limit |
| `station_keep_box_N` | 0.039 m (step 37) | 2.5 m (+1 mm) | ok |
| `terminal_at_target` | 1.4e-7 m | 0.01 m | ok |
| `scenario_keep_out` | 8.70 m | 5 m | ok |
| `docks_at_end_not_early` | 0 nodes | 0 | ok |

The T check sits on the box face at step 44, which is expected for an active convex constraint. The figure shows the chaser inside the box for the whole middle orbit, then docking at the end.

**Decisions I made, since no one was available to ask:**
- **"Behind the target"** means the along-track side opposite velocity: T = −20 m in RTN.
- **"About 5 m across"** is a cube of side 5 m, so each RTN axis has a half-width of 2.5 m.
- **"About one orbit in the middle"**: the horizon is five orbits, so the window is fractions 0.4–0.6, inclusive at both ends. That is nodes round(0.4·(n−1)) to round(0.6·(n−1)).
- **Start state** is the default `[0, −100, 0, 0, 0, 0]`, as the skill requires.
- **End state** is changed to `[0, 0, 0, 0, 0, 0]`, the target, because the request says to dock. The default pass-by end state would not dock.
- **Constraint form:** the box is convex, so it is enforced exactly in the solver at the window nodes, not as a soft row.
- **Tolerances**, set before any results: 1 mm on the box checks and 1 cm on the terminal position.
- **Run mode:** I ran `--final` on the first and only run, with no earlier non-final run.

**Limits:** The box is enforced only at the nodes. The coast between nodes is shown in the figures but not checked. The scenario-wide keep-out is satisfied by construction, since the box is at least 17.5 m from the target.

**Files:** all new under `OCP Gen Results/rpod-constraint-integration/scenarios/station_keep_box_20m_behind/`, with `README.md` describing the math. I did not commit anything, and git was not used in this run.
```

`constraint_candidate_template_station_keep_box_20m_behind.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: station-keep inside a box about 5 m across, centred 20 m behind the target
(RTN: R = 0, T = -20 m, N = 0), for about one orbit in the middle of the trajectory.

Window: nodes round(f0*(n-1)) .. round(f1*(n-1)) inclusive, with f0 = 0.4 and f1 = 0.6 of the
horizon. The horizon is five target orbits, so this span is one orbit, centred mid-trajectory.

Box membership is a convex set in RTN, so it is enforced exactly at every node of the window
as three absolute-value bounds (|R - Rc| <= h, |T - Tc| <= h, |N - Nc| <= h, h = side / 2).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        n = self.n_time
        f0 = float(p.get("window_start_frac", 0.4))
        f1 = float(p.get("window_end_frac", 0.6))
        i0 = int(round(f0 * (n - 1)))
        i1 = int(round(f1 * (n - 1)))

        Rc = float(p.get("box_center_r_m", 0.0))
        Tc = float(p.get("box_center_t_m", -20.0))
        Nc = float(p.get("box_center_n_m", 0.0))
        h = 0.5 * float(p.get("box_side_m", 5.0))

        def station_keep_box(t):
            rtn = self.psi[t] @ self.s[t]
            return [
                cp.abs(rtn[0] - Rc) <= h,
                cp.abs(rtn[1] - Tc) <= h,
                cp.abs(rtn[2] - Nc) <= h,
            ]

        return [
            {
                "type": "convex",
                "label": "station_keep_box",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": i0,
                    "end": i1,
                    "end_inclusive": True,
                },
                "constraint": station_keep_box,
            },
        ]

```

`validation_station_keep_box_20m_behind.py`:

```python
"""Validation for the station-keep box scenario.

Checks, all in RTN metres:
  station_keep_box: at every node in the window, |R - Rc|, |T - Tc|, |N - Nc| <= side / 2 (+ tol).
  terminal_at_target: the last node is at the target (|position| <= terminal_pos_limit_m).
Window indices use the same rule as the solver: round(frac * (n - 1)), inclusive at both ends.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    f0 = float(p.get("window_start_frac", 0.4))
    f1 = float(p.get("window_end_frac", 0.6))
    i0 = int(round(f0 * (n - 1)))
    i1 = int(round(f1 * (n - 1)))
    window = np.arange(i0, i1 + 1)

    Rc = float(p.get("box_center_r_m", 0.0))
    Tc = float(p.get("box_center_t_m", -20.0))
    Nc = float(p.get("box_center_n_m", 0.0))
    h = 0.5 * float(p.get("box_side_m", 5.0))
    tol = float(p.get("validation_tol_m", 1e-3))

    # Per-axis deviation from the box centre, worst over the window.
    dev_r = np.abs(ctx.rtn[:, 0] - Rc)
    dev_t = np.abs(ctx.rtn[:, 1] - Tc)
    dev_n = np.abs(ctx.rtn[:, 2] - Nc)
    # One check per box face group so the worst axis is visible; the box passes only if all pass.
    for name, dev in (("station_keep_box_R", dev_r), ("station_keep_box_T", dev_t), ("station_keep_box_N", dev_n)):
        checks.append(threshold_check(name, dev, h, kind="max", tol=tol, active=window, units="m"))

    # Terminal: the chaser is at the target at the last node (docking).
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    lim = float(p.get("terminal_pos_limit_m", 0.01))
    checks.append(make_check(
        "terminal_at_target",
        passed=bool(pos_end <= lim + 1e-6),
        value=pos_end,
        limit=lim,
        tol=1e-6,
        worst_index=n - 1,
        units="m",
        detail="|position| at the final node",
    ))

    return checks

```

## Run 8

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `end10m_late30pct_dv` is built, run, and marked final. The final run passes validation with a clean `optimal` solve.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/end10m_late30pct_dv/runs/end10m_late30pct_dv-ab4a1bac/t-09193f/`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end10m_late30pct_dv-runs-end10m_late30pct_dv-ab4a1bac-t-09193f/dashboard.html`

| Check | Result | Limit |
|---|---|---|
| `late_dv_share` | 0.2879 (late 0.000854 of total 0.002966 m/s) | ≤ 0.3 (+0.001) |
| `end_10m_behind_target` | 2e-6 m, final position (0, -10, 0) m | 0.1 m tol |
| `start_state_matches` | 1e-8 m (ROE) | 0.01 m |
| `end_state_matches` | 2e-6 m (ROE) | 0.01 m |
| `end_relative_velocity_zero` | 1e-11 m/s | 1e-4 m/s |
| `coast_positions_match_nodes` | 2e-14 m | 0.01 m |
| `scenario_keep_out` (runtime) | 23.65 m minimum | ≥ 5 m |

**Choices I made:**
- **Mode:** create-new, from the templates. No source scenario.
- **Terminal state:** `default_final_state_roe = [0, -10, 0, 0, 0, 0]`, which is 10 m behind along -T. The spec fixes the endpoint, so I changed the default pass-by end state.
- **Late window:** nodes `k..74` inclusive, with `k = round(0.5 × 74) = 37`, per the inclusive-boundary rule.
- **Delta-v rule:** I followed learned rule r1. I ran a tagged reference without the share constraint to get the unconstrained total D = 0.00287514 m/s. Its late share was 0.369, so the cap is active. The solver enforces `sum ||a|| over late nodes ≤ 0.3 × D × 0.99`. The 1% margin is a stated choice. Because any feasible total is at least D, the true ratio stays at or below 0.3.
- **Extra checks:** the first reference run came back `optimal_inaccurate`, so I added the r3 consistency checks and reran the reference. The terminal-velocity tolerance (1e-4 m/s) was chosen after seeing the reference values. The burn-continuity check only compares positions, not velocity jumps, so it is a partial check.

**Runs:**
- Reference without the share constraint, two runs: `t-fe893e` (before the r3 checks were added) and `t-092a3c` (after, the one D came from). Both are non-final and kept.
- Capped final run: `t-09193f`, marked final.

**Result:** the final run's total delta-v rose about 3% over the reference (0.002966 vs 0.002875 m/s), and the late share dropped from 0.369 to 0.288.
```

`constraint_candidate_template_end10m_late30pct_dv.py`:

```python
"""Scenario SCP file: end 10 m behind the target; delta-v after 50% of the trajectory <= 30% of total.

The terminal state (10 m behind the target, along -T) is set by default_final_state_roe in case_params.json.
The only constraint here is the late delta-v share, written as a convex sufficient condition (learned rule r1):
    sum_{j=k}^{n-1} ||a_j||  <=  share_max * D * (1 - margin)
where D is the total delta-v of a reference run without this constraint (reference_total_dv_mps),
and k = round(late_phase_start_frac * (n_time - 1)) is the first node of the late window (inclusive).
Since the total delta-v of any feasible run is >= D, the late share is <= share_max.
"""
import cvxpy as cp

from .scenario_base import ScenarioSCP


def late_start_index(n_time, frac):
    """First node of the late window, inclusive: k = round(frac * (n - 1)); nodes k..n-1 are in it."""
    return int(round(float(frac) * (n_time - 1)))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not bool(p.get("late_dv_share_active", True)):
            # Reference run only: no share constraint, so the run gives the unconstrained total delta-v D.
            return []

        D = p.get("reference_total_dv_mps")
        if D is None:
            raise ValueError("late_dv_share_active needs reference_total_dv_mps (total delta-v of the reference run)")

        frac = float(p.get("late_phase_start_frac", 0.5))
        share = float(p.get("late_dv_share_max", 0.3))
        margin = float(p.get("late_dv_margin_frac", 0.01))
        cap = share * float(D) * (1.0 - margin)
        k = late_start_index(self.n_time, frac)
        n = self.n_time

        return [
            {
                "type": "convex",
                "label": "late_dv_share_cap",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "constraint": lambda t: [
                    sum(cp.norm(self.a[j], 2) for j in range(k, n)) <= cap
                ],
            }
        ]

```

`validation_end10m_late30pct_dv.py`:

```python
"""Validation for end10m_late30pct_dv.

Checks:
  late_dv_share        : sum ||a|| over nodes k..n-1 / total sum ||a|| <= share_max (+ tol). Informational when the
                         share constraint is off (reference run).
  end_10m_behind_target: RTN position at the last node is (0, -end_behind_m, 0) within tol.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    frac = float(p.get("late_phase_start_frac", 0.5))
    k = int(round(frac * (n - 1)))  # same inclusive late window as the solver constraint
    share_max = float(p.get("late_dv_share_max", 0.3))
    share_tol = float(p.get("late_dv_share_tol", 1e-3))
    active = bool(p.get("late_dv_share_active", True))
    behind = float(p.get("end_behind_m", 10.0))
    pos_tol = float(p.get("end_pos_tol_m", 0.1))

    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())
    late = float(dv[k:].sum())
    ratio = late / total if total > 0 else 0.0

    checks = []
    checks.append(make_check(
        "late_dv_share",
        passed=bool(ratio <= share_max + share_tol),
        value=ratio,
        limit=share_max,
        tol=share_tol,
        units="fraction",
        detail=f"late nodes {k}..{n - 1}: {late:.6g} m/s of total {total:.6g} m/s",
        informational=not active,
    ))

    target_end = np.array([0.0, -behind, 0.0])
    err = np.abs(ctx.pos[-1] - target_end)
    checks.append(make_check(
        "end_10m_behind_target",
        passed=bool(np.max(err) <= pos_tol),
        value=float(np.max(err)),
        limit=0.0,
        tol=pos_tol,
        units="m",
        detail=f"final RTN position {np.array2string(ctx.pos[-1], precision=4)} m, expected (0, -{behind:g}, 0) m",
    ))

    # Consistency checks, because the solver status is optimal_inaccurate (rule r3).
    roe_tol = float(p.get("roe_state_tol_m", 0.01))
    init = np.array(p.get("initial_state_roe", [0, -100, 0, 0, 0, 0]), dtype=float)
    final = np.array(p.get("default_final_state_roe", [0, -10, 0, 0, 0, 0]), dtype=float)
    start_err = float(np.max(np.abs(ctx.s[0] - init)))
    checks.append(make_check(
        "start_state_matches",
        passed=bool(start_err <= roe_tol),
        value=start_err, limit=0.0, tol=roe_tol, units="m (ROE)",
        detail="first node ROE vs initial_state_roe",
    ))
    end_err = float(np.max(np.abs(ctx.s[-1] - final)))
    checks.append(make_check(
        "end_state_matches",
        passed=bool(end_err <= roe_tol),
        value=end_err, limit=0.0, tol=roe_tol, units="m (ROE)",
        detail="last node ROE vs default_final_state_roe",
    ))
    vel_tol = float(p.get("end_vel_tol_mps", 1e-4))
    end_vel = float(np.max(np.abs(ctx.vel[-1])))
    checks.append(make_check(
        "end_relative_velocity_zero",
        passed=bool(end_vel <= vel_tol),
        value=end_vel, limit=0.0, tol=vel_tol, units="m/s",
        detail="last node RTN relative velocity (the default final state is a stationary offset)",
    ))

    # Trajectory consistency: the coast samples are 50 per interval, so node k sits at sample 50*k.
    # Positions must agree at every node (burns do not move position); this is a partial check.
    idx = 50 * np.arange(n)
    coast = np.asarray(ctx.coast_pos)
    if idx[-1] < len(coast):
        cont_err = float(np.max(np.linalg.norm(coast[idx] - ctx.pos, axis=1)))
        cont_ok = cont_err <= float(p.get("continuity_tol_m", 0.01))
        detail = "coast-sample positions at each node vs node positions (position only)"
    else:
        cont_err, cont_ok = float("nan"), False
        detail = f"coast sampling too short: {len(coast)} samples for {n} nodes"
    checks.append(make_check(
        "coast_positions_match_nodes",
        passed=bool(cont_ok),
        value=cont_err, limit=0.0, tol=float(p.get("continuity_tol_m", 0.01)), units="m",
        detail=detail,
    ))
    return checks

```

## Run 9

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The new scenario `dock_burncap_second_half` docks the chaser with the target, and no maneuver in the second half exceeds 0.5 mm/s. The run passed all checks with a clean `optimal` solve (5 SCP iterations), and I marked it as the final run.

**Result**
- Final run: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_burncap_second_half/runs/dock_burncap_second_half-ef71df71/1/`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_burncap_second_half-runs-dock_burncap_second_half-ef71df71-1/dashboard.html`

| Check | Result | Limit | Counts |
|---|---|---|---|
| `second_half_burn_max` | 0.489551 mm/s at step 73 | 0.5 mm/s (tol 1e-6 m/s) | yes, ok |
| `start_state_matches` | 9.2e-09 m at step 0 | 1 mm (ROE) | yes, ok |
| `dock_end_position` | 7.8e-07 m at step 74 | 1 cm (tol 1 mm) | yes, ok |
| `dock_end_velocity` | 1.1e-11 m/s at step 74 | 0.1 mm/s (tol 0.01 mm/s) | yes, ok |
| `scenario_keep_out` | min 11.3 m at step 57 | at least 5 m until 80% | yes, ok |
| `docks_at_end_not_early` | 0 early nodes | 0 | yes, ok |
| `scenario_keep_out_between_nodes` | informational | — | no |

The second-half burn plot shows the burns below the cap; the final docking burn at step 73 is the largest, at about 0.49 mm/s.

**Decisions I made (no one was available to ask)**
- **Mode:** create-new, from the templates. No constraints were copied from other scenarios.
- **"Second half":** nodes 37 to 74 inclusive, where 37 = round(0.5 × 74). The boundary node is included, following rule r2.
- **Constraint:** convex, `||a[k]|| <= cap` at each node in that window. "Maneuver" is taken as the impulsive delta-v at each node.
- **Solver margin:** the solver cap is 0.98 × 0.5 mm/s (`solver_margin_frac` = 0.02). I set this up front so the solution does not sit on the limit. The check is at the requested 0.5 mm/s.
- **End state:** `default_final_state_roe` was changed from the pass-by default to `[0,0,0,0,0,0]`, the target itself, because the requirement is to dock. The start state is the default `[0,-100,0,0,0,0]`.
- **Scenario-wide keep-out:** unchanged. The runtime's 5 m keep-out until 80% of the trajectory was not used to implement the requirement.
- **Units:** I assumed `a` is in m/s, consistent with the plotting code's mm/s conversion.

**Files** (in `OCP Gen Results/rpod-constraint-integration/scenarios/dock_burncap_second_half/`)
- `constraint_candidate_template_dock_burncap_second_half.py`
- `validation_dock_burncap_second_half.py`
- `plotting_dock_burncap_second_half.py`
- `plot_config_dock_burncap_second_half.py`
- `case_params.json`
- `README.md`
- `final_run.json` (written by `--final`)

**Mistake to note:** while creating the files I accidentally wrote a placeholder file outside the repository, at `~/rpod-wt/siconst/placeholder`. I deleted it and its folder right after. Nothing else was touched outside the repo. I did not use git.
```

`constraint_candidate_template_dock_burncap_second_half.py`:

```python
"""Scenario SCP file: docking with a per-maneuver delta-v cap in the second half.

Constraint: for every node k in the second half, ||a[k]|| <= cap (RTN, m/s).
Window: nodes k0..n_time-1 inclusive, k0 = round(second_half_frac * (n_time - 1)) (rule r2).
The solver cap is cap * (1 - solver_margin_frac) so that the check at the requested cap is not
landing on solver noise; the validation checks the requested cap.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        frac = float(p.get("second_half_frac", 0.5))
        k0 = int(round(frac * (self.n_time - 1)))
        cap = float(p.get("burn_cap_mps", 5e-4))
        margin = float(p.get("solver_margin_frac", 0.02))
        solver_cap = cap * (1.0 - margin)
        return [
            {
                "type": "convex",
                "label": "second_half_burn_cap",
                "trigger_condition": {"type": "time_window_idx", "start": k0,
                                      "end": self.n_time - 1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm(self.a[t]) <= solver_cap],
            },
        ]

```

`validation_dock_burncap_second_half.py`:

```python
"""Validation: per-maneuver delta-v cap in the second half, and docking at the end.

Checks:
- second_half_burn_max: max ||a[k]|| over nodes k0..n-1 (inclusive) <= burn_cap_mps (tol check_tol_mps).
- start_state_matches: ||s[0] - initial_state_roe|| <= start_tol_m (ROE, m).
- dock_end_position: ||r[-1]|| <= dock_pos_limit_m (RTN, m).
- dock_end_velocity: ||v[-1]|| <= dock_vel_limit_mps (RTN, m/s).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    cap = float(p.get("burn_cap_mps", 5e-4))
    tol = float(p.get("check_tol_mps", 1e-6))
    frac = float(p.get("second_half_frac", 0.5))
    k0 = int(round(frac * (n - 1)))
    window = np.arange(k0, n)
    burn = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check("second_half_burn_max", burn, cap, kind="max", tol=tol,
                                  active=window, units="m/s"))

    init = np.asarray(p.get("initial_state_roe", [0, -100, 0, 0, 0, 0]), dtype=float)
    start_err = float(np.linalg.norm(ctx.s[0] - init))
    start_tol = float(p.get("start_tol_m", 1e-3))
    checks.append(make_check("start_state_matches", start_err <= start_tol, value=start_err,
                             limit=start_tol, tol=0.0, worst_index=0, units="m",
                             detail="ROE distance of the first node from initial_state_roe"))

    last = np.array([n - 1])
    checks.append(threshold_check("dock_end_position", np.linalg.norm(ctx.pos, axis=1),
                                  float(p.get("dock_pos_limit_m", 0.01)), kind="max",
                                  tol=float(p.get("dock_tol_pos_m", 1e-3)), active=last, units="m"))
    checks.append(threshold_check("dock_end_velocity", np.linalg.norm(ctx.vel, axis=1),
                                  float(p.get("dock_vel_limit_mps", 1e-4)), kind="max",
                                  tol=float(p.get("dock_tol_vel_mps", 1e-5)), active=last, units="m/s"))
    return checks

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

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

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 18

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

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

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
