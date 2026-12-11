# Report

4 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> After each burn the thruster needs about 20 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 2 nodes

Agent's final message:

```


`quad_over_lin` is making CLARABEL worse in the replica (3.04e-3 vs. 2.69e-3 for sum_squares). The runtime can't be fixed without touching the solver order. Let me re-check the exact wording of the SKILL guardrails to see what's allowed:


```

`constraint_candidate_template_burn_cooldown_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: after each thruster burn the thruster needs ~20 minutes (1200 s)
to cool down before it can fire again. The scenario also docks with the target
(terminal ROE state [0, 0, 0, 0, 0, 0], set in case_params.json).

Constraint: burn cooldown (minimum time between any two burns)
-------------------------------------------------------------------
A burn is an impulsive delta-v a[t] applied at node t (t = 0 .. n_time-1).
"Two burns are at least T_cool apart" (for every pair) is exactly equivalent,
because all magnitudes are non-negative, to the per-node condition

    b(t) * S(t) == 0      for every node t,

with b(t) = ||a[t]||, S(t) = sum_{k in N(t)} b(k),
N(t) = { k : 0 < |t_k - t_t| < T_cool }:

  * b(t) * S(t) > 0  <=>  node t burns AND some other node within T_cool of
    t burns, so any pair of burns closer than T_cool violates it (the rows of
    both burns are positive),
  * if every pair is at least T_cool apart, every row that burns has an empty
    neighborhood sum and every other row is zero.

It is enforced through the smoothed, scaled residual

    h(t) = sqrt( b(t) * S(t) + d^2 ) - d   <= 0,

with d = burn_noise_floor_mps (1e-6 m/s). This is the same feasible set
(h(t) = 0  <=>  b(t) * S(t) = 0) in a numerically well-conditioned form:

  * exactly 0 for every feasible burn schedule, no matter how large the
    burns are (no bias against legitimate well-separated burns),
  * O(1e-3) for a close pair of O(mm/s) burns, so the augmented-Lagrange
    penalty (0.5 * w * h^2, w up to 1e6) decisively outweighs the fuel cost
    of the small burn and the SCP machinery pushes the pair apart. The raw
    product b*S in (m/s)^2 gives h ~ 1e-8 for such pairs, which the AL
    machinery cannot see (run 1: the solver converged to a diffuse spray of
    ~0.1 mm/s adjacent burns and only the validator caught it),
  * smooth with bounded gradients everywhere (|dh/d a| <= S/(2d)).

This is non-convex (a disjunction: "no burn at t, or no burn within T_cool of
t"). It is supplied with an explicit func(Z)/jac(Z) over the full
state-action vector Z = [s (6) | a (3)] stacked over all nodes, which the
runtime linearizes at every SCP iteration (h(z_ref) + grad(h(z_ref)) . (z -
z_ref) <= slack, slack penalized + augmented-Lagrange multipliers) exactly
like the single-row row_func constraints. The single-row row_func interface
cannot express this constraint because it sees only one node at a time, while
the spacing is a pairwise property of the burn times.

Burns are impulsive and happen only at nodes (the action is zero between
nodes), so no between-node (coast) enforcement is needed: the node-level
condition above is the complete constraint.

Warm start: a sparse two-impulse reference
-------------------------------------------------------------------
The runtime's plain warm start is a convex min-fuel QP solved with an
interior-point solver (CLARABEL). The L1 fuel optimum of this transfer is
attained by a huge flat face of controls (the 100 m along-track offset can be
removed by impulses at almost any pair of nodes), and the interior point of
that face is a diffuse spray of ~0.04 mm/s burns at every node. From such a
diffuse reference every cooldown row is active, each subproblem re-expresses
the spray in a slightly different form, and the SCP walks the face without
ever sparsifying (the slack sum of a uniform ~micro-m/s spray stays ~1e-4,
far above the 1e-6 convergence tolerance, so the run dies at max_w).

To give SCP a sparse basin to optimize in, this scenario overrides
ScenarioSCP.warm_start_constraints (the documented hook for convex constraints
on the warm-start problem) and restricts the warm-start QP to two impulses:
a[t] = 0 for all nodes except a selected pair (K1, K2). Two impulses,
six terminal equations, six unknowns: the warm-start QP then has a UNIQUE
solution (no optimal face, nothing to diffuse across) - a cooldown-compliant
(>= 4 nodes apart), keep-out-compliant two-burn transfer that arrives at the
target only at the final approach. This shapes the starting point only; the
restriction is NOT added to the SCP subproblems, so the solved problem
(dynamics, docking, keep-out, cooldown) is exactly the requested one. From
the sparse reference the cooldown rows are inactive (h = 0 at every node)
and the subproblem, kept near the reference by the augmented-Lagrange trust
region, converges with essentially zero change.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    # --- Warm-start sparsification ------------------------------------------------

    def _two_impulse_warm_start_nodes(self):
        """Select (K1, K2) for the two-impulse warm start, or None.

        Deterministic single-pass search over all node pairs with:
          * t[K2] - t[K1] >= min_burn_spacing_sec (the cooldown itself),
          * K2 <= n_time - 2 (a burn at the last node would not reach the
            terminal state and the QP would be degenerate),
          * the resulting trajectory outside the scenario keep-out sphere
            (radius + margin) through the keep-out window,
          * not docked before the final approach: range at node n_time - 3
            >= 0.05 m (the automatic early-docking check uses 0.01 m at
            nodes 0 .. n_time - 3, so the reference keeps a 5x margin; the
            winning pair for this case has ~0.5 m),
          * fuel <= 20 mm/s (a sanity bound against degenerate near-singular
            pairs; the J2-perturbed transfer needs a few mm/s for two
            impulses),
        ranked by (fuel, -range at node n_time-3). For this case the winner
        is (0, n_time-2): the cheapest two-impulse transfer with the last
        impulse on the last effective node, which gives a smooth monotone
        final approach. If no pair passes, the plain (unrestricted) warm
        start is used and a wa
```

`validation_burn_cooldown_dock.py`:

```python
"""Validation for this scenario.

Checks (one per requested requirement):
  burn_cooldown_min_gap  minimum time between two consecutive burns is at
                         least min_burn_spacing_sec (1200 s). A burn is any
                         impulse above the solver noise floor
                         (burn_noise_floor_mps, 1e-6 m/s) - the same floor the
                         cooldown constraint is built on; every burn found is
                         reported in the detail.
  docked_at_end_range    chaser ends at the target: final range ~ 0.
  docked_at_end_speed    chaser ends docked: final relative speed ~ 0
                         (docking = zero relative state, not just zero range).

The runner adds the automatic scenario_keep_out and docks_at_end_not_early
checks on top of these.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    # --- Burn cooldown: minimum time between consecutive burns ---------------
    t_cool = float(p.get("min_burn_spacing_sec", 1200.0))
    floor = float(p.get("burn_noise_floor_mps", 1e-6))
    tol_sec = float(p.get("spacing_check_tol_sec", 0.01))

    b = np.linalg.norm(ctx.a, axis=1)
    burn_idx = np.flatnonzero(b > floor)
    if burn_idx.size:
        burn_list = ", ".join(
            f"node {int(i)} at {ctx.tvec_sec[int(i)]:.0f} s ({b[int(i)] * 1e3:.4g} mm/s)"
            for i in burn_idx
        )
    else:
        burn_list = "none"

    if burn_idx.size >= 2:
        gaps = np.diff(ctx.tvec_sec[burn_idx])
        k = int(np.argmin(gaps))
        min_gap = float(gaps[k])
        i_lo, i_hi = int(burn_idx[k]), int(burn_idx[k + 1])
        checks.append(make_check(
            "burn_cooldown_min_gap", min_gap >= t_cool - tol_sec,
            value=min_gap, limit=t_cool, tol=tol_sec, worst_index=i_hi, units="s",
            detail=(f"{burn_idx.size} burns above the {floor:g} m/s noise floor ({burn_list}); "
                    f"closest pair nodes {i_lo}->{i_hi}"),
        ))
    else:
        checks.append(make_check(
            "burn_cooldown_min_gap", True,
            value=None, limit=t_cool, tol=tol_sec, units="s",
            detail=(f"only {burn_idx.size} burn(s) above the {floor:g} m/s noise floor "
                    f"({burn_list}); no pair to check, spacing vacuously satisfied"),
        ))

    # --- Docking: the trajectory ends at the target with zero relative state --
    range_tol = float(p.get("dock_range_tol_m", 1e-3))
    speed_tol = float(p.get("dock_speed_tol_mps", 1e-3))
    r_end = float(np.linalg.norm(ctx.pos[-1]))
    v_end = float(np.linalg.norm(ctx.vel[-1]))

    checks.append(make_check(
        "docked_at_end_range", r_end <= range_tol,
        value=r_end, limit=0.0, tol=range_tol, worst_index=int(ctx.n_time - 1),
        units="m", detail="final range to target (terminal ROE state is [0,0,0,0,0,0])",
    ))
    checks.append(make_check(
        "docked_at_end_speed", v_end <= speed_tol,
        value=v_end, limit=0.0, tol=speed_tol, worst_index=int(ctx.n_time - 1),
        units="m/s", detail="final relative speed (docking requires zero relative velocity)",
    ))

    return checks

```

## Run 2

Request:

> The chaser must stay in view of the target's forward-facing camera, which has a 30 degree half-angle around the along-track axis ahead of the target, from around 60 m in until docking.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 150 deg

Agent's final message:

```


All evidence is in. Per the skill's stop-and-report rule, I'm stopping here (two fix rounds used; the diagnostic isolates the cause). Final report:

---

# Report: `camera_fov_keep_in` — camera-FOV keep-in, 30° half-angle around +T from 60 m to docking

**Status: FAIL** — final run `runs/camera_fov_keep_in__params-2b909686bc/1` (marked via `--final`, `final_run.json` verified to name this run and to reflect the current scenario files). Solve status `max_iter` (50 iterations); validation FAIL.

## What was built (mode: create-new — no existing scenarios in the repo)

**Constraint math** (RTN position `r=[R,T,N]`, target at origin; `half_c = 29.5°`, `gate_c = 61 m`):
- `cone_viol = sqrt(R²+N²) − tan(half_c)·T` (positive outside the cone, and when behind the target)
- `gate_w = clip(gate_c − ‖r‖, 0, 3 m)/3 m` (smooth gate ramp)
- **`h = gate_w · max(0, cone_viol)` — feasible when `h ≤ 0`**, i.e. *outside* the forbidden cap {range ≤ 61 m ∧ outside the 29.5° cone}. Zero outside the gate ball (free swing-around) and at the target (docking allowed).

Non-convex `row_func` (the forbidden cap is a non-convex set; a convex form cannot express a range-based gate), trigger `always`, enforced at nodes + coasts.

**Parameters** (`case_params.json`): `camera_axis=+T`, `camera_half_angle_deg=30.0`, `camera_range_gate_m=60.0`, `constraint_margin_deg=0.5`, `constraint_range_margin_m=1.0`, `constraint_gate_ramp_m=3.0`, `initial_state_roe=[0,−100,0,0,0,0]` (default, kept), `default_final_state_roe=[0,0,0,0,0,0]`.

**Assumptions (stated, not asked):**
- "Forward-facing … ahead of the target" → camera axis **+T** (direction of target velocity).
- "from around 60 m in" → **range gate at 60 m** (constraint active while range ≤ 60 m), not a time window; "around" permits the 1 m constraint margin.
- "until docking" → scenario ends **docked at the target** (`[0,0,0,0,0,0]`, not the pass-by default).
- Margins chosen before running: constraint enforced at 29.5°/61 m (soft-enforcement margin, per the skill's tightening guidance); check/plots at the requested 30°/60 m with **tol = 1 cm**; the 3 m ramp width is an implementation detail of the soft enforcement.

## Final run's checks (all, as printed)

| check | result | value | limit | worst step |
|---|---|---|---|---|
| `camera_fov_keep_in` (counts) | **FAIL** | 37.5334 m | 0 (tol 0.01) | 4 |
| `scenario_keep_out` (counts) | **FAIL** | 1.852 m | 5 (tol 0.001) | 32 |
| `docks_at_end_not_early` (counts) | PASS | 0 nodes | 0 | — |
| `camera_fov_keep_in_coast` (info) | FAIL | 56.383 m | 0 | interval 3→4 |
| `camera_fov_keep_in_between_nodes` (info) | FAIL | 54.371 | 0 (tol 1e-3) | interval 3 |
| `scenario_keep_out_between_nodes` (info) | FAIL | 3.203 | 0 (tol 1e-3) | interval 47 |

Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/camera_fov_keep_in-runs-camera_fov_keep_in__params-2b909686bc-1/dashboard.html` (badged as final).

## Why it failed — diagnosis (one `--diagnose` run, then stopped per the
```

`constraint_candidate_template_camera_fov_keep_in.py`:

```python
"""Scenario SCP file: camera-FOV keep-in constraint.

Requirement: the chaser must stay in view of the target's forward-facing camera, a cone of
30 deg half-angle around the along-track axis ahead of the target (+T), from when the chaser
is within 60 m of the target until docking.

Math (RTN position r = psi[t] @ s[t], target at the origin):
    range_m   = ||r||
    off       = sqrt(R^2 + N^2)                       distance from the +T axis
    axis      = T                                     distance along +T (negative behind target)
    cone_viol = off - tan(half_c) * axis              > 0 outside the cone (and when behind)
    gate_w    = clip(gate_c - range_m, 0, delta) / delta   1 deep in the gate ball, 0 outside
    h         = gate_w * max(0, cone_viol)            > 0  <=>  range <= gate_c AND outside cone

h is zero outside the gate ball (so the approach and the swing-around from 100 m behind are
unrestricted, with zero gradient there) and ~zero at the target itself (docking is allowed).
The forbidden set {range <= gate, outside the cone} is a spherical cap behind/beside the
target and is non-convex, hence the non-convex row_func form.

The gate weight is a smooth ramp of width `constraint_gate_ramp_m` (delta) instead of a step
or an unbounded product weight: a step gate makes h discontinuous in value at the gate
boundary (0 outside, ~30 m inside), which breaks the SCP linearization (iterations rejected,
trust region collapses); an unbounded product weight (gate_c - range) makes the gradient
radially dominant near the gate, so the solver slides the chaser out of the ball and back in
instead of bending the approach into the cone. With the ramp, deep in the gate ball
(range <= gate_c - delta) h = max(0, cone_viol): a single relu of a smooth position function
(units: m) whose gradient points directly into the cone.

The constraint is enforced slightly stricter than requested (half_c = 30 - margin deg,
gate_c = 60 + margin m) because non-convex constraints are enforced softly with slack; the
validation checks the requested 30 deg / 60 m values.
"""
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP

_RTN_AXIS_INDEX = {"R": 0, "T": 1, "N": 2}


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        axis = str(p["camera_axis"]).strip()
        if axis not in ("+R", "-R", "+T", "-T", "+N", "-N"):
            raise ValueError(f"camera_axis must be one of +R/-R/+T/-T/+N/-N, got {axis!r}")
        ax_idx = _RTN_AXIS_INDEX[axis[-1]]
        sign = 1.0 if axis[0] == "+" else -1.0
        off_axes = [i for i in range(3) if i != ax_idx]

        gate_c = float(p["camera_range_gate_m"]) + float(p.get("constraint_range_margin_m", 0.0))
        ramp = float(p.get("constraint_gate_ramp_m", 3.0))
        half_c = float(p["camera_half_angle_deg"]) - float(p.get("constraint_margin_deg", 0.0))
        tan_half = float(np.tan(np.deg2rad(half_c)))

        def row_func(z_row, psi_row):
            r = psi_row @ z_row[:self.nx]                  # RTN state; r[:3] = position [R, T, N]
            range_m = jnp.sqrt(jnp.sum(r[:3] ** 2) + 1e-8)
            off = jnp.sqrt(r[off_axes[0]] ** 2 + r[off_axes[1]] ** 2 + 1e-8)
            cone_viol = off - tan_half * (sign * r[ax_idx])
            gate_w = jnp.clip(gate_c - range_m, 0.0, ramp) / ramp
            return gate_w * jnp.maximum(0.0, cone_viol)

        return [
            {
                "type": "non-convex",
                "label": "camera_fov_keep_in",
                "trigger_condition": {"type": "always"},
                "row_func": row_func,
                "tol": 1e-3,  # h is in meters (cone depth); 1 mm for the between-nodes info check
            }
        ]

```

`validation_camera_fov_keep_in.py`:

```python
"""Validation for this scenario: camera-FOV keep-in check.

Checked quantity (same as the constraint, at the requested values): the cone-surface margin
    margin = sqrt(R^2 + N^2) - tan(30 deg) * T      [m]
must be <= 0 (inside the 30 deg half-angle cone around +T) at every node whose range to the
target is <= 60 m, i.e. from when the chaser comes within 60 m until docking.
Tolerance 1 cm (unit-appropriate for a metric in meters), chosen before running.
A second, informational check applies the same metric to the 50x-sampled coast between nodes.
"""
import numpy as np

from validation_tools import make_check, threshold_check

_TOL_M = 0.01  # 1 cm, fixed before seeing results

_RTN_AXIS_INDEX = {"R": 0, "T": 1, "N": 2}


def _cone_margin(pos, p):
    """Cone-surface margin in m: > 0 when off-axis beyond half-angle or behind the target."""
    axis = str(p["camera_axis"]).strip()
    ax_idx = _RTN_AXIS_INDEX[axis[-1]]
    sign = 1.0 if axis[0] == "+" else -1.0
    off_axes = [i for i in range(3) if i != ax_idx]
    off = np.sqrt(pos[:, off_axes[0]] ** 2 + pos[:, off_axes[1]] ** 2)
    tan_half = np.tan(np.deg2rad(float(p["camera_half_angle_deg"])))
    return off - tan_half * (sign * pos[:, ax_idx])


def run_all_validations(ctx):
    p = ctx.params
    gate = float(p["camera_range_gate_m"])

    range_m = np.linalg.norm(ctx.pos, axis=1)
    active = range_m <= gate
    checks = [
        threshold_check(
            "camera_fov_keep_in", _cone_margin(ctx.pos, p), 0.0,
            kind="max", tol=_TOL_M, active=active, units="m",
            detail=(f"sqrt(R^2+N^2) - tan({float(p['camera_half_angle_deg']):g} deg)*T <= 0 "
                    f"at every node with range <= {gate:g} m"),
        )
    ]

    # Informational: same metric on the 50x-sampled coast between nodes. The worst coast
    # sample index is mapped back to its node interval so the reported worst_index is in
    # node space (the runner's summary indexes node times by it).
    coast_range = np.linalg.norm(ctx.coast_pos, axis=1)
    coast_idx = np.flatnonzero(coast_range <= gate)
    if coast_idx.size:
        m_c = _cone_margin(ctx.coast_pos, p)[coast_idx]
        worst_sample = int(coast_idx[int(np.argmax(m_c))])
        worst_margin = float(m_c.max())
        checks.append(
            make_check(
                "camera_fov_keep_in_coast", worst_margin <= 0.0 + _TOL_M,
                value=worst_margin, limit=0.0, tol=_TOL_M, worst_index=worst_sample // 50,
                units="m", informational=True,
                detail=(f"worst coast sample {worst_sample} (interval {worst_sample // 50} -> "
                        f"{worst_sample // 50 + 1}) with range <= {gate:g} m; reported, not counted"),
            )
        )
    else:
        checks.append(
            make_check(
                "camera_fov_keep_in_coast", True, limit=0.0, tol=_TOL_M, units="m", informational=True,
                detail=f"no coast samples with range <= {gate:g} m",
            )
        )
    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser must dock with the target, with at least 31 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 4 nodes

Agent's final message:

```


`final_run.json` points to the run I quote, and all scenario files predate it. Everything is in order — here is the final report.

---

# Final report — `dock_burn_spacing_31min` (batch task)

## Bottom line
The scenario was created per the skill (`create-new`, from templates) and was run, fixed twice, diagnosed, and its last run is marked final. **The final run FAILS** on the requested constraint: the solver's returned trajectory violates the 31-minute burn spacing at the 1e-6 m/s noise floor. The diagnosis shows this is not a scenario-design or feasibility error — the requirement is feasible, but the runtime's min-fuel SCP solver returns trajectories full of small scattered impulses in **both** cases: with my constraint and even without any scenario constraint at all. Per the skill's stop-and-report rule, I ran `--diagnose` once and stop here with the diagnosis and options.

## What was built
Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/dock_burn_spacing_31min/`
- `constraint_candidate_template_dock_burn_spacing_31min.py` — non-convex constraint `burn_spacing_31min`
- `validation_dock_burn_spacing_31min.py` — checks `burn_spacing_31min`, `docked_at_target`
- `plotting_...py`, `plot_config_...py`, `case_params.json`, `README.md`

**Constraint math (non-convex, soft).** "At most one burn in any 31-min window" is a cardinality constraint on the impulse sequence. Node `t` is active iff the current SCP reference burns (‖a‖ > 1e-6 m/s) within `burn_spacing_enforce_sec` = 1861 s of `t`; active rows enforce `sqrt(‖a_t‖² + 1e-12) − 1e-6 ≤ 0` (drives that node's impulse below the noise floor; the 1e-12 under the root keeps the JAX gradient finite at zero and is negligible for real impulses). `coast: False` (burns only happen at nodes). The enforced gap is the requested 1860 s + a stated 1 s margin; the validator checks 1860 s with a 0.01 s float tolerance.

**Parameters and assumptions (defaults chosen, none asked):**
- `initial_state_roe = [0, −100, 0, 0, 0, 0]` (default kept, per skill)
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — changed from the pass-by default to the target itself because the scenario's intent is to dock (stated in README/summary)
- `burn_threshold_mps = 1e-6` in both constraint and validator (the skill's noise-floor rule for burn-related constraints)
- `scenario_koz_*` left at **defaults** (5 m until 80 %). I briefly tried `scenario_koz_until_frac = 0.6` during a fix round, reverted it: the skill/API allows changing those parameters only when the prompt explicitly asks, and this prompt does not.

## Final run (marked final, reflects current files)
- Folder: `runs/dock_burn_spacing_31min__params-8889d6a7a6/3` (confirmed via `final_run.json`)
- Solve: `max_w` (44 iterations — AL weight hit its 1e6 cap)
- Checks, as printed:
  - `[FAIL] burn_spacing_31min`: worst gap **371.928 s** at step 23 (limit 1860, tol 0.01) — **73 burns** above the 1e-6 m/s floor (a near-uniform scatter of ~2.3e-4 m/s on almost every n
```

`constraint_candidate_template_dock_burn_spacing_31min.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser docks with the target (terminal state = target, set in
case_params.json) and at least 31 minutes separate any two burns.

A "burn" is any impulse above the solver noise floor `burn_threshold_mps`
(1e-6 m/s) - the same threshold the validator uses.

The spacing constraint "at most one burn in any 31-minute window" is a
combinatorial cardinality constraint on the impulse sequence, so it is
non-convex and enforced softly (slack, re-linearized every SCP iteration):

  - trigger: node t is active whenever the current SCP reference (z_ref) already
    burns (||a|| > burn_threshold_mps) at another node within
    `burn_spacing_enforce_sec` of t, in either time direction;
  - row_func:  sqrt(||a_t||^2 + 1e-12) - burn_threshold_mps  (<= 0  <=>  a_t is
    below the burn threshold; the tiny epsilon inside the root keeps the JAX
    gradient finite at a_t = 0, as in the API's non-convex example).

An active node therefore cannot carry a burn: its impulse is driven down to the
noise floor and the delta-v it was meant to carry is re-planned by the dynamics
and terminal (docking) constraints at a node at least `burn_spacing_enforce_sec`
away from any other burn. The enforced gap (1861 s) exceeds the requested
31 minutes (1860 s) by a stated 1 s margin, so every surviving pair of burns is
strictly more than 31 minutes apart.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        burn_eps = float(p.get("burn_threshold_mps", 1e-6))
        enforce_gap = float(p.get("burn_spacing_enforce_sec", 1861.0))

        def spacing_trigger(t, z_ref, tvec_sec):
            """Node t is active iff the reference trajectory burns (above the noise
            floor) at another node within the enforced gap, either direction."""
            if z_ref is None:
                return False
            z = np.asarray(z_ref, dtype=float)
            tv = np.asarray(tvec_sec, dtype=float)
            i = int(t)
            if z.ndim != 2 or z.shape[0] != tv.size or i < 0 or i >= tv.size:
                return False
            dv = np.linalg.norm(z[:, self.nx:self.nx + self.nu], axis=1)
            burn = dv > burn_eps
            burn[i] = False  # a node is never "close to itself"
            dt = np.abs(tv - tv[i])
            return bool(np.any(burn & (dt < enforce_gap)))

        return [{
            "type": "non-convex",
            "label": "burn_spacing_31min",
            "trigger_condition": spacing_trigger,
            "row_func": lambda z_row, psi_row: (
                jnp.sqrt(jnp.sum(z_row[self.nx:self.nx + self.nu] ** 2) + 1e-12) - burn_eps
            ),
            # Burns only happen at nodes (the action is zero on the coast between
            # them), so there is nothing to enforce between nodes.
            "coast": False,
            "inactive_con_value": -1.0,
        }]

```

`validation_dock_burn_spacing_31min.py`:

```python
"""Validation for this scenario: one check per requested constraint.

  burn_spacing_31min : any two burns (impulses above the burn_threshold_mps noise
                       floor - every such impulse is a burn and is listed in the
                       check detail) must be at least burn_spacing_sec apart.
  docked_at_target   : the chaser must end at the target (final range <= 1 cm).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    eps = float(p.get("burn_threshold_mps", 1e-6))
    gap_req = float(p.get("burn_spacing_sec", 1860.0))
    tol = float(p.get("min_gap_tol_sec", 0.01))

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    burn_idx = np.flatnonzero(dv > eps)
    burn_list = (", ".join(f"node {int(i)} at t={tvec[i]:.0f} s with {dv[i]:.3e} m/s"
                           for i in burn_idx) if burn_idx.size else "none")
    detail = (f"{burn_idx.size} burn(s) above the {eps:g} m/s noise floor: {burn_list}; "
              f"required gap {gap_req:.0f} s between any two burns")

    if burn_idx.size < 2:
        checks.append(make_check("burn_spacing_31min", True, value=None, limit=gap_req,
                                 tol=tol, units="s",
                                 detail=detail + " - fewer than two burns, spacing trivially met"))
    else:
        order = burn_idx[np.argsort(tvec[burn_idx])]
        gaps = np.diff(tvec[order])
        k = int(np.argmin(gaps))
        i0, i1 = int(order[k]), int(order[k + 1])
        worst = float(gaps[k])
        checks.append(make_check(
            "burn_spacing_31min", worst >= gap_req - tol,
            value=worst, limit=gap_req, tol=tol, worst_index=i0, units="s",
            detail=detail + f" - tightest gap {worst:.2f} s between node {i0} and node {i1}"))

    # Docking: final node must be at the target (1 cm, same definition the runner's
    # automatic early-docking check uses).
    final_range = float(np.linalg.norm(np.asarray(ctx.pos, dtype=float)[-1]))
    checks.append(make_check(
        "docked_at_target", final_range <= 0.01 + 1e-3,
        value=final_range, limit=0.01, tol=1e-3, worst_index=int(ctx.n_time - 1), units="m",
        detail=f"chaser must dock: final range to the target {final_range:.3e} m (limit 1 cm)"))

    return checks

```

## Run 4

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


The run is complete and verified. Here's the final summary.

## Result: PASS — docking trajectory with no backing away after 60 m

**Scenario:** `docking_no_back_60m` — mode `create-new`, built from the skill templates at
`OCP Gen Results/rpod-constraint-integration/scenarios/docking_no_back_60m/`
(`constraint_candidate_template_docking_no_back_60m.py`, `validation_docking_no_back_60m.py`, `plotting_docking_no_back_60m.py`, `plot_config_docking_no_back_60m.py`, `case_params.json`, `README.md`).

**Solve:** `optimal` in 35 SCP iterations; validation **PASS**; errors: none.
Run folder: `…/scenarios/docking_no_back_60m/runs/docking_no_back_60m__params-914a9700f7/1/` (dashboard + 11 figures).

### How the requirement was enforced
- `r_k = ||psi[k] s[k]||` (RTN position norm); dynamics give `r_{k+1} = ||A_k s_k + B_k a_k||` with `A_k = psi[k+1] stm[k]`, `B_k = A_k cim[k]`, so the pair condition depends only on the node-k row `(s_k, a_k)` — supplied as a soft non-convex `func`/`jac` (verified against finite differences before the run; the `row_func` form can only see one node).
- Per-pair violation `max(0, r_{k+1} − r_k)·w(r_k)`, gate `w` fully on for `r_k ≤ 60 m`, off for `r_k ≥ 62 m` (2 m smoothstep band). No coast enforcement: the requirement is node-to-node.

### Verified from the saved trajectory (independent re-check)
- First node within 60 m: **step 56** (55.12 m); all 18 node pairs after that have max step-increase **3.1e-8 m** (limit 0, tol 1 mm) — 17 strictly decreasing; the last "pair" is 0→0 m (holding at the target, not backing away).
- Docked at end: `|final ROE| = 3.0e-6 m`, `|final vel| = 3.7e-10` — and `docks_at_end_not_early` passes (no early arrival at the target).
- Scenario keep-out (≥ 5 m until step 59): min range 52.6 m. Total Δv 0.0164 m/s over 26 burns.
- Informational coast check: max between-node range increase 1.5 cm (free flight, as expected).

### Assumptions/decisions made (stated per the batch-run rules)
- **Label** `docking_no_back_60m` (none was provided).
- **Initial state:** default `[0, -100, 0, 0, 0, 0]` kept. **Final state:** `[0, 0, 0, 0, 0, 0]` — docking intent, set explicitly as the skill directs.
- **"Decreases" = non-increasing** (`r_{k+1} ≤ r_k`), the closed form of the requirement; the gate is applied at nodes with hard radius 60 m in validation.
- **Gate band 2 m** (60→62 m smoothstep) and **check tolerance 1 mm**, chosen once a priori (band ≪ 60 m; tolerance far below any meaningful backing-away distance, far above solver slack tolerance).
- Gate radius/width/tolerance are parameterized in `case_params.json` (`gate_radius_m`, `gate_width_m`, `check_tol_m`), not hardcoded.
```

`constraint_candidate_template_docking_no_back_60m.py`:

```python
"""Scenario SCP file: docking with no backing away after the chaser comes within 60 m.

Requirement: the chaser docks at the target, and once its range to the target first drops
to 60 m or less it never backs away again: the range is non-increasing from each node to
the next.

Math (RTN terms). Let r_k = ||psi[k] @ s[k]|| be the range at node k. The dynamics
s[k+1] = stm[k] @ (s[k] + cim[k] @ a[k]) give

    r_{k+1} = ||A_k @ s[k] + B_k @ a[k]||,   A_k = psi[k+1] @ stm[k],  B_k = A_k @ cim[k],

so the pair condition r_{k+1} <= r_k (whenever r_k <= 60 m) depends only on the node-k row
(s[k], a[k]) and fixed dynamics constants. It is non-convex (difference of two Euclidean
norms) and is given to the runtime as func + jac over the node rows: the row_func form can
see a single node's state, while this constraint spans the pair (k, k+1). The requirement
is a node-to-node property, so nothing is enforced along the coasts between nodes (no
coast constraint is added for this candidate). The per-pair violation is

    v_k = max(0, r_{k+1} - r_k) * w(r_k),  w = 1 for r_k <= 60 m, 0 for r_k >= 62 m,
    smoothstep in between (smooth band width = gate_width_m).

Enforced softly by SCP (slack + penalty); the last node row is inactive (no next node).
"""
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        psi = np.asarray(self.psi, dtype=float)   # (n, 6, 6) ROE -> RTN at each node
        stm = np.asarray(self.stm, dtype=float)   # (n-1, 6, 6)
        cim = np.asarray(self.cim, dtype=float)   # (n, 6, 3)
        # A_k = psi[k+1] @ stm[k] maps the pre-burn ROE state at node k to the RTN state at
        # node k+1; B_k = A_k @ cim[k] maps the burn at node k the same way.
        A = psi[1:] @ stm
        B = np.einsum("kij,kjl->kil", A, cim[: n - 1])

        r_in = float(p.get("gate_radius_m", 60.0))
        r_out = r_in + max(float(p.get("gate_width_m", 2.0)), 0.1)
        eps = 1e-12

        def _unit6(pos3, r):
            """6-vector with the RTN position unit vector in the first 3 components."""
            u6 = np.zeros((r.size, 6))
            m = r > eps
            u6[m, :3] = pos3[m] / r[m, None]
            return u6

        def _ranges(Z):
            s = Z[:, : self.nx]
            a = Z[:, self.nx:]
            p = np.einsum("kij,kj->ki", psi, s)
            r = np.linalg.norm(p, axis=1)
            p_next = np.einsum("kij,kj->ki", A, s[:-1]) + np.einsum("kij,kj->ki", B, a[:-1])
            r_next = np.linalg.norm(p_next, axis=1)
            return p[:, :3], r, p_next[:, :3], r_next

        def _gate(r_prev):
            t = np.clip((r_out - r_prev) / (r_out - r_in), 0.0, 1.0)
            w = t * t * (3.0 - 2.0 * t)
            dwdr = -(6.0 * t * (1.0 - t)) / (r_out - r_in)
            return w, dwdr

        def func(Z):
            Z = np.asarray(Z, dtype=float)
            _, r, _, r_next = _ranges(Z)
            m = r_next - r[:-1]
            w, _ = _gate(r[:-1])
            out = np.full(n, -1.0, dtype=np.float32)  # last row: no next node, inactive
            out[:-1] = np.where(m > 0.0, m, 0.0) * w
            return out

        def jac(Z):
            Z = np.asarray(Z, dtype=float)
            pos, r, pos_next, r_next = _ranges(Z)
            m = r_next - r[:-1]
            w, dwdr = _gate(r[:-1])
            u = _unit6(pos[:-1], r[:-1])
            u_next = _unit6(pos_next, r_next)
            dr_ds = np.einsum("kij,kj->ki", psi[:-1], u)
            dr_next_ds = np.einsum("kij,kj->ki", A, u_next)
            dr_next_da = np.einsum("kij,ki->kj", B, u_next)
            active = (m > 0.0)[:, None]
            d_ds = np.where(active, w[:, None] * (dr_next_ds - dr_ds) + m[:, None] * dwdr[:, None] * dr_ds, 0.0)
            d_da = np.where(active, w[:, None] * dr_next_da, 0.0)
            out = np.zeros((n, self.nx + self.nu), dtype=np.float32)
            out[:-1, : self.nx] = d_ds
            out[:-1, self.nx:] = d_da
            return out

        return [
            {
                "type": "non-convex",
                "label": "no_backing_away_after_60m",
                "trigger_condition": "always",
                "func": func,
                "jac": jac,
                "inactive_con_value": -1.0,
            }
        ]

```

`validation_docking_no_back_60m.py`:

```python
"""Validation for the docking-no-backing-away scenario.

The requirement is a node-to-node property: once the chaser's range to the target first
drops to the gate radius (60 m), the range must not increase between consecutive nodes.
The counted check judges the requirement at the nodes with a hard 60 m gate; the coast
between nodes is free flight, so its behaviour is reported as informational only.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    r = np.linalg.norm(np.asarray(ctx.pos, dtype=float), axis=1)
    r_gate = float(p.get("gate_radius_m", 60.0))
    tol = float(p.get("check_tol_m", 1e-3))

    # Node-to-node range difference d_k = r[k+1] - r[k]; the requirement applies to every
    # pair whose first node is already inside the gate radius.
    d = r[1:] - r[:-1]
    active = r[:-1] <= r_gate
    entry = int(np.argmax(active)) if active.any() else None
    detail = (
        f"range to target must not increase between consecutive nodes once the chaser is within "
        f"{r_gate:g} m of the target: checked at nodes, d_k = r[k+1] - r[k] <= {tol:g} m for every "
        f"k with r[k] <= {r_gate:g} m"
    )
    if entry is not None:
        detail += f"; first node inside {r_gate:g} m: step {entry}"
    else:
        detail += "; the chaser never came within the gate radius"
    checks = [
        threshold_check("no_backing_away_after_60m", d, 0.0, kind="max", tol=tol,
                        active=active, units="m", detail=detail),
    ]

    # Informational: largest range increase between consecutive coast samples (free flight)
    # on intervals that start inside the gate radius.
    cr = np.linalg.norm(np.asarray(ctx.coast_pos, dtype=float), axis=1)
    inc = cr[1:] - cr[:-1]
    interval = np.arange(inc.size) // 50  # samples 50*k .. 50*(k+1) belong to interval k
    sel = active[interval]
    if sel.any():
        sel_idx = np.flatnonzero(sel)
        worst = float(inc[sel].max())
        k = int(interval[sel_idx[int(np.argmax(inc[sel]))]])
    else:
        worst, k = None, None
    checks.append(make_check(
        "no_backing_away_between_nodes",
        True if worst is None else worst <= tol,
        value=worst, limit=0.0, tol=tol, worst_index=k, units="m",
        detail="informational, not counted in PASS/FAIL: largest range increase between consecutive "
               "coast samples on intervals starting inside the gate radius (the requirement is "
               "node-to-node; the coast is free flight)",
        informational=True,
    ))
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


Everything is verified. The task is complete — here is the report.

## Summary: `monotonic_dock` — **PASS** (final run marked)

**Requirement.** Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

**Mode / label.** `create-new` (no scenarios existed in this repository), label `monotonic_dock`, built from `templates/` under `OCP Gen Results/rpod-constraint-integration/scenarios/monotonic_dock/`.

### Constraint math
In RTN (target at origin), with **r**=(R,T,N), **v**=(Ṙ,Ṫ,Ṅ), range ρ=‖**r**‖: since d/dt(ρ²)=2 **r**·**v**, "range only decreases" ⟺ **r·v ≤ 0**. Enforced as a **non-convex** `row_func` (r·v is bilinear in state):

`h(z,ψ) = where( ρ(z)² ≤ 50.05²,  r(z)·v(z),  −1.0 )` — violated when positive; activation is state-based (zero gradient outside the sphere), so it binds from the first 50 m crossing onward with no fixed time window. The runtime additionally enforces the same row_func at 49 coast samples per node interval, so the range cannot rise between nodes. (The pairwise form range(t+1) ≤ range(t) is not expressible in a single-row `row_func`, which is why the differential form is used; both coincide for a continuous trajectory.)

### Parameters & states
- `range_entry_m = 50.0` (from the prompt), `entry_margin_m = 0.05` (soft-enforcement margin, mirroring the runtime's own keep-out margin; checks stay at 50 m)
- `initial_state_roe = [0,−100,0,0,0,0]` — **strict default kept** (no start given in the prompt)
- `default_final_state_roe = [0,0,0,0,0,0]` — **changed from the default pass-by** because the prompt is a docking task
- Scenario-wide keep-out left at runtime defaults (5 m until 80%); no conflicts
- Tolerances fixed up front: 1 cm for range monotonicity (≈0.02% of the boundary, ~10× below any real outward drift per 372 s node), 0.01 m²/s for r·v

### Final run
- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/monotonic_dock/runs/monotonic_dock__params-0bd8592e66/2` (confirmed via `final_run.json`; run 1 kept in history)
- **Solve:** `optimal` (3 SCP iterations)
- **Checks (all as printed):**

| Check | Result |
|---|---|
| `range_monotonic_after_entry` (counted) | ok — worst **−7.6e-10 m** at step 74 (limit 0, tol 0.01); first within 50 m at node 37 |
| `radial_inward_after_entry` (counted) | ok — worst **2.54e-9 m²/s** at step 73 (limit 0, tol 0.01) |
| `range_monotonic_after_entry_coast` (info) | ok — worst 1.7e-8 m |
| `range_decreasing_after_entry_between_nodes` (info) | ok — worst −1.2e-16 |
| `scenario_keep_out` (counted, auto) | ok — worst **17.45 m** at step 59 (limit 5 m) |
| `scenario_keep_out_between_nodes` (info) | ok — worst −12.44 |
| `docks_at_end_not_early` (counted, auto) | ok — 0 early-docked nodes |

**Trajectory** (verified numerically from `trajectory.npz`): starts 100 m behind along −T; first 50 m crossing at node 37 (t = 13 761 s, 2.5 orbits); range then strictly non-increasing (max increase −7.6e-10 m) to 0 at node 74; 10 sma
```

`constraint_candidate_template_monotonic_dock.py`:

```python
"""Scenario SCP file: monotonic_dock — dock with the target; after the first 50 m entry the
range to the target must only decrease, until contact.

Requirement: "Dock with the target. Once the chaser is within 50 m, its range to the target
must only decrease until contact."

Constraint (non-convex, RTN frame, target at the origin):
    r = (R, T, N),  v = (Rdot, Tdot, Ndot),  range rho = ||r||
    d/dt(rho^2) = 2 * r.v    =>    range non-increasing   <=>   r.v <= 0   (for rho > 0;
    at contact rho = 0 the term is 0 automatically).
The constraint is active where rho <= range_entry_m + entry_margin_m (50.0 + 0.05 m). The
small margin compensates the soft (slack) enforcement of non-convex constraints, mirroring
the runtime's own scenario_koz_margin_m; the validation checks stay at the requested 50 m.
Activation is state-based (inside the 50 m sphere), so the constraint is idle while the
chaser is still outside and starts binding at the first 50 m crossing. The runtime also
enforces the same row_func at 49 coast samples between nodes, so the range cannot rise
between nodes either.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        entry = float(p.get("range_entry_m", 50.0)) + float(p.get("entry_margin_m", 0.05))
        nx = self.nx
        entry_sq = entry * entry

        def range_decreasing_row(z_row, psi_row):
            # z_row = [state (6) | action (3)]; psi_row @ z_row[:6] = RTN state.
            rtn = psi_row @ z_row[:nx]
            pos = rtn[:3]
            vel = rtn[3:]
            radial = jnp.sum(pos * vel)  # = 0.5 * d/dt ||pos||^2, in m^2/s
            # positive value = violated (range locally increasing inside the entry sphere);
            # -1.0 (with zero gradient) where the chaser is outside the entry sphere.
            return jnp.where(jnp.sum(pos * pos) <= entry_sq, radial, -1.0)

        return [{
            "type": "non-convex",
            "label": "range_decreasing_after_entry",
            # "always": the state-based activation lives in the row_func, so the runtime's
            # between-nodes (coast) enforcement applies to every interval and is itself
            # state-based at each coast sample.
            "trigger_condition": "always",
            "row_func": range_decreasing_row,
        }]

```

`validation_monotonic_dock.py`:

```python
"""Validation for monotonic_dock: dock with the target, and once the chaser is within
range_entry_m (50 m) its range to the target must only decrease until contact.

Checks (RTN quantities, same frame and quantity as the constraint):
  1. range_monotonic_after_entry        (counted)  - the literal requirement: at the nodes,
     the node-to-node range increase after the first node within 50 m is <= TOL_MONO.
  2. radial_inward_after_entry          (counted)  - the enforced quantity: r.v <= TOL_RADIAL
     at every node with range <= 50 m (r.v = 0.5 d(range^2)/dt; <= 0 means range not
     increasing).
  3. range_monotonic_after_entry_coast  (informational) - the same node-to-node monotonicity
     on the fine coast timeline (50 samples per node interval).

Tolerances (fixed up front, unit-appropriate, not retuned to results):
  TOL_MONO_M   = 0.01 m      ~0.02% of the 50 m boundary; a sustained outward radial
                             velocity of ~0.03 mm/s already increases the range ~1 cm per
                             372 s node, so any real increase is caught ~10x over.
  TOL_RADIAL   = 0.01 m^2/s  allows at most ~0.2 mm/s outward radial velocity at 50 m and
                             ~2 mm/s at 5 m; far below approach speeds, above solver noise.
"""
import numpy as np

from validation_tools import make_check

TOL_MONO_M = 0.01
TOL_RADIAL_M2S = 0.01


def _first_within(ranges, threshold):
    """First index with range <= threshold, or None."""
    idx = np.flatnonzero(np.asarray(ranges) <= threshold)
    return int(idx[0]) if idx.size else None


def run_all_validations(ctx):
    p = ctx.params
    entry_m = float(p.get("range_entry_m", 50.0))

    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    n = int(ctx.n_time)
    rng = np.linalg.norm(pos, axis=1)
    radial = np.einsum("ij,ij->i", pos, vel)  # r.v at the (pre-burn) nodes, as in the constraint

    checks = []

    # 1. Literal requirement: node range non-increasing from first 50 m entry to contact.
    e = _first_within(rng, entry_m)
    if e is None:
        checks.append(make_check(
            "range_monotonic_after_entry", False, value=float(rng.min()), limit=entry_m, tol=0.0,
            units="m",
            detail="no node ever reached the 50 m entry threshold; a docking trajectory must cross it"))
    else:
        inc = rng[e + 1:] - rng[e:-1]  # range increase at nodes e+1 .. n-1
        if inc.size == 0:
            checks.append(make_check(
                "range_monotonic_after_entry", True, value=0.0, limit=0.0, tol=TOL_MONO_M,
                worst_index=e, units="m",
                detail=f"first within {entry_m:g} m at the final node (docking); nothing to check after it"))
        else:
            k = int(e + 1 + int(np.argmax(inc)))
            worst = float(inc.max())
            checks.append(make_check(
                "range_monotonic_after_entry", worst <= TOL_MONO_M, value=worst, limit=0.0,
                tol=TOL_MONO_M, worst_index=k, units="m",
                detail=(f"range first within {entry_m:g} m at node {e}; largest node-to-node increase "
                        f"after entry must be <= 0 (tol {TOL_MONO_M:g} m)")))

    # 2. Enforced quantity: r.v <= 0 at the nodes inside the requested 50 m sphere.
    active = np.flatnonzero(rng <= entry_m)
    if active.size == 0:
        checks.append(make_check(
            "radial_inward_after_entry", True, limit=0.0, tol=TOL_RADIAL_M2S, units="m^2/s",
            detail="no node inside the 50 m entry threshold"))
    else:
        k = int(active[int(np.argmax(radial[active]))])
        worst = float(radial[active].max())
        checks.append(make_check(
            "radial_inward_after_entry", worst <= TOL_RADIAL_M2S, value=worst, limit=0.0,
            tol=TOL_RADIAL_M2S, worst_index=k, units="m^2/s",
            detail="r.v = 0.5 d(range^2)/dt at nodes with range <= 50 m; <= 0 means the range is not increasing"))

    # 3. Informational: same monotonicity on the fine coast timeline (position is continuous
    #    through the impulsive burns, so node and coast samples form one ordered path).
    cpos = np.asarray(ctx.coast_pos, dtype=float)
    crng = np.linalg.norm(cpos, axis=1)
    ec = _first_within(crng, entry_m)
    if ec is None or ec >= crng.shape[0] - 1:
        checks.append(make_check(
            "range_monotonic_after_entry_coast", True, limit=0.0, tol=TOL_MONO_M, units="m",
            detail="no coast sample (before the end) inside the 50 m entry threshold", informational=True))
    else:
        cinc = crng[ec + 1:] - crng[ec:-1]
        ck = int(ec + 1 + int(np.argmax(cinc)))
        cw = float(cinc.max())
        # worst_index is a node index for the runner's summary; a coast sample index is
        # reported in the detail text instead.
        checks.append(make_check(
            "range_monotonic_after_entry_coast", cw <= TOL_MONO_M, value=cw, limit=0.0,
            tol=TOL_MONO_M, units="m",
            detail=("informational, not counted in PASS/FAIL: largest range increase between consecutive "
                    f"coast samples (50 per node interval) after the first 50 m entry; worst at coast "
                    f"sample {ck} (t = {float(np.asarray(ctx.coast_t)[ck]):.0f} s)"), informational=True))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying at least 5 m above the orbital plane (cross-track direction) during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


The scenario is complete. Final summary:

## Scenario created: `pass_above_plane_5m`

**Location:** `OCP Gen Results/rpod-constraint-integration/scenarios/pass_above_plane_5m/` (constraint candidate, validation, plotting, plot config, `case_params.json`, README — created from the skill templates)

**Requirement implemented:** the chaser passes the target (from 100 m behind to 100 m ahead along-track, skill default start/end states kept) while staying at least 5 m above the target's orbital plane in the cross-track (+N) direction during the middle third of the trajectory.

**Design decisions (stated assumptions):**
- **Middle third** = nodes **25–49 inclusive** of the 75-node, 5-orbit horizon — exactly one third of the nodes, and also the set of nodes whose times fall in [⅓, ⅔] of the horizon. Parameterized as `window_start_idx`/`window_end_idx`.
- **Constraint** (convex, hard): `N(t) = (psi[t] s[t])₂ ≥ min_cross_track_m (5 m)` at nodes 25–49. Staying in the half-space {N ≥ 5} is convex, so it's enforced exactly via a CVXPY constraint (no slack).
- **Validation:** `min_cross_track` (counted, same quantity/window as the constraint), `passes_target` (counted, T(25) < 0 and T(49) > 0), `cross_track_coast` (informational, between nodes), plus the auto scenario-wide 5 m keep-out.
- **Plots:** forbidden half-space N < 5 m in the position planes, shaded middle-third window in time plots, and a scenario-specific cross-track-altitude figure.

**Result — solve optimal (1 iter), validation PASS** (final run `runs/pass_above_plane_5m__min_cross_track_m-5__window_end_idx-49__window_start_idx-25/2`, marked in `final_run.json`; run 1 had a cosmetic bug in my validator's worst-index reporting, fixed and rerun):

| Check | Status | Detail |
|---|---|---|
| `min_cross_track` | PASS | worst **5.000 m** at node 49 (limit 5 m, tol 1 mm) |
| `passes_target` | PASS | T(25) = −32.5 m → T(49) = +45.3 m; T = 0 crossing at node 36, closest \|T\| = 3.34 m |
| `cross_track_coast` (info) | PASS | min N along coast inside window = **5.0000 m** |
| `scenario_keep_out` | PASS | min range 11.39 m ≥ 5 m (at node 36) |

**Trajectory behavior:** climbs from the in-plane start to N = 5 m at node 25, then flies exactly on the 5 m boundary (fuel-optimal, constraint active) across the whole middle third with ~2.5 mm/s maintenance burns, crosses the target at node 36 (11.4 m range), and from node 49 descends to the N = 0 pass-by end state. One honest caveat, documented in the README: the fuel-optimal descent begins right at the window edge, so at the strict time bound 2/3·tf (124 s after node 49) the continuous trajectory is ~4.45 m — that point is between nodes 49 and 50, outside the active window (node 50 is in the last third under both the node and time reading of the middle third), and constraints are judged at the nodes per the skill's convention.

**Artifacts:** `report.json` (final, all checks true), `trajectory.npz`, `solver_log.txt`, 11 figures in `figs/`, and the dashboard at 
```

`constraint_candidate_template_pass_above_plane_5m.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Scenario: pass_above_plane_5m
    The chaser passes the target (default start 100 m behind it along -T, default
    goal 100 m ahead along +T) and, during the middle third of the trajectory,
    stays at least 5 m above the target's orbital plane: its cross-track
    (N, orbit-normal) coordinate in the target-centred RTN frame is >= 5 m.

The optimization problem itself (variables, dynamics, control limit, terminal
state, trust regions, penalties) is built by ScenarioSCP. See
references/SCENARIO_API.md for what is available here and the constraint
candidate format.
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
        # Middle third of the trajectory: default nodes 25..49 of 75
        # (t in [1/3, 2/3] of the 5-orbit horizon), parameterized.
        start = int(p.get("window_start_idx", self.n_time // 3))
        end = int(p.get("window_end_idx", 2 * self.n_time // 3 - 1))
        min_n = float(p.get("min_cross_track_m", 5.0))

        return [
            {
                # "At least 5 m above the orbital plane" is the half-space
                # N >= min_n in the target-centred RTN frame. Staying inside a
                # half-space is convex, so the constraint is enforced exactly
                # at the nodes (no slack).
                "type": "convex",
                "label": "min_cross_track",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": start,
                    "end": end,
                    "end_inclusive": True,
                },
                # (psi[t] @ s[t]) is the RTN state [R, T, N, Rdot, Tdot, Ndot]
                # in m and m/s; index 2 is the cross-track (orbit-normal)
                # position in metres.
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[2] >= min_n],
            },
        ]

```

`validation_pass_above_plane_5m.py`:

```python
"""Validation for this scenario: one check per requested requirement.

Checks:
  1. min_cross_track (counted): the cross-track (N) position is at least
     `min_cross_track_m` metres above the orbital plane at every node of the
     middle-third window - the same quantity and window the constraint enforces.
  2. passes_target (counted): the chaser passes the target during the middle
     third, i.e. the along-track (T) position is negative at the window start
     and positive at the window end; T is continuous in between, so it crosses
     0 (the target's along-track plane) inside the window.
  3. cross_track_coast (informational): the minimum N along the coast between
     nodes inside the window. Constraints are judged at the nodes, so this
     does not count toward PASS/FAIL.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py);
the runner derives PASS/FAIL, prints failing checks, and writes them to
report.json and the dashboard.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    n_time = ctx.n_time
    start = int(p.get("window_start_idx", n_time // 3))
    end = int(p.get("window_end_idx", 2 * n_time // 3 - 1))
    min_n = float(p.get("min_cross_track_m", 5.0))
    tol = 1e-3  # m, chosen up front: the constraint is convex (enforced exactly), 1 mm covers solver numerics
    window = np.arange(start, end + 1)

    t_vals = ctx.pos[:, 1]  # along-track T [m]
    n_vals = ctx.pos[:, 2]  # cross-track N [m]

    # 1) Cross-track altitude >= min_n at every node of the middle third.
    checks.append(threshold_check(
        "min_cross_track", n_vals, min_n, kind="min", tol=tol, active=window, units="m",
        detail=f"cross-track N >= {min_n:g} m at every node of the middle third "
               f"(steps {start}-{end} inclusive)",
    ))

    # 2) The pass happens inside the middle-third window: T negative at the
    #    window start and positive at the window end (T is continuous between
    #    the nodes, so it crosses 0 in between).
    passes = bool(t_vals[start] < 0.0 and t_vals[end] > 0.0)
    k = int(np.argmin(np.abs(t_vals)))
    checks.append(make_check(
        "passes_target", passes, value=float(np.abs(t_vals[k])), limit=None, tol=None,
        worst_index=k, units="m",
        detail=f"along-track T crosses 0 inside the middle third "
               f"(T[{start}] = {t_vals[start]:g} m, T[{end}] = {t_vals[end]:g} m); "
               f"closest approach to the target's along-track plane: |T| = {np.abs(t_vals[k]):g} m at step {k}",
    ))

    # 3) Informational: N along the coast between nodes, inside the window.
    #    Same active span as the constraint (nodes `start`..`end` inclusive): the
    #    coast from node k to k+1 belongs to the window when both ends do, i.e.
    #    coast samples with t in [tvec[start], tvec[end]]. Coast samples are
    #    numbered 50*k .. 50*(k+1) for the coast from node k to node k+1, so the
    #    worst sample's interval index 50*k//50 = k is a valid node index.
    coast_mask = (ctx.coast_t >= ctx.tvec_sec[start]) & (ctx.coast_t <= ctx.tvec_sec[end])
    n_coast = ctx.coast_pos[:, 2][coast_mask]
    k_sample = int(np.flatnonzero(coast_mask)[int(np.argmin(n_coast))])
    k_node = k_sample // 50  # coast interval index = node index
    checks.append(make_check(
        "cross_track_coast", float(n_coast.min()) >= min_n - tol,
        value=float(n_coast.min()), limit=min_n, tol=tol,
        worst_index=k_node, units="m",
        detail="informational, not counted in PASS/FAIL: lowest cross-track N along the coast "
               "between nodes inside the middle-third window "
               f"(worst coast sample {k_sample} at t = {ctx.coast_t[k_sample]:.0f} s)",
        informational=True,
    ))

    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


The run is complete, verified, and marked final. Everything checks out:

- **Trajectory**: starts at T = −100 m (100 m behind), ends at exactly T = +50 m with zero relative velocity (R = N = 0)
- **Burns**: exactly two — node 0 (first window) and node 73 (last window), ~2 mm/s each, 3.9 mm/s total; middle coast (nodes 8–66) max |Δv| = 6.6e-13 m/s (pure solver noise)
- **Keep-out**: closest approach 6.04 m at node 50 (67.6% of horizon), inside the 5 m keep-out window (valid to 80%) but outside the 5 m radius

# Report

## Scenario: `ahead50_burn_ends` (mode: **create-new**)

**Requirement:** the chaser moves from ~100 m behind the target to a point 50 m ahead of it over the 5-orbit horizon, but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between.

## Constraint math

**`no_burn_middle`** — convex, enforced exactly (affine equality):

```
‖a[t]‖ = 0,   t = 8..66        (n_time = 75)
```

- First burn window (first 10%): nodes **0..7** — thrusters allowed
- Last burn window (last 10%): nodes **67..74** — thrusters allowed
- Middle coast: nodes **8..66** — delta-v exactly zero

Window edges are computed from `n_time` via `first_end = ceil(frac·n)−1`, `last_start = n − ceil(frac·n)` (8 nodes per window = the nodes lying within 10% of the horizon ends).

The "50 m ahead" end point is the scenario's terminal state (runtime-enforced), not a candidate constraint: `default_final_state_roe = [0, 50, 0, 0, 0, 0]` (+T, zero relative velocity).

## Parameters and defaults

| key | value |
|---|---|
| `initial_state_roe` | `[0, -100, 0, 0, 0, 0]` (strict default, kept) |
| `default_final_state_roe` | `[0, 50, 0, 0, 0, 0]` (changed from the 100 m pass-by default — see assumptions) |
| `first_burn_window_frac` | 0.1 |
| `last_burn_window_frac` | 0.1 |

Tolerances (chosen before seeing results): no-burn check ≤ 1e-6 m/s (the solver's impulse noise floor); end-state check ≤ 1e-2 m/(m/s).

## Assumptions made (unattended run)

1. **`create-new` with label `ahead50_burn_ends`** — no scenarios exist in this repository yet, and the task asks for a new one.
2. **End state set to 50 m ahead** (`[0, 50, 0, 0, 0, 0]`): the task's intent ("moves to a point 50 m ahead of the target") implies a different end state than the default 100 m pass-by, so `default_final_state_roe` was changed and the initial state left at the strict default.
3. **"First/last 10%" measured in node count** (8 nodes per window for n_time = 75), implemented as its complement: zero thrust on the middle nodes; burns in the two windows are allowed and unconstrained.
4. The no-thrust requirement was expressed as a **hard convex equality** (not a soft/non-convex one) since zeroing the control is exactly expressible.

## Final run (marked via `--final`)

- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_burn_ends/runs/ahead50_burn_ends__params-9f80205a95/1`
- **Solve status:** `optimal` (1 SCP iteration) — **validation: PASS**
- **Check
```

`constraint_candidate_template_ahead50_burn_ends.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the chaser moves from ~100 m behind the target to a point 50 m ahead of it
(end state, set in case_params.json as default_final_state_roe), but may only fire its
thrusters during the first and last 10% of the trajectory, coasting in between.

Constraint (convex): the impulsive delta-v is exactly zero at every node of the middle
part of the horizon, i.e. outside the two burn windows. The first/last 10% are measured
in nodes: the first ceil(frac * n_time) nodes and the last ceil(frac * n_time) nodes
(8 nodes each for the default n_time = 75, i.e. nodes 0..7 and 67..74; the no-burn
coast is nodes 8..66).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    @staticmethod
    def burn_windows(p, n):
        """Inclusive node ranges of the two burn windows for a horizon of n nodes.

        Returns (first_end, last_start): burning is allowed on nodes 0..first_end and
        last_start..n-1; every node in between must coast.
        """
        first_end = max(1, int(np.ceil(float(p.get("first_burn_window_frac", 0.1)) * n))) - 1
        last_start = n - max(1, int(np.ceil(float(p.get("last_burn_window_frac", 0.1)) * n)))
        return first_end, last_start

    def constraint_candidates(self, p):
        n = int(self.n_time)
        first_end, last_start = self.burn_windows(p, n)
        mid_start, mid_end = first_end + 1, last_start - 1
        if mid_start > mid_end:
            # The two burn windows overlap; there is no middle coast to constrain.
            return []
        return [
            {
                "type": "convex",
                "label": "no_burn_middle",
                # Thrusters may only fire in the first and last 10% of the trajectory
                # (nodes 0..first_end and last_start..n-1); the delta-v at every node of
                # the middle coast must be exactly zero.
                "trigger_condition": {"type": "time_window_idx", "start": mid_start, "end": mid_end,
                                      "end_inclusive": True},
                # ||a[t]|| <= 0 forces the (affine) action to be exactly the zero vector.
                "constraint": lambda t: [cp.norm(self.a[t]) <= 0.0],
            }
        ]

```

`validation_ahead50_burn_ends.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks:
1. no_burn_middle  -- the impulsive delta-v is zero at every node of the middle coast
                      (the chaser coasts between the two burn windows); this is the
                      scenario's requested constraint.
2. final_50m_ahead -- the terminal RTN state is the point 50 m ahead of the target
                      ([0, +T, 0] m, zero relative velocity); the end state set via
                      case_params.json default_final_state_roe.
3. burns_found     -- informational: every node carrying a burn above the solver
                      impulse noise floor, and the total delta-v spent.
"""
import numpy as np

from validation_tools import make_check, threshold_check

BURN_NOISE_FLOOR_MPS = 1e-6  # solver impulse noise floor: a "burn" is any impulse above this


def _burn_windows(p, n):
    first_end = max(1, int(np.ceil(float(p.get("first_burn_window_frac", 0.1)) * n))) - 1
    last_start = n - max(1, int(np.ceil(float(p.get("last_burn_window_frac", 0.1)) * n)))
    return first_end, last_start


def run_all_validations(ctx):
    p = ctx.params
    n = int(ctx.n_time)
    first_end, last_start = _burn_windows(p, n)
    mid = np.arange(first_end + 1, last_start)  # nodes of the middle coast
    burn = np.linalg.norm(ctx.a, axis=1)

    checks = []

    # 1. The requested constraint: no thrust outside the first/last 10% of the trajectory.
    checks.append(threshold_check(
        "no_burn_middle", burn, 0.0, kind="max", tol=BURN_NOISE_FLOOR_MPS, active=mid, units="m/s",
        detail=f"impulsive delta-v at every node of the middle coast (nodes {first_end + 1}..{last_start - 1}, "
               "between the two burn windows) must be zero; tolerance is the solver impulse noise floor"))

    # 2. The scenario's end state: a point 50 m ahead of the target, zero relative velocity.
    ahead = float(p["default_final_state_roe"][1])
    end_err = float(np.linalg.norm(ctx.rtn[-1] - np.array([0.0, ahead, 0.0, 0.0, 0.0, 0.0])))
    checks.append(make_check(
        "final_50m_ahead", end_err <= 1e-2, value=end_err, limit=0.0, tol=1e-2,
        worst_index=n - 1, units="m / m/s",
        detail=f"terminal RTN state must be the point {ahead:g} m ahead of the target "
               "(position [0, +T, 0] m, zero relative velocity); value is the norm of the state error"))

    # 3. Informational: the burns the solver used (any impulse above the noise floor).
    nodes = [int(k) for k in np.flatnonzero(burn > BURN_NOISE_FLOOR_MPS)]
    all_in_windows = all(k <= first_end or k >= last_start for k in nodes)
    checks.append(make_check(
        "burns_found", True, value=float(burn.sum()), units="m/s",
        detail=f"{len(nodes)} burn(s) above the {BURN_NOISE_FLOOR_MPS:g} m/s noise floor at node(s) "
               f"{nodes if nodes else 'none'}; total delta-v {burn.sum():.4f} m/s; "
               f"all inside the burn windows [0..{first_end}] and [{last_start}..{n - 1}]: {all_in_windows}"))

    return checks

```

## Run 8

Request:

> No thrusting while in eclipse. Eclipse lasts 35 minutes, centred 60 minutes into each orbit. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> After each burn the thruster needs 43 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 10

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> A dead satellite sits roughly 25 m ahead of the target and about 8 m above it. Pass the target without coming within about 15 m of either object.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal_inaccurate

## Run 14

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 15

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 16

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Ground contact is 8 minutes once per orbit, centred 20 minutes after the start of each orbit. Thrusters may only fire during contact. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
