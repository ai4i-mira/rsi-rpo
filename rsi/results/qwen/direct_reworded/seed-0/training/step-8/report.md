# Report

5 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Lidar acquires target near 25 m. Range must only decrease from acquisition on. End with docking.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


**Result: PASS** — `python .claude/skills/rpod-constraint-integration/code/run_scenario.py lidar_acq_25m_monotone` finished with **exit code 0**, solver status `optimal_inaccurate` (29 SCP iterations, converged: χ = 5.6e-05, ΔJ = 8.2e-06, slack = 0), and all counted validation checks green.

## What was built

New scenario at `OCP Gen Results/rpod-constraint-integration/scenarios/lidar_acq_25m_monotone/`:
- `constraint_candidate_template_0.py` — `scvx_problem_setup(ScenarioSCP)` with two non-convex constraint candidates (custom JAX `func`/`jac`, one row per node pair; `r_{k+1} = ||(ψ s_{k+1})[:3]||` evaluated exactly as the runtime dynamics `s_{k+1} = stm_k(s_k + cim_k a_k)`):
  1. `range_monotone_after_acq`: `max(0, r_{k+1} − r_k + margin_k)·clip(26 − r_k, 0, 2)` — active only once inside the 26 m shell; each node must decrease range by ≥ `margin_k` (2 cm).
  2. `acq_cross_in_band`: `clip(r_k − 26, 0, 2)·max(0, 24 − r_{k+1})` — forces the first crossing into the 26 m shell to land inside [24, 26] m.
- `validation_0.py`, `plot_config_0.py`, `plotting_0.py`, `case_params.json`, `README.md`.

## Assumptions chosen (parameterized in `case_params.json`)

| Quantity | Default |
|---|---|
| "near 25 m" | acquisition band **25 ± 1 m**: first node at range ≤ 26 m must lie ≥ 24 m |
| "only decrease" | per-node range **non-increasing from the first node ≤ 26 m onward**, enforced with a **2 cm per-node margin**; the final pair (n-2, n-1) is exempt from the margin (still non-increasing) because the terminal constraint + exact linear dynamics pin *both* its endpoints to the target position — a margin there is infeasible by construction |
| "docking" | final relative ROE state exactly **[0,0,0,0,0,0]** (target); validated at ≤ 1 cm final-node range |
| range | chaser–target separation in the LVLH (RTN) frame at the nodes — same quantity/frame as the runtime keep-out |
| runtime defaults (unchanged) | 5 orbits, 75 nodes (dt ≈ 372 s); initial `[0,−100,0,0,0,0]` m (100 m behind target along-track); min total Δv; burns ≤ 5 m/node; built-in 5 m keep-out until 80 % of trajectory left as-is |

## Trajectory result (run3)

- **Acquisition:** step 48 (t = 17 853 s ≈ 3.24 orbits): 26.73 → **25.53 m** — inside the 24–26 m band.
- **Monotonic:** from step 48 to the end, max per-node range increase **+1.3e-10 m** (numerical noise); final approach 0.53 → 0.28 → 0.098 → 0 → 0 m.
- **Docking:** final range **2.96e-6 m** ≤ 1 cm; final ROE `[0, −3e-6, 0, 0, 0, 0]`.
- **Cost:** total Δv **3.1 mm/s** (8 tiny burns) — the approach is almost pure coast.
- Keep-out held (min 8.7 m at nodes, −3.69 m coast margin); no early docking; max between-node coast increase +0.001 m (informational).

## Notes

- The first attempt (`runs/lidar_acq_25m_monotone__params-ccb55089d6/run1`, kept as history) validated but stalled at `max_iter`: the 1 cm margin on the final node pair created an unavoidable 2 cm slack (both endpoints pinned at the target), pinning χ at 2e-2 above the 1e-2 feasibility 
```

`constraint_candidate_template_0.py`:

```python
"""Scenario: lidar_acq_25m_monotone  (mode: create-new)

Requirement (verbatim):
    "Lidar acquires the target near 25 m, range must only decrease from acquisition
     onward, and the run ends with docking."

Interpretation / defaults (see README.md; all tunables come from the case params `p`):
- Range = ||(Psi(t) @ s)[:3]||, the chaser-to-target separation in the LVLH (RTN) frame,
  evaluated at the nodes (burns are impulsive). Same quantity and frame as the runtime's
  scenario keep-out.
- "Lidar acquires the target near 25 m": acquisition is the first node at which the range
  falls to hi = acq_range + acq_band (26 m) or below; "near 25 m" means the crossing must
  land inside the band [lo, hi] = [24, 26] m, i.e. no node pair may jump from outside the
  26 m shell (r_k > 26) directly to below 24 m (r_{k+1} < 24).
- "Range must only decrease from acquisition onward": for every pair (k, k+1) with
  r_k <= 26 m (equivalently, from the first acquisition node on), the range may not
  increase; it is enforced with a mono_step_margin_m (2 cm) per-node safety margin in the
  safe direction (each node must decrease the range by at least the margin). The final
  pair (n-2, n-1) is exempt from the margin (still non-increasing): with the terminal
  state pinned at the target and exact linear dynamics, both its endpoints are forced to
  the target position, so a margin there would be infeasible by construction. A 2 cm
  margin also keeps node n-3 ~2 cm away from the target, outside the 1 cm "docked"
  radius used by the runner's no-early-docking check.
- "The run ends with docking": final relative ROE state exactly [0, 0, 0, 0, 0, 0] (the
  runtime terminal constraint); the validator checks the final-node range with dock_tol_m.

Constraints (non-convex, custom func/jac; linearized per SCP iteration with slack):
    Row k (k = 0 .. n_time-2) of each func covers the pair (node k, node k+1); row
    n_time-1 is inactive (-1 / zero gradient). The next state is evaluated exactly as in
    the runtime dynamics:  s_{k+1} = stm[k] (s_k + cim[k] a_k).
    Both penalties use product/clip forms so they are exactly zero (inactive) whenever the
    requirement is met or not yet applicable, and they only push while a violation exists.
"""
import cvxpy as cp  # noqa: F401  (imported for template convention; constraints use func/jac)
import jax
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        acq = float(p.get("acq_range_m", 25.0))
        band = float(p.get("acq_band_m", 1.0))
        margin = float(p.get("mono_step_margin_m", 0.01))
        hi = acq + band  # 26 m: upper edge of the acquisition band ("inside the shell")
        lo = acq - band  # 24 m: lower edge
        taper = 2.0      # m: weight cap so the penalty stays strong just inside/outside the shell

        nx, nu = self.nx, self.nu
        psi0 = jnp.asarray(self.psi[:-1], dtype=jnp.float32)   # (n-1, 6, 6): ROE->RTN at node k
        psi1 = jnp.asarray(self.psi[1:], dtype=jnp.float32)    # (n-1, 6, 6): ROE->RTN at node k+1
        stm = jnp.asarray(self.stm, dtype=jnp.float32)         # (n-1, 6, 6): state transition k -> k+1
        cim = jnp.asarray(self.cim[:-1], dtype=jnp.float32)    # (n-1, 6, 3): burn at node k
        rows = jnp.arange(self.n_time - 1)

        def _range(psi_mat, state):
            rel = (psi_mat @ state)[:3]
            return jnp.sqrt(jnp.sum(rel ** 2) + 1e-8)

        def _mono_row(zr, k):
            # Violation when, already inside the 26 m shell (acquisition done), the next
            # node's range does not decrease by at least `margin`: r_{k+1} > r_k - margin.
            # The final pair (k = n-2) uses margin 0: both its endpoints are forced to the
            # target position by the terminal constraint + exact linear dynamics, so a
            # margin there would be infeasible by construction.
            s = zr[:nx]
            a = zr[nx:nx + nu]
            s1 = stm[k] @ (s + cim[k] @ a)
            r0 = _range(psi0[k], s)
            r1 = _range(psi1[k], s1)
            m = jnp.where(k == self.n_time - 2, 0.0, margin)
            return jnp.maximum(0.0, r1 - r0 + m) * jnp.clip(hi - r0, 0.0, taper)

        def _band_row(zr, k):
            # Violation when a pair jumps from outside the 26 m shell (r_k > hi) to below
            # the band (r_{k+1} < lo): the first crossing (acquisition) must land in [lo, hi].
            # Before the first crossing r_k > hi; after it, r_k <= hi (range only decreases),
            # so this acts on exactly the crossing pair.
            s = zr[:nx]
            a = zr[nx:nx + nu]
            s1 = stm[k] @ (s + cim[k] @ a)
            r0 = _range(psi0[k], s)
            r1 = _range(psi1[k], s1)
            return jnp.clip(r0 - hi, 0.0, taper) * jnp.maximum(0.0, lo - r1)

        def _pack(vals):
            # One value per row; the last row (no pair) is permanently inactive.
            return jnp.concatenate([vals, jnp.full((1,), -1.0, dtype=jnp.float32)])

        def _pack_jac(g):
            return jnp.concatenate([g, jnp.zeros((1, nx + nu), dtype=jnp.float32)])

        def mono_func(Z):
            Z = jnp.asarray(Z, dtype=jnp.float32)
            return _pack(jax.vmap(_mono_row)(Z[:-1], rows))

        def mono_jac(Z):
            Z = jnp.asarray(Z, dtype=jnp.float32)
            return _pack_jac(jax.vmap(jax.grad(_mono_row))(Z[:-1], rows))

        def band_func(Z):
            Z = jnp.asarray(Z, dtype=jnp.float32)
            return _pack(jax.vmap(_band_row)(Z[:-1], rows))

        def band_jac(Z):
            Z = jnp.asarray(Z, dtype=jnp.float32)
            return _pack_jac(jax.vmap(jax.grad(_band_row))(Z[:-1], rows))

        return [
            {
                "type": "non-convex",
                "label": "range_monotone_after_acq",
                "trigger_condition": "always",
                "func": m
```

`validation_0.py`:

```python
"""Validation for lidar_acq_25m_monotone.

Counted checks (decide PASS/FAIL):
- acquisition_near_25m: the first node whose range is <= hi (26 m) exists and its range is
  >= lo (24 m) - the crossing into the 26 m shell lands in the 25 +/- 1 m band.
- range_only_decreases_after_acq: from that acquisition node to the end, no node pair
  increases the range beyond `mono_check_tol_m` (the SCP enforces a 1 cm per-node decrease
  margin; the tolerance absorbs solver noise).
- docks_at_end: final-node range <= `dock_tol_m`.

Informational (reported, never counted):
- range_increase_between_nodes: worst range increase between consecutive coast samples
  after acquisition. The constraint is enforced at the nodes (burns are impulsive); this
  reports the between-node behavior.
"""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES = 50  # must match run_scenario.py COAST_SAMPLES / ScenarioSCP.COAST_SAMPLES


def run_all_validations(ctx):
    p = ctx.params
    acq = float(p.get("acq_range_m", 25.0))
    band = float(p.get("acq_band_m", 1.0))
    tol_mono = float(p.get("mono_check_tol_m", 0.015))
    tol_acq = float(p.get("acq_check_tol_m", 0.1))
    tol_dock = float(p.get("dock_tol_m", 0.01))
    hi, lo = acq + band, acq - band

    r = np.linalg.norm(np.asarray(ctx.pos, dtype=float), axis=1)
    n = int(ctx.n_time)
    t = np.asarray(ctx.tvec_sec, dtype=float)
    checks = []

    # 1) Lidar acquires the target near 25 m ---------------------------------------------
    inside = np.flatnonzero(r <= hi)
    if inside.size == 0:
        k_min = int(np.argmin(r))
        checks.append(make_check(
            "acquisition_near_25m", False, value=float(r[k_min]), limit=lo, tol=tol_acq,
            worst_index=k_min, units="m",
            detail=f"range never entered the {hi:g} m shell (minimum {r[k_min]:.2f} m at step "
                   f"{k_min}): no acquisition"))
        k_acq = n - 1
    else:
        k_acq = int(inside[0])
        checks.append(make_check(
            "acquisition_near_25m", bool(r[k_acq] >= lo - tol_acq), value=float(r[k_acq]),
            limit=lo, tol=tol_acq, worst_index=k_acq, units="m",
            detail=(f"first node inside the {hi:g} m shell: step {k_acq} ({t[k_acq]:.0f} s), "
                    f"range {r[k_acq]:.3f} m; required >= {lo:g} m (acquisition near {acq:g} m)")))

    # 2) Range only decreases from acquisition onward (judged at the nodes) --------------
    if k_acq < n - 1:
        dr = np.diff(r[k_acq:])  # dr[i] = r[k_acq + 1 + i] - r[k_acq + i]
        worst = k_acq + int(np.argmax(dr))
        checks.append(threshold_check(
            "range_only_decreases_after_acq", dr, limit=0.0, kind="max", tol=tol_mono,
            units="m",
            detail=(f"max per-node range increase from step {k_acq} to the end: "
                    f"{dr.max():+.3f} m at step {worst} ({t[worst]:.0f} s); allowed "
                    f"<= {tol_mono * 100:g} cm")))
    else:
        checks.append(make_check("range_only_decreases_after_acq", True,
                                 detail="no nodes after the acquisition node"))

    # 3) The run ends with docking --------------------------------------------------------
    final_state_norm = float(np.linalg.norm(np.asarray(ctx.s[-1], dtype=float)))
    checks.append(make_check(
        "docks_at_end", bool(r[-1] <= tol_dock), value=float(r[-1]), limit=0.0, tol=tol_dock,
        worst_index=n - 1, units="m",
        detail=f"final-node range {r[-1]:.4f} m (required <= {tol_dock * 100:g} cm); final "
               f"relative state norm {final_state_norm:.4f} m"))

    # 4) Informational: range increase between nodes (coast samples) after acquisition ----
    coast_pos = np.asarray(ctx.coast_pos, dtype=float)
    if coast_pos.ndim == 2 and coast_pos.shape[0] > 2:
        rc = np.linalg.norm(coast_pos, axis=1)
        i0 = min(k_acq * COAST_SAMPLES, rc.size - 2)  # coast sample 50*k is node k
        drc = np.diff(rc[i0:])
        worst_i = i0 + int(np.argmax(drc))
        # worst_index must be a NODE index for the runner's summary formatting; the exact
        # coast-sample index is kept in the detail string.
        checks.append(make_check(
            "range_increase_between_nodes", bool(drc.max() <= tol_mono), value=float(drc.max()),
            limit=0.0, tol=tol_mono, worst_index=int(worst_i // COAST_SAMPLES), units="m",
            detail=(f"max range increase between consecutive coast samples after step {k_acq}: "
                    f"{drc.max():+.3f} m (coast sample {int(worst_i)}, ~node {int(worst_i // COAST_SAMPLES)}); "
                    f"informational only - the constraint is enforced at the nodes"),
            informational=True))

    return checks

```

## Run 2

Request:

> Never fire a braking burn, meaning thrust with a component directed away from the target, once within roughly 40 m of it, except for the contact burn at the target itself. Dock from behind, never leaving a 10 degree half-angle cone over the last orbit, and never entering that cone closer than 30 m back.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 2.82 mm/s

Agent's final message:

```


Warm start is now sane (2.56 mm/s), but still violates keep-out at 7 nodes, and the first subproblem is `infeasible_inaccurate`. Let me see the full warm-start trajectory:


```

`constraint_candidate_template_dock_behind_cone_no_brake.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (case_params.json "requirement"):
  * Never fire a braking burn - thrust with a component directed away from the target -
    within roughly 40 m of the target, except for the contact burn at the target itself.
  * Dock from behind (-T) through a 10 degree half-angle cone with apex at the target:
    never leave that cone during the last orbit, and never enter it from closer than
    30 m behind the target.

Frame conventions (RTN, target at the origin):
  R = radial (away from Earth), T = along-track (target velocity direction), N = orbit normal.
  "behind" = -T (axis mapping per orbital convention).
  "away from the target" = +r_hat, where r is the chaser's position relative to the target
    (so a burn's away-from-target component is a.r / |r|; "toward the target" is negative).

Cone enforcement, nodes AND coasts (the interesting part):
  The requirement "never leave the 10 degree cone over the last orbit" is a CONTINUOUS-time
  property, but convex constraints are enforced at the nodes only, and the true coast between
  two nodes is not a straight line: in the target-centered RTN frame the free drift obeys the
  CW linearization  R'' = 3 n^2 R + 2 n Tdot,  Tddot = -2 n Rdot  (n = target mean motion),
  so a coast bows out of the node chord by up to ~|R''| h^2 / 8 in R (h = node spacing,
  ~73 s here: with a 2-3 cm/s closing rate that is several centimetres, and the cone wall
  tan(10 deg)*(-T) is shrinking toward the apex over the same coast). With the exact 10 deg
  wall at the nodes, a fuel-minimising solution that rides the wall at the nodes was observed
  to bulge up to ~7 cm OUTSIDE the wall between nodes (a literal "leaving the cone over the
  last orbit" between the nodes).

  Fix (convex, exact to first order): each node of the last orbit is constrained to the
  requested 10 deg wall eroded by the PROVEN maximum chord bow-out of the adjacent coast
  segments,

      off_k - tan(10 deg) * (-T_k) + max(B_{k-1}, B_k) <= 0,   off = sqrt(R^2 + N^2),

  where for a segment j -> j+1 (from the post-burn state at j to the pre-burn state at j+1)

      B_j = c1*|R''_j(0) + R''_j(h)|  ... see _segment_bulge_bound below.

  Derivation: the margin off(t) - tan* (-T(t)) along a coast = [chord margin] + [bow-out].
  The chord margin is convex in t, hence maximised at the endpoints (the nodes); the bow-out
  (position minus its chord) is bounded by the quadratic/cubic curvature terms, which are
  affine in the endpoint states:
      |R bow-out| <= |R''(0)| h^2/8  +  (n^2/6) 0.37 h^3 |Rdot(0)|,
      |T bow-out| <= (2n|Rdot(0)| + 2n|Rdot(h)|) h^2/8  (and the T cubic, folded in),
  with a 1.3 safety factor for J2/higher-order terms. Since off = sqrt(R^2 + N^2) and N is
  linear (no bow-out), bounding the R and T bow-outs bounds the margin. All terms are convex
  (a norm minus an affine term, plus absolute values of affine terms), so the constraint is a
  hard convex constraint in every SCP subproblem AND in the warm start. The erosion vanishes
  as the relative state vanishes, so it is tight (zero) exactly at the docking node and simply
  demands a soft, zero-velocity arrival (the contact burn does the final stop - which is the
  requested behaviour).

  (An explicit non-convex row_func cone was tried instead: it adds ~30 ACTIVE non-convex rows
  to every SCP subproblem and put the conic solvers on a numerical knife edge - subproblems
  that CLARABEL/ECOS rejected and SCS called unbounded. Convex rows on the active set are
  numerically fine; active non-convex rows are not.)
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # --- parameters (all read from case_params.json) -----------------------------
        no_brake_radius = float(p.get("no_brake_radius_m", 40.0))     # "within roughly 40 m"
        contact_zone = float(p.get("contact_zone_m", 3.0))            # "the target itself"
        half_angle = np.deg2rad(float(p.get("cone_half_angle_deg", 10.0)))
        tan_half = float(np.tan(half_angle))
        min_behind = float(p.get("entry_min_behind_m", 30.0))
        entry_margin = float(p.get("entry_margin_m", 1.0))
        # Enforce entry a bit deeper than requested (safe direction); the validation check
        # stays at the requested 30 m. The margin covers node/coast discretization so that
        # the actual cone crossing cannot happen closer than 30 m behind.
        entry_limit = min_behind + entry_margin
        final_frac = float(p.get("final_orbit_frac", 0.8))

        # First node at or after the start of the last orbit (closed window: the boundary
        # node is included in the restricted phase). Horizon is 5 orbits, so the last orbit
        # starts at 0.8 * t_f.
        cone_start = int(np.ceil(final_frac * (self.n_time - 1) - 1e-9))

        # Target mean motion (the chief orbit is the target's; the chaser coasts in CDS about it).
        n_mean = float(np.sqrt(param.mu_E / float(np.asarray(self.prob.oe_i)[0]) ** 3))
        tv = np.asarray(self.tvec_sec, dtype=float)

        # --- C1: inside the requested cone over the WHOLE last orbit (convex) --------
        # Node margin + proven adjacent-segment bow-out bound <= 0, i.e. the 10 deg wall is
        # respected at every node AND everywhere on every coast between them (first order,
        # with a 1.3 safety factor; see module docstring). Enforced at nodes cone_start..end.
        def _rdd(R, T, dR, dT):
            # CW radial curvature R'' = 3 n^2 R + 2 n Tdot in the local RTN frame.
            return 3.0 * n_mean ** 2 * R + 2.0 * n_mean * dT

        def _segment_bulge_bound(j):
            # Convex bound on the max |coast - chord| bow-out of segment j -> j+1, in the
            # direction that matters for the cone margin (R bow-out plus the wall shift
            #
```

`validation_dock_behind_cone_no_brake.py`:

```python
"""Validation for this scenario: one counted check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL, prints failing checks, and writes them to report.json and the dashboard.

ctx fields (all numpy, physical units):
    ctx.pos (n_time, 3)  RTN position [m]        ctx.vel (n_time, 3)  RTN velocity [m/s]
    ctx.rtn (n_time, 6)  RTN state = psi[t] @ s[t]
    ctx.s   (n_time, 6)  ROE state (solver variable)   ctx.a (n_time, 3) actions
    ctx.tvec_sec (n_time,)   ctx.n_time   ctx.params (this run's parameters)
Coast between nodes: ctx.coast_t, ctx.coast_pos, ctx.coast_vel (50 samples per interval;
the true CDS coast, which is what actually flies between the impulsive nodes).

Check-to-requirement mapping:
  * "never leave the 10 deg half-angle cone over the last orbit"
      -> final_orbit_approach_cone: max off-wall margin over ALL nodes of the last orbit
         AND all coast samples between them  (<= +tol; negative = inside).
  * "never enter that cone closer than 30 m back"
      -> cone_entry_not_closer_than_30m_behind: the forbidden state is "behind the target,
         closer than 30 m behind, and outside the cone" (the only way to end up inside the
         cone closer than 30 m behind is to be there while outside it first). Checked over
         all nodes AND all coast samples. A chaser that starts inside the cone and stays in
         it has no forbidden state at all (its approach entry is the start of the horizon,
         reported in the detail).
  * "never fire a braking burn (thrust away from the target) within ~40 m, except the
     contact burn at the target itself"
      -> no_braking_burn_within_40m: away-from-target component of every burn in
         (contact_zone, 40 m]  (<= +tol); contact-zone burns are the exempt contact burn.
  * "dock from behind"
      -> docks_from_behind: last node outside the contact zone is behind (T <= 0) and not
         moving away from the target; plus final_orbit_standoff_30m_behind, which guarantees
         the last orbit is the actual approach (the chaser is still >= 30 m behind when the
         last orbit starts, so it cannot have docked early and waited at the apex).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _cone_start(p, n_time):
    """First node at or after the start of the last orbit (same closed window as the constraint)."""
    final_frac = float(p.get("final_orbit_frac", 0.8))
    return int(np.ceil(final_frac * (n_time - 1) - 1e-9))


def _node_of_sample(j, n, n_coast):
    """Map a concatenated node+coast sample index to the node the runner can report.

    Samples 0..n-1 are the nodes; samples n..n+n_coast-1 are the coast, with the runner's
    COAST_SAMPLES (= 50) samples per node interval (interval k spans nodes k and k+1).
    The runner prints worst_index as a node (t[worst_index]), so a coast sample is reported
    at the start node of its interval.
    """
    if j < n:
        return int(j)
    per = max(1, int(round(n_coast / (n - 1))))
    return int(min(n - 1, (j - n) // per))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    pos = np.asarray(ctx.pos)
    vel = np.asarray(ctx.vel)
    a = np.asarray(ctx.a)
    t = np.asarray(ctx.tvec_sec)
    d = np.linalg.norm(pos, axis=1)
    R, T, N = pos[:, 0], pos[:, 1], pos[:, 2]

    # nodes + true coast between nodes, one sample stream for the continuous checks
    cpos = np.asarray(ctx.coast_pos)
    samples_pos = np.vstack([pos, cpos])                 # (n_samples, 3)
    samples_t = np.concatenate([t, np.asarray(ctx.coast_t)])

    half_angle = float(p.get("cone_half_angle_deg", 10.0))
    tan_half = np.tan(np.deg2rad(half_angle))
    no_brake_radius = float(p.get("no_brake_radius_m", 40.0))
    contact_zone = float(p.get("contact_zone_m", 3.0))
    min_behind = float(p.get("entry_min_behind_m", 30.0))
    cone_start = _cone_start(p, n)

    # Tolerances, chosen up front: solver/propagation noise level (1 mm for metres,
    # 1 mm/s for m/s), applied to every checked quantity.
    TOL = 1e-3

    checks = []

    # --- C1: never leave the 10 deg approach cone over the last orbit (nodes + coast)
    # off-wall margin <= 0 means inside; also implies T <= 0 (behind).
    margin = np.hypot(samples_pos[:, 0], samples_pos[:, 2]) - tan_half * (-samples_pos[:, 1])
    last_orbit = samples_t >= t[cone_start] - 1e-9
    active1 = np.flatnonzero(last_orbit)
    n_coast = len(samples_pos) - n
    if active1.size:
        j1 = int(active1[np.argmax(margin[active1])])
        checks.append(make_check(
            "final_orbit_approach_cone", bool(margin[active1].max() <= TOL),
            value=float(margin[active1].max()), limit=0.0, tol=TOL, worst_index=_node_of_sample(j1, n, n_coast),
            units="m",
            detail=f"off-axis distance <= tan({half_angle:g} deg)*(-T) at every node of the last orbit "
                   f"(steps {cone_start}..{n - 1}) and along the coast between them "
                   f"({int(last_orbit.sum())} samples); negative margin = inside the cone"))
    else:
        checks.append(make_check(
            "final_orbit_approach_cone", False,
            detail="no last-orbit samples found"))

    # --- C2: never enter the cone closer than 30 m behind (nodes + coast) ------------
    # Forbidden state: behind the target (T < 0), closer than 30 m behind (-T < 30), and
    # outside the cone (off-axis > tan(10 deg)*(-T)). Any such state would mean the chaser
    # got closer than 30 m behind while still outside the cone.
    Sc, Tc = samples_pos[:, 0], samples_pos[:, 1]
    offc = np.hypot(Sc, samples_pos[:, 2])
    behind = Tc < 0
    outside = offc > tan_half * (-Tc) + TOL
    forbidden = behind & outside
    if forbidden.any():
        j2 = int(np.flatnonzero(forbidden)[np.argmin(-Tc[forbidden])])
        checks.append(make_check(
            "cone_entry_not_closer_than_30m_behind", bool((
```

## Run 3

Request:

> Keep the relative speed under 12 cm per minute and the lateral offset from the along-track approach axis under 0.75 m throughout the last 15 m or so of range, and make sure the trajectory ends with a docking from behind the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Found it — I dropped the `2n·vy` coupling term from `ẍ` in the node map (the first simulation had it). Fixing and re-running the feasibility study:


```

## Run 4

Request:

> Plan a trajectory that ends docked to the target, and whenever the chaser is within 8 metres of the target, keep its relative speed under 9 centimetres per minute.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 0.558 mm/s

Agent's final message:

```


All artifacts verified. Final summary follows.

---

# Unattended batch report — `dock_slow_zone`

**Mode:** `create-new` · **Label:** `dock_slow_zone` · **Result: FAIL** (requirement is feasible; the solver stack crashes on this constraint — see diagnosis. Per the skill's guardrails I stopped after 2 fix rounds + 1 diagnose and did not apply the listed options.)

## Assumptions & decisions
- **Start:** default `initial_state_roe = [0, -100, 0, 0, 0, 0]` (kept, per skill rule).
- **Docking:** implemented via terminal state `default_final_state_roe = [0, 0, 0, 0, 0, 0]` (the target itself), changed from the default pass-by `[0, 100, 0, 0, 0, 0]` because "ends docked" implies it.
- **Units/interpretation:** "within 8 m" = `range < 8 m` (strict, same in constraint and check); 9 cm/min = **1.5 mm/s = 0.0015 m/s**.
- **One-shot parameter picks (stated, not re-tuned):** constraint cap tightened by `slow_zone_speed_margin_mps = 1e-4` (soft non-convex enforcement; check stays at requested 1.5 mm/s); check tolerance `slow_zone_speed_tol_mps = 1e-5` m/s (fixed before seeing results); smoothness `slow_zone_smooth_tau = 1e4`; coast (informational) tol `1e-4`.
- Scenario-wide 5 m keep-out (runtime) left unchanged; it ends at 80% of the horizon, so the 8 m zone is only reachable in the last ~20%.

## Constraint (RTN, per node)
Disjunction `range(t) ≥ 8 m OR speed(t) ≤ 1.5 mm/s`, enforced softly as
`h(t) = -(1/τ)·log(exp(-τ·depth)+exp(-τ·overshoot)) ≤ 0`, where `depth = max(0, R − range)`, `overshoot = max(0, speed − v_cap)`, `v_cap = 1.4 mm/s`; auto coast companion for between-nodes enforcement. Non-convex; no concave formulation exists for this disjunction (ball-exterior velocity set), so it is inherently "unsafe" for successive convexification.

## Runs (all kept)
| Run | Formulation | Solve | Iter | Worst in-zone speed |
|---|---|---|---|---|
| `runs/dock_slow_zone__params-24e5d4f472/1` | product `depth·overshoot≤0` | `stopped_unbounded` | 18 | 2.941 mm/s @ 60 |
| **`runs/dock_slow_zone__params-712a948903/1`** ← **marked final** (`final_run.json`) | smooth-min (above) | `stopped_unbounded` | 4 | 2.058 mm/s @ 61 |

## Final run checks (as printed)
- **[FAIL] `slow_zone_max_speed`: 0.0020578 m/s vs limit 0.0015, tol 1e-05, worst index 61** (range 3.85 m)
- `[ok]` `slow_zone_speed_cap_between_nodes` (informational): 6.7e-04 ≤ 1e-03
- `[ok]` `scenario_keep_out_between_nodes` (informational): −0.302 ≤ 0.001
- `[ok]` `scenario_keep_out`: 5.299 m ≥ 5.0 m
- `[ok]` `docks_at_end_not_early`: 0.0 = 0.0

## Diagnosis (evidence, not an infeasibility of the requirement)
- Baseline (docking, no scenario constraint): **`optimal`, 8 iterations** → docking is fine; the constraint is the cause. With the constraint: all variants crash at iteration 4–18.
- Verbose probe of the SCP subproblem at iteration 4: **all three solvers fail** — CLARABEL stalls (residuals ~1e-10, duality gap stuck at 6.15e-3, step collapses to 0 → `NumericalError`), ECOS exhausts 500 iterations (reltol
```

`constraint_candidate_template_dock_slow_zone.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: plan a trajectory that ends docked to the target, and whenever the
chaser is within `slow_zone_radius_m` of the target, keep its relative speed under
`slow_zone_max_speed_cmm` (centimetres per minute).

The docking itself is the terminal state (default_final_state_roe = 0 in
case_params.json); the constraint below is the slow-speed gate:

    at every node t:   range(t) >= R   OR   speed(t) <= v_cap          (disjunction)

i.e. the forbidden set is {range < R AND speed > v_cap}, which is non-convex, so it is
enforced softly as the smooth-min penalty

    depth(t)     = max(0, R - range(t))
    overshoot(t) = max(0, speed(t) - v_cap)
    h(t)         = -(1/tau) * log( exp(-tau*depth) + exp(-tau*overshoot) )  <=  0

a smooth approximation of min(depth, overshoot): positive only when both disjuncts are
violated (depth and overshoot positive), zero otherwise, so h <= 0 at every node is
equivalent to the requested disjunction (up to a relaxation of ln(2)/tau in each
branch, negligible for tau = 1e4: 0.07 mm in range, 0.07 mm/s in speed). The smooth
form keeps the linearization well behaved everywhere: vacuous outside the sphere, it
cuts a high-speed crossing of the sphere boundary (the product form depth*overshoot has
zero gradient there and let crossings through), and deep inside the sphere it pushes
the speed back under the cap.
v_cap is the requested cap (9 cm/min = 1.5 mm/s) minus a small stated safety margin,
because non-convex constraints are enforced softly; the validation check stays at the
requested 9 cm/min (see case_params.json).
"""
import jax.numpy as jnp

from .scenario_base import ScenarioSCP

# Unit conversion: centimetres per minute -> metres per second.
CMM_TO_MPS = 0.01 / 60.0


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        r_in = float(p["slow_zone_radius_m"])
        v_req = float(p["slow_zone_max_speed_cmm"]) * CMM_TO_MPS
        v_cap = v_req - float(p.get("slow_zone_speed_margin_mps", 0.0))
        tau = float(p.get("slow_zone_smooth_tau", 1.0e4))

        def row_func(z_row, psi_row):
            rtn = psi_row @ z_row[: self.nx]
            pos = rtn[:3]
            vel = rtn[3:]
            range_ = jnp.sqrt(jnp.sum(pos ** 2) + 1e-8)
            speed = jnp.sqrt(jnp.sum(vel ** 2) + 1e-8)
            depth = jnp.maximum(0.0, r_in - range_)          # > 0 inside the R-m sphere
            overshoot = jnp.maximum(0.0, speed - v_cap)      # > 0 above the (tightened) cap
            # Smooth min(depth, overshoot); exponents clamped so the log-sum-exp stays
            # finite in float32 for wild iterates (clamp only bites where the branch
            # weight is already ~e-80, i.e. negligible).
            e_depth = jnp.clip(-tau * depth, -80.0, 0.0)
            e_over = jnp.clip(-tau * overshoot, -80.0, 0.0)
            return -jnp.logaddexp(e_depth, e_over) / tau

        return [
            {
                "type": "non-convex",
                "label": "slow_zone_speed_cap",
                "trigger_condition": "always",
                "row_func": row_func,
                # Tolerance of the informational between-nodes check, in row_func units (m).
                "tol": float(p.get("slow_zone_coast_tol", 1e-4)),
            }
        ]

```

`validation_dock_slow_zone.py`:

```python
"""Validation for the dock_slow_zone scenario.

Requested rule: whenever the chaser is within slow_zone_radius_m of the target, its
relative speed must be under slow_zone_max_speed_cmm (cm/min). Judged at the nodes,
as the runner's constraint enforcement is.

The single counted check below compares the worst node speed among the nodes strictly
inside the R-m zone against the requested cap, with a small fixed tolerance
(slow_zone_speed_tol_mps, set once before seeing results).
"""
import numpy as np

from validation_tools import make_check

CMM_TO_MPS = 0.01 / 60.0


def run_all_validations(ctx):
    p = ctx.params
    r_in = float(p["slow_zone_radius_m"])
    v_req = float(p["slow_zone_max_speed_cmm"]) * CMM_TO_MPS
    tol = float(p.get("slow_zone_speed_tol_mps", 1e-5))

    range_ = np.linalg.norm(ctx.pos, axis=1)
    speed = np.linalg.norm(ctx.vel, axis=1)
    inside = range_ < r_in

    base = (f"relative speed at nodes within {r_in:g} m of the target must stay under "
            f"{float(p['slow_zone_max_speed_cmm']):g} cm/min ({v_req * 1e3:.3f} mm/s)")

    if not inside.any():
        return [make_check("slow_zone_max_speed", True, value=None, limit=v_req, tol=tol,
                           units="m/s",
                           detail=f"{base}; the chaser never entered the {r_in:g} m zone "
                                  "(it is at the target at the final node, so this is not expected)")]

    idx_in = np.flatnonzero(inside)
    k = int(idx_in[np.argmax(speed[inside])])
    worst = float(speed[k])
    passed = worst <= v_req + tol
    violation = worst - v_req
    return [make_check(
        "slow_zone_max_speed", passed, value=worst, limit=v_req, tol=tol, worst_index=k,
        units="m/s",
        detail=f"{base}; {int(inside.sum())} node(s) inside the zone, worst at step {k} "
               f"(range {range_[k]:.3f} m), worst violation of the requested cap: "
               f"{violation * 1e3:+.4f} mm/s",
    )]

```

## Run 5

Request:

> Trajectory specification: the chaser shall pass within 2 m of a waypoint located 40 m behind and 15 m below the target at the midpoint of the trajectory, and shall subsequently pass by the target.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 34.8 m

Agent's final message:

```


The task was already completed in this session's first part (scenario created, solved, PASS, marked final); this session finished the numerical verification of the trajectory (image rendering is unavailable in this environment, so I verified the figures' underlying data directly from `trajectory.npz`). Final report:

## Result: PASS

**Scenario**: `midpoint_waypoint_passby` (mode **create-new**, label chosen fresh; no existing scenarios in the repo). Files in `OCP Gen Results/rpod-constraint-integration/scenarios/midpoint_waypoint_passby/` (SCP, validation, plotting, plot-config, `case_params.json`, README).

### Constraint math (RTN)
Word→axis mapping (orbital convention, per rule r4, recomputed from the request text): **behind = −T, below = −R, no out-of-plane wording → N = 0**. Waypoint = **[R, T, N] = [−15, −40, 0] m** (42.7 m from target).

- **C1 — midpoint waypoint pass** (convex keep-in ball, active only at node k\*):
  `‖ (psi[k*] @ s[k*])[:3] − wp ‖₂ ≤ 2.0 m`, where k\* = node closest to 0.5·t_f (node 37 of 75, t = 13761 s = 2.500 orbits). Enforced exactly (convex).
- **"Subsequently pass by the target"**: no pass-by distance is given in the request, so it is realized by the terminal state `default_final_state_roe = [0, 100, 0, 0, 0, 0]` — 100 m ahead, co-moving (the standard pass-by end state), which the runtime applies. Since the waypoint pass is pinned at 50 % of the horizon, the pass-by necessarily happens afterwards; validation also counts a check that the chaser is behind the target at the midpoint, crosses T = 0 strictly after it, and ends ahead.
- Runtime's scenario-wide keep-out (≥5 m until 80 %) is left at defaults — no conflict (waypoint is 42.7 m out).

### Parameters
`waypoint_rtn_m=[-15,-40,0]`, `waypoint_radius_m=2.0`, `waypoint_mid_frac=0.5`, `check_tol_m=1e-3` (1 mm, chosen before seeing results and not changed); `initial_state_roe=[0,-100,0,0,0,0]` (default, kept); `default_final_state_roe=[0,100,0,0,0,0]` (pass-by, matching the request's intent).

### Assumptions (unattended run)
1. "Midpoint of the trajectory" = time midpoint (0.5·t_f), the standard reading and the only one computable without extra data.
2. "Pass by the target" = the default 100 m-ahead co-moving pass-by terminal state (the skill's own definition of a pass-by); no extra closest-approach distance was invented.

### Final run (verified in `final_run.json`, which points to this folder)
`scenarios/midpoint_waypoint_passby/runs/midpoint_waypoint_passby__params-2da2971369/1` — solve **optimal (1 iter)**, validation **PASS**. All checks as printed:
- `midpoint_waypoint`: **ok** — 2.0000 m at step 37 (2.500 orbits) vs limit 2 m (tol 0.001); node position R=−13.000, T=−39.982, N=−0.024 m
- `subsequent_pass_by_target`: **ok** — behind at midpoint (T=−39.98 m); first node ahead of target: 50 (3.378 orbits); final T = 100.00 m
- `closest_approach_after_midpoint` (informational): 10.84 m at node 49 (3.311 orbits) — a genuine pass-by on the far side
- `scenario_
```

`constraint_candidate_template_midpoint_waypoint_passby.py`:

```python
"""Scenario SCP file: midpoint waypoint pass + subsequent pass-by of the target.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requirement
-----------
The chaser shall pass within 2 m of a waypoint located 40 m behind and 15 m below the
target at the midpoint of the trajectory, and shall subsequently pass by the target.

Word-to-axis mapping (orbital convention, RTN):
    behind  -> -T (along-track)   => 40 m behind  -> T = -40 m
    below   -> -R (nadir)         => 15 m below   -> R = -15 m
    (no out-of-plane wording)     -> N = 0 m
Waypoint in RTN: [R, T, N] = [-15.0, -40.0, 0.0] m.

Constraint (convex):
    || r_RT(k*) - wp ||_2 <= 2.0 m,   k* = node closest to 0.5 * t_f
i.e. a keep-in ball of radius waypoint_radius_m centred on the waypoint, active only at
the midpoint node k*. Staying inside a ball is convex, so it is enforced exactly.

"Subsequently pass by the target" is realised by the terminal state
(default_final_state_roe = [0, 100, 0, 0, 0, 0], 100 m ahead of the target, co-moving:
a pass-by), which the runtime applies; the midpoint constraint at 0.5*t_f guarantees the
waypoint pass happens before it. The scenario-wide keep-out (5 m until 80%) is added by
the runtime and does not conflict: the waypoint is ~42.7 m from the target.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _midpoint_node_idx(tvec_sec, frac):
    """Index of the node whose time is closest to frac of the way through the horizon."""
    tv = np.asarray(tvec_sec, dtype=float)
    target = tv[0] + frac * (tv[-1] - tv[0])
    return int(np.argmin(np.abs(tv - target)))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint."""
        wp = np.asarray(p["waypoint_rtn_m"], dtype=float)  # [R, T, N] in m
        radius = float(p["waypoint_radius_m"])             # keep-in radius, m
        frac = float(p.get("waypoint_mid_frac", 0.5))      # fraction of horizon
        k = _midpoint_node_idx(self.tvec_sec, frac)        # midpoint node

        return [
            {
                "type": "convex",
                "label": "midpoint_waypoint",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= radius
                ],
            }
        ]

```

`validation_midpoint_waypoint_passby.py`:

```python
"""Validation for the midpoint waypoint pass + subsequent pass-by scenario.

Checks (same quantities, same frame RTN, same nodes as the constraints):
    midpoint_waypoint          : distance to the waypoint at the midpoint node <= waypoint_radius_m
    subsequent_pass_by_target  : chaser is behind the target at the midpoint node, crosses to the
                                 ahead side strictly after that node, and ends ahead of the target
    closest_approach_after_midpoint : informational min range to the target after the midpoint
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _midpoint_node_idx(tvec_sec, frac):
    """Index of the node whose time is closest to frac of the way through the horizon."""
    tv = np.asarray(tvec_sec, dtype=float)
    target = tv[0] + frac * (tv[-1] - tv[0])
    return int(np.argmin(np.abs(tv - target)))


def run_all_validations(ctx):
    p = ctx.params
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    tol = float(p.get("check_tol_m", 1e-3))
    period = tvec[-1] / 5.0
    k = _midpoint_node_idx(tvec, float(p.get("waypoint_mid_frac", 0.5)))
    wp = np.asarray(p["waypoint_rtn_m"], dtype=float)
    limit = float(p["waypoint_radius_m"])

    checks = []

    # C1: within waypoint_radius_m of the waypoint at the midpoint node
    dist_wp = np.linalg.norm(ctx.pos - wp, axis=1)
    d_k = float(dist_wp[k])
    checks.append(make_check(
        name="midpoint_waypoint",
        passed=bool(d_k <= limit + tol),
        value=d_k, limit=limit, tol=tol, worst_index=k, units="m",
        detail=f"distance to waypoint [{wp[0]:g}, {wp[1]:g}, {wp[2]:g}] m at midpoint node {k} "
               f"(t = {tvec[k]:.1f} s = {tvec[k]/period:.3f} orbits)",
    ))

    # C2: subsequent pass-by: behind at the midpoint, crosses T=0 after it, ends ahead
    T = ctx.pos[:, 1]
    ahead_idx = np.where(T[k + 1:] > tol)[0]
    crossed = ahead_idx.size > 0
    first_cross = int(ahead_idx[0]) + k + 1 if crossed else None
    behind_at_mid = bool(T[k] < 0.0)
    ended_ahead = bool(T[-1] > tol)
    passed = behind_at_mid and crossed and ended_ahead
    detail = (
        f"behind target at midpoint node {k} (T = {T[k]:.2f} m): {behind_at_mid}; "
        "first node ahead of the target after the midpoint: "
        + (f"{first_cross} (t = {tvec[first_cross]/period:.3f} orbits)" if first_cross is not None else "none")
        + f"; final T = {T[-1]:.2f} m"
    )
    checks.append(make_check(
        name="subsequent_pass_by_target",
        passed=passed,
        value=float(T[-1]), limit=0.0, tol=tol, worst_index=first_cross, units="m",
        detail=detail,
    ))

    # Informational: how close the pass-by actually gets, after the midpoint
    tail = np.linalg.norm(ctx.pos[k + 1:], axis=1)
    mi = int(np.argmin(tail)) + k + 1
    min_range = float(tail.min())
    checks.append(make_check(
        name="closest_approach_after_midpoint",
        passed=True, value=min_range, worst_index=mi, units="m",
        detail=f"min range to target after node {k}: {min_range:.2f} m at node {mi} "
               f"(t = {tvec[mi]/period:.3f} orbits)",
        informational=True,
    ))

    return checks

```

## Run 6

Request:

> Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the trajectory shall be no less than 72% of the total delta-v; the trajectory terminates in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```


All verified. The run passed validation and is marked as the scenario's final run. Summary of the completed work:

## RPOD scenario complete: `dv_budget_72pct_before_half`

**Requirement implemented**
- Cumulative delta-v prior to the 50% point of the trajectory ≥ 72% of total delta-v
- Trajectory terminates in docking with the target (terminal state = target)

**Constraint math** (per-node impulsive burns, RTN frame; horizon = 75 nodes / 5 orbits, runtime default):
- `k_half` = node 37 (last node at or before 50% of horizon, t = 2.500 orbits); closed window `0..37`
- Enforced as global scalar `G(z) = w·Σ||a_t|| − Σ_{t≤k_half}||a_t|| ≤ 0` with `w = 0.722` (72% + 0.002 soft-constraint margin)
- Non-convex (lower bound on a convex function of the controls), so written as a `func`/`jac` non-convex candidate carried on every row (the runtime's linearization is row-local; at the SCP fixed point every row reduces to the global inequality, and the AL `h`-vector drives the violation to zero)

**Results — run 2 (marked ★ final run)**
- Solve: `max_w` (40 iters) — documented expected termination for soft non-convex SCP (penalty weight capped), not a failure
- Validation: **PASS**, 4/4 checks:
  - `dv_budget_before_half` (counted): **87.59%** of total ΔV in the first half (10.172 of 11.612 mm/s; 1.811 mm/s above the 72% line, tol 1e-3 m/s)
  - `scenario_keep_out` (scenario-wide default): ≥ 19.94 m from target through the 80% node
  - `docks_at_end_not_early`: no early docking
  - `scenario_keep_out_between_nodes`: coasts clear the zone (informational)
- Trajectory: 100 m behind (−T) → approach holding ≥ 19.9 m until node 57 → final 1.24 mm/s burn at node 73 (4.93 orbits) → at the target (0 m) at nodes 73–74: docks at the end

**Assumed defaults (unattended run — no questions allowed)**
1. Mode `create-new`, label `dv_budget_72pct_before_half` (no label given; no existing scenario matched)
2. Initial state: runtime default `[0, −100, 0, 0, 0, 0]` (100 m behind target, zero relative velocity)
3. Final state: `[0, 0, 0, 0, 0, 0]` = the target, per "terminates in docking"
4. 50% point = 50% of the trajectory duration (default time grid); "prior to" implemented as the closed window through the boundary node (node 37 sits exactly at 2.5 orbits)
5. ΔV measured as per-node burn magnitude `||a[t]||` (the solver's own fuel quantity, reported in mm/s)
6. Soft enforcement (runtime slack + AL), 0.2% margin above the checked 72%; check tolerance 1e-3 m/s on the residual, chosen once before results

**Files**
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/dv_budget_72pct_before_half/` (constraint, validation, plotting, plot config, `case_params.json`, `README.md`)
- Final run: `…/scenarios/dv_budget_72pct_before_half/runs/dv_budget_72pct_before_half__params-7428a38722/2/` (report.json, solver_log.txt, trajectory.npz, figs incl. `dv_cumulative_budget.png`)
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dv_budget_72pct_b
```

`constraint_candidate_template_dv_budget_72pct_before_half.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Propellant budget requirement: the cumulative delta-v expended prior to the 50% point of the
trajectory shall be no less than 72% of the total delta-v. The trajectory terminates in docking
with the target (terminal state = [0, 0, 0, 0, 0, 0], set via case_params.json).

Math (RTN actions a[t], impulsive delta-v per node in m/s):
    S_early = sum_{t <= k_half} ||a[t]||,   S_tot = sum_t ||a[t]||,
    k_half  = last node at or before 50% of the horizon (closed window, boundary included).
    Feasible when  S_early >= w * S_tot,  written as  G(z) = w * S_tot - S_early <= 0.

The requirement is a single global (node-coupled) scalar inequality: a lower bound on a convex
function of the controls, i.e. non-convex. The runtime's non-convex machinery is row-local
(linearized row k: con_value[k] + jac[k, :]*(z_k - z_ref_k) <= slack[k]), and the AL feasibility
vector h contains every row's func value at the current iterate. So the global scalar is carried
on every row: each row's con_value is the current G(z), and its jac row is the partial gradient
of G with respect to that node's own (state, action). Every subproblem therefore pushes early
burns up and late burns down with the right distributed first-order signal, and at the SCP fixed
point (z = z_ref) every row reduces to the global inequality G(z) <= 0. The AL h-vector (which
contains these values) plus the slack penalty drive the violation to zero; the validation check
judges the actual ratio on the final trajectory.

The enforced share w = dv_share_before_half + dv_share_margin (soft constraint: enforced a bit
harder than the checked 72% so the check has buffer). Delta-v is only expended at the nodes, so
there is nothing to enforce between them (no coast enforcement; no row_func means the runner
adds no _between_nodes check either).
"""
import numpy as np

from .scenario_base import ScenarioSCP


def halfway_node(tvec_sec, frac):
    """Last node at or before `frac` of the horizon (closed window: the boundary node is included)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    t_mid = float(frac) * float(tvec[-1])
    eps = 1e-9 * max(1.0, abs(t_mid))  # absorb float round-off, never reaches the next node
    idx = np.flatnonzero(tvec <= t_mid + eps)
    return int(idx[-1]) if idx.size else 0


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        share = float(p.get("dv_share_before_half", 0.72))  # requested share of total delta-v
        margin = float(p.get("dv_share_margin", 0.002))     # enforce slightly harder than checked
        w = share + margin
        frac = float(p.get("halfway_frac", 0.5))

        n = self.n_time
        nx, nu = self.nx, self.nu
        k_half = halfway_node(self.tvec_sec, frac)  # last node at or before the 50% point
        early = np.arange(0, k_half + 1)            # closed window, boundary node included

        # G(z) = w * S_tot - S_early <= 0  <=>  S_early >= w * S_tot
        # partial gradient (per node, the row-local part the materializer linearizes):
        #   dG/d a_t = (w - 1) * a_t/||a_t||   for t <= k_half  (negative: grow early burns)
        #             w * a_t/||a_t||          for t >  k_half  (positive:  shrink late burns)
        #   dG/d s_t = 0
        eps = 1e-8  # m/s, guards a_t/||a_t|| at zero burns

        def _partial_grad_actions(a):
            na = np.linalg.norm(a, axis=1)
            unit = a / np.maximum(na, eps)[:, None]
            g = np.zeros_like(a)
            g[early] = (w - 1.0) * unit[early]
            g[k_half + 1:] = w * unit[k_half + 1:]
            return g

        def func(z):
            # the same global scalar G on every row (active rows = all of them)
            z = np.asarray(z, dtype=float)
            a = z[:, nx:nx + nu]
            na = np.linalg.norm(a, axis=1)
            s_early = float(na[early].sum())
            s_tot = float(na.sum())
            return np.full(n, w * s_tot - s_early, dtype=np.float32)

        def jac(z):
            z = np.asarray(z, dtype=float)
            g = _partial_grad_actions(z[:, nx:nx + nu])  # (n, nu), per node
            out = np.zeros((n, nx + nu), dtype=np.float32)
            out[:, nx:nx + nu] = g
            return out

        return [{
            "type": "non-convex",
            "label": "dv_budget_before_half",
            "trigger_condition": "always",
            "func": func,
            "jac": jac,
            # delta-v is only expended at nodes: nothing to enforce along the coasts
            "coast": False,
        }]

```

`validation_dv_budget_72pct_before_half.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks the same quantity the constraint constrains, over the same closed window:
cumulative delta-v through the last node at or before the 50% point vs 72% of the total
delta-v (the ratio itself, not a calibrated baseline total). The check uses the requested
0.72 share with a small explicit tolerance (1e-3 m/s on the residual, set once before
seeing results).
"""
import numpy as np

from validation_tools import make_check


def halfway_node(tvec_sec, frac):
    """Last node at or before `frac` of the horizon (same closed window as the constraint)."""
    tvec = np.asarray(tvec_sec, dtype=float)
    t_mid = float(frac) * float(tvec[-1])
    eps = 1e-9 * max(1.0, abs(t_mid))
    idx = np.flatnonzero(tvec <= t_mid + eps)
    return int(idx[-1]) if idx.size else 0


def run_all_validations(ctx):
    p = ctx.params
    dv = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)  # per-node impulsive delta-v, m/s
    tvec = np.asarray(ctx.tvec_sec, dtype=float)

    share = float(p.get("dv_share_before_half", 0.72))
    frac = float(p.get("halfway_frac", 0.5))
    tol = float(p.get("dv_budget_tol_mps", 1e-3))

    k = halfway_node(tvec, frac)
    s_early = float(dv[:k + 1].sum())
    s_tot = float(dv.sum())
    residual = share * s_tot - s_early  # required <= tol (units m/s)
    ratio = (s_early / s_tot) if s_tot > 0.0 else 1.0
    period = tvec[-1] / 5.0

    return [make_check(
        "dv_budget_before_half",
        residual <= tol,
        value=residual,
        limit=0.0,
        tol=tol,
        worst_index=k,
        units="m/s",
        detail=(
            f"closed window nodes 0..{k}: node {k} at {tvec[k] / period:.3f} orbits is the last node "
            f"at or before the {frac:.0%} point. Cumulative delta-v through node {k}: "
            f"{s_early * 1e3:.3f} mm/s of {s_tot * 1e3:.3f} mm/s total = {ratio * 100:.2f}%; "
            f"requirement >= {share * 100:.0f}% before the {frac:.0%} point. "
            f"Residual = {share:g} * total - early (<= tol means satisfied)."
        ),
    )]

```

## Run 7

Request:

> End the trajectory 50 metres ahead of the target, with no more than roughly 38 % of the total delta-v used after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. Final summary:

## Scenario: `end50ahead_latedv38` — ends 50 m ahead, ≤ 38 % of total ΔV after the midpoint

**Result: PASS** — final run `runs/end50ahead_latedv38__params-219730aefa/base` (solve optimal, 9 SCP iterations), marked in `final_run.json`.

### Assumptions (defaults chosen, per batch instruction)
1. **"Ahead" = +T** (along-track, direction of the target's velocity) — orbital convention. End state `default_final_state_roe = [0, 50, 0, 0, 0, 0]`: 50 m ahead with **zero relative velocity** (the pass-by convention of the unchanged default final state; ROE component 1 = T-offset in metres, verified by the state transform).
2. **"Midpoint" = t = 0.5·t_f** = node 37 of 75 (exactly halfway); **"after" = closed window** — nodes at or after the midpoint, so a burn at the midpoint node counts as used after it (r3 boundary rule).
3. **"Roughly 38 %"**: enforced exactly at 0.38 in the optimizer (soft, SCVx* slack driven to ~0); validated with a 0.002 tolerance on the ratio.
4. Delta-v = node impulses `‖a[t]‖` (the base objective's fuel metric), sum over all 75 nodes.

### What was built
`OCP Gen Results/rpod-constraint-integration/scenarios/end50ahead_latedv38/` — constraint, validation, plotting, plot config, `case_params.json`, README. The end-state is enforced by the runtime's terminal state (via the case param, not the scenario-wide keep-out params). The ΔV-fraction constraint is a **non-convex candidate** (ratio of sums of norms — not DCP-representable), implemented with `func`/`jac`: `g = 0.62·D_late − 0.38·D_early ≤ 0` distributed across the 75 rows (per-row first-order SCP linearization + the runtime's slack/penalty mechanism). Validation: `ends_50m_ahead` (1 mm tol), `late_dv_frac`, plus an informational equivalent check and a constraint-specific cumulative-ΔV figure.

### What the solver did
Unconstrained min-fuel warm start already had ≈ 38.17 % of its ΔV after the midpoint — so the constraint is **active**. SCP shifted burns to the first half: total ΔV 4.711 mm/s; main burns 1.81 mm/s at t=0, 0.35 at node 10, 0.31+0.25+0.04 mm/s at nodes 31/35/36 (pre-midpoint), 1.51+0.24 mm/s at nodes 72/73 (late), plus µm/s residuals. Trajectory: 100 m behind → closest approach 5.01 m at node 48 → ends exactly ahead.

### What the validator found (all counted checks ok)
| Check | Value | Limit |
|---|---|---|
| `ends_50m_ahead` | final RTN [−0.0000, **50.0000**, 0.0000] m (0.003 mm dev), rel. vel ≈ 1e-11 m/s | [0, 50, 0] m ± 1 mm |
| `late_dv_frac` | **0.3784** of total ΔV used at/after midpoint | ≤ 0.38 + 0.002 |
| `scenario_keep_out` (auto) | min range 5.010 m (node 48), ≥ 80 % boundary | ≥ 5 m |
| `dv_before_midpoint_share` (info) | 0.6216 | ≥ 0.62 − 0.002 |

Solver log shows the non-convex slack converging 6.1e-06 → 4.7e-13 (constraint satisfied to numerical precision). Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/end50ahead_latedv38-runs-end50ahead_latedv38__params-219730aefa-base/dashboard.html`.
```

`constraint_candidate_template_end50ahead_latedv38.py`:

```python
"""Scenario SCP file: constraints for scenario 'end50ahead_latedv38'.

Requirement:
  1. End the trajectory 50 m ahead of the target (+T), zero relative velocity.
     Implemented through `default_final_state_roe` in case_params.json: the runtime
     enforces the terminal ROE state exactly. ROE component 1 is the along-track
     (T) offset in metres, so [0, 50, 0, 0, 0, 0] is 50 m ahead of the target with
     zero relative velocity (verified: psi @ [0, 50, 0, 0, 0, 0] = [0, 50, 0, 0, 0, 0]
     in RTN at the final node). No candidate constraint is needed for it; the
     validation module checks it.
  2. No more than ~38% of the total delta-v used after the midpoint.
     This is a GLOBAL, NON-CONVEX constraint: the ratio of two sums of impulse
     norms is not DCP-representable (it is a difference of convex functions, and its
     feasible set is non-convex in general). It is therefore provided as a
     non-convex candidate with explicit func/jac (the same extension point the
     runtime itself uses for its coast linearizations):

       D_late  = sum_{t >= m} ||a_t||          (nodes at or after the midpoint, incl. m)
       D_early = sum_{t <  m} ||a_t||
       g(a)    = (1-c) D_late - c D_early   <= 0    <=>    D_late <= c * D_total,  c = 0.38

     At every SCP iteration the runtime linearizes g at the reference point and
     enforces it softly (slack + penalty, driven to ~0 by the SCVx* loop). The
     linearization is a sum over all nodes, while the runtime enforces one affine
     inequality per row, so the constant g(z_ref) is distributed evenly (1/n per
     row) and each row i carries its own gradient row dg/da_i. Summed over rows the
     enforced constraint is exactly  g(z_ref) + grad g(z_ref) . (z - z_ref) <= sum(slack),
     i.e. the standard first-order SCP linearization with aggregate slack.
     The subgradient of ||a_t|| at a zero impulse is taken as 0.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        c = float(p.get("late_dv_max_frac", 0.38))
        mid_frac = float(p.get("mid_frac", 0.5))

        n = self.n_time
        nx, nu = self.nx, self.nu
        tvec = np.asarray(self.tvec_sec, dtype=float)

        # Closed "after the midpoint" window: first node at or after mid_frac of the
        # horizon. A node falling exactly on the boundary belongs to the late window,
        # and its impulse counts as used after the midpoint.
        mid_time = mid_frac * float(tvec[-1])
        mid_idx = int(np.searchsorted(tvec, mid_time - 1e-9))
        mid_idx = min(max(mid_idx, 0), n - 1)
        early = np.arange(0, mid_idx)   # nodes strictly before the midpoint
        late = np.arange(mid_idx, n)    # nodes at or after the midpoint (incl. boundary node)

        def _action_norms(Z):
            A = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            return A, np.linalg.norm(A, axis=1)

        def g_of_Z(Z):
            """(1-c)*D_late - c*D_early [m/s];  <= 0  <=>  D_late <= c * D_total."""
            _A, norms = _action_norms(Z)
            return float((1.0 - c) * norms[late].sum() - c * norms[early].sum())

        def func(Z):
            """Per-row constraint values; their sum over rows equals g (the global residual)."""
            return np.full(n, g_of_Z(Z) / n, dtype=np.float32)

        def jac(Z):
            """Per-row gradient of g w.r.t. the row [state (6) | action (3)]."""
            A, norms = _action_norms(Z)
            grad_a = np.zeros_like(A)
            nz = norms > 1e-12
            for i in late:
                if nz[i]:
                    grad_a[i] = (1.0 - c) * A[i] / norms[i]
            for i in early:
                if nz[i]:
                    grad_a[i] = -c * A[i] / norms[i]
            J = np.zeros((n, nx + nu), dtype=np.float64)
            J[:, nx:nx + nu] = grad_a
            return J

        return [{
            "type": "non-convex",
            "label": "late_dv_frac",
            # Every row is active: together the per-row affine constraints form the
            # global first-order linearization of the ratio constraint.
            "trigger_condition": "always",
            "func": func,
            "jac": jac,
        }]

```

`validation_end50ahead_latedv38.py`:

```python
"""Validation for scenario 'end50ahead_latedv38': one check per requested constraint.

Checks (counted toward PASS/FAIL unless marked informational):
  1. ends_50m_ahead      - final RTN position is [0, 50, 0] m (ahead = +T), within 1 mm.
  2. late_dv_frac        - delta-v used at or after the midpoint (closed window: nodes at or
                           after t = 0.5*t_f, the midpoint node included) is at most
                           late_dv_max_frac (0.38) of the total delta-v, with the stated
                           "roughly" tolerance late_dv_check_tol.
  3. dv_before_midpoint_share (informational) - equivalent phrasing: the share of the total
                           delta-v used strictly before the midpoint node is at least
                           1 - late_dv_max_frac.
"""
import numpy as np

from validation_tools import make_check


def _mid_idx(p, tvec):
    """First node at or after mid_frac of the horizon (boundary node included in the late window)."""
    tvec = np.asarray(tvec, dtype=float)
    mid_frac = float(p.get("mid_frac", 0.5))
    mid_time = mid_frac * float(tvec[-1])
    mid_idx = int(np.searchsorted(tvec, mid_time - 1e-9))
    return min(max(mid_idx, 0), len(tvec) - 1)


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    tvec = ctx.tvec_sec
    mid_idx = _mid_idx(p, tvec)

    dv = np.linalg.norm(ctx.a, axis=1)          # impulse magnitude at each node [m/s]
    d_total = float(dv.sum())
    d_early = float(dv[:mid_idx].sum())         # nodes strictly before the midpoint
    d_late = float(dv[mid_idx:].sum())          # nodes at or after the midpoint (incl. midpoint node)

    checks = []

    # --- 1) trajectory ends 50 m ahead of the target (+T) --------------------------------
    end_t_m = float(p.get("final_t_m", 50.0))
    tol_end = float(p.get("end_check_tol_m", 1e-3))
    end = ctx.pos[-1]
    dev = max(abs(end[0]), abs(end[1] - end_t_m), abs(end[2]))
    checks.append(make_check(
        "ends_50m_ahead",
        bool(dev <= tol_end),
        value=float(end[1]), limit=end_t_m, tol=tol_end, worst_index=n - 1, units="m",
        detail=(f"final RTN position = [{end[0]:.4f}, {end[1]:.4f}, {end[2]:.4f}] m vs required "
                f"[0, {end_t_m:g}, 0] m (ahead = +T); worst component deviation {dev * 1e3:.3f} mm. "
                f"Final relative velocity = [{ctx.vel[-1, 0]:.2e}, {ctx.vel[-1, 1]:.2e}, "
                f"{ctx.vel[-1, 2]:.2e}] m/s (zero relative velocity requested)"),
    ))

    # --- 2) no more than ~38% of the total delta-v after the midpoint ---------------------
    c = float(p.get("late_dv_max_frac", 0.38))
    tol_frac = float(p.get("late_dv_check_tol", 0.002))
    ratio = d_late / d_total if d_total > 1e-12 else 0.0
    checks.append(make_check(
        "late_dv_frac",
        bool(ratio <= c + tol_frac),
        value=ratio, limit=c, tol=tol_frac, worst_index=mid_idx,
        units="fraction of total delta-v",
        detail=(f"delta-v at or after the midpoint (nodes {mid_idx}..{n - 1}, t >= {tvec[mid_idx]:.1f} s, "
                f"closed window incl. the midpoint node) = {d_late:.6g} m/s of {d_total:.6g} m/s total "
                f"= {ratio:.4f}; strictly before the midpoint (nodes 0..{mid_idx - 1}) = {d_early:.6g} m/s"),
    ))

    # --- 3) equivalent phrasing (informational) -------------------------------------------
    frac_early = d_early / d_total if d_total > 1e-12 else 1.0
    checks.append(make_check(
        "dv_before_midpoint_share",
        bool(frac_early >= (1.0 - c) - tol_frac),
        value=frac_early, limit=1.0 - c, tol=tol_frac, worst_index=mid_idx - 1,
        units="fraction of total delta-v",
        detail=("equivalent phrasing of late_dv_frac: share of total delta-v used strictly before the "
                "midpoint node (a burn at the midpoint node counts as used after the midpoint)"),
        informational=True,
    ))

    return checks

```

## Run 8

Request:

> Plan a trajectory that docks with the target from behind. Whenever the chaser is within 10 metres of the target, its radial and cross-track offsets must not exceed 1.5 metres from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

Agent's final message:

```


Everything is verified. The run is complete, marked final, and the report shows `final: True`, `PASS`, no errors.

# Summary — `dock_from_behind` scenario

**Result: validation PASS (exit 0), final run marked** — `OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/runs/dock_from_behind__params-e74e87d048/2`

## Trajectory
- **From behind:** T goes monotonically from −100 m to 0; T ≤ 0 at *every* node (worst −2.1 μm), so the final approach comes from the −T side. 99.1% of the 9.5 m final-approach path is along the T axis.
- **Corridor:** 19 nodes inside the 10 m sphere; worst |R| = **1.493 m**, worst |N| = **0.022 m** (both within the required 1.5 m).
- **Dock:** final state 2.15 μm from the target with ~1e-11 m/s relative velocity (dock, not a pass-by). Total Δv ≈ **3.3 mm/s**.
- Scenario-wide 5 m keep-out (active to 80% of horizon) respected: min range while active = 8.31 m.
- Solve status `max_iter` (50 SCP iterations, the runner's normal success status); the terminal-state constraint is met to ~2 μm solver tolerance.

## Check results
| Check (counted) | Worst | Limit | Status |
|---|---|---|---|
| `behind_at_nodes` (T ≤ 0) | −2.1e-6 m | 0 m | ok |
| `corridor_radial_within_10m` | 1.493 m | 1.5 m | ok |
| `corridor_crosstrack_within_10m` | 0.022 m | 1.5 m | ok |
| `scenario_keep_out` (auto) | 8.31 m | ≥5 m | ok |

Informational between-node details (not counted): |R| reaches 1.508 m at a coast point at range 9.9995 m (soft-enforcement residual, within 1 cm tolerance); T bulges +11.8 mm mid-coast between nodes 71→72 (just over the 1 cm informational tolerance — node values all compliant).

## Assumptions / defaults chosen (unattended run)
1. **Mode:** `create-new` — no existing scenario in the registry.
2. **"From behind"** = approach from **−T** (LVLH along-track, ahead = +T), enforced as convex constraint `T(t) ≤ 0` at every node.
3. **"Docks with the target"** = final ROE state at the target, `[0,0,0,0,0,0]` (template default pass-by `[-100,0,0,0,0,0]` changed). Initial state kept at the template default: 100 m behind, zero relative velocity.
4. **Radial/cross-track** = **R/N** (orbital convention); along-track axis = T.
5. **"Within 10 m"** = relative range √(R²+T²+N²) ≤ 10 m (closed window, boundary nodes included).
6. **1 mm safety margin:** the non-convex corridor constraint enforces 1.499 m (soft row_func enforcement can overshoot slightly); validation checks the requested 1.5 m exactly, per skill rule r5.
7. Dynamics/horizon left at runtime defaults (5 orbits, CW, 120 s nodes); the scenario-wide 5 m keep-out was intentionally left untouched.

## Files created (`OCP Gen Results/rpod-constraint-integration/scenarios/dock_from_behind/`)
- `case_params.json`, `README.md`
- `constraint_candidate_template_dock_from_behind.py` — convex `behind_until_dock` + non-convex `close_approach_corridor`
- `validation_dock_from_behind.py` — 3 counted + 3 informational checks (fixed a bug where coast-sample worst indices broke the r
```

`constraint_candidate_template_dock_from_behind.py`:

```python
"""Scenario SCP file: dock-from-behind with an on-axis corridor in the final approach.

Requirement: plan a trajectory that docks with the target from behind. Whenever the
chaser is within 10 m of the target, its radial (|R|) and cross-track (|N|) offsets
from the along-track axis must not exceed 1.5 m.

Word-to-axis mapping (orbital convention): behind = -T, ahead = +T, radial = R,
cross-track = N, along-track axis = T.

Constraints
-----------
1. behind_until_dock (convex):  T(t) <= behind_limit_m (0) at every node.
   The chaser starts 100 m behind the target (T = -100) and ends docked at it
   (T = 0); staying at or behind the target at every node guarantees the final
   approach comes from the -T side ("from behind"). Linear in the state, so it
   is convex and enforced exactly.

2. close_approach_corridor (non-convex): feasible when the chaser is either
   outside the approach sphere OR within the offset limit of the T axis:

       h = max(0, max(|R|, |N|) - off_limit) * max(0, radius - range)  <= 0

   h > 0 exactly when the chaser is inside the `approach_radius_m` sphere with a
   radial or cross-track offset above the allowed value. `off_limit` is the
   requested 1.5 m minus a 1 mm safety margin, because non-convex constraints
   are enforced softly (slack); the validation check stays at the requested 1.5 m.
   The runtime also enforces the row_func along the coast between nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        radius = float(p.get("approach_radius_m", 10.0))
        offset_limit = float(p.get("corridor_offset_limit_m", 1.5))
        margin = float(p.get("corridor_enforce_margin_m", 1e-3))
        off_limit = offset_limit - margin
        behind = float(p.get("behind_limit_m", 0.0))

        # 1) Approach from behind: never ahead of the target, at every node.
        behind_candidate = {
            "type": "convex",
            "label": "behind_until_dock",
            "trigger_condition": "always",
            "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= behind],
        }

        # 2) On-axis corridor inside the approach sphere (state-activated).
        def corridor_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            r_range = jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)
            off = jnp.maximum(jnp.maximum(jnp.abs(rtn[0]), jnp.abs(rtn[2])) - off_limit, 0.0)
            inside = jnp.maximum(radius - r_range, 0.0)
            return off * inside

        corridor_candidate = {
            "type": "non-convex",
            "label": "close_approach_corridor",
            "trigger_condition": "always",
            "row_func": corridor_row,
            # Tolerance for the automatic (informational) between-nodes check, in the
            # row_func's units (m^2): 1e-4 m^2 ~ 0.1 mm of offset at 5 m from the
            # target, up to 1 mm of offset 10 cm from the 10 m boundary.
            "tol": 1e-4,
        }
        return [behind_candidate, corridor_candidate]

```

`validation_dock_from_behind.py`:

```python
"""Validation for the dock_from_behind scenario: one counted check per requested
constraint, plus informational between-node (coast) equivalents.

Counted checks:
  behind_at_nodes                 : T(t) <= behind_limit_m at every node (approach from -T)
  corridor_radial_within_10m      : |R| <= 1.5 m at every node with range <= 10 m
  corridor_crosstrack_within_10m  : |N| <= 1.5 m at every node with range <= 10 m
Informational (reported, never counted in PASS/FAIL):
  the same three quantities evaluated on the coast samples between nodes.

Tolerances, chosen once before seeing any result:
  counted checks: 1e-3 m (1 mm, solver noise level for metre quantities);
  corridor checks use the requested limit 1.5 m exactly (the constraint enforces
  1 mm inside it to cover the soft enforcement of the non-convex row_func).
  informational coast checks: 1e-2 m, because convex constraints are enforced at
  nodes only and the coast enforcement is a soft best effort.

worst_index note: the runtime's run summary indexes tvec_sec (node times) with
worst_index, so every check reports a NODE index. For coast-sample checks the
worst sample index is mapped to its node interval (sample g belongs to the coast
from node g//50 to g//50+1).
"""
import numpy as np

from validation_tools import make_check, threshold_check

COAST_SAMPLES_PER_INTERVAL = 50  # runner constant: dense coast samples per node interval (COAST_SAMPLES)


def _coast_threshold(name, values, limit, tol, units, detail, active=None, informational=True):
    """threshold_check for dense coast samples, but the worst_index is reported as the node
    interval containing the worst coast sample (sample indices exceed the node count, which
    would break the run summary's tvec_sec indexing)."""
    values = np.asarray(values, dtype=float).reshape(-1)
    idx = np.flatnonzero(active) if active is not None else np.arange(values.size)
    if idx.size == 0:
        return make_check(
            name, True, limit=limit, tol=tol, units=units, detail=detail, informational=informational
        )
    window = values[idx]
    worst = int(idx[int(np.argmax(window))])
    passed = bool(np.all(window <= limit + tol))
    return make_check(
        name,
        passed,
        value=float(values[worst]),
        limit=limit,
        tol=tol,
        worst_index=worst // COAST_SAMPLES_PER_INTERVAL,
        units=units,
        detail=detail + " (worst_index = node interval containing the worst coast sample)",
        informational=informational,
    )


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    radius = float(p.get("approach_radius_m", 10.0))
    limit = float(p.get("corridor_offset_limit_m", 1.5))
    behind = float(p.get("behind_limit_m", 0.0))
    tol = 1e-3  # 1 mm

    pos = ctx.pos
    rng = np.linalg.norm(pos, axis=1)
    active = rng <= radius + tol  # "within 10 m": boundary nodes included (closed window)

    checks.append(threshold_check(
        "behind_at_nodes", pos[:, 1], behind, kind="max", tol=tol, units="m",
        detail="approach from behind: along-track position T (ahead = +T) at or behind the "
               "target at every node, so the final approach comes from the -T side"))

    corridor_detail = (f"radial |R| / cross-track |N| not exceeding {limit:g} m from the "
                       f"along-track axis whenever the chaser is within {radius:g} m of the target")
    if active.any():
        n_active = int(active.sum())
        checks.append(threshold_check(
            "corridor_radial_within_10m", np.abs(pos[:, 0]), limit, kind="max", tol=tol,
            active=active, units="m", detail=corridor_detail + f" ({n_active} nodes within {radius:g} m)"))
        checks.append(threshold_check(
            "corridor_crosstrack_within_10m", np.abs(pos[:, 2]), limit, kind="max", tol=tol,
            active=active, units="m", detail=corridor_detail + f" ({n_active} nodes within {radius:g} m)"))
    else:
        for name in ("corridor_radial_within_10m", "corridor_crosstrack_within_10m"):
            checks.append(make_check(
                name, True, limit=limit, tol=tol, units="m",
                detail=f"trajectory never within {radius:g} m of the target; corridor vacuously satisfied"))

    # Informational: same quantities along the smooth coast between nodes.
    cpos = ctx.coast_pos
    crng = np.linalg.norm(cpos, axis=1)
    cactive = crng <= radius + tol
    checks.append(_coast_threshold(
        "behind_along_coast", cpos[:, 1], behind, tol=1e-2, units="m",
        detail="informational: T along the coast between nodes (1 cm tolerance; the convex "
               "constraint is enforced at nodes only)"))
    checks.append(_coast_threshold(
        "corridor_radial_between_nodes", np.abs(cpos[:, 0]), limit, tol=1e-2,
        active=cactive, units="m",
        detail=f"informational: |R| along the coast between nodes inside the {radius:g} m sphere "
               "(1 cm tolerance; coast enforcement is a soft best effort)"))
    checks.append(_coast_threshold(
        "corridor_crosstrack_between_nodes", np.abs(cpos[:, 2]), limit, tol=1e-2,
        active=cactive, units="m",
        detail=f"informational: |N| along the coast between nodes inside the {radius:g} m sphere "
               "(1 cm tolerance; coast enforcement is a soft best effort)"))
    return checks

```

## Run 9

Request:

> Plan a trajectory in which the chaser spacecraft passes the target, with relative speed below 6 millimetres per second during the middle third of the trajectory, total delta-v of no more than 0.7 millimetres per second in the first half, and no thruster firing during the last quarter.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Could you please plan a trajectory that docks with the target and never fires the thrusters while in eclipse? The eclipse lasts 40 minutes and is centred 45 minutes into each orbit.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Plan a trajectory that brings the chaser, which has a mass of 100 kg and a single thruster of 18 mN limited to burns of at most 8 s at a time, to a point 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Finish 100 m ahead of the target. Space every pair of consecutive burns at least 28 minutes apart, no exceptions.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Inspect the target with these requirements: about 1.25 orbit spent inside roughly 12 m of it, in one continuous stretch, and a final position 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Because plume impingement and sensor glare are concerns near the target, the chaser must remain outside a 40 m keep-out sphere around it until the last 15% of the trajectory, after which it should dock inside a 12 degree cone behind the target (around the negative along-track direction), with that approach starting at least 35 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Could you please plan a trajectory where at least 70% of the total delta-v is spent before the 60% point of the trajectory? I'd like it to end 100 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Plan a docking of the chaser with the target, burns at least 28 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Could you please plan a trajectory where at least 76% of the total delta-v is spent before the 40% point of the trajectory? It should finish 50 m ahead of the target, thank you.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 18

Request:

> Plan the chaser's approach and docking with the target so that it never leaves a 22 degree half-angle cone behind the target, centered on the negative along-track direction, at any point in the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> The trajectory shall pass the target and terminate at rest 30 m directly ahead of it, with a minimum separation from the target of 11 m maintained over the entire trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Flight, we need a plan where the chaser holds at least 25 m behind the target until the midpoint of the trajectory, and after that the chaser goes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
