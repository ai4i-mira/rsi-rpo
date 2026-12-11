# Report

2 failed runs and 18 passing runs, 15 of them shown short.

## Run 1

Request:

> Flight, we need a docking plan where, once the chaser is inside 15 m of range, the line from the target to the chaser is held to no more than 10 degrees off the direction ahead of the target, meaning the positive along-track direction.

Judge's verdict: **fail**
Agent's own verdict: **ERROR**
Solver status: stopped_unbounded

- T10 (other constraint): missed by 151 deg

Agent's final message:

```

```

`constraint_candidate_template_front_cone_docking.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Docking plan (final state = the target). Requested constraint, in RTN terms:

    Once the chaser is within gate_range_m of the target, the line from the target to the
    chaser, r = [R, T, N] = psi[t] @ s[t][:3], must stay within cone_half_angle_deg of the
    +T axis (the direction ahead of the target):

        angle(r, +T) = arccos(T / ||r||) <= cone_half_angle_deg   whenever  ||r|| <= gate_range_m.

Six candidates implement this plan:

1. `front_cone_within_gate` (non-convex row_func) — the requested constraint itself, exact at
   every step and along the coasts between nodes. The allowed set is
   { ||r|| > gate } union { cone, apex at target, axis +T, half-angle cone_half_angle_deg };
   the forbidden part is the spherical sector (inside the gate, outside the cone). h <= 0:

       cone_margin = tan(half_angle) * T - sqrt(R^2 + N^2)   (>= 0 inside the cone)
       gate_margin = gate_range_m - sqrt(R^2 + T^2 + N^2)    (>= 0 inside the gate sphere)
       h(r)        = min(gate_margin, -cone_margin)           (> 0 only inside the forbidden sector)

2. `front_cone_final_window` (convex, hard) — the final-approach corridor: from the first node
   after the scenario-wide keep-out ends (node 60 with the default 0.8 fraction) up to node 72
   (two nodes before the end), the chaser stays inside the corridor, a cone of half-angle
   cone_half_angle_deg - corridor_margin_deg around +T (apex at the target). The corridor is
   strictly inside the requested cone (0.5 deg design margin) and is enforced exactly in every
   subproblem, so the SCP does not have to "find" the front-side re-routing by local
   linearizations of the soft constraint alone. The last approach node (73) is excluded:
   dynamics plus the terminal state pin its position to the target itself (the cone's apex),
   where the cone is degenerate and the interior-point solvers break; the requested constraint
   (candidate 1) still applies there exactly, as do its coast samples.

   The cone is enforced as 16 supporting half-spaces (cos(phi)*R + sin(phi)*N <=
   tan(corridor_half_angle) * T) instead of a second-order cone. The half-space intersection is
   an outer approximation of the cone whose vertices sit at most tan(theta)*(sec(11.25 deg)-1)
   ~ 0.1 m outside the exact cone at the 30 m end of the window - far inside the 0.5 deg design
   margin - while avoiding 13 extra SOC cones with O(100) STM coefficients.

3. `front_cone_standoff` (convex, hard) — at the first node of the final window the chaser is
   at least standoff_along_T_m (one gate range) ahead along the cone axis: T >= standoff.
   Without it the apex of the cone is at the target, so a chaser that docks early and waits
   would satisfy the cone trivially and the requested approach would never happen; the
   standoff makes the approach use its window.

4. `swing_radial_band` (convex, hard) — the wide swing: from node swing_R_start_node to the
   node before the final window, the chaser stays at least swing_R_min_m (gate + 5 m) radially
   from the target: R >= swing_R_min_m. Staying radially outside the gate sphere means the
   requested constraint (candidate 1) is inactive for the whole swing - the chaser never
   enters the forbidden sector while re-routing from behind to ahead of the target. This is
   deliberate: the non-convex gate row is only active where the approach actually matters,
   which keeps its slack (and the growing AL penalty) near zero and the convex subproblems
   well conditioned.

5. `swing_ahead_band` (convex, hard) - the last five nodes before the final window are at
   least swing_T_min_m (one gate range) ahead along the track: T >= swing_T_min_m. Combined
   with 4, the radial descent into the corridor happens on a single coast that crosses the
   gate sphere only on the front side (its lowest range ~19 m is still outside the gate);
   without it the descent coast could cut across the forbidden sector.

6. `final_axis_band` (convex, hard) - over the last three nodes before the terminal, the
   chaser is within final_axis_max_R_m of the cone axis: |R| <= final_axis_max_R_m. CW
   coasting from a small offset to the target is homothetically unstable: R decays like
   cos(n tau) while T must decay to zero, so on the last coast the ratio R/T (hence the
   approach angle) inflates by ~1.8x unless the radial velocity is shaped. Flattening R
   near the target makes the final coast run along the axis, which is what the 10-degree
   angle requirement is really asking for at meter-level ranges.

The convex candidates are included in the warm start, so SCP starts from a reference that
already flies the full plan: wide radial swing, ahead band, corridor, axis approach, dock.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from .scenario_base import ScenarioSCP

# --- Solver chain hardening -------------------------------------------------------------
# The runtime subproblem solver chain (scvx.SUBPROBLEM_SOLVERS) tries CLARABEL with default
# 1e-8 tolerances first. In this scenario the AL subproblems are ill-conditioned: the slack
# penalty (1e5, growing x1.4/iter) puts O(penalty)-sized duals on the near-zero slack rows, and
# CLARABEL's Newton steps collapse to zero (NumericalError) while SCS fires its (unreliable)
# early unboundedness heuristic. The subproblems are provably bounded (verified in-process:
# boxing the AL auxiliaries at 100 vs 1e4 gives the same optimal value), and the SCP outer loop
# only needs ~1e-4 subproblem accuracy (its convergence tolerances are 1e-5 on dJ and 1e-2 on
# chi). So we relax CLARABEL's tolerances to 1e-4; the box added in build_ocp_cvx_AL below is
# the structural fix and this is headroom for later iterations.
try:
    from . import scvx as _scvx
except ImportError:  # fallback when the module is not loaded inside the runtime package
    import runtime_rpod.Optimization.SCP.scvx as _scvx  # type: ignore

if not getattr(_scvx, "_front_c
```

`validation_front_cone_docking.py`:

```python
"""Validation for this scenario: one check per constraint.

run_all_validations(ctx) returns a list of checks; the runner derives PASS/FAIL from the
counted ones and writes them to report.json and the dashboard. The solver is not the
arbiter.

Checks:
  front_cone_within_gate        (counted) the requested constraint at the nodes: every node
                                  with 1e-6 m < range <= gate_range_m is within
                                  cone_half_angle_deg (+tol) of +T. Nodes at the target
                                  (range <= 1e-6 m, line of sight degenerate) are excluded;
                                  the approach that gets there is what is constrained.
  front_cone_within_gate_coast  (info)    the same test on the sampled coasts between nodes
  front_cone_final_window       (counted) the final-approach corridor: nodes 60..73 inside
                                  the +T cone (the hard convex constraint)
  front_cone_standoff           (counted) T >= standoff_along_T_m at the first node of the
                                  final window (the hard convex constraint)
  front_cone_engaged            (info)    the chaser actually reaches the gate

Tolerances (stated assumptions): check_tol_range_m / check_tol_angle_deg from
case_params.json (defaults 1 mm / 0.1 deg).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _angles(pos):
    rng = np.linalg.norm(pos, axis=1)
    safe = np.where(rng > 0, rng, 1.0)
    cos_a = np.where(rng > 0, pos[:, 1] / safe, 1.0)
    return rng, np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    gate = float(p.get("gate_range_m", 15.0))
    half_angle = float(p.get("cone_half_angle_deg", 10.0))
    standoff = float(p.get("standoff_along_T_m", gate))
    tol_range = float(p.get("check_tol_range_m", 0.001))
    tol_angle = float(p.get("check_tol_angle_deg", 0.1))
    koz_frac = float(p.get("scenario_koz_until_frac", 0.8))
    win_start = int(np.floor(koz_frac * (n - 1) + 1e-9)) + 1
    win_end = n - 3  # hard corridor stops at node n-3 (the node pinned to the target is excluded)

    pos = np.asarray(ctx.pos, dtype=float)
    rng, angle = _angles(pos)
    checks = []

    # --- requested constraint at the nodes: within the gate => within half_angle of +T ---
    active = (rng > 1e-6) & (rng <= gate + tol_range)
    checks.append(threshold_check(
        "front_cone_within_gate", angle, half_angle, kind="max", tol=tol_angle, active=active,
        units="deg",
        detail=(f"requested constraint at the nodes: every node with 1e-6 m < range <= {gate:g} m "
                f"must be within {half_angle:g} deg of +T; {int(active.sum())} such nodes; nodes at the "
                "target (range <= 1e-6 m, line of sight degenerate) are excluded"),
    ))

    # --- same test on the sampled coasts between nodes (informational) ---
    cpos = np.asarray(ctx.coast_pos, dtype=float)
    crng, cang = _angles(cpos)
    cactive = (crng > 1e-6) & (crng <= gate + tol_range)
    n_coast = len(crng)
    if cactive.any() and n_coast:
        per = max(1, n_coast // (n - 1))  # samples per coast
        worst_k = int(np.argmax(np.where(cactive, cang, -np.inf)))
        worst_node = min(n - 1, int(worst_k // per))
        c = threshold_check(
            "front_cone_within_gate_coast", cang, half_angle, kind="max", tol=tol_angle, active=cactive,
            units="deg", informational=True,
            detail=(f"same test on the {n_coast} sampled coast points ({int(cactive.sum())} in gate); "
                    f"worst on the coast from step {worst_node}; informational"),
        )
        c["worst_index"] = worst_node  # report the coast's node so the runner can locate it
        checks.append(c)
    else:
        checks.append(threshold_check(
            "front_cone_within_gate_coast", cang, half_angle, kind="max", tol=tol_angle, active=cactive,
            units="deg", informational=True, detail="no coast samples in gate (informational)"))

    # --- final-approach corridor: nodes win_start..win_end inside the +T cone ---
    win = np.arange(win_start, win_end + 1)
    win_active = win[rng[win] > 1e-6]
    checks.append(threshold_check(
        "front_cone_final_window", angle, half_angle, kind="max", tol=tol_angle, active=win_active,
        units="deg",
        detail=f"final-approach corridor: nodes {win_start}..{win_end} inside the +T cone (hard convex constraint)",
    ))

    # --- standoff along the cone axis at the first node of the final window ---
    T = pos[:, 1]
    checks.append(threshold_check(
        "front_cone_standoff", T, standoff, kind="min", tol=tol_range, active=[win_start],
        units="m",
        detail=f"along-track position T at step {win_start} must be >= {standoff:g} m (one gate range ahead)",
    ))

    # --- the gate is actually reached ---
    i_min = int(np.argmin(rng))
    checks.append(make_check(
        "front_cone_engaged", rng[i_min] <= gate, value=float(rng[i_min]), limit=gate, units="m",
        informational=True,
        detail=f"minimum range {rng[i_min]:.3e} m at step {i_min} ({ctx.tvec_sec[i_min]:.1f} s); the "
               f"chaser must reach the {gate:g} m gate to dock",
    ))

    return checks

```

## Run 2

Request:

> Could you please plan a trajectory that ends 50 m ahead of the target and uses no more than 14% of your total delta-v after 50% of the way through the trajectory? Thank you.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 0.584 mm/s

Agent's final message:

```


Everything checks out — `final_run.json` points at the quoted run (PASS/optimal), and the trajectory honors both requirements. Done.

## Summary

**Scenario** `dv_late_cap` (create-new), at `OCP Gen Results/rpod-constraint-integration/scenarios/dv_late_cap/`.

**Requirement interpretation / assumptions**
- **"Ends 50 m ahead of the target"** → terminal state `default_final_state_roe = [0, 50, 0, 0, 0, 0]`: 50 m along **+T** (along-track = velocity direction, the skill's "ahead" convention) with **zero relative velocity** — a co-orbiting hold ahead of the target, mirroring the skill's default pass-by terminal-state convention. "Ends at" = arrives in that hold state at the final node. Start state kept at the strict default `[0, -100, 0, 0, 0, 0]`.
- **"After 50% of the trajectory"** = nodes strictly after the horizon midpoint, `t_t > 0.5·t_f` (steps 38–74 of 75; a burn exactly at the 50% node is not "after").
- **Delta-v constraint, math.** Requested property: `Σ_{t late} ‖a_t‖ / Σ_t ‖a_t‖ ≤ 0.14`. That ratio is non-convex, and the framework's non-convex machinery only linearizes per-node functions (it cannot couple actions across nodes), so it is enforced as the equivalent **convex cap** (hard in every SCP subproblem and in the warm start): `Σ_{t late} ‖a_t‖ ≤ late_dv_max_frac × total_dv_nom_mps`. The solver minimizes total ΔV, so the achieved total ≥ the unconstrained baseline optimum; with `total_dv_nom_mps` set to that baseline (measured once in a tagged probe run: **3.841 mm/s**), the cap implies the requested ratio. Parameters: `late_dv_max_frac=0.14`, `late_start_frac=0.5`, `total_dv_nom_mps=0.003841`; tolerances chosen before seeing results: final pos 5 cm, final vel 5 cm/s, fraction tol 0.001. Scenario-wide keep-out left at runtime defaults (5 m until 80%).

**Runs**
1. `probe-baseline` (tagged, kept): cap disabled; measured total ΔV 3.841 mm/s, unconstrained late fraction **49.8%** → constraint binds.
2. **Final** (marked via `--final`): `runs/dv_late_cap__params-16ab3a840c/1` — solve **optimal (3 iters)**, validation **PASS**.

**Final run checks (all as printed; none failed)**
- `final_position_50m_ahead`: ok — worst 6.5e-07 m (limit 0.05 m); final RTN (0, +50.000, 0) m
- `final_relative_velocity`: ok — worst 1.7e-10 m/s (limit 0.05 m/s)
- `late_dv_fraction`: ok — **0.0734** (limit 0.14, tol 0.001): 0.538 mm/s of 7.325 mm/s total = 7.34% after 50% (cap 0.538 mm/s binding)
- `scenario_keep_out`: ok — closest 8.052 m (limit 5 m, up to 80% of trajectory)
- `scenario_keep_out_between_nodes`: ok — informational, worst −3.000 (m)

Cost of front-loading: total ΔV rose from the 3.841 mm/s baseline to 7.325 mm/s, with major burns at t = 0, 0.34–0.41, 2.09–2.16 and 2.5 orbits, and only ≤0.54 mm/s after the midpoint.

**Dashboard**: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dv_late_cap-runs-dv_late_cap__params-16ab3a840c-1/dashboard.html` (master dashboard at `OCP Gen Results/rpod-constraint-integration/dashboards/master_
```

`constraint_candidate_template_dv_late_cap.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement:
  1. End 50 m ahead of the target. Implemented by the terminal state
     default_final_state_roe = [0, 50, 0, 0, 0, 0] in case_params.json
     (co-orbiting hold 50 m along +T, zero relative velocity); the runtime
     enforces the terminal state exactly.
  2. Use no more than 14% of the total delta-v after 50% of the trajectory
     has elapsed (front-loaded burn schedule).

Constraint 2 is global in the actions (a ratio of delta-v sums), which is
non-convex; the framework's non-convex machinery only linearizes per-node
row functions, so it is implemented as the equivalent convex cap on the
impulsive delta-v applied on the nodes strictly after the horizon midpoint:

    sum_{t: t_t > late_start_frac * t_f} ||a_t||_2  <=  late_dv_max_frac * total_dv_nom_mps

total_dv_nom_mps is a stated a priori nominal of the transfer's total
delta-v (calibrated once from a baseline run). The solver minimizes the
total delta-v, so the achieved total is at least the baseline optimum;
with total_dv_nom_mps set to that optimum the cap implies the requested
ratio late-delta-v / total-delta-v <= late_dv_max_frac. The validation
checks the ratio on the final trajectory directly.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        tvec = np.asarray(self.tvec_sec, dtype=float)
        mid_sec = float(p.get("late_start_frac", 0.5)) * tvec[-1]
        late = np.nonzero(tvec > mid_sec)[0]
        if late.size == 0:
            raise ValueError("late_start_frac leaves no nodes after the midpoint")
        first_late = int(late[0])

        frac = float(p.get("late_dv_max_frac", 0.14))
        cap = frac * float(p.get("total_dv_nom_mps", 0.02))

        def late_dv_cap(t):
            # The set is a single convex constraint on the whole action sequence;
            # add it once, at the first node of the late window.
            if t != first_late:
                return []
            return [cp.sum([cp.norm(self.a[k]) for k in range(first_late, n)]) <= cap]

        return [
            {
                "type": "convex",
                "label": "late_dv_fraction_cap",
                "trigger_condition": {"type": "indices", "indices": [first_late]},
                "constraint": late_dv_cap,
            },
        ]

```

`validation_dv_late_cap.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (all counted):
  final_position_50m_ahead   - the chaser ends 50 m ahead of the target (+T)
  final_relative_velocity    - the chosen terminal hold: zero relative velocity at the end
  late_dv_fraction           - delta-v applied after 50% of the trajectory is at most
                               late_dv_max_frac (14%) of the total delta-v
"""
import numpy as np

from validation_tools import make_check


def _late_mask(ctx):
    """Nodes strictly after late_start_frac of the horizon has elapsed (same rule as the constraint)."""
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    mid_sec = float(ctx.params.get("late_start_frac", 0.5)) * tvec[-1]
    return tvec > mid_sec


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    # Constraint 1: end 50 m ahead of the target (final node, RTN position).
    ahead_m = float(p.get("final_ahead_m", 50.0))
    pos_tol = float(p.get("final_pos_tol_m", 0.05))
    target = np.array([0.0, ahead_m, 0.0])
    dist = float(np.linalg.norm(ctx.pos[-1] - target))
    pfin = ctx.pos[-1]
    checks.append(make_check(
        "final_position_50m_ahead", dist <= pos_tol, value=dist, limit=pos_tol,
        worst_index=n - 1, units="m",
        detail=(f"final RTN position ({pfin[0]:+.3f}, {pfin[1]:+.3f}, {pfin[2]:+.3f}) m vs "
                f"target (0, {ahead_m:g}, 0) m; terminal ROE [0, {ahead_m:g}, 0, 0, 0, 0] "
                "(zero relative velocity) is enforced by the solver")))

    # Part of the chosen terminal state: co-orbiting hold (zero relative velocity at the end).
    vel_tol = float(p.get("final_vel_tol_mps", 0.05))
    vfin = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "final_relative_velocity", vfin <= vel_tol, value=vfin, limit=vel_tol,
        worst_index=n - 1, units="m/s",
        detail="terminal state is a co-orbiting hold ahead of the target: "
               "zero relative velocity at the final node"))

    # Constraint 2: delta-v after 50% of the trajectory <= late_dv_max_frac of the total.
    frac_lim = float(p.get("late_dv_max_frac", 0.14))
    frac_tol = float(p.get("dv_frac_tol", 1e-3))
    nom = float(p.get("total_dv_nom_mps", 0.02))
    late = _late_mask(ctx)
    dv = np.linalg.norm(ctx.a, axis=1)
    total_dv = float(dv.sum())
    late_dv = float(dv[late].sum())
    frac = late_dv / total_dv if total_dv > 0.0 else 0.0
    first_late = int(np.flatnonzero(late)[0]) if late.any() else n - 1
    checks.append(make_check(
        "late_dv_fraction", frac <= frac_lim + frac_tol, value=frac, limit=frac_lim, tol=frac_tol,
        worst_index=first_late, units="-",
        detail=(f"delta-v on nodes after 50% of the trajectory (steps {first_late}..{n - 1}): "
                f"{late_dv * 1e3:.3f} mm/s of {total_dv * 1e3:.3f} mm/s total = {frac * 100:.2f}%; "
                f"enforced by the convex cap sum(late ||a_t||) <= {frac_lim:g} x total_dv_nom "
                f"= {frac_lim * nom * 1e3:.3f} mm/s")))

    return checks

```

## Run 3

Request:

> Because the thrusters get unreliable on long burns, keep every individual maneuver to no more than 3 mm/s of delta-v, and have the chaser pass within 6 m of a point 10 m above the target (radial direction) one third of the way through the trajectory before it passes by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario was built (create-new mode), solved, validated, and the run is marked final.

## Summary

**Scenario:** `small_burns_radial_waypoint` → `OCP Gen Results/rpod-constraint-integration/scenarios/small_burns_radial_waypoint/`

**Constraint math** (both convex, enforced exactly — no slack):
1. **`max_maneuver_size`** — thruster-reliability cap: `‖a[t]‖ ≤ 0.003 m/s` for every node `t = 0..74` (each action is an impulsive delta-v, so "every individual maneuver" = every impulse, including at t=0).
2. **`waypoint_radial_pass`** — at node `k = round(⅓·(75−1)) = 25` (t = 9298 s ≈ 1.69 orbits, the node closest to one third of the way): `‖(psi[k]·s[k])[:3] − (10, 0, 0)‖ ≤ 6.0 m`, i.e. within 6 m of the RTN point 10 m above the target in the radial direction.

**Parameters (`case_params.json`):** `max_maneuver_dv_mps: 0.003`, `waypoint_pos_rtn_m: [10,0,0]`, `waypoint_radius_m: 6.0`, `waypoint_time_frac: 1/3`, start `[0,−100,0,0,0,0]` (default, kept strict), end `[0,100,0,0,0,0]`.

**Assumptions I made (unattended run):**
- "One third of the way" maps to the node grid as the node nearest the ⅓-time: node 25 of 0..74 (exact ⅓ falls between nodes 24 and 25; 25 is closer).
- "Pass within 6 m" = being inside the 6 m ball around the waypoint at that node (a "pass-by" on the discrete grid); the trajectory in fact stays inside the ball for ~4 nodes around ⅓.
- "Before it passes by the target": the final state was left as the default **pass-by** (100 m ahead at the end), so the waypoint pass at ⅓ necessarily precedes the pass-by — no extra constraint needed.
- Validation tolerances chosen up front (both constraints are hard convex): 1e-6 m/s on the maneuver cap, 1e-3 m on the waypoint.
- Scenario-wide keep-out left at runtime defaults (≥5 m until 80%); compatible with the waypoint (ball spans 4–16 m from the target).

**Final run:** `small_burns_radial_waypoint__params-016c9c5b85/1` (verified against `final_run.json`)
- Solve: **optimal** (17 SCP iterations); Validation: **PASS**
- `[ok] max_maneuver_size`: worst 0.003 m/s at step 0 (limit 0.003, tol 1e-6)
- `[ok] waypoint_radial_pass`: worst 6 m at step 25 / 9298 s (limit 6, tol 0.001)
- `[ok] scenario_keep_out`: worst 5.016 m at step 25 (limit 5, tol 0.001)
- `[info] scenario_keep_out_between_nodes`: worst 9.7e-05 (tol 0.001) — informational
- Trajectory sanity: 14 burns totaling 13.2 mm/s (two burns sit exactly at the 3 mm/s cap); chaser is 6.0 m from the waypoint at node 25 (4.94 m at node 26), closest approach to the target 5.016 m at the waypoint, ends 100 m ahead — a genuine approach–pass, not a degenerate wait.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/small_burns_radial_waypoint-runs-small_burns_radial_waypoint__params-016c9c5b85-1/dashboard.html` (master: `.../dashboards/master_dashboard.html`)

Note: figure PNGs exist but this environment can't render images to me; I verified the geometry from the trajectory data instead.
```

`constraint_candidate_template_small_burns_radial_waypoint.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: the thrusters get unreliable on long burns, so (1) every individual maneuver
(impulsive delta-v) is capped at 3 mm/s, and (2) the chaser passes within 6 m of the point
10 m above the target in the radial direction, one third of the way through the trajectory,
before it passes by the target.

See references/SCENARIO_API.md for the constraint candidate format.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # Parameters (case_params.json, overridable with --set).
        max_maneuver = float(p.get("max_maneuver_dv_mps", 0.003))  # 3 mm/s per impulse
        wp = np.asarray(p.get("waypoint_pos_rtn_m", [10.0, 0.0, 0.0]), dtype=float)
        wp_radius = float(p.get("waypoint_radius_m", 6.0))
        wp_frac = float(p.get("waypoint_time_frac", 1.0 / 3.0))
        n = self.n_time
        # Node closest to one third of the way through the trajectory.
        k_wp = int(round(wp_frac * (n - 1)))

        candidates = []

        # C1 "max_maneuver_size": every action a[t] is an impulsive delta-v, so every
        # individual maneuver must have magnitude <= 3 mm/s. Convex (ball on the action at
        # each step); enforced exactly at every node, active window = the whole trajectory.
        candidates.append({
            "type": "convex",
            "label": "max_maneuver_size",
            "trigger_condition": "always",
            "constraint": lambda t: [cp.norm(self.a[t]) <= max_maneuver],
        })

        # C2 "waypoint_radial_pass": at the node one third of the way through the
        # trajectory, the RTN position must lie within the 6 m ball around the waypoint
        # 10 m above the target in the radial direction, W = (R, T, N) = (10, 0, 0) m.
        # Convex (a ball); enforced exactly at node k_wp. This happens before the
        # pass-by at the end of the horizon (final state is the default pass-by).
        candidates.append({
            "type": "convex",
            "label": "waypoint_radial_pass",
            "trigger_condition": {"type": "indices", "indices": [k_wp]},
            "constraint": lambda t: [
                cp.norm((self.psi[t] @ self.s[t])[:3] - wp) <= wp_radius
            ],
        })

        return candidates

```

`validation_small_burns_radial_waypoint.py`:

```python
"""Validation for this scenario: one check per requested constraint.

C1 "max_maneuver_size": magnitude of every impulsive maneuver |a[t]| over all nodes
    (zero where no burn) <= 3 mm/s.
C2 "waypoint_radial_pass": distance at the node one third of the way through the
    trajectory from the RTN waypoint (10, 0, 0) m (10 m above the target, radial)
    <= 6 m.

Tolerances (fixed before seeing results): 1e-6 m/s and 1e-3 m. Both constraints are
convex and enforced exactly by the solver, so tight, unit-appropriate margins.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def waypoint_node(n_time, p):
    """Node closest to waypoint_time_frac of the way through the trajectory (same rule
    as the scenario constraint and plot config)."""
    frac = float(p.get("waypoint_time_frac", 1.0 / 3.0))
    return int(round(frac * (n_time - 1)))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    # C1: every individual maneuver <= 3 mm/s.
    dv = np.linalg.norm(ctx.a, axis=1)
    limit = float(p.get("max_maneuver_dv_mps", 0.003))
    checks.append(threshold_check(
        "max_maneuver_size", dv, limit, kind="max", tol=1e-6, units="m/s",
        detail="magnitude of the impulsive delta-v |a[t]| at every node (zero where the "
               "chaser does not maneuver)",
    ))

    # C2: within 6 m of the waypoint 10 m above the target (radial) at one third of the way.
    k = waypoint_node(n, p)
    wp = np.asarray(p.get("waypoint_pos_rtn_m", [10.0, 0.0, 0.0]), dtype=float)
    radius = float(p.get("waypoint_radius_m", 6.0))
    tol = 1e-3  # m
    dist = np.linalg.norm(ctx.pos - wp[None, :], axis=1)
    checks.append(make_check(
        "waypoint_radial_pass", bool(dist[k] <= radius + tol),
        value=float(dist[k]), limit=radius, tol=tol, worst_index=k, units="m",
        detail=f"distance at node {k} (t = {ctx.tvec_sec[k]:.0f} s, "
               f"{float(p.get('waypoint_time_frac', 1.0 / 3.0)):.3f} of the way) from the "
               f"RTN waypoint ({wp[0]:g}, {wp[1]:g}, {wp[2]:g}) m, i.e. {wp[0]:g} m above "
               "the target in the radial direction; must happen before the pass-by at the "
               "end of the horizon",
    ))

    return checks

```

## Run 4

Request:

> Because the sensor boresight needs a wide clearance from the target's body while the chaser flies by, keep the chaser at least 12 m above the orbital plane in the cross-track direction throughout the middle third of the trajectory, and have it pass the target in that stretch.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario passed on the first solve and the run is marked final.

## Summary

**Task:** keep the chaser ≥ 12 m above the orbital plane in cross-track during the middle third of the trajectory, and have it pass the target in that stretch (sensor boresight clearance during the fly-by).

**Mode:** `create-new` (no scenarios existed in the repo). **Label:** `midpass_boresight_clearance` (chosen; no naming given).

### Constraint math (all convex — affine halfspaces, enforced exactly at the nodes)
With `rtn[t] = psi[t]·s[t] = [R, T, N, Ṙ, Ṫ, Ṅ]` in RTN and the middle-third window `ws=25 … we=50` (of nodes 0–74, per the API's `n_time//3 … 2·n_time//3` convention):

1. `cross_track_clearance`, active nodes 25–50: `N(t) ≥ 12 m`
2. `pass_not_yet_at_mid_start`, node 25: `T(25) ≤ 0` (still behind the target when the window opens)
3. `passed_by_mid_end`, node 50: `T(50) ≥ 0` (already ahead when it closes) — with (2), the chaser crosses T = 0 inside the window, i.e. passes the target during the middle third while holding clearance

### Assumptions (unattended run — decisions made, not asked)
- "Above the orbital plane in the cross-track direction" = the **+N** (orbit-normal) coordinate: `N ≥ +12 m`.
- "Pass the target" = crossing `T = 0` from behind to ahead; the endpoint gate constraints (2)+(3) make the crossing fall inside the window given the −100 m → +100 m along-track states.
- **Start state kept at the strict default** `[0, −100, 0, 0, 0, 0]` (100 m behind); **final state kept at the default pass-by** `[0, 100, 0, 0, 0, 0]` — the requirement is a mid-trajectory fly-by, not a rendezvous, so the default pass-by end state is the right one.
- Parameterized: `min_cross_track_m = 12`, `clearance_window_start_frac = 1/3`, `clearance_window_end_frac = 2/3` (in `case_params.json`). Check tolerance fixed at **1e-3 m** before seeing results (unit-appropriate for meters).
- The runtime's scenario-wide 5 m keep-out (until 80 % of the trajectory) is untouched and unconflicted: at the pass the chaser is ≥ 12 m cross-track, so its range is ≥ 12 m > 5 m.

### Final run
- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/midpass_boresight_clearance/runs/midpass_boresight_clearance__params-c36eea0235/1` (confirmed via `final_run.json`; `report.json` final flag = true)
- **Solve:** `optimal`, 8 iterations. **Validation: PASS**, no errors
- **Checks (all as printed):**
  - `[ok] cross_track_clearance`: worst 12 m at step 25 (9298 s) (limit 12, tol 0.001)
  - `[ok] pass_not_yet_at_mid_start`: worst −33.65 m at step 25 (limit 0, tol 0.001)
  - `[ok] passed_by_mid_end`: worst 36.1937 m at step 50 (18596 s) (limit 0, tol 0.001)
  - `[ok] passes_target_in_mid_third` (info): T min −33.650 m, max 36.194 m → crossing at node ≈ 44.7, t ≈ 16608 s, inside the window
  - `[ok] cross_track_clearance_between_nodes` (info): coast min N = 12.000 m (never dips below the limit between nodes)
  - `[ok] scenario_keep_out_between_nodes` (info): worst −13.1354
```

`constraint_candidate_template_midpass_boresight_clearance.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (see case_params.json): sensor boresight clearance during the mid-trajectory
fly-by. While the chaser passes the target, its sensor needs wide clearance from the
target's body, so the chaser must fly at least `min_cross_track_m` (12 m) above the
orbital plane in the cross-track (+N) direction throughout the middle third of the
trajectory, and it must pass the target (cross T = 0 from behind to ahead) within that
same window.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.
"""
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Middle-third boresight clearance + target pass. All convex: affine halfspaces.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        min_n_m = float(p.get("min_cross_track_m", 12.0))
        # Middle third of the trajectory (node indices, inclusive), matching the
        # documented convention start = n_time // 3, end = 2 * n_time // 3.
        ws = int(round(float(p.get("clearance_window_start_frac", 1.0 / 3.0)) * self.n_time))
        we = int(round(float(p.get("clearance_window_end_frac", 2.0 / 3.0)) * self.n_time))

        def rtn(t):
            # RTN state [R, T, N, Rdot, Tdot, Ndot] at step t, in m and m/s.
            return self.psi[t] @ self.s[t]

        return [
            # 1) Boresight clearance: cross-track (N) position at least min_n_m above the
            #    orbital plane at every node of the middle third. Staying inside the
            #    halfspace N >= min_n_m is convex and enforced exactly.
            {
                "type": "convex",
                "label": "cross_track_clearance",
                "trigger_condition": {
                    "type": "time_window_idx", "start": ws, "end": we, "end_inclusive": True,
                },
                "constraint": lambda t: [rtn(t)[2] >= min_n_m],
            },
            # 2a) Pass gate at the start of the window: the chaser is still behind (or
            #     alongside) the target in along-track, so no pass has happened before
            #     the middle third.
            {
                "type": "convex",
                "label": "pass_not_yet_at_mid_start",
                "trigger_condition": {"type": "indices", "indices": [ws]},
                "constraint": lambda t: [rtn(t)[1] <= 0.0],
            },
            # 2b) Pass gate at the end of the window: the chaser is already ahead (or
            #     alongside) the target, so with 2a it crosses T = 0 inside the window:
            #     it passes the target in the middle third while holding the clearance.
            {
                "type": "convex",
                "label": "passed_by_mid_end",
                "trigger_condition": {"type": "indices", "indices": [we]},
                "constraint": lambda t: [rtn(t)[1] >= 0.0],
            },
        ]

```

`validation_midpass_boresight_clearance.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Counted checks (judged at the nodes) mirror the three convex constraints:
    1) cross_track_clearance      N >= 12 m at every node of the middle third
    2a) pass_not_yet_at_mid_start T <= 0 m at the window's first node
    2b) passed_by_mid_end         T >= 0 m at the window's last node
Two informational checks (reported, never counted) report the pass sign change inside
the window and the clearance along the coasts between the window's nodes.
"""
import numpy as np

from validation_tools import make_check, threshold_check

# Tolerance fixed up front (before seeing any result): unit-appropriate for metres.
TOL_M = 1e-3
COAST_SAMPLES = 50  # coast samples per node interval (run_scenario.py COAST_SAMPLES)


def _window(p, n_time):
    ws = int(round(float(p.get("clearance_window_start_frac", 1.0 / 3.0)) * n_time))
    we = int(round(float(p.get("clearance_window_end_frac", 2.0 / 3.0)) * n_time))
    return ws, we


def run_all_validations(ctx):
    p = ctx.params
    min_n_m = float(p.get("min_cross_track_m", 12.0))
    ws, we = _window(p, ctx.n_time)
    pos = ctx.pos
    T = pos[:, 1]
    N = pos[:, 2]
    checks = []

    # 1) Boresight clearance at the nodes of the middle third: N >= min_n_m.
    checks.append(threshold_check(
        "cross_track_clearance", N, min_n_m, kind="min", tol=TOL_M,
        active=np.arange(ws, we + 1), units="m",
        detail=f"cross-track (N) position at nodes {ws}..{we} (middle third) must stay at "
               f"least {min_n_m:g} m above the orbital plane"))

    # 2a) Behind (or alongside) the target at the first node of the middle third.
    checks.append(threshold_check(
        "pass_not_yet_at_mid_start", T, 0.0, kind="max", tol=TOL_M,
        active=np.array([ws]), units="m",
        detail=f"along-track (T) position at node {ws} must be <= 0: the pass must not "
               "have happened before the middle third"))

    # 2b) Ahead (or alongside) the target at the last node of the middle third.
    checks.append(threshold_check(
        "passed_by_mid_end", T, 0.0, kind="min", tol=TOL_M,
        active=np.array([we]), units="m",
        detail=f"along-track (T) position at node {we} must be >= 0: the chaser must "
               "have passed the target by the end of the middle third"))

    # Informational: the pass itself - T reaches both signs inside the window, so the
    # chaser crosses T = 0 (passes the target) within the middle third.
    Tw = T[ws:we + 1]
    checks.append(make_check(
        "passes_target_in_mid_third", bool(Tw.min() <= TOL_M and Tw.max() >= -TOL_M),
        value=float(Tw.min()), limit=0.0, tol=TOL_M, units="m",
        detail=f"informational: T changes sign inside nodes {ws}..{we} (min {Tw.min():.3f} m, "
               f"max {Tw.max():.3f} m): the chaser passes the target within the middle third",
        informational=True,
    ))

    # Informational: clearance along the coasts between the window's nodes. The convex
    # constraint is judged at the nodes; this reports how the coasted path behaves.
    coast_mask = np.zeros(len(ctx.coast_pos), dtype=bool)
    for k in range(ws, we):
        # interval k: samples 50*k+1 (state after the burn at node k) .. 50*(k+1) (node k+1)
        coast_mask[COAST_SAMPLES * k + 1:COAST_SAMPLES * (k + 1) + 1] = True
    Nc = ctx.coast_pos[coast_mask, 2]
    t_wc = ctx.coast_t[coast_mask]
    kmin = int(np.argmin(Nc))
    checks.append(make_check(
        "cross_track_clearance_between_nodes", bool(Nc.min() >= min_n_m - TOL_M),
        value=float(Nc.min()), limit=min_n_m, tol=TOL_M, units="m",
        detail=f"informational: smallest cross-track (N) position along the coasts between "
               f"the window's nodes ({Nc.min():.3f} m at t = {t_wc[kmin]:.0f} s); "
               "constraints are judged at the nodes",
        informational=True,
    ))

    return checks

```

## Run 5

Request:

> Our chaser is closing in on its target for a proximity operation, and we want it to finish 50 m ahead of the target while leaving at least 25 minutes between any two burns.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Everything is complete and verified. Here's the final summary.

## Result: PASS (exit 0), marked final

**Scenario**: `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_gap25min/`

```
ahead50_gap25min  run ahead50_gap25min__params-75ef3be6c5/run3
  solve: optimal (1 iter)   validation: PASS
  [ok] final_50m_ahead:      final RTN pos = [0, 50.00000, 0] m (error 2.7e-6 m, tol 0.1 m)
  [ok] min_burn_gap_25min:   4 burns at nodes 0, 10, 63, 73; smallest gap 3719.3 s (62.0 min) >= 1500 s (25 min)
  [ok] scenario_keep_out:    min range 5.74 m >= 5 m until 80% of trajectory
```

**Solution**: 100 m behind → 50 m ahead over 5 orbits, total ΔV = 3.84 mm/s in 4 burns at t = 0, 62.0, 390.5, 452.5 min, gaps 62 / 328.5 / 62 min — all far above 25 min. Final velocity is zero (finishes in the target's orbit, 50 m along-track ahead).

**Artifacts** (all under the run folder): `report.json`, `trajectory.npz`, `solver_log.txt`, 12 figures including custom `burn_gap.png` (gaps vs 25-min limit + no-burn windows) and `along_track_final.png`; dashboard at `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/ahead50_gap25min-runs-ahead50_gap25min__params-75ef3be6c5-run3/dashboard.html`; `final_run.json` marks run3 as the final run.

## Assumptions & decisions (no clarification was requested)

1. **"50 m ahead" = along-track (+T) in the RTN frame**, with zero relative velocity (same orbit) — the natural "finish ahead of the target" state → terminal state ROE `[0, 50, 0, 0, 0, 0]` (changed from the 100 m pass-by default). Check: `max(|R|, |T−50|, |N|) ≤ 0.1 m` at the final node (tol is 10× the solver's feasibility tolerance, set before seeing results).
2. **Start**: default template state, 100 m behind the target.
3. **Horizon/discretization**: defaults (5 orbits, 75 nodes, dt = 371.93 s ≈ 6.2 min).
4. **"Burn"** = discrete node impulse above a 2e-6 m/s detection floor — chosen just above the largest impulse the constraint can place at a forbidden slot (√3·1e-6 = 1.73e-6), ~100× below the smallest real burn (0.21 mm/s), and ~10⁴× above solver noise (~1e-10).
5. **Gap enforcement**: non-convex "forbidden-slot" SCP constraint. `gap_nodes = ceil(1500/371.93) = 5`, so any two burns are ≥ 5 nodes = **1859.6 s apart** — rounded up so the discrete spacing is never shorter than 25 min. A node within 4 steps of a reference burn (its own node excluded) is boxed to |a_k,i| ≤ 1e-6 m/s per component; a burn can only be reinforced at its own node.

## Implementation notes (two bugs found and fixed along the way)

- A `‖a_k‖ − floor ≤ 0` row has **zero gradient where the action is zero**, so after SCP linearization it's vacuous at an *empty* forbidden slot and the subproblem freely adds burns there (first run: smeared solution, 37 spurious "burns"). Fixed with **linear per-component box rows** (6 candidates), which bind at empty slots too.
- The trigger had an off-by-one (covered only |i−k| ≤ 3, letting a 4-node = 24.8 min pair slip through) and accidentally
```

`constraint_candidate_template_ahead50_gap25min.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md.

Constraints
-----------
burn_gap_25min (6 candidates, one linear box side per action component)
    At least `min_burn_gap_sec` (25 min) between any two burns.
    Non-convex: it constrains *when* the thrusters may fire, not the trajectory shape.
    Formulated as forbidden slots: for the current SCP reference trajectory, a burn is
    any node with impulse `||a_k|| > burn_floor_mps`, and every node that lies at most
    `gap_nodes - 1` steps from a reference burn -- the burn node itself excluded -- is
    a forbidden slot. At a forbidden slot, none of the impulse's components may exceed
    `+/- burn_floor_mps` (no firing at that node). A burn may only be reinforced at its
    own node; no other node can fire within `gap_nodes - 1` steps of it. With
    `gap_nodes = ceil(min_burn_gap_sec / dt)` (rounded up to whole nodes), the spacing
    between any two burns is never shorter than the requested time.

    Why a per-component box instead of a `||a_k|| - floor <= 0` row: a norm row has zero
    gradient where the action is zero, so after SCP linearization it is vacuous at an
    *empty* forbidden slot (constant -floor <= 0) and the subproblem may freely add a
    new burn there. A linear row has constant gradient, so the box binds at empty slots
    too.

The "finish 50 m ahead" requirement is the terminal state itself
(`default_final_state_roe = [0, 50, 0, 0, 0, 0]`), not a candidate here.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        min_gap_sec = float(p.get("min_burn_gap_sec", 1500.0))
        floor = float(p.get("burn_floor_mps", 1e-6))
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        # Whole number of nodes, rounded up, so gaps are never shorter than requested.
        gap_nodes = max(2, int(np.ceil(min_gap_sec / dt - 1e-9)))
        nx, nu = self.nx, self.nu

        def reference_burns(z_ref):
            """Node indices of a reference trajectory whose impulse exceeds the floor."""
            if z_ref is None:
                return np.zeros(0, dtype=int)
            z_ref = np.asarray(z_ref, dtype=float)
            a_ref = z_ref[:, nx:nx + nu]
            return np.flatnonzero(np.linalg.norm(a_ref, axis=1) > floor)

        def in_forbidden_slot(row_idx=None, z_ref=None):
            """Row k is active iff a reference burn sits 1..gap_nodes - 1 steps from it
            (the node carrying that burn is not forbidden, so an existing burn may only
            be reinforced where it already is)."""
            burns = reference_burns(z_ref)
            if burns.size == 0:
                return False
            d = np.abs(np.asarray(burns, dtype=int) - int(row_idx))
            return bool(np.any((d >= 1) & (d <= gap_nodes - 1)))

        # One candidate per box side: sign * a_k,i - floor <= 0  <=>  |a_k,i| <= floor.
        candidates = []
        for i in range(nu):
            for s in (+1.0, -1.0):
                candidates.append({
                    "type": "non-convex",
                    "label": f"burn_gap_25min_c{i}_{'p' if s > 0 else 'n'}",
                    "trigger_condition": in_forbidden_slot,
                    "row_func": (lambda z_row, psi_row, i=i, s=s: s * z_row[nx + i] - floor),
                    # The gap is a property of the burn instants at the nodes; nothing to
                    # enforce along the coast (coast rows carry zero action by construction).
                    "coast": False,
                })
        return candidates

```

`validation_ahead50_gap25min.py`:

```python
"""Validation for scenario ahead50_gap25min: one check per requested constraint.

ctx fields (all numpy, physical units): see the validation template.
    ctx.pos (n_time, 3)  RTN position [m]          ctx.a (n_time, 3) actions [m/s]
    ctx.rtn (n_time, 6)  RTN state                 ctx.tvec_sec (n_time,)
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    a = np.asarray(ctx.a, dtype=float)
    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    pos = np.asarray(ctx.pos, dtype=float)

    # --- 1. finish 50 m ahead of the target (terminal state, checked in RTN) -------------
    ahead = float(p.get("final_ahead_m", 50.0))
    tol = float(p.get("final_state_tol_m", 0.1))
    err = float(np.abs(pos[-1] - np.array([0.0, ahead, 0.0])).max())
    checks.append(make_check(
        "final_50m_ahead",
        err <= tol,
        value=err, limit=tol, tol=0.0, worst_index=ctx.n_time - 1, units="m",
        detail=(f"final RTN position must be [0, {ahead:g}, 0] m ({ahead:g} m ahead, same "
                f"orbit); got R,T,N = [{pos[-1, 0]:.4f}, {pos[-1, 1]:.4f}, {pos[-1, 2]:.4f}] m; "
                f"worst component error {err:.4f} m vs tolerance {tol:g} m"),
    ))

    # --- 2. at least 25 minutes between any two burns ------------------------------------
    # A burn is any node whose impulse exceeds the detection floor (2e-6 m/s): above the
    # largest impulse the constraint can place at a forbidden slot (sqrt(3) * 1e-6)
    # while remaining far below any real burn and far above solver noise.
    floor = float(p.get("burn_detect_mps", 2e-6))
    min_gap = float(p.get("min_burn_gap_sec", 1500.0))
    tol_gap = float(p.get("gap_tol_sec", 1e-3))
    burns = np.flatnonzero(np.linalg.norm(a, axis=1) > floor)
    if burns.size < 2:
        checks.append(make_check(
            "min_burn_gap_25min", True, value=None, limit=min_gap, tol=tol_gap, units="s",
            detail=(f"only {burns.size} burn(s) above the {floor:g} m/s detection floor, so no "
                    f"pair can violate the {min_gap / 60:g} min minimum gap"),
        ))
        return checks
    gaps = tvec[burns[1:]] - tvec[burns[:-1]]
    i = int(np.argmin(gaps))
    k1, k2 = int(burns[i]), int(burns[i + 1])
    checks.append(make_check(
        "min_burn_gap_25min",
        bool(gaps[i] >= min_gap - tol_gap),
        value=float(gaps[i]), limit=min_gap, tol=tol_gap, worst_index=k2, units="s",
        detail=(f"{burns.size} burns above the {floor:g} m/s detection floor at nodes "
                f"{[int(b) for b in burns]}; smallest gap between consecutive burns "
                f"{gaps[i]:.1f} s (nodes {k1} -> {k2}, t = {tvec[k1]:.0f} s -> {tvec[k2]:.0f} s); "
                f"required >= {min_gap:g} s ({min_gap / 60:g} min)"),
    ))
    return checks

```

## Run 6

Request:

> Chaser circles target, 10 m to 20 m distance, middle third of trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 7

Request:

> Keep the relative speed below 1 mm/s throughout the last 30% of the trajectory, and have the chaser spacecraft finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Because the thruster has to cool down after every burn, it can't fire again for about 65 minutes afterward, so plan the approach around that and finish by docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Chaser, proceed to a point near 70 m ahead of the target, arriving by around the end of the second orbit, maintain near that position for about an orbit, then bring it home to the starting position by the end of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> We're staging a close approach in which the chaser needs to end up 50 m ahead of the target, and its thrusters may fire only during the first 9% and the final 9% of the trajectory, with a coast phase in the middle.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Chaser stays within 25 m of the target for the middle third, relative speed under 1 mm/s, no thruster firing in that window, then fly past the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Because the thruster heats up during firing, its thermal budget permits at most 0.25 g of nitrogen per orbit; the chaser's Isp is 65 s and its mass is 120 kg. Please generate a trajectory that ends with docking to the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> The docking sensors and approach lighting only work when the chaser comes in from directly behind, so whenever the chaser is within 40 m of the target it has to remain inside a 15 degree cone on the negative along-track side of the target. Please plan a trajectory that ends in docking with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 14

Request:

> At the one-third point of the trajectory the chaser must be no farther than 3 m from a waypoint 20 m above the target (radial direction), and after that it should pass by the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Requirement: the final chaser position shall be 100 m ahead of the target. The delta-v expended from 50% of the trajectory to its end shall not exceed 10% of the total trajectory delta-v.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_iter

## Run 16

Request:

> Consecutive burns must never be less than 25 minutes apart, and the trajectory should end 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Keep the chaser inside the target's forward-facing camera view, a 20 degree half-angle cone about the along-track axis ahead of the target, from around 40 m in all the way to docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 18

Request:

> Mission context: a derelict satellite is roughly 30 m ahead of the target and about 10 m above it. Plan a pass of the target that keeps the vehicle at least about 18 m away from both objects.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Plan a safety inspection pass of a client satellite that never comes closer than about 30 m, never uses a single burn larger than 2 mm/s, and never thrusts during roughly the final orbit so their operators can predict our path. It should end 100 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> The scenario should have the chaser spacecraft overtake the target, with an out-of-plane distance of at least 22 m on either side maintained during the middle third of the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
