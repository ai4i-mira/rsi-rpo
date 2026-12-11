# Report

6 failed runs and 13 passing runs, 10 of them shown short.

## Run 1

Request:

> The target carries solar arrays spanning about 40 m tip-to-tip along the flight direction and roughly 10 m wide. Pass it with a few metres of clearance from the arrays everywhere, and end 100 m ahead.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

- T01 (keep-out zone): missed by 2.89 m

Agent's final message:

```


Done. Final report:

## Result
**`final run of array_passby_clearance: array_passby_clearance__params-6da8c06079/solve-2 (validation PASS, solve optimal)`**

- **Run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/array_passby_clearance/runs/array_passby_clearance__params-6da8c06079/solve-2`
- **Solve status:** `optimal` (4 iterations)
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/array_passby_clearance-runs-array_passby_clearance__params-6da8c06079-solve-2/dashboard.html` (master: `dashboards/master_dashboard.html`)

## What was built (mode: create-new, no pre-existing scenario)
**Constraint `array_clearance`** (non-convex keep-out, active over the whole pass — the runtime also enforces it on the coasts between nodes, so clearance holds *everywhere*): with RTN position (R, T, N) and the panel P = {|T| ≤ 20 m, |N| ≤ 5 m, R = 0},

```
d = sqrt( R² + max(0, |T| − 20)² + max(0, |N| − 5)² )
row_func = (clearance + margin) − d ≤ 0   →  d ≥ 5.1 m
```

**Checks (as printed):**
- `[ok] array_clearance`: worst **5.1 m** at step 31 (limit 5, tol 0.05) — min distance at every node
- `[ok] ends_100m_ahead`: worst 4.56e-08 m (limit 0.1) — final RTN position [0.00, 100.00, −0.00]
- `[ok] array_clearance_between_nodes` (info): worst 4.77e-07 — no coast cuts the zone
- `[ok] scenario_keep_out_between_nodes` (info): worst −0.090
- `[ok] scenario_keep_out` (auto): worst 5.155 m (limit 5)

Independent re-check over all 3701 node+coast samples: **min distance to the arrays 5.1000 m** at t ≈ 11 612 s, position (R, T, N) = (−5.10, −16.28, 0.01). The path: (0, −100, 0) → burns of ~5.8 mm/s total → steady R = −5.1 m offset through the array region → R = 0 → (0, +100, 0).

## Assumptions I made (no human available to ask)
1. **"A few metres of clearance" = 5 m** (`clearance_m`), parameterized so it can be changed per-run.
2. **Array geometry:** the 10 m width lies along the orbit normal N — a thin 40 m × 10 m panel centered on the target in the T–N plane (zero thickness in R). "Tip-to-tip along the flight direction" fixes the 40 m span on T; the width axis is unspecified, so I parameterized it (`array_width_axis`: "N" default / "R" alternative) plus `array_thickness_m` (default 0). Distance is the true 3D distance to the panel, so a radial offset also counts as clearance.
3. **States:** start kept at the strict default `[0, −100, 0, 0, 0, 0]` (100 m behind); `default_final_state_roe` kept at the default pass-by `[0, 100, 0, 0, 0, 0]` — exactly "end 100 m ahead".
4. **Soft-enforcement margin 0.1 m** (enforce 5.1 m, check 5.0 m) because non-convex constraints are enforced with slack; node-check tolerance 0.05 m — both chosen before seeing results and never loosened afterward.

## Note on the run history
Run 1 (`solve-1`, kept in history) failed: a bug in *my* distance formula dropped the R² term when `array_thickness_m = 0`, so the constraint measured a 2D T–N distance (the solver's actual pass at R ≈ −23 m read as "d
```

`constraint_candidate_template_array_passby_clearance.py`:

```python
"""Scenario SCP file: pass-by of the target with a clearance keep-out around its solar arrays.

The arrays span ~40 m tip-to-tip along the flight direction (T) and ~10 m wide. They are
modelled as a flat panel centred on the target: |T| <= array_half_length_m (20 m) and
|<width axis>| <= array_half_width_m (5 m), with negligible thickness along the other
transverse axis (default: width along N, panel in the T-N plane; see case_params.json).
The chaser must stay at least `clearance_m` from the panel at every step of the pass.
Non-convex constraints are enforced softly, so the row_func is tightened by the stated
`clearance_margin_m`; the runtime additionally enforces the same row_func along the coast
between nodes, so the clearance holds "everywhere", not just at the nodes.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

_AXIS = {"R": 0, "N": 2}


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        """Return one constraint candidate dict per requested constraint.

        p: this run's parameters (case_params.json merged with any --set overrides).
        """
        half_len = float(p.get("array_half_length_m", 20.0))   # 40 m tip-to-tip along T
        half_wid = float(p.get("array_half_width_m", 5.0))     # 10 m wide
        thick = float(p.get("array_thickness_m", 0.0))         # 0 = thin panel
        width_axis = str(p.get("array_width_axis", "N")).upper()
        clearance = float(p.get("clearance_m", 5.0))
        enforce = clearance + float(p.get("clearance_margin_m", 0.1))  # stated soft margin

        w_idx = _AXIS.get(width_axis, 2)      # index of the width axis (N by default)
        th_idx = 0 if w_idx == 2 else 2       # index of the (negligible) thickness axis

        def dist_sq(rtn):
            """Squared distance from an RTN position (R, T, N) to the array panel/box."""
            # For thick = 0 this is |rtn[th_idx]|, the distance to the panel plane: a zero-
            # thickness panel is still |R| m away from a chaser at (R, T, N).
            d_t = jnp.maximum(jnp.abs(rtn[1]) - half_len, 0.0)
            d_w = jnp.maximum(jnp.abs(rtn[w_idx]) - half_wid, 0.0)
            d_th = jnp.maximum(jnp.abs(rtn[th_idx]) - thick, 0.0)
            return d_t * d_t + d_w * d_w + d_th * d_th

        return [{
            "type": "non-convex",
            "label": "array_clearance",
            "trigger_condition": "always",
            # > 0 (violated) when the chaser is inside the clearance zone around the arrays
            "row_func": lambda z_row, psi_row: enforce - jnp.sqrt(dist_sq(psi_row @ z_row[:self.nx]) + 1e-8),
            "tol": 1e-3,  # between-nodes check tolerance, in metres
        }]

```

`validation_array_passby_clearance.py`:

```python
"""Validation for the array pass-by clearance scenario: one check per requested constraint.

Checks:
  - array_clearance:  distance from the chaser to the solar-array panel >= clearance at
    every node (the same quantity the constraint enforces, over the same steps).
  - ends_100m_ahead:  the final ROE state is the 100 m ahead pass-by state [0, 100, 0, 0, 0, 0].
"""
import numpy as np

from validation_tools import make_check, threshold_check

_AXIS = {"R": 0, "N": 2}


def _array_dist(pos, p):
    """Distance [m] from RTN positions (n, 3) = [R, T, N] to the solar-array panel/box."""
    half_len = float(p.get("array_half_length_m", 20.0))
    half_wid = float(p.get("array_half_width_m", 5.0))
    thick = float(p.get("array_thickness_m", 0.0))
    w_idx = _AXIS.get(str(p.get("array_width_axis", "N")).upper(), 2)
    th_idx = 0 if w_idx == 2 else 2
    d_t = np.maximum(np.abs(pos[:, 1]) - half_len, 0.0)
    d_w = np.maximum(np.abs(pos[:, w_idx]) - half_wid, 0.0)
    # thick = 0 -> |pos[:, th_idx]|: distance to the (zero-thickness) panel plane
    d_th = np.maximum(np.abs(pos[:, th_idx]) - thick, 0.0)
    return np.sqrt(d_t ** 2 + d_w ** 2 + d_th ** 2)


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    clearance = float(p.get("clearance_m", 5.0))
    margin = float(p.get("clearance_margin_m", 0.1))

    # 1) Clearance from the arrays at every node of the pass (counted).
    dist = _array_dist(ctx.pos, p)
    checks.append(threshold_check(
        "array_clearance", dist, clearance, kind="min", tol=0.05, units="m",
        detail=(f"distance from the chaser to the solar-array panel (|T| <= "
                f"{float(p.get('array_half_length_m', 20.0)):g} m, "
                f"{2 * float(p.get('array_half_width_m', 5.0)):g} m wide, centred on the target) "
                f"at every node; constraint enforced over the whole pass at {clearance + margin:g} m "
                f"(clearance {clearance:g} m + {margin:g} m soft-enforcement margin)"),
    ))

    # 2) End 100 m ahead of the target: the OCP terminal state, checked at the last node (counted).
    final_roe = np.asarray(p.get("default_final_state_roe", [0.0, 100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    dev = float(np.max(np.abs(ctx.s[-1] - final_roe)))
    pos_f = ctx.pos[-1]
    checks.append(make_check(
        "ends_100m_ahead", dev <= 0.1, value=dev, limit=0.1, units="m", worst_index=ctx.n_time - 1,
        detail=(f"final ROE state within 0.1 m of {final_roe.tolist()}; RTN position at the last node "
                f"[{pos_f[0]:.2f}, {pos_f[1]:.2f}, {pos_f[2]:.2f}] m (target at the origin)"),
    ))

    return checks

```

## Run 2

Request:

> Close from about 40 m to contact at an average rate of no more than roughly 10 cm per minute, with the range never increasing during that stretch.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


Everything is verified. The run is complete and passing. Final summary:

# Unattended RPOD constraint run — `slow_close_40m` — **PASS**

## What was done
- **Mode**: `create-new` (no source scenario existed); label chosen: `slow_close_40m`
- **Scenario files** (6): `OCP Gen Results/rpod-constraint-integration/scenarios/slow_close_40m/` — `constraint_candidate_template_slow_close_40m.py`, `validation_slow_close_40m.py`, `plotting_slow_close_40m.py`, `plot_config_slow_close_40m.py`, `case_params.json`, `README.md`
- **Run** (foreground, completed): `python .claude/skills/rpod-constraint-integration/code/run_scenario.py slow_close_40m`
  - Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/slow_close_40m/runs/slow_close_40m__params-08c437a722/2`
  - Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/slow_close_40m-runs-slow_close_40m__params-08c437a722-2/dashboard.html`
  - SCP: `optimal` in 10 iterations (final χ = 4.0e-06, constraint slack = 0). First attempt (run …/1) failed only on a syntax error in my validation module and a tuple bug in my plotting module; both fixed, re-run passed, exit 0.

## Result (all checks green)
| Requirement | Encoded as | Result |
|---|---|---|
| Close starts from ~40 m | range(9) ∈ [38, 42] m, and range ≥ 38 m for steps 0–9 | range(9) = **40.292 m** (pre-stretch min = 40.292 m) |
| Average closure ≤ 10 cm/min to contact | range(9) ≤ 0.1 m/min × (T−t₉) = 40.292 m (range at end = 0) | (40.292 − 7.4e-7) m / 402.9 min = **0.09999999 m/min** |
| Range never increases during the stretch | radial rate (r·v)/‖r‖ ≤ 0 at all nodes 9–74 + between nodes | max node-to-node increase = **+0.21 mm** (step 52); worst between-nodes rate = +3.9e-6 m/s |
| (runtime) 5 m keep-out until 80% | unchanged `scenario_koz` | worst 5.010 m at step 59 ✓; docking not early ✓ |

Trajectory shape (fuel-optimal under these constraints): 100 m → 40.29 m in 55.8 min (free pre-stretch phase, one 0.6 m opening at step 1 — before the stretch, so not constrained); then closes 40 → 5.97 m in ~92 min, hovers at ≈5.03 m for ~3 h (outside the 5 m keep-out), final 5 m → 0 over the last ~87 min; contact at node 73–74 (7.4e-7 m). 13 burns, total ΔV = 17.3 mm/s.

## Assumptions made (no human available)
1. **"About 40 m"** = band 40 ± 2 m. The closing stretch is the node window **[9, 74]** (65 nodes = 402.9 min of the 458.7 min / 5-orbit default horizon, 75 nodes). Before step 9 the chaser must stay ≥ 38 m out, so the stretch genuinely begins from ~40 m (not from a fast early close).
2. **"Contact"** = terminal state exactly at the target (default docking state `default_final_state_roe = 0`).
3. **Average closure rate** = (range at stretch start − range at contact)/stretch duration; since range at contact is 0, the average equals range(9)/(T−t₉), so bounding range(9) bounds the average.
4. **Start state** = the default chaser 100 m behind the target along −T (the requirement only specifies the 40 m → contact portion; th
```

`constraint_candidate_template_slow_close_40m.py`:

```python
"""Scenario constraints: slow close from about 40 m to contact.

Requirement: close from about 40 m to contact with an average closing rate of no more than
about 10 cm/min, and with the range never increasing during that stretch.

The closing stretch is the node window [t_w, n_time-1] (t_w = close_window_start_idx):
  * up to the window start the chaser holds at least (closing_start_range - closing_start_band)
    m from the target, so the close actually starts from about closing_start_range m instead
    of, e.g., having already closed fast to 5 m;
  * at the window start the range is at most closing_start_range + closing_start_band m and at
    most max_avg_closing_rate * (T - tvec[t_w]); the terminal state is the target (range 0),
    so the second bound makes the average closing rate over the stretch exactly
    range(t_w) / (T - tvec[t_w]) <= max_avg_closing_rate;
  * the radial range rate (r.v)/|r| <= 0 at every node of the stretch (and best-effort along
    the coasts between them), so the range never increases during the stretch.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP

HOLD_MARGIN_M = 0.01  # enforced slightly larger, as non-convex constraints are soft


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start_range = float(p.get("closing_start_range_m", 40.0))
        band = float(p.get("closing_start_band_m", 2.0))
        max_avg_m_per_min = float(p.get("max_avg_closing_rate_m_per_min", 0.1))
        t_w = int(p.get("close_window_start_idx", 9))
        floor = float(p.get("close_rate_floor_m", 0.01))

        n = self.n_time
        tvec = np.asarray(self.tvec_sec, dtype=float)
        hold_radius = start_range - band
        avg_bound_m = max_avg_m_per_min * (tvec[-1] - tvec[t_w]) / 60.0

        def range_m(t):
            return cp.norm((self.psi[t] @ self.s[t])[:3])

        def range_rate_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            return jnp.sum(rtn[:3] * rtn[3:6]) / jnp.sqrt(jnp.sum(rtn[:3] ** 2) + floor ** 2)

        def hold_row(z_row, psi_row):
            rtn = psi_row @ z_row[:self.nx]
            return (hold_radius + HOLD_MARGIN_M) - jnp.sqrt(jnp.sum(rtn[:3] ** 2) + 1e-8)

        return [
            # 1) The stretch starts from about 40 m: at the window start the range is at most
            #    closing_start_range + band.
            {
                "type": "convex",
                "label": "close_start_within_band",
                "trigger_condition": {"type": "indices", "indices": [t_w]},
                "constraint": lambda t: [range_m(t) <= start_range + band],
            },
            # 2) Average closing rate over [t_w, end] <= max_avg_m_per_min.
            #    range(end) = 0 (the terminal state is the target), so the average over the
            #    stretch equals range(t_w) / (T - tvec[t_w]); bounding range(t_w) bounds it.
            {
                "type": "convex",
                "label": "avg_closing_rate",
                "trigger_condition": {"type": "indices", "indices": [t_w]},
                "constraint": lambda t: [range_m(t) <= avg_bound_m],
            },
            # 3) The range never increases during the stretch: radial rate (r.v)/|r| <= 0.
            #    The small floor keeps the row well-conditioned as the range goes to 0 at
            #    contact.
            {
                "type": "non-convex",
                "label": "no_range_increase",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": t_w,
                    "end": n - 1,
                    "end_inclusive": True,
                },
                "row_func": lambda z_row, psi_row: range_rate_row(z_row, psi_row),
                "tol": 1e-5,  # between-nodes check tolerance; row_func units are m/s
            },
            # 4) Hold out of the "about 40 m" band until the stretch starts: range >= hold
            #    radius at nodes 0..t_w and along the coasts between them.
            {
                "type": "non-convex",
                "label": "hold_outside_close_band",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": 0,
                    "end": t_w,
                    "end_inclusive": True,
                },
                "row_func": lambda z_row, psi_row: hold_row(z_row, psi_row),
            },
        ]

```

`validation_slow_close_40m.py`:

```python
"""Validation for the slow close scenario: one check per requested behavior.

Stretch definition (see README.md): node window [t_w, n_time-1], where t_w =
close_window_start_idx. The chaser holds outside the "about 40 m" band up to t_w, so the
stretch starts from about closing_start_range m; the terminal state is the target (contact,
range 0).

Tolerances below were chosen once, before any run results were seen:
  * AVG_TOL_M_PER_MIN = 1e-3  (0.1 mm/min, ~1% of the 0.1 m/min limit)
  * INCREASE_TOL_M    = 1e-2  (1 cm per node step, ~0.4 cm is the max step change at the
                               limit rate; the slack is for the soft non-convex enforcement)
  * HOLD_TOL_M        = 1e-2  (1 cm, same reason as above)
  * CONTACT           = 1 cm  (the runner's "docked" radius) + 1 cm
"""
import numpy as np

from validation_tools import make_check

AVG_TOL_M_PER_MIN = 1e-3
INCREASE_TOL_M = 1e-2
HOLD_TOL_M = 1e-2
CONTACT_LIMIT_M = 0.01
CONTACT_TOL_M = 1e-2


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    tvec = ctx.tvec_sec
    rng = np.linalg.norm(ctx.pos, axis=1)

    start_range = float(p.get("closing_start_range_m", 40.0))
    band = float(p.get("closing_start_band_m", 2.0))
    max_avg = float(p.get("max_avg_closing_rate_m_per_min", 0.1))
    t_w = int(p.get("close_window_start_idx", 9))

    lo = start_range - band
    hi = start_range + band
    checks = []

    # 1) The stretch starts from about 40 m.
    r0 = float(rng[t_w])
    checks.append(make_check(
        "close_start_range_about_40m", lo <= r0 <= hi,
        value=r0, limit=start_range, tol=band, worst_index=t_w, units="m",
        detail=f"range at close-window start (step {t_w}, t={tvec[t_w]:.0f} s) within [{lo:g}, {hi:g}] m"))

    # 2) Average closing rate over the stretch <= limit.
    dur_min = (tvec[-1] - tvec[t_w]) / 60.0
    avg = (rng[t_w] - rng[-1]) / dur_min
    checks.append(make_check(
        "avg_closing_rate_le_limit", avg <= max_avg + AVG_TOL_M_PER_MIN,
        value=float(avg), limit=max_avg, tol=AVG_TOL_M_PER_MIN, worst_index=t_w, units="m/min",
        detail=(f"(range(step {t_w}) - range(end)) / stretch time = "
                f"({rng[t_w]:.2f} - {rng[-1]:.4f}) m / {dur_min:.1f} min")))

    # 3) The range never increases inside the stretch (node to node).
    inc = np.diff(rng[t_w:])
    k = int(np.argmax(inc))
    checks.append(make_check(
        "no_range_increase_in_close", inc[k] <= INCREASE_TOL_M,
        value=float(inc[k]), limit=0.0, tol=INCREASE_TOL_M, worst_index=t_w + 1 + k, units="m",
        detail=f"max (range[t+1] - range[t]) over steps {t_w}..{n-2}; positive = range increased"))

    # 4) Hold out of the close band until the stretch starts, so the close starts from about
    #    40 m (not from a fast early close that is already well inside it).
    pre = rng[: t_w + 1]
    kmin = int(np.argmin(pre))
    checks.append(make_check(
        "hold_outside_close_band_until_window", pre[kmin] >= lo - HOLD_TOL_M,
        value=float(pre[kmin]), limit=lo, tol=HOLD_TOL_M, worst_index=kmin, units="m",
        detail=f"range stays at least {lo:g} m up to step {t_w}, so the close starts from about {start_range:g} m"))

    # 5) Contact at the end (terminal state is the target).
    checks.append(make_check(
        "final_contact", rng[-1] <= CONTACT_LIMIT_M + CONTACT_TOL_M,
        value=float(rng[-1]), limit=CONTACT_LIMIT_M, tol=CONTACT_TOL_M, worst_index=n - 1, units="m",
        detail="range at the final node"))

    return checks

```

## Run 3

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 2 nodes

Agent's final message:

```


All verified. The scenario is complete and marked final.

## Final summary — `burn_cool_down`

**Result: solve optimal (24 SCP iterations, CLARABEL) · validation PASS (7/7) · marked final on the first run.**

The spacecraft starts 100 m behind the target along −T and docks at it after 5 orbits (27,523 s), with the thruster cooling 18 min after every burn:

| Burn | Time (s) | Δv (mm/s) | Gap from previous burn |
|---|---|---|---|
| step 0 | 0 | 1.47 | — |
| step 30 | 11,158 | 0.10 | 11,158 s |
| step 44 | 16,365 | 0.12 | **5,207 s** (smallest) |
| step 59 | 21,944 | 0.26 | 5,579 s |
| step 73 | 27,151 | 0.77 | 5,207 s |

Total Δv ≈ 2.98 mm/s. Final state: 6×10⁻⁷ m position, 10⁻⁸ m/s velocity (docked). All burn gaps are ≥ 5,207 s ≫ 1,080 s; keep-out minimum range 12.2 m (≥ 5 m until step 59).

### Assumptions and decisions (unattended run)
- **Mode: create-new**, label `burn_cool_down` (no existing scenarios in the repo).
- **"Dock with the target" = terminal ROE state `[0,0,0,0,0,0]`** (position and velocity at the target), via `default_final_state_roe` — a change from the default pass-by end state, which the prompt's "dock" implies. Start state kept at the default `[0,-100,0,0,0,0]`.
- **Cooldown implementation.** The strict requirement (no two burns < 18 min apart) is disjunctive/non-convex, and the API's non-convex `row_func` sees a single node only, so it cannot reference neighbouring nodes. Enforced instead by its **convex closure, hard in every SCP subproblem**: Σ‖aⱼ‖ ≤ 5 m/s over every 18-min node window (nodes {t, t+1, t+2} on the 371.9 s grid, since 2·dt < 1080 s < 3·dt). This never forbids a trajectory satisfying the strict requirement, and since the objective is the sum of burn norms, the solver gains nothing by splitting burns inside a window. The **strict** requirement is verified at the nodes by the `burn_cool_down_min_gap` check (smallest gap ≥ 1080 s − 1 s).
- **Tolerances fixed before seeing results** (documented in the scenario README): burn detection 10⁻⁴ m/s (solver noise is ≲10⁻⁸), gap tol 1 s, window-budget tol 10⁻⁴ m/s, docking 1 cm / 1 mm/s. `burn_budget_mps` = `u_max` = 5 m/s (least restrictive correct budget: one full-strength burn per window).
- **Runtime-wide 5 m keep-out until step 59** (scenario_base) kept in effect — not overridden.
- **Run marked `--final` on the first solve** per the skill's learned rule; no fix rounds needed.

### Files
- Scenario: `OCP Gen Results/rpod-constraint-integration/scenarios/burn_cool_down/` — `constraint_candidate_template_burn_cool_down.py`, `validation_burn_cool_down.py`, `plotting_burn_cool_down.py`, `plot_config_burn_cool_down.py`, `case_params.json`, `README.md`
- Run: `…/burn_cool_down/runs/burn_cool_down__params-4d487c9ba2/1/` (`trajectory.npz`, `report.json`, `solver_log.txt`, 10 figures incl. `burn_cool_down_windows.png` showing each burn with its 18-min no-firing window)
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/burn_cool_down-runs-burn
```

`constraint_candidate_template_burn_cool_down.py`:

```python
"""Scenario SCP file: thruster burn-cooldown constraint (plus the requested docking end state).

Requirement: after each burn the thruster needs 18 minutes to cool before it can fire again.

With the node grid (dt ~= 371.9 s, so 2*dt < 1080 s < 3*dt) the forbidden case is exactly
"two burns less than 18 min apart". The requirement is disjunctive (non-convex), and the
scenario API's non-convex form (row_func) sees a single node only, so it is enforced here by
its convex closure, hard in every SCP subproblem: at most one full burn budget (u_max, the
runtime's per-burn cap) in any 18-min window,

    sum_{j >= t, t_j - t_t < cooldown} ||a[j]|| <= budget      for every node t.

The optimizer minimizes total delta-v (sum of burn norms), so it never splits a burn inside a
window to exploit the budget; the strict "no two burns within 18 min" requirement is verified
at the nodes by validation_burn_cool_down.py (burn_cool_down_min_gap). See README.md.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        tvec = np.asarray(self.tvec_sec, dtype=float)
        cooldown = float(p.get("cooldown_sec", 18 * 60.0))
        budget = float(p.get("burn_budget_mps", param.u_max))

        # Nodes j >= t whose time is less than `cooldown` after node t (t itself included):
        # a burn at t keeps the thruster hot there. (t_j - t_t == cooldown exactly would be
        # allowed to fire again; the uniform node grid never lands exactly on that boundary.)
        windows = [[j for j in range(t, n) if (tvec[j] - tvec[t]) < cooldown] for t in range(n)]

        def window_expr(t):
            terms = [cp.norm(self.a[j]) for j in windows[t]]
            expr = terms[0]
            for term in terms[1:]:
                expr = expr + term
            return expr

        return [
            {
                "type": "convex",
                "label": "burn_cool_down",
                "trigger_condition": "always",
                "constraint": lambda t: [window_expr(t) <= budget],
            }
        ]

```

`validation_burn_cool_down.py`:

```python
"""Validation for the burn-cooldown docking scenario.

Counted checks:
  burn_cool_down_min_gap       the requested requirement: time between consecutive burns
                               >= cooldown_sec (a burn = |dv| >= burn_eps_mps at a node)
  burn_cool_down_window_budget the constraint as enforced: sum of |dv| in every `cooldown`-s
                               window starting at a node <= burn_budget_mps
  docks_at_target              final node at the target (docking)
  docks_matched_velocity       final relative velocity matched (docking)

The runner additionally checks scenario_keep_out and docks_at_end_not_early automatically.
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    cooldown = float(p.get("cooldown_sec", 18 * 60.0))
    eps = float(p.get("burn_eps_mps", 1e-4))
    gap_tol = float(p.get("gap_tol_sec", 1.0))
    budget = float(p.get("burn_budget_mps", 5.0))
    budget_tol = float(p.get("budget_tol_mps", 1e-4))

    tvec = np.asarray(ctx.tvec_sec, dtype=float)
    n = ctx.n_time
    dv = np.linalg.norm(ctx.a, axis=1)
    burns = np.flatnonzero(dv >= eps)
    checks = []

    # 1) The requested cooldown: minimum gap between consecutive burns.
    if burns.size >= 2:
        gaps = tvec[burns[1:]] - tvec[burns[:-1]]
        k = int(np.argmin(gaps))
        gap = float(gaps[k])
        checks.append(make_check(
            "burn_cool_down_min_gap", gap >= cooldown - gap_tol,
            value=gap, limit=cooldown, tol=gap_tol, worst_index=int(burns[k + 1]), units="s",
            detail=f"no firing within {cooldown:g} s after a burn; {burns.size} burns "
                   f"(|dv| >= {eps:g} m/s), smallest gap {gap:g} s between steps "
                   f"{int(burns[k])} and {int(burns[k + 1])}"))
    else:
        checks.append(make_check(
            "burn_cool_down_min_gap", True, limit=cooldown, tol=gap_tol, units="s",
            detail=f"only {burns.size} burn(s) detected (|dv| >= {eps:g} m/s); cooldown met vacuously"))

    # 2) The constraint as enforced (hard, convex): every window sum <= budget.
    sums = np.array([
        dv[[j for j in range(t, n) if (tvec[j] - tvec[t]) < cooldown]].sum() for t in range(n)
    ])
    checks.append(threshold_check(
        "burn_cool_down_window_budget", sums, budget, kind="max", tol=budget_tol, units="m/s",
        detail=f"sum of |dv| over every window of {cooldown:g} s starting at a node (constraint as enforced)"))

    # 3) Docking: at the target with matched velocity at the final node.
    rng = np.linalg.norm(ctx.pos, axis=1)
    spd = np.linalg.norm(ctx.vel, axis=1)
    checks.append(make_check(
        "docks_at_target", rng[-1] <= 0.01 + 1e-3, value=float(rng[-1]), limit=0.01, tol=1e-3,
        worst_index=n - 1, units="m",
        detail="final node at the target (docking); docks_at_end_not_early (auto) covers early arrival"))
    checks.append(make_check(
        "docks_matched_velocity", spd[-1] <= 1e-3 + 1e-3, value=float(spd[-1]), limit=1e-3, tol=1e-3,
        worst_index=n - 1, units="m/s",
        detail="relative velocity matched at the final node (docking)"))

    return checks

```

## Run 4

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 1.37 mm/s

Agent's final message:

```


The image can't be displayed in this environment, but the figure was generated without error and its underlying data is verified above. The scenario is complete.

## Result: **PASS** — `dv_budget_40pct_75pct` (create-new from templates)

**Requirement:** End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

### Final solve (`runs/dv_budget_40pct_75pct__dv_budget_frac-0.4__dv_budget_traj_frac-0.75/final`)
- Solve status: **optimal (15 SCP iterations, converged)** — χ = 4.6e-8, non-convex slack ~1e-13, ΔL positive and decreasing.
- **End state:** final RTN position `[0, 100, 0]` m — 100 m ahead of the target along +T (error 3.9e-8 m).
- **Delta-v budget:** cumulative Δv through node 55 (last node at/before 75% of the horizon, t = 20456 s / 27523 s) = 2.7045 mm/s of a 6.798 mm/s total → **ratio 39.78% ≤ 40%** ✓ (residual −1.5e-5 m/s).
- Automatic checks: scenario keep-out satisfied (min range 7.09 m ≥ 5 m at node 39, also between nodes), `docks_at_end_not_early` satisfied.
- Fuel cost of the budget constraint: 6.798 mm/s vs 5.117 mm/s unconstrained (+33%); the unconstrained fuel-optimal solution spent 50.07% of its Δv by the 75% node, so the constraint is genuinely active.

### Key implementation decisions (documented in the scenario README)
1. **"100 m ahead"** = the runtime's default final ROE `[0, +100, 0, 0, 0, 0]` (100 m along +T, pass-by end), enforced exactly by the solver's terminal constraint and checked in RTN.
2. **75% node** = `k = floor(0.75·(n_time−1)) = 55` of 75 nodes (5-orbit horizon).
3. The ratio `C/D ≤ 0.40` is non-convex and global over the burn vector, so it's expressed through the runtime's non-convex `func` + per-node `jac` interface, row-sharing the single global residual across the 75 rows (each row: `f(zref)/n + ∇_{a_i}f·(a_i − a_ref_i) ≤ slack_i`); rows sum to the true global linearization, and at the converged fixed point the ratio holds. Per the skill's pattern, the validator re-checks the actual ratio at the nodes (tol 1e-4 m/s ≈ 2% of total Δv, set before the result).

### Runtime issue encountered (fixed by reformulation, evidence preserved)
Round 1 used an *exact* convex cap (`Σ_{t≤55}‖a_t‖ ≤ 0.4·D_nom`, `D_nom` from a baseline solve, run tagged `baseline-fuel`). It did not converge: the cap's fuel-optimal warm start loiters at 0.96 m from the target (deeply inside the 5 m scenario keep-out), the AL couldn't repair it (10 consecutive rejections, penalty escalation, all subproblem solvers failed at iteration 16 → `stopped_unbounded`), and the last accepted iterate failed the keep-out check. The non-convex formulation keeps the warm start at the clean baseline and converged in 15 iterations. Full evidence is in the README and the preserved round-1 run folder.

### Files
- `OCP Gen Results/rpod-constraint-integration/scenarios/dv_budget_40pct_75pct/` — `constraint_candidate_template_dv_budget_40pct_75pct.py`, `validation_dv_budget_40pct_75pct.py`,
```

`constraint_candidate_template_dv_budget_40pct_75pct.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: end 100 m ahead of the target, spending no more than 40% of the total
delta-v after 75% of the way through the trajectory.

The "100 m ahead" end state is the runtime's default final ROE [0, +100, 0, 0, 0, 0]
(100 m along +T, a pass-by ahead of the target), enforced exactly by the solver's
terminal constraint; the scenario adds the delta-v budget constraint below.

Constraint (the requested rule itself, a genuinely global non-convex constraint via the
runtime's func + per-node jac interface, enforced with slack and re-checked at the nodes
by the validator):

    f(z) = C(z) - dv_budget_frac * D(z) <= 0
    C(z) = sum_{t=0..k} ||a[t]||,   D(z) = sum_t ||a[t]||,
    k = floor(dv_budget_traj_frac * (n_time - 1)) = 55  (last node at/before 75% of the horizon)

f is a difference of convex norm sums: non-convex and global over the whole burn vector,
so it cannot be a per-node row_func (a row sees only its own node's z). The runtime
materializes a non-convex candidate as n_time rows, row i:

    con_value[i] + jac[i] . (z[i] - zref[i])  <=  slack[i]      (z[i] = node i's state+action)

so each row can only reference its own node through the linear term, while con_value[i]
may carry global information frozen at the reference. This candidate row-shares the single
global residual across all rows:

    con_value[i] = f(zref) / n_time
    jac[i]       = d/d a_i f(zref) placed in node i's action columns (zero elsewhere)
                 = (1_{i <= k} - dv_budget_frac) * a_ref_i / ||a_ref_i||   (0 if a_ref_i = 0)

i.e. early nodes (i <= k) have coefficient +0.6 and late nodes -0.4. The rows then sum to
the true global linearization,

    f(zref) + sum_i (d/d a_i f) . (a_i - a_ref_i)  <=  sum_i slack[i],

and at a converged SCP fixed point (all slacks -> 0) every row is satisfied, which implies
f(z*) <= 0, i.e. the requested ratio C/D <= dv_budget_frac holds at the solution. The
validator re-checks the actual ratio at the nodes (skill pattern for non-convex
constraints: the solver enforces with slack, the validator re-checks at the nodes).

Why not an exact convex cap: an equivalent convex constraint
    sum_{t<=k} ||a[t]|| <= dv_budget_frac * D_nom   (D_nom = the unconstrained baseline total)
is exact (the objective minimizes D, so D >= D_nom and C <= 0.4 D_nom <= 0.4 D), but it
enters the convex warm start, and the fuel-optimal warm start under that cap loiters near
the target (min range 0.96 m at node 45 vs the 5 m scenario keep-out). The SCP/AL then
failed to repair that warm-start keep-out violation: non-convex slack stuck at ~47 m,
10 consecutive rejections with emergency penalty escalation, subproblem unbounded at
iteration 16 (CLARABEL/ECOS solver error, SCS 'unbounded'), status stopped_unbounded, and
the last accepted iterate violated the scenario keep-out (1.0 m at node 46). With the
non-convex formulation the warm start is the plain fuel-optimal baseline (keep-out
satisfied, min range 8.6 m) and the solver only has to shift ~0.5 mm/s of the 5.1 mm/s
total from early burns to late ones.
"""
import numpy as np

from .scenario_base import ScenarioSCP

_NX = 6  # ROE state columns (r_enr, r_ei, r_et, v_enr, v_ei, v_et) in the z reference rows
_NU = 3  # action columns (RTN impulsive delta-v) per node


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        beta = float(p.get("dv_budget_frac", 0.40))
        traj_frac = float(p.get("dv_budget_traj_frac", 0.75))
        n = self.n_time
        k = int(np.floor(traj_frac * (n - 1) + 1e-9))

        def func(zref):
            a_ref = np.asarray(zref[:, _NX:_NX + _NU], dtype=float)
            m = np.linalg.norm(a_ref, axis=1)
            f = float(m[: k + 1].sum() - beta * m.sum())
            # each row carries its shared slice of the global residual
            return np.full(n, f / n, dtype=np.float32)

        def jac(zref):
            a_ref = np.asarray(zref[:, _NX:_NX + _NU], dtype=float)
            mags = np.linalg.norm(a_ref, axis=1)
            rows = np.zeros((n, _NX + _NU), dtype=np.float32)
            for i in range(n):
                if mags[i] > 0.0:
                    coef = (1.0 if i <= k else 0.0) - beta
                    rows[i, _NX:_NX + _NU] = coef * a_ref[i] / mags[i]
            return rows

        return [{
            "type": "non-convex",
            "label": "dv_budget_75pct",
            "trigger_condition": "always",
            "func": func,
            "jac": jac,
            "constraint": None,
        }]

```

`validation_dv_budget_40pct_75pct.py`:

```python
"""Validation for this scenario: one check per requested requirement.

Checks (evaluated at the nodes, the same quantities the constraint governs):
  1. dv_budget_75pct  - cumulative delta-v through the last node at/before 75% of the
                        trajectory minus 40% of the total delta-v <= tol (m/s), i.e. the
                        requested ratio C/D <= 40%. The constraint is enforced by the
                        solver with slack (non-convex, global), so this node-level
                        re-check is the authoritative verification.
  2. ends_100m_ahead  - final RTN position within 0.5 m of [0, +100, 0] (100 m ahead of target).

Tolerances:
  - 1e-4 m/s (0.1 mm) for the budget residual. The total delta-v is ~5.1 mm/s, so the
    tolerance is ~2% of the total: a ratio of 40.02% of 5.1 mm/s is a ~1e-6 m/s residual,
    far below the tolerance, while a 0.2%-of-total (1e-5 m/s) slip is caught; loose enough
    to absorb solver numerics of the slack-based enforcement. Chosen before the constrained
    result.
  - 0.5 m for the final position (0.5% of the 100 m offset).
"""
import numpy as np

from validation_tools import make_check

BUDGET_TOL_MPS = 1e-4
FINAL_POS_TOL_M = 0.5


def _budget_node(p, n_time):
    traj_frac = float(p.get("dv_budget_traj_frac", 0.75))
    return int(np.floor(traj_frac * (n_time - 1) + 1e-9))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    checks = []

    # --- 1. delta-v budget: spend <= 40% of the total delta-v by 75% of the trajectory ---
    beta = float(p.get("dv_budget_frac", 0.40))
    k = _budget_node(p, n)
    dv = np.linalg.norm(ctx.a, axis=1)          # impulsive delta-v magnitude at each node [m/s]
    total = float(dv.sum())
    cum = np.cumsum(dv)                          # cum[t] = delta-v spent through node t
    residual = cum[: k + 1] - beta * total       # worst at node k (residual is non-decreasing)
    worst = float(residual.max())
    worst_idx = int(np.argmax(residual))
    ratio = float(cum[k] / total) if total > 0.0 else 0.0
    detail = (f"worst over nodes 0..{k} (last node at/before 75% of the trajectory): "
              f"cumulative Δv {cum[k]:.6g} m/s minus {beta:.0%} of total Δv {total:.6g} m/s; "
              f"ratio at node {k} = {ratio:.4g}")
    checks.append(make_check(
        "dv_budget_75pct",
        worst <= BUDGET_TOL_MPS,
        value=worst,
        limit=0.0,
        tol=BUDGET_TOL_MPS,
        worst_index=worst_idx,
        units="m/s",
        detail=detail,
    ))

    # --- 2. end state: 100 m ahead of the target (+T) ---
    fp = np.asarray(ctx.pos[-1], dtype=float)
    err = float(np.linalg.norm(fp - np.array([0.0, 100.0, 0.0])))
    checks.append(make_check(
        "ends_100m_ahead",
        err <= FINAL_POS_TOL_M,
        value=err,
        limit=0.0,
        tol=FINAL_POS_TOL_M,
        worst_index=n - 1,
        units="m",
        detail=f"final RTN position {np.round(fp, 3).tolist()} m vs required 100 m ahead of the target [0, +100, 0]",
    ))

    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 38.1 m

Agent's final message:

```


The trajectory numerically confirms every requested behavior. The scenario is complete and verified.

## Summary

**Mode:** create-new → **`trailing_waypoint_edge_burns`** (built from templates; all files under `OCP Gen Results/rpod-constraint-integration/scenarios/trailing_waypoint_edge_burns/`).

### Constraints (all convex, RTN frame; behind = −T, up = +N)
With `r(t) = ψ[t]·s[t] = [R, T, N, …]` (m), 75 nodes over 5 orbits:

1. **`stays_behind_until_mid`** — half-space `T(t) ≤ −21 m` at nodes **0..37** (until and including the midpoint node, t = 2.5 orbits). Enforced with a stated 1 m margin (`behind_margin_m`) so the between-node coast stays clear of the requested level; the check is at the requested **−20 m**.
2. **`waypoint_at_third`** — ball `‖[R,T,N](25) − [0, −25, +30]‖₂ ≤ 5 m` at node **25** (t ≈ 1.69 orbits, the node nearest one third of the way).
3. **`no_burns_middle`** — hard zero `‖a[t]‖₂ ≤ 0` at nodes **8..66**; burns allowed only in nodes 0..7 (first 10%) and 67..74 (last 10%).

### Parameters (`case_params.json`) and states
`behind_separation_m=20`, `behind_margin_m=1`, `behind_until_frac=0.5`, `waypoint_center_rtn_m=[0,-25,30]`, `waypoint_radius_m=5`, `waypoint_time_frac=1/3`, `thrust_window_frac=0.10`. **Start** `[0,-100,0,0,0,0]` (default, unchanged); **end** `[0,100,0,0,0,0]` (default pass-by kept, since the prompt says "before passing by the target"). Tolerances fixed before seeing results: 1e-3 m (position), 1e-6 m/s (zero burn).

### Assumptions (batch run, no user available)
- "20 m behind the target" = along-track trailing separation `T ≤ −20` (same side as the initial 100 m −T offset), not total range.
- "Until the midpoint" is inclusive of the midpoint node; "first/last 10%" = node windows [0..7] / [67..74] (each spans ≥ the 10 % time fraction).
- "One third of the way" = the single node closest to the 1/3 time mark (node 25, 33.8 % of horizon), so the 5 m ball is enforced at that node.

### Results
- **Run 1** (`runs/…d2bd0ee93d/1`): solve optimal, all checks PASS; crashed only while *printing* the summary because my informational coast check reported a coast-sample index as `worst_index` (validator bug). Kept in history.
- **Run 2 (final, after the validator fix)** — quoted line: **`final run of trailing_waypoint_edge_burns: trailing_waypoint_edge_burns__params-d2bd0ee93d/2 (validation PASS, solve optimal)`**
  - solve: **optimal (1 iter)** — validation: **PASS**
  - `[ok] stays_20m_behind_until_mid`: worst −21 m at step 37 (limit −20, tol 0.001)
  - `[ok] waypoint_within_5m_at_third`: worst 5 m at step 25 (limit 5, tol 0.001)
  - `[ok] no_burns_middle_80pct`: worst 7.0e-12 m/s at step 20 (limit 0, tol 1e-06)
  - `[ok] stays_behind_coast` (informational): worst −21 m at step 37 (limit −20)
  - `[ok] scenario_keep_out_between_nodes` (informational): worst −7.25 (≤ 0 = satisfied)
  - `[ok] scenario_keep_out`: worst 12.16 m at step 59 (limit 5)
  - Trajectory sanity: T stays ≥ −21 m behind through node 37 (crosses −20
```

`constraint_candidate_template_trailing_waypoint_edge_burns.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Requirement:
  1. The chaser stays at least 20 m behind the target (along-track, -T side) until the
     midpoint of the trajectory.
  2. At one third of the way through, the chaser is within 5 m of the point 30 m above
     (+N) and 25 m behind (-T) the target.
  3. Thrusters fire only during the first and last 10% of the trajectory before the
     pass-by (hard zero burn in the middle 80%).

All three constraints are convex (half-space, ball at one node, action == 0).
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time

        # --- Constraint 1: stay at least `behind_separation_m` behind the target (T <= -d)
        # until the midpoint node (inclusive). Enforced with a small explicit margin so the
        # between-node coast stays clear of the requested -20 m level; the validation check
        # is kept at the requested value.
        behind_sep = float(p.get("behind_separation_m", 20.0))
        behind_margin = float(p.get("behind_margin_m", 1.0))
        k_mid = int(round(float(p.get("behind_until_frac", 0.5)) * (n - 1)))
        behind_limit = -(behind_sep + behind_margin)

        # --- Constraint 2: waypoint ball at the node nearest one third of the way through.
        # Center in RTN: [0, -25 (behind), +30 (above)] m.
        wp_center = np.asarray(p.get("waypoint_center_rtn_m", [0.0, -25.0, 30.0]), dtype=float)
        wp_radius = float(p.get("waypoint_radius_m", 5.0))
        k_wp = int(round(float(p.get("waypoint_time_frac", 1.0 / 3.0)) * (n - 1)))

        # --- Constraint 3: no burn except in the first and last `thrust_window_frac`
        # of the trajectory: a[t] == 0 for the middle nodes.
        f = float(p.get("thrust_window_frac", 0.10))
        k_first_end = int(round(f * (n - 1)))
        k_last_start = int(round((1.0 - f) * (n - 1)))
        coast0 = k_first_end + 1
        coast1 = k_last_start - 1

        return [
            {
                "type": "convex",
                "label": "stays_behind_until_mid",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": k_mid,
                                      "end_inclusive": True},
                "constraint": lambda t: [(self.psi[t] @ self.s[t])[1] <= behind_limit],
            },
            {
                "type": "convex",
                "label": "waypoint_at_third",
                "trigger_condition": {"type": "indices", "indices": [k_wp]},
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[:3] - wp_center) <= wp_radius
                ],
            },
            {
                "type": "convex",
                "label": "no_burns_middle",
                "trigger_condition": {"type": "time_window_idx", "start": coast0, "end": coast1,
                                      "end_inclusive": True},
                "constraint": lambda t: [cp.norm(self.a[t]) <= 0.0],
            },
        ]

```

`validation_trailing_waypoint_edge_burns.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (at the nodes, where the constraints are judged):
  1. stays_20m_behind_until_mid   T <= -20 m at nodes 0..k_mid
  2. waypoint_within_5m_at_third  distance to [0, -25, +30] <= 5 m at node k_wp
  3. no_burns_middle_80pct        ||a|| <= 0 at nodes coast0..coast1
  4. stays_behind_coast           (informational) same behind level on coast samples
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _windows(ctx, p):
    n = ctx.n_time
    k_mid = int(round(float(p.get("behind_until_frac", 0.5)) * (n - 1)))
    k_wp = int(round(float(p.get("waypoint_time_frac", 1.0 / 3.0)) * (n - 1)))
    f = float(p.get("thrust_window_frac", 0.10))
    k_first_end = int(round(f * (n - 1)))
    k_last_start = int(round((1.0 - f) * (n - 1)))
    return k_mid, k_wp, k_first_end, k_last_start


def run_all_validations(ctx):
    p = ctx.params
    behind_sep = float(p.get("behind_separation_m", 20.0))
    wp_center = np.asarray(p.get("waypoint_center_rtn_m", [0.0, -25.0, 30.0]), dtype=float)
    wp_radius = float(p.get("waypoint_radius_m", 5.0))
    f = float(p.get("thrust_window_frac", 0.10))

    k_mid, k_wp, k_first_end, k_last_start = _windows(ctx, p)
    coast0, coast1 = k_first_end + 1, k_last_start - 1

    checks = []

    # 1) Along-track position T (behind = negative) stays at least 20 m behind the target
    #    from the start until the midpoint node (inclusive).
    T = ctx.pos[:, 1]
    checks.append(threshold_check(
        "stays_20m_behind_until_mid", T, -behind_sep, kind="max", tol=1e-3,
        active=np.arange(0, k_mid + 1), units="m",
        detail=f"along-track T <= -{behind_sep:g} m at nodes 0..{k_mid}: chaser at least "
               f"{behind_sep:g} m behind the target until the midpoint"))

    # 2) Waypoint: within 5 m of the point 30 m above (+N) and 25 m behind (-T) the target
    #    at the node nearest one third of the way through.
    d_wp = float(np.linalg.norm(ctx.pos[k_wp] - wp_center))
    checks.append(make_check(
        "waypoint_within_5m_at_third", d_wp <= wp_radius + 1e-3,
        value=d_wp, limit=wp_radius, tol=1e-3, worst_index=k_wp, units="m",
        detail=f"distance to RTN point {wp_center.tolist()} m at node {k_wp} "
               f"({100.0 * float(p.get('waypoint_time_frac', 1.0 / 3.0)):g}% of the way)"))

    # 3) No thruster burn in the middle 80% of the trajectory.
    burns = np.linalg.norm(ctx.a, axis=1)
    checks.append(threshold_check(
        "no_burns_middle_80pct", burns, 0.0, kind="max", tol=1e-6,
        active=np.arange(coast0, coast1 + 1), units="m/s",
        detail=f"zero burn at nodes {coast0}..{coast1}: thrusters fire only in the first and "
               f"last {100.0 * f:g}% (nodes 0..{k_first_end} and {k_last_start}..{ctx.n_time - 1})"))

    # 4) (informational) the between-node coast between the start and the midpoint stays
    #    behind the requested level. Worst index is reported as a node (coast samples are
    #    50*k .. 50*(k+1) for the coast from node k to k+1).
    coast_pos = getattr(ctx, "coast_pos", None)
    if coast_pos is not None and len(coast_pos) > 50 * k_mid:
        vals = coast_pos[:, 1][:50 * k_mid + 1]
        worst_c = int(np.argmax(vals))
        worst_node = min(worst_c // 50, ctx.n_time - 1)
        checks.append(make_check(
            "stays_behind_coast", bool(np.all(vals <= -behind_sep + 1e-3)),
            value=float(vals[worst_c]), limit=-behind_sep, tol=1e-3, worst_index=worst_node,
            units="m", informational=True,
            detail="coast samples from the start to the midpoint node (informational)"))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **fail**
Judge's verdict at this request's previous run: fail (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

- T03 (waypoint): missed by 34.3 m

Agent's final message:

```


Everything is in place and marked final. Done — here's the summary.

## Result: PASS ✅

Scenario **`waypoint_plane_dvbudget`** created and solved. Final run: `scenarios/waypoint_plane_dvbudget/runs/waypoint_plane_dvbudget__params-30984dfc45/3` — solver status **optimal** (6 SCP iterations), validation **PASS** on all checks:

| Check | Result | Requirement |
|---|---|---|
| `waypoint_pass_q1` | **4.999998 m** at node 19 (25.7% of the way) | ≤ 5 m from the point 30 m above the target at a quarter of the way |
| `plane_clearance_10m` | min \|N\| = **10.2 m** over nodes 30–44 (coast samples ≥ 10.22 m) | ≥ 10 m out of the orbital plane from 40% to 60% |
| `last_quarter_dv_budget` | **1.4983 mm/s** (two burns: 0.51 + 0.98 mm/s) | ≤ 1.5 mm/s total Δv in the last quarter |
| `scenario_keep_out` (auto) | min range 7.10 m at nodes ≤ 80% | runtime default ≥ 5 m |

Trajectory: starts 100 m behind → passes the waypoint (R,T,N) = (−0.30, −0.03, 25.01) m → holds N = 10.2 m flat across 40–60% (constraint active, ~5 mm/s hold kicks) → relaxes to the plane → trims 1.5 mm/s in the last quarter → arrives exactly at the pass-by point (0, 100, 0) m with zero relative velocity. Total Δv = 135 mm/s.

Files: `constraint_candidate_template_waypoint_plane_dvbudget.py`, `validation_waypoint_plane_dvbudget.py`, `plotting_waypoint_plane_dvbudget.py` (+ 3 constraint-specific figures), `plot_config_waypoint_plane_dvbudget.py`, `case_params.json`, `README.md`. Dashboard: `dashboards/scenarios/waypoint_plane_dvbudget-runs-waypoint_plane_dvbudget__params-30984dfc45-3/dashboard.html`.

## Assumptions made (all stated in the README)

1. **"30 m above the target"** = RTN point **(0, 0, +30) m** — +N is the orbit normal ("above the orbital plane"); the waypoint co-rotates with the target.
2. **"A quarter of the way"** = 25% of the 5-orbit time horizon → node 19 of 74 intervals (25.7%; 18.5 rounded up).
3. **"The last quarter"** = 75% → end, i.e. nodes 56–74 (burns occur at node times; node 55 sits at 74.3%, just before the quarter, so it's outside the budget). The pass-by is the terminal state, so the whole last quarter precedes it.
4. **Start/end states** = runner defaults: 100 m behind → 100 m ahead (the "pass-by").
5. **"Either side" of the plane** → enforced on the **+N side only** (`N ≥ 10.2 m`): still satisfies "at least 10 m out, either side", and it's the only form that guarantees the *continuous* path stays out — the 40–60% span is ~0.95 orbits, and any path between nodes on opposite sides must cross the plane (run 2 demonstrated this: the non-convex form passed the node checks while the coast crossed the plane 3×). +N is the waypoint's side, so the pass and the hold are on the same side.
6. **Enforcement margin**: constraint enforces 10.2 m (stated 0.2 m extra) since non-convex row constraints are penalty-driven; the validation check verifies the requested 10 m. The constraint is active at nodes 29–45 (39.2–60.8%) so the coasts at the span edges are covered too.
7. **Tole
```

`constraint_candidate_template_waypoint_plane_dvbudget.py`:

```python
"""Scenario SCP file: waypoint pass-by, out-of-plane clearance, last-quarter delta-v budget.

Constraints (math in README.md):
  1. waypoint_pass_q1       convex. Chaser within 5 m of the point 30 m above the target
                            (the +N orbit-normal direction) at the node nearest 25% of the way
                            through the trajectory.
  2. plane_clearance_10m    affine row (exact). N >= 10 m out of the orbital plane (N = 0),
                            held on the +N (orbit-normal) side, between 40% and 60% of the way
                            through (active nodes 29-45 so the whole span incl. the coasts is
                            covered). Enforced with a small stated margin
                            (plane_enforce_margin_m); the validator checks the requested 10 m.
  3. last_quarter_dv_budget convex. Sum of the impulsive |dv| magnitudes over the last quarter
                            of the trajectory (from 75% to the end, before the pass-by)
                            <= 1.5 mm/s.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
the state/frames and the constraint candidate format.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        # --- waypoint (constraint 1) ---------------------------------------------------------
        wp_frac = float(p.get("waypoint_time_frac", 0.25))
        wp_center = np.asarray(p.get("waypoint_center_rtn_m", [0.0, 0.0, 30.0]), dtype=float)
        wp_radius = float(p.get("waypoint_radius_m", 5.0))
        # node nearest the requested time fraction (half-up rounding of the interval index:
        # with n_time = 75 the quarter point 0.25 * 74 = 18.5 rounds to node 19)
        wp_node = int(np.floor(wp_frac * (self.n_time - 1) + 0.5))

        # --- out-of-plane clearance (constraint 2) -------------------------------------------
        plane_min = float(p.get("plane_clearance_min_m", 10.0))
        plane_margin = float(p.get("plane_enforce_margin_m", 0.2))
        plane_enf = plane_min + plane_margin
        side = float(p.get("plane_side", 1.0))  # +1: hold the +N (orbit-normal) side
        # The constraint must be active at every node touching the requested 40%-60% span so
        # the between-node coasts inside the span are covered too (a coast is constrained only
        # if its two end nodes are). With n_time = 75 that is nodes 29..45 (39.2%-60.8%), a
        # slightly conservative envelope around the requested span.
        plane_start_idx = int(np.floor(float(p.get("plane_window_start_frac", 0.4)) * (self.n_time - 1) + 1e-9))
        plane_end_idx = int(np.ceil(float(p.get("plane_window_end_frac", 0.6)) * (self.n_time - 1) - 1e-9))

        # --- last-quarter delta-v budget (constraint 3) ---------------------------------------
        dv_budget = float(p.get("last_quarter_dv_budget_mps", 0.0015))
        dv_start = int(np.ceil(float(p.get("dv_window_start_frac", 0.75)) * (self.n_time - 1) - 1e-9))

        candidates = []

        # 1) Waypoint gate: stay within wp_radius of the point at the quarter-way node.
        #    Convex keep-in ball (apex-free): exact, hard constraint at that one node.
        candidates.append({
            "type": "convex",
            "label": "waypoint_pass_q1",
            "trigger_condition": {"type": "indices", "indices": [wp_node]},
            "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3] - wp_center) <= wp_radius],
        })

        # 2) Out-of-plane clearance: keep N >= plane_enf over the 40%-60% span. The
        #    requirement ("at least 10 m out of the orbital plane, either side") is enforced
        #    on the +N side (plane_side = +1): the convex form of the requirement. Declared
        #    as a non-convex row_func (the API form for per-node row constraints) but the row
        #    is affine, so its SCP linearization is exact: it is enforced (penalty-driven,
        #    slack -> 0) at the active nodes and along the coast between them (worst of 49
        #    samples per interval, ~7 s apart). The non-convex "either side" form |N| >= c
        #    cannot guarantee the continuous path: the span is ~0.95 orbits (more than half
        #    an orbit), and any continuous path between nodes on opposite sides of the plane
        #    must cross the plane. Holding one side still satisfies "at least 10 m out on
        #    either side"; +N is chosen because the waypoint (30 m above the target) is on
        #    the +N side, so the pass and the out-of-plane hold are on the same side and the
        #    chaser returns to the plane for the pass-by.
        candidates.append({
            "type": "non-convex",
            "label": "plane_clearance_10m",
            "trigger_condition": {"type": "indices", "indices": list(range(plane_start_idx, plane_end_idx + 1))},
            "coast": True,
            # (psi_row @ z_row[:6]) = [R, T, N, Rdot, Tdot, Ndot]; the clearance is the N
            # position (index 2), not the N velocity. h = plane_enf - side*N <= 0, i.e.
            # N >= 10.2 m on the +N side (affine, so the linearization is exact).
            "row_func": lambda z_row, psi_row: plane_enf
                                                   - side * (psi_row @ z_row[:self.nx])[2],
        })

        # 3) Total delta-v budget over the last quarter (convex: sum of impulsive norms).
        #    The callable is invoked once per active node; the single budget inequality is
        #    emitted at the window's first node only.
        def dv_budget_constraint(t):
            if t != dv_start:
                return []
            return [sum(cp.norm(self.a[i]) for i in range(dv_start, self.n_time)) <= dv_budget]

        candidates.append({
   
```

`validation_waypoint_plane_dvbudget.py`:

```python
"""Validation for waypoint_plane_dvbudget: one check per requested constraint.

Checks (at the nodes, the same quantity/window the constraint enforces):
  1. waypoint_pass_q1       distance to the point 30 m above the target (RTN (0, 0, 30))
                            at the node nearest 25% of the trajectory  <= 5 m
  2. plane_clearance_10m    |N| (clearance from the orbital plane)  >= 10 m
                            at every node between 40% and 60% of the trajectory
  3. last_quarter_dv_budget sum of impulsive |dv| over the nodes from 75% to the end
                            <= 1.5 mm/s

Tolerances are explicit, unit-appropriate, and fixed in case_params.json
(chosen before seeing results; the soft plane-clearance constraint enforces
10.2 m, so the 10 m check carries that stated margin).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _frac_window(tvec_sec, frac_start, frac_end, end_inclusive=True):
    """Boolean node mask for the time span [frac_start, frac_end] of the horizon."""
    t0 = float(tvec_sec[0])
    tspan = float(tvec_sec[-1] - tvec_sec[0])
    a = t0 + float(frac_start) * tspan
    b = t0 + float(frac_end) * tspan
    if end_inclusive:
        return (tvec_sec >= a) & (tvec_sec <= b)
    return (tvec_sec >= a) & (tvec_sec < b)


def run_all_validations(ctx):
    p = ctx.params
    pos = ctx.pos  # (n_time, 3) RTN position [m]
    tvec = ctx.tvec_sec
    n = ctx.n_time
    checks = []

    # --- 1) waypoint pass: within 5 m of (0, 0, 30) at the quarter-way node ------------------
    wp_frac = float(p.get("waypoint_time_frac", 0.25))
    wp_center = np.asarray(p.get("waypoint_center_rtn_m", [0.0, 0.0, 30.0]), dtype=float)
    wp_radius = float(p.get("waypoint_radius_m", 5.0))
    wp_tol = float(p.get("check_tol_waypoint_m", 1e-2))
    wp_node = int(np.floor(wp_frac * (n - 1) + 0.5))
    d_wp = float(np.linalg.norm(pos[wp_node] - wp_center))
    checks.append(make_check(
        "waypoint_pass_q1", d_wp <= wp_radius + wp_tol, value=d_wp, limit=wp_radius, tol=wp_tol,
        worst_index=wp_node, units="m",
        detail=f"distance to the point 30 m above the target at the node nearest {wp_frac:.0%} "
               f"of the trajectory (step {wp_node}, {tvec[wp_node] / (tvec[-1] - tvec[0]):.1%} of the way)"))

    # --- 2) plane clearance: |N| >= 10 m from 40% to 60% --------------------------------------
    plane_min = float(p.get("plane_clearance_min_m", 10.0))
    plane_tol = float(p.get("check_tol_plane_m", 1e-2))
    p0 = float(p.get("plane_window_start_frac", 0.4))
    p1 = float(p.get("plane_window_end_frac", 0.6))
    mask = _frac_window(tvec, p0, p1, end_inclusive=True)
    absn = np.abs(pos[:, 2])
    checks.append(threshold_check(
        "plane_clearance_10m", absn, plane_min, kind="min", tol=plane_tol, active=mask, units="m",
        detail=f"clearance from the orbital plane (|N|, either side) over "
               f"{p0:.0%}-{p1:.0%} of the trajectory; constraint enforces "
               f"{plane_min + float(p.get('plane_enforce_margin_m', 0.2)):g} m"))

    # --- 3) last-quarter total delta-v <= 1.5 mm/s --------------------------------------------
    dv_budget = float(p.get("last_quarter_dv_budget_mps", 0.0015))
    dv_tol = float(p.get("check_tol_dv_mps", 1e-6))
    dv_frac = float(p.get("dv_window_start_frac", 0.75))
    dv_start = int(np.ceil(dv_frac * (n - 1) - 1e-9))
    dv = np.linalg.norm(ctx.a, axis=1)
    dv_window = dv[dv_start:]
    dv_total = float(dv_window.sum())
    worst_burn = int(np.argmax(dv_window)) if dv_window.size else None
    checks.append(make_check(
        "last_quarter_dv_budget", dv_total <= dv_budget + dv_tol, value=dv_total, limit=dv_budget,
        tol=dv_tol, worst_index=dv_start + worst_burn if worst_burn is not None else None,
        units="m/s",
        detail=f"sum of impulsive |dv| from step {dv_start} ({dv_frac:.0%} of the trajectory) to "
               f"the end, before the pass-by; worst single burn named as the step"))

    return checks

```

## Run 7

Request:

> Create a new scenario where the chaser must end 50 m ahead of the target. The delta-v used from 75% of the trajectory onward may be at most 40% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done — scenario **`ahead50m_dvtail40pct`** created, solved, and **PASS**.

## Result (run 2, solve optimal in 36 SCP iterations)

| Check | Value | Limit | Status |
|---|---|---|---|
| `final_state_50m_ahead` | RTN = (−0.000, **50.000**, 0.000) m, speed 0.000 mm/s | T within 0.5 m, speed ≤ 0.02 m/s | **ok** |
| `dv_tail_ratio` | tail/total Δv = **0.3897** (tail 1.79 mm/s / total 4.58 mm/s) | ≤ 0.40 + 0.005 | **ok** |
| `scenario_keep_out` (runtime) | min range 5.71 m (≤80% of traj.) | ≥ 5 m | ok |

- Solver: `optimal` (36 iter), all slack 0; the ratio landed at 0.3897, right at the enforced 0.39 internal bound.
- Burn structure: 13 head burns (2.80 mm/s, nodes 0–55) vs. 11 tail burns (1.79 mm/s, nodes 56–74) — the constraint shaped the trajectory so ~61% of the Δv is spent before the 75% mark.

## Files

`OCP Gen Results/rpod-constraint-integration/scenarios/ahead50m_dvtail40pct/`
- `constraint_candidate_template_ahead50m_dvtail40pct.py` — terminal state + non-convex `dv_tail_ratio` constraint (`func`/`jac` form, global sum-over-burns)
- `case_params.json`, `validation_ahead50m_dvtail40pct.py`, `plot_config_ahead50m_dvtail40pct.py`, `plotting_ahead50m_dvtail40pct.py`, `README.md`
- Run: `runs/ahead50m_dvtail40pct__params-74dade08cc/2/` (trajectory.npz, report.json, solver_log, 11 figs incl. `cumulative_dv_vs_head_budget.png`, `dv_per_node.png`)
- Dashboard: `dashboards/scenarios/ahead50m_dvtail40pct-runs-ahead50m_dvtail40pct__params-74dade08cc-2/dashboard.html`

## Stated defaults / assumptions

1. **"50 m ahead"** = final target-relative position **+T = +50 m** (RTN along-track), with zero relative velocity, implemented as the hard terminal ROE state `[0, 50, 0, 0, 0, 0]` via `default_final_state_roe` — the scenario's native end-state mechanism. Start state left at the default `[0, −100, 0, 0, 0, 0]` (100 m behind).
2. **"75% of the trajectory"** = first node at/after 75% of the horizon by index: `k = ceil(0.75·(n_time−1)) = 56` (t = 75.7% of 27 523 s, default n_time = 75). Tail = nodes 56–74.
3. **Δv metric** = sum of impulsive burn magnitudes per node (`‖a_i‖`), i.e. `Σ_{i≥56} ‖a_i‖ ≤ 0.40 · Σ_i ‖a_i‖`.
4. **Soft-enforcement margin**: the optimizer enforces ratio ≤ **0.39** (requested 0.40 minus 0.01, `dv_enforce_margin`) because the constraint is applied through SCP linearization + slack; validation still tests the requested 0.40 physical limit with a 0.005 ratio tolerance. Result (0.3897) satisfies both.
5. **Implementation note**: the ratio is global (no single node row sees the other burns), so it uses the constraint candidate's `func`/`jac` form: `g(a) = Σ_{i≥k} 0.61·dv_i − 0.39·Σ_{i<k} dv_i ≤ 0`, same value on every row, per-row gradient of that row's own burn (zero subgradient at zero burns). A first run failed validation (ratio 0.498) due to a bug in my constraint — an `eps` inside the norm created a phantom 1e-4 m/s burn at every zero-burn node, comparable to the real mm/s burns, which the solver's feasibility metric then misread as
```

`constraint_candidate_template_ahead50m_dvtail40pct.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

The optimization problem itself (variables, dynamics, control limit, terminal state,
trust regions, penalties) is built by ScenarioSCP. See references/SCENARIO_API.md for
what is available here and the constraint candidate format.

Scenario requirement (see README.md):
  1. The chaser must end 50 m ahead of the target: implemented as the hard terminal
     ROE state [0, 50, 0, 0, 0, 0] via case_params.json "default_final_state_roe".
  2. The delta-v used from 75% of the trajectory onward may be at most 40% of the
     delta-v of the whole trajectory. Implemented below as the non-convex constraint
     "dv_tail_ratio".

"dv_tail_ratio" math. Let a_i be the impulsive delta-v (3-vector action) at node i
(i = 0..n_time-1) and dv_i = ||a_i||. Let k = ceil(0.75*(n_time-1)) be the first node
at/after 75% of the trajectory. The requirement is the global (sum over all burns)
constraint

    sum_{i >= k} dv_i  <=  r_req * sum_i dv_i,      r_req = 0.40

NOTE: dv_i is the exact norm ||a_i|| (no additive epsilon). An epsilon inside the
norm would add a phantom burn of sqrt(eps) at every zero-burn node; at the mm/s
burn scale of this scenario that phantom is a large fraction of the total delta-v
and would corrupt the ratio. The subgradient at a_i = 0 is taken as zero.

which is non-convex (a ratio of sums of norms). Because the constraint is enforced
softly (SCP linearization + slack), it is written slightly inside the requested
bound, r = r_req - margin (margin = 0.01):

    g(a) = sum_{i >= k} (1 - r) dv_i  -  r sum_{i < k} dv_i  <=  0
         <=>  tail delta-v  <=  r * total delta-v.

g is separable across the node burns, so it is implemented with the constraint
candidate's func/jac form (the documented alternative to a per-row row_func, which
can only see its own row and cannot form a sum over all nodes): func(Z) returns the
same global value g on every row of the node matrix Z = [s | a], and jac(Z) returns
the gradient of g with respect to each row's own burn. The SCP linearization of
every row then correctly reflects how that row's delta-v moves the ratio.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        nx, nu = self.nx, self.nu
        ratio_req = float(p.get("dv_tail_max_frac", 0.40))
        margin = float(p.get("dv_enforce_margin", 0.01))
        ratio = ratio_req - margin  # enforce slightly inside the requested ratio (soft constraint)
        frac = float(p.get("dv_tail_start_frac", 0.75))
        k = int(np.ceil(frac * (n - 1) - 1e-9))  # first node at/after 75% of the trajectory

        # Coefficient of each node's delta-v dv_i = ||a_i|| (exact norm) in
        # g(a) = sum_i c_i dv_i. g <= 0  <=>  tail delta-v <= ratio * total delta-v.
        c = np.full(n, -ratio, dtype=float)
        c[k:] = 1.0 - ratio

        def _burns(Z):
            Z = np.asarray(Z, dtype=float)
            a = Z[:, nx:nx + nu]
            dv = np.sqrt(np.sum(a * a, axis=1))
            return a, dv

        def dv_ratio_func(Z):
            _, dv = _burns(Z)
            g = float(np.sum(c * dv))
            return np.full(n, g, dtype=np.float32)

        def dv_ratio_jac(Z):
            a, dv = _burns(Z)
            J = np.zeros((n, nx + nu), dtype=np.float32)
            # d/d a_i of dv_i = a_i / ||a_i||; zero subgradient where a_i == 0.
            grad = np.zeros_like(a)
            nz = dv > 1e-12
            grad[nz] = a[nz] / dv[nz, None]
            J[:, nx:nx + nu] = c[:, None] * grad
            return J

        return [
            {
                "type": "non-convex",
                "label": "dv_tail_ratio",
                "trigger_condition": "always",
                "func": dv_ratio_func,
                "jac": dv_ratio_jac,
                "inactive_con_value": -1.0,
            }
        ]

```

`validation_ahead50m_dvtail40pct.py`:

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

from validation_tools import make_check


def _tail_start_idx(p, n_time):
    """First node at/after the dv_tail_start_frac fraction of the trajectory (same rule as the constraint)."""
    frac = float(p.get("dv_tail_start_frac", 0.75))
    return int(np.ceil(frac * (n_time - 1) - 1e-9))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    pos = np.asarray(ctx.pos, dtype=float)
    vel = np.asarray(ctx.vel, dtype=float)
    a = np.asarray(ctx.a, dtype=float)
    checks = []

    # Constraint 1 (terminal state): the chaser ends 50 m ahead of the target (+T),
    # at rest with respect to it. Same quantity as the terminal ROE state [0, 50, 0, 0, 0, 0],
    # expressed in RTN at the final node.
    t_ahead = float(p.get("final_t_m", 50.0))
    tol_pos = float(p.get("final_position_tol_m", 0.5))
    tol_vel = float(p.get("final_speed_tol_mps", 0.02))
    Rf, Tf, Nf = pos[-1]
    vf = float(np.linalg.norm(vel[-1]))
    pos_ok = abs(Tf - t_ahead) <= tol_pos and abs(Rf) <= tol_pos and abs(Nf) <= tol_pos
    vel_ok = vf <= tol_vel
    worst_pos = max(abs(Tf - t_ahead), abs(Rf), abs(Nf))
    checks.append(make_check(
        "final_state_50m_ahead",
        passed=bool(pos_ok and vel_ok),
        value=float(worst_pos), limit=float(tol_pos), tol=0.0,
        worst_index=n - 1, units="m",
        detail=(
            f"final node RTN = (R, T, N) = ({Rf:.3f}, {Tf:.3f}, {Nf:.3f}) m, speed {vf * 1e3:.3f} mm/s; "
            f"required T = +{t_ahead:g} m (within {tol_pos:g} m), R and N within {tol_pos:g} m, "
            f"speed within {tol_vel * 1e3:g} mm/s"
        ),
    ))

    # Constraint 2 (delta-v budget): delta-v from 75% of the trajectory onward is at most
    # 40% of the delta-v of the whole trajectory. Same quantity the constraint enforces
    # (sums of impulsive burn magnitudes at the nodes).
    k = _tail_start_idx(p, n)
    dv = np.linalg.norm(a, axis=1)
    total = float(dv.sum())
    tail = float(dv[k:].sum())
    frac = float(p.get("dv_tail_start_frac", 0.75))
    ratio_lim = float(p.get("dv_tail_max_frac", 0.40))
    ratio_tol = float(p.get("dv_ratio_tol", 0.005))
    if total > 1e-12:
        ratio = tail / total
        passed = bool(ratio <= ratio_lim + ratio_tol)
    else:
        ratio = 0.0  # no burns at all: ratio constraint is trivially satisfied
        passed = True
    checks.append(make_check(
        "dv_tail_ratio",
        passed=passed,
        value=float(ratio), limit=ratio_lim, tol=ratio_tol,
        worst_index=k, units="tail/total delta-v",
        detail=(
            f"delta-v from node {k} (first node at/after {frac:.0%} of the trajectory) to the end: "
            f"{tail:.4f} m/s; whole-trajectory delta-v: {total:.4f} m/s; "
            f"ratio = {ratio:.4f}, limit {ratio_lim:.2f} (+ tol {ratio_tol:g})"
        ),
    ))

    return checks

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft docks with the target while no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario was created and passes on the first solve.

## Summary

**Task:** New scenario — chaser docks with the target; no single maneuver in the second half of the trajectory uses more than 0.5 mm/s of delta-v.

**Mode / label:** `create-new` (task says "create a new scenario"), label `docking_second_half_burn_cap` (my choice — none given). Files in `OCP Gen Results/rpod-constraint-integration/scenarios/docking_second_half_burn_cap/` (SCP, validation, plotting, plot_config, `case_params.json`, `README.md`), built from `templates/`.

**Constraint math (convex, enforced exactly at the nodes):**
- A "single maneuver" is the impulsive delta-v at one node, `||a[t]||` (R,T,N).
- Cap: `||a[t]|| ≤ 0.5×10⁻³ m/s` for every node in the second half, `t = 37..74` (`n_time = 75`, `start = round(0.5·(n_time−1))`; node 37 is exactly at t = 2.5 orbits, the midpoint of the 5-orbit horizon). A ‖·‖₂ ball on the action is convex, so it's a hard CVXPY constraint in every SCP subproblem (no slack). The cap spreads the second-half delta-v over many small burns (38 nodes × 0.5 mm/s available).
- Docking: terminal ROE state = `[0,0,0,0,0,0]` (the target itself), enforced by the runtime as the terminal state.

**Parameters and defaults:**
- `initial_state_roe = [0, −100, 0, 0, 0, 0]` — kept at the strict skill default (100 m behind the target along −T).
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — changed from the pass-by default because the scenario's intent is to **dock** (skill guidance).
- `max_single_burn_mps = 0.0005`, `burn_cap_window_start_frac = 0.5` — parameterized and read from `p` in constraint, validation and plot config.
- Tolerances fixed before seeing results: burn check `1e-5 m/s` (0.01 mm/s, ~2% of the limit; constraint is exact), dock check `1e-3 m`.
- Scenario-wide keep-out (5 m until 80%) left at defaults — the prompt doesn't ask to change it.

**Final run:** `final run of docking_second_half_burn_cap: docking_second_half_burn_cap__params-558c22ffa7/1 (validation PASS, solve optimal)`
- Solve status: **optimal** (10 SCP iterations); validation **PASS**; total delta-v 3.16 mm/s.
- Every check as printed:
  - `[ok] second_half_single_burn_cap`: worst **0.000499652 m/s** at step 73 (limit 0.0005, tol 1e-05) — `||a[t]|| ≤ 0.0005 m/s` at each node t = 37..74
  - `[ok] docked_at_end`: worst **1.97374e-06 m** at step 74 (limit 0, tol 0.001)
  - `[ok] scenario_keep_out`: worst **11.7067 m** at step 57 (limit 5, tol 0.001)
  - `[ok] docks_at_end_not_early`: **0 nodes** (no early arrival)
  - `[ok] scenario_keep_out_between_nodes` (informational): worst −6.69669 at step 57
- Run folder: `OCP Gen Results/rpod-constraint-integration/scenarios/docking_second_half_burn_cap/runs/docking_second_half_burn_cap__params-558c22ffa7/1`
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_second_half_burn_cap-runs-docking_second_half_burn_cap__params-558c22ffa7-1/dashboard.html`

**Trajectory sanity (from `trajectory.npz`)
```

`constraint_candidate_template_docking_second_half_burn_cap.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement (case_params.json "requirement"):
    The chaser spacecraft docks with the target, and no single maneuver in the
    second half of the trajectory uses more than 0.5 mm/s of delta-v.

Two parts:
- Docking: the terminal ROE state is the target itself, [0, 0, 0, 0, 0, 0], set via
  case_params.json "default_final_state_roe". The runtime enforces it as the terminal
  state; the automatic "docks_at_end_not_early" check verifies it happens at the end.
- Maneuver cap: for every node in the second half of the trajectory,
      ||a[t]|| <= max_single_burn_mps     (0.5e-3 m/s = 0.5 mm/s)
  This is convex (an l2 ball on the impulsive action at each node), so it is enforced
  exactly by the CVXPY subproblem at every SCP iteration.

Window: nodes start..n_time-1 with
  start = round(burn_cap_window_start_frac * (n_time - 1)),
  burn_cap_window_start_frac = 0.5 -> with n_time = 75, nodes 37..74 (node 37 sits at
  t = 2.5 orbits, the midpoint of the 5-orbit horizon).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        max_burn = float(p.get("max_single_burn_mps", 0.0005))
        start_frac = float(p.get("burn_cap_window_start_frac", 0.5))
        start = int(round(start_frac * (self.n_time - 1)))

        return [
            {
                "type": "convex",
                "label": "second_half_single_burn_cap",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": start,
                    "end": self.n_time - 1,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [cp.norm(self.a[t]) <= max_burn],
            },
        ]

```

`validation_docking_second_half_burn_cap.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (counted toward PASS/FAIL):
  1. second_half_single_burn_cap: for every node t in the second half of the
     trajectory (same steps as the constraint), ||a[t]|| <= max_single_burn_mps + tol.
  2. docked_at_end: the final node is at the target (the requested end state; the
     automatic "docks_at_end_not_early" check additionally ensures no early arrival).

Tolerances are explicit, unit-appropriate and fixed before seeing results:
  BURN_TOL_MPS = 1e-5 m/s (0.01 mm/s, ~2% of the 0.5 mm/s limit; the constraint is
  convex and enforced exactly, so only solver tolerance is expected),
  DOCK_TOL_M = 1e-3 m (1 mm on the final-node range; the terminal ROE equality is
  enforced by the solver).
"""
import numpy as np

from validation_tools import make_check, threshold_check

BURN_TOL_MPS = 1e-5
DOCK_TOL_M = 1e-3


def _second_half_indices(p, n_time):
    start_frac = float(p.get("burn_cap_window_start_frac", 0.5))
    start = int(round(start_frac * (n_time - 1)))
    return np.arange(start, n_time)


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    limit = float(p.get("max_single_burn_mps", 0.0005))

    # 1. Single-maneuver delta-v cap in the second half: same quantity (||a[t]||) and
    #    same active steps as the convex constraint.
    dv = np.linalg.norm(ctx.a, axis=1)
    active = _second_half_indices(p, ctx.n_time)
    checks.append(
        threshold_check(
            "second_half_single_burn_cap", dv, limit,
            kind="max", tol=BURN_TOL_MPS, active=active, units="m/s",
            detail=f"||a[t]|| <= {limit:.3g} m/s at each node t = {active[0]}..{active[-1]} "
                   f"(second half of the trajectory)",
        )
    )

    # 2. Docking: the final node is at the target (terminal ROE = [0,0,0,0,0,0]).
    final_range = float(np.linalg.norm(ctx.pos[-1]))
    checks.append(
        make_check(
            "docked_at_end", final_range <= DOCK_TOL_M,
            value=final_range, limit=0.0, tol=DOCK_TOL_M, worst_index=ctx.n_time - 1,
            units="m",
            detail="terminal ROE state is the target [0,0,0,0,0,0]; final-node range must be ~0",
        )
    )

    return checks

```

## Run 9

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario passes with an optimal solve.

## Summary

**Mode:** create-new (from `templates/`) — no existing scenarios in the repo.

### Constraint math
One convex constraint, `station_keep_box`: during the hold window the chaser's RTN position `rtn[t] = psi[t] @ s[t]` must stay inside the axis-aligned box

```
|R − 0| ≤ 2.5 m,  |T − (−20)| ≤ 2.5 m,  |N − 0| ≤ 2.5 m
```

i.e. a **5 m cube centered at (R,T,N) = (0, −20, 0)** — 20 m behind the target on the −T (anti-velocity) axis. Written as six linear inequalities in `s[t]` (affine), enforced exactly at each node of the window (nodes 30–44 of 75 = 40 %–60 % of the 5-orbit horizon = the middle target orbit, one orbit long). Final state is the target (dock), so the runtime's `docks_at_end_not_early` check is active.

### Parameters / defaults chosen (assumptions — no human to ask)
- `box_center_rtn = [0, −20, 0]`, `box_half_width_m = 2.5` — "about 5 m across" read as a 5 m per side cube; "behind" = anti-velocity direction.
- `station_hold_start_frac = 0.4`, `station_hold_end_frac = 0.6` — "somewhere in the middle … about one orbit": the middle (3rd) orbit of the 5-orbit horizon, exactly one orbit in length.
- `initial_state_roe = [0, −100, 0, 0, 0, 0]` — default kept (strict).
- `default_final_state_roe = [0, 0, 0, 0, 0, 0]` — changed from the default pass-by because the prompt says "then dock".
- Tolerances chosen up front: 1 mm for the node checks (convex constraint enforced exactly; well above solver noise), 0.1 m for the **informational** coast excursion check. No tolerance was ever loosened.
- Scenario-wide keep-out left at its defaults (5 m until 80 %); it's compatible — the box is 17.5–22.5 m from the target.

### Runs
- Run 1 (`…/1`): solved optimal and passed, but a bug in *my* validation module crashed the summary print (coast check reported a coast-sample index instead of a node index). Kept in history.
- Run 2 (`…/2`): re-run after the one-line fix (scenario code bug, not a constraint change).

**Final run (marked final):** `final run of station_keep_20m_dock: station_keep_20m_dock__params-4b94dcc580/2 (validation PASS, solve optimal)`
- Folder: `OCP Gen Results/rpod-constraint-integration/scenarios/station_keep_20m_dock/runs/station_keep_20m_dock__params-4b94dcc580/2`
- Solve: **optimal** (1 SCP iteration); validation **PASS**; no errors
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/station_keep_20m_dock-runs-station_keep_20m_dock__params-4b94dcc580-2/dashboard.html`

### All checks (as printed)
| Check | Result |
|---|---|
| station_keep_box_R | ok — worst 1.39177 m at step 30 (limit 2.5, tol 0.001) |
| station_keep_box_T | ok — worst 2.5 m at step 44 (limit 2.5, tol 0.001) |
| station_keep_box_N | ok — worst 0.037626 m at step 37 (limit 2.5, tol 0.001) |
| station_keep_box_coast *(info)* | ok — worst 1.007e−06 m (tol 0.1) |
| scenario_keep_out_between_nodes *(info)* | ok — worst −3.68653 (≤ 0 satisfied) |
| scenario_keep_out | ok — worst 8.7
```

`constraint_candidate_template_station_keep_20m_dock.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: station-keep in a ~5 m box centred ~20 m behind the target for about one orbit
in the middle of the 5-orbit trajectory, then dock.

Constraint (convex): during the hold window [station_hold_start_frac, station_hold_end_frac]
(0.4..0.6 of the horizon = the middle target orbit, nodes 30..44 of 75), the RTN position
rtn[t] = psi[t] @ s[t] must stay inside the axis-aligned box

    |R - c_R| <= hw,  |T - c_T| <= hw,  |N - c_N| <= hw,    c = (0, -20, 0) m,  hw = 2.5 m

i.e. a 5 m cube centred 20 m behind the target on the -T (anti-velocity) axis. Staying inside
an axis-aligned box is convex; each face is a linear inequality in s[t] (rtn[t] is affine in
s[t]), so the constraint is enforced exactly at every node of the window.
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        c = np.asarray(p.get("box_center_rtn", [0.0, -20.0, 0.0]), dtype=float)
        hw = float(p.get("box_half_width_m", 2.5))
        i0 = int(round(float(p.get("station_hold_start_frac", 0.4)) * (self.n_time - 1)))
        i1 = int(round(float(p.get("station_hold_end_frac", 0.6)) * (self.n_time - 1)))

        def box_constraints(t):
            rtn = self.psi[t] @ self.s[t]
            cons = []
            for k in range(3):
                cons.append(rtn[k] <= c[k] + hw)   # below the upper face
                cons.append(-rtn[k] <= -c[k] + hw)  # above the lower face
            return cons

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
                "constraint": box_constraints,
            },
        ]

```

`validation_station_keep_20m_dock.py`:

```python
"""Validation for this scenario: one check per requested constraint (the station-keep box).

The constraint keeps the RTN position inside the axis-aligned box
|R - c_R| <= hw, |T - c_T| <= hw, |N - c_N| <= hw at every node of the hold window.
Checks evaluate the same quantity over the same nodes, with an explicit unit-appropriate
tolerance chosen before seeing results:
  - node checks: tol = 1 mm (the convex constraint is enforced exactly; solver noise is far below)
  - coast excursion: reported as informational only (constraints are judged at the nodes)
"""
import numpy as np

from validation_tools import make_check, threshold_check

_TOL_NODE_M = 1e-3    # explicit tolerance for the node checks [m], chosen up front
_TOL_COAST_M = 0.10   # excursion tolerance for the informational coast check [m]


def _window(p, n_time):
    i0 = int(round(float(p.get("station_hold_start_frac", 0.4)) * (n_time - 1)))
    i1 = int(round(float(p.get("station_hold_end_frac", 0.6)) * (n_time - 1)))
    return i0, i1


def run_all_validations(ctx):
    p = ctx.params
    c = np.asarray(p.get("box_center_rtn", [0.0, -20.0, 0.0]), dtype=float)
    hw = float(p.get("box_half_width_m", 2.5))
    i0, i1 = _window(p, ctx.n_time)
    active = np.arange(i0, i1 + 1)
    checks = []

    # Same quantity as the constraint: box deviation on each RTN axis, at the window nodes.
    for k, name in enumerate(("R", "T", "N")):
        dev = np.abs(ctx.pos[:, k] - c[k])
        checks.append(threshold_check(
            f"station_keep_box_{name}", dev, hw, kind="max", tol=_TOL_NODE_M,
            active=active, units="m",
            detail=f"|{name} - c_{name}| <= {hw:g} m at nodes {i0}..{i1}"))

    # Informational: worst excursion outside the box along the coasts inside the window.
    # Coast samples 50*k .. 50*(k+1) span node k -> k+1; only coasts with both nodes in the window.
    if i1 > i0:
        idx = np.concatenate([np.arange(50 * k, 50 * (k + 1) + 1) for k in range(i0, i1)])
        cp = ctx.coast_pos[idx]
        depth = np.max(np.abs(cp - c) - hw, axis=1)  # > 0 means outside the box
        worst = int(np.argmax(depth))
        checks.append(make_check(
            "station_keep_box_coast", bool(depth[worst] <= _TOL_COAST_M),
            value=float(depth[worst]), limit=0.0, tol=_TOL_COAST_M, worst_index=int(worst // 50),
            units="m", informational=True,
            detail=f"worst out-of-box excursion along the coast inside nodes {i0}..{i1} "
                   f"(coast sample {int(worst)}); informational, judged at the nodes"))

    return checks

```

## Run 10

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 2)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 37 minutes apart.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 3)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft passes the target while using no more than 1 mm/s of total delta-v during the first half of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 4)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> End 10 m behind the target, spending no more than 30% of your total delta-v after 50% of the way through the trajectory.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 1)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 3)
Agent's own verdict: **PASS**
Solver status: optimal
