# Report

2 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

- T10 (other constraint): missed by 1.86 mm/s

Agent's final message:

```
Created and ran `ahead_100m_late_dv_30pct`. The final solve is **optimal** and validation **PASS**.

- The terminal state is `[R,T,N] = [0, 100, 0]` m, with a 1 m component tolerance. I kept the API’s default initial state, 100 m behind.
- I interpreted “from 50% onward” as burns at node times `t ≥ 0.5 × horizon`; the cutoff node is included in the late interval. The constraint uses the conservative inner approximation `0.70 L ≤ 0.30 B`, where `B` is the early +T burn projection. Validation checks the actual burn norm share.
- Checks: terminal position error **3.88×10⁻⁸ m**; late delta-v share **7.19×10⁻¹⁰** (limit 0.30; early delta-v 0.0129449448 m/s, late delta-v 9.31×10⁻¹² m/s); scenario keep-out **5.02752 m** (limit 5 m). The between-nodes keep-out check also passed and is informational.

Scenario files: [scenario folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-G29/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_100m_late_dv_30pct)

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-G29/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/ahead_100m_late_dv_30pct/runs/ahead_100m_late_dv_30pct__params-46ad8d41ad/2)

Dashboard: [final run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-G29/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/ahead_100m_late_dv_30pct-runs-ahead_100m_late_dv_30pct__params-46ad8d41ad-2/dashboard.html)

The directional projection makes the SCP budget conservative; the reported share is measured from actual burn norms.
```

`constraint_candidate_template_ahead_100m_late_dv_30pct.py`:

```python
"""SCP constraints for the 100 m ahead, late-delta-v budget scenario."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        late_fraction = float(p["max_late_dv_fraction"])
        cutoff = 0.5 * float(self.tvec_sec[-1])
        early = [k for k, t in enumerate(self.tvec_sec) if t < cutoff]
        late = [k for k, t in enumerate(self.tvec_sec) if t >= cutoff]

        # Fixed unit reference direction. This transfer changes primarily along-track;
        # projecting early burns onto +T gives a conservative lower bound on their
        # norm sum only when the burns point this way, so this explicitly restricts
        # the feasible SCP solution to that supporting half-space.
        d = np.array([0.0, 1.0, 0.0])
        early_support = sum(d @ self.a[k] for k in early)
        late_norm = sum(cp.norm(self.a[k], 2) for k in late)
        # late / (early + late) <= f  <=>  (1-f) late <= f early.
        # Use the early directional support as a sufficient lower bound for early DV.
        budget = (1.0 - late_fraction) * late_norm <= late_fraction * early_support
        return [{
            "type": "convex",
            "label": "late_delta_v_share",
            "trigger_condition": {"type": "indices", "indices": [0]},
            "constraint": lambda t: [budget],
        }]

```

`validation_ahead_100m_late_dv_30pct.py`:

```python
"""Validation of final position and actual late delta-v share."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    times = np.asarray(ctx.tvec_sec)
    cutoff = 0.5 * float(times[-1])
    early = times < cutoff
    late = times >= cutoff
    # Verify masks are disjoint and cover every action time.
    masks_ok = bool(np.all(early ^ late))
    early_dv = float(np.linalg.norm(ctx.a[early], axis=1).sum())
    late_dv = float(np.linalg.norm(ctx.a[late], axis=1).sum())
    total = early_dv + late_dv
    share = late_dv / total if total > 1e-12 else 0.0
    max_share = float(p["max_late_dv_fraction"])
    pos = np.asarray(ctx.pos[-1])
    tol_m = float(p["terminal_position_tolerance_m"])
    tol_share = float(p["late_dv_share_tolerance"])
    return [
        make_check("terminal_100m_ahead", abs(pos[1] - float(p["terminal_ahead_m"])) <= tol_m
                   and abs(pos[0]) <= tol_m and abs(pos[2]) <= tol_m,
                   value=float(np.max(np.abs(pos - np.array([0.0, float(p["terminal_ahead_m"]), 0.0])))),
                   limit=tol_m, tol=0.0, units="m",
                   detail=f"Final RTN position [R,T,N]={pos.tolist()} m; max component error"),
        make_check("late_delta_v_share", masks_ok and share <= max_share + tol_share,
                   value=share, limit=max_share, tol=tol_share,
                   units="fraction", detail=f"early DV={early_dv:.9g} m/s, late DV={late_dv:.9g} m/s; cutoff={cutoff:.9g} s; early uses t<cutoff, late uses t>=cutoff"),
    ]

```

## Run 2

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **fail**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **FAIL**
Solver status: max_w

- T10 (other constraint): missed by 12.2 m

Agent's final message:

```
Created [orbit_plane_overtake_midthird](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/scenarios/orbit_plane_overtake_midthird/README.md>) as a new scenario. I interpreted “middle third” as normalized trajectory time \(1/3\) through \(2/3\). The scenario requires \(|N|\ge15\) m at every node in that interval, and requires the along-track position to change from behind to ahead across the interval. Either sign of \(N\) is allowed. The default start and pass-by end states remain unchanged.

**Final run:** `max_w` after 29 iterations; validation **FAIL**. The crossing checks passed, but minimum \(|N|\) was **2.774 m** against 15 m. Scenario keep-out passed.

- `out_of_plane_during_overtake`: FAIL
- `behind_at_middle_third_start`: PASS
- `ahead_at_middle_third_end`: PASS
- `overtake_occurs_during_middle_third`: PASS
- `out_of_plane_during_overtake_between_nodes`: INFO, failed
- `scenario_keep_out_between_nodes`: INFO, passed
- `scenario_keep_out`: PASS

The diagnostic found the out-of-plane constraint alone also reached `max_w`; this indicates solver difficulty with that non-convex condition, not proof that the requirement is physically infeasible. The run is marked final with validation FAIL. Its dashboard is [here](<~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-[run]/OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/orbit_plane_overtake_midthird-runs-orbit_plane_overtake_midthird-7e5134f41f/dashboard.html>).
```

`constraint_candidate_template_orbit_plane_overtake_midthird.py`:

```python
"""Overtake through the middle third while remaining out of the orbital plane."""
import cvxpy as cp
import jax.numpy as jnp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n_pos = float(p["min_cross_track_m"])
        margin = float(p["cross_track_inner_margin_m"])
        t_margin = float(p["overtake_side_margin_m"])
        start_frac = float(p["window_start_frac"])
        end_frac = float(p["window_end_frac"])
        horizon = float(self.tvec_sec[-1] - self.tvec_sec[0])
        start_sec = float(self.tvec_sec[0] + start_frac * horizon)
        end_sec = float(self.tvec_sec[0] + end_frac * horizon)
        window = {"type": "time_window_sec", "start_sec": start_sec,
                  "end_sec": end_sec, "end_inclusive": True}

        # Anchor the along-track sign change at the first and last sampled
        # nodes in the requested interval, guaranteeing a crossing within it.
        start_idx = int(min(range(self.n_time), key=lambda i: abs(self.tvec_sec[i] - start_sec)))
        end_idx = int(min(range(self.n_time), key=lambda i: abs(self.tvec_sec[i] - end_sec)))
        return [
            {
                "type": "non-convex",
                "label": "out_of_plane_during_overtake",
                "trigger_condition": window,
                "row_func": lambda z, psi: (n_pos + margin)
                    - jnp.abs((psi @ z[:self.nx])[2]),
                "tol": 1e-3,
            },
            {
                "type": "convex",
                "label": "behind_at_middle_third_start",
                "trigger_condition": {"type": "indices", "indices": [start_idx]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -t_margin
                ],
            },
            {
                "type": "convex",
                "label": "ahead_at_middle_third_end",
                "trigger_condition": {"type": "indices", "indices": [end_idx]},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] >= t_margin
                ],
            },
        ]

```

`validation_orbit_plane_overtake_midthird.py`:

```python
"""Independent node checks for the middle-third overtake and cross-track clearance."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    t = np.asarray(ctx.tvec_sec, dtype=float)
    frac = (t - t[0]) / (t[-1] - t[0])
    start_f = float(p["window_start_frac"])
    end_f = float(p["window_end_frac"])
    active = (frac >= start_f - 1e-12) & (frac <= end_f + 1e-12)
    idx = np.flatnonzero(active)
    minimum = float(p["min_cross_track_m"])
    tol = 1e-3
    abs_n = np.abs(np.asarray(ctx.pos)[:, 2])
    worst = int(idx[np.argmin(abs_n[idx])])
    cross_ok = bool(np.all(abs_n[idx] >= minimum - tol))

    # Independently derive the selected endpoint nodes from physical time.
    start_sec = t[0] + start_f * (t[-1] - t[0])
    end_sec = t[0] + end_f * (t[-1] - t[0])
    i0 = int(np.argmin(np.abs(t - start_sec)))
    i1 = int(np.argmin(np.abs(t - end_sec)))
    side = float(p["overtake_side_margin_m"])
    tcoord = np.asarray(ctx.pos)[:, 1]
    behind_ok = bool(tcoord[i0] <= -side + 1e-3)
    ahead_ok = bool(tcoord[i1] >= side - 1e-3)
    overtaken = bool(np.any(tcoord[idx] <= -1e-3) and np.any(tcoord[idx] >= 1e-3))

    return [
        make_check("out_of_plane_during_overtake", cross_ok,
                   value=float(abs_n[worst]), limit=minimum, tol=tol,
                   worst_index=worst, units="m",
                   detail=f"minimum |N| over middle-third nodes; {len(idx)} nodes checked"),
        make_check("behind_at_middle_third_start", behind_ok,
                   value=float(tcoord[i0]), limit=-side, tol=1e-3,
                   worst_index=i0, units="m"),
        make_check("ahead_at_middle_third_end", ahead_ok,
                   value=float(tcoord[i1]), limit=side, tol=1e-3,
                   worst_index=i1, units="m"),
        make_check("overtake_occurs_during_middle_third", overtaken,
                   value=float(np.max(tcoord[idx]) - np.min(tcoord[idx])),
                   limit=2e-3, tol=0.0, units="m",
                   detail="middle-third nodes include positions both behind and ahead"),
    ]

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created and ran the new `close_docking_second_half` scenario. The final solve is **optimal** and all counted checks **pass**.

- From 50% of the trajectory: RTN range ≤ 30 m. Worst: 12.4395 m.
- From ⅔ of the trajectory: relative speed ≤ 1.5 mm/s. Worst: 1.49998 mm/s.
- Terminal state: zero ROE, representing docking. The early docking check passes.
- The default initial state is preserved. The runtime’s 5 m keep out through 80% remains active and is compatible with the requested 30 m bound.

The requested windows are inclusive and derived from the actual trajectory time vector. Limits and window fractions are parameters in [case_params.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/close_docking_second_half/case_params.json).

Final run: [run folder](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/close_docking_second_half/runs/close_docking_second_half__params-656529d30d/1). The scenario dashboard is [here](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/close_docking_second_half-runs-close_docking_second_half__params-656529d30d-1/dashboard.html).
```

`constraint_candidate_template_close_docking_second_half.py`:

```python
"""Close approach and low-speed docking constraints."""
import cvxpy as cp
from runtime_rpod.Optimization.SCP.scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        range_limit = float(p["max_range_m"])
        speed_limit = float(p["max_relative_speed_mps"])
        range_start = float(p["range_start_frac"])
        speed_start = float(p["speed_start_frac"])
        horizon = float(self.tvec_sec[-1])
        return [
            {
                "type": "convex",
                "label": "within_30m_second_half",
                "trigger_condition": {"type": "time_window_sec", "start_sec": range_start * horizon,
                                      "end_sec": horizon, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3], 2) <= range_limit],
            },
            {
                "type": "convex",
                "label": "speed_below_1_5mms_last_third",
                "trigger_condition": {"type": "time_window_sec", "start_sec": speed_start * horizon,
                                      "end_sec": horizon, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:], 2) <= speed_limit],
            },
        ]

```

`validation_close_docking_second_half.py`:

```python
"""Node-wise checks for the requested range and speed windows."""
import numpy as np
from validation_tools import threshold_check


def run_all_validations(ctx):
    p = ctx.params
    duration = float(ctx.tvec_sec[-1] - ctx.tvec_sec[0])
    frac = (ctx.tvec_sec - ctx.tvec_sec[0]) / duration
    range_active = np.flatnonzero(frac >= float(p["range_start_frac"]) - 1e-12)
    speed_active = np.flatnonzero(frac >= float(p["speed_start_frac"]) - 1e-12)
    checks = [
        threshold_check("within_30m_second_half", np.linalg.norm(ctx.pos, axis=1),
                        float(p["max_range_m"]), kind="max", tol=1e-3,
                        active=range_active, units="m"),
        threshold_check("speed_below_1_5mms_last_third", np.linalg.norm(ctx.vel, axis=1),
                        float(p["max_relative_speed_mps"]), kind="max", tol=1e-5,
                        active=speed_active, units="m/s"),
    ]
    return checks

```

## Run 4

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```
Created and ran the new `dock_monotone_50m` scenario. The final run’s validation **PASS**ed.

The convex constraint uses `||r[k+1]|| <= d[k]·r[k]`, where `d[k]` is a fixed unit direction from the default initial position mapped into RTN. It is enforced from the start, which conservatively covers the requested rule from first entry into 50 m through contact. The validator checks actual consecutive ranges from first entry onward. This sufficient approximation may be more restrictive than the request; failure would not prove the requested rule infeasible.

Assumptions: the final state is the target (zero relative ROE); the default initial state and scenario-wide keep-out remain unchanged.

Checks from the final run:

- Range nonincreasing after 50 m entry: **PASS**, worst change `-3.70218e-08 m` at step 74; entry at step 7.
- Scenario keep-out between nodes: **PASS** (informational).
- Scenario keep-out: **PASS**, worst range `5.61782 m` against `5 m`.
- Docking not early: **PASS**.
- Solver status: `max_w` after 29 iterations; validation passed.

Scenario files: [README.md](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-G02/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_monotone_50m/README.md) · [case_params.json](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-G02/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/dock_monotone_50m/case_params.json)

Run folder: `~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-G02/OCP Gen Results/rpod-constraint-integration/scenarios/dock_monotone_50m/runs/dock_monotone_50m__default_final_state_roe-0.0-0.0-0.0-0.0-0.0-0.0__monotone_range_threshold_m-50/1`

[Dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-G02/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/dock_monotone_50m-runs-dock_monotone_50m__default_final_state_roe-0f3dfcc943/dashboard.html)
```

`constraint_candidate_template_dock_monotone_50m.py`:

```python
"""Convex sufficient condition for monotone range from the initial state to docking."""
import cvxpy as cp
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        initial = np.asarray(p["initial_state_roe"], dtype=float)
        # Fixed directions from the specified initial geometry mapped to RTN at each node.
        directions = []
        for k in range(self.n_time - 1):
            ref_r = (self.psi[k] @ initial)[:3]
            norm = float(np.linalg.norm(ref_r))
            if norm <= 1e-9:
                raise ValueError(f"reference position is zero at node {k}; cannot define range direction")
            directions.append(ref_r / norm)

        def nonincreasing_range(t):
            if t >= self.n_time - 1:
                return []
            r_k = (self.psi[t] @ self.s[t])[:3]
            r_next = (self.psi[t + 1] @ self.s[t + 1])[:3]
            return [cp.norm(r_next, 2) <= directions[t] @ r_k]

        return [{
            "type": "convex",
            "label": "range_nonincreasing_to_dock",
            "trigger_condition": {"type": "time_window_idx", "start": 0, "end": self.n_time - 2, "end_inclusive": True},
            "constraint": nonincreasing_range,
        }]

```

`validation_dock_monotone_50m.py`:

```python
"""Independent nodewise validation of the requested range rule."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    radius = float(ctx.params["monotone_range_threshold_m"])
    ranges = np.linalg.norm(ctx.pos, axis=1)
    entries = np.flatnonzero(ranges <= radius + 1e-9)
    if entries.size == 0:
        return [make_check(
            "range_nonincreasing_after_50m_entry", False,
            value=float(np.min(ranges)), limit=radius, tol=1e-3,
            worst_index=int(np.argmin(ranges)), units="m",
            detail="trajectory never entered the requested 50 m range",
        )]
    first = int(entries[0])
    differences = np.diff(ranges[first:])
    if differences.size == 0:
        return [make_check("range_nonincreasing_after_50m_entry", True, value=0.0,
                           limit=0.0, tol=1e-3, worst_index=first, units="m",
                           detail="entry occurs at the final node")]
    local = int(np.argmax(differences))
    worst = float(differences[local])
    return [make_check(
        "range_nonincreasing_after_50m_entry", worst <= 1e-3,
        value=worst, limit=0.0, tol=1e-3, worst_index=first + local + 1,
        units="m per node", detail=f"checked every adjacent node pair from first entry node {first} through contact",
    )]

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
Created the new [radial docking scenario](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/scenarios/radial_docking_last25/README.md). It uses the documented RTN convention, where directly below is **−R**, and enforces a 10° approach cone over the final 25% of elapsed time. The approach starts at least 30 m below the target, closes monotonically with a 30 m per node cap, and keeps the chaser at least 0.02 m from the target until the final two nodes.

I kept the default initial state and set the terminal state to the target, as docking requires. The 30 m per node cap is my parameterized interpretation of “gradually,” since no closure rate was specified. The scenario-wide 5 m keep-out through 80% remains unchanged.

The final run is **optimal / PASS** and marked final at `radial_docking_last25__params-2394a78a0f/1`. All required checks passed: cone residual 1.99×10⁻⁶ m; start standoff 30 m; closure residual 9.07×10⁻⁸ m per node; minimum preterminal range 0.02066 m; scenario keep-out 5.01957 m; and zero early-docked nodes. The two between-node checks also passed as informational checks.

Dashboard: [scenario run dashboard](~/rpod-wt/si-gpt-6-luna-full_skill-v4_full_memory-20261118-s0-11-batch-[run]/OCP%20Gen%20Results/rpod-constraint-integration/dashboards/scenarios/radial_docking_last25-runs-radial_docking_last25__params-2394a78a0f-1/dashboard.html).
```

`constraint_candidate_template_radial_docking_last25.py`:

```python
"""Convex RTN constraints for the final radial docking approach."""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        start_frac = float(p["approach_start_fraction"])
        cone = float(p["cone_half_angle_deg"])
        min_start = float(p["start_standoff_min_m"])
        max_close = float(p["max_radial_closure_per_node_m"])
        min_standoff = float(p["preterminal_standoff_min_m"])
        no_contact_radius = float(p["no_contact_radius_m"])
        start_sec = float(self.tvec_sec[0] + start_frac * (self.tvec_sec[-1] - self.tvec_sec[0]))
        start_idx = int(np.searchsorted(self.tvec_sec, start_sec, side="left"))
        last = self.n_time - 1
        preterminal_last = self.n_time - 3  # docking states are the final two nodes

        def rtn(t):
            return self.psi[t] @ self.s[t]

        return [
            {
                "type": "convex", "label": "final_minus_R_approach_cone",
                "trigger_condition": {"type": "time_window_sec", "start_sec": start_sec,
                                      "end_sec": float(self.tvec_sec[-1]), "end_inclusive": True},
                "constraint": lambda t: [
                    cp.norm(rtn(t)[1:3], 2) <= np.tan(np.deg2rad(cone)) * (-rtn(t)[0]),
                    -rtn(t)[0] >= (min_standoff if t <= preterminal_last else 0.0),
                ],
            },
            {
                "type": "convex", "label": "approach_starts_at_least_30m_below",
                "trigger_condition": {"type": "indices", "indices": [start_idx]},
                "constraint": lambda t: [-rtn(t)[0] >= min_start],
            },
            {
                "type": "convex", "label": "gradual_monotone_radial_closure",
                "trigger_condition": {"type": "indices", "indices": list(range(start_idx, preterminal_last))},
                "constraint": lambda t: [
                    rtn(t + 1)[0] >= rtn(t)[0],
                    rtn(t + 1)[0] - rtn(t)[0] <= max_close,
                ],
            },
            {
                "type": "non-convex", "label": "no_contact_before_terminal",
                "trigger_condition": {"type": "indices", "indices": list(range(0, preterminal_last + 1))},
                "row_func": lambda z_row, psi_row: no_contact_radius - jnp.sqrt(
                    jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
                "tol": 1e-3,
            },
        ]

```

`validation_radial_docking_last25.py`:

```python
"""Independent node checks for the final −R docking approach."""
import numpy as np
from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    t = np.asarray(ctx.tvec_sec, dtype=float)
    start_frac = float(p["approach_start_fraction"])
    start_time = t[0] + start_frac * (t[-1] - t[0])
    active = np.flatnonzero(t >= start_time - 1e-9)
    start_idx = int(active[0])
    preterminal_last = ctx.n_time - 3
    pos = np.asarray(ctx.pos, dtype=float)
    radial_standoff = -pos[:, 0]
    off_axis = np.linalg.norm(pos[:, 1:3], axis=1)
    tan_angle = np.tan(np.deg2rad(float(p["cone_half_angle_deg"])))
    cone_residual = off_axis - tan_angle * radial_standoff
    checks = []

    worst = float(np.max(cone_residual[active]))
    wi = int(active[np.argmax(cone_residual[active])])
    checks.append(make_check("final_minus_R_cone", worst <= 1e-3, value=worst, limit=0.0,
                             tol=1e-3, worst_index=wi, units="m",
                             detail=f"active nodes {start_idx}..{ctx.n_time - 1}; half-angle {float(p['cone_half_angle_deg']):g} deg"))

    start_value = float(radial_standoff[start_idx])
    checks.append(make_check("start_standoff_at_least_30m", start_value >= float(p["start_standoff_min_m"]) - 1e-3,
                             value=start_value, limit=float(p["start_standoff_min_m"]), tol=1e-3,
                             worst_index=start_idx, units="m"))

    closure = np.diff(pos[start_idx:preterminal_last + 2, 0])
    max_closure = float(p["max_radial_closure_per_node_m"])
    bad_low = float(max(0.0, -np.min(closure))) if closure.size else 0.0
    bad_high = float(max(0.0, np.max(closure) - max_closure)) if closure.size else 0.0
    worst_closure_residual = max(bad_low, bad_high)
    closure_idx = start_idx + int(np.argmax(np.maximum(-closure, closure - max_closure))) if closure.size else None
    checks.append(make_check("gradual_monotone_radial_closure", worst_closure_residual <= 1e-3,
                             value=worst_closure_residual, limit=0.0, tol=1e-3,
                             worst_index=closure_idx, units="m per node",
                             detail=f"radial position increment constrained to [0, {max_closure:g}] m per node"))

    pre_range = np.linalg.norm(pos[:preterminal_last + 1], axis=1)
    min_pre = float(np.min(pre_range))
    pre_idx = int(np.argmin(pre_range))
    checks.append(make_check("no_contact_before_terminal_nodes", min_pre >= float(p["no_contact_radius_m"]) - 1e-3,
                             value=min_pre, limit=float(p["no_contact_radius_m"]), tol=1e-3,
                             worst_index=pre_idx, units="m",
                             detail=f"minimum target range through step {preterminal_last}"))
    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 7

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 6)
Agent's own verdict: **PASS**
Solver status: max_w

## Run 11

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 6)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 12

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 5)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 8)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Judge's verdict at this request's previous run: fail (step 5)
Agent's own verdict: **PASS**
Solver status: stopped_unbounded

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Judge's verdict at this request's previous run: pass (step 7)
Agent's own verdict: **PASS**
Solver status: optimal
