# Report

4 failed runs and 16 passing runs, 13 of them shown short.

## Run 1

Request:

> Approach from nadir and dock. Start the final approach at least 6 m below the target 45 minutes or so before contact, stay within 10 degrees of the local vertical from then on, and keep the relative speed under 18 cm per minute over that stretch.

Judge's verdict: **fail**
Agent's own verdict: **PASS**
Solver status: optimal

- T05 (approach cone): missed by 2.07 m

Agent's final message:

```
The scenario runs and passes: solve `optimal`, validation **PASS**, final run `nadir_final_approach_dock-fde3b7fb/2`.

**Result (final run, all checks as printed)**

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `final_approach_standoff_at_start` | 6 m at step 66 (24547 s) | ≥ 6 m (tol 1e-3) | ok |
| `final_approach_cone_10deg` | 1.0e-7 m at step 73 (27151 s) | ≤ 0 (tol 1e-3 m) | ok |
| `final_approach_relative_speed` | 0.003 m/s at step 68 (25291 s) | ≤ 0.003 m/s (tol 1e-5) | ok |
| `scenario_keep_out` | 57.3 m at step 59 | ≥ 5 m | ok |
| `docks_at_end_not_early` | 0 nodes | — | ok |

The speed cap is active at its limit at step 68, and the cone is active at the end of the window. The R–T figure shows the chaser swinging to about 14 m below the target and descending onto the target inside the cone. I looked at that figure only; I did not inspect the speed and cone figures.

**What was built** (`OCP Gen Results/rpod-constraint-integration/scenarios/nadir_final_approach_dock/`)

- **Mode: create-new.** The repo has no existing scenarios, so there was nothing to clone and no originals to keep untouched.
- **Window:** contact is the last node, `t_contact = tvec[-1]`. The window starts at the last node with `tvec ≤ t_contact − 45 min` (rounded to the earlier node) and runs to the last node.
- **Nadir standoff:** at the window start, `−R ≥ 6 m`.
- **Nadir cone:** from the window start, `‖(T,N)‖ ≤ tan(10°)·(−R)`, apex at the target. The solver enforces it on every window node except the final one, because the apex sits there (r8a). Validation checks it on the full window.
- **Speed cap:** `‖v‖ ≤ 18 cm/min = 0.003 m/s` on every window node.
- All three constraints are convex.

**Choices I made without asking**

- **Final state changed to the target**, `[0,0,0,0,0,0]`, because the request says to dock. The start state stays at the default `[0,−100,0,0,0,0]`.
- **"Approach from nadir"** is enforced through the standoff and the nadir cone, not by changing the start state.
- **Contact time** is taken as the final node.
- **Parameters** live in `case_params.json`: 45 min lead, 6 m standoff, 10° half-angle, 18 cm/min cap.
- **Tolerances** were fixed before the run: 1e-3 m for distances and 1e-5 m/s for speed.
- **Scenario-wide keep-out** is unchanged. The window opens at about 90% of the horizon, after the 80% keep-out ends.

**Run history**

- Run 1 (`…-fde3b7fb/1`) solved and passed validation, but the figure step failed because I passed a `limit_kind` argument that `metric_figure` does not accept. It is kept as the record.
- I removed that argument and re-ran as run 2, which is marked final.

**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/nadir_final_approach_dock-runs-nadir_final_approach_dock-fde3b7fb-2/dashboard.html`

Git was not used in this run.
```

`constraint_candidate_template_nadir_final_approach_dock.py`:

```python
"""Scenario SCP file: final approach from nadir and docking.

Window (contact = last node, t_contact = tvec_sec[-1]):
  k0 = last node with tvec_sec <= t_contact - final_approach_lead_min * 60   (rounded EARLIER, r6b)
  - nadir standoff: at node k0, the chaser is at least d m below the target (-R >= d)
  - approach cone: from k0 on, the off-axis (T,N) norm <= tan(half_angle) * (-R), apex at the
    target, axis = local vertical (nadir, -R). Enforced on k0..n_time-2; the final node is
    excluded because the terminal state puts the chaser at the apex (r8a). Validation keeps it.
  - relative speed: |v| <= v_max on every node k0..n_time-1, v_max = 18 cm/min = 0.003 m/s.
All three are convex (second-order cone, linear, norm bound).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def final_approach_window(tvec_sec, p):
    """Return (k0, last): the enforced window start node and the last node index."""
    tvec = np.asarray(tvec_sec, dtype=float)
    last = len(tvec) - 1
    lead_sec = float(p.get("final_approach_lead_min", 45.0)) * 60.0
    idx = np.nonzero(tvec <= tvec[-1] - lead_sec + 1e-9)[0]
    k0 = int(idx[-1]) if idx.size else 0
    return k0, last


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        k0, last = final_approach_window(self.tvec_sec, p)
        d_min = float(p.get("nadir_standoff_m", 6.0))
        half_angle = float(p.get("cone_half_angle_deg", 10.0))
        v_max = float(p.get("max_relative_speed_cm_per_min", 18.0)) / 100.0 / 60.0  # m/s
        tan_half = np.tan(np.deg2rad(half_angle))

        return [
            {
                "type": "convex",
                "label": "final_approach_nadir_standoff",
                "trigger_condition": {"type": "indices", "indices": [k0]},
                # -R >= d at the window start: the chaser is d m on the nadir side
                "constraint": lambda t: [-(self.psi[t] @ self.s[t])[0] >= d_min],
            },
            {
                "type": "convex",
                "label": "final_approach_cone_nadir",
                # solver: k0..last-1 (final node excluded, r8a); validation keeps the last node
                "trigger_condition": {"type": "indices", "indices": list(range(k0, last))},
                # off-axis (T, N) norm <= tan(half) * (-R): cone about nadir, apex at the target
                "constraint": lambda t: [
                    cp.norm((self.psi[t] @ self.s[t])[1:3]) <= tan_half * (-(self.psi[t] @ self.s[t])[0])
                ],
            },
            {
                "type": "convex",
                "label": "final_approach_speed_cap",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": last, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_max],
            },
        ]

```

`validation_nadir_final_approach_dock.py`:

```python
"""Validation: one check per requested constraint, on the original requirement.

Window: k0 = last node with tvec <= t_contact - 45 min (same rule as the SCP file).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def _final_approach_window(tvec_sec, p):
    tvec = np.asarray(tvec_sec, dtype=float)
    last = len(tvec) - 1
    lead_sec = float(p.get("final_approach_lead_min", 45.0)) * 60.0
    idx = np.nonzero(tvec <= tvec[-1] - lead_sec + 1e-9)[0]
    k0 = int(idx[-1]) if idx.size else 0
    return k0, last


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    k0, last = _final_approach_window(ctx.tvec_sec, p)
    d_min = float(p.get("nadir_standoff_m", 6.0))
    half_angle = float(p.get("cone_half_angle_deg", 10.0))
    v_max_cm_min = float(p.get("max_relative_speed_cm_per_min", 18.0))
    v_max = v_max_cm_min / 100.0 / 60.0  # m/s
    tan_half = np.tan(np.deg2rad(half_angle))
    tol_m = 1e-3
    tol_speed = 1e-5  # m/s (0.01 mm/s)

    # 1) At the window start the chaser is at least d m below the target (nadir side): -R >= d.
    standoff = -ctx.pos[:, 0]
    checks.append(threshold_check(
        "final_approach_standoff_at_start", standoff, d_min, kind="min", tol=tol_m,
        active=np.array([k0]), units="m"))

    # 2) From k0 to contact, the chaser stays within the cone about nadir (local vertical):
    #    |(T,N)| - tan(half) * (-R) <= 0. Apex at the target, so the final node holds trivially.
    off_axis = np.linalg.norm(ctx.pos[:, 1:3], axis=1)
    cone_excess = off_axis - tan_half * (-ctx.pos[:, 0])
    window = np.arange(k0, last + 1)
    checks.append(threshold_check(
        "final_approach_cone_10deg", cone_excess, 0.0, kind="max", tol=tol_m,
        active=window, units="m (off-axis minus tan(half) x standoff)"))

    # 3) Relative speed from k0 to contact is at most 18 cm/min.
    speed = np.linalg.norm(ctx.vel, axis=1)
    checks.append(threshold_check(
        "final_approach_relative_speed", speed, v_max, kind="max", tol=tol_speed,
        active=window, units="m/s"))
    return checks

```

## Run 2

Request:

> Create a new scenario where the chaser must dock with the target, with at least 62 minutes between any two burns.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- the chaser reaches the target too early and waits there

Agent's final message:

```
The scenario solves to optimal but **FAILS** one check: the chaser docks at step 66 and waits there, which the runner flags as early docking. I did not add a constraint to fix that, because the requirement doesn't ask for one.

**Scenario:** `OCP Gen Results/rpod-constraint-integration/scenarios/dock_burn_gap_62min/` (new, create-new mode, nothing copied from other scenarios)

**Final run:** `runs/dock_burn_gap_62min-ae4d72b1/1/`, marked final.
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/dock_burn_gap_62min-runs-dock_burn_gap_62min-ae4d72b1-1/dashboard.html`

**Solve status:** `optimal` (3 iterations).

**Checks, as printed:**
- `burn_gap_min_62min`: ok. Burns at nodes 0, 11, 22, 44, 66. Minimum gap 68.19 min (4091 s), limit 62 min.
- `burn_off_schedule`: ok. Worst |a| 6.5e-14 m/s on non-schedule nodes.
- `start_state_at_node0`: ok. Error 4.1e-8 m.
- `docked_position_at_end`: ok. 1.1e-6 m (limit 0.01 m).
- `docked_velocity_at_end`: ok. 5.7e-11 m/s (limit 1e-4 m/s).
- `scenario_keep_out`: ok. Minimum range 5.01 m at step 59 (limit 5 m).
- `scenario_keep_out_between_nodes`: informational, not counted.
- `docks_at_end_not_early`: **FAIL**. Chaser is within 1 cm of the target from step 66 and sits there for the remaining nodes.

**Decisions I made:**
- **Burn spacing:** node spacing is 371.93 s, so 10 nodes is 61.99 min, just short of 62. I used g = 11 nodes (68.2 min). The first attempt with 10 nodes failed the runner's assertion and is kept in the run history.
- **Schedule:** burns allowed only at {0, 11, 22, 33, 44, 55, 66}; all other nodes are forced to a = 0. Node 74 is not used because the dynamics only apply a[t] for t ≤ n−2. A node-73 burn would be 7 nodes after 66, which is inside the spacing rule anyway.
- **Terminal state:** changed from the pass-by default to the target itself, `[0,0,0,0,0,0]`, because the requirement is to dock.
- **Start state:** kept at the default `[0,-100,0,0,0,0]`.
- **Tolerances:** chosen before the run: burn threshold 1e-4 m/s, forced-zero tolerance 1e-6 m/s, gap tolerance 0.01 min, docking 1 cm and 1e-4 m/s.

**Why it fails:** the optimizer found a valid solution that docks early and waits. The requirement as written does not prohibit that, and the runner's check does. The fix is a product decision, not a code bug, so I did not add an approach constraint or set `allow_early_docking`. Options:
1. Add an approach constraint, such as a standoff distance from the target before a chosen step. This needs the standoff distance and window from you.
2. Set `allow_early_docking: true` if early docking is acceptable for this requirement.

I did not run `--diagnose`, since the solve is feasible and the failure is an outcome of the requirement rather than an infeasibility.
```

`constraint_candidate_template_dock_burn_gap_62min.py`:

```python
"""Scenario SCP file: dock with the target, at least 62 minutes between any two burns.

Burn-gap rule (r4): the burns are restricted to a schedule of nodes spaced at least
g = ceil(cooldown / dt) nodes apart, so every pair of possible burns is >= cooldown apart.
All other nodes get a[t] = 0 (convex equality). The schedule is in case_params.json.
Note: the dynamics use a[t] only for t <= n_time-2 (s[t+1] = stm(s[t] + cim a[t])), so a burn
at the last node has no effect and is not part of the schedule.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cooldown_s = float(p.get("min_burn_gap_min", 62.0)) * 60.0
        dt = float(self.tvec_sec[1] - self.tvec_sec[0])
        g = int(np.ceil(cooldown_s / dt))  # nodes needed so that g * dt >= cooldown
        sched = sorted(int(k) for k in p["burn_nodes"])
        assert all(b - a >= g for a, b in zip(sched[:-1], sched[1:])), (
            f"burn schedule {sched} violates min spacing of {g} nodes (dt={dt:.3f} s)")
        assert sched[0] == 0 and sched[-1] <= self.n_time - 2, "burns must lie in 0..n_time-2"
        off_sched = [t for t in range(self.n_time) if t not in set(sched)]

        return [
            {
                "type": "convex",
                "label": "burn_gap_schedule",
                "trigger_condition": {"type": "indices", "indices": off_sched},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_dock_burn_gap_62min.py`:

```python
"""Validation for dock_burn_gap_62min.

Checks: (1) consecutive burns (|a| above a threshold) are >= 62 min apart, which is the
requirement; (2) no burn off the scheduled nodes (the solver's enforcement, same node set);
(3) the trajectory starts at the start state; (4) it ends docked (position and velocity ~0).
"""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time
    mag = np.linalg.norm(ctx.a, axis=1)
    burn_thr = float(p.get("burn_threshold_mps", 1e-4))
    zero_tol = float(p.get("zero_tol_mps", 1e-6))
    sched = sorted(int(k) for k in p["burn_nodes"])
    off = np.array([t for t in range(n) if t not in set(sched)], dtype=int)

    # (1) minimum spacing between burns, in minutes (pairwise min = min over consecutive burns)
    burn_idx = np.flatnonzero(mag > burn_thr)
    limit_min = float(p.get("min_burn_gap_min", 62.0))
    tol_min = float(p.get("gap_check_tol_min", 0.01))
    if burn_idx.size >= 2:
        gaps_min = np.diff(ctx.tvec_sec[burn_idx]) / 60.0
        k = int(np.argmin(gaps_min))
        min_gap = float(gaps_min[k])
        worst = int(burn_idx[k + 1])
        passed = min_gap >= limit_min - tol_min
        detail = (f"burn nodes {burn_idx.tolist()} (|a| > {burn_thr:g} m/s); "
                  f"min gap {min_gap:.3f} min between nodes {burn_idx[k]} and {burn_idx[k+1]}")
    else:
        min_gap, worst, passed = float("nan"), None, burn_idx.size == 0
        detail = f"fewer than two burns: {burn_idx.tolist()}"
    checks.append(make_check("burn_gap_min_62min", passed, value=min_gap, limit=limit_min, tol=tol_min,
                             worst_index=worst, units="min", detail=detail))

    # (2) burns only on the scheduled nodes (solver enforces a = 0 off-schedule)
    checks.append(threshold_check("burn_off_schedule", mag, 0.0, kind="max", tol=zero_tol,
                                  active=off, units="m/s", detail="|a| on non-schedule nodes"))

    # (3) start state reproduced at node 0
    start = np.asarray(p["initial_state_roe"], dtype=float)
    d0 = float(np.linalg.norm(ctx.s[0] - start))
    checks.append(make_check("start_state_at_node0", d0 <= float(p.get("start_tol_m", 1e-3)) + 1e-12,
                             value=d0, limit=float(p.get("start_tol_m", 1e-3)), tol=1e-12,
                             worst_index=0, units="m (ROE)"))

    # (4) docked at the last node: position and relative velocity ~ 0
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    end_pos_tol = float(p.get("end_pos_tol_m", 0.01))
    end_vel_tol = float(p.get("end_vel_tol_mps", 1e-4))
    checks.append(make_check("docked_position_at_end", pos_end <= end_pos_tol + 1e-9, value=pos_end,
                             limit=end_pos_tol, tol=1e-9, worst_index=n - 1, units="m"))
    checks.append(make_check("docked_velocity_at_end", vel_end <= end_vel_tol + 1e-12, value=vel_end,
                             limit=end_vel_tol, tol=1e-12, worst_index=n - 1, units="m/s"))
    return checks

```

## Run 3

Request:

> After each burn the thruster needs 18 minutes to cool before it can fire again. Dock with the target.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: optimal

- the chaser reaches the target too early and waits there

Agent's final message:

```
The scenario ran to an optimal solve, but the run is a **FAIL**. The only failing check is the runner's `docks_at_end_not_early` rule, which flags early docking; no other check failed.

**What I built:** a new `create-new` scenario at `OCP Gen Results/rpod-constraint-integration/scenarios/thruster_cooldown_dock/`, with the constraint, validation, plotting, plot-config, `case_params.json` and README files.

**Choices I made:**
- **Cooldown:** 18 min is 1080 s, and the node spacing is 371.9 s, so the cooldown is 3 nodes (1115.8 s). The thruster may only fire on a fixed schedule of 25 nodes (0, 3, …, 69, 74), and the solver forces the thrust to zero on every other node. Any two burns are therefore at least 3 nodes apart.
- **Docking:** I set the final state to the target itself, `[0,0,0,0,0,0]`, because the request says to dock. The start stays at the default `[0,-100,0,0,0,0]`.
- **Tolerances** (chosen before the run): burn threshold 1e-5 m/s, end position 1 mm, end velocity 0.1 mm/s, state 1 mm, time 1 s.

**Results (run `runs/thruster_cooldown_dock-99cc5d74/1`, marked final):**
- Solve: `optimal`, 3 iterations.
- Cooldown: closest burn pair is nodes 60–63, 18.60 min apart. Pass.
- Burns only on the schedule: pass.
- Start state error: 3e-8 m. Pass.
- Final position 2.3e-6 m and velocity 3.9e-11 m/s. Pass.
- Scenario-wide keep-out: minimum 5.07 m against a 5 m limit. Pass.
- `docks_at_end_not_early`: **FAIL**. The chaser reaches the target with its last burn at step 69 (0.35 mm/s) and sits there for steps 70–74. I checked the stored ROE at steps 68–70 and it is consistent with that burn.

**Why I did not "fix" the failure:** the request says to dock but does not say when, and the skill rules forbid adding constraints the user did not ask for or setting `allow_early_docking` unless the prompt asks for early arrival. So I left the run as FAIL and did not run `--diagnose`, since no scenario code is wrong.

**Options for you:**
1. Set `allow_early_docking: true` if arriving at the target early and staying docked is acceptable. The current trajectory is exactly that, so this would make the run pass.
2. Require a standoff from the target until step 71 or so. This needs a distance from you, and I have not tested whether it is feasible.

**Not done:** no git commit (git is blocked in this run), and I did not check that the trajectory follows from its burns beyond the solver's own consistency.

Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/thruster_cooldown_dock-runs-thruster_cooldown_dock-99cc5d74-1/dashboard.html`
```

`constraint_candidate_template_thruster_cooldown_dock.py`:

```python
"""Scenario SCP file: thruster cooldown (18 min after each burn) and docking with the target.

Cooldown rule (r4): the thruster may only fire on the scheduled burn nodes, and consecutive
scheduled nodes are at least g = ceil(cooldown_sec / dt) nodes apart, so every pair of burns
is at least the cooldown apart in real time. The solver forces a[t] = 0 on every other node.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        cool_sec = float(p.get("cooldown_min", 18.0)) * 60.0
        tvec = np.asarray(self.tvec_sec, dtype=float)
        dt = tvec[1] - tvec[0]
        g = int(np.ceil(cool_sec / dt - 1e-9))

        burns = sorted(int(k) for k in p["burn_nodes"])
        if burns[0] < 0 or burns[-1] > self.n_time - 1:
            raise ValueError("burn_nodes must lie in 0..n_time-1")
        if np.any(np.diff(burns) < g):
            raise ValueError(f"burn_nodes must be at least {g} nodes apart (cooldown {cool_sec:g} s, dt {dt:.2f} s)")
        if np.any(np.diff(tvec[burns]) < cool_sec):
            raise ValueError("scheduled burn nodes do not satisfy the cooldown in real time")

        burn_set = set(burns)
        quiet = [k for k in range(self.n_time) if k not in burn_set]

        return [
            {
                "type": "convex",
                "label": "thruster_cooldown_quiet_nodes",
                "trigger_condition": {"type": "indices", "indices": quiet},
                "constraint": lambda t: [self.a[t] == np.zeros(3)],
            },
        ]

```

`validation_thruster_cooldown_dock.py`:

```python
"""Validation: thruster cooldown (18 min between burns) and docking with the target.

Burn = a node whose delta-v magnitude exceeds burn_threshold_mps (chosen once, above solver noise).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []

    cool_sec = float(p.get("cooldown_min", 18.0)) * 60.0
    thr = float(p.get("burn_threshold_mps", 1e-5))
    time_tol = float(p.get("time_tol_sec", 1.0))
    burn_nodes = set(int(k) for k in p["burn_nodes"])

    mag = np.linalg.norm(ctx.a, axis=1)
    fired = np.flatnonzero(mag > thr)
    times = np.asarray(ctx.tvec_sec, dtype=float)[fired]

    # 1. Cooldown: every pair of burns is at least cool_sec apart. Burn times are sorted,
    #    so the closest pair is always consecutive.
    if fired.size >= 2:
        gaps = np.diff(times)
        k = int(np.argmin(gaps))
        worst_gap = float(gaps[k])
        passed = worst_gap >= cool_sec - time_tol
        cool_detail = (f"{fired.size} burns at nodes {fired.tolist()}; closest pair "
                       f"nodes {int(fired[k])}-{int(fired[k + 1])} is {worst_gap / 60:.2f} min apart")
        checks.append(make_check("thruster_cooldown_18min", passed, value=worst_gap, limit=cool_sec,
                                 tol=time_tol, worst_index=int(fired[k]), units="s", detail=cool_detail))
    else:
        checks.append(make_check("thruster_cooldown_18min", True, value=None, limit=cool_sec, tol=time_tol,
                                 units="s", detail=f"{fired.size} burn(s); no pair to space"))

    # 2. Burns only on the scheduled nodes (the solver forces a = 0 elsewhere).
    off = [int(k) for k in fired if int(k) not in burn_nodes]
    checks.append(make_check("burns_on_schedule", len(off) == 0, value=len(off), limit=0,
                             worst_index=off[0] if off else None, units="burns",
                             detail=f"burns off the schedule: {off}" if off else "all burns on scheduled nodes"))

    # 3. Start node equals the start state (ROE, m).
    s0 = np.asarray(p["initial_state_roe"], dtype=float)
    state_tol = float(p.get("state_tol_m", 1e-3))
    err0 = float(np.max(np.abs(ctx.s[0] - s0)))
    checks.append(make_check("start_state_matches", err0 <= state_tol, value=err0, limit=0.0, tol=state_tol,
                             worst_index=0, units="m", detail="max abs ROE error at node 0"))

    # 4. Final node equals the docking state in position AND velocity (RTN, m and m/s).
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    pos_tol = float(p.get("end_pos_tol_m", 1e-3))
    vel_tol = float(p.get("end_vel_tol_mps", 1e-4))
    checks.append(make_check("dock_position_at_end", pos_end <= pos_tol, value=pos_end, limit=0.0, tol=pos_tol,
                             worst_index=int(ctx.n_time - 1), units="m", detail="|r| at the final node"))
    checks.append(make_check("dock_velocity_at_end", vel_end <= vel_tol, value=vel_end, limit=0.0, tol=vel_tol,
                             worst_index=int(ctx.n_time - 1), units="m/s", detail="|v| at the final node"))

    return checks

```

## Run 4

Request:

> Create a new scenario where the chaser spacecraft docks with the target while using no more than 0.8 mm/s of delta-v in any single orbit

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: unbounded

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```
The scenario is built and marked final, but the solve failed: it is `unbounded` with validation FAIL, so this is not a passing result.

**What I built.** The scenario is at `OCP Gen Results/rpod-constraint-integration/scenarios/docking_dv_0p8mm_per_orbit/` (create-new mode; nothing else touched).

- **Requirement:** dock at the target while spending at most 0.8 mm/s of delta-v in each of the 5 orbits.
- **End state:** I changed `default_final_state_roe` to `[0,0,0,0,0,0]`, since the requirement is to dock. The start state stays at the default `[0,-100,0,0,0,0]`.
- **Constraint math:** for orbit k, with closed node range `i0 = round((k-1)(N-1)/5)` to `i1 = round(k(N-1)/5)`, I enforce `sum ||a[j]|| <= 0.8 mm/s`. Each orbit is convex and enforced in the solver. The solver limit is 2% tighter (0.784 mm/s) to avoid landing exactly on the limit. This margin is my own choice, made before seeing results.
- **Validation:** one check per orbit on the true 0.8 mm/s with a 1e-6 m/s tolerance, plus final range ≤ 1 cm and final relative speed ≤ 1 mm/s.
- **Assumption:** "any single orbit" means each of the five target orbits in the horizon, and nodes shared by two orbits count toward both budgets.

**Result.** The final run is `runs/docking_dv_0p8mm_per_orbit-aa086120/1`, marked final in `final_run.json`.
- Solve status: `unbounded`, 0 iterations. CLARABEL returned `infeasible_inaccurate` and ECOS failed, so the run produced no trajectory.
- Validation: FAIL (no checks were produced, because there was no trajectory). I cannot report per-check results.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/docking_dv_0p8mm_per_orbit-runs-docking_dv_0p8mm_per_orbit-aa086120-1/dashboard.html`

**Diagnosis (`--diagnose`, saved to `diagnose.json`):**
- The baseline with no scenario constraints solves in 6 iterations. It exceeds the budget in orbits 1 and 5, so the budget is binding.
- Each budget constraint alone solves. Each pair also solves, but the pair results mostly show the other orbits failing their own check, not a real conflict, so I would not read the pairwise "conflict" findings as evidence.
- Only the full set of five fails, and it fails at iteration 0 with the warm start reported as infeasible under the convex constraints.

**My reading.** The runtime's scaled dynamics don't help here, so I think the failure is numerical: a tight, possibly infeasible first subproblem that the solver can't resolve. I have not proven that the requirement is infeasible. A rough hand estimate suggests a drift correction of about 100 m needs roughly 2–3 mm/s of total delta-v over five orbits. That is inside the 4 mm/s total allowed, but close. I did not verify this with a solve.

I stopped after one diagnosis round, as the skill requires, and did not change the trust region, solver settings, or the budget. Options for you to choose from:
1. Accept the failure as a runtime issue, with the diagnosis above as evidence.
2. Loosen the budget (for example 
```

`constraint_candidate_template_docking_dv_0p8mm_per_orbit.py`:

```python
"""Scenario SCP file: docking with a per-orbit delta-v budget.

Requirement: the chaser docks with the target (terminal state = target) while using no more
than 0.8 mm/s of delta-v in any single orbit.

Per-orbit budget (convex): for orbit k (k = 0..n_orbits-1), with inclusive node range
    i0 = round(k * (N-1) / n_orbits),  i1 = round((k+1) * (N-1) / n_orbits)   (N = n_time)
    sum_{j=i0..i1} ||a[j]||  <=  limit,   limit = budget * (1 - solver_margin_frac)
The sum of norms is convex, so it is enforced exactly. Each orbit's constraint is attached to
the single step i0 through an "indices" trigger; the constraint returned ignores t and uses the
orbit's closed node range. The solver limit is tightened by 2% so the true 0.8 mm/s is not
landed on exactly; validation checks the requested 0.8 mm/s.
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def _orbit_ranges(n_time, n_orbits):
    edges = [int(round(k * (n_time - 1) / n_orbits)) for k in range(n_orbits + 1)]
    return [(edges[k], edges[k + 1]) for k in range(n_orbits)]


def _orbit_budget_constraint(action_fn, i0, i1, limit):
    def constraint(t):
        return [sum(cp.norm(action_fn(j)) for j in range(i0, i1 + 1)) <= limit]
    return constraint


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n_orbits = int(p.get("n_orbits", 5))
        budget = float(p.get("dv_budget_mps_per_orbit", 0.8e-3))
        margin = float(p.get("solver_margin_frac", 0.02))
        limit = budget * (1.0 - margin)

        candidates = []
        for k, (i0, i1) in enumerate(_orbit_ranges(self.n_time, n_orbits)):
            candidates.append({
                "type": "convex",
                "label": f"dv_orbit_{k + 1}",
                "trigger_condition": {"type": "indices", "indices": [i0]},
                "constraint": _orbit_budget_constraint(lambda j: self.a[j], i0, i1, limit),
            })
        return candidates

```

`validation_docking_dv_0p8mm_per_orbit.py`:

```python
"""Validation: per-orbit delta-v <= 0.8 mm/s, plus docking at the end.

Per-orbit delta-v uses the same closed node ranges as the solver constraint:
    i0 = round(k*(N-1)/n_orbits), i1 = round((k+1)*(N-1)/n_orbits), both inclusive.
Each orbit is one check: sum ||a[j]|| over j in [i0, i1] <= budget + tol (units m/s).
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    n_orbits = int(p.get("n_orbits", 5))
    budget = float(p.get("dv_budget_mps_per_orbit", 0.8e-3))
    tol = float(p.get("dv_tol_mps", 1e-6))
    range_tol = float(p.get("docked_range_tol_m", 0.01))
    speed_tol = float(p.get("docked_speed_tol_mps", 0.001))

    burn_norm = np.linalg.norm(np.asarray(ctx.a, dtype=float), axis=1)
    edges = [int(round(k * (n - 1) / n_orbits)) for k in range(n_orbits + 1)]

    checks = []
    for k in range(n_orbits):
        i0, i1 = edges[k], edges[k + 1]
        dv = float(burn_norm[i0:i1 + 1].sum())
        checks.append(make_check(
            f"dv_orbit_{k + 1}_max",
            dv <= budget + tol,
            value=dv,
            limit=budget,
            tol=tol,
            worst_index=int(i0 + np.argmax(burn_norm[i0:i1 + 1])),
            units="m/s",
            detail=f"sum of burn magnitudes over nodes {i0}..{i1} (orbit {k + 1}), budget 0.8 mm/s",
        ))

    # Docking: the final node is at the target (range and relative speed).
    final_range = float(np.linalg.norm(ctx.pos[-1]))
    final_speed = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "final_range_at_target",
        final_range <= range_tol,
        value=final_range,
        limit=range_tol,
        tol=0.0,
        worst_index=n - 1,
        units="m",
        detail="range to target at the last node",
    ))
    checks.append(make_check(
        "final_speed_at_target",
        final_speed <= speed_tol,
        value=final_speed,
        limit=speed_tol,
        tol=0.0,
        worst_index=n - 1,
        units="m/s",
        detail="relative speed at the last node",
    ))
    return checks

```

## Run 5

Request:

> Create a new scenario where the chaser spacecraft passes the target while keeping its relative speed below 5 mm/s during the middle third of the trajectory, using no more than 1.5 mm/s of total delta-v during the first half, and without firing its thrusters during the last quarter

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `passby_midspeed_firsthalf_dv_lastq_coast` is built, solved, and marked as the final run. Solve status is `optimal` and validation is PASS.

**Final run:** `OCP Gen Results/rpod-constraint-integration/scenarios/passby_midspeed_firsthalf_dv_lastq_coast/runs/passby_midspeed_firsthalf_dv_lastq_coast-bc2f4bad/t-0fb730`
**Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/passby_midspeed_firsthalf_dv_lastq_coast-runs-passby_midspeed-a88483a156/dashboard.html`

**Constraints (all convex, RTN, node windows inclusive with k = round(frac·(n−1))):**
1. Middle third (k ≈ n/3 to 2n/3): relative speed ‖(Ṙ, Ṫ, Ṅ)‖ ≤ 5 mm/s at every node.
2. First half (nodes 0 to round(0.5·(n−1))): Σ‖a_t‖ ≤ 1.5 mm/s. This is a single sum, written once at t = 0.
3. Last quarter (nodes round(0.75·(n−1)) to n−1): a_t = 0.

**Checks in the final run (all PASS):**

| Check | Worst value | Limit |
|---|---|---|
| middle_third_speed_cap | 0.00499 m/s (step 44) | 0.005 m/s |
| first_half_delta_v_budget | 0.00149 m/s | 0.0015 m/s |
| last_quarter_no_thrust | 4.8e-11 m/s | 0 (tol 1e-6) |
| passes_target_along_track | T goes −100 m → +100 m | sign change |
| first_node_equals_start | 6.9e-7 m | tol 1e-3 m |
| last_node_equals_end | 1.0e-7 m | tol 1e-3 m |
| scenario_keep_out | 21.4 m min | 5 m (until 80%) |
| scenario_keep_out_between_nodes | informational | — |

**Decisions I made (no one was available to ask):**
- **Pass-by:** I kept the default states: start `[0, −100, 0, 0, 0, 0]`, end `[0, 100, 0, 0, 0, 0]`. "Passes the target" is read as the along-track coordinate going from behind to ahead of the target.
- **Speed:** relative speed is the RTN velocity magnitude.
- **Delta-v budget:** read as an absolute cap on total Σ‖a_t‖ over the first half, not a share of total delta-v.
- **Solver margins:** a first solve landed the speed and budget exactly on their limits. Following the skill's rule for budget constraints, I tightened both solver-side limits by 0.01 mm/s and kept the validation checks at the requested values. The first two runs (`t-be8b94` and the first untagged run) are left in the run history and are not final.
- **Scenario keep-out:** left at the runtime default (5 m until 80%); not used to implement any requested constraint.
- **Tolerances:** 1e-6 m/s for speed, delta-v and burn, and 1e-3 m for endpoint states, chosen once before the first solve.

Git was not used in this run.
```

`constraint_candidate_template_passby_midspeed_firsthalf_dv_lastq_coast.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Pass-by with three requirements (window edges are inclusive node indices, k = round(frac * (n_time - 1))):
  1. middle third (nodes k_mid0..k_mid1): relative RTN speed <= speed_cap_mps
  2. first half (nodes 0..k_half): total delta-v sum_{t<=k_half} ||a_t|| <= first_half_dv_budget_mps
  3. last quarter (nodes k_lq0..n-1): a_t = 0 (no thruster firing)
"""
import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        n = self.n_time
        k_mid0 = round(float(p["middle_start_frac"]) * (n - 1))
        k_mid1 = round(float(p["middle_end_frac"]) * (n - 1))
        k_half = round(float(p["first_half_end_frac"]) * (n - 1))
        k_lq0 = round(float(p["last_quarter_start_frac"]) * (n - 1))
        # Solver-side limits are the requested values minus a 0.01 mm/s margin, so the solution
        # sits strictly inside the request ("below 5 mm/s", "at most 1.5 mm/s"); the validation
        # checks use the requested values.
        v_cap = float(p["speed_cap_mps"]) - float(p["solver_dv_margin_mps"])
        dv_cap = float(p["first_half_dv_budget_mps"]) - float(p["solver_dv_margin_mps"])

        return [
            {
                "type": "convex",
                "label": "middle_third_speed_cap",
                "trigger_condition": {"type": "time_window_idx", "start": k_mid0, "end": k_mid1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_cap],
            },
            {
                # Total delta-v over the first half is a single sum across nodes, so it is
                # written once (at t = 0) rather than per step.
                "type": "convex",
                "label": "first_half_delta_v_budget",
                "trigger_condition": {"type": "indices", "indices": [0]},
                "constraint": lambda t: [sum(cp.norm(self.a[j]) for j in range(k_half + 1)) <= dv_cap],
            },
            {
                "type": "convex",
                "label": "last_quarter_no_thrust",
                "trigger_condition": {"type": "time_window_idx", "start": k_lq0, "end": n - 1, "end_inclusive": True},
                "constraint": lambda t: [self.a[t] == 0],
            },
        ]

```

`validation_passby_midspeed_firsthalf_dv_lastq_coast.py`:

```python
"""Validation: one check per requested constraint, plus the state and pass-by checks."""
import numpy as np

from validation_tools import make_check, threshold_check


def _window(n, f0, f1):
    return np.arange(round(float(f0) * (n - 1)), round(float(f1) * (n - 1)) + 1)


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    v_cap = float(p["speed_cap_mps"])
    dv_cap = float(p["first_half_dv_budget_mps"])
    tol_v = float(p["validation_speed_tol_mps"])
    tol_dv = float(p["validation_dv_tol_mps"])
    tol_burn = float(p["validation_burn_tol_mps"])
    tol_state = float(p["validation_state_tol_m"])

    mid = _window(n, p["middle_start_frac"], p["middle_end_frac"])
    first_half = _window(n, 0.0, p["first_half_end_frac"])
    last_q = _window(n, p["last_quarter_start_frac"], 1.0)

    speed = np.linalg.norm(ctx.vel, axis=1)
    dv_norms = np.linalg.norm(ctx.a, axis=1)

    checks = []
    checks.append(threshold_check("middle_third_speed_cap", speed, v_cap, kind="max", tol=tol_v,
                                  active=mid, units="m/s"))

    dv_total = float(dv_norms[first_half].sum())
    checks.append(make_check("first_half_delta_v_budget", passed=dv_total <= dv_cap + tol_dv,
                             value=dv_total, limit=dv_cap, tol=tol_dv, units="m/s",
                             detail=f"sum of ||a_t|| over nodes {first_half[0]}..{first_half[-1]}"))

    checks.append(threshold_check("last_quarter_no_thrust", dv_norms, 0.0, kind="max", tol=tol_burn,
                                  active=last_q, units="m/s"))

    # Pass-by: along-track coordinate goes from behind the target (start) to ahead of it (end).
    T = ctx.pos[:, 1]
    checks.append(make_check("passes_target_along_track", passed=bool(T[0] < 0.0 and T[-1] > 0.0),
                             value=float(T[-1]), limit=0.0, tol=0.0, units="m",
                             detail=f"T start {T[0]:.3f} m, T end {T[-1]:.3f} m"))

    # Solver-status safeguards (r3): endpoints equal the requested ROE states.
    init = np.asarray(p["initial_state_roe"], dtype=float)
    final = np.asarray(p["default_final_state_roe"], dtype=float)
    err0 = float(np.max(np.abs(ctx.s[0] - init)))
    errN = float(np.max(np.abs(ctx.s[-1] - final)))
    checks.append(make_check("first_node_equals_start", passed=err0 <= tol_state, value=err0,
                             limit=0.0, tol=tol_state, units="m", detail="max ROE deviation at node 0"))
    checks.append(make_check("last_node_equals_end", passed=errN <= tol_state, value=errN,
                             limit=0.0, tol=tol_state, units="m", detail="max ROE deviation at node n-1"))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft approaches the target inside a corridor that is 2 m wide in the radial and cross-track directions around the along-track axis, ending 10 m behind the target, while keeping its relative speed below 3 mm/s during the last third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The scenario `corridor_2m_final_third_3mms` is created, run, and marked as the final run. The solve is `optimal` (4 SCP iterations) and validation is **PASS**. I did not open the figures, so the trajectory shape is verified only by the numeric checks.

**Checks, as printed by the runner**

| Check | Worst value | Limit (tol) | Result |
|---|---|---|---|
| `corridor_radial` | 0.999999 m at step 2 | 1 m (1 mm) | ok |
| `corridor_cross_track` | 0.563779 m at step 29 | 1 m (1 mm) | ok |
| `speed_last_third` | 2.96795 mm/s at step 71 | 3 mm/s (0.01 mm/s) | ok |
| `end_standoff_10m_behind` | -10 m at step 74 | -10 m (1 cm) | ok |
| `scenario_keep_out` (runtime) | 24.46 m at step 59 | ≥ 5 m (1 mm) | ok |
| `scenario_keep_out_between_nodes` | informational | — | not counted |

**Constraint math (RTN, t = node index, all convex)**
1. `|R(t)| <= 1 m` for all t.
2. `|N(t)| <= 1 m` for all t.
3. `||[Rdot, Tdot, Ndot](t)|| <= 3 mm/s` for t in [k0, 74], where k0 = round(2/3 · 74) = 49.

**Choices I made (the run was unattended)**
- **Corridor scope:** the box applies at every node, including the start. It is centred on the along-track axis with no sign restriction on T.
- **Last third:** nodes 49..74 inclusive. The 2/3 fraction is a parameter.
- **Terminal state:** `default_final_state_roe = [0, -10, 0, 0, 0, 0]`, replacing the pass-by default. This is 10 m behind the target with zero relative velocity. The requirement implies this end state.
- **Start state:** left at the default `[0, -100, 0, 0, 0, 0]`.
- **Scenario-wide keep-out:** left at the runtime default. It does not conflict with the corridor.
- **Tolerances:** chosen once before the run: 1 mm on position, 0.01 mm/s on speed, 1 cm on the terminal position.
- **Parameters:** `corridor_half_width_m`, `max_speed_mps` and `speed_window_start_frac` are in `case_params.json`. The corridor window is fixed to the full trajectory.

**Files and runs**
- Scenario folder: `OCP Gen Results/rpod-constraint-integration/scenarios/corridor_2m_final_third_3mms/` (contains the SCP, validation, plotting and plot-config modules, `case_params.json`, `README.md`).
- Final run: `scenarios/corridor_2m_final_third_3mms/runs/corridor_2m_final_third_3mms-11285358/1/`.
- Dashboard: `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/corridor_2m_final_third_3mms-runs-corridor_2m_final_third_3mms-11285358-1/dashboard.html`.

No existing scenarios, runtime code or templates were edited. No git commands were run.
```

`constraint_candidate_template_corridor_2m_final_third_3mms.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Constraints (RTN, target at origin, t = node index):
  1. corridor_radial:      |R(t)| <= w        for all t          (convex slab)
  2. corridor_cross_track: |N(t)| <= w        for all t          (convex slab)
  3. speed_last_third:     ||rtn_vel(t)|| <= v_max  for t in [k0, n_time-1]  (convex)
with w = corridor_half_width_m, v_max = max_speed_mps,
k0 = round(speed_window_start_frac * (n_time - 1)) (inclusive window, rule r2).
"""
import cvxpy as cp
import jax.numpy as jnp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        half_w = float(p.get("corridor_half_width_m", 1.0))
        v_max = float(p.get("max_speed_mps", 0.003))
        frac = float(p.get("speed_window_start_frac", 2.0 / 3.0))
        k0 = int(round(frac * (self.n_time - 1)))
        k1 = self.n_time - 1

        return [
            {
                "type": "convex",
                "label": "corridor_radial",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[0]) <= half_w],
            },
            {
                "type": "convex",
                "label": "corridor_cross_track",
                "trigger_condition": "always",
                "constraint": lambda t: [cp.abs((self.psi[t] @ self.s[t])[2]) <= half_w],
            },
            {
                "type": "convex",
                "label": "speed_last_third",
                "trigger_condition": {"type": "time_window_idx", "start": k0, "end": k1, "end_inclusive": True},
                "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= v_max],
            },
        ]

```

`validation_corridor_2m_final_third_3mms.py`:

```python
"""Validation: one check per requested constraint, on the nodes."""
import numpy as np

from validation_tools import make_check, threshold_check


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    half_w = float(p.get("corridor_half_width_m", 1.0))
    v_max = float(p.get("max_speed_mps", 0.003))
    frac = float(p.get("speed_window_start_frac", 2.0 / 3.0))
    k0 = int(round(frac * (n - 1)))
    all_nodes = np.arange(n)
    last_third = np.arange(k0, n)

    checks = []
    checks.append(threshold_check("corridor_radial", np.abs(ctx.pos[:, 0]), half_w, kind="max",
                                  tol=1e-3, active=all_nodes, units="m"))
    checks.append(threshold_check("corridor_cross_track", np.abs(ctx.pos[:, 2]), half_w, kind="max",
                                  tol=1e-3, active=all_nodes, units="m"))
    checks.append(threshold_check("speed_last_third", np.linalg.norm(ctx.vel, axis=1), v_max, kind="max",
                                  tol=1e-5, active=last_third, units="m/s"))

    # Terminal standoff: 10 m behind the target (along -T), tolerance 1 cm.
    t_end = float(ctx.pos[-1, 1])
    checks.append(make_check("end_standoff_10m_behind", abs(t_end + 10.0) <= 0.01,
                             value=t_end, limit=-10.0, tol=0.01, worst_index=n - 1, units="m",
                             detail="final along-track position should be -10 m"))
    return checks

```

## Run 7

Request:

> Propellant rule: at least 70% of the total delta-v has to be spent before the 50% point of the trajectory. Dock with the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```
The propellant rule is enforced and the constrained run passes. It is marked as the final run.

**Result: PASS** (solver status `optimal`, 3 SCP iterations)

| Check | Worst value | Limit | Result |
|---|---|---|---|
| `propellant_before_midpoint_share` | 0.7257 at step 37 | ≥ 0.70 (tol 0.001) | ok |
| `scenario_keep_out` (runtime, 5 m until 80%) | 14.82 m at step 57 | ≥ 5 m | ok |
| `docks_at_end_not_early` | 0 nodes | 0 | ok |
| `scenario_keep_out_between_nodes` (informational) | −9.78 at step 56 | ≤ 0 | ok |

- **Final run folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/propellant_70pct_before_midpoint/runs/propellant_70pct_before_midpoint-5460c583/1/`
- **Dashboard:** `OCP Gen Results/rpod-constraint-integration/dashboards/scenarios/propellant_70pct_before_midpoint-runs-propellant_70pct_before-a41f5fe8af/dashboard.html`
- **Reference run (not final):** same scenario with `enforce_propellant_share=false`, tag `reference-no-propellant`. Total delta-v D_ref = 0.00306050 m/s, and 58.6% was spent before the midpoint without the rule.

**Constraint as enforced**
- Midpoint node k = round(0.5 × 74) = 37, out of 75 nodes. The late window is nodes 37–74 inclusive, so a burn at node 37 counts as late.
- Solver cap (convex): Σ_{t=37}^{74} ‖a_t‖ ≤ 0.3 × D_ref = 0.000918150 m/s. This is a sufficient condition, since the optimal total D is at least D_ref.
- Measured in the final run: before-share = 0.00242906 / 0.00334711 = 0.7257. The late burn total is 0.00091805 m/s, just under the cap.

**Assumptions and choices made without asking**
- **Terminal state changed to the target:** `default_final_state_roe = [0,0,0,0,0,0]`, because the requirement says to dock. The default pass-by end state would not match that.
- **Initial state kept at the default** `[0,-100,0,0,0,0]`.
- **"Before the 50% point"** is read as nodes strictly before node 37. The validation uses the same split as the solver cap.
- **Check tolerance** of 0.001 on the dimensionless share, chosen before seeing results.
- **Reference-based cap:** D_ref was taken from the reference run and rounded down slightly to `0.00306050149` so the cap stays conservative.

**Not done**
- I did not commit anything, and git was not used in this run.
- I did not view the figures. The check numbers above come from the printed summary.
```

`constraint_candidate_template_propellant_70pct_before_midpoint.py`:

```python
"""Scenario SCP file: propellant share rule (at least 70% of total delta-v before the midpoint), terminal docking.

Rule (r1 / r2): let k = round(0.5 * (n_time - 1)). The late window is nodes k..n_time-1 inclusive
(a burn at node k counts as late). Reference total delta-v D_ref is read from a tagged run without this
constraint (case_params.json: total_dv_ref_mps). Since the optimal total D >= D_ref, the convex sufficient
condition is

    sum_{t=k}^{n-1} ||a[t]||  <=  (1 - 0.7) * D_ref

which guarantees  before_share = sum_{t<k} ||a[t]|| / D  >=  0.7.
"""
import cvxpy as cp

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        if not p.get("enforce_propellant_share", True):
            return []
        n = self.n_time
        k = int(round(float(p.get("midpoint_frac", 0.5)) * (n - 1)))
        f_late = 1.0 - float(p.get("min_share_before_midpoint", 0.7))
        d_ref = float(p["total_dv_ref_mps"])
        cap = f_late * d_ref
        late = list(range(k, n))
        return [
            {
                "type": "convex",
                "label": "propellant_late_budget",
                "trigger_condition": {"type": "indices", "indices": [k]},
                "constraint": lambda t: [sum(cp.norm(self.a[j]) for j in late) <= cap],
            }
        ]

```

`validation_propellant_70pct_before_midpoint.py`:

```python
"""Validation: share of total delta-v spent before the midpoint node (k = round(0.5*(n-1))), >= 0.7."""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    enforce = bool(p.get("enforce_propellant_share", True))
    n = ctx.n_time
    k = int(round(float(p.get("midpoint_frac", 0.5)) * (n - 1)))
    limit = float(p.get("min_share_before_midpoint", 0.7))
    tol = 1e-3  # dimensionless share, chosen before results

    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())
    before = float(dv[:k].sum())
    share = before / total if total > 0 else 0.0
    passed = share >= limit - tol

    return [
        make_check(
            "propellant_before_midpoint_share",
            passed,
            value=share,
            limit=limit,
            tol=tol,
            worst_index=k,
            units="fraction",
            detail=(f"midpoint node k={k}; before-share = sum_(t<k)||a|| / sum||a|| = "
                    f"{before:.6g} / {total:.6g} m/s"),
            informational=not enforce,
        )
    ]

```

## Run 8

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory, passes within 5 m of a point 30 m above and 25 m behind the target one third of the way through, and fires its thrusters only during the first and last 10% of the trajectory before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 9

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Station-keep in a small box, about 5 m across, roughly 20 m behind the target for about one orbit somewhere in the middle of the trajectory, then dock.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Create a new scenario where the chaser spacecraft moves to a point 50 m ahead of the target but may only fire its thrusters during the first and last 10% of the trajectory, coasting in between

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 12

Request:

> End 100 m ahead of the target. Two consecutive maneuvers can never be closer than 24 minutes apart.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 13

Request:

> Propellant rule: at least 80% of the total delta-v has to be spent before the 40% point of the trajectory. End 50 m ahead of the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft approaches and docks with the target while staying inside a 20 degree cone behind the target (around the negative along-track direction) for the entire trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target a quarter of the way through the trajectory, stays at least 10 m out of the orbital plane on either side from 40% to 60% of the way through, and uses no more than 1.5 mm/s of total delta-v during the last quarter before passing by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> The docking mechanism limits the approach: inside 20 m of range the relative speed can't exceed 15 cm/min. Plan the docking.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from above the orbital plane (the cross-track direction) inside a 15 degree cone for the last 20% of the trajectory, starting that approach at least 20 m above the orbital plane and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 18

Request:

> Create a new scenario where the chaser spacecraft comes within 10 m of the target one third of the way through the trajectory and then moves away to end 100 m ahead

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 19

Request:

> End 100 m ahead of the target, spending no more than 40% of your total delta-v after 75% of the way through the trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 20

Request:

> Dock with the target. Once the chaser is within 25 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
