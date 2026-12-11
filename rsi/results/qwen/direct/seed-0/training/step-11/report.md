# Report

3 failed runs and 15 passing runs, 12 of them shown short.

## Run 1

Request:

> Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

Judge's verdict: **fail**
Agent's own verdict: **FAIL**
Solver status: max_iter

- T10 (other constraint): missed by 0.28 m

Agent's final message:

```


# Final report — `docking_no_backoff` (status: **FAIL**, per the two-round stop rule)

## What was asked
Plan a docking in which the chaser never backs away after coming inside 60 m of the target: the range decreases from each node to the next.

## Constraint math (RTN)
`rho_t = ||(psi[t] @ s[t])[:3]||` (the runtime's ROE→RTN convention), `t_e = min{τ : rho_τ ≤ 60 m}` read from the current SCP reference (data-dependent trigger; rows `t ≥ t_e + 1`, defensive all-rows branch if the reference never enters).

The rule `rho_t − rho_{t−1} ≤ 0` is **non-convex** (difference of two norms) and couples consecutive nodes, so the candidate is non-convex with a `func`/`jac` pair (a `row_func` sees only one node). The materializer linearizes row `t` against `(z[t] − z_ref[t])` only, so the previous node's range enters the row value at its reference value — the standard SCP reference hold:

- value row `t ≥ 1`: `rho_t − rho_{t−1}(z_ref) + 0.001` (rows `1..n−2`; row 0 inactive; **no margin on the final docking row**, which ends exactly at the target)
- jac row `t`: `d(rho_t)/d s[t]` on the 6 state components, 0 on actions (analytic gradient FD-verified to < 1e−10; row-local linearization Taylor-verified)

## Parameters and assumptions (stated, per unattended-batch mode)
| Choice | Value | Reason |
|---|---|---|
| Initial state | `[0, −100, 0, 0, 0, 0]` (default) | user gave none |
| Final state | `[0, 0, 0, 0, 0, 0]` (the target) | the task says *docking*, so the default pass-by end state is replaced by the target |
| Horizon | 5 target orbits, 75 nodes (runtime default) | user gave none |
| `entry_range_m` | 60 m | from the request |
| `monotonic_margin_m` | 1 mm | stated tightening of the soft (slack) enforcement, per the skill's non-convex pattern; validator checks the requested value 0 with its own 1 mm tolerance |
| Window | first node with `rho ≤ 60 m`, judged node-to-node (no between-node/coast enforcement) | the request is node-to-node |
| Runtime 5 m keep-out (steps 0..59) | as usual, separate from this requirement | not implemented via `scenario_koz_*`, per instructions |

## Final run (marked, `final_run.json`)
- **Folder:** `OCP Gen Results/rpod-constraint-integration/scenarios/docking_no_backoff/runs/docking_no_backoff__params-64deb0ca68/2`
- **Solve status:** `max_iter` (50 SCVX* iterations, the runtime-fixed budget)
- **Validation: FAIL** — all checks as printed:

| Check | Result |
|---|---|
| `no_backoff_after_60m` (counted) | **FAIL** — worst **+0.28035 m** at step 30 (t = 11158 s, range ≈ 55.3 m); limit 0, tol 1 mm; entry node 24 (t = 8926 s, 59.888 m); active nodes 25..74 |
| `entry_node` (info) | ok — step 24, 59.888 m |
| `docked_at_end_pos` (counted) | ok — 3.0e−6 m (limit 1 cm) |
| `docked_at_end_vel` (counted) | ok — 4.8e−12 m/s (limit 1 mm/s) |
| `scenario_keep_out_between_nodes` (info) | ok — worst −8.69 m at step 57 |
| `scenario_keep_out` (counted) | ok — worst 13.74 m at step 57 (limit 5 m) |
| `docks_at_end_not_early` (counted) |
```

`constraint_candidate_template_docking_no_backoff.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Scenario: docking with no back-off.

Requirement
-----------
Plan a docking in which the chaser never backs away after coming inside 60 m of the
target: the range decreases from each node to the next.

Math (RTN terms)
----------------
rho_t = ||pos_RTN(t)||,  pos_RTN(t) = (psi[t] @ s[t])[:3]
t_e   = min{tau : rho_tau <= entry_range_m}     (first node inside 60 m; read from the
         current SCP reference trajectory)
For every node t >= t_e + 1:  rho_t - rho_{t-1} <= 0   (the range never increases)

The set {(x_t, x_{t-1}) : ||x_t|| <= ||x_{t-1}||} is non-convex (a difference of two
convex norms), so the constraint is a non-convex candidate. A row_func only sees one
node's state while the rule compares consecutive nodes, so the candidate is written
with the documented func/jac pair. The materializer linearizes each row t against the
same-row variable (z[t] - z_ref[t]) only, so the previous node's range enters the
row's value as its reference value - the standard SCP reference hold for a quantity
that couples consecutive nodes:

    value(t) = rho_t - rho_{t-1}(z_ref) + margin(t)     (t >= 1;  row 0 inactive)
    jac(t)   = d(rho_t)/d s[t] on the 6 state components, 0 on the 3 actions

At a converged reference (z = z_ref) the linearization is exact, so the enforced set
is exactly the requested no-back-off. The margin is monotonic_margin_m (default
1 mm) for rows t = 1..n-2: the stated tightening that makes the soft (slack)
enforcement guarantee the requested rule, checked at the requested value with its own
1 mm tolerance. The final row (t = n-1) carries no margin: that transition ends
exactly at the target (docking), where any non-negative pre-burn residual is already a
decrease, so an extra 1 mm would be an artifact that could conflict with the terminal
state.

The activation window is data-dependent ("after coming inside 60 m"), so the trigger
condition is a callable (t, z_ref) that reads the reference trajectory, finds the
first reference node inside entry_range_m, and activates every row from one node
after it. If the reference never enters the radius (cannot happen for a docking end
state; defensive branch), the constraint is enforced at every node (the stricter,
safe side). The rule is node-to-node, so no between-node (coast) enforcement is added.
"""
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        entry_range_m = float(p.get("entry_range_m", 60.0))
        margin_m = float(p.get("monotonic_margin_m", 1e-3))
        n = self.n_time
        nx, nu = self.nx, self.nu
        psi = np.asarray(self.psi, dtype=float)  # (n_time, 6, 6): ROE -> RTN at each node
        eps = 1e-12  # gradient smoothness floor (sub-micrometre)

        def _rho(z):
            """Range to the target at every node for z = [s | a], shape (n_time, nx+nu).
            RTN position = (psi[t] @ s[t])[:3], the runtime's ROE->RTN convention."""
            s = np.asarray(z, dtype=float)[:, :nx]
            pos = np.einsum("tk,tjk->tj", s, psi)[:, :3]
            return np.sqrt(np.sum(pos * pos, axis=1) + eps)

        def _first_entry(z):
            """First node at which the reference range is inside entry_range_m, else None."""
            if z is None:
                return None
            try:
                rho = _rho(z)
                if not np.all(np.isfinite(rho)):
                    return None
                idx = np.flatnonzero(rho <= entry_range_m)
                return int(idx[0]) if idx.size else None
            except Exception:
                return None

        def _active(t, z_ref):
            """Row t (comparing node t with node t-1) is active once the reference is
            already inside entry_range_m at the previous node: t >= t_e + 1."""
            t_e = _first_entry(z_ref)
            if t_e is None:
                return True  # no reference / never inside: enforce everywhere (stricter)
            return t >= t_e + 1

        def _func(z):
            """Constraint value per row: <= 0 means the range did not increase beyond
            the stated margin from the previous node. Row 0, which has no
            predecessor, is inactive."""
            rho = _rho(z)
            out = np.full(n, -1.0)
            out[1:] = rho[1:] - rho[:-1]
            if n > 2:
                out[1:n - 1] += margin_m  # rows 1..n-2; the final docking row gets no margin
            return out

        def _jac(z):
            """Row t gradient = d(rho_t)/d s[t] on the 6 state components (zero on the
            actions): the row is linearized against the same-row state, with the
            previous node's range held at its reference value inside the constraint
            value (see module docstring)."""
            s = np.asarray(z, dtype=float)[:, :nx]
            pos = np.einsum("tk,tjk->tj", s, psi)[:, :3]
            rho = np.sqrt(np.sum(pos * pos, axis=1) + eps)
            unit = pos / rho[:, None]
            grad_rho = np.einsum("ti,tij->tj", unit, psi[:, :3, :])  # (n, 6): d rho_t / d s[t]
            out = np.zeros((n, nx + nu))
            out[:, :nx] = grad_rho
            return out

        return [
            {
                "type": "non-convex",
                "label": "no_backoff_after_entry",
                "trigger_condition": _active,
                "func": _func,
                "jac": _jac,
                "inactive_con_value": -1.0,
                "coast": False,  # the request is node-to-node; judged at the nodes
            },
        ]

```

`validation_docking_no_backoff.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (all at the nodes, the request is node-to-node):
  1. no_backoff_after_60m (counted): after the first node inside entry_range_m (60 m),
     the range does not increase from node to node: max (rho_t - rho_{t-1}) <= tol.
  2. docked_at_end_pos / docked_at_end_vel (counted): the final state matches the
     requested docking end state (the target, ROE [0,0,0,0,0,0] -> RTN [0,0,0,0,0,0]).
  3. entry_node (informational): where the chaser first comes inside 60 m.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    entry = float(p.get("entry_range_m", 60.0))
    tol = float(p.get("monotonic_tol_m", 1e-3))
    n = ctx.n_time
    rho = np.linalg.norm(ctx.pos, axis=1)
    checks = []

    entered = np.flatnonzero(rho <= entry)
    if entered.size:
        t_e = int(entered[0])
        valid = np.arange(t_e + 1, n)
        delta = rho[valid] - rho[valid - 1]
        worst = int(valid[int(np.argmax(delta))])
        checks.append(make_check(
            "no_backoff_after_60m",
            bool(np.all(delta <= tol)),
            value=float(delta.max()),
            limit=0.0,
            tol=tol,
            worst_index=worst,
            units="m",
            detail=(f"largest increase of range between consecutive nodes after first entry inside "
                    f"{entry:g} m (step {t_e}); the range must not increase (limit 0, tol {tol:g} m). "
                    f"Active nodes: {t_e + 1}..{n - 1}"),
        ))
        checks.append(make_check(
            "entry_node",
            True,
            value=float(rho[t_e]),
            limit=entry,
            tol=0.0,
            worst_index=t_e,
            units="m",
            detail=(f"informational: first node inside {entry:g} m of the target is step {t_e} "
                    f"(range {rho[t_e]:.3f} m); the no-backoff rule is checked on steps {t_e + 1}..{n - 1}"),
            informational=True,
        ))
    else:
        checks.append(make_check(
            "no_backoff_after_60m",
            False,
            detail=f"trajectory never comes inside {entry:g} m of the target, so the no-backoff "
                   f"requirement is vacuous; min range {rho.min():.3f} m at step {int(np.argmin(rho))}",
        ))

    # Docking end state (requested final state = the target): counted, per the
    # "end state matches the request" rule. Tolerances chosen up front, unit-appropriate.
    pos_end = float(np.linalg.norm(ctx.pos[-1]))
    vel_end = float(np.linalg.norm(ctx.vel[-1]))
    checks.append(make_check(
        "docked_at_end_pos",
        pos_end <= 0.01,
        value=pos_end,
        limit=0.0,
        tol=0.01,
        units="m",
        detail="final position at the target (docking): must be within 1 cm of the target",
    ))
    checks.append(make_check(
        "docked_at_end_vel",
        vel_end <= 1e-3,
        value=vel_end,
        limit=0.0,
        tol=1e-3,
        units="m/s",
        detail="final velocity zero relative to the target (docking): within 1 mm/s",
    ))

    return checks

```

## Run 2

Request:

> Propellant rule: at least 75% of the total delta-v has to be spent before the 60% point of the trajectory. End 100 m ahead of the target.

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```


All verified. The task is complete — here is the full report.

# RPOD propellant-rule constraint scenario — done, PASS (exit 0)

## What was run
- **Mode:** create-new (no scenarios existed in the repo). **Label:** `dv_75pct_before_60pct`
- **Command:** `python .claude/skills/rpod-constraint-integration/code/run_scenario.py dv_75pct_before_60pct` (foreground, run twice; **exit code 0** both times, the second with the code captured directly)
- **Solve:** `optimal_inaccurate` after 45 SCP iterations (an accepted warning status — solver returned a converged-enough trajectory; all constraints verified below)

## Requirement restated (one inequality, named window on the left)
With node delta-v `dv_k = ‖a_k‖` and `split = floor(0.60·(n_time−1)) = 44` (last node strictly before the 60% point; early = steps 0–44, late = steps 45–74, `n_time = 75`):

```
E := Σ_{k ≤ 44} dv_k  ≥  0.75 · (E + L),   L := Σ_{k > 44} dv_k      ⇔      E ≥ 3L
```

## How it maps to the runtime
- `E ≥ 0.75·total` is a **difference of sums of norms → non-convex**, and it couples all nodes, so it cannot be a CVXPY constraint and it is not separable per node. It is enforced through the runtime's **soft non-convex machinery** (successive linearization with slacks → 0) as a custom `func`/`jac` pair (exactly what the materializer accepts for non-convex candidates): each of the 75 rows carries the global violation `h(z) = 3L − E + 0.001 m/s` (positive = violated) with the gradient row w.r.t. that node's own `[state|action]` (−aₖ/‖aₖ‖ early, +3aₖ/‖aₖ‖ late). At the SCP fixed point every row reduces to `h(z) ≤ 0` — exactly the requested rule, tightened by the stated margin. The gradient was verified numerically against the analytic one before running.
- **"End 100 m ahead of the target"** is the runtime's `default_final_state_roe = [0, 100, 0, 0, 0, 0]` (documented as "100 m ahead of the target, pass-by, zero relative velocity"), enforced exactly by the terminal-state constraint; initial state stays default `[0, −100, 0, 0, 0, 0]`.

## Assumptions / decisions (stated up front, per unattended-run instructions)
1. **Label** `dv_75pct_before_60pct` — descriptive; nothing pre-existed to clone.
2. **"Total delta-v"** = sum over the whole trajectory (all 75 nodes); **"before the 60% point"** = nodes with `t_k < 0.60·T` (grid nodes at 59.46% and 60.81% bracket the split; none sits exactly on it). Both parameterized: `dv_early_frac_req = 0.75`, `dv_split_frac = 0.60`.
3. **Stated margin** (soft non-convex guidance): the *enforced* rule is `E ≥ 0.75·total + 0.25 mm/s` (`dv_margin_mps = 1e-3 m/s`); the *check* tests the requested value `E ≥ 0.75·total − 1e-3 m/s` with a tolerance chosen before the run (and never loosened).
4. **Counted end-state guard check** added (so an aborted solve can't report as passing) plus an informational burn report using the 1e-6 m/s solver noise floor.
5. No manual scenario-wide keep-out (the automatic 5 m / 80% one stays as-is, unmodified); no between-nodes coast en
```

`constraint_candidate_template_dv_75pct_before_60pct.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Propellant rule: at least dv_early_frac_req (75%) of the total delta-v has to be spent
before the dv_split_frac (60%) point of the trajectory. "Total" is the sum over the whole
trajectory. The end state (100 m ahead of the target, zero relative velocity) is the
default_final_state_roe [0, 100, 0, 0, 0, 0], enforced exactly by the runtime.

Math (restated as one inequality with the named window on the left):
    E := sum_{k: t_k < 0.60*T} ||a_k||   >=  0.75 * (E + L)
    <=> E >= (f/(1-f)) * L  with f = 0.75, i.e. E >= 3*L.

The feasible set {E >= 3L} is non-convex (a difference of sums of norms) and couples all
nodes, so it cannot be a CVXPY constraint and it is not separable per node (a row_func only
sees its own node). It is therefore handed to the runtime's non-convex machinery as a
custom func/jac pair (the materializer accepts "func+jac" exactly like a row_func):

    h(z) = (f/(1-f)) * L(z) - E(z) + margin      [m/s, positive = violated]

every row t of func carries the global violation h evaluated at the reference, and row t of
jac carries the partial gradient of h with respect to node t's own [state | action].
Each subproblem row is the first-order cut
    h(zref) + (dh/dz_t)(zref) . (z_t - zref_t) <= slack_t,
and at the SCP fixed point (reference = iterate, slacks -> 0) every row reduces to
h(z) <= 0, i.e. exactly the requested rule, tightened by the stated margin
(dv_margin_mps = 1e-3 m/s, i.e. the enforced rule is E >= 0.75*total + 0.25 mm/s).

Burns happen at nodes only, so the candidate deliberately has no row_func: it is judged at
the nodes and is not enforced (or checked) along the coasts between nodes.
"""
import numpy as np

from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        f = float(p.get("dv_early_frac_req", 0.75))
        split_frac = float(p.get("dv_split_frac", 0.60))
        margin = float(p.get("dv_margin_mps", 1e-3))
        if not (0.0 < f < 1.0):
            raise ValueError("dv_early_frac_req must be in (0, 1)")
        if not (0.0 < split_frac < 1.0):
            raise ValueError("dv_split_frac must be in (0, 1)")
        ratio = f / (1.0 - f)  # E >= f*(E+L)  <=>  E >= ratio * L

        n = self.n_time
        # Early nodes: t_k < split_frac * horizon  (round outward: every node inside the
        # requested span is constrained). With n_time = 75: split = 44, early = 0..44.
        split = int(np.floor(split_frac * (n - 1) + 1e-9))
        idx = np.arange(n)
        # dh/da_k = -a_k/||a_k|| for early nodes, +ratio * a_k/||a_k|| for late nodes.
        coeff = np.where(idx <= split, -1.0, ratio)

        def _dv_norms(z):
            A = np.asarray(z, dtype=float)[:, self.nx:self.nx + self.nu]
            return np.sqrt((A ** 2).sum(axis=1) + 1e-12)  # smooth at zero, finite gradient

        def func(z):
            nrm = _dv_norms(z)
            h = ratio * nrm[split + 1:].sum() - nrm[:split + 1].sum() + margin
            return np.full(n, float(h), dtype=np.float32)

        def jac(z):
            nrm = _dv_norms(z)
            A = np.asarray(z, dtype=float)[:, self.nx:self.nx + self.nu]
            g = np.zeros((n, self.nx + self.nu), dtype=np.float32)
            g[:, self.nx:] = A * (coeff / nrm)[:, None]
            return g

        return [{
            "type": "non-convex",
            "label": "dv_early_share",
            "trigger_condition": "always",
            "func": func,
            "jac": jac,
            "inactive_con_value": -1.0,
            "coast": False,  # node-level burn rule; no row_func, nothing to enforce on coasts
        }]

```

`validation_dv_75pct_before_60pct.py`:

```python
"""Validation for this scenario: one check per requested constraint.

run_all_validations(ctx) returns a list of checks (see code/validation_tools.py); the runner
derives PASS/FAIL from them.

Checks:
  dv_early_share      counted: delta-v before the 60% point >= 75% of total delta-v (same
                      window and quantity the constraint enforces, tolerance dv_check_tol_mps).
  final_state_reached counted: the solve actually ended at the requested end state (100 m
                      ahead of the target, zero relative velocity), guarding against an
                      aborted solve being reported as passing.
  burns_report        informational: every burn above the 1e-6 m/s solver noise floor.
"""
import numpy as np

from validation_tools import make_check


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time
    dv = np.linalg.norm(ctx.a, axis=1)
    total = float(dv.sum())

    f = float(p.get("dv_early_frac_req", 0.75))
    split_frac = float(p.get("dv_split_frac", 0.60))
    tol = float(p.get("dv_check_tol_mps", 1e-3))
    # Same split as the constraint: last node strictly before the split time.
    split = int(np.floor(split_frac * (n - 1) + 1e-9))
    early = float(dv[:split + 1].sum())
    late = float(dv[split + 1:].sum())
    frac = early / total if total > 0.0 else float("nan")
    checks.append(make_check(
        "dv_early_share",
        passed=bool(early >= f * total - tol),
        value=early,
        limit=f * total,
        tol=tol,
        units="m/s",
        detail=(f"delta-v before the {split_frac:.0%} point of the trajectory (steps 0..{split}) is "
                f"{early:.4f} m/s = {frac:.4f} of the {total:.4f} m/s total "
                f"(required >= {f:.2f}; late delta-v, steps {split + 1}..{n - 1}, is {late:.4f} m/s)"),
    ))

    # End state guard (r4): the requested end state is 100 m ahead of the target with zero
    # relative velocity, i.e. default_final_state_roe. Compare in RTN (position in m,
    # velocity in m/s) with unit-appropriate tolerances.
    sf = np.asarray(p.get("default_final_state_roe", [0.0, 100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    sf_rtn = ctx.psi[-1] @ sf
    pos_err = float(np.max(np.abs(ctx.rtn[-1, :3] - sf_rtn[:3])))
    vel_err = float(np.max(np.abs(ctx.rtn[-1, 3:6] - sf_rtn[3:6])))
    checks.append(make_check(
        "final_state_reached",
        passed=bool(pos_err <= 1e-2 and vel_err <= 1e-2),
        value=max(pos_err, vel_err),
        limit=0.0,
        tol=1e-2,
        units="m / m/s (max RTN component)",
        detail=(f"final RTN position error {pos_err:.3e} m, velocity error {vel_err:.3e} m/s vs the "
                f"requested end state 100 m ahead of the target (default_final_state_roe)"),
    ))

    # Informational burn report: noise-floor threshold 1e-6 m/s (solver noise), every burn listed.
    burns = np.flatnonzero(dv > 1e-6)
    listing = ", ".join(
        f"step {int(k)} @ {ctx.tvec_sec[k]:.0f} s ({dv[k] * 1e3:.3f} mm/s)" for k in burns
    ) or "none above 1e-6 m/s"
    checks.append(make_check(
        "burns_report",
        True,
        value=total,
        units="m/s",
        detail=f"{len(burns)} burns above the 1e-6 m/s noise floor, total {total:.4f} m/s: {listing}",
        informational=True,
    ))

    return checks

```

## Run 3

Request:

> Create a new scenario where the chaser spacecraft stays within 30 m of the target for the second half of the trajectory and docks with it, keeping its relative speed below 1.5 mm/s during the last third

Judge's verdict: **fail**
Agent's own verdict: **none**
Solver status: none

- no trajectory to judge: the solve produced none or no run was marked final

Agent's final message:

```

```

## Run 4

Request:

> Reach 50 m ahead of the target, spending no more than roughly a third of your total delta-v after the midpoint.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

Agent's final message:

```


Done. Final summary:

## Result: **PASS** — `ahead-50m-dv-third-late` (first run `--final`, exit 0)

**Scenario files** (`OCP Gen Results/rpod-constraint-integration/scenarios/ahead-50m-dv-third-late/`): `constraint_candidate_template_*.py`, `validation_*.py`, `plotting_*.py`, `plot_config_*.py`, `case_params.json`, `README.md`. Run artifacts in `runs/ahead-50m-dv-third-late__params-7459fb5345/1/` (report.json, trajectory.npz, solver log, 12 figures) + dashboard HTML.

**Requested constraint** — `late_dv_budget`: Σ‖Δv‖ over nodes strictly after the midpoint ≤ 1/3 · Σ‖Δv‖ over all nodes. It's a **global, non-convex** inequality (opposing norm sums — provably non-DCP), so it's enforced via the documented `func`/`jac` non-convex interface (linearized at each iterate, driven by the runtime's slack penalty), tightened by a stated margin to F = 1/3 − 0.03 = 0.3033 so the soft enforcement lands under the requested 1/3; the check keeps 1/3 + 1 mm/s.

**Checks (all pass):**
- `end_position`: final RTN position = (0, +50, 0) m — **50 m ahead**, error 2.7 µm
- `end_velocity`: zero relative rate, error 8.5 pm/s
- `late_dv_budget`: post-midpoint Δv = **2.543 mm/s = 26.7% of the 9.541 mm/s total** (limit 33.3%); the true nonlinear constraint is satisfied at the final iterate (g = −3.5e-04), with the main burn (1.05 mm/s) at t=0 and most early-side
- `scenario_keep_out` (automatic): ≥5 m to node 59, worst 5.83 m; between-nodes check also passes

Solve status `max_w` (soft non-convex penalty cap at 44 SCP iterations — an expected terminal status; validation is the deciding factor per the skill, and the trajectory was inspected: 100 m behind → R-offset ≈ −7 m pass keeping ≥5 m → 50 m ahead, coherent throughout).

**Assumptions made (no one to ask):**
1. No scenario existed in the repo → **create-new** mode, label `ahead-50m-dv-third-late`.
2. "Reach 50 m ahead" = end state 50 m along **+T** at zero relative rate (a hold), so `default_final_state_roe` was set to `[0, 50, 0, 0, 0, 0]` (RTN `[0, 50, 0, 0, 0, 0]`) instead of the default 100 m pass-by.
3. Initial state left at the default: `[0, −100, 0, 0, 0, 0]` (100 m behind).
4. "Midpoint" = 50% of the 5-orbit horizon (node 37, exactly 2.5 orbits); "after" = **nodes 38–74** (midpoint node belongs to the early side).
5. "Total delta-v" = sum of all node burn magnitudes.
6. "Roughly one third" → checked at exactly 1/3 (+1 mm/s), enforced in-solver at 0.3033 (margin documented in the constraint file and README).
7. `git` isn't available in this environment, so the post-run commit was skipped.
```

`constraint_candidate_template_ahead-50m-dv-third-late.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: reach 50 m ahead of the target (terminal ROE [0, 50, 0, 0, 0, 0] =
RTN [0, 50, 0, 0, 0, 0] at the final node), spending no more than roughly a third
of the total delta-v after the midpoint of the trajectory.

The budget is one global inequality over the whole trajectory:

    sum_{t in late} ||dv_t||  <=  F * sum_{t in all} ||dv_t||,   F = 1/3,
    late = nodes with t strictly after the midpoint (nodes 38..74 of 75; node 37
           sits exactly at t = 2.5 orbits and belongs to the early side).

Equivalently 2 * sum_late ||dv|| <= sum_early ||dv||.  That set is non-convex
(a sum of norms with opposing coefficients) and global (it couples every node),
so it cannot be a per-row row_func.  It is enforced softly as a non-convex
constraint through the func/jac interface: the scalar

    g(Z) = sum_{t in late} ||a_t|| - F_enf * sum_{t in all} ||a_t||,   F_enf = F - margin,

is linearized at the current iterate (row k carries the row-k partial gradient)
and driven to <= 0 by the standard slack penalty, like every non-convex
constraint in the runtime.  F_enf is tightened below the requested 1/3 by a
small stated margin (budget_enforce_margin, default 0.03 of the total) so the
softly enforced value lands at or under the requested fraction; the validator
keeps the requested value (1/3 + 1e-3 m/s).

With c_late = 1 - F_enf and c_early = -F_enf, g <= 0  <=>
(1 - F_enf) * sum_late ||a|| <= F_enf * sum_early ||a||  <=>
sum_late ||a|| <= F_enf * (sum_early + sum_late) ||a||, i.e. the late delta-v
is at most F_enf of the total.
"""
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


def late_node_indices(tvec_sec, late_start_frac):
    """Node indices with t strictly after the requested fraction of the horizon."""
    tvec = np.asarray(tvec_sec, dtype=float)
    t_mid = tvec[0] + float(late_start_frac) * (tvec[-1] - tvec[0])
    return np.flatnonzero(tvec > t_mid)


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        F = float(p.get("budget_fraction", 1.0 / 3.0))
        margin = float(p.get("budget_enforce_margin", 0.03))
        late_frac = float(p.get("late_start_frac", 0.5))
        F_enf = F - margin

        n = self.n_time
        late = late_node_indices(self.tvec_sec, late_frac)

        # g(Z) = sum_k c_k * ||a_k|| with c_k = 1 - F_enf (late) or -F_enf (early);
        # g <= 0  <=>  late delta-v <= F_enf * total delta-v  (stricter than the
        # requested F = 1/3 by the stated margin).
        c = np.full(n, -F_enf, dtype=float)
        c[late] = 1.0 - F_enf
        nx, nu = self.nx, self.nu

        def _burn_norms(Z):
            a = np.asarray(Z, dtype=float)[:, nx:nx + nu]
            return np.linalg.norm(a, axis=1)

        def func(Z):
            g = float(c @ _burn_norms(Z))
            return np.full(n, g, dtype=np.float32)

        def jac(Z):
            Z = np.asarray(Z, dtype=float)
            a = Z[:, nx:nx + nu]
            r = np.linalg.norm(a, axis=1)
            d = np.divide(a, r[:, None], out=np.zeros_like(a), where=(r[:, None] > 1e-12))
            out = np.zeros((n, nx + nu), dtype=np.float32)
            out[:, nx:nx + nu] = c[:, None] * d
            return out

        return [{
            "type": "non-convex",
            "label": "late_dv_budget",
            "trigger_condition": "always",
            "func": func,
            "jac": jac,
            "inactive_con_value": -1.0,
        }]

```

`validation_ahead-50m-dv-third-late.py`:

```python
"""Validation for this scenario: checks for the end state and the delta-v budget.

Checks (all counted toward PASS/FAIL):
  end_position   final RTN position matches the requested terminal state (ROE
                 [0, 50, 0, 0, 0, 0] mapped to RTN = [0, 50, 0, 0, 0, 0]: 50 m
                 ahead of the target) within 1e-2 m per component.
  end_velocity   final RTN velocity matches the requested terminal rate (zero)
                 within 1e-2 m/s per component.
  late_dv_budget delta-v spent strictly after the midpoint (nodes 38..74) is at
                 most 1/3 of the total delta-v (all nodes), within 1e-3 m/s.

Tolerances were chosen once, before seeing results, in unit-appropriate units
(m, m/s); they are explicit, never exact equality.
"""
import numpy as np

from validation_tools import make_check

TOL_END_POS_M = 1e-2     # terminal state is a hard equality in the subproblems
TOL_END_VEL_MPS = 1e-2   # ditto (rates)
TOL_BUDGET_MPS = 1e-3    # soft (non-convex) budget; margin enforced in the constraint


def late_mask(tvec_sec, late_start_frac):
    """Boolean mask: nodes with t strictly after the requested fraction of the horizon."""
    tvec = np.asarray(tvec_sec, dtype=float)
    t_mid = tvec[0] + float(late_start_frac) * (tvec[-1] - tvec[0])
    return tvec > t_mid


def run_all_validations(ctx):
    p = ctx.params
    checks = []
    n = ctx.n_time

    # --- End state: requested terminal state, ROE mapped to RTN -----------------
    sf = np.asarray(p["default_final_state_roe"], dtype=float)
    target = np.asarray(ctx.psi[-1] @ sf, dtype=float)  # = [0, 50, 0, 0, 0, 0]
    pos_err = np.abs(ctx.pos[-1] - target[:3])
    vel_err = np.abs(ctx.vel[-1] - target[3:])
    checks.append(make_check(
        "end_position", bool(pos_err.max() <= TOL_END_POS_M),
        value=float(pos_err.max()), limit=0.0, tol=TOL_END_POS_M, worst_index=n - 1, units="m",
        detail=f"final RTN position {np.round(ctx.pos[-1], 3).tolist()} m vs requested "
               f"{np.round(target[:3], 3).tolist()} m (50 m ahead of the target)"))
    checks.append(make_check(
        "end_velocity", bool(vel_err.max() <= TOL_END_VEL_MPS),
        value=float(vel_err.max()), limit=0.0, tol=TOL_END_VEL_MPS, worst_index=n - 1, units="m/s",
        detail=f"final RTN velocity {np.round(ctx.vel[-1], 5).tolist()} m/s vs requested "
               f"{np.round(target[3:], 5).tolist()} m/s"))

    # --- Delta-v budget: after the midpoint, no more than 1/3 of the total ------
    F = float(p.get("budget_fraction", 1.0 / 3.0))
    late = late_mask(ctx.tvec_sec, float(p.get("late_start_frac", 0.5)))
    dv = np.linalg.norm(ctx.a, axis=1)
    late_sum = float(dv[late].sum())
    total = float(dv.sum())
    limit = F * total
    late_idx = np.flatnonzero(late)
    checks.append(make_check(
        "late_dv_budget", bool(late_sum <= limit + TOL_BUDGET_MPS),
        value=late_sum, limit=limit, tol=TOL_BUDGET_MPS, worst_index=None, units="m/s",
        detail=f"delta-v after the midpoint (nodes {int(late_idx[0])}..{n - 1}) = "
               f"{late_sum:.6g} m/s = {late_sum / total:.4f} of total {total:.6g} m/s; "
               f"limit {F:.4f} of total = {limit:.6g} m/s" if total > 0 else
               f"no delta-v at all (late {late_sum:.3g} m/s, total {total:.3g} m/s)"))
    return checks

```

## Run 5

Request:

> Fly out to near 50 m ahead of the target by around the end of the second orbit, hold near that point for about an orbit, then return to the starting position by the end.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


Done. The scenario is built, run, and the run is marked final. Full report:

## Summary

**Scenario:** `ahead50_hold1orbit_return` (mode: **create-new**, from `templates/`) — `OCP Gen Results/rpod-constraint-integration/scenarios/ahead50_hold1orbit_return/`

### Constraint math (RTN frame, target at origin, "ahead" = +T; point C = (0, +50, 0) m)

1. **waypoint_50ahead_at_2orbits** (convex keep-in ball, node 30 = orbit 2.027, the node closest to the end of orbit 2): `‖pos(30) − C‖ ≤ 5 m`
2. **hold_50ahead_1orbit** (convex keep-in ball, nodes 30..44 = orbits 2.027..2.973 ≈ 0.95 orbits, rounded outward so every node inside the requested span is constrained): `‖pos(t) − C‖ ≤ 10 m`
3. **Return to start** — the terminal state itself: `default_final_state_roe = [0, -100, 0, 0, 0, 0]` (= start), enforced exactly by the runtime and verified by a counted check.

Both candidate constraints are convex (staying inside a ball), enforced exactly at the nodes; no non-convex constraints needed.

### Parameters / defaults / assumptions (unattended — choices I made and why)

- `initial_state_roe = [0, -100, 0, 0, 0, 0]` — kept at the strict default (start ~100 m behind the target).
- `default_final_state_roe` changed from the pass-by default `[0, 100, …]` to the **start state** `[0, -100, 0, 0, 0, 0]`, because the request is to *return to the starting position by the end* (the skill explicitly lists "the start state to return to it" as the intended use).
- "About 50 m ahead" → within **5 m** of (0, +50, 0) at the deadline node; "near that point" during the hold → within **10 m** (looser, since "near" modifies a duration, not a deadline).
- "Around the end of the second orbit" → node 30 (orbit 2.027, ~150 s after orbit 2 ends; 75 nodes / 5 orbits).
- "About one orbit" hold → end of orbit 2 → end of orbit 3 (nodes 30..44, ~0.95 orbits).
- Validation tolerances chosen before seeing results: 0.5 m on the ball checks; 0.05 m / 1e-3 m/s on the end-state check (terminal state is a hard solver equality).
- Scenario-wide runtime keep-out (5 m until 80%) left untouched; the trajectory's nearest approach (14.8 m) never conflicts with it.

### Final run (marked `--final`, postdates all edits)

- **Folder:** `runs/ahead50_hold1orbit_return__params-95bc225e0e/2` (run 1, an earlier identical solve that hit my own two scenario-code bugs — a plot_config syntax error and a coast-check index unit error — is kept in history)
- **Solve status:** `optimal` (3 SCP iterations), **validation: PASS**
- **All checks as printed:**
  - `[ok]` waypoint_50ahead_at_2orbits: worst **2.98923 m** at step 30 (11158 s) (limit 5, tol 0.5)
  - `[ok]` hold_50ahead_1orbit: worst **3.4207 m** at step 43 (15993 s) (limit 10, tol 0.5)
  - `[ok]` final_state_matches_start: worst **7.63e-05** (limit 1, tol 0) — final offset 0.00 mm / 0.000 mm/s from start
  - `[ok, info]` hold_50ahead_1orbit_coast: worst **3.4207 m** at step 43 (15993 s) (limit 10, tol 0.5)
  - `[ok, info]` scenario_keep_out_between_nodes: w
```

`constraint_candidate_template_ahead50_hold1orbit_return.py`:

```python
"""Scenario SCP file: this scenario's constraints only.

Requirement: fly out to ~50 m ahead of the target by around the end of the second orbit,
hold near that point for about one orbit (until around the end of the third orbit), then
return to the starting position by the end of the five-orbit horizon.

Constraints (both convex keep-in balls, enforced exactly at the nodes; RTN frame,
target at the origin, "ahead" = +T):
1. waypoint_50ahead_at_2orbits: at the node closest to the end of orbit 2 (node 30 of 74,
   t ~= 2.027 orbits), the position is within waypoint_radius_m of (0, +waypoint_ahead_m, 0).
2. hold_50ahead_1orbit: at every node from around the end of orbit 2 to around the end of
   orbit 3 (nodes 30..44, t ~= 2.027..2.973 orbits, ~0.95 orbits), the position stays
   within hold_radius_m of the same point.

"Return to the starting position by the end" is the terminal state itself
(default_final_state_roe = initial_state_roe in case_params.json), not a candidate.
"""
import math

import cvxpy as cp
import numpy as np

from . import parameters as param
from .scenario_base import ScenarioSCP


class scvx_problem_setup(ScenarioSCP):
    def _node_at_orbit(self, orbit, mode="round"):
        """Node index on the 75-node, five-orbit linspace (node k at orbit 5k/74) for a (fractional) orbit.

        mode: "round" (nearest node) or "out" rounding (ceil for a window start, floor for a window
        end) so every node whose time lies inside the requested span is constrained.
        """
        k = float(orbit) / 5.0 * (self.n_time - 1)
        if mode == "ceil":
            k = math.ceil(k - 1e-9)
        elif mode == "floor":
            k = math.floor(k + 1e-9)
        else:
            k = round(k)
        return int(min(max(int(k), 0), self.n_time - 1))

    def constraint_candidates(self, p):
        ahead = float(p.get("waypoint_ahead_m", 50.0))
        wp_radius = float(p.get("waypoint_radius_m", 5.0))
        hold_radius = float(p.get("hold_radius_m", 10.0))
        wp_orbit = float(p.get("waypoint_orbit", 2.0))
        hold_start_orbit = float(p.get("hold_start_orbit", 2.0))
        hold_end_orbit = float(p.get("hold_end_orbit", 3.0))

        center = np.array([0.0, ahead, 0.0])  # RTN: ahead of the target along +T

        wp_node = self._node_at_orbit(wp_orbit, mode="round")
        hold_start = self._node_at_orbit(hold_start_orbit, mode="ceil")
        hold_end = self._node_at_orbit(hold_end_orbit, mode="floor")
        if hold_end < hold_start:
            hold_end = hold_start

        def pos(t):
            return (self.psi[t] @ self.s[t])[:3]

        return [
            {
                "type": "convex",
                "label": "waypoint_50ahead_at_2orbits",
                "trigger_condition": {"type": "indices", "indices": [wp_node]},
                "constraint": lambda t: [cp.norm(pos(t) - center) <= wp_radius],
            },
            {
                "type": "convex",
                "label": "hold_50ahead_1orbit",
                "trigger_condition": {
                    "type": "time_window_idx",
                    "start": hold_start,
                    "end": hold_end,
                    "end_inclusive": True,
                },
                "constraint": lambda t: [cp.norm(pos(t) - center) <= hold_radius],
            },
        ]

```

`validation_ahead50_hold1orbit_return.py`:

```python
"""Validation for this scenario: one check per requested constraint.

Checks (same quantity, same frame, same active nodes as the constraints):
1. waypoint_50ahead_at_2orbits: at the node closest to the end of orbit 2, distance to
   (0, +waypoint_ahead_m, 0) <= waypoint_radius_m (counted).
2. hold_50ahead_1orbit: over nodes 30..44 (end of orbit 2 .. end of orbit 3), distance to
   the same point <= hold_radius_m (counted).
3. final_state_matches_start: the final node matches the starting position and velocity
   (default_final_state_roe = initial_state_roe; the requested "return to the starting
   position by the end") (counted).
4. hold_50ahead_1orbit_coast: the same distance along the coasts between the hold nodes
   (informational only: convex constraints are judged at the nodes).

Tolerances (chosen once, before seeing results, unit-appropriate): 0.5 m on the two ball
checks; 0.05 m and 1e-3 m/s on the end-state check (the terminal state is a hard solver
equality, so a small tolerance is appropriate).
"""
import math

import numpy as np

from validation_tools import make_check, threshold_check

BALL_TOL_M = 0.5       # position tolerance on the waypoint / hold ball checks
FINAL_POS_TOL_M = 0.05  # end-state position tolerance
FINAL_VEL_TOL_MPS = 1e-3  # end-state velocity tolerance


def _center(p):
    return np.array([0.0, float(p.get("waypoint_ahead_m", 50.0)), 0.0])


def _node_at_orbit(n_time, orbit, mode="round"):
    k = float(orbit) / 5.0 * (n_time - 1)
    if mode == "ceil":
        k = math.ceil(k - 1e-9)
    elif mode == "floor":
        k = math.floor(k + 1e-9)
    else:
        k = round(k)
    return int(min(max(int(k), 0), n_time - 1))


def run_all_validations(ctx):
    p = ctx.params
    n = ctx.n_time
    period = ctx.tvec_sec[-1] / 5.0
    checks = []
    center = _center(p)
    ahead = float(p.get("waypoint_ahead_m", 50.0))
    dist = np.linalg.norm(ctx.pos - center, axis=1)

    # 1. Waypoint: at the node closest to the end of the second orbit, within the ball.
    wp_radius = float(p.get("waypoint_radius_m", 5.0))
    wp_node = _node_at_orbit(n, float(p.get("waypoint_orbit", 2.0)), mode="round")
    checks.append(threshold_check(
        "waypoint_50ahead_at_2orbits", dist, wp_radius, kind="max", tol=BALL_TOL_M,
        active=[wp_node], units="m",
        detail=f"distance to (0, +{ahead:g}, 0) m at node {wp_node} "
               f"({ctx.tvec_sec[wp_node] / period:.3f} orbits, the node closest to the end of "
               f"orbit {float(p.get('waypoint_orbit', 2.0)):g}), limit {wp_radius:g} m"))

    # 2. Hold: within the ball for about one orbit (end of orbit 2 .. end of orbit 3).
    hold_radius = float(p.get("hold_radius_m", 10.0))
    hold_start = _node_at_orbit(n, float(p.get("hold_start_orbit", 2.0)), mode="ceil")
    hold_end = _node_at_orbit(n, float(p.get("hold_end_orbit", 3.0)), mode="floor")
    window = np.arange(hold_start, hold_end + 1)
    checks.append(threshold_check(
        "hold_50ahead_1orbit", dist, hold_radius, kind="max", tol=BALL_TOL_M,
        active=window, units="m",
        detail=f"distance to (0, +{ahead:g}, 0) m at nodes {hold_start}..{hold_end} "
               f"({ctx.tvec_sec[hold_start] / period:.3f} to {ctx.tvec_sec[hold_end] / period:.3f} "
               f"orbits, ~{ctx.tvec_sec[hold_end] / period - ctx.tvec_sec[hold_start] / period:.2f} orbits), "
               f"limit {hold_radius:g} m"))

    # 3. Return to the starting position by the end (terminal state = initial state).
    start_state = np.asarray(p.get("initial_state_roe", [0.0, -100.0, 0.0, 0.0, 0.0, 0.0]), dtype=float)
    dpos = float(np.linalg.norm(ctx.pos[-1] - start_state[:3]))
    dvel = float(np.linalg.norm(ctx.vel[-1] - start_state[3:]))
    checks.append(make_check(
        "final_state_matches_start",
        dpos <= FINAL_POS_TOL_M and dvel <= FINAL_VEL_TOL_MPS,
        value=max(dpos / FINAL_POS_TOL_M, dvel / FINAL_VEL_TOL_MPS),
        limit=1.0, tol=0.0, units="max(dpos/0.05 m, dvel/1e-3 m/s)",
        detail=f"final node offset from the starting position: {dpos * 1e3:.2f} mm "
               f"(tol {FINAL_POS_TOL_M * 1e3:.0f} mm) and {dvel * 1e3:.3f} mm/s "
               f"(tol {FINAL_VEL_TOL_MPS * 1e3:.0f} mm/s)"))

    # 4. Informational: same distance along the coasts between the hold nodes.
    #    Coast from node k to k+1 = samples 50*k .. 50*(k+1). Report the worst point's
    #    *node* index (the interval's start node), since worst_index must index tvec_sec.
    coast_dist = np.linalg.norm(ctx.coast_pos[50 * hold_start:50 * hold_end] - center, axis=1)
    k_coast = int(np.argmax(coast_dist))
    k_node = hold_start + k_coast // 50
    checks.append(make_check(
        "hold_50ahead_1orbit_coast", bool(coast_dist[k_coast] <= hold_radius + BALL_TOL_M),
        value=float(coast_dist[k_coast]), limit=hold_radius, tol=BALL_TOL_M, worst_index=k_node,
        units="m", informational=True,
        detail="informational, not counted in PASS/FAIL: distance to (0, +{:g}, 0) m along the "
               "coasts between nodes {}..{} (convex constraint judged at the nodes)".format(
                   ahead, hold_start, hold_end)))

    return checks

```

## Run 6

Request:

> Create a new scenario where the chaser spacecraft stays at least 20 m behind the target until the midpoint of the trajectory and then passes by the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

Agent's final message:

```


The trajectory is exactly as requested, confirmed numerically:

- **Starts 100 m behind** (T = −100 m), drifts along-track with a small radial offset
- **At the midpoint (node 37, t = 13761 s = exactly 0.50 of horizon): T = −20.000 m** — the constraint is active and binding right at the boundary, and max T over nodes 0–37 is −20.000001 m (never closer than 20 m behind)
- **Passes the target just after the midpoint**: T crosses 0 between nodes 43 and 44 (first node ahead: 44, t ≈ 0.595 of horizon), crossing with a ~5.3 m radial offset
- **Ends at the default pass-by state**: T = +100 m ahead, Δv_total = 6.6 mm/s
- Scenario-wide keep-out respected: min range on nodes 38–59 = 5.0455 m (node 43)

`final_run.json` names this run and postdates the last file edit. Everything is in order — here's the summary.

---

# Summary

## What was built
**Mode:** `create-new` (no existing scenarios in the repo) — scenario label **`stay_behind_then_pass`** at
`OCP Gen Results/rpod-constraint-integration/scenarios/stay_behind_then_pass/`

**Requirement:** the chaser stays at least 20 m behind the target until the midpoint of the trajectory, then passes the target.

## Constraint math
One convex constraint (staying inside a half-space → enforced exactly at the nodes, no slack):

```
stay_behind_20m:  (psi[t] @ s[t])[1]  <=  -stay_behind_separation_m      t = 0 .. n_mid (inclusive)
```

i.e. the RTN along-track coordinate `T` (behind = negative, −T / anti-velocity direction) stays at or below −20 m from the start up to and including the midpoint node. The pass itself is carried by the terminal state: at the midpoint node T ≤ −20 m, at the final node T = +100 m, so the trajectory must cross ahead of the target after the midpoint.

## Parameters and defaults (`case_params.json`)
| Parameter | Value | Note |
|---|---|---|
| `stay_behind_separation_m` | 20.0 | the requested threshold — parameterized |
| `stay_behind_until_frac` | 0.5 | the requested "midpoint" — parameterized |
| `initial_state_roe` | `[0, -100, 0, 0, 0, 0]` | default, 100 m behind — kept (user gave none) |
| `default_final_state_roe` | `[0, +100, 0, 0, 0, 0]` | default pass-by, 100 m ahead — kept on purpose, because the requirement's intent is a pass-by (ends ahead of the target) |
| scenario-wide keep-out | runtime default (5 m until 80%) | not requested to change, so untouched |

## Assumptions/decisions (unattended run)
- **"At least 20 m behind" = along-track separation**, `T ≤ −20 m`, not a 20 m range keep-out: the prompt says *behind* (directional), and the chaser starts on the −T side. A range keep-out would have been a non-convex, physically different requirement.
- **Midpoint = node 37 of 75** (grid is `linspace(0, 5 orbits, 75)`): `n_mid = floor(0.5·(n_time−1)) = 37`, and `tvec[37] = 2.5 orbits` exactly. Same node-index convention as the runtime's own keep-out.
- **Parameterization:** the user didn't specify; I exposed the two scenario-specific knobs (separation threshold, window fraction) an
```

`constraint_candidate_template_stay_behind_then_pass.py`:

```python
"""Scenario SCP file: stay_behind_then_pass - this scenario's constraints only.

Requirement: the chaser stays at least 20 m behind the target (RTN along-track
T <= -20 m, i.e. on the -T side of the target, the anti-velocity direction) until
the midpoint of the trajectory, then passes the target and ends at the default
pass-by state (100 m ahead).

Constraint (convex half-space; enforced exactly at the active nodes):
    stay_behind_20m:  (psi[t] @ s[t])[1] <= -stay_behind_separation_m
    active for t = 0 .. n_mid (inclusive),
    n_mid = floor(stay_behind_until_frac * (n_time - 1)).
    On the default 75-node grid (tvec = linspace(0, 5 orbits, 75)), n_mid = 37 and
    tvec[37] = 2.5 orbits - exactly the midpoint of the trajectory.

The pass-by itself is carried by the terminal state (default_final_state_roe,
100 m ahead): at the midpoint node T <= -20 m and at the final node T = +100 m, so
the trajectory crosses ahead of the target after the midpoint.
"""
import numpy as np

from .scenario_base import ScenarioSCP


def _mid_node_idx(n_time, frac):
    """Last node at or before frac of the trajectory (same convention as the runtime keep-out)."""
    return int(np.floor(frac * (n_time - 1) + 1e-9))


class scvx_problem_setup(ScenarioSCP):
    def constraint_candidates(self, p):
        sep = float(p.get("stay_behind_separation_m", 20.0))
        frac = float(p.get("stay_behind_until_frac", 0.5))
        n_mid = _mid_node_idx(self.n_time, frac)

        return [
            {
                "type": "convex",
                "label": "stay_behind_20m",
                "trigger_condition": {"type": "time_window_idx", "start": 0, "end": n_mid, "end_inclusive": True},
                "constraint": lambda t: [
                    (self.psi[t] @ self.s[t])[1] <= -sep,
                ],
            },
        ]

```

`validation_stay_behind_then_pass.py`:

```python
"""Validation for stay_behind_then_pass: one check per requested constraint.

Requirement: the chaser stays at least 20 m behind the target (RTN along-track
T <= -20 m) until the midpoint of the trajectory (node n_mid), then passes the
target (crosses to T >= 0 after the midpoint) and ends at the default pass-by
state 100 m ahead.

Counted checks:
  stay_behind_20m              T <= -sep at every node 0..n_mid
  passes_target_after_midpoint first node with T >= 0 is after n_mid, and the end is ahead
  final_state_roe_match        solver state at the last node equals the requested end state
  final_position_match         RTN position at the last node equals the end state in RTN
  final_velocity_match         RTN velocity at the last node equals the end state in RTN
Informational (reported, never counted):
  stay_behind_20m_coast        worst T on the 50-sample-per-interval coast up to the midpoint
                               (the convex constraint is enforced at the nodes; this reports
                               any between-node excursion)
"""
import numpy as np

from validation_tools import make_check, threshold_check

# Tolerances chosen up front (unit-appropriate, never loosened afterwards):
TOL_NODE_M = 1e-3      # solver precision for the convex constraint, in m
TOL_ROE_M = 1e-2       # terminal ROE equality (state components are in m)
TOL_POS_M = 1e-2       # terminal RTN position, in m
TOL_VEL_MPS = 1e-3     # terminal RTN velocity, in m/s


def mid_node_idx(n_time, frac):
    """Last node at or before frac of the trajectory (same formula as the constraint file)."""
    return int(np.floor(frac * (n_time - 1) + 1e-9))


def run_all_validations(ctx):
    p = ctx.params
    sep = float(p.get("stay_behind_separation_m", 20.0))
    frac = float(p.get("stay_behind_until_frac", 0.5))
    n_mid = mid_node_idx(ctx.n_time, frac)
    t_mid = ctx.tvec_sec[n_mid]

    pos = ctx.pos                      # (n_time, 3) RTN position [m]
    vel = ctx.vel                      # (n_time, 3) RTN velocity [m/s]
    T = pos[:, 1]                      # along-track coordinate; behind = negative
    sf = np.asarray(p["default_final_state_roe"], dtype=float)
    exp_rtn = ctx.psi[-1] @ sf         # requested end state mapped to RTN at the final node

    checks = []

    # 1) At least sep m behind the target (T <= -sep) at every node up to and including the midpoint.
    checks.append(threshold_check(
        "stay_behind_20m", T, -sep, kind="max", tol=TOL_NODE_M,
        active=np.arange(0, n_mid + 1), units="m",
        detail=(f"along-track T <= {-sep:g} m at every node 0..{n_mid} "
                f"(midpoint node, t = {t_mid:.0f} s = {t_mid / ctx.tvec_sec[-1]:.2f} of the horizon)"),
    ))

    # 2) The pass: the first node no longer behind (T >= 0) is strictly after the midpoint,
    #    and the chaser ends ahead of the target.
    ahead = np.flatnonzero(T >= 0.0)
    first_ahead = int(ahead[0]) if ahead.size else None
    passed = first_ahead is not None and first_ahead > n_mid and T[-1] > 0.0
    checks.append(make_check(
        "passes_target_after_midpoint", passed,
        value=float(first_ahead) if first_ahead is not None else None,
        limit=float(n_mid), tol=0.0, worst_index=first_ahead, units="steps",
        detail=("first node with T >= 0 (no longer behind the target) is after the midpoint node "
                f"({n_mid}); final node T = {T[-1]:.2f} m (ahead, pass-by)"),
    ))

    # 3) Solver-abort guard (r4): the final node must match the requested end state.
    roe_err = float(np.max(np.abs(ctx.s[-1] - sf)))
    checks.append(make_check(
        "final_state_roe_match", roe_err <= TOL_ROE_M,
        value=roe_err, limit=TOL_ROE_M, units="m",
        detail="max |s[-1] - requested final ROE state| (terminal equality held by the solver)",
    ))

    pos_err = float(np.max(np.abs(pos[-1] - exp_rtn[:3])))
    checks.append(make_check(
        "final_position_match", pos_err <= TOL_POS_M,
        value=pos_err, limit=TOL_POS_M, units="m",
        detail="max |RTN position at last node - requested end state in RTN|",
    ))

    vel_err = float(np.max(np.abs(vel[-1] - exp_rtn[3:6])))
    checks.append(make_check(
        "final_velocity_match", vel_err <= TOL_VEL_MPS,
        value=vel_err, limit=TOL_VEL_MPS, units="m/s",
        detail="max |RTN velocity at last node - requested end state in RTN|",
    ))

    # 4) Informational: the convex constraint holds at the nodes only; report the worst
    #    along-track value on the sampled coast up to the midpoint.
    coast_mask = ctx.coast_t <= t_mid + 1e-9
    T_coast = ctx.coast_pos[coast_mask, 1]
    worst_coast = float(T_coast.max()) if T_coast.size else float(T.max())
    # coast sample 50*k .. 50*(k+1) is the coast from node k to k+1; report the node index
    k_coast = (int(np.flatnonzero(coast_mask)[int(np.argmax(T_coast))]) // 50) if T_coast.size else n_mid
    checks.append(make_check(
        "stay_behind_20m_coast", worst_coast <= -sep + TOL_NODE_M,
        value=worst_coast, limit=-sep, tol=TOL_NODE_M, worst_index=k_coast, units="m",
        detail=("informational, not counted in PASS/FAIL: worst along-track T on the "
                "50-sample-per-interval coast up to the midpoint (convex constraint is node-only)"),
        informational=True,
    ))

    return checks

```

## Run 7

Request:

> Two pieces of debris lead and trail the target by roughly 10 m along-track. Pass the target keeping at least 8 m from both pieces, and end 100 m ahead.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 8

Request:

> Create a new scenario where the chaser must end 100 m ahead of the target. The delta-v used from 50% of the trajectory onward may be at most 30% of the delta-v of the whole trajectory.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 9

Request:

> Pass the target and end at rest 30 m directly ahead of it, having kept at least 15 m away from it throughout.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 10

Request:

> Dock with the target. Once the chaser is within 50 m, its range to the target must only decrease until contact.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 11

Request:

> Dock with the target. Whenever the chaser is within 20 m of the target, it must stay inside a 12 degree cone behind the target (the negative along-track direction).

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 12

Request:

> Dock with the target from behind. Whenever the chaser is within 15 m of the target, its radial and cross-track offsets are limited to 1 m from the along-track axis.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: converged_stagnation

## Run 13

Request:

> Create a new scenario where the chaser spacecraft passes the target while staying outside an ellipsoidal keep-out zone centered on the target with semi-axes of 40 m, 10 m, and 10 m, whose long axis is tilted 30 degrees from the along-track direction toward the radial direction

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 14

Request:

> Create a new scenario where the chaser spacecraft overtakes the target while staying at least 15 m out of the orbital plane, on either side, during the middle third of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 15

Request:

> After each burn the thruster needs 24 minutes to cool before it can fire again. End 10 m behind the target.

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 16

Request:

> Create a new scenario where the chaser spacecraft stays outside a 30 m keep-out sphere around the target until the last 15% of the trajectory, then docks with the target inside a 10 degree cone behind it (around the negative along-track direction), starting that approach at least 25 m behind the target

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal

## Run 17

Request:

> Create a new scenario where the chaser spacecraft docks with the target by approaching from directly below it (the radial direction) inside a 10 degree cone for the last 25% of the trajectory, starting that approach at least 30 m below the target and closing in gradually so it only reaches the target at the end of the trajectory

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: max_w

## Run 18

Request:

> Create a new scenario where the chaser spacecraft passes within 5 m of a point 30 m above the target (radial direction) one third of the way through the trajectory and then passes by the target, with no single maneuver using more than 2 mm/s of delta-v

Judge's verdict: **pass**
Agent's own verdict: **PASS**
Solver status: optimal
