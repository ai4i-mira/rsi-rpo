# Scenario API

Everything needed to write a scenario. You should not need to read the runtime code under
`code/runtime_rpod/`; if something here is missing or wrong, say so in your summary.

## Files you write

In `OCP Gen Results/rpod-constraint-integration/scenarios/<label>/`, starting from `templates/`:

| File | Contents |
|------|----------|
| `constraint_candidate_template_<label>.py` | `constraint_candidates(self, p)` returning the constraint dicts |
| `validation_<label>.py` | `run_all_validations(ctx)` returning one check per constraint |
| `plotting_<label>.py` | `plot_constraint_visuals(ctx, figs_dir, cfg)` saving constraint figures |
| `plot_config_<label>.py` | `get_plot_config(tvec_sec, params)` for dashboard overlays and `cfg` |
| `case_params.json` | parameters (thresholds, windows, geometry) plus the two states and `requirement` |
| `README.md` | the requirement and the math of each constraint (shown on the dashboard) |

The optimization problem itself is built by the runtime: variables, dynamics, control limit
`||a[t]|| <= u_max`, initial state = `initial_state_roe`, terminal state = `default_final_state_roe`,
trust regions and penalties. You only add the scenario's constraints.

**Scenario-wide keep-out (every scenario).** The runtime also keeps the chaser at least
`scenario_koz_radius_m` (default 5 m) from the target at every step up to `scenario_koz_until_frac`
(default 0.8) of the trajectory, so no scenario flies through the target or docks before the last
20%. Do not write it yourself. **Never use `scenario_koz_*` to implement a requested constraint**:
a keep-out the prompt asks for ("never within 25 m", "outside 30 m until the final phase") is your
own constraint in `constraint_candidates`, even when it covers the scenario-wide one. Change the two
parameters only when the prompt explicitly asks to change the scenario-wide keep-out itself (say so
in your summary). If a requested constraint conflicts with it (for example "come within 3 m of the
target at the midpoint"), report the conflict.

## State, frames, horizon

- `self.s[t]` is the solver state: a 6-vector of quasi-nonsingular **ROE** scaled by the
  target's semi-major axis, in meters. It is **not** RTN.
- `self.psi[t]` (6x6 numpy) maps ROE to RTN at step `t`:
  `rtn = self.psi[t] @ self.s[t]` = `[R, T, N, Rdot, Tdot, Ndot]` in m and m/s, target at the origin.
  R = radial (away from Earth), T = along-track (velocity direction), N = orbit normal.
- `self.a[t]` is the 3-vector action (impulsive delta-v) at step `t`.
- `self.n_time` steps over `self.tvec_sec` (seconds); the horizon is 5 orbits of a LEO target.
- Default states: `initial_state_roe = [0, -100, 0, 0, 0, 0]` (about 100 m behind the target,
  along -T) and `default_final_state_roe = [0, 100, 0, 0, 0, 0]` (about 100 m ahead; a pass-by).
  `[0, 0, 0, 0, 0, 0]` is the target itself (docking).

## Constraint candidates

`constraint_candidates(self, p)` returns a list of dicts; `p` is this run's parameters
(`case_params.json` merged with any `--set` overrides). Read thresholds and windows from `p`.

| Key | Required | Description |
|-----|----------|-------------|
| `"type"` | yes | `"convex"` or `"non-convex"` |
| `"label"` | yes | unique identifier |
| `"trigger_condition"` | no | which time steps are active (default `"always"`), see below |
| `"constraint"` | convex | `lambda t: [cvxpy constraints]` for step `t` (`0 <= t < n_time`) |
| `"row_func"` | non-convex | `lambda z_row, psi_row: scalar` (JAX), feasible when `<= 0` |
| `"inactive_con_value"` | no | non-convex value on inactive rows (default `-1.0`, keep negative) |
| `"coast"` | no | non-convex: `False` skips enforcement between nodes (default on) |
| `"tol"` | no | non-convex: tolerance of its automatic `_between_nodes` check, in the row_func's units (default `1e-3`, right for meters; use e.g. `1e-5` for a row_func in m/s) |

### Convex or non-convex

- Staying **inside** a convex set is convex: a ball, a slab or box, a speed limit, or a cone
  with its apex at the target. Write it as a CVXPY `"constraint"`; it is enforced exactly.
- Staying **outside** a convex set is non-convex: a keep-out sphere, staying outside a cone.
  Write it as a `"row_func"`; it is linearized every SCP iteration and enforced softly (slack).

Prefer the convex form whenever the requirement allows it; it converges in fewer iterations and
cannot be violated by slack.

### Convex examples

```python
# Speed limit in RTN, active in the middle third
{
    "type": "convex",
    "label": "speed_limit",
    "trigger_condition": {"type": "time_window_idx", "start": self.n_time // 3, "end": 2 * self.n_time // 3, "end_inclusive": True},
    "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[3:]) <= 0.10],
}

# Keep-in sphere: stay within 30 m of the target
{
    "type": "convex",
    "label": "keep_in_30m",
    "trigger_condition": {"type": "time_window_idx", "start": self.n_time // 4, "end": self.n_time // 2, "end_inclusive": True},
    "constraint": lambda t: [cp.norm((self.psi[t] @ self.s[t])[:3]) <= 30.0],
}

# Approach cone: half-angle 15 deg around the -R axis, apex at the target.
# Off-axis distance (T, N) <= tan(half_angle) * distance along the axis (-R).
{
    "type": "convex",
    "label": "approach_cone",
    "trigger_condition": {"type": "time_window_idx", "start": 48, "end": 50, "end_inclusive": True},
    "constraint": lambda t: [
        cp.norm((self.psi[t] @ self.s[t])[1:3]) <= np.tan(np.deg2rad(15.0)) * (-(self.psi[t] @ self.s[t])[0])
    ],
}
```

**Approach cones and docking.** A cone with its apex at the target contains the target itself,
so a chaser that docks early and waits satisfies the cone (and any speed limit) trivially, and
the approach the user asked for never happens. Cheap solutions do exactly that. Make the
approach use the cone's window: for example require a standoff at the window's first step (the
chaser at least `d` along the cone axis, `-(psi[t] @ s[t])[0] >= d` for a -R cone), and use the
distance the prompt gives, or state the one you choose. Convex constraints hold only at nodes, so
a cone does not stop the coast into the window from cutting across. The runner's
`docks_at_end_not_early` check fails when the chaser reaches the target early. Burns are
impulsive, so a docking trajectory is already at the target at step `n_time - 2` (one burn cannot
zero both position and velocity); any "not yet at the target" requirement must end by step
`n_time - 3`.

### Non-convex example

```python
# Keep-out sphere of radius 20 m: h > 0 (violated) when inside
{
    "type": "non-convex",
    "label": "keep_out_20m",
    "trigger_condition": {"type": "always"},
    "row_func": lambda z_row, psi_row: 20.0 - jnp.sqrt(jnp.sum((psi_row @ z_row[:self.nx])[:3] ** 2) + 1e-8),
}
```

`row_func` rules: use `jnp` (it is differentiated with JAX), `z_row = [state (6) | action (3)]`,
`psi_row @ z_row[:self.nx]` is the RTN state, add `1e-8` inside `jnp.sqrt`, positive = violated.

### Non-convex constraints are also enforced between nodes

Constraints act at the nodes, and the chaser coasts between them, so on its own a keep-out lets the
trajectory cut through the zone between two nodes. So that trajectories and plots do not do that,
the runtime also enforces **every non-convex `row_func` constraint along the coast between nodes**
(softly, as a best effort; pass/fail is judged at the nodes): it evaluates your `row_func` at
49 points on each coast (the state after the node's burn, propagated with no thrust) and keeps the
worst point satisfied, on the constraint's own trigger window. This works for any shape (spheres,
boxes, zones off the target, outside a cone) and needs nothing from you. The action part of
`z_row` is zero on coast points. Opt out for a constraint that only makes sense at nodes with
`"coast": False` in its dict.

The run summary prints `also enforced between nodes (...)`, and the report gets an informational
check `<label>_between_nodes` (see "Automatic checks"). A coast is enforced when the constraint is active
at both of its nodes. A scenario that must enter a keep-out zone (for example docking at the
target) needs the keep-out's trigger window to end before that final approach.

### Trigger conditions

```python
"always" / True / None            # every step (default)
"never" / False
{"type": "time_window_idx", "start": int, "end": int, "end_inclusive": bool}
{"type": "time_window_sec", "start_sec": float, "end_sec": float, "end_inclusive": bool}
{"type": "indices", "indices": [0, 5, 10]}
lambda time: self.n_time // 3 < time < 2 * self.n_time // 3   # callable; args matched by name:
#   t / time / time_idx / i / row_idx, time_sec, n_time / n_rows, tvec_sec, z_ref (non-convex only)
```

For convex constraints `t` runs over `0..n_time-1`; for non-convex over the `n_time-1` rows.

## Validation

`run_all_validations(ctx)` returns a list of checks; the runner derives PASS/FAIL from them.

`ctx` (numpy, physical units): `pos` (n,3) RTN position [m], `vel` (n,3) RTN velocity [m/s],
`rtn` (n,6), `s` (n,6) ROE state, `a` (n,3) actions, `tvec_sec` (n,), `n_time`, `params`.
The coast between nodes, sampled 50 times per interval: `coast_t`, `coast_pos`, `coast_vel`
(samples `50*k .. 50*(k+1)` are the coast from node `k` to `k+1`), useful for plots and for
reporting how the trajectory behaves between nodes.

`code/validation_tools.py` (importable as `validation_tools`):
- `threshold_check(name, values, limit, kind="max"|"min", tol, active=None, units="", informational=False)`
  checks `values <= limit + tol` (or `>= limit - tol`) over the active steps and reports the worst step.
- `make_check(name, passed, value=None, limit=None, tol=None, worst_index=None, units="", detail="", informational=False)`
  for any other rule.

Check the same quantity the constraint constrains, over the same steps, with an explicit
unit-appropriate tolerance (never exact equality). Judge the requirement at the nodes; a check on
coast samples should be `informational=True` (reported, not counted in PASS/FAIL).

### Automatic checks

The runner adds these to your checks:

| Check | When | Counts toward PASS/FAIL | Outside its limit when |
|-------|------|-------------------------|------------------------|
| `<label>_between_nodes` | each non-convex constraint (unless `"coast": False`) | no, informational | the largest `row_func` value on the coasts inside its window is above the candidate's `"tol"` (default `1e-3`, in the row_func's units) |
| `scenario_keep_out` | every scenario (unless the scenario-wide keep-out is disabled) | yes | the chaser is closer than `scenario_koz_radius_m` to the target at a node up to `scenario_koz_until_frac` of the trajectory |
| `docks_at_end_not_early` | the final state is at the target | yes | the chaser is within 1 cm of the target at any node before the last two, i.e. it docked early and waited; the detail names the constraints that were active mostly while it waited |

If the prompt really asks the chaser to arrive early and stay docked, set
`"allow_early_docking": true` in `case_params.json` and say so in your summary.

## Plots

The standard figures are produced automatically from the final trajectory: the R–T and T–N planes
(trajectory, burns, start / end / target, your constraint geometry), range to target, relative speed,
impulsive maneuvers, RTN position and velocity, and, under "Solver diagnostics", the 3D trajectory and
states by SCP iteration, fuel by iteration and slack diagnostics. Time axes are in target orbits.

`get_plot_config(tvec_sec, params)` returns `{"dashboard": {...}, "constraint_specific": {...}}`.
`"constraint_specific"` is passed unchanged to your `plot_constraint_visuals` as `cfg`. `"dashboard"`
describes your constraints' geometry once, and the standard figures draw it in the right places:

| Key | Entries | Drawn on |
|-----|---------|----------|
| `regions` | `{"kind": "keep_out" \| "keep_in" \| "waypoint", "center": [R, T, N], "radius": r_m, "label": "...", "window": [i0, i1]}` (`"at": k` for a waypoint's node); `{"kind": "cone", "axis": "-T", "half_angle_deg": a, "extent": d_m, "window": [i0, i1], "label": "..."}` (the axis is the side of the target the cone opens toward: `"+T"`, `"-T"`, `"+R"`, `"-R"`, `"+N"`, `"-N"`); `{"kind": "halfspace", "normal": "-T", "offset": d_m, "label": "..."}` (forbidden where `normal · r < offset`) | the position planes; a keep-out or keep-in centred on the target also on range to target |
| `limits` | `{"metric": "range" \| "speed" \| "burn", "value": v, "kind": "min" \| "max", "label": "...", "window": [i0, i1]}`; range in m, speed and burn in m/s (drawn in mm/s) | the matching metric plot, as a dashed line over its window |
| `windows` | `{"start": i0, "end": i1, "label": "..."}` | shaded on every time plot |
| `include_slack_debug` | `True` / `False` | the slack and penalty diagnostics figure |

Windows are node indices, inclusive; derive numbers from `p` so figures follow the parameters.
Colors are not configurable: every figure uses the roles in `runtime_rpod/Plotting/style.py`. The runtime's
scenario-wide keep-out is drawn on the range plot by itself.

`plot_constraint_visuals(ctx, figs_dir, cfg)` adds figures for your constraints: plot the metric the
validator checks, with its limit and active window. Use the shared engine so they match the dashboard:
`from runtime_rpod.Plotting.figures import metric_figure`, then
`fig, ax = metric_figure(ctx.coast_t, metric_on_coast, title=..., ylabel=..., period_sec=ctx.tvec_sec[-1] / 5,
limit=..., limit_label=..., window=(t0_sec, t1_sec))` and `fig.savefig(figs_dir / "<name>.png")`. For a custom
figure: `from runtime_rpod.Plotting import style as S`; `fig, ax = S.figure()`; draw with `S.TRAJECTORY`,
`S.limit_line`, `S.shade_window`, `S.KEEP_OUT` / `S.ALLOWED`, `S.RTN`; then `S.finish(ax, title, xlabel,
ylabel)` and `S.legend(ax)`. The file name becomes the figure's caption on the dashboard.

## Running

```
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> [--set key=value ...] [--tag NAME]
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> --list-params
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> --diagnose [--set key=value ...]
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> --final [--set ...] [--tag NAME]
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> --mark-final <case>/<test>
```

`--final` runs and labels that run as the scenario's final run (the one you put forward);
`--mark-final` labels an existing run instead. The label lives in `scenarios/<label>/final_run.json`;
dashboards badge the final run and link other runs to it. Never delete runs to tidy up.

`--diagnose` answers "why does this fail?" in one command: it solves the scenario with all
constraints, with none (the baseline: which checks fail without the constraints, i.e. which
constraints actually change the trajectory), with each constraint alone, with each removed, and if
needed each pair, then prints which constraint or pair is infeasible or conflicting. It writes
`diagnose.json` and changes nothing else. Use it instead of hand-written probe scripts.

It solves, validates, draws figures, writes `report.json`, `solver_log.txt` and
`trajectory.npz` (the trajectory at the nodes), and rebuilds the
dashboards, then prints the solve status, each check (worst value, limit, step) and the dashboard
path. A run takes a few minutes; run it in the foreground and wait. Runs go to
`scenarios/<label>/runs/<label>__<param_signature>/<test>/`.

Exit code: 0 = validation PASS; 1 = a check failed, no checks, or an infeasible solve;
2 = an exception (the traceback is printed and saved in `report.json` under `"errors"`).
Solver status `max_iter` / `max_w` is a warning, not a failure; the checks decide.
