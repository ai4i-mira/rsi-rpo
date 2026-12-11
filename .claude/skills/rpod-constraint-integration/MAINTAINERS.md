# Maintainer notes (not needed to write a scenario)

Scenario authors (and agents using the skill) need only `SKILL.md` and
`references/SCENARIO_API.md`. This file covers the runtime and dashboards.

## Layout

```
.claude/skills/rpod-constraint-integration/
|- SKILL.md, references/SCENARIO_API.md     what the agent reads
|- templates/                               starting point for each scenario file
|- explore_scenario.ipynb                   interactive runs for people
|- code/run_scenario.py                     solve -> validate -> plots -> report -> dashboards
|- code/validation_tools.py                 check format helpers for validators
|- code/dashboard_generator.py              HTML dashboards
|- code/runtime_rpod/Optimization/SCP/
   |- scenario_base.py                      ScenarioSCP: the shared SCP problem
   |- run_generated_scp_code.py             loads a scenario class and solves
   |- optimization_SCVX.py, scvx.py, ...    solver

OCP Gen Results/rpod-constraint-integration/          (at the repository root)
|- scenarios/<label>/                        scenario sources + case_params.json + README.md
|  |- runs/<label>__<param_signature>/<test>/   case_params.json, report.json, solver_log.txt, trajectory.npz, figs/
|- dashboards/master_dashboard.html
|- dashboards/_pages/scenarios/<label>.html  runs of one scenario
|- dashboards/scenarios/<key>/dashboard.html one run
|- scenario_manifest.json
```

## report.json (written by run_scenario.py)

`constraint_label`, `solve_status`, `solver {status, iterations, log}`, `parameters`,
`validation {<check>: bool, all_pass, status}` (the shape the dashboards read), `checks` (list of
check dicts from `validation_tools`), `trajectory` (`"trajectory.npz"`, or null without a trajectory),
`run {case, test, tag}`, `errors` (tracebacks and warnings).
Validation status: PASS, FAIL, NO_CHECKS, or ERROR.

## trajectory.npz (written by run_scenario.py)

The iterate the checks ran on, at the nodes (`save_trajectory`): `t_sec` (n,) node times [s], `roe` (n, 6)
[m], `rtn` (n, 6) RTN position and velocity [m, m/s], `dv_rtn` (n, 3) impulsive delta-v at each node, RTN
[m/s], `oe_chief0` (6,) chief orbital elements at t = 0 [m, rad], `format` (currently 1). Written whenever
the solve returns a trajectory, so tools outside the runtime can evaluate a run without re-solving it.

## Run naming
- No timestamps in names. The same parameters always map to the same `<label>__<param_signature>`
  folder (state vectors are included only when they differ from the defaults); long signatures
  become `params-<sha1[:10]>`.
- `--tag NAME` names the test folder (deduplicated with `-2`, `-3`, ...); otherwise tests are
  numbered `1`, `2`, `3`, ...
- On Windows, case and tag names are shortened (slug + hash) so figure paths stay under 240
  characters, reserving 16 characters for the test name so all runs of a case share a folder.

## Dashboard policy
1. The master dashboard lists scenarios (one row each), not families; front-page grouping is by
   scenario label (`constraint_label` / parent case).
2. Each scenario row shows the number of runs tested and solve / validation pass-fail totals.
3. Scenario pages list runs by run tag (or auto-number), with parameters, solve / validation /
   overall status and a link to the run dashboard.
4. Solve status mapping: `max_w` and `max_iter` are WARN, not FAIL (expected SCP terminations for
   soft non-convex problems; validation decides). Only `INFEASIBLE` and explicit `FAIL` are FAIL.
5. If a run's `figs/` has PNGs, its dashboard must show a Figures section with them.
6. `_dashboard_key()` compacts dashboard folder names (slug + hash) against the actual repository
   root length so `<root>/dashboards/scenarios/<key>/dashboard.html` stays under 260 characters.
7. Scenario descriptions come from `README.md`, else `case_params.json` `requirement`, else the
   markdown cells of a legacy per-scenario notebook.

## Figures and run pages
- `runtime_rpod/Plotting/figures.py` is the figure engine: `RunFigures` takes the final iterate, the
  smooth coast between nodes (from `propagate_ct`) and the scenario's overlays, and draws the planes
  (`dashboard_plane_rt/tn.png`), range, speed, burns and RTN components (`dashboard_range/speed/burns/
  components.png`). `metric_figure()` is the same look for one metric over time, for scenario figures.
  `dashboard_runner.render_standard_dashboard` calls it, then the iteration plotters
  (`RPOD_plotter_scp_iterations`, `debug_plotting`) for the convergence figures (`dashboard_iter_3d`,
  `dashboard_iter_subplots`, `dashboard_fuel_iterations`, `dashboard_slack_debug`).
- Overlays come from the scenario's plot_config `"dashboard"` entry as `regions`, `limits`, `windows`
  (see SCENARIO_API). The older keys (`show_koz`/`koz_radius`, `show_gate`/`r_gate`, `show_cone`/`cone_*`,
  `time_annotations`, `horizontal_lines`, `plot_time_lines`) are translated by `_translate_legacy`, so
  scenarios written against them still draw. `pretty_plotting.py` and `RPOD_plotter.plot_pretty_dashboard`
  are no longer used by the runner (kept for notebooks).
- `runtime_rpod/Plotting/style.py` owns the look: white axes, light grid, left and bottom spines, one
  solid blue trajectory (`#1f5fa8`), burns as open circles, dark start / end markers and a black target
  star labelled in place, keep-out red (`#c0392b`, also the limit color), allowed regions green
  (`#2a9d78`), windows grey, time in orbits, frameless legends. `style.apply()` sets rcParams; the runner
  calls it. Helpers: `figure`, `finish`, `plane`, the markers, `label_point` / `label_region`,
  `limit_line(span=...)`, `shade_window`, `legend`. Scenario plot configs cannot set colors
  (`STYLE_OWNED_KEYS` in run_scenario.py).
- Run pages group figures by `RUN_FIGURE_GROUPS` in dashboard_generator.py (scenario figures,
  trajectory, metrics, solver diagnostics), in the listed order; a new standard figure needs an entry
  there to get a readable caption. The older file names stay listed so earlier runs still render.
  Figures open full size in a `<dialog>` on click.
- Markdown (README.md) renders with mistune when available (tables, lists, code), else a simple
  fallback; `$...$` / `$$...$$` math is protected from markdown and rendered by MathJax (the single
  `MATHJAX` snippet; `(` and `[` are never delimiters, code is skipped).

## Non-convex constraints between nodes (coast constraints)
- `ScenarioSCP._add_coast_constraints` gives every non-convex `row_func` candidate a second
  constraint `<label>__coast`: row k is the worst value of the row_func over 49 coast samples from
  node k (x = Phi(tau) (s_k + B_k a_k), zero action), linearized through that sample and handled by
  the standard non-convex machinery (slack, penalty, trigger mask). Geometry (Phi, psi, B per
  sample) matches `NonConvexOCP.propagate_ct(n=50)` exactly and is cached per horizon/orbit.
- This replaced ellipsoid-only auto passive safety: agents' box keep-outs and off-target debris
  zones cut through between nodes because only target-centred ellipsoids were covered.
  `"coast": False` on a candidate opts out.
- The coast from node k to k+1 is constrained only when the constraint's trigger is active at both
  nodes, so a window edge (a keep-out ending where a docking approach begins) stays free.
- run_scenario.py adds `<label>_between_nodes` checks by evaluating the same coast function on the
  final trajectory and records `between_nodes` in report.json. Tolerance: the candidate's `"tol"`
  (row_func units), default `COAST_TOL_DEFAULT` = 1e-3 (suits meters, too loose for m/s).
- These checks are `informational` (`make_check(..., informational=True)`): printed as `info`,
  shown as INFO on dashboards, never counted by `classify`. Coast enforcement exists so
  trajectories and plots do not cut through zones; the requirement itself is judged at the nodes.
  Agents otherwise spent many fix rounds on millimetre excursions between nodes.

## Scenario-wide keep-out
- `ScenarioSCP.scenario_requirements(p)` adds a built-in non-convex candidate `scenario_keep_out` to
  every scenario after its own `constraint_candidates`: `||r|| >= scenario_koz_radius_m` (default 5,
  enforced +1 cm because it is soft) for steps with time fraction <= `scenario_koz_until_frac`
  (default 0.8). Radius 0 disables it. It is also enforced between nodes like any row_func.
- It lives outside `constraint_candidates`, so `--diagnose` variants (which filter the scenario's
  candidates) always keep it, and `constraint_labels` lists only the scenario's own constraints.
- `run_scenario.scenario_checks` adds the counted check `scenario_keep_out` (nodes, tol 1 mm).
- Purpose: no scenario flies through the target, and docking cannot happen before the last 20%,
  which removes most "dock early and park" solutions (the early-docking check covers the rest).

## Early docking
- `docking_checks` adds `docks_at_end_not_early` when the final state is at the target: it fails if
  the chaser is within `DOCKED_RADIUS_M` (1 cm) of the target at any node before the last two.
  Waiting at the target trivially satisfies every constraint active meanwhile (an approach cone
  with its apex at the target, a speed limit), so the approach the prompt asked for never happens.
  The detail names the constraints active mostly while docked. `"allow_early_docking": true` in
  case_params opts out.

## Subproblem solvers
- `scvx.SUBPROBLEM_SOLVERS`: CLARABEL, then ECOS, then SCS, until one returns optimal (a raise also
  falls through). The AL subproblem is bounded below, so 'unbounded' there is numerical.
- If a later subproblem fails, `solve_scvx` returns the last accepted iterate with status
  `stopped_<reason>`; the runner and dashboards treat it as a warning, like `max_iter`.
- The ellipsoidal passive-safety constraint (`NonConvexOCP._ps_step`, discrete) remains for callers
  that set `Test_RPOD.use_passive_safety / ct / safety_horizon_sec / koz_dim / ps_active`
  (e.g. true one-orbit passive safety). `solve_problem` must never switch it off after the
  subproblem is built. `_ps_step_ct` (hinge-squared quadrature) is unfinished: 27 SCP iterations and
  0.13 m residual inside a 40 m zone in testing, plus an ad-hoc `scl = 20`.

## Final run
- `run_scenario.py --final` / `--mark-final <case>/<test>` write `scenarios/<label>/final_run.json`
  (`run`, `validation`, `solve`, `marked_at`). Run pages show a Final banner or link to the final
  run; scenario pages list the final run first with a badge. `write_final_run` also keeps the
  `"final"` flag in report.json true on that run only.

## Warm start includes the scenario's convex constraints
Convex constraints are hard in every SCP subproblem, and the first subproblem can only move a
trust region away from the warm start. With a plain min-fuel warm start, keep-ins / holds far from
that path (a 50 m radial hold, closing to 30 m early) were infeasible at iteration 0, which agents
misread as physically infeasible. `ocp_cvx` now adds `ScenarioSCP.warm_start_constraints(s, a)`
(callable convex candidates re-created on the warm-start variables) and falls back to the plain
warm start if that combination is infeasible.

## Runtime invariants
- Keep trigger-condition support (`always`, index/time windows, indices, callables).
- Keep the `h(z) <= 0` sign convention for non-convex row functions and slack-penalty handling.
- `generate_scaling` gives dimensions the warm start never moves in a fallback scale (10% of the
  largest reference state magnitude, >= 1 m; actions x mean motion) instead of eps; otherwise
  goal == start collapses the trust region.
- Legacy scenario files that build the full problem themselves (pre-`ScenarioSCP`) still load:
  the loader only needs a class named `scvx_problem_setup`.
