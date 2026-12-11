---
name: rpod-constraint-integration
description: "Build or modify RPOD SCP constraint scenarios with explicit mode control: create new, clone and extend, edit in place, or clone variant. Use when users ask to add constraints, keep original scenarios untouched, or parameterize constraint values."
argument-hint: "Describe mode, source scenario (if any), target scenario label, constraints, active window, pass rule, plots, and which variables should be parameterized."
user-invocable: true
disable-model-invocation: false
---

# RPOD Constraint Integration

Write the constraints for an RPOD rendezvous scenario, run it, and report whether it passes.
The optimization problem, solver, figures and dashboards are provided; a scenario is the
constraints, their validation checks, their plots, and their parameters.

Read `references/SCENARIO_API.md` first: it is the complete reference for the state and frames,
the constraint format, validation, plotting and the run command. You should not need to read
the runtime code under `code/`.

## Modes
Pick exactly one before writing files:
1. **create-new**: start from `templates/`; do not copy constraints from existing scenarios.
2. **clone-and-extend**: copy a source scenario to a new label, then add or change constraints.
3. **edit-in-place**: change an existing scenario; keep its label and file names.
4. **clone-variant**: copy a source scenario to a sibling label with parameter or constraint changes.

Safety: never overwrite by default. If intent is ambiguous between new and edit, or the target
label already exists without an explicit overwrite request, ask once (or choose a new label).
For clone modes the source must be explicit and differ from the target; never modify the source.

## Parameters
- Parameterize thresholds, activation windows and geometry (radii, half-angles, directions) in
  `case_params.json`, and read them from `p` in the scenario code. Ask which to parameterize when
  the user has not said; keep anything fixed explicitly fixed.
- `case_params.json` also holds `requirement` (the user's request in one or two sentences),
  `initial_state_roe` and `default_final_state_roe`.
- **`initial_state_roe` is strict**: keep the default `[0.0, -100.0, 0.0, 0.0, 0.0, 0.0]` unless the
  user explicitly gives a different starting state. Never infer a new start from constraint
  wording, other scenarios, or values found in the code.
- **`default_final_state_roe` is looser**: the default `[0.0, 100.0, 0.0, 0.0, 0.0, 0.0]` is a
  pass-by; change it when the scenario's intent implies a different end state (for example
  `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` to dock with the target, or the start state to return to it),
  and state the value and reason in your summary.
- **Every scenario includes a scenario-wide keep-out** added by the runtime: at least 5 m from the
  target until 80% of the trajectory (`scenario_koz_radius_m`, `scenario_koz_until_frac`). Do not
  write it yourself, and **never use those parameters to implement a requested constraint**: a
  keep-out the prompt asks for (any radius or window) is your own constraint in
  `constraint_candidates`. Change the parameters only if the prompt explicitly asks to change the
  scenario-wide keep-out itself (SCENARIO_API).
- Validation uses explicit, unit-appropriate tolerances (`metric <= limit + tol`), never exact
  equality on continuous quantities. Choose a tolerance once, before seeing results; **never
  loosen a tolerance to turn a failing check into a pass**. A non-convex constraint is enforced
  softly, so if it lands just short of its limit, tighten the constraint by a small stated margin
  (for example require 2.01 mm/s to guarantee 2 mm/s) and keep the check at the requested value.

## Workflow
1. Resolve the mode and the scenario folder:
   `OCP Gen Results/rpod-constraint-integration/scenarios/<label>/` at the repository root.
2. Classify each requested constraint as convex or non-convex (SCENARIO_API: "Convex or
   non-convex") and write its mathematical form in RTN terms.
3. Write, from `templates/`: the SCP file, validation, plotting and plot-config modules,
   `case_params.json`, and a short `README.md` (requirement plus each constraint's math).
4. Run it and wait for it to finish (several minutes):
   `python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label>`
5. Read the printed summary. Every check counts toward PASS/FAIL except those marked `info`:
   your own checks and `docks_at_end_not_early` count; the automatic `*_between_nodes` values are
   informational (see SCENARIO_API "Automatic checks"). Constraints are judged at the nodes, so do
   not spend fix rounds on small excursions between nodes. Also look at the figures: a check can pass while the
   trajectory does not do what was asked (for example an approach cone that is only "satisfied"
   because the chaser already sits at the target). If a check fails or the run
   errors, fix scenario code that is wrong (validator or plot bugs, a sign or axis error in the
   constraint as written) and re-run. Do not weaken the requested constraint itself; see the
   guardrails.
6. **Stop and report instead of searching.** If the solve is still infeasible, or a check still
   fails, after two rounds of fixing your own scenario code, the requirement is probably infeasible
   or conflicting as stated. Run `run_scenario.py <label> --diagnose` once to find which constraint
   (or pair) causes it, then stop: report the diagnosis, the evidence, and the options (for example
   "a window starting at step 10 would be feasible"), without applying any of them. Do not bisect
   or sweep parameter values or windows to find something feasible unless the user asked for that.
   Parameters the user did not specify (a tolerance, a window's exact bounds) you may choose once,
   with a stated reason; do not keep retuning them to force a pass.
7. **Mark the final run**: the run you put forward as the result, passing or not. Make it with
   `run_scenario.py <label> --final` (or label an existing run with `--mark-final <case>/<test>`).
   Exactly one run is final; the dashboards badge it and link every other run to it.
8. Report: the constraint math, parameters and defaults chosen, any assumptions, the final run's
   folder, its solve status, **every** check's result as printed (including any that failed), and
   its dashboard path.

## Guardrails
1. **Do not change the physical meaning of a requested constraint to get a solve through.** If it
   conflicts with another constraint or will not converge (for example a keep-out zone against a
   terminal rendezvous), explain the conflict and the options instead of restricting its window,
   softening it, or changing its activation without the user's approval.
2. **Do not patch or edit the shared runtime** (`code/`, `templates/`) from a scenario, and do not
   monkeypatch runtime methods (scaling, solver settings, trust regions) to make a solve succeed.
   If a failure is numerical rather than caused by the constraint, report the diagnosis and the
   evidence as a runtime issue.
3. Keep scenario output under `OCP Gen Results/rpod-constraint-integration/` at the repository
   root; never inside `.claude/`. Do not `cd` elsewhere or map drive letters to shorten paths.
4. Keep the constraint, its validation check and its plot consistent: same quantity, same frame,
   same active steps, same parameters.
5. No debug `print(...)` inside constraint code unless the user asks for it.
6. **Keep the run history.** Never delete, move or overwrite run folders (`runs/...`), their
   reports, or dashboard pages, including failed or exploratory runs: they are the record of what
   was tried. Name exploratory runs with `--tag` (for example `--tag probe-wider-window`) and mark
   the one you put forward with `--final`.

## Handoff
Do not hand off until `run_scenario.py` has been run on the current version of the scenario and
that run is marked final. If it fails, report the failing check or the error from the summary,
and the likely cause. Never describe a run as passing when the runner's validation status is FAIL.

## Example requests
1. Create a new scenario with a final approach cone in the last 10 percent of the trajectory.
2. Clone scenario A into scenario B and add a mid-trajectory velocity cap between steps 25 and 55.
3. Edit the current scenario in place and change the max velocity from 0.08 m/s to 0.05 m/s.
4. Create a variant of scenario A with an updated cone half-angle and window.

## Learned rules

- (r1) For a requested early/total delta-v fraction, the convex callback may reference all self.a[k] and emit one aggregate constraint at a single index; only non-convex row_func is row-local. Let E and L sum actual early and late burn norms. Normalize the request to an allowed late share f: a minimum early share q means f = 1-q; a maximum late share q means f = q. Then write (1-f)*L <= f*E; equivalently, a minimum early share q requires q*L <= (1-q)*E. Before coding, check scalar E,L pairs at the requested fraction and on either side to catch swapped coefficients. This norm-sum comparison is not DCP. Use a convex inner approximation: obtain early burn directions d[k] from a reference trajectory, hold them fixed with norm <= 1, and replace E on the right with B = sum(d[k] @ self.a[k]). Since B <= E, (1-f)*L <= f*B guarantees the requested fraction. State that this is a sufficient inner approximation; its failure does not prove infeasibility. Do not use freely inflatable norm epigraphs for E. Validate the final trajectory's actual norm sums over the requested time windows, and run and mark final the scenario containing the fraction constraint.
- (r2) For a requirement 'whenever range rho <= R, require g <= 0', the outside escape branch must be negative outside: use min(R-rho, g) <= 0, with positive unit scaling as needed, never min(rho-R, g). Check synthetic states inside and outside the range with both satisfied and violated g before solving. A min residual alone admits violations exactly at rho=R; protect an inclusive boundary with a small stated outward activation buffer while validating the original range. When g <= 0 is convex (including cones, speed caps, corridor bounds and approach-side halfspaces), prefer a sufficient phase split over the non-smooth min: choose an enforcement node window once, enforce the exact CVXPY requirements there, and enforce range strictly outside the activation radius with a stated outward buffer at every remaining node. For speed-limited docking, screen the window's duration against the approach distance divided by the speed cap, accounting for the terminal coast and actual node times; use this planning bound to choose the window once rather than an arbitrary horizon fraction. If timing is specified by the user, preserve it and report any conflict instead. This preserves the implication without soft slack on g; do not merely omit enforcement outside the window. State that this is a sufficient restriction and its failure does not prove infeasibility; do not sweep windows. Validate g directly at every final-trajectory node with rho <= R, including the boundary, rather than reusing the disjunction residual. If enforcing through a fixed node window, independently verify that it covers every such node; a passing window-only check does not certify a range-triggered requirement.
- (r3) For range that must never increase after first entering a threshold, do not reject adjacent-node comparisons: convex callbacks may reference both self.s[k] and self.s[k+1]; only non-convex row_func is row-local. The exact norm comparison is not DCP. Use a sufficient convex inner approximation: with r[k]=(self.psi[k] @ self.s[k])[:3] and fixed unit directions d[k] from a nonzero reference position, impose cp.norm(r[k+1], 2) <= d[k] @ r[k]. Since d[k] @ r[k] <= ||r[k]||, this guarantees nonincrease. Do not introduce a positive per-node decrement for a never-increase requirement: impulsive docking requires coincident positions at the final two nodes, so such a margin makes the terminal comparison infeasible. If strict decrease is explicitly required through that pair, report the conflict rather than silently relaxing it. Hold directions fixed within each convex solve; never normalize a zero reference vector. If using a chosen approach window, verify that it starts no later than the first threshold entry. Independently validate actual consecutive range differences from the final trajectory's first entry through contact, without resetting activation on exit. State that the construction is sufficient and failure does not prove infeasibility; run and mark the scenario final.
- (r4) When translating spatial language to RTN, unqualified 'above the target' means +R (radially outward), and 'below' or 'nadir' means -R; ahead/behind mean +T/-T. Use N for explicitly cross-track or orbital-plane wording, preserving any stated side or either-side choice. Before coding, write each requested point or axis in [R,T,N] order and verify its components against the request and the API frame definitions. Derive the validation geometry from that interpretation independently of the constraint's stored coordinates; matching code and checks alone does not establish the correct axis.
- (r5) Assign each requested constraint its own temporal scope before constructing node masks: a time qualifier on one clause does not automatically apply to neighboring constraints. Enforce unqualified trajectory constraints throughout the trajectory; share a window only when the request gives them the same scope. For constraints or budgets tied to a fraction of the trajectory or an orbital/time interval, derive the active nodes from the current run's tvec_sec and actual horizon, not a presumed node count or indices copied from an example. State whether each endpoint is included and check the nodes immediately before, at and after each cutoff; for aggregate budgets, verify that the early/late masks are disjoint and cover every burn. In validation, independently reconstruct each constraint's requested scope and interval from the request and ctx.tvec_sec, rather than reusing another constraint's mask or stored window indices, and check every required node. Treat stored index bounds as derived values and verify their coverage whenever the grid changes.
- (r6) For minimum clearance from a plane with either side allowed, |n·r-b| >= h is a union of two convex halfspaces. Choose and state one fixed sign s in {-1,+1} for the requested window, and enforce s*(n·r-b) >= h with a hard CVXPY constraint instead of a soft absolute-value row_func. Respect any user-specified side; when either is allowed, choose once from the geometry or a nonzero reference and disclose this sufficient restriction. Do not sweep signs to force a pass. Independently validate the original absolute clearance at every required node. Failure of the selected branch does not prove the either-side requirement infeasible.
