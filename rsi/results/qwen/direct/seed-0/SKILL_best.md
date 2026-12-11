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

- (r1) Every run uses `python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> --final` (add `--tag NAME` for exploratory or diagnostic runs). Never type the command without `--final`, whatever the workflow step shows: a run without it is not a deliverable, even if it passes, is the first run, or you expect it to fail. The last `--final` run is the one put forward. After any change to the scenario files (including removing or rewriting a constraint that made the solver abort), the very next command is a `--final` run of the current files, before diagnosis or write-up. Before writing the report, read `scenarios/<label>/final_run.json`: confirm it exists, names the run folder you quote, and postdates your last edit; otherwise run `--final` again first. Your PASS/FAIL is the validation status of that marked run, including when it failed, when the solver returned no trajectory, or when you stopped per the stop-and-report step. Never write a report, or claim PASS, from a session that has only unmarked runs or a final run older than your last edit. Do not spend the whole session on design or write-up: get a `--final` run of a first complete version early, then refine it.
- (r2) For constraints on burns or impulses (spacing between burns, number of burns, burn timing): a burn is any impulse above the solver noise floor (about 1e-6 m/s), not above a size you pick from the burns you see in the result. Use that same low threshold in the constraint and in the validator, and report every burn it finds. A validator that only counts large burns passes while small corrective impulses sit closer than the required gap. Do not replace the spacing requirement with a surrogate (for example a per-window delta-v budget) and then verify it only with a high-threshold check. If the spacing check fails at the noise-floor threshold, treat it as a real failure.
- (r3) (r3) For a minimum time between burns (cooldown, spacing, at most one burn per window): do not encode it as a non-convex pairwise or neighbour-triggered penalty, and do not rely on SCP to sparsify the burns; the fuel-optimal start is a diffuse spray of tiny burns that such penalties do not remove. Instead choose a burn schedule explicitly: a set of nodes whose consecutive times differ by at least the required gap (plus one node of margin), and add a convex constraint forcing the impulse to exactly zero (cp.norm(self.a[t]) <= 0) at every other node. This is only a stricter way to satisfy the requirement, not a weaker one. Pick at least as many burns as the terminal state needs (each impulse supplies 3 of the 6 terminal equations, so normally 2 or more), as many as fit in the horizon if the request needs more, include an early node and a late node (the last node cannot burn usefully), and space them evenly. Put the schedule parameters (gap, node list or count) in case_params.json. Keep the validator at the noise-floor threshold from r2. If the solve is infeasible with the chosen schedule, try another schedule once before reporting.
- (r4) (r4) A solve status that means the solver aborted or failed (for example stopped_unbounded, infeasible, or an error) is not a solution: the returned iterate may violate the dynamics or miss the terminal state even when your constraint check passes. Never call this a warning or report PASS on it. Add a counted validator check that the final position and velocity match the requested end state (default_final_state_roe mapped to RTN) within a unit-appropriate tolerance, and look at the trajectory. If the status is an abort or the end-state check fails, treat it as a failed run: after at most two rounds of fixing your own constraint code (for example a badly scaled or non-smooth row_func, or a constraint that conflicts with the terminal state), follow the stop-and-report step, mark the run final, and report FAIL with the solver status. Non-converged but completed statuses (max_iter, optimal_inaccurate, converged_stagnation) are acceptable only if every counted check, including the end-state check, passes.
- (r5) For a delta-v (or other cumulative) budget stated relative to a time split ("after X%", "from X onward", "in the last quarter" versus "before X", "during the first half"): the constrained sum runs over exactly the window the request names, and the "total" in a fraction-of-total limit is the sum over the whole trajectory. "No more than F of the total spent after X" means sum(late nodes) <= F * sum(all nodes), with the late nodes being those after X; it is not sum(early nodes) <= F * total. Before writing code, restate the request as one inequality with the named window on the left, and in the validator and the report print the value of that same window (not its complement). If the requested quantity comes out as the opposite window, or the check passes with a large margin because the constraint is non-binding, re-read the request for a window inversion before reporting PASS.
- (r6) A must-hold constraint (cone, corridor, bound, speed cap) is active over the full span the request names; if the request names no span, over the whole trajectory. Never shorten or shift that window to make the problem feasible, to avoid overlapping another constraint, or to suit a node grid, and never add extra constraints of your own to compensate. When a time boundary falls between nodes, round outward so every node inside the requested span is constrained (start at the last node at or before the start time; for a keep-out that ends at a time, end it at the last node at or before that time and give the approach constraint the same boundary, with no gap node covered by neither). If the full requested window is infeasible, do not narrow it: follow the stop-and-report step, mark the run final, and report FAIL with the diagnosis. State in the report the node range each constraint covers and the request span it came from.
- (r7) Read exemptions and fixed states literally, and never create slack of your own. (a) An exemption stated as 'at the target', 'the contact burn' or 'the final node' covers only the final node, or positions at the target to within the end-state tolerance. Do not choose an exemption radius (for example a metre) so that an awkward node falls outside the rule, and do not put such a radius in case_params.json as a tuning parameter. Every other node in the stated zone is enforced and checked at the requested strictness, and the report lists any node that needed the exemption. (b) The initial state stays the default unless the user gives one, even when the request leaves the start unmentioned and a different start would make the constraint easier or the solve feasible. Never treat the start state, the end state or the horizon as a design lever. If the requirement only works from another start, do not make that change: report it as an option and mark the default-start run final. Before reporting PASS, compare case_params.json with the request line by line, and check that every deviation from the defaults was asked for by the user.
- (r8) Map direction words to RTN axes literally, before writing any constraint: 'above / below / altitude / overhead / nadir / zenith / local vertical' = radial R (above = +R, below = -R); 'ahead / behind / in front / trailing' = along-track T (+T / -T); 'out of the orbital plane / cross-track / above or below the orbital plane / either side of the plane' = normal N. Use N only when the request itself names the plane, cross-track or normal; a bare 'above the target' is radial. If the request gives an axis in parentheses, that overrides this mapping. Write the mapping (word -> axis and sign) in the README and the report, and build the constraint, the validator and the plot from that same vector. A validator that reuses your own mapping cannot catch a wrong reading, so before reporting PASS re-read each directional phrase in the request and confirm the printed worst-case position lies on the stated side along the stated axis.
