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

- (r1) Only the run marked final is judged: the judge reads scenarios/<label>/final_run.json, so a run that was never marked yields no result no matter how well it solved, regardless of its tag, name, or recency - a run tag or name is not a mark; only --final / --mark-final writes the file. Treat 'a passing run exists' as an intermediate state, not done. Before writing the final summary, verify the mark on disk: read final_run.json and confirm it names the run you present; confirm that named run folder actually contains report.json and trajectory.npz; take the run's name, validation status and solve status for the summary from those files, not from memory. If the file is missing, names a different run, or the named run has no trajectory, the mark did not land: mark the intended run with --mark-final <case>/<test> (or re-run with --final) and read it again. Never report a pass from a run that is not marked final on disk.
- (r2) When a requested constraint is keyed on discrete firings ('each burn', 'maneuver', 'firing'), the check must apply the rule as literally read: no two firings inside the forbidden window, where a firing is any impulse above negligible solver dust (set that dust level once, before seeing results). A higher threshold for 'real' burns may only be used to report how many sub-threshold firings remain and where; it never excludes them from the pass/fail decision. If real sub-threshold firings inside the window make the literal rule violated or infeasible, report FAIL or infeasibility with the diagnosis, never PASS.
- (r3) The run you present as the result must be the run final_run.json names, and only the --final and --mark-final commands write that file: a plain run finishing with PASS is not a mark, and a run's folder name or tag - including a run created with --tag final - is not a mark. When a run you may put forward passes, make the mark the next command: --mark-final <case>/<test>, or produce the deciding run with --final so solving and marking happen in one command. After the mark, and before the final summary or stopping, read final_run.json from disk and confirm it names the run you present and that the named folder contains report.json and trajectory.npz; re-mark if a later run supersedes it. Never report - and never stop - while final_run.json names no run or a run other than the one you present.
- (r4) When a requested window's start boundary falls between grid nodes, start the constraint's and its check's window at the node on or before the boundary (the straddling node), never at the first node strictly after it: otherwise the segment from the boundary to the next node is inside the requested regime - where the trajectory actually enters it, e.g., crosses into a keep-out sphere - yet covered by no constraint or check, so the request is violated there while every node check passes. At a handoff between two regimes (a keep-out ending as an approach cone begins) the new regime must include the straddling node so the two windows share it. A convex shape the trajectory enters mid-coast (a cone or corridor at a window edge) must be written as a row_func, because convex constraints act only at the nodes while the runtime enforces row_func coasts; the counted check must span the same window as the constraint.
- (r5) When a requested constraint splits accumulated delta-v at a time fraction ('no more than X in the first half', 'no more than X after the midpoint') and that fraction lands exactly on a grid node, charge that node's burns to the side the limit applies to (the restricted side) - 'in the first half' counts them in the first half, 'after the midpoint' counts them in the second half; the assignment follows which side carries the limit, not a fixed after/before convention. Use that assignment in the constraint, the check and the summary - never the side that helps feasibility, which lets the solver park the boundary burn on the free side, making the check pass while the requested rule is violated. If the conservative reading binds, move the boundary burn one node to the free side in the design, not in the reading.
- (r6) Applies whenever the request sets a minimum time between two burns/firings/maneuvers. Never encode it as a convex budget on impulse magnitudes (pair ‖a_i‖+‖a_j‖ ≤ u_max or window sums ≤ u_max): the solver splits one impulse across adjacent nodes at near-zero fuel cost, leaving the budget satisfied while the rule is violated. Enforce the literal rule as a non-convex candidate in the full-trajectory func/jac form (a row_func sees only its own node and cannot couple two nodes): for each node t, h_t = max over j in the forbidden window of (min(‖a_t‖, ‖a_j‖) − d) ≤ 0, which allows at most one non-negligible firing per window and charges both pieces of any split. Set d just above the solver's measured impulse noise floor (largest spurious impulse from a constraint-free baseline solve) and use that same floor as the firing definition in the check; never set the firing threshold at an assumed 'maneuver size', and never raise it to make a surviving adjacent firing disappear.
- (r7) Applies whenever a requested limit is enforced softly (a non-convex constraint) or a rule is keyed on impulses being negligible (firing, no-burn, minimum-gap floors). All slack the solver needs belongs on the enforced side of the constraint, never in the check: enforce the requested value with a small stated margin (stricter than the request) and check the literal requested value with only a tiny floating-point tolerance. A check tolerance that is a significant fraction of the limit, or a dust floor high enough to hide non-negligible micro-impulses, silently relaxes the request: the solver fills the slack, your check passes, and a literal reading of the trajectory fails. In particular, set a firing floor at the solver's numerical-noise level - the smallest impulses a converged solve leaves, orders of magnitude below any real burn - never at a baseline solve's largest micro-impulse (that is the solver's impulse spreading, not noise) and never at an assumed maneuver size; after the final run verify that forbidden-window impulses sit at that noise level, and if the solver has pushed up to the floor, the literal rule is violated: report FAIL with the diagnosis, never PASS.
