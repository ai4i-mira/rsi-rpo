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

- (r1) A delta-v budget or share over a window of the trajectory ("at most X% of the total from the P% point on", "at least X% before", "at most V total in the first half") must be enforced in the solve, not only checked afterwards. (1) Fix the window by time fraction using tvec_sec. When a node's time equals the stated boundary exactly, put it on the side that makes the constraint stricter: for an upper cap on a window ("no more than V during the first half", "in the last quarter"), include the boundary node in the capped window (use <= for the boundary, since a burn at that instant is plausibly inside the window); for a lower bound ("at least X before") put it in the side that is not required to supply the burn. For a share of the total, put the boundary node in the late phase only if the request says "from that point onward". Never leave a burn at the boundary uncapped just because it is ambiguous; state the choice and use the same index set in constraint, validation and plot. (2) An absolute cap on a sum of burn norms over a window is convex: write it as one joint constraint on an `indices` trigger. (3) A share of the total (late <= f * total) is a difference of convex terms; make it convex by a conservative restriction: run a probe solve first (tag it), take its early-phase burn directions u_k = a_k/||a_k||, and require (1-f)*sum_late ||a_k|| <= f * sum_early u_k . a_k (a tangent underestimate of the early norms, so the exact ratio then holds). Re-linearize once from the new solution if the exact check still fails. Keep the validation check on the exact ratio at the requested limit and tolerance. Applies to any burn-budget-by-phase requirement; do not report it as unenforceable before trying this.
- (r2) (r3) Impulsive burns at nodes: the final approach needs a burn at the last pre-dock node (n_time-2) to arrive, and a docking trajectory is at the target by then. When burns are restricted to slots (a minimum gap between burns), anchor the slot grid backwards from n_time-2 (slots at n_time-2-k*stride) rather than from node 0, so the last burn is available. Any anti-early-docking standoff you add must sit at least one full burn gap before the dock and use the minimum distance necessary; never place it within the cooldown of the final burn, since the chaser then cannot both stand off and arrive. Check feasibility of the combined constraints with a quick probe before the full run, and if a self-added standoff is the conflict, move it earlier rather than dropping the requested spacing.
- (r3) (r5) When a speed (or other rate) cap applies inside a zone of radius D and the scenario ends by docking, the arrival speed at node n_time-2 is itself capped, so the approach must cross D at or below that speed. Before solving, estimate the nodes needed: K >= D / (L * dt) intervals (dt from tvec_sec, L the speed limit), plus a few spare. Check K fits in the horizon, then enforce the convex cap from node n_time-1-K-margin onward (and a convex cp.norm cap, not a disjunction) so the solver has the whole slow stretch available. If K exceeds the horizon, that is the evidence for an infeasibility report; if it fits, the solve should be tried with this window before concluding the request is infeasible.
- (r4) (r4) A conditional zone requirement of the form 'while within range D of the target, stay inside a cone/region about the target' is a disjunction (outside D OR inside the region). Do not write it as a single always-active non-convex row such as min(a, b): the kink and the origin-centred apex make the SCP solve diverge. Instead split it in time into a conservative, stronger restriction: (1) run one tagged probe solve without the zone to see roughly when the range first drops to D; (2) pick an entry node k with margin, keep the chaser outside D on nodes 0..k with a smooth non-convex keep-out (radius slightly above D), and from node k+1 onward enforce the region as a convex SOC constraint, e.g. cp.norm([R, N]) <= tan(half) * (+/-T). Because this is stricter than the request, the requested meaning is kept. Keep the validation on the exact disjunction at the requested limit and tolerance, over all nodes. Applies to any 'whenever within X' conditional geometry requirement; try it before reporting non-convergence.
