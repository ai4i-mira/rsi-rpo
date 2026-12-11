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

- (r1) A requirement that couples many steps (a delta-v share or budget over a window, a total, a per-orbit sum) is still a solver constraint; never leave it validation-only. Attach it to one trigger node (e.g. `{"type": "indices", "indices": [k]}`) and write the sums over the node sets inside the lambda, as in a per-orbit `sum(cp.norm(self.a[j]) for j in idx) <= cap`. Clear the ratio: 'late <= f*total' becomes `(1-f)*late <= f*early`; 'early >= f*total' becomes `(1-f)*early >= f*late`. If a side is concave and CVXPY rejects it (DCP), replace each norm on that side by the linear lower bound `g_j @ a[j]`, where `g_j` is the unit burn direction of the previous or min-fuel solution at node j. This is a sufficient condition, so meeting it guarantees the requested rule at the requested value. Re-run, and report a failed check only after this constraint is in the solve. Check the result with the same sums in validation.
- (r2) Map a fraction f of the trajectory to node f*(n_time-1) (times run from node 0 to node n_time-1), never f*n_time or n//k. A window 'first X%' or 'until f' covers every node whose time is <= f*T, including the node exactly at the boundary. For budgets, caps and no-burn windows that is the safe side: include the boundary node, and for a no-burn window also the node just before its start, because a burn at node k acts from the time of node k. Give the validator the same node set, then also sum the budget over the node set one past the window end as a sanity read; if that extra node carries a burn, your window is too short. State the node range you used in the README and summary.
- (r3) A distance or range in the request ('close from about X m', 'within X m', 'after reaching X m') defines where a constraint applies, not where the trajectory starts. Keep `initial_state_roe` at the default unless the request explicitly says the chaser starts at a given state, and do not edit it to match a number in the wording. Express the stretch as a trigger instead: nodes where range <= X (or the window from the first node that reaches X to the end), using a non-trivial window for the constraint and the validator alike. Only a start the user states outright ('start at ...', 'begin at ...') changes `initial_state_roe`; then state that in the summary.
- (r4) 'Either side' / 'on either side of a plane or axis' means the chaser may pick a side; it does not require both. Do not write |x| >= d as one non-convex row whose reference sits at x = 0 (zero gradient, the solve stalls). Split it into two one-sided convex variants (x >= d and x <= -d, same window, same validator quantity as |x| >= d), run each, and put forward a run that passes: choosing one side satisfies the request as written, so it needs no user approval. Keep the validator on |x| >= d. Only report infeasibility if both sides fail. Say in the summary which side was chosen and that the other was tried.
- (r5) When a requirement applies a convex shape (a cone about an axis, a half-space, a ball, a slab on an offset, a speed or offset cap) only 'inside X m' / 'within X m' of the target, do not write it as one non-convex row `min(X - range, cone)` or behind a trigger callable on range: the kink and the moving gate make the solve stall (max_iter / unbounded). Instead: (1) get a reference trajectory from a solve without the gated constraint; (2) find the first node k where range <= X, and start the window a node or two earlier; (3) impose the convex form (e.g. `cp.norm(lateral) <= tan(alpha) * axial`, or `cp.abs(offset) <= limit`) on the fixed window `time_window_idx` from the start to the end, with the same window in the validator; (4) close the gap before the window: on every node BEFORE the window start add a separate non-convex keep-out `(X + small margin) - range <= 0` (plain sphere, same style as any requested keep-out), so the chaser cannot enter the gate until the shape holds. Do not replace this keep-out by a convex half-space such as `T <= -(X + margin)`: it is a stricter, one-sided path and, with a speed cap, can make the first subproblem infeasible. This is a sufficient form of 'in the shape or outside X m', not a softened request, and it makes the entry node land inside the window without iteration; it matters most when the shape lies on the far side of the start state (e.g. a cone about +T when starting behind), where the chaser must travel around outside X m and a window moved earlier only makes it enter earlier. Feasibility check for a speed cap v_max: the chaser needs at least X / v_max seconds to cover the gate range, so the window (node count times node spacing) must be at least that long, with the window start node no later than `n_time - 1 - ceil(X / (v_max * dt))`; the reference entry node is the wrong guide because the reference ignores the cap, so start the window at the earlier of the two. The validator must still judge the true gate (every node with range <= X) and also check that the first gated node is >= the window start. If the first gated node is still < start (or any gated node violates the shape), move the start to a few nodes before it (no later than k2 - 2) and re-run; this fixed-point update is the method itself, not a parameter sweep, and does not count toward the two fix rounds of the stop-and-report step. Do not widen the shape to every node, since that is stricter than the request. State the final window and how it was found in the summary.
- (r6) A minimum time between any two burns ('at least D apart') is a solver constraint, never validation-only. Do not declare it inexpressible. Enforce a sufficient convex form: let g = ceil(D/dt) nodes (dt = node spacing; round up so the gap is at least D). Choose a burn schedule of allowed nodes spaced at least g apart (e.g. k0, k0+g, k0+2g, ...; for docking or a terminal burn include the final node) and constrain `self.a[j] == 0` (e.g. `cp.norm(self.a[j]) <= 0`) at every other node, using one trigger with `{"type": "indices", ...}` and a per-node lambda, or one trigger node holding all the rows. Treat this as the implementation, not as a softened request: any schedule it allows meets the rule. If the solve is infeasible, try another offset k0 for the schedule before reporting. In validation, count a burn at ANY node with norm(a) above a tiny threshold (far below the smallest meaningful burn, not a loose 'ignore small burns' level), take gaps between consecutive burn times, and compare with D using a time tolerance of less than one node spacing. Never report PASS on a gap check whose constraint is not in the solve.
- (r7) Before writing the report, make sure the run you cite is the final one: the last run of the current scenario files must be made with `run_scenario.py <label> --final` (a `--tag` alone does not mark it), or an existing run labeled with `--mark-final <case>/<test>`. After any edit to the constraint, validation or params, re-run with `--final`; do not cite an earlier run. Confirm the runner's output shows that run as final and that its solve status is not none, and quote that folder in the report. If no run produced a trajectory, say so instead of describing results.
