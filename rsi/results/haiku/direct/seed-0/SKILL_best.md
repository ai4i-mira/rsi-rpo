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

- (r1) A requirement that a time-window's delta-v is at most (or at least) a fraction f of the TOTAL delta-v must still be enforced in the solver; never leave it to validation only. Rewrite it as a convex sufficient condition with an absolute cap: first solve once without the share constraint (a reference run, tagged, not final) and read its total delta-v D (sum of ||a_t||). Total delta-v can only be >= D (it is the fuel-optimal minimum), so cap the window that must be small: sum of ||a_t|| over the 'late' (or 'after') nodes <= f_late * D, where f_late is the allowed share for that window (for 'at least 80% before X', f_late = 0.2 over the nodes from X on). This guarantees the ratio, because the cap is <= f_late * total. State the cap formula in the scenario code and README, and keep the validation check on the true ratio at the requested limit. If this capped solve is infeasible, report that with --diagnose; do not enlarge the cap beyond f_late * D, and do not use a budget picked without reference to D.
- (r2) When a request limits a quantity over a fraction of the trajectory (a delta-v budget, a thrust ban, a speed cap), treat the window as closed at both ends. Compute each edge as k = round(frac*(n_time-1)) and include node k, for example 'first half' is nodes 0..k inclusive and 'last quarter' is nodes k..n_time-1 inclusive. Where two windows meet at a node, apply each window's restriction at that shared node. Use the same inclusive node range in the solver constraint, the validation check and the plot. Do not exclude the boundary node to leave margin: a burn at that node counts toward the window. If a budget constraint lands exactly on its limit, tighten it by a small stated margin in the solver and keep the check at the requested value.
- (r3) Treat a solver status other than a clean `optimal` (for example `optimal_inaccurate`) as unverified: the node values may not be a consistent trajectory, so passing scenario checks do not show the run is good. Before calling such a run PASS, add validation checks (tolerance chosen once, units explicit) that the first node equals the start state, the last node equals the end state in position AND velocity (for docking, relative velocity ~0 at contact, not only range), and that the saved trajectory follows from its burns. If any of these fail, or you cannot show they hold, report the run as FAIL with the status and the evidence, mark it final, and do not describe it as passing. Do not change the start state to make a constraint easier; use the default unless the user gives an explicit state.
- (r4) A minimum time between burns (thruster cooldown, rest period) must be enforced in the solver, never left to validation only. It is pairwise, but a convex sufficient condition exists: compute g = ceil(cooldown_sec / dt) from the actual node spacing (use the real tvec so that g*dt >= cooldown), choose a burn schedule of nodes spaced at least g apart (include the first node, and the last node when the end state needs a final burn, e.g. docking), and add a convex constraint forcing a[t] = 0 at every other node (trigger on the list of those node indices). This keeps every burn pair at least the cooldown apart, so it does not soften the request. Keep the schedule in case_params.json, make the validation compare burn times pairwise against the cooldown with a burn threshold just above solver noise (chosen once, before results), and use the same node set in the solver, validation and plot. If the restricted problem is infeasible, report it with --diagnose and do not shorten the cooldown.
- (r5) (r5) Do not hand the solver a union-of-regions requirement as a single non-convex row (|x| >= c for 'either side', min(outside-range, inside-cone), and similar) when a convex branch can be chosen first. Each branch is a convex sufficient condition, so picking one satisfies the request and does not soften it. Examples: for 'at least c away from a plane on either side' enforce x >= c (or x <= -c) at the window nodes; for 'inside a cone whenever within range ρ' enforce the second-order-cone form (off-axis norm <= tan(half_angle) * axial) as a convex constraint on the nodes where the range is within ρ. Find those nodes from a tagged reference run without the constraint, then extend them to every later node, and keep the cone at all of them. Pick the branch (side, cone axis direction) that the start and end states and the reference trajectory can reach, state the choice and reason in the README and summary, and keep the validation check on the original full requirement (either side, range-or-cone) at the requested limit. Use the non-convex row only when no convex branch is feasible, and then report with --diagnose instead of tuning smoothing or margins.
- (r6) When a request leaves the extent of a constrained region or window ambiguous, model the larger one, never the one that is easiest to satisfy. (a) Geometry: if an object's dimensions are given without saying which RTN axis a dimension lies along (for example a 'width' with no stated axis), build the keep-out or keep-in as a box covering every plausible orientation (the stated axis at its full length, each unstated axis at the full dimension in all admissible axes), measure clearance from that box, and state the choice in the README and summary. For a vague margin ('a few metres'), use a value at the upper end of the plausible range, not the smallest. (b) Time windows: when a window start is given in time ('about 45 minutes before contact', 'from then on'), convert it to a node with the actual tvec and round to the EARLIER node, so the constrained stretch includes the whole requested stretch; apply the same window in solver, validation and plot. Do not shrink the region, and do not loosen any check, to make a solve easier; if the larger region is infeasible, report it with --diagnose.
- (r7) When a restriction must hold only UNTIL a time T (a keep-out until entry, 'no earlier than X before contact'), end its window at the last node with t <= T (round DOWN), and treat the node after T as free. Never round the end up to the next node 'to cover the coast': that imposes the restriction at a time the request allows to be violated, and it can make the problem infeasible or non-convergent. Validation checks and plots use the same end node; the constraint that begins at T (e.g. an approach cone) starts at the first node after the last restricted one. This is the opposite of a window START given in time, which rounds to the earlier node. Do not shift the end to chase a solve; if the exact window is infeasible, report it with --diagnose.
- (r8) In a docking scenario (final state at the target), a constraint whose bound or gradient vanishes at zero range (speed <= k*distance, r.v <= 0 rows, r/|r| terms) collapses at the final node to a single point, so the subproblem has no interior and the solver returns `stopped_unbounded`. Two cases. (a) A cone or funnel with its apex at the target (off-axis norm <= tan(half_angle) * axial distance): do NOT replace it by a constant-bound cylinder, which is looser near the target than the requested cone and fails the cone check. Enforce the true second-order-cone form on every node of the window EXCEPT the final node (last = n_time-1 is excluded; the terminal state already puts it at the apex, and the validation check on the original cone may still include it, where it holds trivially). Do not add extra shaping rows near the apex that the request does not state (linear ramps, monotone-closing rows, or any bound that forces a small non-zero distance at node last-1): they make the last steps infeasible and the solve unbounded. (b) Any other requirement whose bound vanishes at zero range (range or speed proportional to distance, range-rate): use a convex constant-bound form instead. Find the node where the chaser first enters the region from a tagged reference run without the constraint, move that start node EARLIER by a margin, and enforce the plain limit (speed <= v_max, off-axis norm <= c, or a monotone axial coordinate) on every node from there to the end, final nodes included. Check the limit is compatible with the terminal state. Validate the original requirement on the nodes actually within the region, and report that the enforced region is larger than requested. If the form is still infeasible, report it with --diagnose; do not add constraints the user did not ask for to repair a failing check.
- (r9) (r9) Docking means arriving at the target at the LAST node, not earlier. The solver is indifferent to arrival time, so when the final state is the target and nothing in the request already keeps the chaser away until the end, it may reach the target early and wait, and `docks_at_end_not_early` fails. Treat this as part of implementing 'dock', not as a constraint the user did not ask for, and fix it in the first version, not after a failed run: add a convex guard keeping the chaser out of the docked radius on every node before the last two (nodes 0..n_time-3), as a half-space on the side of the target where the start state lies (for the default start, along-track T <= -c, or -R >= c / the matching side if the approach direction is stated), with c a small clearance just above the 1 cm docked radius (e.g. 2-5 cm), chosen once. The guard must not contradict a requested approach side, cone or corridor; pick the side those use. Name it as a docking-timing guard in the README and summary, validate it, and do not set allow_early_docking unless the prompt asks to arrive early and stay. Do not report the early-docking failure as a product decision for the user to resolve. Also, when a restriction applies only once the chaser is within a range or region, the entry node of an unconstrained reference run is not the entry node of the constrained run, which can enter earlier. Do not chase it by moving a fixed start node: (a) if the restriction is feasible from the start state, enforce it from node 0; or (b) if not, choose the start node k0 once (reference entry node moved EARLIER by a margin) and add a convex guard that keeps the chaser outside the gating range at every node before k0, as a half-space or box exclusion on a side the start and reference can reach (state the branch and reason). Add a validation check that the first node within the range is >= the enforced start node, next to the check on the original requirement over the nodes actually within the range. If neither form is feasible, run --diagnose and report; do not keep shifting the start.
- (r10) When a speed cap (or any small velocity bound) applies inside a range gate and the trajectory must still travel from the gate edge to the end state, check time-feasibility before choosing the window start. Travel time needed >= gate_range / v_cap. Compute the number of nodes m = ceil(gate_range / (v_cap * dt)) with the actual node spacing dt, and choose the enforced start k0 <= (n_time-1) - m, moved EARLIER by a margin, taking the smaller of this and the reference-entry-based node (r8/r9). The chaser is then free to slow down before the gate; keep the guard that holds it outside the gate before k0, and keep the cap constant-bound on every node from k0 on. Before the solve, print the numbers (dt, m, k0) in the README and summary. Validate the original requirement on the nodes actually within the gate. If it is infeasible even with the earliest k0 the horizon allows, report it with --diagnose; do not relax the cap, the gate or the end state.
