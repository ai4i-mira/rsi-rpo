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

- (r1) For a maximum late delta-v share or minimum early share, sums of action norms on both sides are generally non-convex; algebraic rearrangement does not make them DCP. Before choosing a conservative burn schedule, check its compatibility with the terminal state and no-early-docking requirement: a zero-action tail ending at the docked state forces arrival before that tail. Do not automatically replace a share bound by prohibiting all late burns; retain terminal maneuver opportunities when needed, and check any cooldown schedule against them using physical burn times. A stronger schedule is usable only when compatible with the required approach; its failure does not establish infeasibility of the original requirement. Derive share windows from elapsed physical time and the request's boundary wording, include every action including the terminal action, and validate the original share using actual action norms with an explicit zero-total policy; never count inflated norm epigraphs as actual fuel. Leave requested burn windows, per-burn caps and absolute delta-v budgets unchanged.
- (r2) Before coding each requested constraint, independently derive its SI threshold, signed RTN geometry, inequality versus equality, and activation predicate from the user's words; audit both constraint and validator against that derivation, not just against each other. A signed behind/ahead bound is not a range bound; an offset cap is not a nonzero offset equality. Convert both numerator and denominator of rate units. Preserve range-triggered activation using actual range in validation, rather than substituting a terminal time window, and do not identify a waypoint with a later pass-by event without evidence. Resolve ambiguous axes explicitly before fixing waypoint coordinates. Report PASS only after this semantic audit as well as the numerical checks.
- (r3) For a keep-in cone with unit axis u and half-angle alpha < pi/2, use the hard convex form cp.norm(r - u*(u @ r)) <= tan(alpha)*(u @ r), where r = (self.psi[t] @ self.s[t])[:3], on prescribed active nodes; do not linearize the cone norm in row_func. For a range-triggered cone, use an endpoint-compatible reference (r5) to choose once at every node either this hard cone or d[t] @ r >= trigger_range + margin, with fixed numeric unit d[t] from that reference and a stated positive distance margin larger than the range-validation tolerance. The latter guarantees uncapped nodes remain outside the trigger, unlike a reference-derived activation window alone. Cover all nodes including terminal, check compatibility with endpoints and keep-out, and state the stronger restriction. A whole-trajectory cone is usable only when compatible with those constraints. Validate the original cone on actual solved ranges, including the trigger boundary; treat the apex as inside the cone. Preserve requested activation and runtime tolerances; failure of a sufficient construction does not prove the conditional requirement infeasible.
- (r4) For a late delta-v share bound q with 0 < q < 1, a conservative convex construction is sum_late(cp.norm(self.a[k], 2)) <= q/(1-q) * sum_early(d[k] @ self.a[k]), using fixed numeric vectors with ||d[k]|| <= 1, chosen once from an endpoint-compatible reference's early burn directions. Each projection lower-bounds the actual early norm, so this enforces the original share without inflated epigraphs or forbidding terminal burns. A convex callback may reference actions across nodes; emit the aggregate inequality once. Confirm DCP before solving and validate the original ratio from actual action norms. State the stronger restriction; failure of this sufficient construction does not prove the requested share infeasible. Leave absolute budgets, per-burn limits and requested burn windows unchanged.
- (r5) When a formulation needs a chosen burn calendar, maneuver phase/window, or reference burn directions that the user did not specify, first run a tagged endpoint-compatible reference with the fixed requested constraints that can already be expressed. Use its physical times and dynamics to check the proposed construction before fixing it: a natural-motion revolution needs a full relative-motion period, and docking needs terminal maneuver opportunities. Generate required reference directions from that run rather than asking the user to supply them or stopping before solving. These reference solves are construction work, not permission to sweep requested limits or retune chosen parameters; preserve the user's timing bounds and validate the original requirement on the final marked run. Failure of a discretionary sufficient construction alone is not evidence that the requested problem is infeasible.
- (r6) For node-to-node range decrease, a convex callback may reference both self.s[t] and self.s[t+1]; the row_func interface does not limit convex callbacks to one state. A sufficient convex construction is cp.norm(r_next) <= u[t] @ r_now - delta, with fixed numeric unit directions u[t] taken separately at each node from an endpoint-compatible reference (r5), not one initial direction imposed throughout. Use delta=0 for nonincrease; for strict decrease choose and state a small positive margin before solving. Apply any stronger activation only after checking compatibility with the reference, endpoints and keep-out. Validate the original range differences from first threshold entry through contact, including later exits; do not replace the range trigger with a time window. Failure of this sufficient construction does not establish infeasibility of the requested condition.
- (r7) For a range-triggered speed cap, do not rely solely on a jnp.where residual with a constant inactive branch: it is discontinuous at entry and enforced with slack. A sufficient hard convex construction can use an endpoint-compatible reference (r5) to choose once, for every node, either cp.norm((self.psi[t] @ self.s[t])[3:6]) <= vmax or u[t] @ (self.psi[t] @ self.s[t])[:3] >= trigger_range + margin, with fixed numeric unit u[t] from that reference and a positive stated distance margin larger than the validation tolerance. The latter guarantees that uncapped nodes remain outside the trigger; cover every node, including the terminal node. Check compatibility with endpoints, keep-out and available maneuver time before adopting this stronger construction, and state it. Validate the original speed cap wherever actual solved range is within the requested threshold, including its boundary; never substitute a reference-derived time window alone. Preserve requested limits and runtime tolerances; failure of this sufficient construction does not prove the original conditional requirement infeasible.
- (r8) Before accepting any final trajectory, independently replay its saved burns from the prescribed initial state using the runtime's existing dynamics, physical node times, and impulse convention, without resetting to optimized states at each node. Check replayed versus saved node positions and velocities and the terminal state with explicit unit-appropriate tolerances fixed before inspecting results. Add a non-informational dynamics-consistency check in scenario validation; a failed or unavailable replay prevents a PASS even when constraint checks pass. Report solver status separately: a nonoptimal status alone neither proves nor disproves physical feasibility. Do not alter runtime dynamics or tolerances, or substitute the replay for the saved result to conceal a mismatch.
- (r9) When rearranging a share bound or expressing monotonic closure in a signed coordinate, verify the resulting inequality with simple numeric satisfying and violating examples derived independently from the request before solving; audit the validator separately. For nonnegative early and late effort E,L, E/(E+L) >= p implies L <= (1-p)/p * E for 0<p<1 (use the complement of p as the late-share bound in r4). For positive approach depth d that reaches zero at docking, nonincreasing depth requires d[t+1] <= d[t]; telescope the inequality to check compatibility with the approach-start bound and terminal state. Correct algebra or sign errors before attributing a failed solve to infeasibility; keep requested limits, windows and tolerances unchanged.
- (r10) When docking must occur only at the end, account for the runtime's last-two-node docking convention before adding clearance or choosing a burn calendar. On nodes checked by docks_at_end_not_early, prefer a hard convex clearance u[t] @ r[t] >= epsilon with fixed numeric unit directions from an endpoint-compatible reference (r5) and a stated epsilon above the docking threshold plus validation tolerance; use the signed approach axis when prescribed. Check compatibility with the requested geometry, speed limits and burn opportunities. Do not impose positive clearance on either of the last two docking nodes. Validate actual range independently over every earlier node. If the request explicitly requires clearance at a structurally docked node, report the conflict rather than silently shortening its window. Failure of a chosen sufficient construction does not establish infeasibility of the request.
