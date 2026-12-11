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

- (r1) A requested limit on the share of total delta-v spent in a window (e.g. 'at most X% after a point', 'at least Y% before a point') must be enforced in constraint_candidates, never left to validation alone. A sum over nodes is allowed: attach ONE convex constraint to a single node with an 'indices' trigger and sum cp.norm(self.a[i]) over all the nodes it needs. Rewrite the share as late <= c*early (c = f/(1-f)). When that is a difference of convex terms, use a convex restriction that is sufficient for the exact requested ratio, not a looser one: replace each early-window norm by its affine underestimate g_i . a_i (g_i a fixed unit vector; take the g_i from one tagged reference solve of the scenario without this constraint, a_i/||a_i|| where ||a_i|| is nonzero), so c*sum_late ||a_i|| <= sum_early g_i . a_i implies the requested ratio. Keep the validation check at the requested fraction and tolerance. Spend a stated tagged re-run on this before reporting a delta-v-share FAIL; report FAIL only if the restricted problem is infeasible or still misses.
- (r2) For a requirement of the form 'whenever / once the chaser is within X of the target, condition C holds' where C is convex on its own (a cone with apex at the target, a speed limit, an offset band) and the trajectory ends at the target, do not encode the 'within X' test inside one non-convex row such as min(C_violation, X - range). Split it into rows the solver handles: (1) choose the first node k0 of the zone once, with a stated reason (for example the node where the nominal approach crosses X, read from one tagged baseline solve without this constraint), and record it in case_params.json; (2) add C as a CONVEX constraint on the window k0..end; (3) add a convex keep-in range <= X on that same window; (4) add a plain non-convex keep-out range >= X on the nodes before k0 (end the keep-out before the final approach, per the API). This enforces exactly the requested implication at the nodes. Keep the validation check in its original conditional form (C checked at every node whose range <= X, using the actual ranges), so the check does not depend on your chosen k0, and report k0 as an assumption. Use the single min() row only if the split is infeasible after one tagged re-run.
- (r3) Whenever a constraint uses a direction (cone axis, half-space, corridor, 'behind/ahead/above'), take the component indices from the state order in SCENARIO_API (position is [R, T, N] = indices 0, 1, 2; do not assume the along-track axis is index 0) and write the mapping as a one-line comment (e.g. 'behind = -T = index 1'). In validation, do not reuse the constraint's expression or indices: compute the quantity independently from named columns (R = pos[:,0], T = pos[:,1], N = pos[:,2]) in the form the request is stated in (e.g. the angle of the position from the axis). Add one probe check with a hand-picked point that must be inside and one that must be outside (e.g. a point straight behind the target, and a point straight above it) and confirm the validator classifies both correctly before the solve. If a validator form had to change after a failure (for example angle undefined at the apex), keep the independent form for every node where it is defined.
- (r4) When a limit applies to a window given as a fraction of the trajectory (e.g. 'first half', 'before 30%', 'up to 60%', 'last quarter'), map the fraction to nodes by node time fraction idx/(n_time-1), not by n_time*f. Any node whose fraction is less than or equal to the stated one (for an 'up to/first/before' window) or greater than or equal to it (for a 'from/after/last' window) belongs to the window, so a node exactly on the boundary is INCLUDED in the limited window (it is the conservative reading; an excluded boundary node can hold a whole burn). Use the same inclusive node set in the constraint, the validation and the plot, and state the first and last node indices in the report. For windows that must be disjoint from a neighbouring window, the boundary node may be in both.
- (r5) When a keep-out is around an object given only by sizes (length, width, 'about N m across') and the request does not say which RTN axis each size lies along, do not pick one orientation and flag it afterwards. Build the keep-out from the conservative envelope: the largest stated extent along the axis it is named for (e.g. 'along the flight direction' = T), and for every axis the request leaves open, the largest stated extent on EACH of those axes (a box, or a cylinder/ball of that half-size), plus the requested clearance. Do not give the object zero thickness on any open axis. Write the axis mapping as a comment, and in validation compute the clearance independently against that same envelope. If the envelope makes the problem infeasible, report that and the orientation options rather than choosing the orientation that lets it solve.
- (r6) Read 'keep / hold / limit a quantity to V' (an offset, rate, distance or angle) as a bound on its magnitude, |X| <= V, expressed as a convex constraint (a two-sided linear band for one component, a norm for several). Use an equality X = V only when the request says 'exactly', 'equal to' or 'fixed at'. Never invent a sign or direction for an offset the request gave as a magnitude. Before the first solve, evaluate every constraint on its window at the terminal state and at the initial state (for example the docked state with zero offset and zero range): if a constraint is violated there by construction, you have probably mis-read a bound as an equality; re-read the request, use the bound reading, and state that reading as an assumption. Do not shorten the window to dodge such a conflict.
- (r7) For a requirement that fixes the chaser's position at a named moment (e.g. 'pass within X of a point at the midpoint'), derive the moment from time, not from an index: t* = fraction * (tvec_sec[-1] - tvec_sec[0]) + tvec_sec[0], and pick the node(s) whose tvec_sec is closest to t*; state t*, the node and its time in the report. In validation, do not reuse the constraint's node index or point: recompute the target point from the request words with a written mapping (behind = -T, ahead = +T, below = -R, above = +R, left/right = open: ask or use both N signs) and measure the distance at the node nearest t* from ctx.tvec_sec and ctx.pos, and also report the minimum distance to the point over the whole trajectory with its time. If the nearest-to-t* distance and the whole-trajectory minimum differ by more than the tolerance, or the time of closest approach is not t*, treat the check as FAIL and re-read the request before reporting PASS. Do not set the constraint radius equal to the limit with the validator on the same boundary: tighten the constraint radius by a small stated margin and keep the check at the requested value. Look at the plot: the trajectory must visibly pass the point at the stated time.
- (r8) For a requirement that a norm must not increase (or must not decrease) along the trajectory, e.g. 'never let the range increase', do not encode it as one always-active bilinear non-convex row such as r.rdot <= 0, and do not rescale rows to make it solve. Write it as a convex restriction between consecutive nodes: ||r_{k+1}|| <= g_k . r_k, where g_k is a fixed unit vector r_k/||r_k|| taken from one tagged reference solve of the scenario without this constraint (g_k . r_k <= ||r_k||, so the restriction implies the requested monotonicity); use the same form with the inequality reversed in role for 'must not decrease' by bounding ||r_k|| <= g_{k+1} . r_{k+1}. Attach it with an 'indices' trigger per node pair, and keep the validation check as the independent form (np.diff of the position norm <= tol at the requested tolerance). State the reference run in the report. If the solve still ends with a non-optimal status after this, report the status and the diagnosis rather than describing the trajectory as achieved.
- (r9) The run you report must be the one marked final, whatever its solve status (a non-optimal status is reported as such, not a reason to leave it unmarked). After any crash, fix or re-run, launch the corrected run with `--final` (or follow it with `--mark-final <case>/<test>`), then confirm from the runner output that exactly this run carries the final marker before writing the report. If the last run you made was not marked, mark it now. Never write the report, or say a scenario was planned or validated, while no run is marked final.
- (r10) A direction or origin word in the request ('approach from nadir / from behind / from above', 'coming in along X') describes where a constrained approach segment lies, not the starting state. Unless the user gives explicit start coordinates, keep initial_state_roe at the default and do not invent a standoff distance as a start. Express the wording as constraints on the segment it describes (a cone, half-space or corridor about that axis, active from the stated node to the end; indices from SCENARIO_API: below = -R, above = +R, behind = -T, ahead = +T), and set the final state only as the intent requires (e.g. zero for docking). Before the first solve, check that case_params.json initial_state_roe and default_final_state_roe equal the defaults or the explicit values in the request, and that the constraint rows are satisfiable from the default start. State in the report which words you treated as geometry.
