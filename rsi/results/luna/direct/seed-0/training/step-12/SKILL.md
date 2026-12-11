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

- (r1) For a requested delta-v share, write the equivalent late_sum <= k * early_sum. Generate a tagged baseline run with the prescribed endpoints and scenario-wide keep-out if no baseline exists; obtain early-burn unit directions d_i from it (zero for zero burns) and hold them fixed. The existing convex constraint(t) callback may reference all self.a[i]: return [sum_late ||a_i|| <= k * sum_early d_i.T @ self.a[i]] at t == 0 and [] otherwise; no separate whole-trajectory hook or runtime change is needed. The projected early sum is a lower bound, so this is a convex sufficient restriction; never submit norm-versus-norm as convex, use a per-row row_func, or replace the denominator with upper-bound epigraph variables. Use the requested time boundary and independently validate the original share using actual burn norms. If this conservative restriction is infeasible, report its limitation rather than declaring the original requirement infeasible or changing its limits.
- (r2) For a requirement h(state) <= 0 whenever range <= radius, use a JAX state-dependent residual jnp.where(range <= radius, h(state), -c), with fixed c > 0 in h's units, rather than min(range_gate, h); recompute the gate from the evaluated state, including coast states, not a frozen reference trajectory. This preserves the requested activation and directs in-range linearization at h. Independently validate h at every node whose actual range <= radius, including equality, with a tolerance in h's units; do not validate the gated surrogate alone.
- (r3) When a reference, runner, or baseline appears missing, resolve references/, templates/, and code/ relative to the actual SKILL.md location rather than assuming the example installation path. Missing results directories and trajectories are generated outputs, not prerequisites: create the scenario output directory at the repository root and invoke the located runner; if a method needs baseline burn directions, generate a tagged baseline run first, preserving the prescribed endpoint states and scenario-wide keep-out. Report a missing dependency only after checking its resolved location or observing a concrete runner error.
- (r4) For a range-gated convex approach cone, use a conservative convex branch schedule instead of a discontinuous gated row_func in the solver. Generate one tagged baseline with the prescribed endpoints and keep-out; choose once an approach suffix and fixed outward unit directions d_i for preceding nodes. On the suffix impose the exact CVXPY cone; at preceding nodes impose d_i.T @ position_i >= activation_radius + a small stated positive margin. Each node is then either strictly outside activation or inside the cone, so the branches imply the original requirement without retaining its redundant gated solver residual. Parameterize and disclose the schedule and margin; do not sweep them. Independently validate the original cone at every actually in-range node, including equality, retaining all docking checks. If this restriction fails, report its conservatism rather than declaring the original requirement infeasible.
- (r5) For requested node-to-node nonincreasing range, constraint(t) may reference both self.s[t] and self.s[t+1]; the row_func interface is not a restriction on convex callbacks. Generate one tagged baseline with the prescribed endpoints and keep-out, and fix unit directions d_t from its RTN positions (choose and disclose a unit direction at zero range). For each required pair impose cp.norm(r_{t+1}, 2) <= d_t @ r_t, where r_i = (self.psi[i] @ self.s[i])[:3]. This convex sufficient restriction implies ||r_{t+1}|| <= ||r_t||; a shrinking upper envelope does not. For activation after entering a range threshold, choose once a baseline-derived suffix, enforce these pairs throughout that suffix, and keep earlier nodes outside the threshold using fixed-direction halfspaces with a stated positive margin. Independently validate actual consecutive range differences, activating from the first actual threshold entry including equality. Preserve any separate average-rate requirement. If the restriction fails, report its conservatism rather than claiming the requested condition is infeasible or unsupported; do not sweep directions or schedules.
- (r6) When adding a no-early-arrival standoff for docking, read the early-docking distance and exempt terminal nodes from SCENARIO_API. Generate one tagged baseline with the prescribed endpoints and keep-out; fix outward unit directions d_i from its preterminal RTN positions (choose and disclose a unit direction at zero range). At every early-docking check node impose the convex halfspace d_i.T @ ((self.psi[i] @ self.s[i])[:3]) >= early_docking_distance + a stated positive margin, rather than a soft norm lower bound whose gradient vanishes at the target. End these constraints before the exempt terminal nodes. Independently validate actual unsmoothed range over all early-docking check nodes with unchanged tolerances, retaining docks_at_end_not_early. If this sufficient restriction fails, report its conservatism rather than declaring docking infeasible; do not sweep directions or schedules.
- (r7) Before implementing a request, independently translate each clause into a physical quantity, SI value, relation (equality or bound), and activation condition. Audit this translation against the user's wording before sharing parameters between constraints and checks: convert both numerator and denominator of rate units; derive orbit and fractional windows from the actual tvec_sec horizon rather than an assumed node count; set the terminal state to a requested destination rather than retaining a default and checking only a lower bound. Validate the resulting trajectory against these original physical requirements, including endpoint error and window boundary nodes; agreement between code and validator alone is insufficient.
- (r8) When a request specifies separation in a direction, constrain the signed RTN projection, not total range: for unit direction u and minimum separation d, impose u.T @ position >= d as a convex halfspace (behind uses -T, ahead +T, below -R, above +R). Independently validate that signed projection at every requested active node, including window boundaries; a range check cannot certify the side. Use unsigned distance only when the wording permits either side or asks for distance from the target, plane, or axis.
- (r9) For a minimum interval between burns, a fixed set of eligible impulse nodes is a convex sufficient restriction: choose and disclose one schedule using actual tvec_sec, with every consecutive eligible time separated by at least the requested interval, and impose self.a[t] == 0 elsewhere through constraint(t). Account for endpoint maneuvers when choosing the schedule; for docking, anchor it at the terminal burn rather than blindly starting a regular grid at node zero. Run the scenario instead of rejecting the requirement because row_func sees only one row. Independently validate intervals between actual nonzero burns with a stated detection threshold, retaining endpoint and no-early-docking checks. If this schedule fails, report its conservatism rather than declaring the original requirement infeasible; do not sweep schedules or relax the interval.
