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

- (r1) A result exists only once a run is marked final; a run's name, tag, folder called `final`, or being the latest or passing run never marks it. Make marking part of every solve: run every solve that could be your result with `run_scenario.py <label> --final` (a newer `--final` run takes over the mark), so a mark exists even if you stop early, hit a failure or run out of budget. This applies to failed and infeasible runs too: mark the best attempt rather than leaving none. Exploratory `--tag` runs do not carry the mark; after any of them, or after any re-run, re-mark the run you are putting forward with `--mark-final <case>/<test>`. Before writing any summary, read `scenarios/<label>/final_run.json` and check that its `run` field equals the folder you will quote; if it is missing or differs, fix that first. Quote the marked folder. Never write 'done' or 'PASS' before this check succeeds.
- (r2) When a constraint is about WHEN thrusters fire (minimum gap between burns, firing only inside or outside windows, no firing in a phase), treat every impulse above solver noise as a firing. Do not invent a larger 'burn floor' parameter (such as a fraction of a mm/s) below which impulses are ignored: small impulses the solver likes to leave behind are real firings to an independent check. Use a floor no larger than about 1e-6 m/s, or better, formulate the constraint so that nodes in a forbidden slot are forced to a zero action (or, for spacing, so that at most one node per spacing window can have a nonzero action) instead of relying on a magnitude threshold. Make the validator count burns with the same tiny floor, and report the minimum gap measured over all nonzero impulses. Convert the required time to nodes with the actual node step, rounding up to a whole number of nodes, so that gaps are never shorter than requested on the discrete grid.
- (r3) When a constraint is restricted to a phase of the trajectory (after / from / until / during a fraction of the time), include the node that falls exactly on each boundary in the restricted phase, and give the validator the same closed window. Never use a strict inequality on time to define the window (for example t > 0.5*t_f); use t >= 0.5*t_f, so a burn or state sitting on the boundary node is limited too. If the fraction lies between two nodes, include the first node at or after it for 'after/from' and the last node at or before it for 'until'. If the quantity is a share of a total (for example late delta-v as a fraction of total delta-v), do not rely on a calibrated baseline total to turn it into a cap: the optimal total changes once the constraint is applied, so also check the ratio itself on the closed window and state that window in the summary.
- (r4) Map direction words to RTN axes by orbital convention, and use the same mapping in the constraint, validator and plot. above/up/overhead/higher = +R (radial, away from Earth); below/nadir/lower/local vertical = -R; ahead/in front = +T; behind = -T; 'out of the orbital plane', 'cross-track', 'north/south of the plane' = N, and only those words mean N. Never read 'above' or 'below' as the N axis, even when the same request also mentions the orbital plane. For a request with several such words, write down each word-to-axis mapping in the README and in the summary, and before running, recompute the target point or region from the request text alone and check that it matches the constraint as coded.
- (r5) (r5) For a monotonic or one-sided requirement (range only decreases, never exceeds, never increases, stays below), do not put an allowed violation into the constraint (no per-step 'increase budget', no widened zone) and do not set the check tolerance above solver noise (about 1e-3 of the quantity's unit, in metres 1 mm). Enforce the exact requested inequality, plus a small safety margin in the safe direction (for example require each step to decrease by at least a few mm, or stay that much inside the limit), and keep the check at the requested value with only a tiny tolerance. If the margin makes the solve fail, report that as a conflict or numerical issue instead of loosening the constraint or tolerance. In the summary quote the worst measured violation of the requested inequality, even if tiny, and do not call the run passing when it is above zero beyond that tolerance.
- (r6) Get a marked solve early. As soon as the scenario files are written, run `run_scenario.py <label> --final` with the most direct faithful formulation of each requested constraint (exact requested limits, a convex form where one exists, otherwise one plain non-convex row_func or func/jac), before any separate simulation, feasibility study or hand-derived node map. Do not add bow-out bounds, smoothing tricks, extra penalty terms or several stacked non-convex rows up front; add them only after a solve has run and shows a specific shortfall. Only the runner's own solve and validation count as evidence, so never stop, report PASS or reason about feasibility from your own offline calculations. If a run ends without a trajectory, fix the error that caused it and re-run with `--final` rather than starting a new analysis. This applies to every request and does not change any requested constraint or tolerance.
- (r7) For a minimum gap between burns (cooldown, spacing) that spans several nodes (G = ceil(gap / node step) >= 3), do not use a non-convex window row over impulse norms, nor stack direction-ensemble rows. Make it convex by fixing a set of allowed firing nodes: choose nodes at least G apart, always including the first node and the final node (the terminal burn), and constrain the action at every other node to zero with a convex equality (or an indices trigger on the forbidden nodes). Any set of allowed nodes spaced >= G apart satisfies the requested gap exactly, so the requested gap is not weakened; keep the validator at the full requested gap with the tiny burn floor from r2. Pick the allowed nodes once, state them in the summary, and do not sweep alternatives. If the solve with a spacing-G comb is infeasible, report that as a conflict instead of reducing G.
- (r8) Read a requested value for an offset, speed, distance or similar magnitude as a limit (|X| <= V, or X <= V) unless the request says 'exactly', 'equal to', 'at exactly' or gives a target to hold. Phrases such as 'keep X to V', 'hold X to V', 'limit X to V', 'no more than V' are caps, not setpoints. Before coding, test your reading against the rest of the request: if an equality would be impossible at the requested end state (for example a nonzero offset required in a zone that contains the docking point, where the offset is zero), that is evidence the request means a cap, so use the cap form and state this reading in the README and summary. Offsets from an axis are measured as magnitudes (|R|, |N|, or sqrt(R^2+N^2) when the axis is the along-track axis and no single component is named). The check must use the same reading as the constraint. Do not turn an infeasibility you created by choosing the equality reading into a 'requirement conflict' report; only report a conflict after the plain cap reading is also infeasible.
- (r9) Encode only what the request states. Qualitative words such as 'straight', 'directly', 'gradually' or 'smoothly' are covered by the explicit numeric limits in the same sentence (for example a corridor or cone width); do not invent extra constraints for them, in particular none that couple node t to node t+1 or that carry a per-node margin the user never gave. Every added row is another way for the solve to end infeasible or unbounded with no trajectory. Write one constraint per stated requirement, set `default_final_state_roe` to the end state the intent implies (a docking ends at the all-zero state), and run it. If the solve ends unbounded, infeasible or without a trajectory, first remove any constraint you added beyond the request and check that the terminal state in `case_params.json` matches the intent, then re-run with `--final`, before changing anything else.
- (r10) (r10) For a requirement that couples many nodes through a ratio or share (for example at least a fraction of total delta-v spent in a window), do not build per-node non-convex rows or a norm-based func/jac: each linearized row sees only its own node's variables, so the solver cannot trade burns between nodes and stalls on the penalty cap. Write ONE global convex constraint instead (the sum-over-nodes pattern with a single row, e.g. emitted only at t == 0, as for a delta-v budget). With E = sum of ||a_t|| over the window and L = the same over the rest, share >= s means L <= c*E with c = (1-s)/s; E is convex, so replace it by its linear lower bound E >= sum_t u_t . a_t with fixed unit vectors u_t (taken once from the burn directions of the first plain solve of the other constraints, or the natural transfer direction), and require sum_{late} ||a_t|| <= c * sum_{window} u_t . a_t. This is sufficient for the requested share, so the requested value is not weakened; keep the validator on the true ratio at the closed window and the full requested share. Choose the u_t once; if that is infeasible, report it rather than sweeping.
