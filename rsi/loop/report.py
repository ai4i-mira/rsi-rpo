"""Write what the improver sees of a graded batch: this file decides how much feedback it gets.

For each run: the prompt, the judge's verdict, the type of each failed constraint and by how much it was missed,
the agent's own verdict and solve status, its final message and the code it wrote. Runs are renamed "Run 1", ...
The remaining passing runs of the batch are shown short: without the final message and the code.
Never included: prompt ids, nodes, tolerances, limits, how the judge measures, or the mapping's values.
To give more or less feedback, change FIELDS or failed_checks().
"""
import json, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "analysis"))
from _paths import RAW, run_tree  # noqa: E402

TYPE_NAMES = {"T01": "keep-out zone", "T02": "keep-in region", "T03": "waypoint", "T04": "planar bounds",
              "T05": "approach cone", "T06": "speed limit", "T07": "maneuver magnitude", "T08": "delta-v budget",
              "T09": "thrust schedule", "T10": "other constraint"}
# Our wording for grade_trajectory()'s counted checks that are not constraint types. With TYPE_NAMES, it covers all of its
# counted checks. Its scenario_keep_out check is not counted, so it never reaches the report.
COHERENCE = {"start_state": "the trajectory does not start at the requested start state",
             "dynamics": "the saved trajectory does not follow from its burns",
             "end_state": "the trajectory does not end at the requested end state",
             "control_limit": "a burn is above the per-burn limit",
             "not_parked": "the chaser reaches the target too early and waits there"}
SCENARIOS = "OCP Gen Results/rpod-constraint-integration/scenarios"
FIELDS = {"final_message": 3000, "code": 6000}  # characters kept of each; set one to 0 to leave it out
ID = re.compile(r"\b[PE]\d{2}\b")


def failed_checks(row):
    """One line per failed counted check. The margin is given; the node and the limit are not."""
    if row["outcome"] == "no_trajectory":
        return ["no trajectory to judge: " + ("the solve produced none or no run was marked final")]
    lines = []
    for c in row.get("checks", []):
        if not c.get("counted") or c.get("passed"):
            continue
        t = c["name"].split("_")[0]
        if t in TYPE_NAMES:
            lines.append(f"{t} ({TYPE_NAMES[t]}): missed by {c['value']:.3g} {c['units']}")
        else:
            lines.append(COHERENCE.get(c["name"], c["name"]))
    return lines


def _read(path, limit):
    try:
        return pathlib.Path(path).read_text(encoding="utf-8-sig", errors="replace")[:limit]
    except OSError:
        return ""


def _code(batch, run):
    """The agent's constraint and validation files, from the scenario it marked final, or else any scenario."""
    limit = FIELDS["code"]
    if not limit:
        return []
    scenarios = sorted(pathlib.Path(run_tree(batch, run)).glob(f"{SCENARIOS}/*"))
    marked = [s for s in scenarios if (s / "final_run.json").exists()]
    out = []
    for s in (marked or scenarios)[:1]:
        for pattern in ("constraint_candidate_template_*.py", "validation_*.py"):
            out += [(f.name, _read(f, limit)) for f in s.glob(pattern)]
    return out


REASON = re.compile(r"^[\s*_>-]*failure reason[\s*_]*:[\s*_]*(.+?)[\s*_]*$", re.I | re.M)


def failure_reason(message):
    """The agent's one-line "Failure reason: ..." (asked for when FAILURE_REASON=1), or None. The last one counts."""
    found = REASON.findall(message or "")
    return found[-1].strip() if found else None


def run_section(n, row, short=False, earlier=None):
    """earlier: each prompt's verdict at its previous run, shown when given (with "memory")."""
    batch, run = row["batch"], row["run"]
    judge = "pass" if row["verdict"] == "pass" else "fail"
    parts = [f"## Run {n}", "", "Request:", "", "> " + _read(RAW / batch / run / "prompt.txt", 2000).strip(), "",
             f"Judge's verdict: **{judge}**"]
    if earlier and row.get("prompt") in earlier:
        parts.append(f"Judge's verdict at this request's previous run: {earlier[row['prompt']]}")
    parts += [f"Agent's own verdict: **{row.get('agent_validation') or 'none'}**",
              f"Solver status: {row.get('agent_solve') or 'none'}"]
    try:
        message = json.loads(_read(RAW / batch / run / "result.json", 10**7)).get("result", "") or ""
    except json.JSONDecodeError:
        message = ""
    reason = failure_reason(message)
    if reason:  # the line sits at the end of the message, which is cut below, so it is shown here
        parts.append(f"Agent's own failure reason: {reason}")
    parts += [""] + [f"- {x}" for x in failed_checks(row)] if judge == "fail" else []
    if short:
        return ID.sub("[run]", "\n".join(parts))
    if FIELDS["final_message"]:
        parts += ["", "Agent's final message:", "", "```", message[:FIELDS["final_message"]], "```"]
    for name, code in _code(batch, run):
        parts += ["", f"`{name}`:", "", "```python", code, "```"]
    return ID.sub("[run]", "\n".join(parts))


def build(failed, passing, short_passing=(), earlier=None):
    """report.md for these graded rows: the failed ones, the passing ones in full, then the other passing ones, short.
    earlier: see run_section()."""
    n_passing = len(passing) + len(short_passing)
    intro = ["# Report", "", f"{len(failed)} failed runs and {n_passing} passing runs, {len(short_passing)} of them shown short.", ""]
    full = list(failed) + list(passing)
    sections = [run_section(i + 1, r, earlier=earlier) for i, r in enumerate(full)]
    sections += [run_section(len(full) + i + 1, r, short=True, earlier=earlier) for i, r in enumerate(short_passing)]
    return "\n".join(intro + [s + "\n" for s in sections])
