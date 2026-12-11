"""The history of each learned rule, shown to the improver as rules.md when "memory" is on. After GRASP.

For each rule in the skill: the step that added it and why, and each later change. GRASP also shows, for each rule,
how many episodes moved from fail to pass or back while it was present (grasp/cycle.py, _compute_skill_effectiveness,
commit 9d7d125). Recomputed on our variant 2, those counts were positive for every rule, including those added in the
epoch where test_improvement fell, so they are left out.

The agent never sees this file: it reads only SKILL.md.
"""
import edits as E

MAX_RULES = 10  # the default max_rules of edits.apply_edit


def walk(start, steps):
    """start: graded rows of the starting skill. steps: in order, dicts with "step" (its number), "rows" (its graded
    batch) and "edit" (the edit applied at that step, or None).
    Returns (rules, removed, last): rules maps each current rule id to its record, removed lists the records of
    removed rules, last maps each prompt to its latest verdict and the step that gave it (0 for the starting skill)."""
    last = {r["prompt"]: (r["verdict"], 0) for r in start}
    text, rules, removed = "", {}, []  # text: a skill with only the rules, so ids are given exactly as edits.py gives them
    for s in steps:
        for row in s["rows"]:
            last[row["prompt"]] = (row["verdict"], s["step"])
        edit = s.get("edit")
        if not edit:
            continue
        ids = {i for i, _ in E.rules_of(text)}
        text = E.apply_edit(text, edit, max_rules=10**6)  # the loop already refused an edit over the cap
        why = edit.get("mechanism", "")
        if edit["op"] == "ADD":
            (rid,) = {i for i, _ in E.rules_of(text)} - ids
            rules[rid] = {"id": rid, "added": s["step"], "why": why, "changes": []}
        elif edit["op"] == "MODIFY":
            rules[edit["target"]]["changes"].append((s["step"], why))
        else:
            removed.append(rules.pop(edit["target"]) | {"removed": s["step"], "removed_why": why})
    return rules, removed, last


def earlier_verdicts(start, steps):
    """For the report: each prompt's verdict at its previous run, before the last of these steps ran its batch."""
    _, _, last = walk(start, steps[:-1])
    return {p: f"{v} ({'starting skill' if n == 0 else f'step {n}'})" for p, (v, n) in last.items()}


def render(start, steps):
    """rules.md for the step that is the last of steps, whose own edit is not made yet."""
    rules, removed, _ = walk(start, steps)
    out = ["# Learned rules: history", "", "Written by the loop.", "",
           f"This is step {steps[-1]['step']}. The skill has {len(rules)} of {MAX_RULES} rules.", ""]
    if not rules:
        out.append("No rules yet.")
    for r in rules.values():
        line = f"- {r['id']}: added at step {r['added']} for \"{r['why']}\"."
        line += "".join(f" Changed at step {n} for \"{w}\"." for n, w in r["changes"])
        out.append(line)
    if removed:
        out += ["", "## Removed rules", ""]
        out += [f"- {r['id']} (added at step {r['added']} for \"{r['why']}\"): removed at step {r['removed']} because "
                f"\"{r['removed_why']}\"." for r in removed]
    return "\n".join(out) + "\n"
