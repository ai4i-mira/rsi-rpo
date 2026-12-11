"""Acceptance rule of the improvement loop, after GRASP [1] in DESIGN.md.

F: probe episodes that were failing and now pass. R: probe episodes that were passing and now fail. F0 and R0 are
the same counts for the current skill, re-run on the probe. A candidate is accepted only if

    (F - F0) - (R - R0) > 0   and   R <= R0

The best accepted candidate wins; ties go to the earlier one. Verdicts are "pass", "fail" or "pending"; a pending
run (manual review) or a missing one counts for neither F nor R.

This file is part of the improver's procedure: fixed in approach B, editable in approach C.
"""


def counts(previous, now):
    """(F, R) of one version on the probe. previous and now map prompt id -> verdict."""
    F = sum(1 for p, v in previous.items() if v == "fail" and now.get(p) == "pass")
    R = sum(1 for p, v in previous.items() if v == "pass" and now.get(p) == "fail")
    return F, R


def score(F, R, F0, R0):
    return (F - F0) - (R - R0)


def accepted(F, R, F0, R0):
    return score(F, R, F0, R0) > 0 and R <= R0


def choose(previous, baseline, candidates):
    """Winner of one gate. candidates maps name -> verdicts on the probe.

    Returns (winner or None, table), with one row per candidate for the log."""
    F0, R0 = counts(previous, baseline)
    table, winner, best = [], None, None
    for name, now in candidates.items():
        F, R = counts(previous, now)
        s, ok = score(F, R, F0, R0), accepted(F, R, F0, R0)
        table.append({"candidate": name, "F": F, "R": R, "F0": F0, "R0": R0, "score": s, "accepted": ok})
        if ok and (best is None or s > best):
            winner, best = name, s
    return winner, table
