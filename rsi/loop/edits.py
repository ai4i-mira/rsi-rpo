"""Apply one improver edit (ADD, MODIFY or REMOVE of one rule) to the text of SKILL.md.

Rules live in one section, one per line: "- (r3) text". Only that section changes. Line endings are preserved.
"""
import re

SECTION = "## Learned rules"
RULE = re.compile(r"^- \((r\d+)\) (.*)$")


def _split(text):
    """(text before the section, rules as (id, text) pairs, text after the section)."""
    lines = text.split("\n")
    heads = [i for i, l in enumerate(lines) if l.strip() == SECTION]
    if not heads:
        return lines, [], []
    start = heads[0]
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines))
    rules = [m.groups() for m in (RULE.match(l.rstrip("\r")) for l in lines[start + 1:end]) if m]
    return lines[:start], rules, lines[end:]


def rules_of(text):
    return _split(text)[1]


def apply_edit(text, edit, max_rules=10):
    """New SKILL.md text. Raises ValueError for an edit that cannot be applied."""
    eol = "\r\n" if "\r\n" in text else "\n"
    before, rules, after = _split(text)
    op, target, rule = edit.get("op"), edit.get("target"), " ".join(str(edit.get("rule", "")).split())
    ids = [r[0] for r in rules]
    if op == "ADD":
        if not rule:
            raise ValueError("ADD without a rule")
        if len(rules) >= max_rules:
            raise ValueError(f"the skill already has {max_rules} rules; ADD needs a REMOVE first")
        rules = rules + [(f"r{max((int(i[1:]) for i in ids), default=0) + 1}", rule)]
    elif op == "MODIFY":
        if target not in ids or not rule:
            raise ValueError(f"MODIFY of unknown rule {target}, or without a rule")
        rules = [(i, rule if i == target else t) for i, t in rules]
    elif op == "REMOVE":
        if target not in ids:
            raise ValueError(f"REMOVE of unknown rule {target}")
        rules = [r for r in rules if r[0] != target]
    else:
        raise ValueError(f"unknown op {op}")
    section = [SECTION + ("\r" if eol == "\r\n" else ""), "\r" if eol == "\r\n" else ""]
    section += [f"- ({i}) {t}" + ("\r" if eol == "\r\n" else "") for i, t in rules]
    section += ["\r" if eol == "\r\n" else ""]
    if not after and before and before[-1] == "":
        before = before[:-1] + ["\r" if eol == "\r\n" else ""]
    return "\n".join(before + section + after)
