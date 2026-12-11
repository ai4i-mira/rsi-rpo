"""Reject an edit that names a prompt or copies a measured number from the training prompts.

A safety net, not the main protection: the gate's probe already discards rules that only fit one prompt. See
"Prompt IDs" and "numbers with a unit" below for exactly what is matched.
"""
import re

PROMPT_ID = re.compile(r"\b[PE]\d{2}\b")
NUMBER_WITH_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(mm/s|m/s|meters?|degrees?|deg|m)\b", re.I)


def _numbers(text):
    same = {"meter": "m", "meters": "m", "degree": "deg", "degrees": "deg"}
    return {(float(n), same.get(u.lower(), u.lower())) for n, u in NUMBER_WITH_UNIT.findall(text)}


def audit(edit, training_prompts):
    """List of reasons to reject the edit (empty if it passes). training_prompts: the prompt texts."""
    text = " ".join(str(edit.get(k, "")) for k in ("rule", "mechanism"))
    reasons = [f"names a prompt: {m}" for m in PROMPT_ID.findall(text)]
    seen = set().union(*(_numbers(p) for p in training_prompts)) if training_prompts else set()
    reasons += [f"copies a number from a prompt: {n:g} {u}" for n, u in sorted(_numbers(text) & seen)]
    return reasons
