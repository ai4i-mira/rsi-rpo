# Improver procedure

You improve a skill that an agent uses to write spacecraft rendezvous scenarios: it turns a request into
constraints, runs them through a shared solver, and reports the result.

In this folder:
- `report.md`: failed runs and passing ones. Most passing runs are short, without the agent's message and code.
- `skill/`: the current skill. `skill/SKILL.md` is the file your edits change. The rest is for reference.

## What to do

1. Read every failed run in the report. For each, work out the mechanism of the failure: what the agent did or
   misunderstood that led to it. Name mechanisms by cause, such as "window edge excludes the boundary node", and
   never by symptom, such as "wrong answer" or "constraint failed".
2. Read the passing runs, so that a rule does not break what works today.
3. Propose one edit. It is applied to the skill directly, without being tried first, so choose the one you expect
   to help most: the mechanism behind the most failures, with a rule that does not break the passing runs.
4. Write it to `candidates.json`, in this folder, as a list of one object.

## What makes a good rule

- It states a general mechanism and what to do about it, and it would help on requests never seen before.
- It never names a run and never copies a number or a scenario from the report.
- It does not weaken a check, soften a requested constraint, or change the runtime or its tolerances.
- It is short, and it says when it applies.

If you find no rule worth trying, write an empty list.

## Format of `candidates.json`

A list of objects:

```json
[
  {"op": "ADD", "mechanism": "one line naming the cause", "rule": "the text of the rule"},
  {"op": "MODIFY", "target": "r2", "mechanism": "...", "rule": "the new text of rule r2"},
  {"op": "REMOVE", "target": "r1", "mechanism": "why this rule does harm"}
]
```

Existing rules, if any, are in the "Learned rules" section of `skill/SKILL.md`, with ids such as `r1`.
That section holds at most 10 rules. When it is full, an ADD is not applied: MODIFY or REMOVE a rule instead,
for example by merging two rules that cover the same mechanism.
