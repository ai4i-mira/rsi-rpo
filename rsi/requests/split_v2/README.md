# split_v2: the new prompt sets

Four sets for the self-improvement experiments, replacing `split_v1` for future runs. Generated on request from `rsi/requests/registry.json` by `rsi/prompt_design/workbench/export_split.py`; do not edit the files by hand.

## The sets

| Set | File | Prompts | Kept from split_v1 | Added | New prompts, never run by an agent |
|---|---|---|---|---|---|
| Training | `training.json` | 80 | 80 | 0 | 0 |
| Validation | `validation.json` | 35 | 14 | 21 | 14 |
| Test hard | `test_improvement.json` | 35 | 8 | 27 | 23 |
| Test easy | `test_retention.json` | 35 | 25 | 10 | 1 |

**Training is exactly the `split_v1` training set**, the same 80 prompts with the same text, because results already exist for it. Only validation, test hard and test easy changed.

- **Validation** covers every constraint kind in the pool and has 11 prompts with a rule that applies only inside a range.
- **Test hard** holds prompts that agents rarely pass, reworded versions of the old hard prompts (no two prompts share a sentence), and new combinations expected to be hard: circumnavigations, range-triggered rules combined with a second constraint, and costly references.
- **Test easy** holds single-constraint and well-passed prompts.

`prompts.csv` lists every prompt with its set, where it came from, its goal, its constraints and its text.

## What changed from split_v1

**Validation**

- Removed (11): H06, H09, H11, H22, H27, H32, H34, H41, P17, P33, P45
- Added (21): P43, P48, D01, D03, D06, D07, D08, P33v2, P08v2, C03v2, C11v2, N02, P45v2, M05, M14, M13, M20, M29, M38, Q01, Q06

**Test hard**

- Removed (17): H04, H07, H10, H15, H24, H25, H28, H29, H30, H33, H36, H37, H40, H42, H45, H46, H47
- Added (27): P39, D02, D04, D05, B12v2, N07, N08, A15v2, H04v2, H07v2, H25v2, H28v2, H29v2, H33v2, H37v2, H46v2, H45v2, M10, M11, M17, M21, M01, M16, M18, M36, Q05, Q07

**Test easy**

- Removed (9): A01, A04, A07, A10, A15, A17, A22, B01, B12
- Added (10): P02, P05, P10, P19, P20, P22, P26, P41, P49, M39

Prompts were removed for one of three reasons: agents and the judge disagreed on what the prompt asks, the wording left a time or place open so the judge could not decide, or the sentence repeated another prompt's with different numbers. An id ending in `v2` is a reworded or retuned version of the prompt with that id; `prompts.csv` says which.



## The library change

The patch only adds code; no existing constraint kind changes, so results on existing prompts are unaffected. It adds four kinds of the `T10` type: `circumnavigate`, `burn_cap_when_inside`, `budget_when_inside` and `halfspace_when_inside`. The new sets use `circumnavigate` (C03v2, N07, N08, M18). The others are for candidate prompts that are not in these sets yet.

`circumnavigate` checks that the chaser goes all the way around the target: the angle around the target, seen in the orbital plane, must span at least 360 degrees times `turns` over the nodes of the window.

## Grading rule to know

A docking trajectory that reaches the target early and waits there fails (`not_parked` in the judge), whatever constraints it meets. That rule is unchanged, and several hard prompts depend on it.
