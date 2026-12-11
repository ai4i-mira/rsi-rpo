# Prompt sets

Each file is a list of `{"id", "prompt"}` for `scripts/run-rpod-batch.sh` (`PROMPTS_FILE`). The judge needs a mapping
for every prompt: the constraints it asks for, in `rsi/feasibility/`. A dataset's name is its file name without
`prompts_`; results folders use the same names. `datasets.json` lists each dataset's prompts and mapping for the scripts.

## Datasets of the self-improvement experiments

| Dataset | Prompts | Ids | Made by | What it is | Mapping |
|---|---|---|---|---|---|
| `campaign50` | 50 | P01-P50 | Ellie | The original campaign: mostly standard constraints (T01-T09), 8 with T10. | `prompt_constraints.json` |
| `tier1` | 25 | A01-A25 | Ellie | Tiered set, tier 1: one standard constraint each. | `prompt_constraints_tiers.json` |
| `tier2` | 25 | B01-B25 | Ellie | Tiered set, tier 2: one to three constraints, 3 of them with T10. | `prompt_constraints_tiers.json` |
| `tier3` | 25 | C01-C25 | Ellie | Tiered set, tier 3: harder wording, one to three constraints, 9 of them with T10. | `prompt_constraints_tiers.json` |
| `t10` | 8 | D01-D08 | Ellie | Tiered set, T10 only: rotating and shrinking constraints. | `prompt_constraints_tiers.json` |
| `setT` | 67 | A, B, C, D | Ellie, selection ours | `tier1` + `tier2` + `tier3` + `t10` without the 16 prompts whose constraints repeat `campaign50`: A12, A16, A19, A20, A21, A24, A25, B13, B14, B15, B16, B18, B19, B21, B22, B24. | `prompt_constraints_tiers.json` |
| `setE` | 34 | A, B | Ellie, selection ours | The tier 1 and tier 2 prompts of `setT`: easy prompts, used to check that training does not make easy tasks worse. | `prompt_constraints_tiers.json` |
| `setG` | 30 | G01-G45 | Us | New prompts of the T10 kinds A3 failed in `tier3`: rules that depend on position (speed, cone, corridor when close), burn spacing, delta-v budget, closing rate. Written from sentence templates and value lists; each checked solvable with `check_feasibility.py`. | `prompt_constraints_setG.json` |
| `setH` | 40 | H01-H47 | Us | 40 more prompts of the same kinds as `setG`, written the same way. Experiments split it into validation and test. | `prompt_constraints_setH.json` |

The gaps in the ids of `setG` and `setH` are candidates dropped because the reference solver could not solve them, or
because a constraint did not change the solution.

## Splits

A split fixes which prompts go to training, validation and the tests, in a folder of its own. `split.json` defines it
from the datasets above; `python rsi/requests/build_split.py <split>` writes its files (`training.json`,
`validation.json`, `test_improvement.json`, `test_retention.json`, `mapping.json`) and its README, and registers each set as the
dataset `<split>/<set>`. Never edit the generated files by hand.

| Split | Used by |
|---|---|
| `split_v1/` | the experiments from the full skill and from A2, with Haiku and with GPT-6 Luna |

## Other files

`prompts.json`, `prompts_test.json` (4 prompts), `prompts_campaign.json` (the earlier 30-prompt campaign),
`prompts_explore.json` (24 free-form prompts), `prompts_explore_smoke.json` and `prompts_smoke.json` (2 prompts each,
quick checks of the batch script), `prompts_tiers.json` (all 83 tiered prompts in one file).
