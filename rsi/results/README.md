# Results

One folder per experiment in the paper: `<executor>/<variant>/`.

| Folder | Paper |
|---|---|
| `haiku/`, `luna/`, `qwen/` × `gated/`, `direct/`, `memory/` | The nine primary configurations (Performance on held-out requests; Instruction-update strategies) |
| `<executor>/direct_reworded/` | Direct training on the reworded requests (Robustness to training-request variation) |
| `qwen/direct_qwen_improver/` | Qwen as its own improver (Model capability and computational cost) |
| `sonnet/initial_skill/`, `sol/initial_skill/` | The improver model run directly as the executor with the initial instructions |
| `feasibility/` | Reference solves that prove each request feasible (used by the grader) |
| `expected_formulations.json` | Reference formulation of each request |

Haiku and Qwen use Sonnet as the improver, Luna uses Sol (except `qwen/direct_qwen_improver/`).

## Inside an experiment folder

- `experiment.json`: the configuration as run. `skill.commit` is the starting skill's commit in the authors' working
  repository; in this repository the same skill is the tag `initial-skill` (`rsi/configs/` has runnable copies).
  `training_split: split_v1` means the training requests of `rsi/requests/split_v1/training.json`, in that order.
- `SKILL_start.md`: the starting skill.
- `seed-0/train.json`: the training history (batches, accepted edits, learned rules after each step).
- `seed-0/training/step-<n>/`: for each step, the report given to the improver (`report.md`), its proposals
  (`candidates.json`), the outcome (`step.json`), the skill after the step (`SKILL.md`) and the batch's verdicts
  (`batch/graded.json`).
- `seed-0/SKILL_best.md`: the skill at the end of training.
- `evaluation/summary.json`: passes per run and per request on the validation set and the two test sets
  (`test_improvement`, `test_retention`), for each evaluated version (`start`, `s0-epoch<e>`, `s0-validation-best`).
- `evaluation/selection-seed-0.json`: the checkpoint chosen on validation, frozen before the tests ran.
- `tokens.json`, `improver_tokens.json`: tokens (and cost) of the executor and the improver.
- `reviews/`: decisions on runs the grader left for manual review.

`rsi/paper/` turns these files into the paper's numbers, tables and figures. `RENAMES.md` maps the names used here to
those of the original runs.
