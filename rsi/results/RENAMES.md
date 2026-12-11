# Names in this repository and in the original runs

The experiments ran under working names. This release renames them after the paper, in the code, the request files,
the result folders, the keys of the result files and the batch names. Raw logs, transcripts and trajectories of the
runs (not in this repository) keep the original names; this table maps one to the other.

## Experiments

| This repository | Original |
|---|---|
| `rsi/results/<executor>/gated/` | `testing/results/split_v2/<executor>/v1/` |
| `rsi/results/<executor>/direct/` | `testing/results/split_v2/<executor>/v3/` |
| `rsi/results/haiku/memory/`, `qwen/memory/` | `testing/results/split_v2/<executor>/v4/` |
| `rsi/results/luna/memory/` | `testing/results/split_v2/luna/v4_full_memory/` |
| `rsi/results/<executor>/direct_reworded/` | `testing/results/split_v2/<executor>/v3_sample1/` |
| `rsi/results/qwen/direct_qwen_improver/` | `testing/results/split_v2/qwen/v3_qwen_improver/` |
| `rsi/results/<sonnet or sol>/initial_skill/` | same name under `testing/results/split_v2/` |

`arm` in `experiment.json` and in `seed-0/train.json` is the experiment's original identifier; it names the training
batches (`si-<arm>-...`).

## Test sets

| This repository | Original |
|---|---|
| `test_improvement` (improvement set, T<sub>imp</sub>) | `test_hard` |
| `test_retention` (retention set, T<sub>ret</sub>) | `test_easy` |

The same change applies inside batch names: `ev-<model>-<commit>-split_v2-test_improvement-r1` was
`ev-<model>-<commit>-split_v2-test_hard-r1`, and `rsi/loop/hpc/extend_retention.py` was `extend_easy.py`.

## Folders

| This repository | Original |
|---|---|
| `rsi/` | `testing/` |
| `rsi/loop/` | `testing/self_improvement/` |
| `rsi/loop/improver_gated/` | `testing/self_improvement/improver/` |
| `rsi/grader/` | `testing/grading/` |
| `rsi/requests/` | `testing/prompts/` |
| `rsi/request_variants/` | `testing/prompt_variants/` |

## Commits

Commit hashes in the results (`skill.commit` in `experiment.json`, `versions` in `evaluation/summary.json`, the
`commit` of each training step) are those of the authors' working repository. The starting skill `4748f1b` is the
tag `initial-skill` here. Every later version is saved as a file: `seed-0/training/step-<n>/SKILL.md` and
`seed-0/SKILL_best.md`.
