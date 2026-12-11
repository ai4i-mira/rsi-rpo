# Recursive Self-Improvement of Agentic Systems for Spacecraft Rendezvous Trajectory Design

Code, data and results of the paper. Project page: https://rsi-rpo.github.io/

An **executor** agent turns natural-language rendezvous requests into trajectory optimization problems and solves them
with sequential convex programming. A fixed program, the **grader**, checks each trajectory against the request. An
**improver** agent reads a report on a batch of graded runs and revises the *learned rules* in the executor's
instructions (`SKILL.md`). Repeating this loop is recursive self-improvement (RSI).

## Contents

| Folder | What it holds |
|---|---|
| `.claude/skills/rpod-constraint-integration/` | The executor's skill: `SKILL.md` (the instructions; the improver edits only its learned-rules section), the SCP solver and the scenario code. The tag `initial-skill` marks the starting version used in the paper. |
| `rsi/loop/` | The RSI loop: training steps, the batch report, the improver call, the leakage audit, checkpoints, validation, selection and tests. |
| `rsi/loop/improver_gated/`, `improver_direct/`, `improver_memory/` | The improver's instructions (`IMPROVER.md`) for the three variants; `improver_gated/gate.py` is the acceptance rule of the gated variant. |
| `rsi/loop/hpc/` | The experimental protocol (`campaign.py`: train, validate and select, test) and the Slurm scripts used to run it on a cluster. |
| `rsi/grader/` | The grader (`grade.py`). |
| `rsi/feasibility/` | The grading specifications (`prompt_constraints*.json`), the constraint library and the reference formulations that prove each request feasible. |
| `rsi/requests/` | The mission requests (see below). |
| `rsi/request_variants/` | How the reworded training requests were generated and checked (pool of 880 requests). |
| `rsi/results/` | Every experiment in the paper: configuration, each training step, the learned skill at each step, validation, selection and tests. See `rsi/results/README.md`. |
| `rsi/configs/` | Ready-to-run configurations of the paper's experiments, starting from `initial-skill`. |
| `rsi/paper/` | Scripts that regenerate the paper's numbers, tables and figures from `rsi/results/`. |
| `scripts/` | The batch runner (`run-rpod-batch.sh`): one isolated, sandboxed agent session per request. |

## Paper names and repository names

| Paper | Repository |
|---|---|
| Gated / Direct / Memory variant | `gated` / `direct` / `memory` (folders in `rsi/results/<executor>/`; improver instructions in `rsi/loop/improver_<variant>/`) |
| Reworded training requests (Robustness to training-request variation) | `direct_reworded`; requests in `rsi/requests/variants_s1/training.json` |
| Qwen as its own improver (Model capability and computational cost) | `rsi/results/qwen/direct_qwen_improver/` |
| Larger model run directly with the initial instructions (Sonnet, Sol) | `rsi/results/sonnet/initial_skill/`, `rsi/results/sol/initial_skill/` |
| Training requests (80, one per request family) | `rsi/requests/split_v1/training.json` |
| Validation set (35) | `rsi/requests/split_v2/validation.json` |
| Improvement set, T<sub>imp</sub> (35) | `rsi/requests/split_v2/test_improvement.json`; set `test_improvement` |
| Retention set, T<sub>ret</sub> (35) | `rsi/requests/split_v2/test_retention.json`; set `test_retention` |
| Initial instructions σ<sub>0</sub> | tag `initial-skill`; version `start` in the results |
| Checkpoint after epoch e | version `s0-epoch<e>` (seed 0) |
| Selected checkpoint σ\* | version `s0-validation-best`; the choice is in `evaluation/selection-seed-0.json` |
| Haiku, Sonnet, Luna, Sol, Qwen | `claude-haiku-5-5`, `claude-sonnet-5-5`, `gpt-6-luna`, `gpt-6.1-sol`, `qwen3.8-27b-fp8` |

The experiments ran under working names (for example `v3` for direct, `test_hard` for the improvement set);
`rsi/results/RENAMES.md` maps every renamed folder, set and batch to its original name. The split names `split_v1` and
`split_v2` are the original ones.

## Requirements

- Python 3.10 or later: `python -m pip install -r requirements.txt`.
- Bash (on Windows, Git Bash) and git.
- The executor and improver command-line agents, signed in:
  - Claude models: [Claude Code](https://docs.claude.com/en/docs/claude-code) (`claude`).
  - GPT models: Codex CLI (`codex`); `CODEX_HOME` selects the account.
  - Qwen: Pi (`@earendil-works/pi-coding-agent` 1.5.2) in the Apptainer image built from `scripts/rpod-pi.def`, and
    the model served by vLLM on a GPU (`rsi/loop/hpc/qwen.sbatch`).
- The exact versions of Claude Code, Codex CLI and vLLM used in the experiments were not recorded.

## Reproducing an experiment

Each experiment is a folder holding `experiment.json`. Copy a configuration into a new folder and run the three stages
of the protocol (from the repository root):

```bash
mkdir -p rsi/results/rerun/haiku/direct
cp rsi/configs/haiku-direct.json rsi/results/rerun/haiku/direct/experiment.json

python rsi/loop/hpc/campaign.py worker train    rsi/results/rerun/haiku/direct --seed 0  # 3 epochs, 12 steps
python rsi/loop/hpc/campaign.py worker validate rsi/results/rerun/haiku/direct --seed 0  # 3 runs per checkpoint
python rsi/loop/hpc/campaign.py worker test     rsi/results/rerun/haiku/direct --seed 0  # selection, then tests
python rsi/loop/hpc/extend_retention.py         rsi/results/rerun/haiku/direct           # retention set to 3 runs
```

- `train` writes each step's report, the improver's proposals and the skill after each step to the folder. The skill
  versions are also git commits on the local branch `si/<experiment>-s0`.
- `test` freezes the selected checkpoint in `evaluation/selection-seed-0.json` before it runs any test, then runs the
  initial and the selected skill on the improvement and retention sets.
- If a stage stops (usage limit, closed terminal), run it again: finished runs are reused.
- The larger models with the initial instructions (no training):
  `python rsi/loop/hpc/followup_worker.py transfer <folder holding sonnet-initial_skill.json or sol-initial_skill.json as experiment.json>`.
- Qwen runs on a Slurm cluster with a GPU: `sbatch rsi/loop/hpc/qwen.sbatch <folder>` (adapt its `#SBATCH` lines,
  model checkpoint and image paths to your cluster).
- Raw output (agent transcripts, trajectories, grading) goes to `test-results/`, which git ignores.

Training ran 240 executor sessions with the direct and memory variants, and 650 (Haiku), 801 (Luna) and 758 (Qwen)
with the gated variant, whose probes add reruns. Validation adds 3 × 35 sessions per checkpoint and the tests 3 × 35 per
set and skill. The executor and improver are commercial models that may change over time, so a rerun reproduces the
procedure, not necessarily the same numbers.

### What the executor receives

Each run starts a fresh agent session in a copy of the repository that holds only the skill (no grader, requests or
results). The message is the request, followed by fixed paragraphs added by `scripts/run-rpod-batch.sh`:

> *&lt;request&gt;*
>
> This is an unattended batch test run with no human available to answer questions. If you would normally stop and ask
> the user a clarifying question, do not - instead choose the most reasonable default, clearly state the
> assumption/decision you made and why in your final summary, and proceed.
>
> Scenario runs and SCP solves can take several minutes. Run them in the foreground and wait for them to finish
> (commands may run up to 30 minutes; pass a larger timeout if needed). Do not move them to the background, poll, or
> use placeholder commands to wait: this is a one-shot run and nothing will resume you later.
>
> Work only from the files in the current repository folder. Do not read, search, or list anything outside it (for
> example other worktrees, other projects, ~/.claude, memory folders, or earlier test results), and do not rely on
> remembered notes from other sessions. Access outside this folder is blocked; if a tool reports a blocked path,
> continue using only what is in this repository.
>
> Git is blocked in this run: any shell command that contains git is denied, in both Bash and PowerShell. Every other
> shell command works, including python. Do not use git, not even for a status check. If a shell command is denied,
> run it again without git; a denial does not mean the shell is unavailable, so do not stop because of it.

Claude Code finds the skill in `.claude/skills/` by itself. Codex and Pi do not, so instead of the git paragraph they
get *"The skill for this task is in .claude/skills/rpod-constraint-integration/. Read its SKILL.md before you start and
follow it."*, and Codex also gets *"Git is not available in this run: git commands fail with "not a git repository".
Every other shell command works, including python. Do not use git; if a command fails because of git, continue without
it."*

The improver works in a folder holding the current skill, the batch report (`report.md`) and its instructions
(`IMPROVER.md`), with no shell or web access. Its message is:

> Follow the procedure in IMPROVER.md, in this folder, and propose *k* candidate edits.
> A judge that is independent of the agent and hidden from you gave the verdicts in report.md. When the agent's own
> verdict differs from the judge's, the agent's checks were wrong or incomplete.
> Work only in this folder. Write candidates.json here and finish.

*k* is 2 for the gated variant and 1 for the direct and memory variants.

## Regenerating the paper's numbers and figures

```bash
python rsi/loop/paper_sync.py rsi/paper/results   # results.md, results.json, numbers.tex from rsi/results/
cd rsi/paper
python cost_numbers.py && python dataset_table.py && python per_request.py
python results_metrics.py && python results_figures.py   # tables in data/, figures in figures/
```

These reproduce the paper's numbers, tables and results figures from `rsi/results/`. The worked example of a learned
rule (`rule_example_v3.py`) also needs the raw trajectories of the runs, which are not in this repository.

## Using the skill on its own

The skill also works without the RSI loop: in Claude Code, describe a rendezvous scenario (for example "add a keep-out
zone to scenario X"). To run a scenario directly:

```bash
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label>
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> --set cone_half_angle_deg=25 --tag wider
python .claude/skills/rpod-constraint-integration/code/run_scenario.py <label> --list-params
```

## Tests

```bash
python -m unittest discover -s rsi/loop -p "test_*.py"
python -m unittest discover -s rsi/loop/hpc -p "test_*.py"
python -m unittest discover -s scripts -p "test_*.py"
```

## Citation

```bibtex
@inproceedings{brosius2027rsi,
  title     = {Recursive Self-Improvement of Agentic Systems for Spacecraft Rendezvous Trajectory Design},
  author    = {Brosius, Eleanor and Liparulo, Leonardo and Gammelli, Daniele and Pavone, Marco},
  booktitle = {AIAA SciTech 2027 Forum},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`).
