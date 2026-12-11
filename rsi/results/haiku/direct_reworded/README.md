# full_skill, trained on split_v2

Self-improvement starting from `full_skill` (`SKILL_start.md`), executor claude-haiku-5-5, improver claude-sonnet-5-5. 3 epochs, batch 20, seed 0. Datasets: `rsi/requests/README.md`. Exact settings and prompt ids: `experiment.json`.

- Split: `split_v2`, described in `rsi/requests/split_v2/README.md`.
- Training: `variants_s1/training`.
- Validation: none.

No gate: every step applies the improver's first rule, with no probe, so the `probe_*` folders are absent. Training only (`evaluate`: false): no validation or test was run here, and `SKILL_best.md` is the last version. The versions are evaluated separately, on other sets.

Results: `seed-N/summary.json` and the overview page `rsi/results/historical/rsi_experiments.html`.

## Structure

```
experiment.json              what was run
SKILL_start.md               the starting skill
seed-N/
  train.json                 the loop's log: settings, steps, validation scores, the best version
  summary.json               the counts of every batch below and the gate of every step
  SKILL_best.md              the version chosen on validation; the learned rules are the last section
  training/
    step-K/
      SKILL.md               the skill at the end of step K
      report.md              what the improver read: the failed runs and 3 passing ones in full, the others short
      candidates.json        the rules the improver proposed
      step.json              batch, failures, probe, each candidate's results, the gate, the winner
      batch/                 the training batch, run with the skill of the start of the step
      probe_current/         the probe, run again with that skill: the gate's reference
      probe_cand-K/          the probe, run with each candidate rule
```

Every batch folder holds `graded.json` and `facts.json`, described in `rsi/results/README.md`.
