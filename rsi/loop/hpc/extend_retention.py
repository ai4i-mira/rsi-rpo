"""Extend an already completed seed-0 campaign test from one to three easy runs.

Run from the experiment clone. Existing hard/easy grades and frozen validation
selection are reused by the campaign worker. No running worker source is changed.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / 'rsi/loop/hpc'))
import campaign as C


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: extend_retention.py rsi/results/<model>/self_improvement/full_skill/<variant>')
    folder = (C.R.REPO / sys.argv[1]).resolve()
    # Require the preceding normal test stage to have finished both test sets.
    summary = json.loads((C.R.evaluation_folder(folder, 'split_v2') / 'summary.json').read_text())
    selection = json.loads((C.R.evaluation_folder(folder, 'split_v2') / 'selection-seed-0.json').read_text())
    assert selection['seed'] == 0
    for version in ['start', 's0-validation-best']:
        assert len(summary['sets']['test_improvement'][version]['passes_per_run']) == 3
        assert len(summary['sets']['test_retention'][version]['passes_per_run']) >= 1
    C.SET_RUNS = dict(C.SET_RUNS, test_retention=3)
    C.worker('test', sys.argv[1], 0)


if __name__ == '__main__':
    main()
