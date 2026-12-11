"""Fresh Luna full-memory rerun and explicitly separated skill-transfer controls.

No job submission here. A reviewed manifest supplies unique clone/folder identities.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign as C


def verify_preflight(receipt):
    data = C.R.load(receipt)
    assert data['model'] == 'gpt-6.1-sol' and data['exit_code'] == 0
    assert data['complete_history_transport'] is True
    for relative, expected in data['source_sha256'].items():
        assert hashlib.sha256((C.R.REPO/relative).read_bytes()).hexdigest() == expected
    history = (Path(data['folder'])/'rules.md').read_bytes()
    assert hashlib.sha256(history).hexdigest() == data['rules_sha256']
    lines = history.decode().splitlines()
    assert len(lines) == 550
    markers = [lines[int(n)-1].split()[1] for n in data['verified_marker_lines']]
    assert C.R.load(Path(data['folder'])/'candidates.json') == [{'markers': markers}]
    log = receipt.with_name('preflight.out.txt').read_text()
    assert 'rpod_files/read_file (completed)' in log


def preflight():
    """Exercise the actual Codex improver and MCP, including paginated history."""
    import run_improver as I
    stage = Path(os.environ['RPOD_CAMPAIGN_EVIDENCE'])
    stage.mkdir(parents=True, exist_ok=True)
    receipt = stage / 'preflight-passed.json'
    if receipt.exists():
        verify_preflight(receipt)
        print('PREFLIGHT_PASSED: reused verified original model/tool evidence', flush=True)
        return
    folder = Path.home() / 'rpod-si' / ('full-memory-preflight-' + secrets.token_hex(5))
    folder.mkdir(parents=True, exist_ok=False)
    tokens = {str(line): secrets.token_hex(16) for line in (1, 275, 550)}
    lines = ['Rule-history transport check.'] * 550
    for line, value in tokens.items():
        lines[int(line)-1] = 'TRANSPORT_MARKER ' + value
    history = '\n'.join(lines) + '\n'
    (folder / 'rules.md').write_text(history)
    (folder / 'IMPROVER.md').write_text('Diagnostic only: read the complete rules.md. Do not propose a skill edit.')
    (folder / 'report.md').write_text('Transport diagnostic; no benchmark prompts or answers.')
    (folder / 'skill').mkdir()
    (folder / 'skill/SKILL.md').write_text('Diagnostic placeholder, not a training skill.')
    I.MODEL = 'gpt-6.1-sol'
    os.environ['IMPROVER_TIMEOUT_SECS'] = '240'
    prompt = ('This is a transport diagnostic. Use the scoped MCP list_files and read_file tools. '
              'Read ALL 550 lines of rules.md, using pagination as needed. '
              'Then use write_candidates to write one object with key markers, whose value is '
              'the three TRANSPORT_MARKER values in file order. Do not invent markers. No skill edits.')
    result = I._codex(folder, prompt)
    output = result.stdout + '\n--- stderr\n' + result.stderr
    (stage / 'preflight.out.txt').write_text(output)
    candidates = json.loads((folder / 'candidates.json').read_text())
    assert candidates == [{'markers': list(tokens.values())}], 'History was not read correctly'
    assert 'rules.md' in output and 'read_file' in output, 'Missing actual tool evidence'
    receipt.write_text(json.dumps({'model': I.MODEL, 'exit_code': result.returncode,
        'folder': str(folder), 'rules_sha256': hashlib.sha256(history.encode()).hexdigest(),
        'verified_marker_lines': list(tokens), 'complete_history_transport': True,
        'source_sha256': {p: hashlib.sha256((C.R.REPO/p).read_bytes()).hexdigest()
            for p in ['rsi/loop/improver_files.py', 'rsi/loop/run_improver.py']}}, indent=2)+'\n')
    print('PREFLIGHT_PASSED: actual Sol improver read paginated rules.md', flush=True)


def corrected(stage, relative):
    receipt = Path(os.environ['RPOD_CAMPAIGN_EVIDENCE']) / 'preflight-passed.json'
    assert receipt.is_file(), 'Actual improver preflight must pass before training'
    verify_preflight(receipt)
    folder = (C.R.REPO / relative).resolve()
    assert folder == C.R.REPO / 'rsi/results/luna/memory'
    exp = C.R.expand(C.R.load(folder/'experiment.json'))
    assert exp['arm'] == 'gpt-6-luna-full_skill-memory-20261118'
    assert exp['evaluate'] is False and exp['memory'] and exp['gate'] is False
    assert exp['training_split'] == 'split_v1' and exp['seeds'] == [0]
    base, val, _ = C.R.inputs(folder, exp)
    C.R.setup_env(exp, base)
    if stage == 'train':
        C.R.train(folder, exp, base, val, 0)
        C.R.export(folder, exp, [0])
        C.epoch_versions(folder, 0)
        return
    versions = C.epoch_versions(folder, 0)
    if stage == 'validate':
        C.evaluate_versions(folder, exp, versions, ['validation'], batch_tag='luna-memory-full-memory')
        return
    summary_path = C.R.evaluation_folder(folder, C.SPLIT) / 'summary.json'
    summary = C.R.load(summary_path)
    ids = [p['id'] for p in C.R.resolve([C.SPLIT+'/validation'])[0]]
    selection = C.choose_validation(summary, versions, ids)
    selection.update(model=exp['model'], seed=0)
    selection_path = summary_path.with_name('selection-seed-0.json')
    if selection_path.exists():
        assert C.R.load(selection_path) == selection
    C.atomic_json(selection_path, selection)
    C.SET_RUNS = dict(C.SET_RUNS, test_retention=3)
    C.evaluate_versions(folder, exp, {'start': versions['start'],
        's0-validation-best': selection['selected_commit']}, ['test_improvement', 'test_retention'],
        batch_tag='luna-memory-full-memory')


def transfer(relative):
    folder = (C.R.REPO / relative).resolve()
    exp = C.R.load(folder / 'experiment.json')
    assert exp['model'] in ('claude-sonnet-5-5', 'gpt-6.1-sol')
    assert exp['condition'] in ('without_skill', 'transferred_skill', 'initial_skill')
    assert folder.is_relative_to(C.R.REPO / 'rsi/results/')
    if exp['condition'] != 'initial_skill':
        frozen = C.R.load(folder / 'selection.json')
        assert frozen['selected_commit'] == exp['skill']['commit']
    mode = 'none' if exp['condition'] == 'without_skill' else 'full'
    os.environ['RPOD_SKILL_MODE'] = mode
    base = C.R.SI / exp['arm']
    base.mkdir(parents=True, exist_ok=True)
    C.R.setup_env(exp, base)
    C.SET_RUNS = dict(C.SET_RUNS, test_retention=3)
    batch_tag = 'initial-skill' if exp['condition'] == 'initial_skill' else 'transfer-gated-' + mode
    C.evaluate_versions(folder, exp, {exp['condition']: exp['skill']['commit']},
                        ['test_improvement', 'test_retention'], batch_tag=batch_tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preflight', 'train', 'validate', 'test', 'transfer'])
    parser.add_argument('folder', nargs='?')
    args = parser.parse_args()
    if args.stage == 'preflight':
        preflight()
    elif args.stage == 'transfer':
        transfer(args.folder)
    else:
        corrected(args.stage, args.folder)


if __name__ == '__main__':
    main()
