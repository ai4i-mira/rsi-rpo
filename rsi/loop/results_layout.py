"""Curated result paths. Experiment IDs are independent of display-folder names."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = {'gpt-6-luna': 'luna', 'claude-haiku-5-5': 'haiku'}
# Executors trained after the first six experiments (not part of the reviewed campaign lists).
NEW_MODELS = {'qwen3.8-27b-fp8': 'qwen'}
VARIANTS = {'train_split_v1': 'gated', 'train_split_v1_no_gate_one_rule': 'direct',
            'train_split_v1_no_gate_memory': 'memory'}
# Luna's original memory improver never received rules.md (found 17 Nov 2026); its folders say so.
FOLDERS = {('gpt-6-luna', 'train_split_v1_no_gate_memory'): 'memory'}


def folder_name(model, variant):
    return FOLDERS.get((model, variant), VARIANTS.get(variant, variant))


def current_folder(model, variant, repo=None):
    return Path(repo or REPO) / 'rsi/results/' / {**MODELS, **NEW_MODELS}[model] / folder_name(model, variant)


def legacy_folder(model, variant):
    return Path('rsi/results') / model / 'self_improvement/full_skill' / variant


def current_config(exp, original_folder):
    """Same completed training identity/order, clearer local presentation layout."""
    exp = dict(exp)
    original_folder = Path(original_folder)
    exp['arm'] = exp.get('arm') or f"{exp['model']}-{exp['skill']['name']}-{original_folder.name}".replace('+', '_')
    exp['source_folder'] = original_folder.as_posix()
    exp['training_split'] = exp.get('training_split', exp['split'])
    exp['split'] = 'split_v2'
    exp['results_layout'] = 2
    if exp.get('start_from') in VARIANTS:
        exp['start_from'] = VARIANTS[exp['start_from']]
    return exp


def evaluation_folder(folder, split):
    """New local exports and existing cluster/legacy layouts are both supported."""
    folder = Path(folder)
    if not folder.name.startswith('train_split') and not (folder / 'eval').is_dir():  # eval/: earlier layout
        return folder / 'evaluation'
    return folder / 'eval' / split


def import_path(source):
    """Route existing cluster export paths without rebuilding the old local layout."""
    source = Path(source)
    for model in MODELS:
        for old_variant in VARIANTS:
            old = legacy_folder(model, old_variant)
            if not source.is_relative_to(old):
                continue
            relative = source.relative_to(old)
            current = current_folder(model, old_variant).relative_to(REPO)
            if relative.parts[:2] == ('eval', 'split_v2'):
                return current / 'evaluation' / Path(*relative.parts[2:])
            if relative.parts[0].startswith('seed-') and (relative.name == 'summary.json'
                    or len(relative.parts) > 1 and relative.parts[1] in ('test', 'validation')):
                return Path('rsi/results/split_v1') / MODELS[model] / folder_name(model, old_variant) / relative
            return current / relative
    return source
