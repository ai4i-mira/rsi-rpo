"""Offline checks for relocating curated exports without changing experiments."""
import json
from pathlib import Path
import unittest

import results_layout as L
import run_experiment as R


class ResultsLayoutTests(unittest.TestCase):
    def test_completed_training_identity_and_prompt_order_are_preserved(self):
        original = R.resolve(['split_v1/training'])
        for model in L.MODELS:
            for variant in L.VARIANTS:
                with self.subTest(model=model, variant=variant):
                    folder = L.current_folder(model, variant)
                    config = R.load(folder / 'experiment.json')
                    train = R.load(folder / 'seed-0/train.json')
                    self.assertEqual(R.arm_base(folder), train['arm'].removesuffix('-s0'))
                    self.assertEqual(R.resolve(R.expand(config)['training']), original)
                    self.assertEqual(config['split'], 'split_v2')
                    self.assertEqual(len(train['steps']), 12)
                    expected_start = L.current_folder(model, 'gated') if config.get('start_from') else folder
                    self.assertEqual(R.start_base(folder), R.arm_base(expected_start))

    def test_current_and_legacy_evaluation_paths(self):
        self.assertEqual(L.evaluation_folder(Path('/x/results/luna/gated'), 'split_v2'),
                         Path('/x/results/luna/gated/evaluation'))
        self.assertEqual(L.evaluation_folder(Path('/x/train_split_v1'), 'split_v2'),
                         Path('/x/train_split_v1/eval/split_v2'))

    def test_future_cluster_import_does_not_recreate_ambiguous_folders(self):
        old = L.legacy_folder('gpt-6-luna', 'train_split_v1_no_gate_memory')
        target = Path('rsi/results/luna/memory')
        self.assertEqual(L.import_path(old / 'eval/split_v2/summary.json'), target / 'evaluation/summary.json')
        self.assertEqual(L.import_path(old / 'seed-0/training/step-1/step.json'),
                         target / 'seed-0/training/step-1/step.json')
        self.assertEqual(L.import_path(old / 'seed-0/summary.json'),
                         Path('rsi/results/split_v1/luna/memory/seed-0/summary.json'))


if __name__ == '__main__':
    unittest.main()
