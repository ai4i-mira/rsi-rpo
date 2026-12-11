"""Offline checks: no SSH, Slurm, model calls, or real experiment writes.

python -m unittest discover -s rsi/loop/hpc -p test_campaign.py -v
"""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign as C


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def summary(versions, scores):
    # Three prompts and three repetitions, with internally consistent counts.
    rows = {}
    for key, counts in scores.items():
        per_run = [sum(n > k for n in counts) for k in range(3)]
        rows[key] = {"of": 3, "passes_per_run": per_run,
                     "prompts": dict(zip(["P01", "P02", "P03"], counts))}
    return {"split": C.SPLIT, "model": "gpt-6-luna", "runs": 3,
            "versions": versions.copy(), "sets": {"validation": rows}}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.versions = dict(start="a" * 40, s0_epoch1="b" * 40,
                             s0_epoch2="c" * 40, s0_epoch3="d" * 40)
        self.ids = ["P01", "P02", "P03"]
        self.data = summary(self.versions, dict(start=[1, 1, 1], s0_epoch1=[2, 1, 1],
                                               s0_epoch2=[3, 3, 2], s0_epoch3=[2, 2, 2]))

    def test_selects_intermediate_epoch_without_using_test_scores(self):
        self.data["sets"]["test_improvement"] = {"s0_epoch3": {"passes_per_run": [999]}}
        result = C.choose_validation(self.data, self.versions, self.ids)
        self.assertEqual(result["selected_version"], "s0_epoch2")
        self.assertEqual(result["selected_commit"], "c" * 40)

    def test_ties_prefer_start_then_earliest_epoch(self):
        data = summary(self.versions, {k: [2, 2, 2] for k in self.versions})
        self.assertEqual(C.choose_validation(data, self.versions, self.ids)["selected_version"], "start")
        data["sets"]["validation"]["start"] = self.data["sets"]["validation"]["start"]
        self.assertEqual(C.choose_validation(data, self.versions, self.ids)["selected_version"], "s0_epoch1")

    def test_incomplete_stale_or_inconsistent_validation_cannot_select(self):
        changes = [
            lambda x: x.update(runs=2),
            lambda x: x.update(split="split_v1"),
            lambda x: x["versions"].update(s0_epoch2="wrong"),
            lambda x: x["sets"]["validation"]["s0_epoch2"].update(passes_per_run=[3, 3]),
            lambda x: x["sets"]["validation"]["s0_epoch2"]["prompts"].pop("P01"),
            lambda x: x["sets"]["validation"]["s0_epoch2"].update(passes_per_run=[0, 0, 0]),
        ]
        for change in changes:
            data = copy.deepcopy(self.data)
            change(data)
            with self.subTest(change=change), self.assertRaises(ValueError):
                C.choose_validation(data, self.versions, self.ids)


class TrainingCheckpointTests(unittest.TestCase):
    def test_only_requested_seed_is_read_and_incomplete_training_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder / "experiment.json", {"model": "gpt-6-luna", "skill": {"commit": "start"},
                  "training": ["dummy"], "batch_size": 2, "epochs": 3})
            steps = [{"step": n, "epoch": (n - 1) // 2, "commit": str(n)} for n in range(1, 7)]
            write(folder / "seed-0/train.json", {"steps": steps, "best": "old-training-best"})
            write(folder / "seed-1/train.json", {"steps": []})
            with patch.object(C.R, "resolve", return_value=([1, 2, 3, 4], {})):
                versions = C.epoch_versions(folder, 0)
                self.assertEqual(versions, {"start": "start", "s0-epoch1": "2", "s0-epoch2": "4", "s0-epoch3": "6"})
                write(folder / "seed-0/train.json", {"steps": steps[:-1]})
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    C.epoch_versions(folder, 0)


class EvaluationTests(unittest.TestCase):
    def test_no_skill_condition_never_reuses_full_skill_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / 'experiment.json', {'model': 'gpt-6.1-sol', 'skill': {'name': 'no_skill'}})
            grading = root / 'grading'
            for k in range(1, 4):
                write(grading / f'ev-gpt-6.1-sol-aaaaaaa-split_v2-validation-r{k}' / 'graded.json',
                      {'runs': [{'prompt': 'P01', 'verdict': 'fail'}]})
            calls = []
            def graded(ref, prompts, batch, work, reuse):
                calls.append(batch)
                return [{'prompt': 'P01', 'verdict': 'pass'}]
            fake = types.SimpleNamespace(graded_rows=graded, errored_runs=lambda batch: set())
            with patch.object(C.R, 'SI', root/'si'), patch.object(C.R, 'GRADING', grading), \
                    patch.object(C.R, 'resolve', return_value=([{'id': 'P01'}], {})), \
                    patch.dict(sys.modules, {'loop': fake}), patch.dict(C.os.environ):
                out = C.evaluate_versions(root, {'model': 'gpt-6.1-sol'}, {'without_skill': 'a'*40},
                                          ['validation'], batch_tag='transfer-gated-none')
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(b.startswith('ev-transfer-gated-none-') for b in calls))
            self.assertEqual(out['sets']['validation']['without_skill']['passes_per_run'], [1, 1, 1])

    def test_cached_grades_are_reused_and_same_commit_alias_is_not_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "experiment"
            write(folder / "experiment.json", {"model": "gpt-6-luna", "skill": {"name": "full_skill"}})
            grading = root / "grading"
            commit = "a" * 40
            stem = "ev-gpt-6-luna-aaaaaaa-split_v2-validation-r"
            write(grading / (stem + "1") / "graded.json", {"runs": [
                {"prompt": "P01", "verdict": "pass"}, {"prompt": "P02", "verdict": "fail"}]})
            write(grading / (stem + "2") / "graded.json", {"runs": [
                {"prompt": "P01", "verdict": "pass"}, {"prompt": "P02", "verdict": "pending"}]})
            calls = []

            def graded(ref, prompts, batch, work, reuse):
                calls.append((ref, [p["id"] for p in prompts], batch, reuse))
                rows = [{"prompt": p["id"], "verdict": "pass"} for p in prompts]
                write(grading / batch / "graded.json", {"runs": rows})
                return rows

            fake = types.SimpleNamespace(graded_rows=graded, errored_runs=lambda batch: set())
            with patch.object(C.R, "SI", root / "si"), patch.object(C.R, "GRADING", grading), \
                    patch.object(C.R, "resolve", return_value=([{"id": "P01"}, {"id": "P02"}], {})), \
                    patch.dict(sys.modules, {"loop": fake}), patch.dict(C.os.environ):
                out = C.evaluate_versions(folder, {"model": "gpt-6-luna"},
                                          {"start": commit, "s0-epoch1": commit}, ["validation"])
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][1:], (["P02"], stem + "2-add1", True))
            self.assertEqual(calls[1][1], ["P01", "P02"])
            self.assertEqual(out["sets"]["validation"]["start"]["passes_per_run"], [1, 2, 2])
            self.assertEqual(out["sets"]["validation"]["start"], out["sets"]["validation"]["s0-epoch1"])

    def test_incompatible_summary_stops_before_any_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write(folder / "eval/split_v2/summary.json", {"model": "wrong", "split": C.SPLIT, "runs": 3})
            fake = types.SimpleNamespace(graded_rows=Mock(), errored_runs=lambda batch: set())
            with patch.dict(sys.modules, {"loop": fake}), self.assertRaises(ValueError):
                C.evaluate_versions(folder, {"model": "gpt-6-luna"}, {"start": "a"}, ["validation"])
            fake.graded_rows.assert_not_called()

    def test_batch_failure_does_not_publish_a_complete_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "experiment.json", {"model": "gpt-6-luna", "skill": {"name": "full_skill"}})
            fake = types.SimpleNamespace(graded_rows=Mock(side_effect=SystemExit("usage limit")), errored_runs=lambda batch: set())
            with patch.object(C.R, "SI", root / "si"), patch.object(C.R, "GRADING", root / "grading"), \
                    patch.object(C.R, "resolve", return_value=([{"id": "P01"}], {})), \
                    patch.dict(sys.modules, {"loop": fake}), patch.dict(C.os.environ):
                with self.assertRaises(SystemExit):
                    C.evaluate_versions(root, {"model": "gpt-6-luna"}, {"start": "abc"}, ["validation"])
            self.assertFalse((root / "eval/split_v2/summary.json").exists())


class WorkerTests(unittest.TestCase):
    def test_test_stage_freezes_selection_without_changing_training_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel = "rsi/results/gpt-6-luna/self_improvement/full_skill/train_split_v1"
            folder = root / rel
            exp = {"model": "gpt-6-luna", "skill": {"commit": "a", "name": "full_skill"},
                   "training": ["dummy"], "evaluate": False}
            write(folder / "experiment.json", exp)
            training = folder / "seed-0/train.json"
            write(training, {"best": "historic"})
            original = training.read_bytes()
            versions = {"start": "a", "s0-epoch1": "b", "s0-epoch2": "c"}
            data = summary(versions, {"start": [1, 1, 1], "s0-epoch1": [3, 3, 2], "s0-epoch2": [2, 2, 2]})
            summary_path = folder / "eval/split_v2/summary.json"
            write(summary_path, data)
            with patch.object(C.R, "REPO", root), patch.object(C.R, "inputs", return_value=(root, [], [])), \
                    patch.object(C.R, "setup_env"), patch.object(C, "epoch_versions", return_value=versions), \
                    patch.object(C.R, "resolve", return_value=([{"id": p} for p in ["P01", "P02", "P03"]], {})), \
                    patch.object(C, "evaluate_versions") as evaluate:
                C.worker("test", rel, 0)
                evaluate.assert_called_once_with(folder, C.R.expand(exp),
                                                {"start": "a", "s0-validation-best": "b"},
                                                ["test_improvement", "test_retention"])
                frozen = C.R.load(summary_path.with_name("selection-seed-0.json"))
                self.assertEqual(frozen["selected_commit"], "b")
                self.assertEqual(training.read_bytes(), original)
                data["sets"]["validation"]["start"] = data["sets"]["validation"]["s0-epoch1"]
                write(summary_path, data)
                evaluate.reset_mock()
                with self.assertRaisesRegex(ValueError, "changed"):
                    C.worker("test", rel, 0)
                evaluate.assert_not_called()

    def test_wrong_seed_or_experiment_is_rejected_before_setup(self):
        for folder, seed in [("/unreviewed", 0),
                             ("rsi/results/gpt-6-luna/self_improvement/full_skill/train_split_v1", 1)]:
            with self.subTest(folder=folder, seed=seed), patch.object(C.R, "inputs") as inputs:
                with self.assertRaises(ValueError):
                    C.worker("train", folder, seed)
                inputs.assert_not_called()


class QueueTests(unittest.TestCase):
    def test_fifteen_jobs_serialized_per_provider_with_all_validation_before_tests(self):
        jobs = C.make_plan("2026-11-16T15:25:00", "2026-11-16T17:30:00")
        self.assertEqual(len(jobs), 15)
        self.assertEqual([sum(j["stage"] == stage for j in jobs) for stage in ["train", "validate", "test"]], [3, 6, 6])
        self.assertTrue(all(j["seed"] == 0 and j["concurrency"] == 20 for j in jobs))
        for provider in C.MODELS:
            chain = [j for j in jobs if j["id"].startswith(provider)]
            self.assertIsNone(chain[0]["afterok"])
            for before, after in zip(chain, chain[1:]):
                self.assertEqual(after["afterok"], before["id"])
            self.assertLess(max(i for i, j in enumerate(chain) if j["stage"] == "validate"),
                            min(i for i, j in enumerate(chain) if j["stage"] == "test"))

    def test_script_guards_duplicates_stale_code_and_past_times(self):
        jobs = C.make_plan("2026-11-16T15:25:00", "2026-11-16T17:30:00")
        script = C.submit_script(jobs, "reviewed-campaign")
        self.assertEqual(script.count("jid=$(sbatch"), 15)
        self.assertEqual(script.count("--dependency="), 13)
        self.assertIn("noclobber", script)
        self.assertIn("sha256sum", script)
        self.assertIn("Queue is not empty", script)
        self.assertIn("start time has passed", script)
        self.assertIn("set -euo pipefail", script)
        self.assertNotIn("git pull", script)
        self.assertNotIn("scancel", script)
        with self.assertRaises(ValueError):
            C.submit_script(jobs, "bad;name")

    def test_quota_retry_is_explicit_for_every_job_and_defaults_off(self):
        for enabled in (False, True):
            jobs = C.make_plan("2099-11-16T15:25:00", "2099-11-16T17:30:00", quota_retry=enabled)
            self.assertTrue(all(j["quota_retry"] is enabled for j in jobs))
            script = C.submit_script(jobs, "quota-plan")
            self.assertEqual(script.count("RPOD_QUOTA_RETRY=" + str(int(enabled))), 15)
            self.assertNotIn("RPOD_QUOTA_RETRY=" + str(int(not enabled)), script)

    def simulate_submission(self, root, fail_at=None, quota_retry=False):
        """Run the emitted Bash with shell functions replacing every Slurm command."""
        bash = Path("C:/Program Files/Git/bin/bash.exe")
        if not bash.exists():
            bash = Path(shutil.which("bash") or "/bin/bash")
        if not bash.exists():
            self.skipTest("Bash is unavailable")
        jobs = C.make_plan("2099-11-16T15:25:00", "2099-11-16T17:30:00", quota_retry=quota_retry)
        for job in jobs:
            clone = job["folder"].removeprefix("rsi/results/").replace("/self_improvement/", "_").replace("/", "_") + "-s0"
            d = root / "runs" / clone
            write(d / job["folder"] / "experiment.json", {})
            dest = d / "rsi/loop/hpc"
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("campaign.py", "campaign.sbatch"):
                shutil.copyfile(C.HERE / name, dest / name)
        script = C.submit_script(jobs, "offline-test")
        script = script.replace('root="$HOME/work/runs"', f'root="{(root / "runs").as_posix()}"')
        script = script.replace('manifest="$HOME/work/campaigns/offline-test.tsv"',
                                f'manifest="{(root / "manifest.tsv").as_posix()}"')
        log = root / "fake-sbatch.log"
        if not log.exists():
            log.touch()
        prefix = f'''
module() {{ :; }}
squeue() {{ :; }}
sbatch() {{
    count=$(wc -l < "{log.as_posix()}")
    if [[ "$((count + 1))" == "{fail_at}" ]]; then return 1; fi
    printf '%s\\n' "$*" >> "{log.as_posix()}"
    echo "$((90000 + count + 1))"
}}
'''
        result = subprocess.run([str(bash), "-s"], input=prefix + script,
                                text=True, encoding="utf-8", capture_output=True, timeout=30)
        return result, log.read_text().splitlines()

    def test_emitted_script_submits_exact_dependencies_and_refuses_resubmission_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, calls = self.simulate_submission(root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(calls), 15)
            self.assertNotIn("--dependency=", calls[0])
            self.assertIn("--dependency=afterok:90001", calls[1])
            self.assertNotIn("--dependency=", calls[8])  # independent Luna chain
            self.assertIn("--dependency=afterok:90009", calls[9])
            self.assertIn("--dependency=afterok:90014", calls[14])
            result, calls = self.simulate_submission(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already submitted", result.stderr)
            self.assertEqual(len(calls), 15)

    def test_submission_failure_stops_and_keeps_already_submitted_ids_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, calls = self.simulate_submission(root, fail_at=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(len(calls), 4)
            manifest = (root / "manifest.tsv").read_text().splitlines()
            self.assertEqual(len(manifest), 5)  # header and four actual job IDs
            self.assertTrue(manifest[-1].endswith("90004"))

    def test_enabled_quota_flag_reaches_simulated_sbatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self.simulate_submission(Path(tmp), quota_retry=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(calls), 15)
            self.assertTrue(all("RPOD_QUOTA_RETRY=1" in call for call in calls))


if __name__ == "__main__":
    unittest.main()
