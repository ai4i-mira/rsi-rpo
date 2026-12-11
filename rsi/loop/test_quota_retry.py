"""Offline quota simulations: no real waits, agents, SSH, Slurm or Git writes.

python -m unittest discover -s rsi/loop -p test_quota_retry.py -v
"""
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quota_retry as Q
import loop as L
import run_improver as I

CODEX = "You’ve hit your usage limit. Try again at 5:25 PM."
CLAUDE = "You've hit your 5-hour limit · resets 3:20pm (Europe/Rome)"


def failed_run(root, name, message, *, is_error=True):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.txt").write_text(f"is_error={is_error} terminal_reason=error", encoding="utf-8")
    (folder / "result.json").write_text(json.dumps({"is_error": is_error, "error": message}), encoding="utf-8")


class FakeClock:
    def __init__(self):
        self.seconds = 0
        self.sleeps = []

    def clock(self):
        return self.seconds

    def now(self):
        return dt.datetime(2026, 11, 16, 13, 0, tzinfo=Q.UTC) + dt.timedelta(seconds=self.seconds)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.seconds += seconds


class DetectionTests(unittest.TestCase):
    def test_only_explicit_provider_quota_errors_are_recognized(self):
        for message in [CODEX, CLAUDE, "You've hit your limit · resets 3pm", "You've hit your weekly limit."]:
            self.assertEqual(Q.quota_message(message), message)
        for message in ["HTTP 429", "rate_limit_exceeded", "Invalid authentication token",
                        "solver crashed", "The prompt says: " + CODEX, "Quota exceeded on disk"]:
            self.assertIsNone(Q.quota_message(message))
        self.assertIsNone(Q.result_quota({"is_error": False, "result": CODEX}))
        self.assertEqual(Q.result_quota({"is_error": True, "result": CLAUDE}), CLAUDE)
        self.assertIsNone(Q.result_quota({"result": CODEX}))

    def test_codex_events_ignore_agent_text_and_mixed_failures(self):
        text = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": CODEX}})
        self.assertIsNone(Q.codex_quota(text))
        text += "\n" + json.dumps({"type": "turn.failed", "error": {"message": CODEX}})
        self.assertEqual(Q.codex_quota(text), CODEX)
        text += "\n" + json.dumps({"type": "error", "message": "credentials expired"})
        self.assertIsNone(Q.codex_quota(text))

    def test_plain_codex_limit_message_from_stdout_or_stderr(self):
        # The provider message (including the curly apostrophe) matches today's
        # recorded Codex limit; the non-JSON CLI may prefix it with ERROR:.
        self.assertEqual(Q.codex_text_quota(CODEX, ""), CODEX)
        self.assertEqual(Q.codex_text_quota("OpenAI Codex\n", "ERROR: " + CODEX), "ERROR: " + CODEX)
        self.assertIsNone(Q.codex_text_quota("The prompt quotes: " + CODEX, ""))
        self.assertIsNone(Q.codex_text_quota(CODEX, "ERROR: invalid credentials"))

    def test_mixed_errors_and_missing_results_block_auto_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            failed_run(root, "P1", CODEX)
            failed_run(root, "P2", CODEX, is_error=False)
            self.assertEqual(Q.batch_quota(root), [CODEX])
            failed_run(root, "P3", "connection refused")
            self.assertIsNone(Q.batch_quota(root))
            failed_run(root, "P3", CODEX)
            (root / "P3/result.json").unlink()
            self.assertIsNone(Q.batch_quota(root))


class WaitTests(unittest.TestCase):
    def waiter(self, root, clock):
        return Q.Waiter(root / "quota.json", "gpt-6-luna", now=clock.now, sleep=clock.sleep, clock=clock.clock)

    def test_reset_passed_during_batch_retries_in_two_minutes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1"}, clear=True), \
                patch.object(Q, "ZoneInfo", return_value=dt.timezone(dt.timedelta(hours=1))):
            clock = FakeClock()
            clock.seconds = 85 * 60  # 15:25 Rome; message says reset at 15:20.
            start = clock.seconds
            waiter = self.waiter(Path(tmp), clock)
            waiter.wait(Q.QuotaExceeded([CLAUDE]))
            self.assertEqual(clock.seconds - start, 120)
            state = json.loads((Path(tmp) / "quota.json").read_text())
            self.assertEqual(state["retry_at"], "2026-11-16T14:27:00+00:00")
            self.assertEqual(state["state"], "retrying")

    def test_explicit_tomorrow_is_not_mistaken_for_recent_reset(self):
        with patch.object(Q, "ZoneInfo", return_value=dt.timezone(dt.timedelta(hours=1))):
            now = dt.datetime(2026, 11, 16, 14, 25, tzinfo=Q.UTC)
            message = "You've hit your limit. Try again at 3:20pm tomorrow (Europe/Rome)"
            self.assertEqual(Q.reset_at(message, now), dt.datetime(2026, 11, 17, 14, 20, tzinfo=Q.UTC))

    def test_overnight_reset_and_six_hour_boundary_keep_next_day(self):
        with patch.object(Q, "ZoneInfo", return_value=dt.timezone(dt.timedelta(hours=1))):
            now = dt.datetime(2026, 11, 16, 22, 50, tzinfo=Q.UTC)  # 23:50 Rome
            message = "You've hit your limit · resets 1:20am (Europe/Rome)"
            self.assertEqual(Q.reset_at(message, now), dt.datetime(2026, 11, 17, 0, 20, tzinfo=Q.UTC))
            now = dt.datetime(2026, 11, 16, 20, 20, tzinfo=Q.UTC)  # Exactly six hours after 15:20 Rome
            self.assertEqual(Q.reset_at(CLAUDE, now), dt.datetime(2026, 11, 17, 14, 20, tzinfo=Q.UTC))

    def test_known_reset_clock_and_buffer_without_real_waits(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1", "RPOD_QUOTA_TIMEZONE": "Europe/Rome"}, clear=True), \
                patch.object(Q, "ZoneInfo", return_value=dt.timezone(dt.timedelta(hours=1))):
            clock = FakeClock()
            waiter = self.waiter(Path(tmp), clock)
            waiter.wait(Q.QuotaExceeded([CLAUDE]))
            self.assertEqual(clock.seconds, 82 * 60)  # 14:00 Rome -> 15:22 Rome
            self.assertLessEqual(max(clock.sleeps), 60)
            state = json.loads((Path(tmp) / "quota.json").read_text())
            self.assertEqual(state["state"], "retrying")
            self.assertEqual(state["retry_at"], "2026-11-16T14:22:00+00:00")
            self.assertEqual(Q.reset_at(CODEX, clock.now()).hour, 16)  # 17:25 Rome

    def test_unknown_reset_backs_off_and_stops_at_budget(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1"}, clear=True):
            clock = FakeClock()
            waiter = self.waiter(Path(tmp), clock)
            failure = Q.QuotaExceeded(["You've hit your usage limit."])
            for expected in [1800, 3600, 7200, 7200]:
                before = clock.seconds
                waiter.wait(failure)
                self.assertEqual(clock.seconds - before, expected)
            with self.assertRaisesRegex(RuntimeError, "budget"):
                for _ in range(8):
                    waiter.wait(failure)
            self.assertLessEqual(waiter.waited, 12 * 3600)
            self.assertLessEqual(waiter.attempt, 8)

    def test_disabled_and_insufficient_slurm_time_do_not_wait(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            clock = FakeClock()
            waiter = self.waiter(Path(tmp), clock)
            with self.assertRaises(Q.QuotaExceeded):
                waiter.wait(Q.QuotaExceeded([CODEX]))
            self.assertEqual(clock.sleeps, [])
            with patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1", "SLURM_JOB_END_TIME": str(clock.now().timestamp() + 600)}):
                with self.assertRaisesRegex(RuntimeError, "Slurm"):
                    waiter.wait(Q.QuotaExceeded(["You've hit your usage limit."]))
            self.assertEqual(clock.sleeps, [])

    def test_interrupted_wait_is_recorded_and_does_not_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1"}, clear=True):
            clock = FakeClock()
            waiter = self.waiter(Path(tmp), clock)
            waiter.sleep = Mock(side_effect=KeyboardInterrupt)
            with self.assertRaises(KeyboardInterrupt):
                waiter.wait(Q.QuotaExceeded(["You've hit your usage limit."]))
            self.assertEqual(json.loads((Path(tmp) / "quota.json").read_text())["state"], "wait_interrupted")

    def test_bad_clocks_and_unknown_timezone_fall_back(self):
        now = FakeClock().now()
        self.assertIsNone(Q.reset_at("You've hit your limit, resets 25:99pm", now))
        self.assertIsNone(Q.reset_at("You've hit your limit, resets Nov 23", now))
        self.assertIsNone(Q.reset_at("You've hit your limit, resets 23", now))
        self.assertIsNone(Q.reset_at("You've hit your limit, resets 23 requests", now))
        with patch.object(Q, "ZoneInfo", side_effect=Q.ZoneInfoNotFoundError):
            self.assertIsNone(Q.reset_at(CLAUDE, now))

    def test_machine_local_timezone_is_used_without_an_override(self):
        now = FakeClock().now()
        target = now.astimezone() + dt.timedelta(hours=1)
        message = "You've hit your limit. Try again at " + target.strftime("%H:%M")
        with patch.dict(os.environ, {}, clear=True), patch.object(Q, "ZoneInfo", side_effect=AssertionError("unexpected named zone")):
            self.assertEqual(Q.reset_at(message, now), target.astimezone(Q.UTC))

    def test_hour_with_am_pm_is_valid_without_minutes(self):
        with patch.object(Q, "ZoneInfo", return_value=Q.UTC):
            target = Q.reset_at("You've hit your limit, resets 3pm (Etc/UTC)", FakeClock().now())
            self.assertEqual(target, dt.datetime(2026, 11, 16, 15, 0, tzinfo=Q.UTC))


class BatchTests(unittest.TestCase):
    def test_quota_exit_one_can_retry_but_other_failures_still_stop(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1"}):
            root = Path(tmp)
            failed_run(root / "test-results/rpod-batch/b", "P1", CODEX)
            # The existing batch script may stop launching prompts early (exit 1).
            done = subprocess.CompletedProcess(["bash", "scripts/run-rpod-batch.sh"], 1)

            def stopped(*args, **kwargs):
                kwargs["stdout"].write("Codex usage limit reached in P1; not starting more runs.\n")
                return done

            with patch.object(L, "REPO", root), patch.object(L.subprocess, "run", side_effect=stopped):
                with self.assertRaises(Q.QuotaExceeded):
                    L.run_batch("commit", [{"id": "P1"}, {"id": "P2"}], "b", root)
                failed_run(root / "test-results/rpod-batch/b", "P2", "network connection refused")
                with self.assertRaises(subprocess.CalledProcessError):
                    L.run_batch("commit", [{"id": "P1"}, {"id": "P2"}], "b", root)

    def test_retry_wait_keeps_failed_evidence_and_grades_only_successful_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "test-results/rpod-batch/b"
            calls = []

            def run(*args):
                calls.append("run")
                raw.mkdir(parents=True)
                (raw / "evidence.txt").write_text("quota")
                if len(calls) == 1:
                    raise Q.QuotaExceeded([CODEX])

            grade = Mock(return_value=[{"prompt": "P1", "verdict": "pass"}])

            def wait(failure):
                self.assertTrue((raw / "evidence.txt").exists())
                grade.assert_not_called()

            with patch.object(L, "REPO", root), patch.object(L, "GRADING", root / "grading"), \
                    patch.object(L, "cleanup"), patch.object(L, "run_batch", side_effect=run), \
                    patch.object(L, "grade", grade), patch.object(Q, "Waiter") as waiter:
                waiter.return_value.wait.side_effect = wait
                rows = L.graded_rows("commit", [{"id": "P1"}], "b", root, reuse=True)
                self.assertEqual(rows[0]["verdict"], "pass")
                self.assertEqual(len(calls), 2)
                grade.assert_called_once_with("b")
                waiter.return_value.wait.assert_called_once()

    def test_unrelated_batch_failure_does_not_wait_or_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(L, "REPO", root), patch.object(L, "GRADING", root / "grading"), \
                    patch.object(L, "cleanup"), patch.object(L, "run_batch", side_effect=SystemExit("solver error")), \
                    patch.object(L, "grade") as grade, patch.object(Q, "Waiter") as waiter:
                with self.assertRaises(SystemExit):
                    L.graded_rows("commit", [], "b", root)
                waiter.return_value.wait.assert_not_called()
                grade.assert_not_called()


class ImproverTests(unittest.TestCase):
    def test_plain_codex_improver_failure_waits_then_recovers(self):
        for stream in ("stdout", "stderr"):
            with self.subTest(stream=stream), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1", "IMPROVER_CMD": ""}):
                folder = Path(tmp) / "improver"
                folder.mkdir()
                calls = []

                def call(*args):
                    calls.append(1)
                    if len(calls) == 1:
                        text = "ERROR: " + CODEX
                        return subprocess.CompletedProcess([], 1, text if stream == "stdout" else "", text if stream == "stderr" else "")
                    (folder / "candidates.json").write_text('[{"rule":"valid"}]')
                    return subprocess.CompletedProcess([], 0, "done", "")

                with patch.object(I, "MODEL", "gpt-6.1-sol"), patch.object(I, "_codex", side_effect=call), \
                        patch.object(Q, "Waiter") as waiter:
                    self.assertEqual(I.run(folder, 1), [{"rule": "valid"}])
                    self.assertEqual(len(calls), 2)
                    waiter.return_value.wait.assert_called_once()

    def test_plain_codex_fallback_requires_nonzero_exit_and_missing_candidates(self):
        for with_candidates, exit_code in [(False, 0), (True, 124)]:
            with self.subTest(with_candidates=with_candidates, exit_code=exit_code), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1", "IMPROVER_CMD": ""}):
                folder = Path(tmp) / "improver"
                folder.mkdir()
                if with_candidates:
                    (folder / "candidates.json").write_text('[{"rule":"valid"}]')
                done = subprocess.CompletedProcess([], exit_code, CODEX, "")
                with patch.object(I, "MODEL", "gpt-6.1-sol"), patch.object(I, "_codex", return_value=done), \
                        patch.object(Q, "Waiter") as waiter:
                    if with_candidates:
                        self.assertEqual(I.run(folder, 1), [{"rule": "valid"}])
                    else:
                        with self.assertRaises(RuntimeError):
                            I.run(folder, 1)
                    waiter.return_value.wait.assert_not_called()

    def test_quota_does_not_become_model_mismatch_when_claude_omits_usage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1"}):
            folder = Path(tmp) / "improver"
            folder.mkdir()
            done = subprocess.CompletedProcess([], 1, json.dumps({"is_error": True, "result": CLAUDE}), "")
            with patch.object(I, "MODEL", "claude-sonnet-5-5"), patch.object(I.subprocess, "run", return_value=done):
                self.assertEqual(I._claude(folder, "prompt").quota_message, CLAUDE)

    def test_improver_preserves_bad_attempt_and_rejects_stale_candidates(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RPOD_QUOTA_RETRY": "1"}):
            folder = Path(tmp) / "improver"
            folder.mkdir()
            quota = subprocess.CompletedProcess([], 1, CLAUDE, "")
            quota.quota_message = CLAUDE
            calls = []

            def call(*args):
                calls.append(1)
                if len(calls) == 1:
                    (folder / "candidates.json").write_text('[{"rule":"partial"}]')
                    return quota
                self.assertFalse((folder / "candidates.json").exists())
                (folder / "candidates.json").write_text('[{"rule":"valid"}]')
                return subprocess.CompletedProcess([], 0, "done", "")

            with patch.object(I, "MODEL", "claude-sonnet-5-5"), patch.object(I, "_claude", side_effect=call), \
                    patch.object(I, "_custom", side_effect=AssertionError("custom command not allowed")), \
                    patch.dict(os.environ, {"IMPROVER_CMD": ""}), patch.object(Q, "Waiter") as waiter:
                self.assertEqual(I.run(folder, 1), [{"rule": "valid"}])
                waiter.return_value.wait.assert_called_once()
                self.assertEqual(len(list(folder.parent.glob("improver.quota-*.candidates.json"))), 1)


class LauncherTests(unittest.TestCase):
    def test_quota_retry_flag_is_opt_in_and_not_passed_to_experiment_cli(self):
        bash = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else Path(shutil.which("bash") or "/bin/bash")
        if not bash.exists():
            self.skipTest("Bash not available")
        scratch = HERE.parents[1] / "test-results"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            capture = Path(tmp) / "remote.txt"
            for flag, value in [("--quota-retry", "1"), ("", "0")]:
                capture.unlink(missing_ok=True)
                text = f'''git() {{ echo tester; }}
ssh() {{ cat > "{capture.as_posix()}"; echo simulated; }}
set -- submit rsi/results/gpt-6-luna/self_improvement/full_skill/train_split_v1 0 {flag} --concurrency 7 --evaluate split_v2
source "{(HERE / 'hpc/hpc.sh').as_posix()}"
'''
                done = subprocess.run([str(bash), "-s"], input=text, text=True, capture_output=True, timeout=20)
                self.assertEqual(done.returncode, 0, done.stderr)
                remote = capture.read_text()
                self.assertIn("RPOD_CONCURRENCY=7,RPOD_QUOTA_RETRY=" + value, remote)
                self.assertNotIn("--quota-retry", remote)
                self.assertIn("--seed 0 --evaluate split_v2", remote)


if __name__ == "__main__":
    unittest.main()
