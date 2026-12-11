"""Offline Linux process tests; no agents, cluster, or experiment worktrees.

python -m unittest discover -s scripts -p test_worktree_lifecycle.py -v
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import isolation_settings as iso


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux flock")
class LinuxLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name) / "worktrees"
        self.base.mkdir()
        self.lock = self.base.with_name(self.base.name + ".lifecycle.lock")

    def try_lock(self, exclusive):
        code = """import fcntl,sys
with open(sys.argv[1], 'a') as f:
    try:
        fcntl.flock(f, (fcntl.LOCK_EX if sys.argv[2]=='ex' else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(73)
"""
        return subprocess.run([sys.executable, "-c", code, str(self.lock),
                               "ex" if exclusive else "sh"], check=False).returncode

    def test_active_batches_share_lock_but_block_cleanup(self):
        with iso.worktree_guard(self.base):
            self.assertEqual(self.try_lock(False), 0)
            self.assertEqual(self.try_lock(True), 73)
        self.assertEqual(self.try_lock(True), 0)

    def test_cleanup_blocks_new_batches_and_other_cleanup(self):
        with iso.worktree_guard(self.base, exclusive=True):
            self.assertEqual(self.try_lock(False), 73)
            self.assertEqual(self.try_lock(True), 73)
        self.assertEqual(self.try_lock(False), 0)

    def test_exception_releases_lock(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with iso.worktree_guard(self.base):
                raise RuntimeError("interrupted")
        self.assertEqual(self.try_lock(True), 0)

    def test_killed_process_releases_lock(self):
        code = """import pathlib,sys
sys.path.insert(0,sys.argv[1])
import isolation_settings as iso
with iso.worktree_guard(pathlib.Path(sys.argv[2])):
    print('locked',flush=True)
    sys.stdin.read()
"""
        child = subprocess.Popen([sys.executable, "-c", code, str(Path(__file__).parent), str(self.base)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "locked")
            self.assertEqual(self.try_lock(True), 73)
            child.kill()
            child.wait(timeout=10)
            self.assertEqual(self.try_lock(True), 0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
            child.stdin.close()
            child.stdout.close()

    def test_bash_batch_lock_matches_python_cleanup_lock(self):
        # Run the actual launcher preamble, stopping before Git or any agent.
        script = Path(__file__).with_name("run-rpod-batch.sh")
        preamble = script.read_text().split("# Repos the batch is launched from")[0]
        code = "import fcntl,sys\nf=open(sys.argv[1], 'a')\ntry: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError: sys.exit(73)"
        env = dict(os.environ, WORKTREE_BASE=str(self.base),
                   BATCH_ID="offline-lifecycle-test",
                   BASE_BRANCH="unused", PROMPTS_FILE="unused")
        # Keep mkdir's output inside the temporary test directory too.
        preamble = preamble.replace('RESULTS_DIR="$REPO_ROOT/test-results/rpod-batch/${BATCH_ID}"',
                                    'RESULTS_DIR="$WORKTREE_BASE/results"')
        import shlex
        command = " ".join(shlex.quote(x) for x in [sys.executable, "-c", code, str(self.lock)])
        done = subprocess.run(["bash", "-c", preamble + "\n" + command], env=env,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 73, done.stderr)
        self.assertEqual(self.try_lock(True), 0)

    def test_symlink_base_uses_same_lock(self):
        alias = self.base.parent / "alias"
        alias.symlink_to(self.base, target_is_directory=True)
        with iso.worktree_guard(alias):
            self.assertEqual(self.try_lock(True), 73)


class CompatibilityTests(unittest.TestCase):
    def test_windows_does_not_create_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "worktrees"
            with patch.object(iso.sys, "platform", "win32"):
                with iso.worktree_guard(base, exclusive=True):
                    self.assertFalse(base.exists())
            self.assertFalse(base.with_name(base.name + ".lifecycle.lock").exists())

    def test_guard_does_not_change_permissions(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "worktrees"
            own = base / "own"
            own.mkdir(parents=True)
            (base / "other").mkdir()
            before = iso.codex_profile(own, base, [])
            with iso.worktree_guard(base):
                self.assertEqual(iso.codex_profile(own, base, []), before)
            self.assertEqual(iso.codex_profile(own, base, []), before)


if __name__ == "__main__":
    unittest.main()
