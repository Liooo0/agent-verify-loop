"""Offline unit tests for agent-verify-loop (process-group kill, bounded capture, locking, classification)."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import verify_loop as vl  # noqa: E402


class TestVerifyLoopCore(unittest.TestCase):
    def test_timeout_kills_entire_process_group_including_grandchild(self):
        """P0-1 regression: timed-out shell spawning a grandchild sleep must not block or leak processes."""
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "grandchild.pid"
            # Spawn a background child process holding stdout open, then wait
            cmd = f"sleep 60 & echo $! > {pid_file}; wait"
            t0 = time.monotonic()
            res = vl.run_cmd(cmd, cwd=Path(td), timeout=1, shell=True)
            elapsed = time.monotonic() - t0

            self.assertNotEqual(res.returncode, 0)
            self.assertLess(elapsed, 10.0, f"run_cmd hung for {elapsed:.1f}s instead of killing process group")
            if pid_file.exists():
                gc_pid = int(pid_file.read_text().strip())
                time.sleep(0.2)
                alive = True
                try:
                    os.kill(gc_pid, 0)
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    alive = True
                self.assertFalse(alive, f"Grandchild process {gc_pid} survived process-group kill!")

    def test_bounded_stream_capture_prevents_oom(self):
        """P0-1 regression: huge stdout must be drained without hanging and capped strictly at MAX_CAPTURE_BYTES."""
        with tempfile.TemporaryDirectory() as td:
            # Emit ~6MB of stdout (> 4MB MAX_CAPTURE_BYTES)
            cmd = [sys.executable, "-c", "import sys; sys.stdout.write('A' * (6 * 1024 * 1024))"]
            res = vl.run_cmd(cmd, cwd=Path(td), timeout=15)
            self.assertEqual(res.returncode, 0)
            self.assertEqual(len(res.stdout.encode("utf-8")), vl.MAX_CAPTURE_BYTES)
            self.assertIn("[TRUNCATED] stdout", res.stderr)

    def test_acquire_job_lock_prevents_concurrent_runs(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "job.lock"
            fp = vl.acquire_job_lock(lock_path)
            try:
                with self.assertRaises(RuntimeError):
                    vl.acquire_job_lock(lock_path)
            finally:
                fp.close()
            # Re-acquiring after release must succeed
            fp2 = vl.acquire_job_lock(lock_path)
            fp2.close()

    def test_env_error_classification(self):
        self.assertTrue(vl.ENV_ERROR_PATTERN.search("HTTP 429 Too Many Requests"))
        self.assertTrue(vl.ENV_ERROR_PATTERN.search("Connection reset by peer"))
        self.assertTrue(vl.ENV_ERROR_PATTERN.search("[TIMEOUT] exceeded 120s"))
        self.assertIsNone(vl.ENV_ERROR_PATTERN.search("AssertionError: expected 42 got 41"))

    def test_atomic_write_json_and_append_event(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"
            vl.atomic_write_json(p, {"status": "running", "attempt": 1})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["attempt"], 1)

            ev = Path(td) / "events.jsonl"
            vl.append_event(ev, "verify_pass", duration=1.23)
            lines = ev.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["event"], "verify_pass")


if __name__ == "__main__":
    unittest.main()
