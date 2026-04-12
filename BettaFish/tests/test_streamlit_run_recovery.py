from datetime import datetime, timedelta
import tempfile
import unittest
from pathlib import Path

from utils.streamlit_run_recovery import (
    load_run_state,
    save_run_state,
    should_resume_interrupted_run,
    update_run_state,
)


class StreamlitRunRecoveryTestCase(unittest.TestCase):
    def test_should_resume_when_matching_run_is_stale(self):
        now = datetime(2026, 4, 11, 0, 20, 0)
        state = {
            "query": "全红婵 网暴",
            "status": "running",
            "attempt": 1,
            "retry_count": 0,
            "heartbeat_at": (now - timedelta(seconds=45)).isoformat(),
        }

        decision = should_resume_interrupted_run(
            "全红婵 网暴",
            state,
            now=now,
            stale_after_seconds=20,
            max_retries=2,
        )

        self.assertTrue(decision["resume"])
        self.assertEqual(decision["next_attempt"], 2)
        self.assertEqual(decision["next_retry_count"], 1)
        self.assertEqual(decision["reason"], "stale_running_session")

    def test_should_not_resume_when_matching_run_is_fresh(self):
        now = datetime(2026, 4, 11, 0, 20, 0)
        state = {
            "query": "全红婵 网暴",
            "status": "running",
            "attempt": 1,
            "retry_count": 0,
            "heartbeat_at": (now - timedelta(seconds=5)).isoformat(),
        }

        decision = should_resume_interrupted_run(
            "全红婵 网暴",
            state,
            now=now,
            stale_after_seconds=20,
            max_retries=2,
        )

        self.assertFalse(decision["resume"])
        self.assertEqual(decision["reason"], "run_still_active")

    def test_should_not_resume_for_different_query(self):
        state = {
            "query": "陈芋汐 网暴",
            "status": "running",
            "attempt": 1,
            "retry_count": 0,
            "heartbeat_at": "2026-04-11T00:19:00",
        }

        decision = should_resume_interrupted_run(
            "全红婵 网暴",
            state,
            now=datetime(2026, 4, 11, 0, 20, 0),
        )

        self.assertFalse(decision["resume"])
        self.assertEqual(decision["reason"], "query_mismatch")

    def test_save_and_update_run_state_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            save_run_state(output_dir, {"query": "全红婵 网暴", "status": "running"})
            update_run_state(output_dir, stage="initial_summary", heartbeat_at="2026-04-11T00:20:00")

            state = load_run_state(output_dir)

            self.assertEqual(state["query"], "全红婵 网暴")
            self.assertEqual(state["status"], "running")
            self.assertEqual(state["stage"], "initial_summary")
            self.assertEqual(state["heartbeat_at"], "2026-04-11T00:20:00")


if __name__ == "__main__":
    unittest.main()
