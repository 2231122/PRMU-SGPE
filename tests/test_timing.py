import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import read_json
from timing import record_timing


class TimingTests(unittest.TestCase):
    def test_history_nested_phases_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timings.json"
            with patch("timing.perf_counter", side_effect=[0, 1, 3, 5, 6, 7]):
                with record_timing(path, "model_base"):
                    with record_timing(path, "base_text", new_samples=2):
                        pass
                with record_timing(path, "base_text", new_samples=0, cache_only=True):
                    pass
            data = read_json(path)
            self.assertEqual(len(data["attempts"]), 3)
            self.assertEqual(data["summary"]["base_text"]["recorded_wall_seconds"], 3)
            self.assertEqual(data["summary"]["model_base"]["recorded_wall_seconds"], 5)
            self.assertEqual(data["summary"]["base_text"]["new_samples"], 2)
            self.assertEqual(data["summary"]["base_text"]["cache_only_attempts"], 1)
            self.assertFalse(data["training_executed"])

    def test_failure_and_interrupt_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timings.json"
            for error, status in ((ValueError("failed"), "failed"), (KeyboardInterrupt(), "interrupted")):
                with self.assertRaises(type(error)):
                    with record_timing(path, "worker", new_samples=None):
                        raise error
                event = read_json(path)["attempts"][-1]
                self.assertEqual(event["status"], status)
                self.assertGreaterEqual(event["wall_seconds"], 0)
                self.assertTrue(event["finished_at"].endswith("+08:00"))


if __name__ == "__main__":
    unittest.main()
