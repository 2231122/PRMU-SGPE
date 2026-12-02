import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from terminal import print_metrics, run_logged


class TerminalTests(unittest.TestCase):
    def run_worker(self, code):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "worker.log"
            terminal = io.StringIO()
            with contextlib.redirect_stderr(terminal):
                status = run_logged([sys.executable, "-c", code], os.environ.copy(), log, "base/text")
            return status, log.read_text(), terminal.getvalue()

    def test_resume_progress_and_log(self):
        status, log, terminal = self.run_worker(
            'print("model diagnostics"); '
            'print(\'PRMU_PROGRESS {"completed": 2, "total": 3}\'); '
            'print(\'PRMU_PROGRESS {"completed": 3, "total": 3}\')')
        self.assertEqual(status, 0)
        self.assertIn("model diagnostics", log)
        self.assertNotIn("model diagnostics", terminal)
        self.assertIn("3/3", terminal)

    def test_completed_worker(self):
        status, _, terminal = self.run_worker('print(\'PRMU_PROGRESS {"completed": 3, "total": 3}\')')
        self.assertEqual(status, 0)
        self.assertIn("100%", terminal)

    def test_worker_failure(self):
        status, log, _ = self.run_worker('raise RuntimeError("test failure")')
        self.assertNotEqual(status, 0)
        self.assertIn("test failure", log)

    def test_labeled_metrics_and_json_path(self):
        result = {"model": "test", "smoke": False, "passed": True,
                  "max_removal_percent": 75.0,
                  "QA": {key: {"init": .6, "mu": .15, "removal_percent": 75.0}
                         for key in ("text", "visual")}}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_metrics(result, Path("/tmp/results"))
        for expected in ("QA Init", "QA MU", "Removal (%)", "75.00", "PASS", "/tmp/results/report.json"):
            self.assertIn(expected, output.getvalue())
        result.update(smoke=True, passed=None, max_removal_percent=None)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_metrics(result, Path("/tmp/results"))
        self.assertIn("not acceptance", output.getvalue())
        self.assertIn("Acceptance (>50%): N/A", output.getvalue())


if __name__ == "__main__":
    unittest.main()
