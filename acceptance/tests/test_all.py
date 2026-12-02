import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("acceptance_all_entry", HERE / "run.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class AllTests(unittest.TestCase):
    def args(self, root):
        return SimpleNamespace(phase="all", output_root=root, aa_rule="any", smoke=False,
                               gpus="0,2", qwen_base_model="/models/qwen", llava_base_model="/models/llava")

    def test_order_arguments_and_separate_logs(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(entry, "capture", return_value=0) as capture:
            root = Path(directory)
            self.assertEqual(entry.run_phases(self.args(root)), 0)
            calls = capture.call_args_list
            self.assertEqual([c.args[0][2] for c in calls], ["base", "mu", "export"])
            self.assertEqual([c.args[3]["phase"] for c in calls], ["base", "mu", "export"])
            self.assertEqual(len({c.args[1] for c in calls}), 3)
            for c in calls:
                command = c.args[0]
                self.assertEqual(command[command.index("--output-root") + 1], str(root))
                self.assertEqual(command[command.index("--gpus") + 1], "0,2")
                self.assertEqual(command[command.index("--qwen-base-model") + 1], "/models/qwen")
                self.assertEqual(command[command.index("--llava-base-model") + 1], "/models/llava")
                self.assertIn("--internal", command)

    def test_stop_on_failure(self):
        for outcomes, expected in (([3], ["base"]), ([0, 7], ["base", "mu"])):
            with tempfile.TemporaryDirectory() as directory, patch.object(entry, "capture", side_effect=outcomes) as capture:
                self.assertEqual(entry.run_phases(self.args(Path(directory))), outcomes[-1])
                self.assertEqual([c.args[0][2] for c in capture.call_args_list], expected)

    def test_single_model_forwarding_and_phase_restriction(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(entry, "capture", return_value=0) as capture:
            args = self.args(Path(directory))
            args.family = "qwen25vl7b"
            args.phase = "aa-mu"
            args.fp32_retry = True
            self.assertEqual(entry.run_phases(args), 0)
            command = capture.call_args.args[0]
            self.assertEqual(command[command.index("--family") + 1], args.family)
            self.assertIn("--fp32-retry", command)
            args.phase = "all"
            with self.assertRaises(ValueError):
                entry.run_phases(args)

    def test_single_model_supplement_only_runs_selected_model(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(entry.qa, "verify_release", return_value="release"), \
             patch.object(entry, "aa_inputs", return_value=({}, {"counts": {}})), \
             patch.object(entry, "query_gpus", return_value=[]), \
             patch.object(entry, "eligible_gpus", return_value=[{"uuid": "GPU-1"}, {"uuid": "GPU-2"}]), \
             patch.object(entry, "supplement_model") as model:
            args = self.args(Path(directory))
            args.family = "qwen25vl7b"
            args.phase = "aa-mu"
            entry.run_supplement(args, "AA")
            model.assert_called_once()
            self.assertEqual(model.call_args.args[1], args.family)
            self.assertEqual(model.call_args.args[2], ["GPU-1", "GPU-2"])

    def test_single_phase_still_works_and_smoke_all_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(entry, "capture", return_value=0) as capture:
            args = self.args(Path(directory))
            args.phase = "mmbench-base"
            args.smoke = True
            self.assertEqual(entry.run_phases(args), 0)
            self.assertIn("--smoke", capture.call_args.args[0])
            args.phase = "all"
            with self.assertRaises(ValueError):
                entry.run_phases(args)


if __name__ == "__main__":
    unittest.main()
