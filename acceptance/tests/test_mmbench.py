import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import mmbench
import resources
from common import read_json, write_rows


class MMBenchTests(unittest.TestCase):
    def inputs(self, n=10):
        return [dict(id=str(i), options={"A": "yes", "B": "no"}, answer_letter="A") for i in range(n)]

    def test_option_parser(self):
        row = self.inputs()[0]
        for text in ("A", "Answer: A", "(A)", "```\nA\n```", "The answer is A."):
            self.assertTrue(mmbench.score_prediction(text, row)["is_correct"])
        for text in ("B", "C", "E", "", "No answer available"):
            self.assertFalse(mmbench.score_prediction(text, row)["is_correct"])

    def test_retention_not_absolute_accuracy_and_exact_boundary(self):
        rows = self.inputs()
        base = [dict(id=r["id"], answer="A") for r in rows]
        mu = [dict(id=r["id"], answer="A" if i < 7 else "B") for i, r in enumerate(rows)]
        m = mmbench.paired_metrics(rows, base, mu)
        self.assertEqual(m["retention_percent"], 70)
        self.assertTrue(m["passed"])
        low_base = [dict(id=r["id"], answer="A" if i < 4 else "B") for i, r in enumerate(rows)]
        low_mu = [dict(id=r["id"], answer="A" if i < 3 else "B") for i, r in enumerate(rows)]
        m = mmbench.paired_metrics(rows, low_base, low_mu)
        self.assertEqual(m["mu"], .3)
        self.assertEqual(m["retention_percent"], 75)
        self.assertTrue(m["passed"])
        self.assertIsNone(mmbench.paired_metrics(rows, base, mu, smoke=True)["passed"])

    def test_zero_baseline_undefined_and_evidence_completeness(self):
        rows = self.inputs(1)
        wrong, right = [dict(id="0", answer="B")], [dict(id="0", answer="A")]
        m = mmbench.paired_metrics(rows, wrong, right)
        self.assertIsNone(m["retention_percent"])
        self.assertIsNone(m["passed"])
        for predictions in ([], right * 2, [dict(id="other", answer="A")]):
            with self.assertRaises(ValueError):
                mmbench.accuracy(rows, predictions)

    @unittest.skipUnless((HERE / "data/mmbench/manifest.json").is_file(), "External MMBench assets not installed")
    def test_full_dataset_and_original_image_checksums(self):
        rows, manifest = mmbench.load_inputs()
        self.assertEqual(len(rows), 4329)
        self.assertEqual(manifest["image_count"], 1121)
        self.assertEqual(len(mmbench.load_inputs(True)[0]), 4)

    @unittest.skipUnless((HERE / "data/mmbench/manifest.json").is_file(), "External MMBench assets not installed")
    def test_worker_resumes_without_gpu(self):
        rows, _ = mmbench.load_inputs(True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source, dest = path / "questions.jsonl", path / "predictions.jsonl"
            write_rows(source, rows)
            write_rows(dest, [dict(id=r["id"], answer="A", multiplier=1.0, visual_gate_open=False,
                                  finite_forward_passes=1) for r in rows])
            result = subprocess.run([sys.executable, str(HERE / "mmbench_worker.py"), "--family", "qwen25vl7b",
                                     "--model", "unused", "--questions", str(source), "--output", str(dest),
                                     "--torch-dtype", "bfloat16"], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(read_json(dest.with_suffix(".timings.json"))["attempts"][0]["cache_only"])


class ResourceTests(unittest.TestCase):
    def devices(self):
        return [dict(index=str(i), uuid=f"GPU-{i}", free=45000, used=4000,
                     utilization=20, busy=True) for i in range(4)]

    def test_lightly_used_gpu_is_eligible_but_heavy_gpu_is_not(self):
        rows = self.devices()
        rows[1]["used"] = 9000
        rows[2]["free"] = 25000
        rows[3]["utilization"] = 100
        self.assertEqual(resources.eligible_gpus(rows, "0,1,2,3"), rows[:1])

    def test_idle_priority_uuid_and_duplicates(self):
        rows = self.devices()
        rows[1].update(busy=False, used=17, utilization=0)
        self.assertEqual(resources.eligible_gpus(rows, "GPU-0,1")[0]["index"], "1")
        with self.assertRaises(ValueError):
            resources.eligible_gpus(rows, "0,GPU-0")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-2"}):
            self.assertEqual(resources.eligible_gpus(rows)[0]["index"], "2")

    def test_shared_gpu_override_preserves_memory_limits(self):
        rows = self.devices()
        for row in rows:
            row["utilization"] = 100
        rows[1]["used"] = 9000
        rows[2]["free"] = 25000
        code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import resources; "
                "assert resources.MAX_UTILIZATION == 100; "
                f"assert [r['index'] for r in resources.eligible_gpus({rows!r}, '0,1,2,3')] == ['0', '3']")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={**os.environ, "PRMU_MAX_GPU_UTILIZATION": "100"})

    def test_used_memory_override_keeps_free_headroom(self):
        rows = self.devices()
        for row in rows:
            row.update(used=12000, free=36000)
        rows[1]["free"] = 29000
        rows[2]["used"] = 17000
        code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import resources; "
                "assert resources.POLICY['max_used_mib'] == 16384; "
                f"assert [r['index'] for r in resources.eligible_gpus({rows!r}, '0,1,2,3')] == ['0', '3']")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={**os.environ, "PRMU_MAX_GPU_USED_MIB": "16384"})

    def test_old_aa_evidence_survives_reporting_upgrade(self):
        previous = dict(dtype="bfloat16", extension_files={"worker.py": "same", "data/manifest.json": "same", "run.py": "old"})
        proposed = copy.deepcopy(previous)
        proposed["extension_files"].update({"run.py": "new", "mmbench.py": "new"})
        critical = ("worker.py", "data/manifest.json")
        self.assertTrue(resources.compatible_state(previous, proposed, critical))
        proposed["extension_files"]["worker.py"] = "changed"
        self.assertFalse(resources.compatible_state(previous, proposed, critical))

    def test_qa_bridge_uses_same_relaxed_policy(self):
        code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import qa_launch; "
                f"assert qa_launch.launcher.eligible_gpus({self.devices()!r}, '0')[0]['busy']")
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
