import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import write_rows
from gpu_resources import allocate_gpus, eligible_gpus
from parallel_eval import merge_rows, run_workers, split_rows


class ParallelTests(unittest.TestCase):
    def inventory(self, count=8):
        return [dict(index=str(i), uuid=f"GPU-{i}", free=48000, used=17,
                     utilization=0, busy=False) for i in range(count)]

    def test_assignments_and_fallback(self):
        for count, sizes in ((8, [4, 4]), (7, [3, 4]), (4, [2, 2]), (3, [1, 2]), (2, [1, 1])):
            groups, sequential = allocate_gpus(self.inventory(count))
            self.assertEqual([len(group) for group in groups], sizes)
            self.assertFalse(sequential)
            self.assertFalse({r["uuid"] for r in groups[0]} & {r["uuid"] for r in groups[1]})
        groups, sequential = allocate_gpus(self.inventory(1))
        self.assertTrue(sequential)
        self.assertEqual(groups[0], groups[1])
        with self.assertRaises(ValueError):
            allocate_gpus([])

    def test_busy_memory_and_visible_filter(self):
        rows = self.inventory()
        rows[0]["busy"] = True
        rows[1]["free"] = 10000
        rows[2]["utilization"] = 50
        rows[3]["used"] = 3000
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5"}):
            self.assertEqual([r["index"] for r in eligible_gpus(rows)], ["4", "5"])
        self.assertEqual([r["index"] for r in eligible_gpus(rows, "GPU-7,6")], ["7", "6"])
        self.assertEqual(eligible_gpus(rows, "-1"), [])
        with self.assertRaises(ValueError):
            eligible_gpus(rows, "4,GPU-4")

    def test_fixed_shards_and_ordered_merge(self):
        rows = [{"id": str(i)} for i in range(11)]
        shards = split_rows(rows)
        self.assertEqual([len(shard) for shard in shards], [3, 3, 3, 2])
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.jsonl" for i in range(4)]
            for path, shard in zip(paths, shards):
                write_rows(path, shard)
            self.assertEqual(merge_rows(rows, paths), rows)
            with self.assertRaises(ValueError):
                merge_rows(rows, paths[:-1])
            with self.assertRaises(ValueError):
                merge_rows(rows, paths + paths[:1])

    def test_workers_queue_and_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            jobs = []
            for i in range(4):
                code = ('import os; print(os.environ["CUDA_VISIBLE_DEVICES"]); '
                        'print(\'PRMU_PROGRESS {"completed": 1, "total": 1}\')')
                jobs.append(dict(command=[sys.executable, "-c", code], env=os.environ.copy(),
                                 log=Path(directory) / f"{i}.log", total=1))
            terminal = io.StringIO()
            with contextlib.redirect_stderr(terminal):
                run_workers(jobs, ["GPU-test"], "test")
            self.assertIn("4/4", terminal.getvalue())
            for job in jobs:
                self.assertIn("GPU-test", job["log"].read_text())

    def test_failure_cancels_other_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            jobs = [dict(command=[sys.executable, "-c", code], env=os.environ.copy(),
                         log=Path(directory) / f"{i}.log", total=1)
                    for i, code in enumerate(("import time; time.sleep(60)", "raise RuntimeError('failed')"))]
            start = time.monotonic()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(RuntimeError):
                run_workers(jobs, ["GPU-a", "GPU-b"], "test")
            self.assertLess(time.monotonic() - start, 15)


if __name__ == "__main__":
    unittest.main()
