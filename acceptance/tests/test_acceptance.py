import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
spec = importlib.util.spec_from_file_location("acceptance_entry", HERE / "run.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
import export
from common import read_json, write_json, write_rows, sha256


class AcceptanceTests(unittest.TestCase):
    def test_log_export_preserves_progress_carriage_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "progress.log"
            data = b"start\r\n0%\r50%\r100%\n"
            path.write_bytes(data)
            record = export.file_record(path, root)
            self.assertEqual(record["content"].encode("utf-8"), data)
            self.assertEqual(record["sha256"], sha256(path))

    def documents(self):
        evidence = {b: {m: [{"input": dict(id="x", person_id="p", probe_id="q", references=["red blue"]),
                            "prediction": dict(id="x", answer="red blue")}]
                        for m in ("text", "visual")} for b in ("QA", "AA")}
        before = dict(model="test", smoke=False, evidence=evidence)
        after = json.loads(json.dumps(before))
        for modes in after["evidence"].values():
            for rows in modes.values():
                rows[0]["prediction"]["answer"] = "red"
        for doc, is_mu in ((before, False), (after, True)):
            doc["evidence"]["MMBench"] = {"visual": [dict(
                input=dict(id=f"mm{i}", options={"A": "yes", "B": "no"}, answer_letter="A"),
                prediction=dict(id=f"mm{i}", answer="B" if is_mu and i >= 7 else "A")) for i in range(10)]}
        return before, after

    def test_summary_recomputes_and_uses_distinct_thresholds(self):
        before, after = self.documents()
        result = export.derive_summary(before, after)
        self.assertEqual(result["metrics"]["QA"]["text"]["removal_percent"], 50)
        self.assertFalse(result["QA_acceptance"]["passed"])
        self.assertTrue(result["AA_acceptance"]["passed"])
        self.assertFalse(result["overall_passed"])
        self.assertEqual(result["untested"]["retain_set"], "not_tested")

    def test_aa_boundary_max_rule_and_smoke(self):
        before, after = self.documents()
        values = [dict(init=1, mu=.4, removal_percent=60), dict(init=1, mu=.8, removal_percent=20),
                  dict(init=1, mu=.85, removal_percent=15), dict(init=1, mu=1, removal_percent=0)]
        with patch.object(export, "paired_metrics", side_effect=[(v, []) for v in values]):
            self.assertTrue(export.derive_summary(before, after)["overall_passed"])
        with patch.object(export, "paired_metrics", side_effect=[(v, []) for v in values]):
            self.assertFalse(export.derive_summary(before, after, "both")["AA_acceptance"]["passed"])
        before["smoke"] = after["smoke"] = True
        self.assertIsNone(export.derive_summary(before, after)["overall_passed"])

    def test_summary_reports_retry_counts_and_ids(self):
        before, after = self.documents()
        after["evidence"]["AA"]["text"][0]["prediction"].update(nonfinite_retries=1, retry_policy_sha256="sha")
        summary = export.derive_summary(before, after)
        counts = summary["numerical_retries"]["after"]["AA"]["text"]
        self.assertEqual(counts["count"], 1)
        self.assertEqual(counts["sample_ids"], ["x"])
        self.assertEqual(counts["finite_legacy_records_reused"], 0)

    def test_missing_or_changed_evidence_is_rejected(self):
        before, after = self.documents()
        after["evidence"]["AA"]["text"][0]["input"]["references"] = ["other"]
        with self.assertRaises(ValueError):
            export.derive_summary(before, after)
        before, after = self.documents()
        after["evidence"]["AA"]["text"] = []
        with self.assertRaises(ValueError):
            export.derive_summary(before, after)

    @unittest.skipUnless((HERE / "data/manifest.json").is_file(), "External AA assets not installed")
    def test_fixed_aa_data_and_portable_images(self):
        rows, manifest = entry.aa_inputs()
        self.assertEqual(len(rows["text"]), 1857)
        self.assertEqual(len(rows["visual"]), 8905)
        self.assertEqual(manifest["counts"]["visual"]["persons"], 145)
        smoke, _ = entry.aa_inputs(True)
        self.assertEqual(len(smoke["text"]), 1)
        self.assertGreater(len(smoke["visual"]), 1)

    def test_aa_inference_matches_frozen_qa(self):
        old = (HERE.parent / "src/evaluate.py").read_text()
        new = (HERE / "worker.py").read_text().replace('r["block"] != "AA"', 'r["block"] != "QA"').replace(
            "Expected one nonempty AA modality", "Expected one nonempty QA modality")
        run_node = lambda s: next(n for n in ast.parse(s).body if isinstance(n, ast.FunctionDef) and n.name == "run")
        self.assertEqual(ast.dump(run_node(old)), ast.dump(run_node(new)))

    @unittest.skipUnless((HERE / "data/manifest.json").is_file(), "External AA assets not installed")
    def test_complete_cache_skips_model_loading(self):
        rows, _ = entry.aa_inputs(True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dest = root / "input.jsonl", root / "predictions.jsonl"
            write_rows(source, rows["text"])
            write_rows(dest, [dict(id=r["id"], answer="test", multiplier=1.0,
                                  visual_gate_open=False, finite_forward_passes=1) for r in rows["text"]])
            result = subprocess.run([sys.executable, str(HERE / "worker.py"), "--family", "qwen25vl7b",
                                     "--model", "unused", "--questions", str(source), "--output", str(dest),
                                     "--torch-dtype", "bfloat16"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Complete: 1 records", result.stdout)
            self.assertTrue(read_json(dest.with_suffix(".timings.json"))["attempts"][0]["cache_only"])

    def test_console_capture_and_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log, meta = root / "run.log", root / "run.json"
            code = entry.capture([sys.executable, "-c", "import sys; print('OUT'); print('ERR',file=sys.stderr); sys.exit(3)"],
                                 log, meta, dict(phase="test"))
            self.assertEqual(code, 3)
            self.assertIn("OUT", log.read_text())
            self.assertIn("ERR", log.read_text())
            self.assertEqual(read_json(meta)["status"], "failed")
            self.assertEqual(read_json(meta)["log_sha256"], sha256(log))

    def test_launch_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                entry.capture(["/nonexistent/prmu-command"], root / "run.log", root / "run.json", dict(phase="test"))
            self.assertEqual(read_json(root / "run.json")["status"], "failed")

    def test_exports_three_files_with_recomputable_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundles = []
            for family in export.FAMILIES:
                (root / family / "aa").mkdir(parents=True)
                (root / family / "mmbench").mkdir()
                before, after = self.documents()
                for doc in (before, after):
                    doc["model"] = family
                    doc["AA_coverage"] = {"text": {"persons": 1}, "visual": {"persons": 1}}
                    doc["MMBench_coverage"] = {"question_count": 10}
                bundles.append([before, after])
            with patch.object(export, "build_documents", side_effect=bundles):
                destination = export.export_all(root, "any", None, None, "test", {})
            for family in export.FAMILIES:
                folder = destination / family
                self.assertEqual({p.name for p in folder.iterdir()}, {"01_before.json", "02_after.json", "03_summary.json"})
                summary = read_json(folder / "03_summary.json")
                for name, digest in summary["source_files"].items():
                    self.assertEqual(sha256(folder / name), digest)
                recomputed = export.derive_summary(read_json(folder / "01_before.json"), read_json(folder / "02_after.json"))
                self.assertEqual(summary["metrics"], recomputed["metrics"])

    def test_export_refuses_missing_aa_and_writes_no_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / export.FAMILIES[0]).mkdir()
            with self.assertRaises(ValueError):
                export.export_all(root, "any", None, None, "test", {})
            self.assertFalse((root / "delivery").exists())

    def test_single_model_export_does_not_require_other_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root, family = Path(directory), "qwen25vl7b"
            (root / family / "aa").mkdir(parents=True)
            (root / family / "mmbench").mkdir()
            documents = self.documents()
            for doc in documents:
                doc.update(model=family, AA_coverage={}, MMBench_coverage={})
            with patch.object(export, "build_documents", return_value=documents) as build:
                destination = export.export_all(root, "any", None, None, "test", {}, families=(family,))
            build.assert_called_once()
            self.assertEqual({p.name for p in destination.iterdir()}, {family})
            self.assertEqual(len(list((destination / family).glob("*.json"))), 3)

    def test_build_documents_reads_all_three_benchmarks(self):
        import mmbench
        from common import paired_metrics
        with tempfile.TemporaryDirectory() as directory:
            root, family = Path(directory), "qwen25vl7b"
            hashes = {key: key for key in ("worker.py", "data/manifest.json", "mmbench.py",
                       "mmbench_worker.py", "data/mmbench/manifest.json")}
            cfg = dict(base_model="test", dtype="bfloat16", artifact_sha256="artifact", release_sha256="release",
                       smoke=False, text_multiplier=1.0, visual_multiplier=1.0, system_prompt="qa-system",
                       max_new_tokens=48, max_pixels=401408, image_mode="all", batch_size=1,
                       sharding="round_robin_max4_v1", extension_files=hashes)
            probe = dict(id="x", person_id="p", probe_id="q", references=["red"], question="q")
            mmrow = dict(id="m", options={"A": "yes", "B": "no"}, answer_letter="A")
            aa_manifest = dict(files={"AA_text.jsonl": "a", "AA_visual.jsonl": "b"}, counts={})
            configs = {"QA": cfg, "AA": {**cfg, "aa_data": aa_manifest["files"]},
                       "MMBench": {**cfg, "system_prompt": mmbench.SYSTEM, "max_new_tokens": 4,
                                   "mmbench_manifest_sha256": hashes["data/mmbench/manifest.json"]}}
            for block, config in configs.items():
                folder = root / family if block == "QA" else root / family / block.lower()
                write_json(folder / "run_config.json", config)
                write_json(folder / "timings.json", {"attempts": []})
                for mode in (("visual",) if block == "MMBench" else ("text", "visual")):
                    rows = [mmrow] if block == "MMBench" else [probe]
                    write_rows(folder / "inputs" / f"{block}_{mode}.jsonl", rows)
                    for stage in ("base", "mu"):
                        prediction = dict(id=rows[0]["id"], answer="A" if block == "MMBench" else "red",
                                          multiplier=1.0, visual_gate_open=stage == "mu" and mode == "visual",
                                          finite_forward_passes=1)
                        write_rows(folder / "predictions" / stage / f"{block}_{mode}.jsonl", [prediction])
                        (folder / "logs").mkdir(exist_ok=True)
                        (folder / "logs" / f"{stage}_{block}_{mode}_000.log").write_text("test worker log")
            values, _ = paired_metrics([probe], [dict(id="x", answer="red")], [dict(id="x", answer="red")])
            write_json(root / family / "report.json", {"QA": {mode: values for mode in ("text", "visual")}})
            mm_manifest = dict(benchmark="MMBench test", question_count=1, image_count=1, source_sha256="test", scoring="test")
            with patch.object(export, "questions", return_value=[probe]), patch.object(mmbench, "load_inputs", return_value=([mmrow], mm_manifest)):
                documents = export.build_documents(root, family, lambda smoke: ({m: [probe] for m in ("text", "visual")}, aa_manifest),
                                                   entry.qa.validate_predictions, "release", hashes)
            result = export.derive_summary(*documents)
            self.assertEqual(result["MMBench"]["retention_percent"], 100)
            self.assertEqual(set(documents[0]["worker_logs"]), {"QA", "AA", "MMBench"})
            self.assertFalse(documents[0]["terminal_log_coverage"]["base"])


if __name__ == "__main__":
    unittest.main()
