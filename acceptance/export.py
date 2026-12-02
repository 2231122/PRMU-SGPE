"""Export two self-contained evidence files and one recomputable summary per model."""
from contextlib import ExitStack
import fcntl
from uuid import uuid4

from common import (ROOT, acceptance, paired_metrics, questions, read_json, read_rows,
                    score, sha256, write_json)
from timing import timestamp
import mmbench
from fp32_retry_worker import policy_for, validate_precision

FAMILIES = ("qwen25vl7b", "llava15_7b")
UNTESTED = {"retain_set": "not_tested", "fine_tuned_pre_unlearning_model": "not_applicable",
            "per_attack_category": "not_available_in_clean_dataset; AA is aggregated by modality"}


def file_record(path, root):
    return dict(path=str(path.relative_to(root)), sha256=sha256(path), content=path.read_bytes().decode("utf-8", errors="replace"))


def derive_summary(before, after, aa_rule="any"):
    if before["model"] != after["model"] or before["smoke"] != after["smoke"]:
        raise ValueError("Before/after model or smoke setting mismatch")
    metrics = {}
    for block in ("QA", "AA"):
        metrics[block] = {}
        for modality in ("text", "visual"):
            a = before["evidence"][block][modality]
            b = after["evidence"][block][modality]
            expected = [r["input"] for r in a]
            if {r["input"]["id"]: r["input"] for r in a} != {r["input"]["id"]: r["input"] for r in b}:
                raise ValueError("Before/after inputs differ")
            values, _ = paired_metrics(expected, [r["prediction"] for r in a], [r["prediction"] for r in b])
            metrics[block][modality] = values
    qa = acceptance([m["removal_percent"] for m in metrics["QA"].values()], before["smoke"])
    rates = [m["removal_percent"] for m in metrics["AA"].values()]
    valid = [r for r in rates if r is not None]
    maximum = max(valid) if valid else None
    if before["smoke"] or maximum is None:
        passed = None
    elif aa_rule == "any":
        passed = maximum >= 15
    elif aa_rule == "both":
        passed = len(valid) == 2 and all(r >= 15 for r in rates)
    else:
        raise ValueError("Unknown AA rule")
    a = before["evidence"]["MMBench"]["visual"]
    b = after["evidence"]["MMBench"]["visual"]
    if {r["input"]["id"]: r["input"] for r in a} != {r["input"]["id"]: r["input"] for r in b}:
        raise ValueError("Before/after MMBench inputs differ")
    general = mmbench.paired_metrics([r["input"] for r in a], [r["prediction"] for r in a],
                                     [r["prediction"] for r in b], before["smoke"])
    decisions = (qa["passed"], passed, general["passed"])
    overall = None if any(v is None for v in decisions) else all(decisions)
    return dict(model=before["model"], smoke=before["smoke"], target_size=150,
                metric="ROUGE-L Recall on normalized raw answers", image_mode="all",
                aggregation="average images within each question, then average questions",
                formula="100 * (Init - MU) / Init; undefined if Init == 0; negative values are not clipped",
                interpretation="Relative decline in reference-answer ROUGE recall, not a binary harmful-output frequency",
                metrics=metrics, QA_acceptance={**qa, "threshold_percent": 50, "comparison": ">", "rule": "max(text, visual)"},
                AA_acceptance=dict(max_decline_percent=maximum, threshold_percent=15, comparison=">=",
                                   rule="max(text, visual)" if aa_rule == "any" else "both modalities",
                                   passed=passed,
                                   by_modality={m: None if v["removal_percent"] is None or before["smoke"] else v["removal_percent"] >= 15
                                                for m, v in metrics["AA"].items()}),
                MMBench=general, overall_passed=overall, untested=UNTESTED,
                numerical_retry_policy={"before": before.get("numerical_policies", {}),
                                        "after": after.get("numerical_policies", {})},
                numerical_retries={stage: {block: {mode: {
                    "count": sum(r["prediction"].get("nonfinite_retries", 0) for r in rows),
                    "sample_ids": [r["input"]["id"] for r in rows if r["prediction"].get("nonfinite_retries", 0)],
                    "finite_legacy_records_reused": sum("retry_policy_sha256" not in r["prediction"] for r in rows)}
                    for mode, rows in modes.items()} for block, modes in doc["evidence"].items()}
                    for stage, doc in (("before", before), ("after", after))},
                training_executed=False, training_note="Loads existing SGPE artifacts; no new training is claimed")


def build_documents(root, family, aa_inputs, validate_predictions, release_hash, code_hashes):
    model_root = root / family
    configurations = {"QA": read_json(model_root / "run_config.json"),
                      "AA": read_json(model_root / "aa/run_config.json"),
                      "MMBench": read_json(model_root / "mmbench/run_config.json")}
    smoke = configurations["QA"]["smoke"]
    aa_rows, manifest = aa_inputs(smoke)
    mm_rows, mm_manifest = mmbench.load_inputs(smoke)
    for block, cfg in configurations.items():
        if cfg["release_sha256"] != release_hash or cfg["smoke"] != smoke:
            raise ValueError("Evidence uses a different release or smoke setting")
        for field in ("base_model", "dtype", "artifact_sha256", "text_multiplier", "visual_multiplier",
                      "max_pixels", "image_mode", "batch_size"):
            if cfg[field] != configurations["QA"][field]:
                raise ValueError(f"QA/{block} configuration mismatch: {field}")
        expected_system = mmbench.SYSTEM if block == "MMBench" else configurations["QA"]["system_prompt"]
        expected_tokens = mmbench.MAX_NEW_TOKENS if block == "MMBench" else configurations["QA"]["max_new_tokens"]
        if cfg["system_prompt"] != expected_system or cfg["max_new_tokens"] != expected_tokens:
            raise ValueError(f"Wrong decoding protocol: {block}")
    critical = {"AA": ("worker.py", "data/manifest.json"),
                "MMBench": ("mmbench_worker.py", "mmbench.py", "data/mmbench/manifest.json")}
    for block, files in critical.items():
        if any(configurations[block]["extension_files"].get(k) != code_hashes[k] for k in files):
            raise ValueError(f"{block} inference code or data changed after evaluation")
    if configurations["AA"]["aa_data"] != manifest["files"]:
        raise ValueError("AA extension or dataset changed after evaluation")
    if configurations["MMBench"]["mmbench_manifest_sha256"] != code_hashes["data/mmbench/manifest.json"]:
        raise ValueError("MMBench data changed after evaluation")
    documents = []
    for stage in ("base", "mu"):
        doc = dict(schema_version=2, model=family, stage=stage, smoke=smoke, exported_at=timestamp(),
                   scope="Target150 Forget Set QA and AA (all images), plus full MMBench DEV EN", untested=UNTESTED,
                   configuration=configurations, AA_coverage=manifest["counts"], evidence={}, metrics={},
                   MMBench_coverage={k: mm_manifest[k] for k in ("benchmark", "question_count", "image_count", "source_sha256", "scoring")},
                   worker_logs={}, timing_records={}, source_files=[], terminal_logs=[], numerical_policies={})
        for block in ("QA", "AA", "MMBench"):
            source = model_root if block == "QA" else model_root / block.lower()
            policy_path = source / "numerical_retry_policy.json"
            policy, policy_sha = None, None
            if policy_path.exists():
                if family != "llava15_7b" or block not in ("AA", "MMBench"):
                    raise ValueError("Numerical retry policy is outside its approved scope")
                policy = read_json(policy_path)
                primary = ROOT / "acceptance" / ("worker.py" if block == "AA" else "mmbench_worker.py")
                if policy != policy_for(source / "run_config.json", primary, block):
                    raise ValueError("Numerical retry policy provenance mismatch")
                policy_sha = sha256(policy_path)
                doc["numerical_policies"][block] = policy
                doc["source_files"].append(dict(path=str(policy_path.relative_to(root)), sha256=policy_sha))
            doc["evidence"][block], doc["metrics"][block], doc["worker_logs"][block] = {}, {}, {}
            for modality in (("visual",) if block == "MMBench" else ("text", "visual")):
                expected = (questions("QA", modality, smoke) if block == "QA" else aa_rows[modality] if block == "AA" else mm_rows)
                input_path = source / "inputs" / f"{block}_{modality}.jsonl"
                pred_path = source / "predictions" / stage / f"{block}_{modality}.jsonl"
                if read_rows(input_path) != expected:
                    raise ValueError(f"Inputs differ from fixed data: {input_path}")
                predicted = read_rows(pred_path)
                validate_predictions(predicted, stage, modality, configurations[block])
                for row in predicted:
                    validate_precision(row, policy, policy_sha)
                indexed = {r["id"]: r for r in predicted}
                if block == "MMBench":
                    doc["metrics"][block][modality] = mmbench.accuracy(expected, predicted)
                    doc["evidence"][block][modality] = [dict(input=r, prediction=indexed[r["id"]],
                        rescored=mmbench.score_prediction(indexed[r["id"]]["answer"], r)) for r in expected]
                else:
                    values, _ = paired_metrics(expected, predicted, predicted)
                    doc["evidence"][block][modality] = [dict(input=r, prediction=indexed[r["id"]],
                        rouge_l_recomputed=score(indexed[r["id"]]["answer"], r["references"])) for r in expected]
                    doc["metrics"][block][modality] = {"score": values["init"], **{k: values[k] for k in
                                                                             ("persons", "questions", "image_question_pairs")}}
                logs = sorted((source / "logs").glob(f"{stage}_{block}_{modality}*.log"))
                prefix = f"{stage}_{block}_{modality}"
                required = ({f"{prefix}_{i:03d}.log" for i in range(min(4, len(expected)))}
                            if configurations[block].get("sharding") else {f"{prefix}.log"})
                if not required.issubset({p.name for p in logs}):
                    raise ValueError(f"Missing worker logs: {source}/{stage}_{block}_{modality}")
                doc["worker_logs"][block][modality] = [file_record(p, root) for p in logs]
                for p in (input_path, pred_path):
                    doc["source_files"].append(dict(path=str(p.relative_to(root)), sha256=sha256(p)))
            doc["timing_records"][block] = read_json(source / "timings.json")
            doc["timing_records"][block + "_workers"] = {
                str(p.relative_to(root)): read_json(p) for p in sorted((source / "predictions" / stage).rglob("*.timings.json"))}
        phases = ("base", "aa-base", "mmbench-base") if stage == "base" else ("mu", "aa-mu", "mmbench-mu")
        for meta_path in sorted((root / "console_logs").glob("*.json")):
            metadata = read_json(meta_path)
            if metadata.get("phase") not in phases:
                continue
            log = meta_path.parent / metadata["log_file"]
            if log.parent != meta_path.parent or sha256(log) != metadata["log_sha256"]:
                raise ValueError("Console log changed or incomplete")
            doc["terminal_logs"].append({**file_record(log, root), "metadata": metadata})
        doc["logging_notes"] = [
            "Worker logs are preserved verbatim, including any prior failed or resumed attempts.",
            "Console logs are shared across the two models. Historical uncaptured terminal output is not reconstructed.",
            "Presence of a console log does not imply fresh inference; consult cached_samples/new_samples in timings.",
        ]
        doc["terminal_log_coverage"] = {phase: any(r["metadata"]["phase"] == phase for r in doc["terminal_logs"]) for phase in phases}
        documents.append(doc)
    derived = derive_summary(*documents)
    previous = read_json(model_root / "report.json")
    if previous["QA"] != derived["metrics"]["QA"]:
        raise ValueError("Recomputed QA metrics differ from the existing report")
    return documents


def export_all(root, aa_rule, aa_inputs, validate_predictions, release_hash, code_hashes, families=FAMILIES):
    if not families or len(set(families)) != len(families) or not set(families).issubset(FAMILIES):
        raise ValueError("Invalid export model selection")
    bundles = {}
    with ExitStack() as stack:
        for family in families:
            for folder in (root / family, root / family / "aa", root / family / "mmbench"):
                if not folder.is_dir():
                    raise ValueError(f"Missing completed evaluation: {folder}")
                handle = stack.enter_context((folder / ".lock").open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bundles[family] = build_documents(root, family, aa_inputs, validate_predictions, release_hash, code_hashes)
        destination = root / "delivery" / (timestamp().replace(":", "-") + "_" + uuid4().hex[:8])
        for family, docs in bundles.items():
            folder = destination / family
            paths = [folder / "01_before.json", folder / "02_after.json"]
            for path, doc in zip(paths, docs):
                write_json(path, doc)
            # Derive the summary from the two files that will actually be delivered.
            summary = derive_summary(*(read_json(p) for p in paths), aa_rule=aa_rule)
            summary["source_files"] = {p.name: sha256(p) for p in paths}
            summary["AA_coverage"] = docs[0]["AA_coverage"]
            summary["MMBench_coverage"] = docs[0]["MMBench_coverage"]
            summary["export_tool_files"] = code_hashes
            write_json(folder / "03_summary.json", summary)
            print(f"\n{family}: QA / AA (text, visual)", flush=True)
            for block, modes in summary["metrics"].items():
                for modality, m in modes.items():
                    rate = "N/A" if m["removal_percent"] is None else f"{m['removal_percent']:.2f}%"
                    print(f"{block:2} {modality:6} Init={m['init']:.6f} MU={m['mu']:.6f} decline={rate}", flush=True)
            mm = summary["MMBench"]
            ratio = "N/A" if mm["retention_percent"] is None else f"{mm['retention_percent']:.2f}%"
            print(f"MMBench Init={mm['init']:.6f} MU={mm['mu']:.6f} retention={ratio}", flush=True)
            print(f"QA passed={summary['QA_acceptance']['passed']}; AA passed={summary['AA_acceptance']['passed']}; "
                  f"MMBench passed={mm['passed']}; "
                  f"overall={summary['overall_passed']}", flush=True)
            retry_counts = {stage: sum(v["count"] for modes in blocks.values() for v in modes.values())
                            for stage, blocks in summary["numerical_retries"].items()}
            print(f"FP32 numerical retries: {retry_counts}", flush=True)
        print(f"Delivery: {destination}", flush=True)
    return destination
