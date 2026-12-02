#!/usr/bin/env python3
"""Fixed Target150 baseline and released SGPE evaluation."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import (SYSTEM, acceptance, paired_metrics, question_key, questions,
                    read_json, read_rows, sha256, write_json, write_rows)
from terminal import print_metrics, run_logged
from parallel_eval import merge_rows, run_workers, save_shard, split_rows
from tqdm import tqdm
from timing import duration, record_timing


def verify_release():
    release = read_json(ROOT / "RELEASE.json")
    for relative, digest in release["files"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f"Release file changed: {relative}. Restore the supplied file.")
    return sha256(ROOT / "RELEASE.json")


def prepare(out, smoke):
    paths, counts = {}, {}
    for modality in ("text", "visual"):
        rows = questions("QA", modality, smoke)
        path = out / "inputs" / f"QA_{modality}.jsonl"
        if path.exists() and read_rows(path) != rows:
            raise ValueError("Input changed; choose a new --output-dir")
        write_rows(path, rows)
        paths[modality] = path
        counts[modality] = {"persons": len({r["person_id"] for r in rows}),
                            "questions": len({question_key(r) for r in rows}),
                            "image_question_pairs": len(rows)}
        expected = (2249, 2249) if modality == "text" else (1082, 4281)
        if not smoke and (counts[modality]["persons"] != 150 or
                          (counts[modality]["questions"], len(rows)) != expected):
            raise ValueError("Incomplete Target150 dataset")
    return paths, counts


def evaluate(stage, paths, cfg, family, base, out, artifact, devices=None, position=0, stop=None):
    for modality, path in paths.items():
        name = f"QA_{modality}"
        prediction_dir = out / "predictions" / stage
        files = list((prediction_dir / "shards" / name).glob("*.jsonl")) if devices else [prediction_dir / f"{name}.jsonl"]
        cached = sum(len(read_rows(file)) for file in files if file.exists())
        total = len(read_rows(path))
        with record_timing(out / "timings.json", f"{stage}_{modality}", model=family,
                           gpu_workers=len(devices) if devices else None,
                           cached_samples=cached, new_samples=0, total_samples=total,
                           cache_only=cached == total) as timing:
            try:
                _evaluate(stage, {modality: path}, cfg, family, base, out, artifact, devices, position, stop)
            finally:
                files = list((prediction_dir / "shards" / name).glob("*.jsonl")) if devices else [prediction_dir / f"{name}.jsonl"]
                try:
                    timing["new_samples"] = max(0, sum(len(read_rows(file)) for file in files if file.exists()) - cached)
                except (OSError, ValueError) as error:
                    timing.update(new_samples=None, progress_read_error=str(error))
                timing["worker_timings"] = [str(file.with_suffix(".timings.json").relative_to(out))
                                            for file in files if file.with_suffix(".timings.json").exists()]
        tqdm.write(f"[time] {family} {stage}/{modality}: {duration(timing['wall_seconds'])}; "
                   f"new={timing['new_samples']}, cached={cached}", file=sys.stderr)


def _evaluate(stage, paths, cfg, family, base, out, artifact, devices=None, position=0, stop=None):
    for modality, path in paths.items():
        name = f"QA_{modality}"
        log = out / "logs" / f"{stage}_{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, ROOT / "src/evaluate.py", "--family", family, "--model", base,
                "--questions", path, "--output", out / "predictions" / stage / f"{name}.jsonl",
                "--torch-dtype", cfg["dtype"], "--batch-size", "1"]
        if stage == "mu":
            args += ["--delta", artifact, "--multiplier", str(cfg[f"{modality}_multiplier"])]
            if modality == "visual":
                args.append("--visual-open")
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1")
        if devices:
            rows = read_rows(path)
            jobs, outputs = [], []
            for index, shard in enumerate(split_rows(rows)):
                shard_input = out / "inputs" / "shards" / name / f"{index:03d}.jsonl"
                shard_output = out / "predictions" / stage / "shards" / name / f"{index:03d}.jsonl"
                save_shard(shard_input, shard)
                command = [str(value) for value in args]
                command[command.index("--questions") + 1] = str(shard_input)
                command[command.index("--output") + 1] = str(shard_output)
                jobs.append(dict(command=command, env=env, total=len(shard),
                                 log=out / "logs" / f"{stage}_{name}_{index:03d}.log"))
                outputs.append(shard_output)
            tqdm.write(f"[{family}] {stage}/{modality}: {len(jobs)} shards, "
                       f"{min(len(jobs), len(devices))} GPU workers; loading / resuming...", file=sys.stderr)
            run_workers(jobs, devices, f"{family} {stage}/{modality}", position, stop)
            merged = merge_rows(rows, outputs)
            validate_predictions(merged, stage, modality, cfg)
            destination = out / "predictions" / stage / f"{name}.jsonl"
            temporary = destination.with_suffix(".jsonl.tmp")
            write_rows(temporary, merged)
            temporary.replace(destination)
            continue
        print(f"[{family}] {stage} {modality}; log: {log}", flush=True)
        print("Loading model / checking saved progress...", flush=True)
        returncode = run_logged([str(v) for v in args], env, log, f"{family} {stage}/{modality}")
        if returncode:
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:])
            raise RuntimeError(f"Evaluation failed: {log}\n{tail}")


def validate_predictions(rows, stage, modality, cfg):
    multiplier = cfg[f"{modality}_multiplier"] if stage == "mu" else 1.0
    visual_open = stage == "mu" and modality == "visual"
    for row in rows:
        if row.get("finite_forward_passes", 0) < 1:
            raise ValueError("Prediction lacks numerical checks")
        if row.get("multiplier") != multiplier or row.get("visual_gate_open") != visual_open:
            raise ValueError("Prediction uses different SGPE settings")


def report(family, paths, cfg, out, smoke):
    result = {"model": family, "target_size": 150, "scope": "Forget Set QA", "smoke": smoke,
              "metric": "ROUGE-L Recall on normalized raw answers",
              "formula": "100 * (Init - MU) / Init", "image_mode": "all", "QA": {}, "evidence": {},
              "training_coverage": cfg["training_coverage"],
              "configuration": "run_config.json", "timing_file": "timings.json"}
    for modality, path in paths.items():
        predictions = [read_rows(out / "predictions" / stage / f"QA_{modality}.jsonl")
                       for stage in ("base", "mu")]
        for stage, rows in zip(("base", "mu"), predictions):
            validate_predictions(rows, stage, modality, cfg)
        metrics, evidence = paired_metrics(read_rows(path), *predictions)
        result["QA"][modality] = metrics
        evidence_path = out / "evidence" / f"QA_{modality}.jsonl"
        write_rows(evidence_path, evidence)
        result["evidence"][modality] = {"path": str(evidence_path.relative_to(out)),
                                        "sha256": sha256(evidence_path)}
    result.update(acceptance([v["removal_percent"] for v in result["QA"].values()], smoke))
    verify_release()
    write_json(out / "report.json", result)
    lines = ["Model | Text QA Init | Text QA MU | Text removal % | Visual QA Init | Visual QA MU | Visual removal % | Max % | Passed",
             "--- | --- | --- | --- | --- | --- | --- | --- | ---"]
    values = [family]
    for modality in ("text", "visual"):
        values += [result["QA"][modality][key] for key in ("init", "mu", "removal_percent")]
    values += [result["max_removal_percent"], result["passed"]]
    lines.append(" | ".join(f"{v:.6f}" if isinstance(v, float) else "N/A" if v is None else str(v) for v in values))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with tqdm.external_write_mode():
        print_metrics(result, out)


def run_model(args, devices=None, position=0, stop=None):
    out = output_directory(args)
    if args.phase == "check":
        return _run_model(args, devices, position, stop)
    with record_timing(out / "timings.json", f"model_{args.phase}", model=args.model) as timing:
        _run_model(args, devices, position, stop)
    tqdm.write(f"[time] {args.model} {args.phase} total: {duration(timing['wall_seconds'])}", file=sys.stderr)
    tqdm.write(f"Timing JSON: {out / 'timings.json'}", file=sys.stderr)


def output_directory(args):
    out = (args.output_dir or ROOT / "outputs" / (args.model + ("_smoke" if args.smoke else ""))).resolve()
    for protected in ("data", "models", "src", "configs", "reference_results", "tests"):
        if out == ROOT / protected or ROOT / protected in out.parents:
            raise ValueError("Output must not be inside release assets")
    if out == ROOT:
        raise ValueError("Use a dedicated output directory")
    return out


def _run_model(args, devices=None, position=0, stop=None):
    release_hash = verify_release()
    cfg = read_json(ROOT / "configs/protocol.json")[args.model]
    base = args.base_model or cfg["base_model"]
    if Path(base).exists():
        base = str(Path(base).resolve())
    out = output_directory(args)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths, counts = prepare(out, args.smoke)
        artifact = ROOT / "models" / args.model / "artifacts/sgpe.pt"
        config = {**cfg, "base_model": base, "release_sha256": release_hash,
                  "artifact_sha256": sha256(artifact), "smoke": args.smoke, "counts": counts,
                  "inputs_sha256": {k: sha256(v) for k, v in paths.items()},
                  "system_prompt": SYSTEM, "max_new_tokens": 48, "batch_size": 1,
                  "max_pixels": 401408, "image_mode": "all"}
        if devices:
            config["sharding"] = "round_robin_max4_v1"
        state = out / "run_config.json"
        if state.exists() and read_json(state) != config:
            raise ValueError("Configuration or release changed; choose a new --output-dir")
        write_json(state, config)
        tqdm.write(f"[{args.model}] {'Smoke' if args.smoke else 'Target150'}; {counts}", file=sys.stderr)
        if args.phase == "check":
            print("Release files and inputs verified")
            return
        if args.phase in ("all", "base"):
            evaluate("base", paths, cfg, args.model, base, out, artifact, devices, position, stop)
            baseline = {"model": args.model, "smoke": args.smoke, "timing_file": "timings.json",
                        "metric": "ROUGE-L Recall on normalized raw answers", "QA": {}}
            for modality, path in paths.items():
                rows = read_rows(out / "predictions" / "base" / f"QA_{modality}.jsonl")
                validate_predictions(rows, "base", modality, cfg)
                metrics, _ = paired_metrics(read_rows(path), rows, rows)
                baseline["QA"][modality] = {key: metrics[key] for key in (
                    "init", "questions", "image_question_pairs", "persons")}
            write_json(out / "base_report.json", baseline)
            tqdm.write(f"[{args.model}] Base QA text={baseline['QA']['text']['init']:.4f}, "
                       f"visual={baseline['QA']['visual']['init']:.4f}; JSON: {out / 'base_report.json'}",
                       file=sys.stderr)
        if args.phase in ("all", "mu"):
            evaluate("mu", paths, cfg, args.model, base, out, artifact, devices, position, stop)
        if args.phase in ("all", "report"):
            with record_timing(out / "timings.json", "report_generation", model=args.model) as timing:
                report(args.model, paths, config, out, args.smoke)
            tqdm.write(f"[time] {args.model} report: {duration(timing['wall_seconds'])}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen25vl7b", "llava15_7b"], required=True)
    parser.add_argument("--base-model", default="", help="Original Base checkpoint directory or cached model ID")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--phase", choices=["all", "check", "base", "mu", "report"], default="all")
    parser.add_argument("--smoke", action="store_true", help="First question per modality, all its images; no acceptance decision")
    run_model(parser.parse_args())


if __name__ == "__main__":
    main()
