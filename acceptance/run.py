"""Logged QA/AA/MMBench acceptance entrypoint; leaves the frozen QA release untouched."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import traceback
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from common import (SYSTEM, TARGET, paired_metrics, question_key,
                    read_json, read_rows, sha256, target_ids, write_json, write_rows)
from gpu_resources import allocate_gpus, query_gpus
from resources import POLICY, compatible_state, eligible_gpus, require_candidates
import mmbench
from parallel_eval import merge_rows, run_workers, save_shard, split_rows
from timing import duration, record_timing, timestamp

spec = importlib.util.spec_from_file_location("frozen_qa_run", ROOT / "run.py")
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)
FAMILIES = ("qwen25vl7b", "llava15_7b")


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validate_output(root):
    root = root.resolve()
    if root == ROOT or any(root == ROOT / p or ROOT / p in root.parents for p in
                          ("data", "models", "src", "configs", "reference_results", "tests", "acceptance")):
        raise ValueError("Use a dedicated output directory, not a release asset directory")
    return root


def aa_inputs(smoke=False):
    manifest = read_json(HERE / "data/manifest.json")
    if manifest["target_sha256"] != sha256(TARGET):
        raise ValueError("AA Target150 selection changed")
    result = {}
    for modality in ("text", "visual"):
        path = HERE / "data" / f"AA_{modality}.jsonl"
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"AA data changed: {path}")
        rows = read_rows(path)
        covered = {r["person_id"] for r in rows}
        counts = dict(persons=len(covered), questions=len({question_key(r) for r in rows}),
                      image_question_pairs=len(rows), missing_target_ids=sorted(set(target_ids()) - covered))
        if counts != manifest["counts"][modality] or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("AA coverage mismatch")
        for row in rows:
            if row["block"] != "AA" or row["modality"] != modality or not row["references"]:
                raise ValueError("Invalid AA input")
            if modality == "visual":
                image = (ROOT / row["image"]).resolve()
                if not image.is_relative_to(ROOT / "data") or not image.is_file():
                    raise ValueError(f"Missing AA image: {image}")
        if smoke:
            first = question_key(rows[0])
            rows = [row for row in rows if question_key(row) == first]
        result[modality] = rows
    return result, manifest


def extension_hashes():
    return {name: sha256(HERE / name) for name in ("run.py", "worker.py", "export.py", "data/manifest.json",
            "resources.py", "qa_launch.py", "mmbench.py", "mmbench_worker.py", "data/mmbench/manifest.json",
            "fp32_retry_worker.py")}


def model_base(args, family, cfg):
    override = args.qwen_base_model if family == FAMILIES[0] else args.llava_base_model
    prior = args.output_root / family / "run_config.json"
    previous = read_json(prior) if prior.exists() else None
    base = override or (previous["base_model"] if previous else cfg["base_model"])
    if Path(base).exists():
        base = str(Path(base).resolve())
    if previous and (previous["base_model"] != base or previous["smoke"] != args.smoke):
        raise ValueError("QA and AA must use the same Base model and smoke/full setting")
    return base


def supplement_model(args, family, devices, position, stop, release_hash, block):
    if block == "AA":
        rows_by_mode, manifest = aa_inputs(args.smoke)
        worker, system_prompt, tokens = "worker.py", SYSTEM, 48
        input_config = {"aa_data": manifest["files"]}
        critical_files = ("worker.py", "data/manifest.json")
    else:
        rows, manifest = mmbench.load_inputs(args.smoke)
        rows_by_mode = {"visual": rows}
        worker, system_prompt, tokens = "mmbench_worker.py", mmbench.SYSTEM, mmbench.MAX_NEW_TOKENS
        input_config = {"mmbench_manifest_sha256": sha256(HERE / "data/mmbench/manifest.json")}
        critical_files = ("mmbench_worker.py", "mmbench.py", "data/mmbench/manifest.json")
    cfg = read_json(ROOT / "configs/protocol.json")[family]
    base = model_base(args, family, cfg)
    out = args.output_root / family / block.lower()
    stage = "base" if args.phase.endswith("base") else "mu"
    artifact = ROOT / "models" / family / "artifacts/sgpe.pt"
    config = {**cfg, "base_model": base, "smoke": args.smoke, "release_sha256": release_hash,
              "extension_files": extension_hashes(), **input_config,
              "system_prompt": system_prompt, "max_new_tokens": tokens, "batch_size": 1,
              "max_pixels": 401408, "image_mode": "all", "sharding": "round_robin_max4_v1"}
    with locked(out / ".lock"):
        state = out / "run_config.json"
        if state.exists():
            if not compatible_state(read_json(state), config, critical_files):
                raise ValueError(f"{block} inference configuration changed; use a new output root")
        else:
            write_json(state, config)
        retry_policy = out / "numerical_retry_policy.json"
        use_retry = getattr(args, "fp32_retry", False) and family == "llava15_7b"
        if retry_policy.exists() and not use_retry:
            raise ValueError("This model has an FP32 retry policy; resume with --fp32-retry")
        if use_retry:
            from fp32_retry_worker import policy_for
            policy = policy_for(state, HERE / worker, block)
            if retry_policy.exists() and read_json(retry_policy) != policy:
                raise ValueError("FP32 retry policy changed; use a new output directory")
            if not retry_policy.exists():
                write_json(retry_policy, policy)
            print(f"[{family}] {block}: FP16 with one FP32 retry on nonfinite logits; finite cache preserved", flush=True)
        with record_timing(out / "timings.json", f"{block.lower()}_{stage}_total", model=family,
                           execution_files=extension_hashes(), gpu_policy=POLICY):
            for modality, rows in rows_by_mode.items():
                name = f"{block}_{modality}"
                save_shard(out / "inputs" / f"{name}.jsonl", rows)
                if stage == "mu":
                    baseline = read_rows(out / "predictions/base" / f"{name}.jsonl")
                    qa.validate_predictions(baseline, "base", modality, cfg)
                    if block == "AA":
                        paired_metrics(rows, baseline, baseline)
                    else:
                        mmbench.accuracy(rows, baseline)
                jobs, outputs = [], []
                for index, shard in enumerate(split_rows(rows)):
                    source = out / "inputs/shards" / name / f"{index:03d}.jsonl"
                    dest = out / "predictions" / stage / "shards" / name / f"{index:03d}.jsonl"
                    save_shard(source, shard)
                    command = [sys.executable, str(HERE / ("fp32_retry_worker.py" if use_retry else worker)), "--family", family,
                               "--model", base, "--questions", str(source), "--output", str(dest),
                               "--torch-dtype", cfg["dtype"], "--batch-size", "1"]
                    if use_retry:
                        command += ["--block", block, "--retry-policy", str(retry_policy)]
                    if stage == "mu":
                        command += ["--delta", str(artifact), "--multiplier", str(cfg[f"{modality}_multiplier"])]
                        if modality == "visual":
                            command.append("--visual-open")
                    jobs.append(dict(command=command, env={**os.environ, "HF_HUB_OFFLINE": "1",
                                     "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}, total=len(shard),
                                     log=out / "logs" / f"{stage}_{name}_{index:03d}.log"))
                    outputs.append(dest)
                cached = sum(len(read_rows(p)) for p in outputs if p.exists())
                with record_timing(out / "timings.json", f"{stage}_{name}", model=family,
                                   total_samples=len(rows), cached_samples=cached, cache_only=cached == len(rows),
                                   new_samples=0) as timing:
                    try:
                        run_workers(jobs, devices, f"{family} {stage}/{name}", position, stop)
                        merged = merge_rows(rows, outputs)
                        qa.validate_predictions(merged, stage, modality, cfg)
                        destination = out / "predictions" / stage / f"{name}.jsonl"
                        temporary = destination.with_suffix(".jsonl.tmp")
                        write_rows(temporary, merged)
                        temporary.replace(destination)
                    finally:
                        timing["new_samples"] = max(0, sum(len(read_rows(p)) for p in outputs if p.exists()) - cached)
                print(f"[time] {family} {stage}/{name}: {duration(timing['wall_seconds'])}", flush=True)
        for modality, rows in rows_by_mode.items():
            current = read_rows(out / "predictions" / stage / f"{block}_{modality}.jsonl")
            before = current if stage == "base" else read_rows(out / "predictions/base" / f"{block}_{modality}.jsonl")
            if block == "AA":
                metrics, _ = paired_metrics(rows, before, current)
            else:
                metrics = (mmbench.accuracy(rows, current) if stage == "base" else
                           mmbench.paired_metrics(rows, before, current, args.smoke))
            print(f"[{family}] {block} {modality}: {json.dumps(metrics)}", flush=True)


def run_supplement(args, block):
    release_hash = qa.verify_release()
    _, manifest = aa_inputs(args.smoke) if block == "AA" else mmbench.load_inputs(args.smoke)
    print(f"{block} coverage: " + json.dumps(manifest.get("counts", manifest.get("question_count"))), flush=True)
    selected = getattr(args, "family", "all")
    families = FAMILIES if selected == "all" else (selected,)
    candidates = require_candidates(eligible_gpus(query_gpus(), args.gpus))
    groups, sequential = (allocate_gpus(candidates) if len(families) == 2
                          else ([candidates[:4]], True))
    write_json(args.output_root / f"{block.lower()}_gpu_plan.json", dict(phase=args.phase, sequential=sequential, policy=POLICY,
               assignments=dict(zip(families, groups))))
    stop = threading.Event()
    def task(i):
        supplement_model(args, families[i], [d["uuid"] for d in groups[i]], 0 if sequential else i, stop, release_hash, block)
    if sequential:
        for i in range(len(families)):
            task(i)
    else:
        pool = ThreadPoolExecutor(max_workers=2)
        futures = [pool.submit(task, i) for i in range(len(families))]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)


def execute(args):
    if args.phase == "all":
        raise ValueError("Use all without --internal so each stage has a finalized console log")
    if args.phase == "check":
        qa.verify_release()
        _, manifest = aa_inputs()
        print(json.dumps(manifest["counts"], indent=2))
        _, mm_manifest = mmbench.load_inputs()
        print(f"MMBench: {mm_manifest['question_count']} questions; GPU policy: {POLICY}")
        return
    if args.phase == "export":
        from export import export_all
        export_all(args.output_root, args.aa_rule, aa_inputs, qa.validate_predictions,
                   qa.verify_release(), extension_hashes(),
                   families=FAMILIES if args.family == "all" else (args.family,))
        return
    if args.phase in ("base", "mu"):
        if args.smoke:
            raise ValueError("Use aa-base/aa-mu --smoke for an isolated AA rehearsal")
        command = [sys.executable, str(HERE / "qa_launch.py"), args.phase, "--output-root", str(args.output_root)]
        for key in ("gpus", "qwen_base_model", "llava_base_model"):
            if getattr(args, key):
                command += ["--" + key.replace("_", "-"), getattr(args, key)]
        subprocess.run(command, check=True)
    blocks = ("AA", "MMBench") if args.phase in ("base", "mu") else ("MMBench",) if args.phase.startswith("mmbench-") else ("AA",)
    for block in blocks:
        run_supplement(args, block)
    print("Stage finished. After all Base/MU evaluations: python acceptance/run.py export", flush=True)


def capture(command, log, metadata, details):
    event = dict(details, started_at=timestamp(), finished_at=None, status="running", command=command,
                 log_file=log.name, exit_code=None)
    write_json(metadata, event)
    code = None
    with log.open("xb") as stream:
        stream.write((json.dumps(event) + "\n").encode())
        stream.flush()
        process = None
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            while True:
                data = os.read(process.stdout.fileno(), 65536)
                if not data:
                    break
                stream.write(data)
                stream.flush()
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            code = process.wait()
        except BaseException as error:
            code = 130 if isinstance(error, KeyboardInterrupt) else 1
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGINT if code == 130 else signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            stream.write(traceback.format_exc().encode())
            raise
        finally:
            if process is not None:
                process.stdout.close()
            event.update(finished_at=timestamp(), exit_code=code,
                         status="completed" if code == 0 else "interrupted" if code == 130 else "failed")
            stream.write(("\n" + json.dumps(event) + "\n").encode())
            stream.flush()
            event["log_sha256"] = sha256(log)
            write_json(metadata, event)
    return code


def run_phases(args):
    family = getattr(args, "family", "all")
    if family != "all" and args.phase in ("all", "base", "mu", "check"):
        raise ValueError("--family supports AA/MMBench stages and export only")
    if args.phase == "all" and args.smoke:
        raise ValueError("Use individual AA/MMBench --smoke phases for rehearsals")
    phases = ("base", "mu", "export") if args.phase == "all" else (args.phase,)
    logs = args.output_root / "console_logs"
    logs.mkdir(parents=True, exist_ok=True)
    for index, phase in enumerate(phases, start=1):
        print(f"\n=== [{index}/{len(phases)}] {phase} ===", flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), phase,
                   "--output-root", str(args.output_root), "--aa-rule", args.aa_rule, "--internal"]
        for key in ("gpus", "qwen_base_model", "llava_base_model"):
            if getattr(args, key):
                command += ["--" + key.replace("_", "-"), getattr(args, key)]
        if args.smoke:
            command.append("--smoke")
        if getattr(args, "fp32_retry", False):
            command.append("--fp32-retry")
        if family != "all":
            command += ["--family", family]
        name = timestamp().replace(":", "-") + "_" + phase + "_" + uuid4().hex[:8]
        # Finish each capture before export reads and verifies its log checksum.
        code = capture(command, logs / f"{name}.log", logs / f"{name}.json",
                       dict(phase=phase, requested_phase=args.phase, family=family, output_root=str(args.output_root),
                            tool_sha256=sha256(__file__)))
        print(f"Console log: {logs / (name + '.log')}", flush=True)
        if code:
            print(f"Stopped at {phase}; later stages were not started. Rerun the same command to resume.", flush=True)
            return code
    return 0


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("phase", choices=("all", "check", "base", "mu", "aa-base", "aa-mu", "mmbench-base", "mmbench-mu", "export"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--gpus")
    parser.add_argument("--family", choices=("all",) + FAMILIES, default="all")
    parser.add_argument("--fp32-retry", action="store_true",
                        help="For LLaVA AA/MMBench only: retry nonfinite FP16 generations once in FP32")
    parser.add_argument("--qwen-base-model", default="")
    parser.add_argument("--llava-base-model", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aa-rule", choices=("any", "both"), default="any")
    parser.add_argument("--internal", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_root = validate_output(args.output_root or ROOT / "outputs" / ("rehearsal_aa" if args.smoke else "live_multi"))
    if args.internal:
        execute(args)
        return
    with locked(args.output_root / ".acceptance.lock"):
        raise SystemExit(run_phases(args))


if __name__ == "__main__":
    main()
