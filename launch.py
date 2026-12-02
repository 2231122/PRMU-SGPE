#!/usr/bin/env python3
"""Preflight and run both model families with automatic GPU fallback."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import paired_metrics, read_json, read_rows, write_json
from gpu_resources import allocate_gpus, eligible_gpus, query_gpus
from run import run_model, validate_predictions, verify_release
from timing import duration, record_timing

FAMILIES = ("qwen25vl7b", "llava15_7b")


def check_weights(model):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoProcessor
    path = Path(model)
    if not path.is_dir():
        path = Path(snapshot_download(model, local_files_only=True))
    AutoConfig.from_pretrained(path, local_files_only=True)
    AutoProcessor.from_pretrained(path, local_files_only=True)
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if (path / name).exists():
            files = set(read_json(path / name)["weight_map"].values())
            break
    else:
        files = {name for name in ("model.safetensors", "pytorch_model.bin") if (path / name).is_file()}
    if not files or any(not (path / name).is_file() for name in files):
        raise ValueError(f"Base checkpoint is incomplete: {path}")


def check_cuda(devices):
    code = """import torch
assert torch.cuda.is_available(), 'CUDA unavailable in this Python environment'
assert torch.cuda.device_count() == EXPECTED, 'Some selected GPUs are not visible'
for i in range(EXPECTED):
    value = torch.ones(1, device=f'cuda:{i}')
    assert value.item() == 1
print('CUDA allocation check passed')
""".replace("EXPECTED", str(len(devices)))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="base",
                        choices=["check", "smoke", "base", "mu", "report", "all"])
    parser.add_argument("--gpus", default=None, help="Allowed physical nvidia-smi indices/UUIDs; default: visible GPUs")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--qwen-base-model", default="")
    parser.add_argument("--llava-base-model", default="")
    args = parser.parse_args()
    root = (args.output_root or ROOT / "outputs" / (
        "rehearsal_multi" if args.phase == "smoke" else "live_multi")).resolve()
    if root == ROOT or any(root == ROOT / p or ROOT / p in root.parents
                           for p in ("data", "models", "src", "configs", "reference_results", "tests")):
        raise ValueError("Use a dedicated output directory outside release assets")
    with record_timing(root / "timings.json", f"command_{args.phase}") as timing:
        launch(args, root)
    print(f"[time] {args.phase} total elapsed: {duration(timing['wall_seconds'])}", flush=True)
    print(f"Overall timing JSON: {root / 'timings.json'}", flush=True)


def preflight(args, root):
    verify_release()
    configs = read_json(ROOT / "configs/protocol.json")
    models = [args.qwen_base_model or configs[FAMILIES[0]]["base_model"],
              args.llava_base_model or configs[FAMILIES[1]]["base_model"]]
    runs = [SimpleNamespace(model=family, base_model=model, output_dir=root / family,
                            phase="check", smoke=args.phase == "smoke")
            for family, model in zip(FAMILIES, models)]
    # Always validate both configurations before starting either model's inference.
    for run in runs:
        run_model(run, devices=["preflight"])
    if args.phase == "report":
        return runs, None, None
    if args.phase == "mu":
        for run in runs:
            for modality in ("text", "visual"):
                path = run.output_dir / "predictions/base" / f"QA_{modality}.jsonl"
                if not path.exists():
                    raise ValueError(f"Run the base phase first: missing {path}")
                predictions = read_rows(path)
                validate_predictions(predictions, "base", modality, configs[run.model])
                paired_metrics(read_rows(run.output_dir / "inputs" / f"QA_{modality}.jsonl"),
                               predictions, predictions)
    print(f"Python: {sys.executable}\nChecking local model files...", flush=True)
    for model in models:
        check_weights(model)
    inventory = query_gpus()
    groups, sequential = allocate_gpus(eligible_gpus(inventory, args.gpus))
    devices = list(dict.fromkeys(row["uuid"] for group in groups for row in group))
    check_cuda(devices)
    # Check again after preflight so newly busy GPUs are excluded before launch.
    groups, sequential = allocate_gpus(eligible_gpus(query_gpus(), ",".join(devices)))
    for family, group in zip(FAMILIES, groups):
        print(f"{family}: GPUs {','.join(row['index'] for row in group)} ({len(group)} worker(s))", flush=True)
    print("Mode: " + ("one GPU, models run sequentially" if sequential else "two models run concurrently"), flush=True)
    write_json(root / "gpu_plan.json", {"phase": args.phase, "sequential": sequential,
               "assignments": dict(zip(FAMILIES, groups))})
    return runs, groups, sequential


def launch(args, root):
    with record_timing(root / "timings.json", "preflight") as timing:
        runs, groups, sequential = preflight(args, root)
    print(f"[time] preflight: {duration(timing['wall_seconds'])}", flush=True)
    if args.phase == "report":
        for run in runs:
            run.phase = "report"
            run_model(run, devices=["report-only"])
        return
    if args.phase == "check":
        print("Preflight passed; no model inference started", flush=True)
        return
    stop = threading.Event()

    def task(index):
        run = runs[index]
        run.phase = "all" if args.phase == "smoke" else args.phase
        uuids = [row["uuid"] for row in groups[index]]
        run_model(run, devices=uuids, position=0 if sequential else index, stop=stop)

    if sequential:
        for index in range(2):
            task(index)
    else:
        pool = ThreadPoolExecutor(max_workers=2)
        futures = [pool.submit(task, index) for index in range(2)]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
    if args.phase == "mu":
        for run in runs:
            run.phase = "report"
            run_model(run, devices=["report-only"])
    print(f"Done. Outputs: {root}", flush=True)


if __name__ == "__main__":
    main()
