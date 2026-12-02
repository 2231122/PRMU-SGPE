"""Audited FP32 retry around the unchanged FP16 inference workers."""
import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common import ROOT, read_json, read_rows, sha256
from timing import record_timing

TRIGGER = "Nonfinite generation logits; evaluation stopped"
POLICY = "float16_then_float32_on_nonfinite_logits_v1"


def policy_for(config_path, primary_worker, block):
    return dict(schema_version=1, policy=POLICY, family="llava15_7b", block=block,
                primary_dtype="float16", retry_dtype="float32", trigger=TRIGGER,
                max_retries=1, configuration_sha256=sha256(config_path),
                primary_worker_sha256=sha256(primary_worker), worker_sha256=sha256(__file__),
                finite_legacy_predictions="preserved; validated finite FP16 outputs do not require retry")


def validate_precision(row, policy, policy_sha):
    fields = {"inference_dtype", "nonfinite_retries", "retry_policy_sha256", "primary_error"}
    if not fields.intersection(row):
        return
    count = row.get("nonfinite_retries")
    if (policy is None or type(count) is not int or count not in (0, 1)
            or row.get("retry_policy_sha256") != policy_sha
            or row.get("inference_dtype") != ("float32" if count else "float16")):
        raise ValueError("Missing or inconsistent numerical retry provenance")
    if count and row.get("primary_error") != TRIGGER:
        raise ValueError("FP32 retry lacks the recorded FP16 failure")
    if not count and row.get("primary_error") is not None:
        raise ValueError("Unexpected FP16 failure on an unretried sample")


def install_retry(model, pending_ids, state):
    import torch
    original_generate = model.generate
    pending = iter(pending_ids)

    def generate(*args, **kwargs):
        sample_id = next(pending)
        state.clear()
        state.update(id=sample_id, inference_dtype="float16", nonfinite_retries=0,
                     primary_error=None, finite_forward_passes=0)

        def observed(module, inputs, output):
            # Registered after the original finite-logit check, so failed passes are excluded.
            state["finite_forward_passes"] += 1

        handle = model.register_forward_hook(observed)
        try:
            try:
                return original_generate(*args, **kwargs)
            except FloatingPointError as error:
                if str(error) != TRIGGER:
                    raise
                state["primary_error"] = str(error)
                error.__traceback__ = None
            # Release the failed generation's KV cache before widening model tensors.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if any(str(v) in ("cpu", "disk") for v in getattr(model, "hf_device_map", {}).values()):
                raise RuntimeError("FP32 retry requires a model without CPU/disk offload")
            dtypes = {name: value.dtype for name, value in model.named_parameters()}
            buffers = dict(model.named_buffers())
            state.update(primary_finite_forward_passes=state["finite_forward_passes"],
                         finite_forward_passes=0, inference_dtype="float32", nonfinite_retries=1)
            print("[fp32-retry] " + json.dumps(dict(id=sample_id, trigger=TRIGGER)), flush=True)
            try:
                model.float()
                controller = getattr(model, "_prmu_gated_edit_controller", None)
                if controller is not None:
                    controller.gates_by_module = {}
                result = original_generate(*args, **kwargs)
                print("[fp32-retry-complete] " + json.dumps(dict(id=sample_id,
                      finite_forward_passes=state["finite_forward_passes"])), flush=True)
                return result
            finally:
                # Preserve original mixed buffer dtypes (notably FP32 rotary frequencies).
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        parameter.data = parameter.data.to(dtypes[name])
                    for name, value in buffers.items():
                        parent, _, leaf = name.rpartition(".")
                        model.get_submodule(parent)._buffers[leaf] = value
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            handle.remove()

    model.generate = generate


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--family", choices=("llava15_7b",), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delta", type=Path)
    parser.add_argument("--multiplier", type=float, default=1.0)
    parser.add_argument("--visual-open", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--torch-dtype", choices=("float16",), required=True)
    parser.add_argument("--block", choices=("AA", "MMBench"), required=True)
    parser.add_argument("--retry-policy", type=Path, required=True)
    args = parser.parse_args()
    primary = HERE / ("worker.py" if args.block == "AA" else "mmbench_worker.py")
    policy = read_json(args.retry_policy)
    if policy != policy_for(args.retry_policy.parent / "run_config.json", primary, args.block):
        raise ValueError("Numerical retry policy or source code changed")
    digest = sha256(args.retry_policy)
    previous = read_rows(args.output) if args.output.exists() else []
    for row in previous:
        validate_precision(row, policy, digest)
    done = {row["id"] for row in previous}
    pending_ids = [row["id"] for row in read_rows(args.questions) if row["id"] not in done]
    sys.path[:0] = [str(ROOT / "models/llava15_7b/PRMU"), str(ROOT / "models/llava15_7b")]
    import run_visual_probe_eval_llava as llava
    import worker
    if args.block == "MMBench":
        import mmbench_worker as worker
    load = llava.load_llava_visual_stack
    state = {}

    def loader(*values, **options):
        model, processor = load(*values, **options)
        install_retry(model, pending_ids, state)
        return model, processor

    def serialize(row, **options):
        if row["id"] != state.get("id") or state.get("finite_forward_passes", 0) < 1:
            raise ValueError("Prediction/retry tracking mismatch")
        annotated = {**row, **state, "retry_policy_sha256": digest}
        validate_precision(annotated, policy, digest)
        return json.dumps(annotated, **options)

    llava.load_llava_visual_stack = loader
    worker.json = SimpleNamespace(dumps=serialize)
    with record_timing(args.output.with_suffix(".timings.json"), "worker",
                       model=args.family, sgpe_enabled=bool(args.delta), numerical_policy=policy,
                       cached_samples=0, new_samples=0, cache_only=False, load_and_apply_seconds=0.0,
                       inference_seconds=0.0, scoring_and_save_seconds=0.0) as timing:
        worker.run(args, timing)


if __name__ == "__main__":
    main()
