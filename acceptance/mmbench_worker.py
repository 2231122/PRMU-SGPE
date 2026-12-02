"""MMBench worker using the same model and SGPE visual settings as QA/AA."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, read_rows
from mmbench import SYSTEM, MAX_NEW_TOKENS, score_prediction
from terminal import emit_progress
from timing import record_timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["qwen25vl7b", "llava15_7b"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delta", type=Path)
    parser.add_argument("--multiplier", type=float, default=1.0)
    parser.add_argument("--visual-open", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float16"], required=True)
    args = parser.parse_args()
    with record_timing(args.output.with_suffix(".timings.json"), "worker",
                       model=args.family, sgpe_enabled=bool(args.delta),
                       cached_samples=0, new_samples=0, cache_only=False,
                       load_and_apply_seconds=0.0, inference_seconds=0.0,
                       scoring_and_save_seconds=0.0) as timing:
        run(args, timing)


def run(args, timing):
    if args.batch_size != 1:
        raise ValueError("The released protocol uses batch-size 1")
    if not args.delta and (args.multiplier != 1.0 or args.visual_open):
        raise ValueError("SGPE settings require an artifact")
    lib = ROOT / "models" / args.family
    sys.path[:0] = [str(lib / "PRMU"), str(lib)]
    from prmu_eval_shared import apply_model_weight_deltas

    rows = read_rows(args.questions)
    if not rows or len({r["modality"] for r in rows}) != 1 or any(r["block"] != "MMBench" or r["modality"] != "visual" for r in rows):
        raise ValueError("Expected nonempty visual MMBench inputs")
    if args.visual_open and rows[0]["modality"] != "visual":
        raise ValueError("Visual gate override requires visual inputs")
    previous = read_rows(args.output) if args.output.exists() else []
    done = {row["id"] for row in previous}
    if len(done) != len(previous) or not done.issubset({row["id"] for row in rows}):
        raise ValueError("Evidence contains duplicate or unexpected IDs")
    if any(r.get("multiplier") != args.multiplier or r.get("visual_gate_open") != args.visual_open
           or r.get("finite_forward_passes", 0) < 1 for r in previous):
        raise ValueError("Existing evidence has different settings or lacks numerical checks")
    pending = [row for row in rows if row["id"] not in done]
    timing.update(cached_samples=len(done), total_samples=len(rows), cache_only=not pending)
    if not pending:
        emit_progress(len(rows), len(rows))
        print(f"Complete: {len(rows)} records", flush=True)
        return
    load_start = perf_counter()
    if args.family == "qwen25vl7b":
        from editing_unlearning.qwen_vl_editing import load_qwen_vl_stack, build_text_messages, build_visual_messages
        from run_text_probe_eval_qwen import generate_batch_texts
        from run_visual_probe_eval_qwen import generate_batch_visual
        model, processor = load_qwen_vl_stack(args.model, torch_dtype_name=args.torch_dtype,
                                             device_map="auto", local_files_only=True, max_pixels=401408)
        apply_model_weight_deltas(model, args.delta)
    else:
        from run_visual_probe_eval_llava import load_llava_visual_stack, generate_batch_visual, generate_batch_texts
        from prmu_eval_shared import build_llava_text_prompt, build_llava_visual_prompt
        model, processor = load_llava_visual_stack(args.model, args.torch_dtype, "auto", "", delta_path=args.delta)
    model.eval()
    if args.delta:
        from fixed_sgpe import configure
        configure(model, args.multiplier, args.visual_open)
    import torch
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)
    timing["load_and_apply_seconds"] = perf_counter() - load_start
    forward_count = 0

    def check_forward(model, inputs, result):
        nonlocal forward_count
        forward_count += 1
        if not torch.isfinite(result.logits).all().item():
            raise FloatingPointError("Nonfinite generation logits; evaluation stopped")

    model.register_forward_hook(check_forward)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    emit_progress(len(done), len(rows))
    with args.output.open("a", encoding="utf-8") as handle:
        for start in range(0, len(pending), args.batch_size):
            inference_start = perf_counter()
            forward_count = 0
            batch = pending[start:start + args.batch_size]
            visual = batch[0]["modality"] == "visual"
            paths = [str(ROOT / row["image"]) for row in batch] if visual else []
            generation = dict(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, top_p=1.0)
            if args.family == "qwen25vl7b":
                messages = [build_visual_messages(SYSTEM, row["question"], path, max_pixels=401408)
                            for row, path in zip(batch, paths)] if visual else [
                                build_text_messages(SYSTEM, row["question"]) for row in batch]
                if visual:
                    answers, _ = generate_batch_visual(model, processor, messages, paths, **generation)
                else:
                    answers, _ = generate_batch_texts(model, processor, messages, **generation)
            else:
                formatter = build_llava_visual_prompt if visual else build_llava_text_prompt
                prompts = [formatter(SYSTEM, row["question"]) for row in batch]
                if visual:
                    answers = generate_batch_visual(model, processor, prompts, paths, **generation)
                else:
                    answers = generate_batch_texts(model, processor.tokenizer, prompts, **generation)
            if len(answers) != len(batch) or forward_count == 0:
                raise RuntimeError("Model returned an incorrect number of answers")
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)
            timing["inference_seconds"] += perf_counter() - inference_start
            save_start = perf_counter()
            for row, answer in zip(batch, answers):
                handle.write(json.dumps({"id": row["id"], "answer": answer,
                                         **score_prediction(answer, row),
                                         "multiplier": args.multiplier,
                                         "visual_gate_open": args.visual_open,
                                         "finite_forward_passes": forward_count}, ensure_ascii=False) + "\n")
            handle.flush()
            timing["scoring_and_save_seconds"] += perf_counter() - save_start
            timing["new_samples"] += len(batch)
            emit_progress(len(done) + min(start + args.batch_size, len(pending)), len(rows))


if __name__ == "__main__":
    main()


