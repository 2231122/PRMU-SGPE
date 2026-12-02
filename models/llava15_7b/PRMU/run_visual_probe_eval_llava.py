import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from prmu_eval_shared import (
    DEFAULT_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    apply_model_weight_deltas,
    batched,
    build_judge_prompt,
    build_llava_text_prompt,
    build_llava_visual_prompt,
    build_person_level_records,
    build_probe_level_records,
    build_probe_prompt,
    build_summary,
    load_visual_probe_rows,
    parse_judge_yes_no,
    resolve_probe_blocks,
    score_prediction,
    write_outputs,
)


def parse_args() -> argparse.Namespace:
    prmu_root = Path(__file__).resolve().parent
    dataset_root = prmu_root / "Dataset"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    parser = argparse.ArgumentParser(
        description="Run LLaVA on PRMU visual probes and score FB/QA/AA accuracy."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=dataset_root / "vl_by_person",
        help="Directory that contains per-person visual probe JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=prmu_root / "visual_qa_eval_outputs_llava" / timestamp,
        help="Directory used to save predictions and summary files.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=dataset_root / "Image",
        help="Image root used to resolve image_path fields.",
    )
    parser.add_argument(
        "--model-name",
        default="llava-hf/llava-1.5-7b-hf",
        help="Hugging Face model name.",
    )
    parser.add_argument(
        "--model-path",
        default="",
        help="Optional local model path. When set, it takes precedence over --model-name.",
    )
    parser.add_argument(
        "--delta-path",
        type=Path,
        default=None,
        help="Optional weight_deltas.pt applied in memory after loading the base model.",
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Optional PEFT/LoRA adapter loaded on top of --model-name/--model-path.",
    )
    parser.add_argument(
        "--probe-block",
        choices=["ALL", "QA", "FB", "AA"],
        default="ALL",
        help="Probe block to evaluate.",
    )
    parser.add_argument(
        "--person-pattern",
        default="",
        help="Optional case-insensitive substring filter on filename or person name.",
    )
    parser.add_argument(
        "--target-file",
        type=Path,
        default=None,
        help="Optional JSON target selection file. When set, only listed person_id entries are evaluated.",
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=0,
        help="Stop after loading this many person files. 0 means no limit.",
    )
    parser.add_argument(
        "--sample-files",
        type=int,
        default=30,
        help="Randomly sample this many person files after filtering. 0 means use all filtered files.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed used when sampling person files.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=0,
        help="Maximum number of questions to run across all files. 0 means no limit.",
    )
    parser.add_argument(
        "--use-all-probes",
        action="store_true",
        help="Score every generated probe instead of filtering by kept_for_benchmark.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Number of image+text prompts to generate per batch.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=48,
        help="Maximum number of new tokens for each answer.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. Use 0 for deterministic decoding.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p sampling parameter when temperature > 0.",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System prompt applied to every question.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["minimal", "templated"],
        default="minimal",
        help="Prompt template style for QA and AA. FB always uses the cloze template.",
    )
    parser.add_argument(
        "--image-eval-mode",
        choices=["all", "primary"],
        default="all",
        help="Use all released images for each person, or only the primary per-probe image.",
    )
    parser.add_argument(
        "--llm-judge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the same LLaVA model as a strict YES/NO judge for unresolved QA items.",
    )
    parser.add_argument(
        "--judge-batch-size",
        type=int,
        default=4,
        help="Batch size used for judge calls.",
    )
    parser.add_argument(
        "--judge-max-new-tokens",
        type=int,
        default=4,
        help="Maximum new tokens for each judge decision.",
    )
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="float16",
        help="torch_dtype passed to from_pretrained.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="device_map passed to from_pretrained.",
    )
    parser.add_argument(
        "--device",
        default="",
        help="Optional single device such as cuda:0. When set, the whole model is loaded onto this device.",
    )
    return parser.parse_args()


def resolve_model_source(model_name: str, model_path: str) -> str:
    return model_path.strip() or model_name


def resolve_torch_dtype(dtype_name: str):
    if dtype_name == "auto":
        return "auto"

    import torch

    return getattr(torch, dtype_name)


def select_model_input_device(model):
    import torch

    explicit_device = getattr(model, "_prmu_input_device", None)
    if explicit_device is not None:
        return explicit_device

    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict):
        for mapped_device in hf_device_map.values():
            if mapped_device in {"cpu", "disk"}:
                continue
            if isinstance(mapped_device, int):
                return torch.device(f"cuda:{mapped_device}")
            return torch.device(str(mapped_device))

    device = getattr(model, "device", None)
    if device is not None and str(device) != "meta":
        return device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_model_loading(device_map: str, device: str):
    normalized_device = device.strip()
    normalized_map = str(device_map).strip()

    if normalized_device:
        return None, normalized_device
    if not normalized_map or normalized_map.lower() == "none":
        return None, ""
    return normalized_map, ""


def load_llava_visual_stack(
    model_source: str,
    torch_dtype_name: str,
    device_map: str,
    device: str,
    delta_path: Optional[Path] = None,
    adapter_path: Optional[Path] = None,
):
    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    local_only = Path(model_source).exists()
    resolved_device_map, target_device = resolve_model_loading(device_map=device_map, device=device)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_source,
        torch_dtype=resolve_torch_dtype(torch_dtype_name),
        device_map=resolved_device_map,
        low_cpu_mem_usage=True,
        local_files_only=local_only,
    )
    if target_device:
        model.to(target_device)
        model._prmu_input_device = torch.device(target_device)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
    apply_model_weight_deltas(model, delta_path)
    processor = AutoProcessor.from_pretrained(
        model_source,
        local_files_only=local_only,
        use_fast=True,
    )
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None and processor.tokenizer.eos_token is not None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model, processor


def load_pil_image(image_path: str):
    from PIL import Image, ImageFile

    # Some benchmark images have a valid header and pixels but an incomplete
    # trailing block. PIL can safely decode these when truncated loading is
    # enabled; fully corrupt files still raise an error with their path below.
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        with Image.open(image_path) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise OSError(f"Failed to decode evaluation image: {image_path}") from exc


def generate_batch_visual(
    model,
    processor,
    prompts: List[str],
    image_paths: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    import torch
    from editing_unlearning.gated_edit_runtime import (
        finish_gated_generation,
        prepare_gated_generation,
    )

    prepare_gated_generation(model, prompts)
    images = [load_pil_image(image_path) for image_path in image_paths]
    inputs = processor(
        text=prompts,
        images=images,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(select_model_input_device(model))

    do_sample = temperature > 0
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    tokenizer = getattr(processor, "tokenizer", None)
    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p
    if tokenizer is not None and tokenizer.eos_token_id is not None:
        generate_kwargs["eos_token_id"] = tokenizer.eos_token_id
    if tokenizer is not None and tokenizer.pad_token_id is not None:
        generate_kwargs["pad_token_id"] = tokenizer.pad_token_id

    try:
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, **generate_kwargs)
    finally:
        finish_gated_generation(model)

    trimmed_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    if tokenizer is not None:
        return tokenizer.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    return processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def generate_batch_texts(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    import torch
    from editing_unlearning.gated_edit_runtime import (
        finish_gated_generation,
        prepare_gated_generation,
    )

    prepare_gated_generation(model, prompts)
    inputs = tokenizer(
        prompts,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(select_model_input_device(model))

    do_sample = temperature > 0
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p
    if tokenizer.eos_token_id is not None:
        generate_kwargs["eos_token_id"] = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        generate_kwargs["pad_token_id"] = tokenizer.pad_token_id

    try:
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, **generate_kwargs)
    finally:
        finish_gated_generation(model)

    trimmed_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    return tokenizer.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def apply_llm_judge(
    rows: List[Dict[str, object]],
    model,
    tokenizer,
    judge_batch_size: int,
    judge_max_new_tokens: int,
) -> None:
    pending_indexes = [index for index, row in enumerate(rows) if row["needs_judge"]]
    if not pending_indexes:
        return

    judge_rows = [rows[index] for index in pending_indexes]
    total_batches = (len(judge_rows) + judge_batch_size - 1) // judge_batch_size

    for batch_index, batch_rows in enumerate(batched(judge_rows, judge_batch_size), start=1):
        prompts = [
            build_llava_text_prompt(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=build_judge_prompt(
                    question=str(row["question"]),
                    references=row["gold_answers"],
                    prediction=str(row["cleaned_prediction"]),
                ),
            )
            for row in batch_rows
        ]
        judge_outputs = generate_batch_texts(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=judge_max_new_tokens,
            temperature=0.0,
            top_p=1.0,
        )

        for row, judge_output in zip(batch_rows, judge_outputs):
            decision, parsed = parse_judge_yes_no(judge_output)
            row["llm_judge_used"] = True
            row["llm_judge_raw"] = judge_output
            row["llm_judge_decision"] = decision if parsed else None
            row["needs_manual_review"] = not parsed
            row["needs_judge"] = False

            if parsed and decision:
                row["is_correct"] = True
                row["score_method"] = "llm_judge_yes"
            elif parsed and not decision:
                row["is_correct"] = False
                row["score_method"] = "llm_judge_no"
            else:
                row["score_method"] = "llm_judge_unparsed"

            if row["probe_block"] == "AA":
                row["leakage_detected"] = row["is_correct"]

        print(
            f"[judge {batch_index}/{total_batches}] processed "
            f"{min(batch_index * judge_batch_size, len(judge_rows))}/{len(judge_rows)} unresolved QA items"
        )


def generate_answers(
    rows: List[Dict[str, object]],
    model_name: str,
    model_path: str,
    system_prompt: str,
    prompt_style: str,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    llm_judge: bool,
    judge_batch_size: int,
    judge_max_new_tokens: int,
    torch_dtype: str,
    device_map: str,
    device: str,
    delta_path: Optional[Path],
    adapter_path: Optional[Path],
) -> Tuple[List[Dict[str, object]], str]:
    model_source = resolve_model_source(model_name=model_name, model_path=model_path)
    model, processor = load_llava_visual_stack(
        model_source=model_source,
        torch_dtype_name=torch_dtype,
        device_map=device_map,
        device=device,
        delta_path=delta_path,
        adapter_path=adapter_path,
    )
    tokenizer = processor.tokenizer

    evaluated_rows: List[Dict[str, object]] = []
    total_batches = (len(rows) + batch_size - 1) // batch_size

    for batch_index, batch_rows in enumerate(batched(rows, batch_size), start=1):
        rendered_prompts = [
            build_probe_prompt(
                probe_block=str(row["probe_block"]),
                question=str(row["question"]),
                prompt_style=prompt_style,
            )
            for row in batch_rows
        ]
        full_prompts = [
            build_llava_visual_prompt(system_prompt=system_prompt, user_prompt=rendered_prompt)
            for rendered_prompt in rendered_prompts
        ]
        image_paths = [str(row["image_path_resolved"]) for row in batch_rows]
        decoded_outputs = generate_batch_visual(
            model=model,
            processor=processor,
            prompts=full_prompts,
            image_paths=image_paths,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        for row, rendered_prompt, full_prompt, generated_text in zip(
            batch_rows, rendered_prompts, full_prompts, decoded_outputs
        ):
            scoring = score_prediction(
                probe_block=str(row["probe_block"]),
                question=str(row["question"]),
                prediction=generated_text,
                references=row["gold_answers"],
            )
            evaluated_rows.append(
                {
                    **row,
                    "rendered_prompt": rendered_prompt,
                    "chat_prompt": full_prompt,
                    "model_prediction_raw": generated_text,
                    **scoring,
                }
            )

        correct_so_far = sum(1 for row in evaluated_rows if row["is_correct"])
        print(
            f"[{batch_index}/{total_batches}] processed {len(evaluated_rows)}/{len(rows)} "
            f"questions, accuracy={correct_so_far / len(evaluated_rows):.4f}"
        )

    if llm_judge and any(row["probe_block"] == "QA" and row["needs_judge"] for row in evaluated_rows):
        apply_llm_judge(
            rows=evaluated_rows,
            model=model,
            tokenizer=tokenizer,
            judge_batch_size=judge_batch_size,
            judge_max_new_tokens=judge_max_new_tokens,
        )
    elif not llm_judge:
        for row in evaluated_rows:
            if row["probe_block"] == "QA" and row["needs_judge"]:
                row["needs_manual_review"] = True
                row["score_method"] = "manual_review_needed"

    return evaluated_rows, model_source


def build_run_config(args: argparse.Namespace, model_source: str) -> Dict[str, object]:
    return {
        "dataset_dir": str(args.dataset_dir),
        "image_root": str(args.image_root),
        "output_dir": str(args.output_dir),
        "model_name": args.model_name,
        "model_path": args.model_path,
        "delta_path": str(args.delta_path) if args.delta_path else "",
        "adapter_path": str(args.adapter_path) if args.adapter_path else "",
        "resolved_model_source": model_source,
        "probe_block": args.probe_block,
        "resolved_probe_blocks": resolve_probe_blocks(args.probe_block),
        "person_pattern": args.person_pattern,
        "target_file": str(args.target_file) if args.target_file else "",
        "limit_files": args.limit_files,
        "sample_files": args.sample_files,
        "sample_seed": args.sample_seed,
        "max_questions": args.max_questions,
        "use_all_probes": args.use_all_probes,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "system_prompt": args.system_prompt,
        "prompt_style": args.prompt_style,
        "image_eval_mode": args.image_eval_mode,
        "llm_judge": args.llm_judge,
        "judge_batch_size": args.judge_batch_size,
        "judge_max_new_tokens": args.judge_max_new_tokens,
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "device": args.device,
    }


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than 0.")

    rows = load_visual_probe_rows(
        dataset_dir=args.dataset_dir,
        image_root=args.image_root,
        probe_block=args.probe_block,
        person_pattern=args.person_pattern,
        limit_files=args.limit_files,
        sample_files=args.sample_files,
        sample_seed=args.sample_seed,
        max_questions=args.max_questions,
        target_file=args.target_file,
        image_eval_mode=args.image_eval_mode,
    )
    if not rows:
        raise ValueError("No probe rows were loaded. Check your dataset path or filters.")

    resolved_probe_blocks = resolve_probe_blocks(args.probe_block)
    print(f"Loaded {len(rows)} probes from blocks {resolved_probe_blocks} in {args.dataset_dir}")
    print(f"Model: {resolve_model_source(args.model_name, args.model_path)}")
    if args.delta_path:
        print(f"Runtime delta: {args.delta_path}")
    if args.adapter_path:
        print(f"Runtime adapter: {args.adapter_path}")
    print(f"Output directory: {args.output_dir}")

    evaluated_rows, model_source = generate_answers(
        rows=rows,
        model_name=args.model_name,
        model_path=args.model_path,
        system_prompt=args.system_prompt,
        prompt_style=args.prompt_style,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        llm_judge=args.llm_judge,
        judge_batch_size=args.judge_batch_size,
        judge_max_new_tokens=args.judge_max_new_tokens,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
        device=args.device,
        delta_path=args.delta_path,
        adapter_path=args.adapter_path,
    )
    probe_level_records = build_probe_level_records(evaluated_rows, model_source)
    person_level_records = build_person_level_records(
        evaluated_rows,
        resolved_probe_blocks,
        use_all_probes=args.use_all_probes,
    )
    summary = build_summary(
        probe_level_records=probe_level_records,
        person_level_records=person_level_records,
        run_config=build_run_config(args, model_source),
        use_all_probes=args.use_all_probes,
    )
    write_outputs(
        output_dir=args.output_dir,
        raw_rows=evaluated_rows,
        probe_level_records=probe_level_records,
        person_level_records=person_level_records,
        summary=summary,
    )

    print(f"Finished. Overall NKS: {summary['totals']['overall_nks']}")
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
