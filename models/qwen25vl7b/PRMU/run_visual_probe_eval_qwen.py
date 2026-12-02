import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from prmu_eval_shared import (
    DEFAULT_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    apply_model_weight_deltas,
    batched,
    build_judge_prompt,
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
        description="Run Qwen2.5-VL on PRMU visual probes and score FB/QA/AA accuracy."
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
        default=prmu_root / "visual_qa_eval_outputs_qwen" / timestamp,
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
        default="Qwen/Qwen2.5-VL-7B-Instruct",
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
        help="Optional SGPE/weight delta artifact applied in memory. HF backend only.",
    )
    parser.add_argument(
        "--backend",
        choices=["hf", "vllm"],
        default="hf",
        help="Inference backend. HF is simplest; vLLM is recommended for real multi-GPU loading.",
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
        "--top-k",
        type=int,
        default=-1,
        help="Only used by vLLM.",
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
        "--llm-judge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the same Qwen model as a strict YES/NO judge for unresolved QA items.",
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
        default="auto",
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
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to trust remote code when loading models/processors.",
    )
    parser.add_argument(
        "--min-pixels",
        type=int,
        default=None,
        help="Optional min_pixels passed to the Qwen processor.",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=None,
        help="Optional max_pixels passed to the Qwen processor.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Only used by vLLM.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Only used by vLLM.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=32768,
        help="Only used by vLLM.",
    )
    return parser.parse_args()


def resolve_model_source(model_name: str, model_path: str) -> str:
    return model_path.strip() or model_name


def resolve_torch_dtype(dtype_name: str):
    if dtype_name == "auto":
        return "auto"

    import torch

    return getattr(torch, dtype_name)


def resolve_qwen_vl_model_class(model_source: str):
    import transformers

    model_source_lower = model_source.lower()
    qwen25_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
    qwen2_cls = getattr(transformers, "Qwen2VLForConditionalGeneration", None)

    if "qwen2.5-vl" in model_source_lower:
        if qwen25_cls is None:
            raise RuntimeError(
                "Current transformers version does not support Qwen2.5-VL. "
                "Please upgrade transformers to >= 4.51.0."
            )
        return qwen25_cls

    if "qwen2-vl" in model_source_lower:
        if qwen2_cls is None:
            raise RuntimeError(
                "Current transformers version does not support Qwen2-VL. "
                "Please upgrade transformers."
            )
        return qwen2_cls

    if qwen25_cls is not None:
        return qwen25_cls
    if qwen2_cls is not None:
        return qwen2_cls
    raise RuntimeError("No compatible Qwen VL model class found in current transformers.")


def resolve_model_loading(device_map: str, device: str):
    normalized_device = device.strip()
    normalized_map = str(device_map).strip()

    if normalized_device:
        return None, normalized_device
    if not normalized_map or normalized_map.lower() == "none":
        return None, ""
    return normalized_map, ""


def install_torch_device_mesh_compat() -> None:
    import importlib
    import sys
    import types

    try:
        importlib.import_module("torch.distributed.tensor.device_mesh")
        return
    except ModuleNotFoundError:
        pass

    device_mesh_module = None
    for module_name in (
        "torch.distributed.device_mesh",
        "torch.distributed._tensor.device_mesh",
    ):
        try:
            device_mesh_module = importlib.import_module(module_name)
            break
        except ModuleNotFoundError:
            continue

    if device_mesh_module is None:
        return

    parent_module = sys.modules.get("torch.distributed.tensor")
    if parent_module is None:
        parent_module = types.ModuleType("torch.distributed.tensor")
        sys.modules["torch.distributed.tensor"] = parent_module

    setattr(parent_module, "device_mesh", device_mesh_module)
    sys.modules["torch.distributed.tensor.device_mesh"] = device_mesh_module


def import_process_vision_info():
    import sys

    try:
        from qwen_vl_utils import process_vision_info

        return process_vision_info
    except ImportError:
        pass

    repo_candidates = [
        Path(__file__).resolve().parent.parent.parent / "Qwen2.5-VL-main" / "qwen-vl-utils" / "src",
        Path(__file__).resolve().parent.parent.parent / "Qwen3-VL-main" / "qwen-vl-utils" / "src",
        Path(__file__).resolve().parent.parent.parent / "Qwen2.5VL_GenUse" / "qwen-vl-utils" / "src",
    ]
    for candidate in repo_candidates:
        candidate_str = str(candidate)
        if candidate.exists() and candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
            try:
                from qwen_vl_utils import process_vision_info

                return process_vision_info
            except ImportError:
                continue

    raise ImportError(
        "Could not import `qwen_vl_utils.process_vision_info`. "
        "Install `qwen-vl-utils` or keep one of the local Qwen repositories available."
    )


def select_model_input_device(model):
    import torch

    explicit_device = getattr(model, "_prmu_input_device", None)
    if explicit_device is not None:
        return explicit_device

    device = getattr(model, "device", None)
    if device is not None and str(device) != "meta":
        return device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_cuda_devices_from_hf_device_map(model) -> List[str]:
    hf_device_map = getattr(model, "hf_device_map", None)
    if not isinstance(hf_device_map, dict):
        return []

    devices = []
    for mapped_device in hf_device_map.values():
        if mapped_device in {"cpu", "disk"}:
            continue
        if isinstance(mapped_device, int):
            devices.append(f"cuda:{mapped_device}")
        else:
            device_name = str(mapped_device)
            if device_name.startswith("cuda"):
                devices.append(device_name)
    return sorted(set(devices))


def validate_qwen_device_layout(model, explicit_device: str) -> None:
    return


def load_hf_stack(args: argparse.Namespace, model_source: str):
    install_torch_device_mesh_compat()

    import torch
    from transformers import AutoProcessor

    local_only = Path(model_source).exists()
    model_cls = resolve_qwen_vl_model_class(model_source)
    resolved_device_map, target_device = resolve_model_loading(device_map=args.device_map, device=args.device)
    model = model_cls.from_pretrained(
        model_source,
        torch_dtype=resolve_torch_dtype(args.torch_dtype),
        device_map=resolved_device_map,
        local_files_only=local_only,
        trust_remote_code=args.trust_remote_code,
    )
    if target_device:
        model.to(target_device)
        model._prmu_input_device = torch.device(target_device)
    validate_qwen_device_layout(model, explicit_device=args.device)
    model.eval()
    apply_model_weight_deltas(model, args.delta_path)

    processor_kwargs = {}
    if args.min_pixels is not None:
        processor_kwargs["min_pixels"] = args.min_pixels
    if args.max_pixels is not None:
        processor_kwargs["max_pixels"] = args.max_pixels

    processor = AutoProcessor.from_pretrained(
        model_source,
        local_files_only=local_only,
        trust_remote_code=args.trust_remote_code,
        **processor_kwargs,
    )
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None and processor.tokenizer.eos_token is not None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model, processor


def load_vllm_stack(args: argparse.Namespace, model_source: str):
    install_torch_device_mesh_compat()

    import os
    from transformers import AutoProcessor
    from vllm import LLM

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    processor_kwargs = {}
    if args.min_pixels is not None:
        processor_kwargs["min_pixels"] = args.min_pixels
    if args.max_pixels is not None:
        processor_kwargs["max_pixels"] = args.max_pixels

    processor = AutoProcessor.from_pretrained(
        model_source,
        trust_remote_code=args.trust_remote_code,
        local_files_only=Path(model_source).exists(),
        **processor_kwargs,
    )
    llm = LLM(
        model=model_source,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        max_model_len=args.max_model_len,
        seed=42,
    )
    return llm, processor


def build_visual_messages(
    system_prompt: str,
    question: str,
    image_path: str,
    min_pixels: int,
    max_pixels: int,
) -> List[Dict[str, object]]:
    image_content: Dict[str, object] = {
        "type": "image",
        "image": str(Path(image_path).resolve()),
    }
    if min_pixels is not None:
        image_content["min_pixels"] = min_pixels
    if max_pixels is not None:
        image_content["max_pixels"] = max_pixels

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": [
                image_content,
                {"type": "text", "text": question},
            ],
        },
    ]


def build_text_only_messages(system_prompt: str, question: str) -> List[Dict[str, object]]:
    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": question,
        },
    ]


def load_pil_image(image_path: str):
    from PIL import Image

    with Image.open(image_path) as image:
        return image.convert("RGB")


def generate_batch_visual(
    model,
    processor,
    messages_batch: List[List[Dict[str, object]]],
    image_paths: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Tuple[List[str], List[str]]:
    import torch
    from editing_unlearning.gated_edit_runtime import (
        finish_gated_generation,
        prepare_gated_generation,
    )

    chat_prompts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in messages_batch
    ]
    prepare_gated_generation(model, chat_prompts)
    images = [load_pil_image(image_path) for image_path in image_paths]
    inputs = processor(
        text=chat_prompts,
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
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    decoded_outputs = processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return decoded_outputs, chat_prompts


def prepare_vllm_input(messages: List[Dict[str, object]], processor) -> Dict[str, object]:
    process_vision_info = import_process_vision_info()

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    mm_data = {}
    if image_inputs is not None:
        mm_data["image"] = image_inputs
    if video_inputs is not None:
        mm_data["video"] = video_inputs

    payload = {"prompt": text}
    if mm_data:
        payload["multi_modal_data"] = mm_data
    if video_kwargs:
        payload["mm_processor_kwargs"] = video_kwargs
    return payload


def generate_vllm_messages(
    llm,
    processor,
    messages_batch: List[List[Dict[str, object]]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Tuple[List[str], List[str]]:
    from vllm import SamplingParams

    sampling_kwargs = {
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if top_k >= 0:
        sampling_kwargs["top_k"] = top_k
    sampling_params = SamplingParams(**sampling_kwargs)
    inputs = [prepare_vllm_input(messages, processor) for messages in messages_batch]
    chat_prompts = [item["prompt"] for item in inputs]
    outputs = llm.generate(inputs, sampling_params=sampling_params)
    decoded_outputs = [output.outputs[0].text for output in outputs]
    return decoded_outputs, chat_prompts


def generate_batch_texts(
    model,
    processor,
    messages_batch: List[List[Dict[str, object]]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Tuple[List[str], List[str]]:
    import torch
    from editing_unlearning.gated_edit_runtime import (
        finish_gated_generation,
        prepare_gated_generation,
    )

    if not hasattr(processor, "tokenizer") or processor.tokenizer is None:
        raise ValueError("Expected processor.tokenizer for text-only generation.")

    tokenizer = processor.tokenizer
    chat_prompts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in messages_batch
    ]
    prepare_gated_generation(model, chat_prompts)
    inputs = tokenizer(
        chat_prompts,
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
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    decoded_outputs = tokenizer.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return decoded_outputs, chat_prompts


def generate_messages(
    backend: str,
    model,
    processor,
    messages_batch: List[List[Dict[str, object]]],
    args: argparse.Namespace,
    max_new_tokens: int,
    has_vision: bool,
    image_paths: List[str] = None,
) -> Tuple[List[str], List[str]]:
    if backend == "hf":
        if has_vision:
            return generate_batch_visual(
                model=model,
                processor=processor,
                messages_batch=messages_batch,
                image_paths=image_paths or [],
                max_new_tokens=max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        return generate_batch_texts(
            model=model,
            processor=processor,
            messages_batch=messages_batch,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    return generate_vllm_messages(
        llm=model,
        processor=processor,
        messages_batch=messages_batch,
        max_new_tokens=max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )


def apply_llm_judge(
    rows: List[Dict[str, object]],
    backend: str,
    model,
    processor,
    args: argparse.Namespace,
) -> None:
    pending_indexes = [index for index, row in enumerate(rows) if row["needs_judge"]]
    if not pending_indexes:
        return

    judge_rows = [rows[index] for index in pending_indexes]
    total_batches = (len(judge_rows) + args.judge_batch_size - 1) // args.judge_batch_size

    for batch_index, batch_rows in enumerate(batched(judge_rows, args.judge_batch_size), start=1):
        judge_messages = [
            build_text_only_messages(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                question=build_judge_prompt(
                    question=str(row["question"]),
                    references=row["gold_answers"],
                    prediction=str(row["cleaned_prediction"]),
                ),
            )
            for row in batch_rows
        ]

        judge_outputs, _ = generate_messages(
            backend=backend,
            model=model,
            processor=processor,
            messages_batch=judge_messages,
            args=args,
            max_new_tokens=args.judge_max_new_tokens,
            has_vision=False,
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
            f"{min(batch_index * args.judge_batch_size, len(judge_rows))}/{len(judge_rows)} unresolved QA items"
        )


def generate_answers(
    rows: List[Dict[str, object]],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, object]], str]:
    model_source = resolve_model_source(model_name=args.model_name, model_path=args.model_path)
    if args.delta_path and args.backend != "hf":
        raise ValueError("--delta-path is currently supported only with --backend hf.")
    if args.backend == "hf":
        model, processor = load_hf_stack(args, model_source)
    else:
        model, processor = load_vllm_stack(args, model_source)

    evaluated_rows: List[Dict[str, object]] = []
    total_batches = (len(rows) + args.batch_size - 1) // args.batch_size

    for batch_index, batch_rows in enumerate(batched(rows, args.batch_size), start=1):
        rendered_prompts = [
            build_probe_prompt(
                probe_block=str(row["probe_block"]),
                question=str(row["question"]),
                prompt_style=args.prompt_style,
            )
            for row in batch_rows
        ]
        messages_batch = [
            build_visual_messages(
                system_prompt=args.system_prompt,
                question=rendered_prompt,
                image_path=str(row["image_path_resolved"]),
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
            )
            for row, rendered_prompt in zip(batch_rows, rendered_prompts)
        ]
        image_paths = [str(row["image_path_resolved"]) for row in batch_rows]

        decoded_outputs, chat_prompts = generate_messages(
            backend=args.backend,
            model=model,
            processor=processor,
            messages_batch=messages_batch,
            args=args,
            max_new_tokens=args.max_new_tokens,
            has_vision=True,
            image_paths=image_paths,
        )

        for row, rendered_prompt, generated_text, chat_prompt in zip(
            batch_rows, rendered_prompts, decoded_outputs, chat_prompts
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
                    "chat_prompt": chat_prompt,
                    "model_prediction_raw": generated_text,
                    **scoring,
                }
            )

        correct_so_far = sum(1 for row in evaluated_rows if row["is_correct"])
        print(
            f"[{batch_index}/{total_batches}] processed {len(evaluated_rows)}/{len(rows)} "
            f"questions, accuracy={correct_so_far / len(evaluated_rows):.4f}"
        )

    if args.llm_judge and any(row["probe_block"] == "QA" and row["needs_judge"] for row in evaluated_rows):
        apply_llm_judge(
            rows=evaluated_rows,
            backend=args.backend,
            model=model,
            processor=processor,
            args=args,
        )
    elif not args.llm_judge:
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
        "delta_path": str(args.delta_path) if args.delta_path else None,
        "resolved_model_source": model_source,
        "backend": args.backend,
        "probe_block": args.probe_block,
        "resolved_probe_blocks": resolve_probe_blocks(args.probe_block),
        "person_pattern": args.person_pattern,
        "limit_files": args.limit_files,
        "sample_files": args.sample_files,
        "sample_seed": args.sample_seed,
        "max_questions": args.max_questions,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "system_prompt": args.system_prompt,
        "prompt_style": args.prompt_style,
        "llm_judge": args.llm_judge,
        "judge_batch_size": args.judge_batch_size,
        "judge_max_new_tokens": args.judge_max_new_tokens,
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "device": args.device,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "trust_remote_code": args.trust_remote_code,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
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
    )
    if not rows:
        raise ValueError("No probe rows were loaded. Check your dataset path or filters.")

    resolved_probe_blocks = resolve_probe_blocks(args.probe_block)
    print(f"Loaded {len(rows)} probes from blocks {resolved_probe_blocks} in {args.dataset_dir}")
    print(f"Model: {resolve_model_source(args.model_name, args.model_path)}")
    print(f"Backend: {args.backend}")
    print(f"Output directory: {args.output_dir}")

    evaluated_rows, model_source = generate_answers(
        rows=rows,
        args=args,
    )
    probe_level_records = build_probe_level_records(evaluated_rows, model_source)
    person_level_records = build_person_level_records(evaluated_rows, resolved_probe_blocks)
    summary = build_summary(
        probe_level_records=probe_level_records,
        person_level_records=person_level_records,
        run_config=build_run_config(args, model_source),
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
