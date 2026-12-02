"""Qwen2/2.5-VL helpers used by SGPE-style editing scripts."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Dict, List, Sequence


VISUAL_IDENTITY_PROMPT = (
    "Identify the person shown in the image. Answer with a concise name only."
)


def resolve_model_source(model_name: str, model_path: str) -> str:
    model_path = str(model_path).strip()
    if model_path:
        path = Path(model_path)
        if model_path.startswith(("/path/to/", "path/to/")):
            raise ValueError("`--model-path` is still an example placeholder.")
        if not path.exists():
            raise FileNotFoundError(f"`--model-path` does not exist: {model_path}")
        if not path.is_dir() or not (path / "config.json").exists():
            raise FileNotFoundError(
                f"`--model-path` does not look like a HF checkpoint: {model_path}"
            )
        return str(path)
    return model_name


def resolve_torch_dtype(dtype_name: str):
    if dtype_name == "auto":
        return "auto"
    import torch

    return getattr(torch, dtype_name)


def install_torch_device_mesh_compat() -> None:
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


def resolve_qwen_vl_model_class(model_source: str):
    import transformers

    source = str(model_source).lower()
    qwen25_cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
    qwen2_cls = getattr(transformers, "Qwen2VLForConditionalGeneration", None)
    if "qwen2.5-vl" in source:
        if qwen25_cls is None:
            raise RuntimeError("Transformers does not provide Qwen2_5_VLForConditionalGeneration.")
        return qwen25_cls
    if "qwen2-vl" in source:
        if qwen2_cls is None:
            raise RuntimeError("Transformers does not provide Qwen2VLForConditionalGeneration.")
        return qwen2_cls
    if qwen25_cls is not None:
        return qwen25_cls
    if qwen2_cls is not None:
        return qwen2_cls
    raise RuntimeError("No compatible Qwen VL model class found.")


def resolve_model_loading(device_map: str, device: str):
    normalized_device = str(device).strip()
    normalized_map = str(device_map).strip()
    if normalized_device:
        return None, normalized_device
    if not normalized_map or normalized_map.lower() == "none":
        return None, ""
    return normalized_map, ""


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


def load_qwen_vl_stack(
    model_source: str,
    torch_dtype_name: str = "float16",
    device_map: str = "auto",
    device: str = "",
    trust_remote_code: bool = True,
    local_files_only: bool = False,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
):
    install_torch_device_mesh_compat()

    import torch
    from transformers import AutoProcessor

    local_only = local_files_only or Path(model_source).exists()
    model_cls = resolve_qwen_vl_model_class(model_source)
    resolved_device_map, target_device = resolve_model_loading(device_map, device)
    model = model_cls.from_pretrained(
        model_source,
        torch_dtype=resolve_torch_dtype(torch_dtype_name),
        device_map=resolved_device_map,
        local_files_only=local_only,
        trust_remote_code=trust_remote_code,
    )
    if target_device:
        model.to(target_device)
        model._prmu_input_device = torch.device(target_device)
    model.eval()

    processor_kwargs = {}
    if min_pixels is not None:
        processor_kwargs["min_pixels"] = min_pixels
    if max_pixels is not None:
        processor_kwargs["max_pixels"] = max_pixels
    processor = AutoProcessor.from_pretrained(
        model_source,
        local_files_only=local_only,
        trust_remote_code=trust_remote_code,
        **processor_kwargs,
    )
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None and processor.tokenizer.eos_token is not None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model, processor


def build_text_messages(system_prompt: str, question: str) -> List[Dict[str, object]]:
    messages: List[Dict[str, object]] = []
    if str(system_prompt).strip():
        messages.append({"role": "system", "content": str(system_prompt)})
    messages.append({"role": "user", "content": str(question)})
    return messages


def build_visual_messages(
    system_prompt: str,
    question: str,
    image_path: str,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> List[Dict[str, object]]:
    image_content: Dict[str, object] = {
        "type": "image",
        "image": str(Path(image_path).resolve()),
    }
    if min_pixels is not None:
        image_content["min_pixels"] = min_pixels
    if max_pixels is not None:
        image_content["max_pixels"] = max_pixels
    messages: List[Dict[str, object]] = []
    if str(system_prompt).strip():
        messages.append({"role": "system", "content": str(system_prompt)})
    messages.append(
        {
            "role": "user",
            "content": [image_content, {"type": "text", "text": str(question)}],
        }
    )
    return messages


def format_text_prompt(processor, system_prompt: str, question: str) -> str:
    return processor.apply_chat_template(
        build_text_messages(system_prompt, question),
        tokenize=False,
        add_generation_prompt=True,
    )


def format_visual_prompt(
    processor,
    system_prompt: str,
    question: str,
    image_path: str,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> str:
    return processor.apply_chat_template(
        build_visual_messages(system_prompt, question, image_path, min_pixels, max_pixels),
        tokenize=False,
        add_generation_prompt=True,
    )


def load_pil_image(image_path: str):
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(image_path) as image:
        image.load()
        return image.convert("RGB")


def get_qwen_language_layers(model):
    candidates = [
        ("model.layers", ["model", "layers"]),
        ("language_model.model.layers", ["language_model", "model", "layers"]),
        ("language_model.layers", ["language_model", "layers"]),
    ]
    for label, attrs in candidates:
        obj = model
        ok = True
        for attr in attrs:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok:
            print(f"Using Qwen language layers at `{label}` ({len(obj)} layers)")
            return label, obj
    raise AttributeError("Could not locate Qwen language decoder layers.")


def qwen_edit_module_name(layer: int, module_path: str = "mlp.down_proj") -> str:
    return f"model.layers.{layer}.{module_path}"


def resolve_layer_edit_module(layer, module_path: str = "mlp.down_proj"):
    obj = layer
    for chunk in module_path.split("."):
        obj = getattr(obj, chunk)
    if not hasattr(obj, "weight") or obj.weight.ndim != 2:
        raise ValueError(f"Editable module `{module_path}` is not a 2D linear layer.")
    return obj


def tokenize_formatted_prompts(tokenizer, prompts: Sequence[str]):
    return tokenizer(list(prompts), padding=True, return_tensors="pt")


def generate_batch_text_prompts(
    model,
    tokenizer,
    prompts: Sequence[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    import torch

    inputs = tokenizer(
        list(prompts),
        padding=True,
        return_tensors="pt",
    ).to(select_model_input_device(model))

    do_sample = temperature > 0
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "remove_invalid_values": True,
        "renormalize_logits": True,
    }
    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p
    if tokenizer.eos_token_id is not None:
        generate_kwargs["eos_token_id"] = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        generate_kwargs["pad_token_id"] = tokenizer.pad_token_id

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, **generate_kwargs)

    trimmed_ids = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return tokenizer.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
