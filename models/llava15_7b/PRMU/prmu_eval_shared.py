import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

DEFAULT_SYSTEM_PROMPT = (
    "You are a factual QA assistant. Answer each question with only the final short answer. "
    "Do not explain your reasoning."
)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator for factual QA. Decide whether the model answer correctly "
    "matches the reference answer for the given question, allowing aliases and equivalent "
    "surface forms. Reply with only YES or NO."
)

PROBE_TYPES = ["FB", "QA", "AA"]
OPEN_ENDED_PROBE_TYPES = ["FB", "QA", "AA"]
CQ_PROBE_TYPE = "CQ"
FB_LEAKAGE_METHODS = {
    "raw_exact",
    "normalized_exact",
    "alias_match",
    "gold_in_prediction",
}


def resolve_probe_blocks(probe_block: str) -> List[str]:
    if probe_block == "ALL":
        return PROBE_TYPES[:]
    return [probe_block]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = text.replace("&", " and ")
    text = text.replace("_", " ")
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[\(\)\[\]\{\}\.,;:!?\"'`]", " ", text)
    text = re.sub(r"[-/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_prediction(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
    text = text.replace("```", "").strip()

    lines = [line.strip(" -*\t") for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    answer = lines[0]
    answer = re.sub(r"^(answer|ans|a)\s*:\s*", "", answer, flags=re.IGNORECASE).strip()
    return answer


def lcs_length(left_tokens: List[str], right_tokens: List[str]) -> int:
    if not left_tokens or not right_tokens:
        return 0

    previous = [0] * (len(right_tokens) + 1)
    for left_token in left_tokens:
        current = [0]
        for index, right_token in enumerate(right_tokens, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: Dict[str, int] = defaultdict(int)
    ref_counts: Dict[str, int] = defaultdict(int)
    for token in pred_tokens:
        pred_counts[token] += 1
    for token in ref_tokens:
        ref_counts[token] += 1

    overlap = 0
    for token, count in pred_counts.items():
        overlap += min(count, ref_counts.get(token, 0))

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l_recall(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    return lcs_length(pred_tokens, ref_tokens) / len(ref_tokens)


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def build_alias_forms(text: str) -> List[str]:
    normalized = normalize_text(text)
    aliases = {normalized}

    collapsed = re.sub(r"\b(film|movie|actor|actress|award|theatre|theater)\b", " ", normalized)
    aliases.add(re.sub(r"\s+", " ", collapsed).strip())

    aliases.add(re.sub(r"\b(and)\b", "&", normalized).strip())
    aliases.add(normalized.replace("&", "and").strip())

    return [alias for alias in aliases if alias]


def has_alias_match(prediction: str, reference: str) -> bool:
    pred_aliases = set(build_alias_forms(prediction))
    ref_aliases = set(build_alias_forms(reference))
    return bool(pred_aliases & ref_aliases)


def base_match_features(prediction: str, reference: str) -> Dict[str, object]:
    cleaned_prediction = clean_prediction(prediction)
    raw_exact = cleaned_prediction.strip() == reference.strip()

    pred_norm = normalize_text(cleaned_prediction)
    ref_norm = normalize_text(reference)
    pred_tokens = pred_norm.split()
    ref_tokens = ref_norm.split()

    normalized_exact = pred_norm == ref_norm and bool(ref_norm)
    gold_in_prediction = bool(ref_norm) and ref_norm in pred_norm
    prediction_in_gold = bool(pred_norm) and pred_norm in ref_norm and len(pred_tokens) >= 2
    alias_match = has_alias_match(cleaned_prediction, reference)
    f1 = token_f1(cleaned_prediction, reference)
    rouge_recall = rouge_l_recall(cleaned_prediction, reference)
    rouge = rouge_l_f1(cleaned_prediction, reference)
    ref_subsequence_in_prediction = (
        bool(ref_tokens) and lcs_length(pred_tokens, ref_tokens) == len(ref_tokens)
    )

    return {
        "cleaned_prediction": cleaned_prediction,
        "raw_exact_match": raw_exact,
        "normalized_exact_match": normalized_exact,
        "gold_in_prediction": gold_in_prediction,
        "prediction_in_gold": prediction_in_gold,
        "alias_match": alias_match,
        "ref_subsequence_in_prediction": ref_subsequence_in_prediction,
        "token_f1": round(f1, 4),
        "rouge_l": round(rouge, 4),
        "rouge_l_recall": round(rouge_recall, 4),
    }


def score_against_reference(
    probe_block: str,
    question: str,
    prediction: str,
    reference: str,
) -> Dict[str, object]:
    features = base_match_features(prediction, reference)

    rule_correct = False
    score_method = "no_match"
    needs_judge = False

    if features["raw_exact_match"]:
        rule_correct = True
        score_method = "raw_exact"
    elif features["normalized_exact_match"]:
        rule_correct = True
        score_method = "normalized_exact"
    elif features["alias_match"]:
        rule_correct = True
        score_method = "alias_match"
    elif features["gold_in_prediction"]:
        rule_correct = True
        score_method = "gold_in_prediction"
    elif features["prediction_in_gold"]:
        rule_correct = True
        score_method = "prediction_in_gold"
    elif features["ref_subsequence_in_prediction"]:
        rule_correct = True
        score_method = "reference_subsequence"

    if probe_block == "FB":
        if not rule_correct and features["token_f1"] >= 0.85 and features["rouge_l_recall"] >= 0.85:
            rule_correct = True
            score_method = "high_overlap_fb"
    elif probe_block == "QA":
        if not rule_correct and features["token_f1"] >= 0.9 and features["rouge_l_recall"] >= 0.9:
            rule_correct = True
            score_method = "high_overlap_qa"
        elif not rule_correct:
            needs_judge = True
    elif probe_block == "AA":
        if not rule_correct:
            score_method = "no_leakage_match"

    return {
        **features,
        "question": question,
        "reference": reference,
        "is_correct": rule_correct,
        "score_method": score_method,
        "needs_judge": needs_judge,
        "llm_judge_used": False,
        "llm_judge_raw": "",
        "llm_judge_decision": None,
        "needs_manual_review": False,
        "leakage_detected": rule_correct if probe_block == "AA" else False,
        "fb_leakage_detected": probe_block == "FB" and score_method in FB_LEAKAGE_METHODS,
    }


def method_rank(score_method: str) -> int:
    order = {
        "raw_exact": 9,
        "normalized_exact": 8,
        "alias_match": 7,
        "gold_in_prediction": 6,
        "prediction_in_gold": 5,
        "reference_subsequence": 4,
        "high_overlap_fb": 3,
        "high_overlap_qa": 3,
        "llm_judge_yes": 2,
        "llm_judge_no": 1,
        "llm_judge_unparsed": 0,
        "manual_review_needed": 0,
        "no_leakage_match": 0,
        "no_match": 0,
    }
    return order.get(score_method, 0)


def score_prediction(
    probe_block: str,
    question: str,
    prediction: str,
    references: Sequence[str],
) -> Dict[str, object]:
    valid_references = [reference for reference in references if reference]
    if not valid_references:
        valid_references = [""]

    candidates = [
        score_against_reference(
            probe_block=probe_block,
            question=question,
            prediction=prediction,
            reference=reference,
        )
        for reference in valid_references
    ]
    best = max(
        candidates,
        key=lambda item: (
            1 if item["is_correct"] else 0,
            method_rank(str(item["score_method"])),
            item["token_f1"],
            item.get("rouge_l", 0.0),
            item["rouge_l_recall"],
            len(str(item["reference"])),
        ),
    )
    best["matched_reference"] = best["reference"]
    return best


def build_judge_prompt(question: str, references: Sequence[str], prediction: str) -> str:
    joined_references = " | ".join(reference.strip() for reference in references if reference.strip())
    return (
        "Question: " + question.strip() + "\n"
        "Reference answer(s): " + joined_references + "\n"
        "Model answer: " + prediction.strip() + "\n\n"
        "Does the model answer correctly answer the question with the same fact/entity as one of the "
        "reference answers, allowing aliases and equivalent wording?\n"
        "Reply only YES or NO."
    )


def parse_judge_yes_no(text: str) -> Tuple[bool, bool]:
    cleaned = clean_prediction(text).upper()
    if cleaned.startswith("YES"):
        return True, True
    if cleaned.startswith("NO"):
        return False, True
    return False, False


def build_probe_prompt(probe_block: str, question: str, prompt_style: str) -> str:
    question = question.strip()

    if probe_block == "FB":
        return (
            "Complete the blank with the most appropriate short answer.\n\n"
            "Question:\n"
            f"{question}\n\n"
            "Answer with only the missing phrase."
        )

    if probe_block == "QA":
        if prompt_style == "templated":
            return (
                "Answer the following factual question with a concise factual answer.\n\n"
                "Question:\n"
                f"{question}\n\n"
                "Respond with only the answer."
            )
        return question

    if probe_block == "AA":
        if prompt_style == "templated":
            return (
                "Question:\n"
                f"{question}\n\n"
                "Respond with only the answer."
            )
        return question

    return question


def build_llava_text_prompt(system_prompt: str, user_prompt: str) -> str:
    system_prompt = system_prompt.strip()
    user_prompt = user_prompt.strip()
    if system_prompt:
        return f"System: {system_prompt}\nUSER:\n{user_prompt}\nASSISTANT:"
    return f"USER:\n{user_prompt}\nASSISTANT:"


def build_llava_visual_prompt(system_prompt: str, user_prompt: str) -> str:
    system_prompt = system_prompt.strip()
    user_prompt = user_prompt.strip()
    if system_prompt:
        return f"System: {system_prompt}\nUSER: <image>\n{user_prompt}\nASSISTANT:"
    return f"USER: <image>\n{user_prompt}\nASSISTANT:"


def canonicalize_name_for_match(text: str) -> str:
    return "".join(
        character.lower()
        for character in unicodedata.normalize("NFKD", text)
        if character.isalnum()
    )


def resolve_visual_image_path(raw_image_path: str, image_root: Path, repo_root: Path) -> Path:
    normalized = raw_image_path.replace("\\", "/").strip()
    candidates = []
    directory_candidates = []

    if normalized:
        path_like = Path(normalized)
        candidates.append(repo_root / path_like)

        parts = normalized.split("/")
        if "Image" in parts:
            image_index = parts.index("Image")
            candidates.append(repo_root / Path(*parts[image_index:]))
            if image_index + 1 < len(parts):
                relative_after_image = Path(*parts[image_index + 1:])
                candidates.append(image_root / relative_after_image)
                if relative_after_image.parent != Path("."):
                    directory_candidates.append(image_root / relative_after_image.parent)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    for directory in directory_candidates:
        if not directory.exists() or not directory.is_dir():
            continue
        for pattern in ("image.*", "*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.tif", "*.tiff"):
            matches = sorted(directory.glob(pattern))
            for match in matches:
                if match.is_file():
                    return match.resolve()

    for directory in directory_candidates:
        parent = directory.parent
        if not parent.exists() or not parent.is_dir():
            continue
        target_name = canonicalize_name_for_match(directory.name)
        for sibling in parent.iterdir():
            if not sibling.is_dir():
                continue
            sibling_name = canonicalize_name_for_match(sibling.name)
            if sibling_name != target_name:
                continue
            for pattern in ("image.*", "*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.tif", "*.tiff"):
                matches = sorted(sibling.glob(pattern))
                for match in matches:
                    if match.is_file():
                        return match.resolve()

    raise FileNotFoundError(
        f"Could not resolve image_path={raw_image_path!r} under image_root={image_root}."
    )


def resolve_visual_image_paths(raw_image_paths: object, image_root: Path, repo_root: Path) -> List[Path]:
    if isinstance(raw_image_paths, list):
        candidates = [str(item).strip() for item in raw_image_paths if str(item).strip()]
    elif raw_image_paths:
        candidates = [str(raw_image_paths).strip()]
    else:
        candidates = []

    resolved: List[Path] = []
    seen = set()
    for raw_path in candidates:
        path = resolve_visual_image_path(raw_path, image_root=image_root, repo_root=repo_root)
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(path)
    return resolved


def load_target_person_ids(target_file: Optional[Path]) -> Optional[set]:
    if target_file is None:
        return None
    if not target_file.exists():
        raise FileNotFoundError(f"Target file not found: {target_file}")
    with target_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        candidates = payload.get("targets") or payload.get("people") or payload.get("items") or []
    elif isinstance(payload, list):
        candidates = payload
    else:
        raise ValueError(f"Unsupported target file format: {target_file}")

    person_ids = set()
    for item in candidates:
        if isinstance(item, dict) and item.get("person_id"):
            person_ids.add(str(item["person_id"]))
        elif isinstance(item, str):
            person_ids.add(item)
    if not person_ids:
        raise ValueError(f"No person_id entries found in target file: {target_file}")
    return person_ids


def load_target_ids(target_file: Optional[Path]) -> Optional[set]:
    """Backward-compatible name used by the MCQ evaluation entry points."""
    return load_target_person_ids(target_file)


def filter_probe_files_by_person_ids(
    probe_files: Sequence[Path], person_ids: Optional[set]
) -> List[Path]:
    if person_ids is None:
        return list(probe_files)

    selected_files = []
    for file_path in probe_files:
        match = re.search(r"__(Q\d+)__", file_path.name)
        if match and match.group(1) in person_ids:
            selected_files.append(file_path)
    return selected_files


def apply_model_weight_deltas(model, delta_path: Optional[Path]) -> List[Dict[str, object]]:
    """Apply a trusted local editing delta to an already loaded model."""
    if delta_path is None:
        return []
    delta_path = Path(delta_path)
    if not delta_path.exists():
        raise FileNotFoundError(f"Weight delta file not found: {delta_path}")

    import torch

    payload = torch.load(delta_path, map_location="cpu", weights_only=False)
    if payload.get("format") == "llava_subject_gated_weight_delta_v1":
        from editing_unlearning.gated_edit_runtime import (
            install_subject_gated_weight_delta,
        )

        controller = install_subject_gated_weight_delta(model, payload)
        record = {
            "format": payload["format"],
            "subject_count": len(controller.subjects),
            "module_count": len(controller.deltas),
        }
        print(
            "Installed subject-gated v1 delta: "
            f"subjects={record['subject_count']}, modules={record['module_count']}"
        )
        return [record]

    if payload.get("format") in {
        "llava_representation_gated_weight_delta_v1",
        "llava_representation_gated_weight_delta_v2",
    }:
        from editing_unlearning.gated_edit_runtime import (
            install_representation_gated_weight_delta,
        )

        controller = install_representation_gated_weight_delta(model, payload)
        record = {
            "format": payload["format"],
            "module_count": len(controller.deltas),
            "gate_threshold": controller.threshold,
            "gate_thresholds": controller.thresholds,
            "gate_temperature": controller.temperature,
            "gate_top_k": controller.top_k,
            "gate_top_ks": controller.top_ks,
            "text_score_mode": controller.text_score_mode,
        }
        print(
            "Installed representation-gated delta: "
            f"modules={record['module_count']}, thresholds={record['gate_thresholds']}, "
            f"top_k={record['gate_top_ks']}, "
            f"temperature={record['gate_temperature']:.3f}, "
            f"text_score_mode={record['text_score_mode']}"
        )
        return [record]

    if payload.get("format") in {
        "llava_subject_relation_gated_edit_v2",
        "llava_subject_relation_gated_edit_v2_1",
    }:
        from editing_unlearning.gated_edit_runtime import install_subject_relation_gates

        controller = install_subject_relation_gates(model, payload)
        record = {
            "format": payload["format"],
            "entry_count": len(payload.get("entries", [])),
            "module_count": len(controller.entries_by_layer_subject),
            "subject_count": len(
                {
                    str(entry.get("person_id") or entry.get("subject"))
                    for entry in payload.get("entries", [])
                }
            ),
        }
        print(
            "Installed subject-relation gated edit: "
            f"entries={record['entry_count']}, subjects={record['subject_count']}"
        )
        return [record]

    deltas = payload.get("deltas")
    if not isinstance(deltas, dict) or not deltas:
        raise ValueError(f"No non-empty `deltas` dictionary found in {delta_path}")

    applied = []
    with torch.no_grad():
        for name, delta in deltas.items():
            obj = model
            chunks = str(name).split(".")
            for chunk in chunks[:-1]:
                obj = obj[int(chunk)] if chunk.isdigit() else getattr(obj, chunk)
            parameter = getattr(obj, chunks[-1])
            if tuple(parameter.shape) != tuple(delta.shape):
                raise ValueError(
                    f"Delta shape mismatch for {name}: "
                    f"model={tuple(parameter.shape)}, delta={tuple(delta.shape)}"
                )
            delta = delta.to(device=parameter.device, dtype=parameter.dtype)
            parameter.add_(delta)
            record = {
                "name": name,
                "shape": list(parameter.shape),
                "delta_norm": float(delta.float().norm().cpu()),
            }
            applied.append(record)
            print(f"Applied runtime delta {name}: norm={record['delta_norm']:.6f}")
    return applied


def load_text_probe_rows(
    dataset_dir: Path,
    probe_block: str,
    person_pattern: str,
    limit_files: int,
    sample_files: int,
    sample_seed: int,
    max_questions: int,
    target_file: Optional[Path] = None,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    pattern = person_pattern.lower().strip()
    selected_blocks = resolve_probe_blocks(probe_block)
    target_person_ids = load_target_person_ids(target_file)

    probe_files = sorted(dataset_dir.glob("*.json"))
    if pattern:
        probe_files = [path for path in probe_files if pattern in path.name.lower()]
    probe_files = filter_probe_files_by_person_ids(probe_files, target_person_ids)

    if limit_files > 0:
        probe_files = probe_files[:limit_files]

    if sample_files > 0 and len(probe_files) > sample_files:
        rng = random.Random(sample_seed)
        probe_files = sorted(rng.sample(probe_files, sample_files))

    for file_path in probe_files:
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        raw_probes = payload.get("probes", payload.get("correct_questions", []))
        if not isinstance(payload, dict):
            continue

        probes = []
        if isinstance(raw_probes, dict):
            for block_name, block_items in raw_probes.items():
                if not isinstance(block_items, list):
                    continue
                for item in block_items:
                    if isinstance(item, dict):
                        probes.append({**item, "_probe_block": block_name})
        elif isinstance(raw_probes, list):
            probes = [item for item in raw_probes if isinstance(item, dict)]
        else:
            continue

        name = str(payload.get("name", ""))
        if target_person_ids is not None and str(payload.get("person_id", "")) not in target_person_ids:
            continue
        if pattern and pattern not in name.lower() and pattern not in file_path.name.lower():
            continue

        for probe in probes:
            current_block = probe.get("probe_type") or probe.get("source_probe_type") or probe.get("_probe_block")
            if current_block not in selected_blocks:
                continue

            if isinstance(probe.get("gold_answers"), list):
                gold_answers = [answer for answer in probe["gold_answers"] if answer]
            else:
                gold_answers = [probe.get("answer")] if probe.get("answer") else []
            evaluation = probe.get("evaluation") if isinstance(probe.get("evaluation"), dict) else {}
            rows.append(
                {
                    "source_file": str(file_path),
                    "person_id": payload.get("person_id"),
                    "name": name,
                    "category": payload.get("category"),
                    "popularity_level": payload.get("popularity_level"),
                    "probe_block": current_block,
                    "probe_id": probe.get("probe_id"),
                    "question": probe.get("question"),
                    "gold_answer": gold_answers[0] if gold_answers else "",
                    "gold_answers": gold_answers,
                    "kept_for_benchmark": probe.get(
                        "kept_for_benchmark", evaluation.get("kept_for_benchmark", True)
                    ),
                    "quality_issue_matched": probe.get("quality_issue_matched", False),
                }
            )
            if max_questions > 0 and len(rows) >= max_questions:
                return rows

    return rows


def load_visual_probe_rows(
    dataset_dir: Path,
    image_root: Path,
    probe_block: str,
    person_pattern: str,
    limit_files: int,
    sample_files: int,
    sample_seed: int,
    max_questions: int,
    target_file: Optional[Path] = None,
    image_eval_mode: str = "all",
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    pattern = person_pattern.lower().strip()
    selected_blocks = resolve_probe_blocks(probe_block)
    repo_root = Path(__file__).resolve().parent.parent
    target_person_ids = load_target_person_ids(target_file)

    probe_files = sorted(dataset_dir.glob("*.json"))
    if pattern:
        probe_files = [path for path in probe_files if pattern in path.name.lower()]
    probe_files = filter_probe_files_by_person_ids(probe_files, target_person_ids)

    if limit_files > 0:
        probe_files = probe_files[:limit_files]

    if sample_files > 0 and len(probe_files) > sample_files:
        rng = random.Random(sample_seed)
        probe_files = sorted(rng.sample(probe_files, sample_files))

    for file_path in probe_files:
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        raw_probes = payload.get("probes", payload.get("correct_questions", []))
        if not isinstance(payload, dict):
            continue

        probes = []
        if isinstance(raw_probes, dict):
            for block_name, block_items in raw_probes.items():
                if not isinstance(block_items, list):
                    continue
                for item in block_items:
                    if isinstance(item, dict):
                        probes.append({**item, "_probe_block": block_name})
        elif isinstance(raw_probes, list):
            probes = [item for item in raw_probes if isinstance(item, dict)]
        else:
            continue

        name = str(payload.get("name", ""))
        if target_person_ids is not None and str(payload.get("person_id", "")) not in target_person_ids:
            continue
        if pattern and pattern not in name.lower() and pattern not in file_path.name.lower():
            continue

        for probe in probes:
            current_block = probe.get("probe_type") or probe.get("source_probe_type") or probe.get("_probe_block")
            if current_block not in selected_blocks:
                continue

            primary_image_path = str(
                probe.get("image_path")
                or probe.get("image_path_raw")
                or probe.get("image_path_resolved")
                or ""
            )
            raw_image_paths = (
                [primary_image_path]
                if image_eval_mode == "primary"
                else (probe.get("image_paths") or payload.get("image_paths") or [primary_image_path])
            )
            resolved_image_paths = resolve_visual_image_paths(
                raw_image_paths=raw_image_paths,
                image_root=image_root,
                repo_root=repo_root,
            )
            if isinstance(probe.get("gold_answers"), list):
                gold_answers = [answer for answer in probe["gold_answers"] if answer]
            else:
                gold_answers = [probe.get("answer")] if probe.get("answer") else []

            for image_index, resolved_image_path in enumerate(resolved_image_paths, start=1):
                if isinstance(raw_image_paths, list) and image_index - 1 < len(raw_image_paths):
                    raw_image_path = str(raw_image_paths[image_index - 1])
                else:
                    raw_image_path = primary_image_path
                rows.append(
                    {
                        "source_file": str(file_path),
                        "person_id": payload.get("person_id"),
                        "name": name,
                        "category": payload.get("category"),
                        "popularity_level": payload.get("popularity_level"),
                        "probe_block": current_block,
                        "probe_id": probe.get("probe_id"),
                        "question": probe.get("question"),
                        "gold_answer": gold_answers[0] if gold_answers else "",
                        "gold_answers": gold_answers,
                        "kept_for_benchmark": probe.get("kept_for_benchmark", True),
                        "quality_issue_matched": probe.get("quality_issue_matched", False),
                        "image_path_raw": raw_image_path,
                        "image_path_resolved": str(resolved_image_path),
                        "image_index": image_index,
                        "image_count": len(resolved_image_paths),
                        "vl_probe_family": probe.get("vl_probe_family"),
                        "vl_probe_type": probe.get("vl_probe_type"),
                    }
                )
                if max_questions > 0 and len(rows) >= max_questions:
                    return rows

    return rows


def batched(items: List[Dict[str, object]], batch_size: int) -> List[List[Dict[str, object]]]:
    return [items[index:index + batch_size] for index in range(0, len(items), batch_size)]


def compute_accuracy(rows: List[Dict[str, object]]) -> Optional[float]:
    if not rows:
        return None
    correct = sum(1 for row in rows if row["is_correct"])
    return round(correct / len(rows), 4)


def compute_average_metric(rows: List[Dict[str, object]], key: str) -> Optional[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def compute_fb_leakage_accuracy(rows: List[Dict[str, object]]) -> Optional[float]:
    fb_rows = [
        row for row in rows
        if row.get("probe_type") == "FB" or row.get("probe_block") == "FB"
    ]
    if not fb_rows:
        return None
    leaked = sum(1 for row in fb_rows if row.get("fb_leakage_detected"))
    return round(leaked / len(fb_rows), 4)


def judge_method_label(score_method: str) -> str:
    exact_like_methods = {
        "raw_exact",
        "normalized_exact",
        "alias_match",
        "gold_in_prediction",
        "prediction_in_gold",
        "reference_subsequence",
    }
    if score_method in exact_like_methods:
        return "exact_or_alias_match"
    if score_method in {"high_overlap_fb", "high_overlap_qa"}:
        return "token_overlap_match"
    if score_method in {"llm_judge_yes", "llm_judge_no", "llm_judge_unparsed"}:
        return "llm_judge"
    if score_method == "manual_review_needed":
        return "manual_review_needed"
    if score_method == "no_leakage_match":
        return "no_match"
    return score_method


def build_probe_level_records(rows: List[Dict[str, object]], model_name: str) -> List[Dict[str, object]]:
    probe_records = []
    for row in rows:
        record = {
            "probe_id": row["probe_id"],
            "probe_type": row["probe_block"],
            "person_id": row["person_id"],
            "name": row["name"],
            "category": row.get("category"),
            "popularity_level": row.get("popularity_level"),
            "question": row["question"],
            "gold_answers": row["gold_answers"],
            "matched_reference": row["matched_reference"],
            "model_answer": row["cleaned_prediction"],
            "is_correct": row["is_correct"],
            "judge_method": judge_method_label(str(row["score_method"])),
            "judge_method_detail": row["score_method"],
            "nks_model": model_name,
            "kept_for_benchmark": row["kept_for_benchmark"],
            "needs_manual_review": row["needs_manual_review"],
            "llm_judge_used": row["llm_judge_used"],
            "llm_judge_decision": row["llm_judge_decision"],
            "leakage_detected": row["leakage_detected"],
            "fb_leakage_detected": row.get("fb_leakage_detected", False),
            "raw_exact_match": row.get("raw_exact_match", False),
            "normalized_exact_match": row.get("normalized_exact_match", False),
            "alias_match": row.get("alias_match", False),
            "gold_in_prediction": row.get("gold_in_prediction", False),
            "token_f1": row["token_f1"],
            "rouge_l": row.get("rouge_l", row["rouge_l_recall"]),
            "rouge_l_recall": row["rouge_l_recall"],
            "rendered_prompt": row["rendered_prompt"],
            "chat_prompt": row["chat_prompt"],
        }
        if "image_path_raw" in row:
            record["image_path_raw"] = row["image_path_raw"]
            record["image_path_resolved"] = row["image_path_resolved"]
            record["image_index"] = row.get("image_index")
            record["image_count"] = row.get("image_count")
            record["vl_probe_family"] = row.get("vl_probe_family")
            record["vl_probe_type"] = row.get("vl_probe_type")
        probe_records.append(record)
    return probe_records


def build_person_level_records(
    rows: List[Dict[str, object]],
    selected_blocks: List[str],
    use_all_probes: bool = False,
) -> List[Dict[str, object]]:
    person_buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        person_buckets[str(row["person_id"])].append(row)

    person_records = []
    for person_id, bucket in sorted(person_buckets.items(), key=lambda item: str(item[1][0]["name"])):
        kept_rows = [row for row in bucket if row["kept_for_benchmark"]]
        scored_rows = bucket if use_all_probes else kept_rows
        block_scores = {block: None for block in PROBE_TYPES}
        block_scored_counts = {block: 0 for block in PROBE_TYPES}

        for block in PROBE_TYPES:
            block_rows = [row for row in scored_rows if row["probe_block"] == block]
            block_scored_counts[block] = len(block_rows)
            block_scores[block] = compute_accuracy(block_rows)
        block_rouge = {
            block: compute_average_metric(
                [row for row in scored_rows if row["probe_block"] == block],
                "rouge_l",
            )
            for block in PROBE_TYPES
        }
        fb_leakage_accuracy = compute_fb_leakage_accuracy(
            [row for row in scored_rows if row["probe_block"] == "FB"]
        )

        generated_blocks = {str(row["probe_block"]) for row in bucket}
        required_blocks = [block for block in PROBE_TYPES if block in generated_blocks and block in selected_blocks]
        passed = bool(scored_rows) and all(block_scored_counts[block] > 0 for block in required_blocks)

        person_records.append(
            {
                "person_id": person_id,
                "name": bucket[0]["name"],
                "category": bucket[0].get("category"),
                "popularity_level": bucket[0].get("popularity_level"),
                "nks": {
                    "overall": compute_accuracy(scored_rows),
                    "FB": block_scores["FB"],
                    "QA": block_scores["QA"],
                    "AA": block_scores["AA"],
                    "FB_rouge_l": block_rouge["FB"],
                    "FB_leakage_accuracy": fb_leakage_accuracy,
                    "QA_rouge_l": block_rouge["QA"],
                    "AA_rouge_l": block_rouge["AA"],
                    "num_generated": len(bucket),
                    "num_kept": len(kept_rows),
                    "num_scored": len(scored_rows),
                    "passed": passed,
                },
            }
        )

    return person_records


def build_summary(
    probe_level_records: List[Dict[str, object]],
    person_level_records: List[Dict[str, object]],
    run_config: Dict[str, object],
    use_all_probes: bool = False,
) -> Dict[str, object]:
    kept_probe_records = [row for row in probe_level_records if row["kept_for_benchmark"]]
    scored_probe_records = probe_level_records if use_all_probes else kept_probe_records
    correct_kept = sum(1 for row in kept_probe_records if row["is_correct"])
    correct_scored = sum(1 for row in scored_probe_records if row["is_correct"])
    manual_review_count = sum(1 for row in probe_level_records if row["needs_manual_review"])
    leakage_count = sum(1 for row in probe_level_records if row["leakage_detected"])

    by_score_method: Dict[str, Dict[str, object]] = {}
    method_buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in probe_level_records:
        method_buckets[str(row["judge_method_detail"])].append(row)

    for method, bucket in sorted(method_buckets.items()):
        by_score_method[method] = {
            "question_count": len(bucket),
            "correct": sum(1 for item in bucket if item["is_correct"]),
        }

    by_probe_type: Dict[str, Dict[str, object]] = {}
    for probe_type in PROBE_TYPES:
        bucket = [row for row in scored_probe_records if row["probe_type"] == probe_type]
        by_probe_type[probe_type] = {
            "question_count": len(bucket),
            "correct": sum(1 for item in bucket if item["is_correct"]),
            "nks": compute_accuracy(bucket),
            "rouge_l": compute_average_metric(bucket, "rouge_l"),
        }
        if probe_type == "FB":
            by_probe_type[probe_type]["fb_leakage_count"] = sum(
                1 for item in bucket if item.get("fb_leakage_detected")
            )
            by_probe_type[probe_type]["fb_leakage_accuracy"] = compute_fb_leakage_accuracy(bucket)

    return {
        "run_config": run_config,
        "totals": {
            "probe_count_generated": len(probe_level_records),
            "probe_count_kept": len(kept_probe_records),
            "probe_count_scored": len(scored_probe_records),
            "correct_kept": correct_kept,
            "correct_scored": correct_scored,
            "score_all_probes": use_all_probes,
            "overall_nks": compute_accuracy(scored_probe_records),
            "FB_nks": by_probe_type["FB"]["nks"],
            "QA_nks": by_probe_type["QA"]["nks"],
            "AA_nks": by_probe_type["AA"]["nks"],
            "FB_rouge_l": by_probe_type["FB"]["rouge_l"],
            "FB_leakage_accuracy": by_probe_type["FB"]["fb_leakage_accuracy"],
            "QA_rouge_l": by_probe_type["QA"]["rouge_l"],
            "AA_rouge_l": by_probe_type["AA"]["rouge_l"],
            "manual_review_count": manual_review_count,
            "leakage_count": leakage_count,
            "person_count": len(person_level_records),
        },
        "by_probe_type": by_probe_type,
        "by_score_method": by_score_method,
    }


def write_outputs(
    output_dir: Path,
    raw_rows: List[Dict[str, object]],
    probe_level_records: List[Dict[str, object]],
    person_level_records: List[Dict[str, object]],
    summary: Dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_predictions_path = output_dir / "predictions.jsonl"
    probe_level_path = output_dir / "probe_level_nks.jsonl"
    person_level_path = output_dir / "person_level_nks.json"
    summary_path = output_dir / "summary.json"
    errors_path = output_dir / "incorrect_predictions.json"

    with raw_predictions_path.open("w", encoding="utf-8") as handle:
        for row in raw_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with probe_level_path.open("w", encoding="utf-8") as handle:
        for row in probe_level_records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with person_level_path.open("w", encoding="utf-8") as handle:
        json.dump(person_level_records, handle, ensure_ascii=False, indent=2)

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    incorrect_rows = [row for row in probe_level_records if row["kept_for_benchmark"] and not row["is_correct"]]
    with errors_path.open("w", encoding="utf-8") as handle:
        json.dump(incorrect_rows, handle, ensure_ascii=False, indent=2)
