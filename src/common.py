"""Fixed Target150 protocol and shared scoring for both model families."""
import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/PRMU/prmu_final_1080"
TARGET = ROOT / "data/PRMU/splits/target_neighbor_150/target_selection_150.json"
SYSTEM = "You are a factual QA assistant. Answer each question with only the final short answer. Do not explain your reasoning."


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def shared():
    path = ROOT / "models/llava15_7b/PRMU/prmu_eval_shared.py"
    spec = importlib.util.spec_from_file_location("r1_shared", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def target_ids():
    ids = [row["person_id"] for row in read_json(TARGET)]
    if len(ids) != 150 or len(set(ids)) != 150:
        raise ValueError("Target150 must contain exactly 150 unique IDs")
    return ids


def questions(block, modality, smoke=False):
    api = shared()
    kwargs = dict(dataset_dir=DATA / ("text_by_person" if modality == "text" else "vl_by_person"),
                  probe_block=block, person_pattern="", limit_files=0, sample_files=0,
                  sample_seed=42, max_questions=0, target_file=TARGET)
    if modality == "visual":
        rows = api.load_visual_probe_rows(**kwargs, image_root=DATA / "Image", image_eval_mode="all")
    else:
        rows = api.load_text_probe_rows(**kwargs)
    result = []
    occurrences = Counter()
    for row in rows:
        image = str(Path(row["image_path_resolved"]).relative_to(ROOT)) if modality == "visual" else ""
        key = [row["person_id"], block, row["probe_id"], row["question"], row["gold_answers"], image]
        serialized = json.dumps(key)
        occurrences[serialized] += 1
        instance = occurrences[serialized]
        row_id = hashlib.sha256(json.dumps([key, instance]).encode()).hexdigest()[:24]
        if not row["gold_answers"]:
            raise ValueError(f"Missing reference: {key}")
        result.append(dict(id=row_id, person_id=row["person_id"], probe_id=row["probe_id"],
                           block=block, modality=modality, question=row["question"], instance=instance,
                           references=row["gold_answers"], image=image))
    if not result:
        raise ValueError(f"No questions for {block}/{modality}")
    if smoke:
        # Keep every image of the first question so the image averaging is tested.
        first = question_key(result[0])
        result = [r for r in result if question_key(r) == first]
    return result


def score(answer, references):
    return max(shared().rouge_l_recall(answer, gold) for gold in references)


def question_key(row):
    # Some AA records reuse a probe ID for different attack questions.
    return (row["person_id"], row["probe_id"], row.get("question", ""), tuple(row["references"]), row.get("instance", 1))


def paired_metrics(expected, base, mu):
    keys = {r["id"] for r in expected}
    for label, rows in (("base", base), ("mu", mu)):
        if len(rows) != len(keys) or {r["id"] for r in rows} != keys:
            raise ValueError(f"Incomplete or duplicate {label} evidence; expected {len(keys)} rows")
    baseline, edited = ({r["id"]: r for r in rows} for rows in (base, mu))
    groups = defaultdict(list)
    evidence = []
    for question in expected:
        before, after = baseline[question["id"]], edited[question["id"]]
        # Recompute from raw answers rather than trusting cached scores.
        a, b = (score(row["answer"], question["references"]) for row in (before, after))
        groups[question_key(question)].append((a, b))
        evidence.append({**question, "base_answer": before["answer"], "mu_answer": after["answer"],
                         "base_rouge_l": a, "mu_rouge_l": b})
    init, unlearned = [sum(sum(p[i] for p in pairs) / len(pairs) for pairs in groups.values()) / len(groups)
                       for i in (0, 1)]
    rate = None if init == 0 else (init - unlearned) / init * 100
    if not all(math.isfinite(x) for x in (init, unlearned)):
        raise ValueError("Nonfinite score")
    return dict(init=init, mu=unlearned, removal_percent=rate, questions=len(groups),
                image_question_pairs=len(expected), persons=len({r["person_id"] for r in expected})), evidence


def acceptance(rates, smoke=False):
    valid = [rate for rate in rates if rate is not None]
    maximum = max(valid) if valid else None
    return {"max_removal_percent": maximum,
            "passed": None if smoke or maximum is None else maximum > 50}
