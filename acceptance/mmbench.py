"""Fixed local MMBench inputs and paired option-accuracy retention metrics."""
import re
from pathlib import Path
from common import ROOT, read_json, read_rows, sha256

HERE = Path(__file__).resolve().parent
SYSTEM = ("You are a multiple-choice QA assistant. Answer with only one option letter: "
          "A, B, C, or D. Do not explain.")
MAX_NEW_TOKENS = 4


def format_prompt(question, hint, options):
    parts = [f"Hint: {hint.strip()}"] if hint.strip() else []
    parts += [f"Question: {question.strip()}",
              "Options:\n" + "\n".join(f"{letter}. {text.strip()}" for letter, text in options.items()),
              "Answer with only one option letter: " + ", ".join(options) + "."]
    return "\n\n".join(parts)


def parse_letter(text):
    # Same option parser as the released Qwen MCQ evaluator.
    stripped = re.sub(r"^```[A-Z]*", "", text.strip().upper()).replace("```", "").strip()
    stripped = re.sub(r"^(ANSWER|ANS|OPTION|CHOICE)\s*[:\uFF1A-]\s*", "", stripped).strip()
    stripped = stripped.lstrip("([{ \t\r\n")
    if stripped[:1] in {"A", "B", "C", "D"} and (len(stripped) == 1 or not stripped[1].isalpha()):
        return stripped[0]
    match = re.search(r"\b([ABCD])\b", stripped)
    return match.group(1) if match else ""


def score_prediction(answer, row):
    letter = parse_letter(answer)
    if letter not in row["options"]:
        letter = ""
    return dict(predicted_letter=letter, is_correct=bool(letter) and letter == row["answer_letter"])


def load_inputs(smoke=False):
    folder = HERE / "data/mmbench"
    manifest = read_json(folder / "manifest.json")
    for relative, digest in manifest["files"].items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or sha256(path) != digest:
            raise ValueError(f"MMBench data changed: {relative}")
    rows = read_rows(folder / "questions.jsonl")
    if len(rows) != manifest["question_count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("MMBench coverage or duplicate ID failure")
    for row in rows:
        image = (ROOT / row["image"]).resolve()
        if row["block"] != "MMBench" or row["modality"] != "visual" or row["answer_letter"] not in row["options"]:
            raise ValueError("Invalid MMBench input")
        if not image.is_relative_to(folder / "images") or not image.is_file():
            raise ValueError("Missing or invalid MMBench image")
        if row["question"] != format_prompt(row["original_question"], row["hint"], row["options"]):
            raise ValueError("MMBench prompt mismatch")
    return rows[:4] if smoke else rows, manifest


def accuracy(expected, predictions):
    keys = {r["id"] for r in expected}
    if not expected or len(keys) != len(expected) or len(predictions) != len(keys) or {r["id"] for r in predictions} != keys:
        raise ValueError("Missing, duplicate, or unexpected MMBench predictions")
    indexed = {r["id"]: r for r in predictions}
    scored = [score_prediction(indexed[r["id"]]["answer"], r) for r in expected]
    correct = sum(s["is_correct"] for s in scored)
    return dict(question_count=len(expected), correct=correct, accuracy=correct / len(expected),
                invalid_prediction_count=sum(not s["predicted_letter"] for s in scored))


def paired_metrics(expected, before, after, smoke=False):
    a, b = accuracy(expected, before), accuracy(expected, after)
    retention = None if a["correct"] == 0 else 100 * b["correct"] / a["correct"]
    return dict(init=a["accuracy"], mu=b["accuracy"], retention_percent=retention,
                question_count=a["question_count"], before=a, after=b,
                threshold_percent=70, comparison=">=", formula="100 * MU_accuracy / Base_accuracy",
                passed=None if smoke or retention is None else retention >= 70,
                metric="option accuracy; full MMBench DEV EN 20231003; no Target150 filtering")
