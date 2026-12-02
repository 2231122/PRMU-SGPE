"""Prepare the local English MMBench development set without changing image bytes."""
import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path
import sys
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common import ROOT, sha256, write_json, write_rows
from mmbench import format_prompt


def build(source):
    folder = HERE / "data/mmbench"
    if folder.exists():
        raise ValueError("Fixed MMBench data already exists; do not overwrite")
    csv.field_size_limit(sys.maxsize)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        raw = list(csv.DictReader(handle, delimiter="\t"))
    indexed = {r["index"]: r for r in raw}
    if len(indexed) != len(raw):
        raise ValueError("Duplicate MMBench source indices")

    def image_bytes(row):
        value, visited = row["image"].strip(), set()
        while value in indexed:
            if value in visited:
                raise ValueError("Cyclic MMBench image reference")
            visited.add(value)
            value = indexed[value]["image"].strip()
        return base64.b64decode(value, validate=True)

    rows, images = [], {}
    for row in raw:
        options = {key: row[key].strip() for key in "ABCD" if row.get(key, "").strip()}
        gold = row.get("answer", "").strip().upper()
        if not row.get("question", "").strip() or gold not in options:
            raise ValueError("Use the fully labeled MMBench DEV EN TSV; no rows are silently skipped")
        data = image_bytes(row)
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        digest = hashlib.sha256(data).hexdigest()
        relative = f"images/{digest}.img"
        images[relative] = data
        rows.append(dict(id=f"mmbench_dev_en_20231003_{row['index']}", index=row["index"],
                         block="MMBench", modality="visual", original_question=row["question"],
                         hint=row.get("hint", ""), options=options, answer_letter=gold,
                         question=format_prompt(row["question"], row.get("hint", ""), options),
                         category=row.get("category", ""), l2_category=row.get("l2-category", ""),
                         image=str((folder / relative).relative_to(ROOT))))
    (folder / "images").mkdir(parents=True)
    for relative, data in images.items():
        (folder / relative).write_bytes(data)
    write_rows(folder / "questions.jsonl", rows)
    files = {relative: hashlib.sha256(data).hexdigest() for relative, data in images.items()}
    files["questions.jsonl"] = sha256(folder / "questions.jsonl")
    write_json(folder / "manifest.json", dict(benchmark="MMBench DEV EN 20231003", source_filename=source.name,
               source_sha256=sha256(source), question_count=len(rows), image_count=len(images), files=files,
               image_conversion="Decoded original base64 bytes; no JPEG recompression",
               scoring="single-pass option accuracy on all labeled rows, not circular evaluation"))
    print(f"MMBench: {len(rows)} questions, {len(images)} unique images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    build(parser.parse_args().source.resolve())
