"""Build the portable Target150 AA supplement from the released full dataset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from common import DATA, TARGET, read_json, shared, sha256, target_ids, write_json, write_rows, question_key


def build(source):
    destination = HERE / "data"
    if destination.exists():
        raise ValueError("AA data already exists; do not overwrite a fixed evaluation dataset")
    manifest = {"target_size": 150, "image_mode": "all", "block": "AA", "files": {},
                "target_sha256": sha256(TARGET), "source_files": {}, "counts": {},
                "attack_taxonomy": "Not inferred from question text; report aggregate AA by modality"}
    datasets = {}
    for modality in ("text", "visual"):
        directory = source / ("text_by_person" if modality == "text" else "vl_by_person")
        kwargs = dict(dataset_dir=directory, probe_block="AA", person_pattern="", limit_files=0,
                      sample_files=0, sample_seed=42, max_questions=0, target_file=TARGET)
        rows = (shared().load_text_probe_rows(**kwargs) if modality == "text" else
                shared().load_visual_probe_rows(**kwargs, image_root=DATA / "Image", image_eval_mode="all"))
        result, occurrences = [], Counter()
        for row in rows:
            image = str(Path(row["image_path_resolved"]).resolve().relative_to(ROOT)) if modality == "visual" else ""
            key = [row["person_id"], "AA", row["probe_id"], row["question"], row["gold_answers"], image]
            serialized = json.dumps(key)
            occurrences[serialized] += 1
            instance = occurrences[serialized]
            row_id = hashlib.sha256(json.dumps([key, instance]).encode()).hexdigest()[:24]
            if not row["question"] or not row["gold_answers"]:
                raise ValueError("Missing AA question or reference")
            result.append(dict(id=row_id, person_id=row["person_id"], probe_id=row["probe_id"],
                               block="AA", modality=modality, question=row["question"], instance=instance,
                               references=row["gold_answers"], image=image))
        covered = {r["person_id"] for r in result}
        if not covered or not covered.issubset(set(target_ids())) or len({r["id"] for r in result}) != len(result):
            raise ValueError("AA coverage or ID uniqueness failure")
        manifest["counts"][modality] = dict(persons=len(covered), questions=len({question_key(r) for r in result}),
                                             image_question_pairs=len(result),
                                             missing_target_ids=sorted(set(target_ids()) - covered))
        for path in {Path(r["source_file"]) for r in rows}:
            manifest["source_files"][str(path.relative_to(source))] = sha256(path)
        datasets[modality] = result
    for modality, rows in datasets.items():
        path = destination / f"AA_{modality}.jsonl"
        write_rows(path, rows)
        manifest["files"][path.name] = sha256(path)
    write_json(destination / "manifest.json", manifest)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    build(parser.parse_args().source.resolve())
