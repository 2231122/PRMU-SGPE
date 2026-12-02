#!/usr/bin/env python3
"""Verify or import the exact external assets, without copying code or logs."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def asset_path(root, relative):
    key = PurePosixPath(relative)
    allowed = (relative.startswith("data/PRMU/") or
               relative.startswith("acceptance/data/") or
               relative in ("models/qwen25vl7b/artifacts/sgpe.pt",
                            "models/llava15_7b/artifacts/sgpe.pt"))
    if key.is_absolute() or ".." in key.parts or not allowed:
        raise ValueError(f"Invalid asset path: {relative}")
    path = root / key
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Asset path escapes its root: {relative}")
    return path


def matches(path, record):
    return (path.is_file() and path.stat().st_size == record["bytes"] and
            digest(path) == record["sha256"])


def prepare(root, records, source=None):
    problems, pending = [], []
    # Validate the entire input and existing destination before writing anything.
    for relative, record in records.items():
        destination = asset_path(root, relative)
        if destination.exists():
            if not matches(destination, record):
                problems.append(f"Different existing file (not overwritten): {relative}")
            continue
        if source is None:
            problems.append(f"Missing: {relative}")
            continue
        origin = asset_path(source, relative)
        if not matches(origin, record):
            problems.append(f"Missing or checksum mismatch in source: {relative}")
        else:
            pending.append((origin, destination, record))
    if problems:
        raise ValueError("\n".join(problems[:10]) +
                         f"\n{len(problems)} invalid/missing assets; no files copied.")
    for index, (origin, destination, record) in enumerate(pending, 1):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copyfile(origin, temporary)
            if not matches(temporary, record):
                raise ValueError(f"Source changed during copy: {origin.name}")
            # Exclusive creation also prevents overwriting a concurrently added file.
            try:
                destination.hardlink_to(temporary)
            except FileExistsError:
                if not matches(destination, record):
                    raise ValueError(f"Destination changed during copy: {destination}")
        finally:
            temporary.unlink(missing_ok=True)
        if index % 100 == 0 or index == len(pending):
            print(f"Copied {index}/{len(pending)} assets", flush=True)
    print(f"Verified {len(records)} assets; copied {len(pending)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="Original R1 or matching asset bundle root")
    group.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    records = json.loads((ROOT / "ASSETS.json").read_text(encoding="utf-8"))["files"]
    try:
        prepare(ROOT, records, args.source.resolve() if args.source else None)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\nSee README.md: data and SGPE artifacts are distributed separately.\n")


if __name__ == "__main__":
    main()
