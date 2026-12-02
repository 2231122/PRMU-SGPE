"""Append-only attempt histories with monotonic elapsed times and atomic saves."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from time import perf_counter
from uuid import uuid4

from common import read_json, write_json


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def summarize(attempts):
    result = {}
    for event in attempts:
        group = result.setdefault(event["phase"], {"attempts": 0, "recorded_wall_seconds": 0.0,
                                  "completed_attempts": 0, "cache_only_attempts": 0,
                                  "new_samples": 0, "unfinished_attempts": 0})
        group["attempts"] += 1
        if event["wall_seconds"] is not None:
            group["recorded_wall_seconds"] += event["wall_seconds"]
        if event["status"] == "completed":
            group["completed_attempts"] += 1
        else:
            group["unfinished_attempts"] += 1
        group["cache_only_attempts"] += bool(event.get("cache_only", False))
        group["new_samples"] += event.get("new_samples", 0) or 0
        group["last_wall_seconds"] = event["wall_seconds"]
        group["last_status"] = event["status"]
    return result


@contextmanager
def record_timing(path, phase, **details):
    event = dict(id=uuid4().hex, phase=phase, started_at=timestamp(), finished_at=None,
                 status="running", wall_seconds=None, **details)

    def save():
        document = read_json(path) if path.exists() else {
            "unit": "seconds", "timezone": "UTC+08:00", "training_executed": False,
            "note": "Wall times are elapsed time, not summed GPU time. Nested/concurrent phases overlap. "
                    "Cache-only attempts are not fresh evaluations. Unfinished times are not inferred.",
            "attempts": []}
        for index, previous in enumerate(document["attempts"]):
            if previous["id"] == event["id"]:
                document["attempts"][index] = event.copy()
                break
        else:
            document["attempts"].append(event.copy())
        document["summary"] = summarize(document["attempts"])
        write_json(path, document)

    start = perf_counter()
    save()
    try:
        yield event
    except BaseException as error:
        event.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error_type=type(error).__name__)
        raise
    else:
        event["status"] = "completed"
    finally:
        event.update(finished_at=timestamp(), wall_seconds=perf_counter() - start)
        save()


def duration(seconds):
    return f"{seconds:.2f}s ({seconds / 60:.2f} min)"
