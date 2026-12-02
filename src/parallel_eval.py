"""Fixed shards, bounded GPU workers and strict ordered prediction merging."""
import json
import os
import selectors
import subprocess
import time

from tqdm import tqdm

from common import read_rows, write_rows
from terminal import PREFIX


def split_rows(rows):
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty, uniquely identified inputs")
    count = min(4, len(rows))
    return [rows[index::count] for index in range(count)]


def merge_rows(expected, paths):
    predictions = {}
    for path in paths:
        for row in read_rows(path):
            if row["id"] in predictions:
                raise ValueError(f"Duplicate prediction: {row['id']}")
            predictions[row["id"]] = row
    if set(predictions) != {row["id"] for row in expected}:
        raise ValueError("Missing or unexpected shard predictions")
    return [predictions[row["id"]] for row in expected]


def save_shard(path, rows):
    if path.exists() and read_rows(path) != rows:
        raise ValueError(f"Shard inputs changed: {path}")
    write_rows(path, rows)


def run_workers(jobs, devices, description, position=0, stop=None):
    """Schedule shards onto GPU UUIDs; stop and reap all children on any failure."""
    if not devices:
        raise ValueError("No worker devices")
    pending = iter(jobs)
    active = {}
    free = list(devices)
    exhausted = False
    with selectors.DefaultSelector() as selector, tqdm(
            total=sum(job["total"] for job in jobs), desc=description,
            position=position, unit="sample", dynamic_ncols=True) as bar:
        try:
            while active or not exhausted:
                if stop is not None and stop.is_set():
                    raise RuntimeError("Cancelled because another model failed or the operator stopped")
                while free and not exhausted:
                    job = next(pending, None)
                    if job is None:
                        exhausted = True
                        break
                    device = free.pop(0)
                    job["log"].parent.mkdir(parents=True, exist_ok=True)
                    log = job["log"].open("ab")
                    env = {**job["env"], "CUDA_VISIBLE_DEVICES": device}
                    try:
                        process = subprocess.Popen(job["command"], env=env,
                                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    except BaseException:
                        log.close()
                        raise
                    state = dict(job=job, process=process, log=log, device=device,
                                 buffer=b"", completed=0)
                    active[process.stdout] = state
                    selector.register(process.stdout, selectors.EVENT_READ)
                for key, _ in selector.select(timeout=.5):
                    pipe = key.fileobj
                    state = active[pipe]
                    data = os.read(pipe.fileno(), 65536)
                    if data:
                        state["log"].write(data)
                        state["log"].flush()
                        state["buffer"] += data
                        while b"\n" in state["buffer"]:
                            line, state["buffer"] = state["buffer"].split(b"\n", 1)
                            if not line.startswith(PREFIX.encode()):
                                continue
                            event = json.loads(line[len(PREFIX):])
                            completed = event["completed"]
                            if (event["total"] != state["job"]["total"] or
                                    not state["completed"] <= completed <= event["total"]):
                                raise ValueError("Invalid shard progress")
                            bar.update(completed - state["completed"])
                            state["completed"] = completed
                    else:
                        # A worker closes stdout only at exit in the inference entrypoint.
                        code = state["process"].wait(timeout=10)
                        if code or state["completed"] != state["job"]["total"]:
                            tail = state["job"]["log"].read_text(errors="replace").splitlines()[-12:]
                            raise RuntimeError(f"Shard failed: {state['job']['log']}\n" + "\n".join(tail))
                        selector.unregister(pipe)
                        pipe.close()
                        state["log"].close()
                        free.append(state["device"])
                        del active[pipe]
        finally:
            for state in active.values():
                if state["process"].poll() is None:
                    state["process"].terminate()
            deadline = time.monotonic() + 10
            for state in active.values():
                process = state["process"]
                try:
                    process.wait(timeout=max(.01, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                process.stdout.close()
                state["log"].close()
