"""Conservative GPU discovery and balanced, non-overlapping assignments."""
import csv
import io
import os
import subprocess


def query_gpus():
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    active = subprocess.run([
        "nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True)
    busy = {line.strip() for line in active.stdout.splitlines() if line.strip()}
    return [dict(index=index.strip(), uuid=uuid.strip(), free=int(free),
                 used=int(used), utilization=int(utilization), busy=uuid.strip() in busy)
            for index, uuid, free, used, utilization in csv.reader(io.StringIO(result.stdout))]


def eligible_gpus(rows, requested=None):
    if requested is None:
        requested = os.environ.get("CUDA_VISIBLE_DEVICES")
    if requested is not None:
        tokens = [token.strip() for token in requested.split(",") if token.strip()]
        if not tokens or tokens == ["-1"]:
            return []
        selected = []
        for token in tokens:
            matches = [row for row in rows if token in (row["index"], row["uuid"])]
            if len(matches) != 1:
                raise ValueError(f"Unknown GPU index/UUID: {token}")
            if matches[0] in selected:
                raise ValueError(f"Duplicate GPU: {token}")
            selected.append(matches[0])
    else:
        selected = rows
    return [row for row in selected if row["free"] >= 30000 and row["used"] <= 2048
            and row["utilization"] <= 5 and not row["busy"]]


def allocate_gpus(rows):
    rows = rows[:8]
    if not rows:
        raise ValueError("No idle GPU with >=30000 MiB free; stop without launching inference")
    if len(rows) == 1:
        return [rows, rows], True
    split = len(rows) // 2
    return [rows[:split], rows[split:]], False
