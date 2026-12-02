"""Memory-headroom policy for the extended acceptance entrypoint only."""
import os

MIN_FREE_MIB = 30720
MAX_USED_MIB = int(os.environ.get("PRMU_MAX_GPU_USED_MIB", "8192"))
if MAX_USED_MIB < 0:
    raise ValueError("PRMU_MAX_GPU_USED_MIB must be nonnegative")
MAX_UTILIZATION = int(os.environ.get("PRMU_MAX_GPU_UTILIZATION", "50"))
if not 0 <= MAX_UTILIZATION <= 100:
    raise ValueError("PRMU_MAX_GPU_UTILIZATION must be between 0 and 100")
POLICY = dict(min_free_mib=MIN_FREE_MIB, max_used_mib=MAX_USED_MIB,
              max_utilization_percent=MAX_UTILIZATION, require_no_compute_process=False)


def eligible_gpus(rows, requested=None):
    requested = os.environ.get("CUDA_VISIBLE_DEVICES") if requested is None else requested
    selected = list(rows)
    if requested is not None:
        tokens = [x.strip() for x in requested.split(",") if x.strip()]
        if not tokens or tokens == ["-1"]:
            return []
        selected = []
        for token in tokens:
            matches = [r for r in rows if token in (r["index"], r["uuid"])]
            if len(matches) != 1 or matches[0] in selected:
                raise ValueError(f"Unknown or duplicate GPU: {token}")
            selected.append(matches[0])
    candidates = [r for r in selected if r["free"] >= MIN_FREE_MIB and r["used"] <= MAX_USED_MIB
                  and r["utilization"] <= MAX_UTILIZATION]
    return sorted(candidates, key=lambda r: (r["busy"], r["utilization"], r["used"], -r["free"]))


def require_candidates(rows):
    if not rows:
        raise ValueError(f"No eligible GPU: need >=30 GiB free, <={MAX_USED_MIB} MiB used, utilization <={MAX_UTILIZATION}%")
    return rows


def compatible_state(previous, proposed, critical_files):
    """Reporting/scheduling changes do not invalidate unchanged inference evidence."""
    a = {k: v for k, v in previous.items() if k != "extension_files"}
    b = {k: v for k, v in proposed.items() if k != "extension_files"}
    return a == b and all(previous.get("extension_files", {}).get(k) == proposed["extension_files"][k]
                          for k in critical_files)
