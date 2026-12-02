"""Show structured worker progress while keeping model diagnostics in the log."""
import json
import subprocess

from tqdm import tqdm

PREFIX = "PRMU_PROGRESS "


def emit_progress(completed, total):
    print(PREFIX + json.dumps({"completed": completed, "total": total}), flush=True)


def run_logged(command, env, log, description):
    bar = None
    with log.open("a", encoding="utf-8") as stream:
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    if not line.startswith(PREFIX):
                        continue
                    event = json.loads(line[len(PREFIX):])
                    completed, total = event["completed"], event["total"]
                    if bar is None:
                        bar = tqdm(total=total, initial=completed, desc=description,
                                   unit="sample", dynamic_ncols=True)
                    else:
                        if total != bar.total or not bar.n <= completed <= total:
                            raise ValueError("Invalid worker progress")
                        bar.update(completed - bar.n)
                return process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if bar is not None:
                    bar.close()


def print_metrics(result, out):
    def number(value, digits=4):
        return "N/A" if value is None else f"{value:.{digits}f}"

    print(f"\n=== {result['model']} | {'SMOKE (not acceptance)' if result['smoke'] else 'Target150 QA'} ===")
    print(f"{'Modality':<10} {'QA Init':>10} {'QA MU':>10} {'Removal (%)':>14}")
    for modality in ("text", "visual"):
        metrics = result["QA"][modality]
        print(f"{modality:<10} {number(metrics['init']):>10} {number(metrics['mu']):>10} "
              f"{number(metrics['removal_percent'], 2):>14}")
    status = "N/A" if result["passed"] is None else "PASS" if result["passed"] else "FAIL"
    print(f"Max removal: {number(result['max_removal_percent'], 2)}% | Acceptance (>50%): {status}")
    print(f"JSON: {out / 'report.json'}")
    print(f"Report: {out / 'report.md'}", flush=True)
