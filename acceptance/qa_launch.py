"""Use the frozen QA launcher with the acceptance GPU admission policy."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from resources import POLICY, eligible_gpus, require_candidates

sys.path[:0] = [str(ROOT), str(ROOT / "src")]
spec = importlib.util.spec_from_file_location("qa_acceptance_launcher", ROOT / "launch.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.eligible_gpus = lambda rows, requested=None: require_candidates(eligible_gpus(rows, requested))

if __name__ == "__main__":
    print(f"Acceptance GPU policy: {POLICY}", flush=True)
    launcher.main()
