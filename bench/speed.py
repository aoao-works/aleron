"""Run-time comparison of the bug-free reference programs (Python vs Aileron), run one at a time.

usage: python bench/speed.py [repeats] [task ...]     writes bench/runs/speed.json
Reports the best of `repeats` runs (wall clock, including start-up) and the start-up time alone.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt  # noqa: E402

ROOT = attempt.ROOT
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", AILERON_BACKEND="torch", PYTHONPATH=str(ROOT))
DEFAULT = ["cnn", "digits", "seqcls", "full", "fusion", "vit", "semi"]


def best(cmd, cwd, n) -> float:
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        p = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True)
        ts.append(time.perf_counter() - t)
        if p.returncode != 0:
            raise SystemExit(f"{cmd} failed: {p.stderr.decode()[-500:]}")
    return round(min(ts), 2)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tasks = sys.argv[2:] or DEFAULT
    py = sys.executable
    out = {"startup_py": best([py, "-c", "import torch, numpy"], ROOT, n),
           "startup_kata": best([py, "-c", "import torch, aileron.runtime, aileron.cli"], ROOT, n)}
    for task in tasks:
        d = Path(tempfile.mkdtemp())
        if task in attempt.DATA_TASKS:
            for c in (ROOT / "bench" / "data" / attempt.DATA_DIR.get(task, task)).glob("*.csv"):
                shutil.copy(c, d / c.name)
        ref = ROOT / "bench" / "reference"
        out[task] = {"py": best([py, str(ref / "py" / f"{task}.py")], d, n),
                     "kata": best([py, "-m", "aileron", "run", str(attempt.reference("kata", task))], d, n)}
        shutil.rmtree(d, ignore_errors=True)
        print(task, out[task], flush=True)
    (ROOT / "bench" / "runs" / "speed.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k.startswith("startup")})


if __name__ == "__main__":
    main()
