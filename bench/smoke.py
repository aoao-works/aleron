"""Smoke test for experiment 8: run the program end to end with learning stopped after 5 optimizer steps,
show its output, and do not grade it. Every smoke run is logged to bench/runs/<trial>/smoke.jsonl.

usage: python bench/smoke.py <trial> py <task> [--drop FILE]
  --drop FILE   run with that input file removed (not offered when bench/runs/<trial>/no_drop exists)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt  # noqa: E402

ROOT = attempt.ROOT


def main() -> int:
    args = sys.argv[1:]
    drop = None
    if "--drop" in args and args and (ROOT / "bench" / "runs" / args[0] / "no_drop").exists():
        sys.exit("--drop is not available in this trial")
    if "--drop" in args:
        i = args.index("--drop")
        drop = args[i + 1] if i + 1 < len(args) else None
        args = args[:i] + args[i + 2:]
    if len(args) != 3 or args[1] != "py" or args[2] not in attempt.TASKS:
        print(__doc__)
        return 2
    trial, lang, task = args
    d = ROOT / "bench" / "runs" / trial / lang / task
    src = d / "solution.py"
    work = Path(tempfile.mkdtemp(prefix=f"smoke_{task}_"))
    if task in attempt.DATA_TASKS:
        for f in (ROOT / "bench" / "data" / attempt.DATA_DIR.get(task, task)).glob("*.csv"):
            if f.name != drop:
                shutil.copy(f, work / f.name)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONIOENCODING="utf-8",
               PYTHONPATH=str(ROOT), SMOKE_STEPS="5")
    try:
        rc, out, err, secs = attempt.run([attempt.PY, str(ROOT / "bench" / "smoke_run.py"), str(src)], work, env)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rec = {"ts": time.time(), "trial": trial, "task": task, "drop": drop, "rc": rc, "seconds": round(secs, 2),
           "nan": "nan" in out.lower(), "warning": "Warning" in err, "traceback": "Traceback" in err}
    with open(ROOT / "bench" / "runs" / trial / "smoke.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"smoke run (learning stopped after 5 steps, not graded): exit code {rc}")
    print("--- stdout (tail)\n" + attempt.tail(out))
    if err.strip():
        print("--- stderr (tail)\n" + attempt.tail(err))
    return 0


if __name__ == "__main__":
    sys.exit(main())
