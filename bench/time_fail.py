"""Experiment 7: time how long each buggy program takes to reveal its bug, run alone with nothing else running.

usage: python bench/time_fail.py          writes bench/runs/fix_fail_times.json
For each bug and language: seconds until the program fails (or finishes with a wrong result), the bug-free
reference's run time, and the bare start-up time (import torch / aileron), so the fraction of the training that ran
before the error appeared = (fail - startup) / (reference - startup).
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
import make_fix  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", AILERON_BACKEND="torch", PYTHONPATH=str(ROOT))


def timed(cmd, cwd) -> tuple[float, int]:
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True)
    return round(time.time() - t, 2), p.returncode


def workdir(task: str) -> Path:
    d = Path(tempfile.mkdtemp())
    if task in attempt.DATA_TASKS:
        for c in (ROOT / "bench" / "data" / attempt.DATA_DIR.get(task, task)).glob("*.csv"):
            shutil.copy(c, d / c.name)
    return d


def main() -> None:
    py = sys.executable
    out = {"startup": {"py": timed([py, "-c", "import torch, numpy"], ROOT)[0],
                       "kata": timed([py, "-c", "import torch, aileron.backend_torch"], ROOT)[0]}}
    for bug in make_fix.BUGS:
        task = make_fix.ALL[bug][1]
        row = {"task": task}
        for lang in ("py", "kata"):
            src = ROOT / "bench" / "runs" / f"t11-{bug}" / f"original.{lang}"
            ref = attempt.reference(lang, task)
            d = workdir(task)
            if lang == "kata":
                chk, rc = timed([py, "-m", "aileron", "check", str(src)], d)
                if rc != 0:
                    row[lang] = {"stage": "static", "fail": chk}
                    row[lang + "_ref"] = timed([py, "-m", "aileron", "run", str(ref)], d)[0]
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                run = [py, "-m", "aileron", "run"]
            else:
                run = [py]
            t, rc = timed(run + [str(src)], d)
            row[lang] = {"stage": "runtime_error" if rc else "ran_to_end", "fail": t}
            row[lang + "_ref"] = timed(run + [str(ref)], d)[0]
            shutil.rmtree(d, ignore_errors=True)
        out[bug] = row
        print(bug, row, flush=True)
    p = ROOT / "bench" / "runs" / "fix_fail_times.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out["startup"])


if __name__ == "__main__":
    main()
