"""Regrade the first kpy submissions with PyTorch as the runtime: Aileron checks, PyTorch runs.

usage: python bench/regrade_kpy.py <trial>...

kpy ("checked PyTorch") was graded by translating the program to Aileron and running the translation. Here the
static check is kept as it was logged (a first submission stopped by the checker stays a failure) and a
submission that passed the check is run as the PyTorch program it is. The difference shows how much of the
kpy result depends on the translation running the program (Aileron's random numbers differ from PyTorch's).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt as A  # noqa: E402


def first_records(trial: str) -> dict:
    out = {}
    log = A.ROOT / "bench" / "runs" / trial / "log.jsonl"
    if not log.exists():
        return out
    for line in log.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("lang") == "kpy" and r.get("n") == 1:
            out[r["task"]] = r
    return out


def run_python(task: str, src: Path) -> tuple[str, str]:
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1")
    work = Path(tempfile.mkdtemp(prefix=f"kr_{task}_"))
    try:
        for f in (A.ROOT / "bench" / "data" / A.DATA_DIR.get(task, task)).iterdir():
            if f.suffix in (".csv", ".tsv"):
                shutil.copy(f, work / f.name)
        shutil.copy(src, work / "solution.py")
        cmd = [A.PY, "solution.py"]
        rc, out, err, _ = A.run(cmd, work, env)
        if rc == "timeout":
            return "timeout", ""
        if rc != 0:
            return "runtime_error", A.tail(err, 2)
        ok, why = A.grade(task, out, any(work.glob("model.*")))
        if task in A.MISSING_FILE and ok:
            (work / A.MISSING_FILE[task]).unlink()
            _, out2, err2, _ = A.run(cmd, work, env)
            ok, why2 = A.grade_missing(out2, err2, A.MISSING_FILE[task])
            why += "; " + why2
        return ("pass" if ok else "wrong_output"), why
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    for trial in sys.argv[1:]:
        for task, rec in sorted(first_records(trial).items()):
            if task not in A.DATA_TASKS or task in A.MULTI_FILE:
                continue
            src = A.ROOT / "bench" / "runs" / trial / "kpy" / task / "attempts" / "attempt_1.py"
            if not src.exists():
                continue
            kata = rec.get("outcome")
            if kata == "static_error":
                torch_run, why = "static_error", ""
            else:
                torch_run, why = run_python(task, src)
            flag = "" if (kata == "pass") == (torch_run == "pass") else "  <-- differs"
            print(f"{trial} {task:8} kata-run={kata:13} pytorch-run={torch_run:13}{flag}  {why[:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
