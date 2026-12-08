"""Experiment 7 (fixing bugs): put a buggy program in place for each (trial, lang, bug) and time the
bug-free reference runs (to express a failed run as a fraction of a full run).

usage: python bench/make_fix.py [--exp9] <trial-prefix> [<trial-prefix> ...]   e.g.  python bench/make_fix.py t11 t12
  --exp9  the experiment 9 bugs (ones a smoke run does not reveal); trials get a no_drop marker
Creates bench/runs/<prefix>-<bug>/<lang>/<task>/solution.<lang>.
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
import inject  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BUGS = ["flatten-size", "edit-fc", "float-token-ids",            # Python: crashes at the first batch
        "late-type-error", "eval-train-labels",                  # Python: crashes after training
        "target-broadcast", "extra-batch",                       # Python: runs to the end with a wrong result
        "missing-file-unhandled"]                                # Python: fails only when a file is missing
EXP9 = ["handloss-broadcast",                                   # silent: no warning, no nan
        "missing-file-unhandled",                               # only when a file is missing (no --drop tool)
        "shuffle-x-only"]                                       # control: no checker sees it
ALL = {m[0]: m for m in inject.MUTATIONS + inject.DATA_MUTATIONS}


def ref_times() -> dict:
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", AILERON_BACKEND="torch", PYTHONPATH=str(ROOT))
    out = {}
    for task in sorted({ALL[b][1] for b in BUGS}):
        for lang in ("py", "kata"):
            d = Path(tempfile.mkdtemp())
            if task in attempt.DATA_TASKS:
                for c in (ROOT / "bench" / "data" / attempt.DATA_DIR.get(task, task)).glob("*.csv"):
                    shutil.copy(c, d / c.name)
            src = attempt.reference(lang, task)
            cmd = [sys.executable, "-m", "aileron", "run", str(src)] if lang == "kata" else [sys.executable, str(src)]
            t = time.time()
            subprocess.run(cmd, cwd=d, env=env, capture_output=True)
            out[f"{lang}/{task}"] = round(time.time() - t, 2)
            shutil.rmtree(d, ignore_errors=True)
    return out


def main() -> None:
    args = sys.argv[1:]
    exp9 = "--exp9" in args
    for prefix in [a for a in args if a != "--exp9"]:
        for bug in (EXP9 if exp9 else BUGS):
            _, task, _, py_edits, kata_edits = ALL[bug]
            for lang, edits in (("py", py_edits), ("kata", kata_edits)):
                src = inject.mutate(attempt.reference(lang, task).read_text(encoding="utf-8"), edits)
                d = ROOT / "bench" / "runs" / f"{prefix}-{bug}" / lang / task
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True)
                (d / f"solution.{lang}").write_text(src, encoding="utf-8")
                (d.parent.parent / f"original.{lang}").write_text(src, encoding="utf-8")
                if exp9:
                    (d.parent.parent / "no_drop").write_text("", encoding="utf-8")
    if exp9:
        return
    p = ROOT / "bench" / "runs" / "fix_ref_times.json"
    p.write_text(json.dumps(ref_times(), indent=1), encoding="utf-8")
    print(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
