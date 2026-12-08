"""Dev-set check for `aileron from-python`: translate every Python solution in bench/, check, run and grade it.

usage: python bench/frompy_eval.py [--run] [--task T] [--only-agents]
Counts how far each file gets: translate error (X0001, with the reason) / check error (Aileron codes) / ran and
graded. Python solutions written by agents are the realistic input; references are written by hand.
"""
from __future__ import annotations

import collections
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from attempt import DATA_DIR, DATA_TASKS, grade  # noqa: E402
from aileron.compiler import analyze  # noqa: E402
from aileron.frompy import Unsupported, translate_files  # noqa: E402

PY = sys.executable


def files(task_filter=None, only_agents=False):
    out = []
    if not only_agents:
        for f in sorted((ROOT / "bench" / "reference" / "py").glob("*.py")):
            out.append((f.stem, f))
    for f in sorted((ROOT / "bench" / "runs").glob("t*/py/*/solution.py")):
        if "-" in f.parts[-4]:
            continue      # injected-bug runs
        out.append((f.parent.name, f))
    return [(t, f) for t, f in out if task_filter is None or t == task_filter]


def main():
    run = "--run" in sys.argv
    tf = sys.argv[sys.argv.index("--task") + 1] if "--task" in sys.argv else None
    res = collections.Counter()
    reasons = collections.Counter()
    for task, f in files(tf, "--only-agents" in sys.argv):
        work = Path(tempfile.mkdtemp(prefix="fp_"))
        if task in DATA_TASKS:
            for d in (ROOT / "bench" / "data" / DATA_DIR.get(task, task)).iterdir():
                if d.suffix in (".csv", ".tsv"):
                    shutil.copy(d, work / d.name)
        py = work / "solution.py"
        shutil.copy(f, py)
        rel = f.relative_to(ROOT)
        try:
            text, lmap, notes, _, extra = translate_files(py.read_text(encoding="utf-8"), str(py))
        except Unsupported as u:
            res["translate"] += 1
            reasons[u.msg[:70]] += 1
            print(f"{rel}:{u.line} X0001 {u.msg[:90]}")
            continue
        k = work / "solution.ail"
        k.write_text(text, encoding="utf-8")
        for name, body in extra.items():
            (work / name).write_text(body, encoding="utf-8")
            res["extern"] += 1
        r = analyze(text, str(k))
        errs = [d for d in r.diags if d.severity == "error"]
        if errs:
            res["check"] += 1
            d = errs[0]
            reasons[f"{d.code} {d.msg[:60]}"] += 1
            print(f"{rel}:{lmap[d.line - 1] if d.line <= len(lmap) else d.line} {d.code} {d.msg[:90]}")
            continue
        from aileron.pycheck import mode_checks
        warns = [d.code for d in r.diags] + [d.code for d in mode_checks(py.read_text(encoding="utf-8"))]
        if not run:
            res["checked"] += 1
            print(f"{rel}: ok {' '.join(warns)}")
            continue
        p = subprocess.run([PY, "-m", "aileron", "run", str(k)], cwd=work, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=600,
                           env={**__import__("os").environ, "PYTHONPATH": str(ROOT), "AILERON_BACKEND": "torch"})
        if p.returncode != 0:
            res["runtime"] += 1
            last = (p.stderr.strip().splitlines() or ["?"])[-1]
            reasons["runtime: " + last[:60]] += 1
            print(f"{rel}: runtime {last[:100]}")
            continue
        ok, why = grade(task, p.stdout, any(work.glob("model.*")))
        res["pass" if ok else "wrong"] += 1
        print(f"{rel}: {'PASS' if ok else 'WRONG'} {why[:80]} {' '.join(warns)}")
    print()
    print(dict(res))
    for k, v in reasons.most_common(25):
        print(f"{v:3d}  {k}")


if __name__ == "__main__":
    main()
