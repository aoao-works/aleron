"""Run the general programs in Python and Aleron: same output? how long? how many tokens?

    python bench/general/run.py [--repeat N] [name ...]
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
NAMES = "collatz sieve wordfreq matmul nqueens life bfs bank sales calc lcs config nbody".split()


def run(cmd, repeat):
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8"}
    best = 1e9
    for _ in range(repeat):
        t = time.perf_counter()
        r = subprocess.run(cmd, cwd=HERE / "data", env=env, capture_output=True, text=True, encoding="utf-8")
        best = min(best, time.perf_counter() - t)
        if r.returncode:
            return f"exit code {r.returncode}\n{r.stdout}{r.stderr}", best
    return r.stdout, best


def main():
    args = sys.argv[1:]
    repeat = 1
    if "--repeat" in args:
        k = args.index("--repeat")
        repeat = int(args[k + 1])
        del args[k:k + 2]
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        count = lambda p: len(enc.encode(p.read_text(encoding="utf-8")))
    except ImportError:
        count = lambda p: 0
    tp = ta = kp = ka = 0
    bad = 0
    print(f"{'program':10} {'same':5} {'py s':>7} {'ale s':>7} {'ratio':>6}  {'py tok':>6} {'ale tok':>7}")
    for n in args or NAMES:
        py, ale = HERE / "py" / f"{n}.py", HERE / "aleron" / f"{n}.ale"
        a, t1 = run([sys.executable, str(py)], repeat)
        b, t2 = run([sys.executable, "-m", "aleron", "run", str(ale)], repeat)
        x, y = count(py), count(ale)
        print(f"{n:10} {'ok' if a == b else 'DIFF':5} {t1:7.3f} {t2:7.3f} {t2 / t1:6.2f}  {x:6} {y:7}")
        if a != b:
            bad += 1
            print("   py :", a[-200:].strip().replace("\n", "\n        "))
            print("   ale:", b[-300:].strip().replace("\n", "\n        "))
        tp, ta, kp, ka = tp + t1, ta + t2, kp + x, ka + y
    print(f"{'total':10} {bad or 'ok':5} {tp:7.3f} {ta:7.3f} {ta / tp:6.2f}  {kp:6} {ka:7}  ({(ka / kp - 1) * 100 if kp else 0:+.1f}%)")


main()
