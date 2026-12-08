"""Time the speed benchmark: Python (with/without torch.no_grad) vs Aileron (before/after auto no_grad).
Runs are interleaved; reports min and median wall time and peak working set. Writes bench/runs/speed_train_eval.json."""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CASES = {
    "py_no_grad": ("train_eval.py", {"SPEED_NO_GRAD": "1"}),
    "py_grad": ("train_eval.py", {"SPEED_NO_GRAD": "0"}),
    "kata_old": ("_gen_old.py", {}),
    "kata_new": ("_gen_new.py", {}),
}


def once(script, env):
    e = dict(os.environ, PYTHONPATH=str(ROOT), **env)
    t = time.perf_counter()
    r = subprocess.run([sys.executable, str(HERE / "peak.py"), str(HERE / script)], env=e, capture_output=True, text=True)
    dt = time.perf_counter() - t
    assert r.returncode == 0, r.stderr
    peak = int(r.stdout.split("PEAK_MB")[1])
    return dt, peak, r.stdout.splitlines()[-2]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    res = {k: {"wall": [], "peak_mb": []} for k in CASES}
    for i in range(n):
        for k, (script, env) in CASES.items():
            dt, peak, last = once(script, env)
            res[k]["wall"].append(round(dt, 2))
            res[k]["peak_mb"].append(peak)
            res[k]["last"] = last
            print(f"run {i} {k:11s} {dt:6.2f}s peak {peak} MB  {last}", flush=True)
    for k, v in res.items():
        v["min"], v["median"] = min(v["wall"]), statistics.median(v["wall"])
        print(f"{k:11s} min {v['min']:.2f}s median {v['median']:.2f}s peak {max(v['peak_mb'])} MB")
    (ROOT / "bench/runs/speed_train_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
