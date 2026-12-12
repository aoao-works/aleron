"""`multiprocessing` under the fence: what Python prints with processes, aleron prints without any."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = '''
import multiprocessing as mp, time, os
from multiprocessing import Pool, Value, Array, Lock, Manager, Pipe
from concurrent.futures import ProcessPoolExecutor, as_completed
G = 0
def init(x):
    global G
    G = x
def h(x): return x * x + G
def f(x): return x * x
def g(a, b): return a + b
def mut(xs):
    xs.append(1)
    return len(xs)
def add(v, l, n):
    for _ in range(n):
        with l: v.value += 1
def fill(a, k): a[k] = k * 2
def md(d, k): d[k] = k
def talk(c):
    c.send([1, 2]); c.close()
class W(mp.Process):
    def __init__(self, q):
        super().__init__()
        self.q = q
    def run(self):
        self.q.put((self.name, 5))
def bad(): raise ValueError("no")
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    with Pool(3, initializer=init, initargs=(100,)) as p:
        print(p.map(h, range(4)), p.starmap(g, [(1, 2), (3, 4)]), p.apply(g, (1, 2)), list(p.imap(f, [1, 2])), sorted(p.imap_unordered(f, [1, 2])))
        r = p.apply_async(f, (5,)); print(r.get(timeout=5))
    x = [[1], [2]]
    with ProcessPoolExecutor(2) as ex:
        print(list(ex.map(mut, x)), x)
        fs = {ex.submit(f, k): k for k in range(3)}
        print(sorted((fs[q], q.result()) for q in as_completed(fs)))
        try: ex.submit(bad).result()
        except ValueError as e: print(e)
    v, l = Value("i", 0), Lock()
    ps = [mp.Process(target=add, args=(v, l, 100)) for _ in range(4)]
    [p.start() for p in ps]; [p.join() for p in ps]
    print(v.value, [p.exitcode for p in ps], ps[0].is_alive())
    a = Array("i", 3)
    ps = [mp.Process(target=fill, args=(a, k)) for k in range(3)]
    for p in ps: p.start()
    for p in ps: p.join()
    print(a[:], list(a))
    with Manager() as m:
        d = m.dict(); ps = [mp.Process(target=md, args=(d, k)) for k in range(3)]
        [p.start() for p in ps]; [p.join() for p in ps]; print(sorted(d.items()))
    q = mp.Queue(); w = W(q); w.start(); print(q.get()[1]); w.join()
    c1, c2 = Pipe(); p = mp.Process(target=talk, args=(c2,)); p.start(); print(c1.recv()); p.join()
    ctx = mp.get_context("spawn"); p = ctx.Process(target=print, args=("hi",)); p.start(); p.join()
    p = mp.Process(target=bad); p.start(); p.join(); print(p.exitcode, mp.current_process().name, mp.cpu_count() > 0)
'''
LOADER = '''
import torch
from torch.utils.data import DataLoader, Dataset
class D(Dataset):
    def __len__(self): return 6
    def __getitem__(self, k): return torch.tensor([k * 1.0]), k
if __name__ == "__main__":
    for kw in ({"num_workers": 2}, {"num_workers": 2, "persistent_workers": True, "prefetch_factor": 4, "pin_memory": False}):
        for x, y in DataLoader(D(), batch_size=4, **kw): print(x.squeeze(1).tolist(), y.tolist())
'''


def run(tmp_path, src, *how):
    (tmp_path / "p.py").write_text(src, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "ALERON_CACHE": str(tmp_path.parent / "cache")}
    return subprocess.run([sys.executable, *how, "p.py"], cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", timeout=180)


def test_processes(tmp_path):
    a, p = run(tmp_path, PROGRAM, "-m", "aleron", "run"), run(tmp_path, PROGRAM)
    assert a.returncode == 0 and len(a.stdout) > 150, a.stdout + a.stderr
    assert sorted(a.stdout.splitlines()) == sorted(p.stdout.splitlines())       # (another process writes when it likes)


def test_loader(tmp_path):
    pytest.importorskip("torch")
    a = run(tmp_path, LOADER, "-m", "aleron", "run")
    assert a.returncode == 0 and a.stdout == 2 * "[0.0, 1.0, 2.0, 3.0] [0, 1, 2, 3]\n[4.0, 5.0] [4, 5]\n", a.stdout + a.stderr


WAYS = {
    "mp.util.spawnv_passfds(sys.executable.encode(), [b'python', b'-c', b'print(7)'], [1])": "util",
    "mp.popen_spawn_win32.Popen(Job())": "win",
    "mp.popen_fork.Popen(Job())": "fork",
    "mp.context.SpawnProcess(target=print, args=(1,)).start()": "spawn",
    "mp.process.BaseProcess(target=print)": "base",
    "mp.managers.BaseManager(address=('0.0.0.0', 0)).start()": "manager",
    "mp.managers.BaseManager(address=('0.0.0.0', 0)).get_server()": "server",
    "mp.connection.Listener(('0.0.0.0', 0))": "listen",
    "mp.connection.Client(('example.invalid', 80))": "client",
    "mp.reduction.ForkingPickler.loads(b'cos\\nsystem\\n.')": "pickle",
    "mp.resource_tracker.ensure_running()": "tracker",
}


@pytest.mark.parametrize("call", WAYS, ids=list(WAYS.values()))
def test_no_shell(tmp_path, call):
    """The processes are not a way out."""
    import ast
    src = "import multiprocessing as mp, multiprocessing.connection, multiprocessing.managers, multiprocessing.util\n" \
          "import sys, time\nclass Job:\n    _parent_pid = 1\n    name = 'x'\n" \
          f"try: print('DONE', {call})\nexcept Exception as e: print(type(e).__name__, e)\n"
    ast.parse(src)
    a = run(tmp_path, src, "-m", "aleron", "run")
    assert "DONE" not in a.stdout or call.startswith("mp.process"), a.stdout + a.stderr
