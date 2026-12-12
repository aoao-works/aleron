"""Mistakes that AI makes in Python: each of these programs is refused before it runs, and none of those at the end."""
import pytest

from aleron import plain

WRONG = r'''
import asyncio
async def f(): return 1
async def main():
    x = f()
    print(x + 1)
asyncio.run(main())
###
import asyncio
async def f(): return 1
def main():
    x = await f()
main()
###
import asyncio
async def f(): return [1]
async def main():
    for x in f(): print(x)
asyncio.run(main())
###
from pathlib import Path
p = Path("a") + "b.txt"
###
from pathlib import Path
Path("x.txt").write("hello")
###
from pathlib import Path
with Path("x.txt").open("w") as f: f.writeline("a")
###
import json
json.dump({"a": 1})
###
import json
s = json.loads({"a": 1})
###
import json
from datetime import datetime
print(json.dumps({"t": datetime.now()}))
###
import json
print(json.dumps({1, 2}))
###
from datetime import datetime, timedelta
print(datetime.now() - 5)
###
from datetime import datetime
print(datetime.strptime("2026-01-01"))
###
import datetime
print(datetime.now())
###
from datetime import datetime
d = datetime.today().date()
print(d.hour)
###
import datetime
d = datetime.date(2026, 2, 30)
###
import random
random.choice({1, 2, 3})
###
import random
xs = random.shuffle([1, 2, 3])
print(xs[0])
###
xs = [3, 1].sort()
for x in xs: print(x)
###
xs = [1, 2, 3]
print("total: " + sum(xs))
###
n = input("n: ")
print(n + 1)
###
import sys
n = sys.argv[1]
for i in range(n): print(i)
###
d = {"a": 1}
for k, v in d: print(k, v)
###
d = {"a": 1}
d.append(("b", 2))
###
s = "abc"
s[0] = "x"
###
t = (1, 2)
t.append(3)
###
def f(a, b=2): return a
f(1, 2, 3)
###
def f(a, b): return a + b
print(f(a=1, c=2))
###
class A:
    def f(): return 1
A().f()
###
class A:
    def __init__(self, x): self.x = x
    def g(self): return self.y
A(1).g()
###
class A:
    def f(self): return 1
print(A.f())
###
class A:
    @property
    def n(self): return 1
a = A()
print(a.n())
###
class A:
    @property
    def n(self): return 1
a = A()
a.n = 3
###
from dataclasses import dataclass
@dataclass
class P:
    x: int
    y: int = 0
P()
###
from dataclasses import dataclass
@dataclass
class P:
    x: int = 0
    y: int
###
from dataclasses import dataclass
@dataclass
class P:
    xs: list = []
###
from dataclasses import dataclass
@dataclass(frozen=True)
class P:
    x: int
p = P(1)
p.x = 2
###
import re
re.findall("(", "x")
###
import os
for f in os.listdir("."):
    if f.endswith(".py"): print(f.size)
###
import os
os.path.join("a", 1)
###
import csv
with open("a.csv", "w") as f:
    w = csv.writer(f)
    w.writeline([1, 2])
###
import csv
w = csv.DictWriter(open("a.csv", "w"))
w.writerow({"a": 1})
###
with open("x.bin", "wb") as f: f.write("text")
###
with open("x.txt", "w") as f: f.write(123)
###
with open("x.txt", "w") as f: print(f.read())
###
from collections import defaultdict
d = defaultdict([])
###
from collections import defaultdict
d = defaultdict(list)
d["a"].add(1)
###
from collections import deque
q = deque()
q.push(1)
###
import heapq
q = []
q.heappush(1)
###
from enum import Enum
class C(Enum):
    A = 1
print(C.B)
###
import math
print(math.sqrt("4"))
###
import math
print(math.avg([1]))
###
print(f"{3.5:d}")
###
print("{} {}".format(1))
###
print("%d %s" % (1,))
###
a, b = 1, 2, 3
###
a, b, c = "x y".split()
def f(): return 1, 2
a, b, c = f()
###
x = {"a": 1}
print(x["b"])
###
x = None
print(x.upper())
###
def f(xs):
    xs.append(1)
print(len(f([])))
###
try:
    x = 1
except ValueErr as e: print(e)
###
raise "error"
###
raise NotImplemented
###
from functools import reduce
print(reduce([1, 2], lambda a, b: a + b))
###
print(map(str, [1, 2])[0])
###
print(len(x for x in [1]))
###
print(sorted([3, "a"]))
###
x = {[1]: 2}
###
s = {[1], [2]}
###
import threading
threading.Thread(target=print("a")).start()
###
import threading
t = threading.Thread(print, args=(1,)); t.start()
###
import time
time.sleep("1")
###
import itertools
print(itertools.flatten([[1]]))
###
import logging
logging.getLogger("x").infor("a")
###
import argparse
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=3)
a = p.parse_args([])
print(a.m)
###
import argparse
p = argparse.ArgumentParser()
p.add_argument("--dry-run", action="store_true")
a = p.parse_args([])
print(a["dry_run"])
###
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("insert into t values(?)", 1)
###
from typing import List
def f(x: List[int]) -> int: return x.length
f([1])
###
def f(x: str): return x.toUpperCase()
f("a")
###
print([1, 2].length)
###
print("a,b".split(",").map(str))
###
print("abc".contains("a"))
###
print([1].join(","))
###
print(",".join([1, 2]))
###
x = 5
x.append(3)
###
for i in 10: print(i)
###
for i in range(len(10)): print(i)
###
print(int("3.5"))
###
print(abs("x"))
###
def f():
    print(total)
    total = 1
f()
###
total = 0
def f():
    total += 1
f()
###
def f(n):
    if n > 0:
        r = 1
    return r
print(f(0))
###
def gen():
    yield 1
print(gen()[0])
###
def gen():
    yield 1
print(len(gen()))
###
import urllib.request
print(urllib.parse.quote("a"), urlib.x)
###
import string
print(string.letters)
###
import os
os.mkdirs("a")
###
import shutil
shutil.copyfiles("a", "b")
###
import uuid
print(uuid.uuid4()[:8])
###
import hashlib
print(hashlib.sha256("abc").hexdigest())
###
import base64
print(base64.b64encode("abc"))
###
x = lambda a: a + 1
print(x())
###
print(sum([1, 2], [3]))
###
print("a" * "b")
###
print([1] + (2,))
###
d = dict(a=1)
print(d.a)
###
from collections import namedtuple
P = namedtuple("P", "x y")
print(P(1))
###
from collections import namedtuple
P = namedtuple("P", "x y")
p = P(1, 2)
p.x = 3
###
from typing import NamedTuple
class P(NamedTuple):
    x: int
print(P(1).y)
###
import statistics
print(statistics.mean(1, 2))
###
import os
with os.open("x") as f: pass
###
class B:
    def __init__(self, a): self.a = a
class C(B):
    def __init__(self):
        super().__init__()
C()
###
class B:
    def __init__(self, a): self.a = a
class C(B):
    def __init__(self):
        super.__init__(1)
C()
###
from abc import ABC, abstractmethod
class S(ABC):
    @abstractmethod
    def area(self): ...
class Q(S):
    def are(self): return 1
Q()
###
match 3:
    case x: print("a")
    case 4: print("b")
###
import json
print(json.dumps({}, indents=2))
###
import sys
print(sys.args)
###
import time
print(time.now())
###
import asyncio
async def f(): return 1
asyncio.run(f)
###
import asyncio
async def f(): return 1
async def main(): print(await asyncio.gather([f(), f()]))
asyncio.run(main())
###
import asyncio
def f(): return 1
async def main(): print(await f())
asyncio.run(main())
###
with 5 as f: pass
###
class A: pass
with A() as a: pass
###
import threading
l = threading.Lock()
with l.acquire(): pass
###
s = " a "
if s.strip == "a": print(1)
###
class P:
    def __init__(self, x): return x
P(1)
###
import functools
@functools.lru_cache
def f(xs): return sum(xs)
print(f([1, 2]))
###
import itertools
for a, b in itertools.product([1], [2], [3]): print(a)
###
import io
b = io.BytesIO()
b.write("abc")
###
import hashlib
h = hashlib.sha256()
h.update("a")
###
import struct
print(struct.pack("<I", "a"))
###
import uuid
print(uuid.uuid4().hex())
###
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor() as ex:
    print(ex.submit(print, 1).get())
###
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(workers=2) as ex: pass
###
from collections import deque
d = deque(max_len=3)
###
from datetime import datetime
print(datetime.now(tz="UTC"))
###
try: int("x")
except ValueError as e: print(e.message)
'''.strip("\n").split("\n###\n")

RIGHT = r'''
import dataclasses
@dataclasses.dataclass(frozen=True)
class C:
    x: int = 0
try: C().x = 2
except dataclasses.FrozenInstanceError as e: print(e)
###
def style(x, size=None, bullets=False):
    if bullets:
        return 0
    return int(size * 100)
class T:
    def fail(self): return 1
    def run(self):
        class D:
            def get(this): return self.fail()
        return D().get()
class Loc:
    def __getitem__(self, k): return k.start
print(style(1, bullets=True), style(1, 2), style(1, size=3, bullets=False), T().run(), Loc()["a":"b"])
###
import asyncio, functools, io, itertools, json, struct, sys, threading, time, uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
class A:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    async def __aenter__(self): return 5
    async def __aexit__(self, *a): return False
class B(A): pass
class P:
    def __init__(self, x):
        if x: return None
        return super().__init__()
@contextmanager
def ctx(): yield 1
@functools.lru_cache(maxsize=None)
def f(xs, *, n=1): return sum(xs) * n
async def g(): return 1
async def main():
    async with A() as a, asyncio.Lock(): print(a)
    xs = [g(), g()]
    print(await asyncio.gather(*xs), await asyncio.gather(g(), g(), return_exceptions=True))
    t = asyncio.create_task(g())
    await t
    print(await asyncio.wait_for(g(), 1))
asyncio.run(main())
lock = threading.Lock()
with lock, B() as b, ctx() as c, nullcontext(1), io.StringIO() as s, A(): print(b is None, c)
P(1), P(0)
print(f((1, 2), n=3), [*itertools.chain([1], "a", {2: 3})], [(a, b) for a, b in itertools.product([1], repeat=2)], [a + b for a, b in itertools.product([1], [2])])
print(struct.pack("<IfB3s", 1, 2, True, b"abc"), struct.pack(">%dI" % 2, *[1, 2]), json.dumps({1: 2}, indent=2, sort_keys=True))
print(uuid.UUID(int=1).hex.upper(), time.time() > 0, hasattr(sys, "ps1"), time.strftime("%Y", time.localtime()) > "", datetime.now(timezone.utc) is None)
d = deque(maxlen=3)
if len(d) == d.maxlen: print(1)
with ThreadPoolExecutor(max_workers=2, thread_name_prefix="x") as ex:
    print([x.result() for x in [ex.submit(pow, 2, 3)]], list(ex.map(str, [1])))
class E(Exception):
    def __init__(self, m): self.message = m
try: raise E("a")
except Exception as e: print(e.message)
###
import asyncio
async def f(): return 1
async def g():
    yield 1
async def main():
    x = f()
    print(await x + 1, [y async for y in g()])
    t = asyncio.create_task(f())
    c = f()
    if c is not None: print(await asyncio.gather(c, t, *[f() for _ in range(2)]))
asyncio.run(main())
###
import json, enum, dataclasses, datetime
class C(str, enum.Enum):
    A = "a"
@dataclasses.dataclass
class P:
    x: int
    xs: list = dataclasses.field(default_factory=list)
    _: dataclasses.KW_ONLY
    y: int
print(json.dumps({"a": C.A, 1: (2, None), "p": dataclasses.asdict(P(1, y=2))}), json.dumps(P(1, y=2), default=vars), json.dumps(sorted({1})))
print(json.dumps(datetime.date(2026, 1, 1), default=str))
###
from abc import ABC, abstractmethod
class S(ABC):
    made = 0
    @property
    @abstractmethod
    def n(self): ...
    @abstractmethod
    def area(self): ...
    def __init__(self): S.made += 1
    @classmethod
    def make(cls): return cls()
    def twice(self): return self.area() * 2 + self.n
class Q(S):
    n = 3
    def area(self): return 1
class T:
    def __init__(self): self._x = 1
    @property
    def x(self): return self._x
    @x.setter
    def x(self, v): self._x = v
t = T()
t.x = 4
print(Q().twice(), Q.make().area(), t.x)
###
import argparse
p = argparse.ArgumentParser()
p.add_argument("file", nargs="?")
g = p.add_mutually_exclusive_group()
g.add_argument("-n", "--dry-run", action="store_true")
g.add_argument("-v")
p.add_argument("--lr", dest="rate", type=float)
args = p.parse_args([])
args.extra = 1
def show(args): return args.foo
class B: foo = 2
print(args.file, args.dry_run, args.v, args.rate, args.extra, show(B()), vars(args))
###
import logging, sqlite3, csv, io, uuid, random, queue, threading, re
log = logging.getLogger("x")
log.info("a %s", log.name)
log.handlers.clear()
with sqlite3.connect(":memory:") as db:
    db.row_factory = sqlite3.Row
    c = db.execute("create table t(a)")
    db.execute("insert into t values(?)", (1,))
    db.executemany("insert into t values(?)", [(2,), (3,)])
    print([r["a"] for r in db.execute("select * from t where a > ?", [0])], c.rowcount, db.total_changes)
b = io.StringIO()
w = csv.DictWriter(b, fieldnames=["a"])
w.writeheader()
w.writerow({"a": 1})
print(w.fieldnames, uuid.uuid4().hex[:0], random.Random(1).choice([1]), random.sample(range(9), 2)[0] < 9)
q = queue.Queue()
q.put(1)
t = threading.Thread(target=q.get, daemon=True)
t.start(); t.join()
print(q.qsize(), t.name != "", re.compile(r"""
    a  # (
""", re.VERBOSE).findall("a"))
###
with open("x.bin", "wb") as f: f.write(b"a")
with open("x.bin", "rb") as f: print(f.read()[:1], f.name, f.mode)
with open("x.txt", "w") as f:
    f.write("a")
    f.writelines(["b"])
with open("x.txt", "r+") as f:
    f.read()
    f.write("c")
with open("x.txt") as f: print(f.read(), f.mode)
for k, v in {"ab": 1, "cd": 2}: print(k, v)
for i, k in enumerate({"a": 1}): print(i, k)
for (a, b), c in {(1, 2): 3}.items(): print(a, b, c)
for a, b in {(1, 2): 3}: print(a, b)
###
class A:
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)
class B:
    def __init__(self): self.x = 1
class C(B):
    def get(self): return self.y
class D(C):
    def __init__(self):
        super().__init__()
        self.y = 2
print(A(z=1).z, D().get())
###
def kind(x):
    t = type(x)
    if t is dict: return x.items()
    if issubclass(t, str): return x.upper()
    return x + 1
print(kind({}), kind("a"), kind(1), isinstance(1, tuple([int, str])))
'''.strip("\n").split("\n###\n")


@pytest.mark.parametrize("src", WRONG)
def test_wrong(src, tmp_path):
    (tmp_path / "a.py").write_text(src + "\n", encoding="utf-8")
    assert plain.check(src + "\n", str(tmp_path / "a.py"), imports_all=True) != []


@pytest.mark.parametrize("src", RIGHT)
def test_right(src, tmp_path, monkeypatch):
    monkeypatch.setenv("ALERON_STRICT", "1")
    (tmp_path / "a.py").write_text(src + "\n", encoding="utf-8")
    assert plain.check(src + "\n", str(tmp_path / "a.py"), imports_all=True) == []
    monkeypatch.chdir(tmp_path)
    exec(compile(src, "a.py", "exec"), {"__name__": "__main__"})


def test_numpy(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    for src, n in (("np.zeros(2, 3)", 1), ("np.concat_all([1])", 1), ("np.array([1, 2], [3, 4])", 1), ("np.random.rand((2, 3))", 1), ("np.vstack(a, b)", 1),
                   ("np.array([(1, 2)], [('a', int), ('b', int)]), np.concatenate([a, b], 1), np.vstack([a, b])", 0),
                   ("np.zeros((2, 3), int), np.zeros(2, np.int8), np.array([1], dtype=float), np.char.upper('a'), np.random.default_rng()", 0)):
        assert len(plain.numpy(plain.ast.parse("import numpy as np\n" + src))) == n, src


def test_torch_modules():
    for body, n in (("self.l = nn.Linear(2, 2)", 1), ("super().__init__(); self.l = nn.Linear(2, 2)", 0), ("self.n = 3", 0)):
        src = f"import torch\nfrom torch import nn\nclass M(nn.Module):\n    def __init__(self): {body}\n"
        assert len(plain.modules(plain.ast.parse(src))) == n
    assert len(plain.modules(plain.ast.parse("import torch\ntorch.optim.Adam(lr=1)\ntorch.optim.Adam(params=p)\ntorch.optim.SGD(p, 1)"))) == 1
