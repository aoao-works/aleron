"""Correct programs about which the checker says nothing: each once made it say something, or was near to."""
import pytest

from aleron import plain

PROGRAMS = r'''
print(b"%d %s" % (1, b"a"), b"%d" % 3)
%%
import inspect
print(inspect.Parameter("x", inspect.Parameter.POSITIONAL_ONLY), inspect.Signature([]))
%%
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from hashlib import _Hash
    from mymod import Thing
def f(x: Thing) -> _Hash: return x
print(f(1))
%%
from collections import namedtuple
class T(namedtuple("T", "a b c")):
    __slots__ = ()
    def __new__(cls, a, b=2, c=3): return super().__new__(cls, a, b, c)
print(T(1), T(1, c=5), T(1).b)
%%
class S:
    _i = None
    def __new__(cls, *a, **k):
        if cls._i is None: cls._i = super().__new__(cls); cls._i.n = 0
        return cls._i
print(S(1, 2).n, S() is S())
%%
class A:
    @property
    def d(self): return "x"
class B(A):
    @property
    def d(self): return super().d + "y"
print(B().d)
%%
def clean(d):
    if isinstance(d, dict): return {k: clean(v) for k, v in d.items() if v != "" and clean(v) != ""}
    return d
print(clean({"a": "", "b": {"c": 1}}))
%%
def f(mode=None):
    if mode in ("a", "b"):
        if mode == "a": return mode.upper()
        return mode + "!"
    return 0
print(f(), f("a"), f("b"))
%%
def f(mode=True):
    if mode in ("a", "b"):
        if mode == "a": return 1
        mode = False
    return mode
print(f(), f("a"))
%%
from fractions import Fraction
class E:
    def __init__(self, loc=None):
        if loc and not isinstance(loc, Fraction): loc = Fraction(*loc)
        self.loc = loc
print(E().loc, E((1, 2)).loc)
%%
class T:
    def g(x): return x[0] + 1
    k = g([1])
print(T.k)
%%
class Base:
    @classmethod
    def make(cls, x): return cls.conv(x)
class I(Base):
    @classmethod
    def conv(cls, x): return int(x)
class J(Base):
    @staticmethod
    def conv(x): return float(x)
print(I.make("1"), J.make("2"))
%%
class Mixin:
    def hello(self): return f"hi {self.name}"
    def total(self): return sum(self.items())
class P(Mixin):
    def __init__(self): self.name = "p"
    def items(self): return [1, 2]
print(P().hello(), P().total())
%%
try: basestring
except NameError: basestring = str
try: long
except NameError: pass
try:
    ip = get_ipython()
except NameError:
    ip = None
print(isinstance("a", basestring), ip)
%%
for j in range(3): print(int((-1) ** (j * (j - 1) / 2)), (-1) ** (j % 2 * 2.0))
%%
def f(c):
    if callable(c): return c(1)
    return len(c)
print(f("abc"), f(lambda x: x + 1))
%%
def f(x):
    if type(x) is list: return x.append(1) or x
    if type(x) == dict: return x.items()
    elif type(x) in (int, float): return x + 1
    return x.upper()
print(f([1]), list(f({"a": 1})), f(2), f("a"))
%%
def f(*args):
    if isinstance(args[0], str): return args[0].upper()
    elif len(args) == 2: return args[0] + args[1]
    return args[0] * 2
print(f("a"), f(1, 2), f(2.5))
def g(d):
    if isinstance(d["k"], list): return d["k"][0]
    return d["k"] + 1
print(g({"k": [1]}), g({"k": 2}))
%%
from collections import defaultdict
d = defaultdict(list); d["a"].append(1); d.default_factory = None; print(d.get("b"))
%%
class M:
    def __init__(self, n): self.m = [None] * n; self.p = None; self.n = n
    def get(self, i): return self.m[i] ** 2 + self.p
    def fill(self):
        for i in range(self.n): self.m[i] = i
        self.p = 1
m = M(3); m.fill(); print(m.get(2))
%%
memo = [None] * 10
def fib(n):
    if memo[n] is not None: return memo[n]
    r = n if n < 2 else fib(n - 1) + fib(n - 2)
    memo[n] = r
    return r
print(fib(9))
%%
rows = list(range(5))[slice(1, 4)]
s = slice(*slice(None, 3).indices(5)); print(rows, list(range(9))[s], [v + 1 for v in rows])
def norm(k): return k if isinstance(k, slice) else slice(k, k + 1)
for v in list(range(4))[norm(2)]: print(v)
%%
def f(flag=False, opts=None, K=None):
    if flag: return K.zero
    if opts: return opts["x"] + 1
    return 0
print(f())
%%
def retry(fn, n=3, exc=(ValueError,)):
    last = None
    for i in range(n):
        try: return fn(i)
        except exc as e: last = e
    raise last
def flaky(i):
    if i < 2: raise ValueError(i)
    return i
print(retry(flaky))
%%
class Cfg:
    pass
c = Cfg(); c.lr = 0.1; c.n = 3; print(c.lr * c.n)
class Opt:
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)
print(Opt(a=1).a)
%%
import argparse
a = argparse.Namespace(x=1, y="q"); print(a.x + 1, a.y.upper())
from types import SimpleNamespace
n = SimpleNamespace(a=1); n.b = 2; print(n.a + n.b)
%%
xs = []
for i in range(3):
    xs.append({"i": i, "kids": []})
    if i: xs[i - 1]["kids"].append(xs[i])
print(xs[0]["kids"][0]["i"])
best = (float("inf"), None)
for x in xs:
    if x["i"] < best[0]: best = (x["i"], x)
print(best[1]["i"])
parent = {"a": None, "b": "a"}
k = "b"
while k is not None: print(k); k = parent[k]
%%
from collections.abc import Sequence, Mapping
from numbers import Number
SCALARS = (int, float)
def f(x):
    if isinstance(x, Mapping): return list(x.items())
    if isinstance(x, (Sequence, set)): return [f(y) for y in x]
    if isinstance(x, SCALARS): return x + 1
    if isinstance(x, Number): return x.real
    return x
print(f([1]), f({"a": 1}), f(2), f(1j), f({1}))
def g(x):
    if not isinstance(x, Sequence): return x + 1
    return x[0]
print(g([1]), g(2))
%%
import functools
def deco(f):
    @functools.wraps(f)
    def w(*a, **k): return f(*a, **k)
    return w
class A:
    @deco
    def __init__(self, x): self.x = x
print(A(3).x)
%%
from typing import NamedTuple
class T:
    class Args(NamedTuple):
        a: int
    d: Args = Args(1)
    import json
    j: json.JSONDecoder | None = None
    def f(self): return self.d.a
print(T().f())
%%
def f(x, strict=False, cb=None, names=()):
    if strict and not names: raise ValueError
    if cb: x = cb(x)
    out = []
    for n in names: out.append(n.upper())
    return x, out
print(f(1), f(2, cb=lambda v: v + 1, names=["a"]))
%%
class Node:
    def __init__(self, val, left=None, right=None): self.val, self.left, self.right = val, left, right
def ev(n):
    if isinstance(n.val, (int, float)): return n.val
    if n.val == "+": return ev(n.left) + ev(n.right)
    return ev(n.left) * ev(n.right)
print(ev(Node("+", Node(1), Node("*", Node(2), Node(3)))))
%%
def flatten(x):
    if type(x) is not list: return [x]
    return [z for y in x for z in flatten(y)]
print(flatten([1, [2, [3]]]), flatten("a"))
def to(x):
    return x if isinstance(x, str) else ",".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x)
print(to("a"), to([1]), to(3))
%%
def send(msg, retries=3, log=print, verbose=False):
    if verbose: log("sending", msg)
    while retries:
        retries -= 1
        if msg: return len(msg)
    return None
print(send("abc"), send("", retries=1))
%%
class Reg:
    def __init__(self): self.h = {}
    def on(self, k):
        def deco(f): self.h[k] = f; return f
        return deco
r = Reg()
@r.on("a")
def fa(x): return x + 1
@r.on("b")
def fb(s): return s.upper()
print(r.h["a"](1), r.h["b"]("x"), fa(2))
for k, v in [("a", 1), ("b", "q")]: print(r.h[k](v))
%%
class Task:
    def __init__(self, name, fn, *args): self.name, self.fn, self.args = name, fn, args
    def run(self): return self.fn(*self.args)
ts = [Task("a", lambda x: x + 1, 1), Task("b", lambda s, t: s + t, "x", "y"), Task("c", len, [1, 2]), Task("d", lambda: None)]
print([t.run() for t in ts])
%%
def apply(f, *xs): return [f(x) for x in xs]
print(apply(lambda x: x * 2, 1, 2), apply(lambda s: s + "!", "a"), apply(str.upper, "q"), apply(len, "abc", [1]))
%%
pipeline = [str.strip, str.lower, lambda s: s.split(","), len]
x = "  A,B "
for f in pipeline: x = f(x)
print(x)
%%
def parse(v):
    for f in (int, float, str):
        try: return f(v)
        except ValueError: pass
print([parse(v) for v in ("1", "2.5", "x")])
%%
cache = None
def get():
    global cache
    if cache is None: cache = [1, 2]
    return cache
print(get()[0], len(get()))
%%
class Node:
    def __init__(self, v): self.v = v; self.left = None; self.right = None
def ins(n, v):
    if n is None: return Node(v)
    if v < n.v: n.left = ins(n.left, v)
    else: n.right = ins(n.right, v)
    return n
def walk(n): return walk(n.left) + [n.v] + walk(n.right) if n else []
r = None
for v in (3, 1, 2): r = ins(r, v)
print(walk(r), r.left.right.v, r.v)
def height(n): return 1 + max(height(n.left), height(n.right)) if n else 0
print(height(r))
%%
best = None
for w in [3, 1, 2]:
    if best is None or w < best: best = w
print(best + 1)
low, name = None, ""
for k, v in {"a": 2, "b": 1}.items():
    if low is None or v < low: low, name = v, k
print(low * 2, name.upper())
%%
def find(xs, p):
    for x in xs:
        if p(x): return x
r = find([1, 2, 3], lambda x: x > 1)
print(r + 1)
m = {"a": 1}.get("a")
print(m + 1)
import re
g = re.match(r"(\d+)", "12a")
print(g.group(1), int(g[1]) + 1)
%%
result = {"n": 0, "xs": [], "name": None}
result["n"] += 1; result["xs"].append(1); result["name"] = "q"
print(result["name"].upper(), result["xs"][0] + result["n"], len(result))
cfg = {"a": 1, "b": "x", "c": [1, 2], "d": {"e": None}}
cfg["d"]["e"] = 5; cfg["c"].append(3); print(cfg["a"] + 1, cfg["b"] + "y", cfg["d"]["e"] * 2, sum(cfg["c"]))
for k, v in cfg.items(): print(k, v)
%%
rows = [("a", 1, 2.0), ("b", 2, 3.5)]
for name, n, f in rows: print(name.upper(), n + 1, f / 2)
tot = sum(n for _, n, _ in rows); mx = max(rows, key=lambda r: r[2])[0].upper(); print(tot, mx)
by = {r[0]: r[1:] for r in rows}; print(by["a"][0] + 1, by["b"][1] / 2)
%%
def f(x):
    if isinstance(x, str): return x.upper()
    if isinstance(x, (list, tuple)): return [f(y) for y in x]
    if isinstance(x, dict): return {k: f(v) for k, v in x.items()}
    return x + 1
print(f("a"), f([1, "b"]), f({"k": (2, "z")}))
%%
class Shape:
    def __init__(self, name): self.name = name
    def area(self): raise NotImplementedError
    def __lt__(self, o): return self.area() < o.area()
class Sq(Shape):
    def __init__(self, s): super().__init__("sq"); self.s = s
    def area(self): return self.s * self.s
class Ci(Shape):
    def __init__(self, r): Shape.__init__(self, "ci"); self.r = r
    def area(self): return 3 * self.r ** 2
print([s.name for s in sorted([Sq(3), Ci(1), Sq(1)])], max([Sq(3), Ci(1)]).area())
%%
class Acc:
    total = 0
    items: list
    def __init__(self, start=None): self.items = start or []; self.last = None
    def add(self, x): self.items.append(x); self.last = x; Acc.total += x; return self
a = Acc().add(1).add(2); b = Acc([9]); print(a.items, a.last + 1, Acc.total, b.items, b.total)
%%
class Vec(list):
    def dot(self, o): return sum(a * b for a, b in zip(self, o))
class Conf(dict):
    def __getattr__(self, k): return self[k]
print(Vec([1, 2]).dot(Vec([3, 4])), Conf(a=1).a, Vec([1]) + [2], len(Conf(x=1)))
%%
class Err(Exception):
    pass
class Err2(Err):
    def __init__(self, msg, code=3): super().__init__(msg); self.code = code
try: raise Err2("bad")
except Err as e: print(e, e.code, e.args[0])
try:
    try: raise Err("in")
    except Err as e: raise Err2("out", 5) from e
except Err2 as e: print(e, e.code, e.__cause__)
%%
import sys
def main(argv=None):
    argv = argv or sys.argv[1:]
    n = int(argv[0]) if argv else 10
    print(n); return 0
if __name__ == "__main__": sys.exit(main())
%%
def outer(n):
    def helper(k, acc): return acc if k == 0 else helper(k - 1, acc + k)
    total = 0
    for i in range(n): total += helper(i, 0)
    return total
print(outer(5))
x = [lambda a: a + 1, lambda a: a * 2][1](5); print(x)
print((lambda f: f(f, 5))(lambda f, n: 1 if n == 0 else n * f(f, n - 1)))
%%
d = {}
d["a"] = 1; d["b"] = "x"; d[3] = None
for k in d: print(k, d[k])
s = set(); s.add(1); s.add("a"); print(len(s))
l = []; l.append(1); l.append("x"); l.append(None); print(l)
for v in l:
    if v is not None and isinstance(v, int): print(v + 1)
t = [1, "a"]; t[0] += 1; t[1] += "b"; print(t)
%%
from collections import defaultdict, Counter, namedtuple, deque
dd = defaultdict(lambda: defaultdict(int)); dd["a"]["b"] += 1; print(dd["a"]["b"], dict(dd["a"]))
nd = defaultdict(lambda: [0, None]); nd["x"][0] += 1; nd["x"][1] = "q"; print(nd["x"])
c = Counter("aab"); c.update(["z"]); print(c["a"], c.most_common(1)[0][0].upper(), sum(c.values()), c - Counter("a"), Counter(a=1) + Counter(a=2))
P = namedtuple("P", ["x", "y"], defaults=[0]); p = P(1); print(p.x + p.y, p._asdict(), P._make([1, 2]), p._fields)
q = deque(maxlen=2); q.extend([1, 2, 3]); print(q, q[0] + 1, list(q)[::-1])
%%
import functools, itertools, operator
add3 = functools.partial(lambda a, b, c: a + b + c, 1, 2); print(add3(3), functools.reduce(operator.mul, range(1, 5)), list(itertools.starmap(pow, [(2, 3)])), functools.partial(int, base=2)("101"))
@functools.cache
def f(n): return n if n < 2 else f(n - 1) + f(n - 2)
class A:
    @functools.cached_property
    def x(self): print("once"); return 5
a = A(); print(f(30), a.x + a.x)
for k, g in itertools.groupby(sorted(["aa", "b", "cc"], key=len), key=len): print(k, list(g))
print(list(itertools.batched(range(5), 2)) if hasattr(itertools, "batched") else 0)
%%
def gen():
    x = yield 1
    while x: x = yield x * 2
g = gen(); next(g); print(g.send(5), g.send(6))
def co():
    total = 0
    while True: total += (yield total) or 0
c = co(); next(c); print(c.send(3), c.send(4))
%%
a = b = None
if len("abc") > 2: a = "x"
print(a.upper() if a else "-", (b or "z").upper())
v = {"x": None}["x"] or 5; print(v + 1)
val = next((x for x in [1, 2] if x > 1), None); print(val + 1 if val else 0)
w = [None] * 3; w[0] = 5; print(w[0] + 1); w[1] = "s"; print(w[1].upper())
g = [[None] * 2 for _ in range(2)]; g[0][1] = 3; print(g[0][1] * 2)
%%
import math, random, statistics
random.seed(0); xs = [random.gauss(0, 1) for _ in range(5)]; print(round(statistics.stdev(xs), 4) > 0, math.prod([1, 2, 3]), math.dist((0, 0), (3, 4)), statistics.mode([1, 1, 2]), random.choice("ab") in "ab", math.log2(8), math.hypot(3, 4), math.ceil(1.2) + 1, sum(map(math.sqrt, [1, 4])))
%%
def f(a, *, key=None, default=None): return key(a) if key else default
print(f(1), f(1, key=str) + "x", f(2, key=lambda v: v + 1) + 1, f(3, default=[]) == [])
%%
matrix = [[0] * 3 for _ in range(2)]
for i, row in enumerate(matrix):
    for j, _ in enumerate(row): matrix[i][j] = i * j
print(matrix, [sum(c) for c in zip(*matrix)], list(map(list, zip(*matrix))), sum(map(sum, matrix)), max(map(max, matrix)))
rot = [list(r)[::-1] for r in zip(*matrix)]; print(rot)
%%
text = """a=1
b=two
# c
d=3.5"""
cfg = {}
for line in text.splitlines():
    if not line or line.startswith("#"): continue
    k, _, v = line.partition("=")
    try: v = float(v) if "." in v else int(v)
    except ValueError: pass
    cfg[k] = v
print(cfg, cfg["a"] + 1, cfg["b"].upper(), {k: type(v).__name__ for k, v in cfg.items()})
%%
class Stack:
    def __init__(self, *xs): self._xs = list(xs)
    def __len__(self): return len(self._xs)
    def __iter__(self): return iter(self._xs)
    def __getitem__(self, i): return self._xs[i]
    def __contains__(self, x): return x in self._xs
    def __bool__(self): return bool(self._xs)
    def __reversed__(self): return reversed(self._xs)
    def __add__(self, o): return Stack(*self._xs, *o._xs)
    def __eq__(self, o): return isinstance(o, Stack) and self._xs == o._xs
    def __call__(self): return len(self)
s = Stack(1, 2) + Stack(3); print(len(s), list(s), s[0], s[-1], s[1:], 2 in s, bool(Stack()), list(reversed(s)), s == Stack(1, 2, 3), s(), sum(s), max(s), [*s], sorted(s, reverse=True), dict(zip("abc", s)), tuple(s), list(map(str, s)), enumerate(s).__next__() if False else "")
a, b, c = s; print(a, b, c)
'''.strip("\n").split("\n%%\n")


@pytest.mark.parametrize("src", PROGRAMS)
def test_nothing_to_say(src):
    assert [f"{d.line}: {d.msg}" for d in plain.check(src, None, imports_all=True) if d.severity == "error"] == []
