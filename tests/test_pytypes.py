"""pytypes.py: mistakes of type in a Python program, found by following it with kinds of values."""
import ast
import sys

import pytest

from aleron import pytypes

WRONG = [
    """from enum import Enum
class Color(Enum):
    REED = 1
    GREEN = 2
def paint(c):
    if c is Color.RED:
        return 1
for c in Color:
    print(paint(c))""",
    """from dataclasses import dataclass, field
@dataclass
class Item:
    name: str
    qty: int = 0
    tags: list = field(default_factory=list)
    def total(self):
        pass
xs = [Item("a"), Item("b")]
print(max(xs, key=lambda i: i.total()))""",
    """from collections import OrderedDict
class LRU:
    def __init__(self, cap):
        self.cap = cap
        self.data = OrderedDict()
    def put(self, key, value):
        self.data[key] = value
        if self.data > self.cap:
            self.data.popitem(last=False)
c = LRU(2)
c.put("a", 1)""",
    """from abc import ABC, abstractmethod
class Shape(ABC):
    @abstractmethod
    def area(self): ...
class Circle(Shape):
    def __init__(self, r):
        self.r = r
    def area(self):
        return self.r ** 2
shapes = [Circle(), Circle(2)]""",
    """from itertools import combinations
print([c for c in combinations(2, [1, 2, 3, 4]) if sum(c) == 5])""",
    """data = [3, 1, 4]
mean = sum(data) / data""",
    """data = [3, 1.5, 4]
mean = sum(data) / data""",
    """from collections import Counter
counts = Counter()
for w in "a b".split():
    counts[w] += 1
top = sorted(counts.items(), key=lambda kv: (-kv[1], kv["0"]))[:5]""",
    """from collections import defaultdict
counts = defaultdict(int)
for w in "a b".split():
    counts[w] += 1
top = sorted(counts.items(), key=lambda kv: (-kv[1], kv["0"]))[:5]""",
    """def money(cents):
    sign = "-" if cents < "0" else ""
    return sign
profit = {}
for x in ["a"]:
    profit[x] = 0
    profit[x] += 5
for k in sorted(profit):
    print(money(profit[k]))""",
    """def f():
    with open("a.txt") as f:
        for x in f:
            k = k(x)
f()""",
    """def f(xs):
    for x in xs:
        if x != prev:
            print(x)
        prev = x
f([1])""",
    """def f(xs):
    for x in xs:
        if x > 2:
            refused += 1
    print(refused)
f([1])""",
    """for x in [1]:
    if x > 2:
        total += 1""",
    """from datetime import datetime, timedelta
d = datetime(2024, 1, 1)
for i in range(3):
    print((i + timedelta(days=i)).strftime("%a"))""",
    """from datetime import datetime
print(datetime(2024, 1, "1"))""",
    """from collections import namedtuple
Point = namedtuple("x y", "Point")""",
    """from collections import namedtuple
Point = namedtuple("Point", "x y")
p = Point(1)""",
    """from collections import namedtuple
Point = namedtuple("Point", "x y")
p = Point(1, 2)
print(p.z)""",
    """def go(row):
    with open(row, encoding=0) as f:
        return f
go("x")""",
    """import time
t = time.time()
print("took " + (time.time() - t))""",
    """import os
os.path.join("a", 3)""",
    """import random
x = random.randint(1, 6)
print("rolled " + x)""",
    """import json
s = json.dumps({"a": 1})
print(s + 1)""",
    """import re
m = re.match("a", "b")
print(m.grup(1))""",
    """import re
for w in re.findall("a", "b"):
    print(w + 1)""",
    """import re
xs = re.split(",", "a,b")
print(xs.lenght)""",
    """import math
print("x" + math.sqrt(2))""",
    """import random
xs = [1, 2]
random.shuffle(xs)
y = random.choice(xs)
print(y.upper())""",
    """xs = random_list = sorted([3, 1]).reverse()
for x in xs:
    print(x)""",
    """xs = [3, 1]
ys = xs.sort()
print(ys[0])""",
    """d = {"a": 1}
for k, v in d:
    print(k, v)
print(d.item())""",
    """for i in len([1, 2]):
    print(i)""",
    """def f(a, b=2, *, c):
    return a
f(1)""",
    """class A:
    def go():
        pass
A().go()""",
    """class A:
    def __init__(self):
        self.x = 1
    def go(self):
        return x + self.x
    def up(self):
        go()
A().go(1)""",
    """x = input("n")
for i in range(x):
    print(i)""",
    """import sys
n = sys.argv[1]
print(n + 1)""",
    """name = "a"
name[0] = "b"
""",
    """t = (1, 2)
t.append(3)""",
    """print("%d items" % "three")""",
    """print("{} {}".format(1))""",
    """x = None
x.append(1)""",
    """def load():
    d = {}
    d["a"] = 1
r = load()
print(r["a"])""",
    """with open("x") as f:
    data = f.read()
for row in data.readlines():
    print(row)""",
    """xs = [1, 2, 3]
print(xs["0"])""",
    """xs = list(map(lambda a, b: a, [1]))""",
    """xs = [1, 2, 3]
print(", ".join(xs))""",
    """a, b = 1, 2, 3""",
    """print(sorted([1, "a"]))""",
    """s = {1, 2}
print(s[0])""",
    """g = (x for x in [1])
print(g[0])
print(len(g))""",
]
RIGHT = [
    "f = lambda *a, k=2: (a, k)\nprint(f(1, 2), (lambda a, *, b=1: a + b)(1))",
    """# ok
def f(xs):
    for i, x in enumerate(xs):
        if i == 0:
            prev = x
            continue
        print(prev + x)
        prev = x
f([1])""",
    """# ok
def f(xs):
    prev = None
    for i, x in enumerate(xs):
        if i == 0:
            prev = x
        print(prev + x)
f([1])""",
    """# ok
from collections import namedtuple
Point = namedtuple("Point", ["x", "y"])
p = Point(1, y=2)
q = p._replace(x=3)
a, b = p
print(p.x + p[0], q, a, p == q, p < q, p._asdict())
for v in p: print(v)""",
    """# ok
from typing import NamedTuple
class P(NamedTuple):
    x: int
    y: int = 0
p = P(1)
print(p.x, p[1], P(1, 2) < p, len(p), [a for a in p])""",
    """# ok
d = {"ab": 1}
for k, v in d:
    print(k, v)""",
    """# ok
d = {"a": 1}
print(len(d.items()), list(reversed(d.items())), len(d.keys()))""",
]


@pytest.mark.parametrize("src", WRONG)
def test_finds_what_must_fail(src):
    assert pytypes.find(ast.parse(src))


@pytest.mark.parametrize("src", RIGHT)
def test_says_nothing_about_what_works(src):
    assert pytypes.find(ast.parse(src)) == []


def test_never_loads_what_does_something_when_loaded():
    for name in ("antigravity", "this", "turtle", "test.test_os", "unittest.__main__"):
        assert not pytypes.harmless(name)


def test_a_file_beside_the_program_is_not_the_standard_library():
    src = "import statistics\nstatistics.mine()"
    assert pytypes.find(ast.parse(src))
    assert pytypes.find(ast.parse(src), ["statistics"]) == []


def test_functions_that_objects_hold():
    two = "class F:\n    def __init__(self, f): self.f = f\n    def go(self, v): return self.f(v)\na, b = F(lambda x: x + 1), F(lambda s: s.upper())\n"
    assert pytypes.find(ast.parse(two + "print(a.f(1), b.f('x'), a.go(1), b.go('x'))")) == []
    assert pytypes.find(ast.parse(two.replace("s.upper()", "s + 2") + "print(a.f('x'))"))


def test_a_name_that_a_comprehension_gives():
    assert pytypes.find(ast.parse("j = None\nx = [k for k in range(5) if (j := k) > 3]\nprint(j + 1)")) == []


def test_a_namedtuple_with_methods_is_a_tuple():
    assert pytypes.find(ast.parse("from typing import NamedTuple\nclass P(NamedTuple):\n    x: int\n    def two(self): return self.x * 2\nprint(P(1) + (2,), P(1).two())")) == []


RECURSIVE = """import sys
def fact(n): return 1 if n <= 1 else n * fact(n - 1)
def fib(n):
    if n < 2: return n
    return fib(n - 1) + fib(n - 2)
def flat(xs):
    out = []
    for x in xs:
        if isinstance(x, list): out += flat(x)
        else: out.append(x)
    return out
def walk(d, k=0):
    yield k
    for c in d.get("kids", []): yield from walk(c, k + 1)
def even(n): return n == 0 or odd(n - 1)
def odd(n): return n != 0 and even(n - 1)
class T:
    def __init__(self, v, l=None, r=None): self.v, self.l, self.r = v, l, r
    def depth(self): return 1 + max(self.l.depth() if self.l else 0, self.r.depth() if self.r else 0)
    def ins(self, v):
        if v < self.v:
            if self.l is None: self.l = T(v)
            else: self.l.ins(v)
        elif self.r is None: self.r = T(v)
        else: self.r.ins(v)
def qs(xs):
    if len(xs) < 2: return xs
    p = xs[0]
    return qs([x for x in xs[1:] if x < p]) + [p] + qs([x for x in xs[1:] if x >= p])
def loop(n): return loop(n)
def perms(xs): return [[]] if not xs else [[x] + p for i, x in enumerate(xs) for p in perms(xs[:i] + xs[i+1:])]
def acker(m, n): return n + 1 if m == 0 else acker(m - 1, 1) if n == 0 else acker(m - 1, acker(m, n - 1))
def ev(t):
    if isinstance(t, (int, float)): return t
    op, a, b = t
    a, b = ev(a), ev(b)
    return a + b if op == "+" else a * b
print(fact(5), fib(9), flat([1, [2, [3]]]), list(walk({"kids": [{}]})), even(4), qs([3, 1, 2]), perms([1, 2]), acker(1, 2), ev(("+", 1, ("*", 2.0, 3))))
t = T(3); t.ins(1); t.ins(5); print(t.depth())
"""


def test_functions_that_call_themselves():
    assert pytypes.find(ast.parse(RECURSIVE)) == []
    for bad in ("fact(3) + 'a'", "qs([1]).foo()", "flat([1]) + 1", "even(2).upper()", "t.depth() + 'x'", "acker(1, 1) + 'x'"):
        assert pytypes.find(ast.parse(RECURSIVE + "print(" + bad + ")")), bad
    mutual = "def e(t, i):\n    v, i = f(t, i)\n    return v, i + 1\ndef f(t, i):\n    return e(t, i) if i > 3 else (1, i)\na, b = e('a', 0)\n"
    assert pytypes.find(ast.parse(mutual + "print(a + 1, b + 1)")) == []
    assert pytypes.find(ast.parse(mutual + "print(a.upper())")) and pytypes.find(ast.parse(mutual + "print(b + 'x')"))


def test_a_loop_that_calls_a_function_with_a_loop():
    src = "class B:\n    def __init__(self, v): self.v = v\ndef step(bs, dt):\n    for b in bs: b.v += b.v * dt\nbs = [B(1.0)]\nfor _ in range(3): step(bs, DT)"
    assert pytypes.find(ast.parse(src.replace("DT", "0.1"))) == []
    assert pytypes.find(ast.parse(src.replace("DT", "'0.1'")))


def test_the_default_of_get():
    src = "c = {}\nfor w in 'a b'.split(): c[w] = c.get(w, D) + 1\nprint(c)"
    assert pytypes.find(ast.parse(src.replace("D", "0"))) == []
    assert pytypes.find(ast.parse(src.replace("D", "'0'")))


def test_what_fails_on_one_way_through_a_loop():
    for src in ("n = 3\nwhile n != 1:\n    if n > 4: n = n // 2\n    else: n = 3 * n + X\nprint(n)",
                "n = 3\nwhile n != 1: n = n // 2 if n % 2 == 0 else 3 * n + X\nprint(n)",
                "dp = [[0] * 4 for _ in range(4)]\nfor i in range(3):\n    for a in 'xyz':\n        if a == 'x': dp[i + 1][0] = dp[i][0] + X\nprint(dp)",
                "x = 1\nfor i in range(9):\n    if i > 3: x = x + X\n    else: x = 2\nprint(x)"):
        assert pytypes.find(ast.parse(src.replace("X", "1"))) == [], src
        assert pytypes.find(ast.parse(src.replace("X", "'1'"))), src
    assert pytypes.find(ast.parse("x = []\nfor i in range(9):\n    if i > 3: x = x.add(i)\nprint(x)"))
    assert pytypes.find(ast.parse("x = 1\nfor i in range(9):\n    try: x = x + 'a'\n    except TypeError: x = 2\nprint(x)")) == []


def test_generic_classes_and_functions_in_a_class():
    body = ":\n    def __init__(self): self._xs = []\n    def push(self, x): self._xs.append(x); return self\nclass D(S[int]): pass\nprint(D().push(1).NAME)"
    heads = ["from typing import Generic, TypeVar\nV = TypeVar('V')\nclass S(Generic[V])"] + ["class S[V]"] * (sys.version_info >= (3, 12))
    for head in heads:
        assert pytypes.find(ast.parse(head + body.replace("NAME", "_xs"))) == []
        assert pytypes.find(ast.parse(head + body.replace("NAME", "_x")))
    src = "class A:\n    def f(self): return 1\n    def g(x): return x[0] + 1\n    h = [g]\nprint(A().f(), A.h[0]([1]))"
    assert pytypes.find(ast.parse(src)) == []


def test_enums_with_texts_and_the_get_of_an_empty_dict():
    head = "from enum import Enum, StrEnum, IntFlag, auto\nclass C(str, Enum):\n    A = 'a'\n    B = 'b'\n    def next(self):\n        xs = list(C); return xs[min(xs.index(self) + N, 1)]\n"
    good = "class F(IntFlag):\n    X = auto()\n    Y = auto()\nprint(C.A.upper(), C('a').next().value, [c.name for c in C], C.A == 'a', len(C.A), F.X | F.Y, ','.join([C.A]), C.A[0], 'x' + C.B)"
    assert pytypes.find(ast.parse(head.replace("N", "1") + good)) == []
    assert pytypes.find(ast.parse(head.replace("N", "1") + "C.X"))
    assert pytypes.find(ast.parse(head.replace("N", "'1'") + "print(C.A)"))
    count = "c = {}\nfor w in 'a b a'.split():\n    if len(w) < 9: c[w] = c.get(w) + 1\nprint(c)"
    assert pytypes.find(ast.parse(count)) and pytypes.find(ast.parse(count.replace("    if len(w) < 9: ", "    ")))
    for good in ("c = {}\nfor w in 'a b a'.split():\n    if w in c: c[w] = c.get(w) + 1\n    else: c[w] = 1",
                 "c = {}\nfor w in 'ab':\n    x = c.get(w)\n    if x: x += 1\n    else: x = 0\n    c[w] = x + 1",
                 "c = {}\ndef f(): return c.get('a') + 1\ndef g(): c['a'] = 1\ng()\nprint(f())",
                 "c = {}\ndef g(): c['a'] = 1\ng()\nprint(c.get('a') + 1)",
                 "c = {}\ndef g(d): d['a'] = 1\ng(c)\nprint(c.get('a') + 1)",
                 "import functools\nc = {}\nfunctools.update_wrapper(c, c)\nprint(c.get('a') + 1)"):
        assert pytypes.find(ast.parse(good)) == [], good
