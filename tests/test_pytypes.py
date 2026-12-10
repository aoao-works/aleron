"""pytypes.py: mistakes of type in a Python program, found by following it with kinds of values."""
import ast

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
