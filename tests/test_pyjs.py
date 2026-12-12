"""Python programs as JavaScript (pyjs.py): what they print is what Python prints."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aleron import given, launch, pyjs, pywork

NODE = launch.find_node()
ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def ale(path, cwd, engine="js", **env):
    e = {**os.environ, "ALERON_ENGINE": engine, "ALERON_CACHE": str(cwd / "cache"), "PYTHONPATH": str(ROOT), **env}
    return subprocess.run([sys.executable, "-m", "aleron", "run", str(path)], capture_output=True, text=True, encoding="utf-8",
                          cwd=cwd, env=e, stdin=subprocess.DEVNULL, timeout=60)


def python(src, cwd):
    p = cwd / "p.py"
    p.write_text(ast.unparse(given.program(src)), encoding="utf-8")
    return subprocess.run([sys.executable, str(p)], capture_output=True, text=True, encoding="utf-8", cwd=cwd,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"}, stdin=subprocess.DEVNULL, timeout=60)


PROGRAMS = {
    "match": """
from dataclasses import dataclass
from enum import Enum
class Color(Enum):
    RED = 1
    GREEN = 2
@dataclass
class Num:
    v: int
@dataclass
class Add:
    l: object
    r: object
@dataclass
class Mul:
    l: object
    r: object
@dataclass
class Neg:
    x: object
def ev(e):
    match e:
        case Num(v):
            return v
        case Add(l, r):
            return ev(l) + ev(r)
        case Mul(l=Num(v=0)) | Mul(r=Num(v=0)):
            return 0
        case Mul(l, r):
            return ev(l) * ev(r)
        case Neg(x):
            return -ev(x)
        case _:
            raise ValueError("what")
def vm(code):
    st = []; pc = 0; n = 0; regs = {"a": 0}
    while pc < len(code):
        n += 1
        op, arg = code[pc]
        match op:
            case "push": st.append(arg)
            case "add":
                b = st.pop(); a = st.pop(); st.append((a + b) % 1000007)
            case "load" | "get": st.append(regs["a"])
            case "store": regs["a"] = st.pop()
            case "jlt":
                b = st.pop(); a = st.pop()
                if a < b:
                    pc = arg
                    continue
            case _: raise ValueError(op)
        pc += 1
    return regs["a"], n
def fb(i):
    match (i % 3, i % 5):
        case (0, 0): return "FizzBuzz"
        case (0, _): return "Fizz"
        case (_, 0): return "Buzz"
        case _: return str(i)
def cmd(s):
    match s.split():
        case []: return "none"
        case ["go", ("north" | "south") as d]: return f"going {d}"
        case ["go", d]: return f"cannot go {d}"
        case ["take", *things] if len(things) > 2: return f"too many {things}"
        case ["take", *things]: return f"took {things}"
        case [a, *mid, z]: return f"{a}..{mid}..{z}"
        case [x]: return f"only {x}"
def http(c):
    match c:
        case 200 | 201: return "ok"
        case n if 400 <= n < 500: return f"client {n}"
        case 500: return "server"
        case _: return "?"
def col(c):
    match c:
        case Color.RED: return "r"
        case Color.GREEN: return "g"
def js(d):
    match d:
        case {"type": "circle", "r": r}: return 3 * r * r
        case {"type": "rect", "w": w, "h": h}: return w * h
        case {}: return -1
def shape(p):
    match p:
        case (0, 0): return "o"
        case (x, 0): return f"x{x}"
        case (0, y): return f"y{y}"
        case (x, y) if x == y: return f"d{x}"
        case (x, y): return f"p{x},{y}"
t = 0
for i in range(300):
    t += ev(Add(Num(i), Mul(Num(i % 7), Neg(Add(Num(2), Num(i % 5))))))
print(t)
print(vm([("push", 0), ("store", None), ("load", None), ("push", 7), ("add", None), ("store", None), ("load", None), ("push", 7000), ("jlt", 2)]))
print([fb(i) for i in range(16)], sum(len(fb(i)) for i in range(1000)))
for s in ("", "go north", "go up", "take a b c", "take a", "q r s t", "hm"): print(cmd(s))
print([http(c) for c in (200, 201, 404, 500, 7)], [col(c) for c in Color])
print([js(d) for d in ({"type": "circle", "r": 2}, {"type": "rect", "w": 2, "h": 5}, {"k": 1})])
print([shape(p) for p in ((0, 0), (1, 0), (0, 2), (3, 3), (4, 5))])
""",
    "order": """
import math
def I(n): print("i", n); return n
def S(s): print("s", s); return s
def L(*x): print("l", len(x)); return list(x)
def shared(a, l=[]):
    l.append(a)
    return l
lst = [1, 2, 3, 4, 5, 6, 7, 8, 9]
x = 1
def setx(v):
    global x
    x = v
    return v
print(I(1) in L(1, 2), I(1) not in L(1), I(2) * L(3), {"a": 1}.get(S("a"), I(5)), S(",").join(["a", S("b")]), shared(1), shared(2))
lst[lst.pop() - 7] = lst.pop()
L(1, 2)[I(0)] = I(5)
print(lst, lst.pop(), lst, x in [setx(8), x], lst.pop() * [lst.pop()])
print((I(5) ^ I(300)).bit_length(), S("abc").removeprefix(S("a")), -(-2.5), 0 / -5, -(-x), math.hypot(1.2, 3.4), math.hypot(0.3, 95.1, 7.7))
def f(k):
    return [(w, k) for k, w in enumerate([str(q) for q in sorted([k, 3, k], key=str)], 1)]
print(f(7))
for _ in range(2):
    for a, b in [([], 1), ([], 2)]:
        a.append(b)
        print(a)
""",
    "once": """
import heapq, itertools
def v(x):
    print("v", x)
    return x
def s(x):
    print("s", x)
    return x
def a():
    print("a")
    return [1, 2, 3]
d = dict.fromkeys(["p", "q"], a())
d["p"].append(4)
print(d, dict.fromkeys(s("xy"), v(1)))
print(heapq.nlargest(v(2), a()), heapq.nsmallest(v(2), a()), heapq.nlargest(v(1), a(), key=lambda q: -q))
print(list(itertools.zip_longest(a(), [1], fillvalue=v(0))))
""",
    "shared": """
x = y = [1, 2, 3]
x *= 2
print(y)
x *= 0
y.append(5)
print(x)
z = [[1], [2]]
z[0] *= 3
print(z)
w = [1, 2, 3]
r = reversed(w)
w[0] = 4
print(list(r), list(r))
for q in reversed(w):
    w.pop()
    print(q)
for q in reversed(w):
    w.append(q)
print(w)
""",
    "dicts": """
a = {"x": 1}
b = a | {"y": 2}
a |= {(1, 2): 3}
print(a, b, a | b, "1".isalpha(), "日本".isalpha(), "日本1".isalnum(), ["日本ー。、１"], "é".isalpha())
try:
    int("x" * 300)
except ValueError as e:
    print(e)
""",
    "iterators": """
def gen(n):
    for i in range(n): yield i
h = gen(6)
for x in h:
    if x == 2: break
print(list(h))
h = (q for q in range(9))
print(any(x > 1 for x in h), 4 in h, next(h), list(h))
h = reversed([1, 2, 3])
print(list(h), list(h))
h = map(str, range(4))
for x in h: break
print(list(h))
h = reversed("abc")
for x in h:
    for y in h: print(x, y)
print(1e18 == 10 ** 18, [1e18] == [10 ** 18], 10 ** 18 != 1e18)
""",
    "names": """
class M:
    tag = "m"
    n = 0
    def get(self): self.n += 1; return self.n
c = M()
print(c.get() in [c.n, c.get()], [c.get(), c.n, c.get()])
def f(u, w=0): return [u, w]
G = 1
def bump(k):
    global G
    G += k
    return G
print(f(w=G, u=bump(2)), f(w=c.n, u=c.get()), f(w=bump(1), u=bump(1)), f(w=1, u=bump(3)))
from dataclasses import dataclass
@dataclass
class P:
    x: int
    y: int = 0
print(P(y=c.n, x=c.get()))
xs = [0] * 30
xs[bump(1)] = G
xs[c.get()] = c.n
d = {}
d[c.get()] = e = c.n
print(xs, d, e)
""",
    "numbers": """
a, b = 7, -3
print(a // b, a % b, -a // b, divmod(a, b), a / b, 2 ** 70, (2 ** 70) // 3, 2 ** 70 % 1000007, 1e16, 1e-7, 0.1 + 0.2, 5.0, -0.0)
print(round(2.5), round(3.5), round(2.675, 2), int("12"), int(-3.9), float("inf"), 10 ** 20, abs(-5), 3 & 6, 1 << 40, ~5, True + 1)
print(sum([0.1] * 10), max(3, 1), min([4, 2]), 7 == 7.0, 1 < 2 < 3, bin(10), hex(255), 1_000_000)
x = 1
for i in range(1, 30): x *= i
print(x, x // 10 ** 9, x % 97, len(str(x)))
""",
    "text": """
s = "Hello, World"
print(s[::-1], s[1:4], s.upper(), s.split(", "), s.find("o"), s.replace("l", "L"), s.count("l"), "a,b,,c".split(","), " x ".strip() + "|")
print(f"{3.14159:.2f} {42:05d} {'x':>5}|{'y':<5}|{'z':^5}| {1234567:,} {0.256:.1%} {255:x} {1e10:g} {7!r} {s!r:>20}")
print("%d %s %.3f %5s|" % (1, "a", 2.0, "b"), "{} {1} {0}".replace("{} ", "").format(1, 2), repr("it's"), [1.0, "a", None, True, (1,), {2}], {"k": [1]})
print("-".join(str(i) for i in range(5)), "abc" < "abd", "b" in "abc", ord("a"), chr(98), "ab" * 3, "x".join([]), "Title case".title())
for i, ch in enumerate("ab", 1): print(i, ch, end=" ")
print()
""",
    "containers": """
from collections import Counter, defaultdict, deque, namedtuple
d = {"a": 1, "b": 2}
d["c"] = 3
d.update(z=9) if False else None
print(d, list(d), d.get("q"), d.pop("a"), sorted(d.items(), key=lambda kv: -kv[1]), {v: k for k, v in d.items()}, "b" in d, len(d))
t = {(1, 2): "x", (3, 4): "y"}
print(t[(1, 2)], (3, 4) in t, [k[0] for k in t])
c = Counter("mississippi")
print(c.most_common(2), c["s"], c["zz"], sum(c.values()))
g = defaultdict(list)
for k, v in [("a", 1), ("b", 2), ("a", 3)]: g[k].append(v)
print(dict(g), g["nope"], len(g))
print(g, c, Counter(), Counter([1, 2, 2, 5, 5, 1.5]), defaultdict(int, {"a": 1}), [defaultdict(set)], f"{c}", str(g), g.copy())
q = deque([1, 2, 3], maxlen=3)
q.append(4); q.appendleft(0)
print(q, q[0], q.popleft(), list(q))
P = namedtuple("P", "x y")
p = P(1, y=2)
print(p, p.x + p.y, p._replace(x=5), p == (1, 2), p[0])
xs = [3, 1, 2]
xs.sort(); ys = sorted(xs, reverse=True); xs[1:2] = [7, 8]; xs.insert(0, 9); xs.remove(7)
print(xs, ys, xs[-1], xs[1:], [a * b for a, b in zip(xs, ys)], any(x > 8 for x in xs), [[0] * 2 for _ in range(2)], list(map(str, xs)))
a, *rest = xs
print(a, rest, {1, 2} | {3}, {1, 2} & {2}, {1} <= {1, 2}, sorted({3, 1}), tuple(xs), [1, 2] < [1, 3], (1, "a") == (1, "a"))
""",
    "classes": """
from dataclasses import dataclass, field
from enum import Enum
class Shape:
    count = 0
    def __init__(self, name): self.name = name; Shape.count += 1
    def area(self): return 0
    def __repr__(self): return f"{self.name}({self.area()})"
    def __lt__(self, o): return self.area() < o.area()
    def __eq__(self, o): return isinstance(o, Shape) and self.area() == o.area()
    @property
    def big(self): return self.area() > 5
    @staticmethod
    def unit(): return Square(1)
class Square(Shape):
    def __init__(self, n):
        super().__init__("square")
        self.n = n
    def area(self): return self.n ** 2
print(sorted([Square(3), Square(2)]), Square(2) == Square(2), Square(3).big, Shape.unit(), Shape.count, isinstance(Square(1), Shape))
@dataclass(order=True)
class Item:
    cost: int
    name: str = "thing"
    tags: list = field(default_factory=list)
print(Item(2), Item(1) < Item(2), Item(3, "a", [1]) == Item(3, "a", [1]), max([Item(1), Item(4)]))
class Color(Enum):
    RED = 1
    BLUE = 2
print(Color.RED, Color.BLUE.value, Color.RED.name, [c.name for c in Color], Color.RED is Color.RED)
""",
    "control": """
import functools, heapq, itertools
@functools.lru_cache(maxsize=None)
def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)
print(fib(90))
def gen(n):
    for i in range(n):
        yield i * i
    return
print(list(gen(4)), next(gen(2)), sum(gen(5)))
class Bad(Exception): pass
def risky(x):
    try:
        if x == 0: raise Bad("zero")
        if x == 1: return int("no")
        if x == 2: return [1][5]
        if x == 3: return {}["k"]
        return 10 // (x - 4)
    except Bad as e: return f"bad {e}"
    except (ValueError, IndexError): return "value"
    except KeyError as e: return f"key {e}"
    except ZeroDivisionError: return "div"
    finally: print("done", x, end="; ")
print([risky(i) for i in range(6)])
h = []
for x in [5, 1, 4]: heapq.heappush(h, (x, str(x)))
print(heapq.heappop(h), heapq.nsmallest(2, [3, 1, 2]), list(itertools.permutations([1, 2, 3], 2))[:3], list(itertools.accumulate([1, 2, 3])))
for a in range(3):
    if a == 5: break
else: print("no break")
n = 3
while n:
    n -= 1
    if n == 1: continue
def counter():
    k = 0
    def inc():
        nonlocal k
        k += 1
        return k
    return inc
f = counter(); f()
print(f(), (lambda *a: sum(a) * 2)(1, 2), [*range(2), *"ab"])
""",
    "random": """
import random
random.seed(42)
print(random.random(), random.randint(1, 100), random.choice("abcdef"), random.sample(range(20), 5), random.uniform(1, 2), random.gauss(0, 1))
xs = list(range(10)); random.shuffle(xs); print(xs)
r = random.Random(7)
print([r.randrange(1000) for _ in range(5)], r.choices([1, 2, 3], k=4))
""",
    "patterns": r"""
import re
print(re.findall(r"[a-z0-9]+", "ab1, c-d!"), re.sub(r"\s+", " ", "a  b\t c"), re.split(r"[,;] ?", "a, b;c"), bool(re.match(r"a+$", "aab")))
TOK = re.compile(r"\s*(?:(\d+\.?\d*)|(\w+)|(.))")
for m in TOK.finditer("x1 = 3.5*(y+2)"):
    num, name, op = m.groups()
    print(num or name or op, m.start(), m.end(), end=" | ")
k = re.search(r"(?P<key>\w+)=(?P<val>\d+)", "a b=12")
if k:
    print(k.group("key"), int(k.group(2)) + 1, k.group(0), k.span())
print(re.fullmatch(r"\d{2,3}", "1234") is None, re.sub(r"(\w)(\d)", r"\2\1", "a1b2"), re.sub(r"\d", lambda m: str(int(m.group()) * 2), "a1b7"))
""",
    "records": """
rows = [{"name": "ab"[i % 2] + str(i), "n": (7 * i) % 5, "xs": []} for i in range(6)]
for r in rows:
    r["xs"].append(r["n"] * 1.5)
    r["n"] += 1
rows.sort(key=lambda r: (-r["n"], r["name"]))
print([(r["name"], r["n"], r["xs"]) for r in rows], max(rows, key=lambda r: r["n"])["name"])
class Bad(Exception): pass
try:
    raise Bad("no", 3)
except Bad as e:
    print(e.args, e)
""",
    "sorting": """
import random
r = random.Random(4)
xs = [(r.randrange(5), "ab"[r.randrange(2)] + str(r.randrange(3)), r.random()) for _ in range(500)]
print(sorted(xs)[:3], sorted(xs, reverse=True)[:3], sorted(xs, key=lambda t: t[0], reverse=True)[:5])
print(sorted(xs, key=lambda t: (-t[0], t[1]))[:5], sorted(xs, key=lambda t: (t[0], t[1]), reverse=True)[:5])
ys = [((x[0], x[1]), x[2]) for x in xs]
print(sorted(ys)[:3], sorted(ys, key=lambda y: y[0])[:4])
zs = [[r.randrange(9)] * (1 + i % 2) for i in range(300)]
zs.sort()
print(zs[:7], sorted(zs, key=len, reverse=True)[:3])
""",
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_same_as_python(name, tmp_path):
    src = PROGRAMS[name]
    try:
        pyjs.generate(given.program(src))
    except pyjs.NoJs as ex:
        if sys.version_info[:2] != (3, 15) and str(ex) == "the order of a set":
            pytest.skip("the order of sets is known of Python 3.15 only: this program runs on Python")
        raise
    (tmp_path / "x.ale").write_text(src, encoding="utf-8")
    want, got = python(src, tmp_path), ale(tmp_path / "x.ale", tmp_path)
    assert want.returncode == 0, want.stderr
    assert (got.stdout, got.returncode) == (want.stdout, 0), got.stderr


@pytest.mark.parametrize("src, out", [
    ("d = {1: 2}\nk = d.keys()\nd[3] = 4\nprint(list(k))", "[1, 3]"),
    ("xs = [1]\ng = (x for x in xs)\nxs = []\nprint(list(g))", "[1]"),
    ("def g():\n    try: yield 1\n    finally: print('end')\nfor x in g(): break", "end"),
    ("from abc import ABC, abstractmethod\nclass A(ABC):\n    @abstractmethod\n    def f(self): ...\ntry: A()\nexcept TypeError: print('no')", "no"),
    ("class M:\n    @classmethod\n    def n(cls): return cls.__name__\nclass N(M): pass\nprint(M.n(), N.n())", "M N"),
    ("import time\nprint(time.time() > 1e9)", "True")])
def test_left_to_python(src, out, tmp_path):
    (tmp_path / "p.py").write_text(src, encoding="utf-8")
    p = ale("p.py", tmp_path)
    assert p.stdout.strip() == out, p.stdout + p.stderr


def test_gives_up(tmp_path):
    """An error that nobody catches: Python runs the program again, and shows the traceback; nothing is printed twice."""
    src = "import functools\n@functools.lru_cache\ndef f(n):\n    return 10 // n\nfor i in (2, 1, 0):\n    print(f(i))\n"
    pyjs.generate(ast.parse(src))
    (tmp_path / "x.ale").write_text(src, encoding="utf-8")
    for _ in range(2):
        got = ale(tmp_path / "x.ale", tmp_path)
        assert got.stdout == "5\n10\n" and got.returncode == 1 and "ZeroDivisionError" in got.stderr and got.stderr.startswith("x.ale:4 ")


def test_gives_up_late(tmp_path):
    """What was printed before is dropped from what Python prints."""
    src = ("import functools, time\n@functools.lru_cache\ndef f(n):\n    return 10 // n\nt = time.time()\nfor i in range(9000):\n"
           "    print('line', i)\nwhile time.time() - t < 2.3: pass\nfor i in range(9000):\n    print('more', i)\nprint(f(0))\n")
    (tmp_path / "x.ale").write_text(src, encoding="utf-8")
    got = ale(tmp_path / "x.ale", tmp_path)
    lines = got.stdout.splitlines()
    assert len(lines) == 18000 and lines[0] == "line 0" and lines[-1] == "more 8999" and "ZeroDivisionError" in got.stderr


@pytest.mark.parametrize("code", [0, 1, 3, 97, 98, 134])
def test_exit_codes(code, tmp_path):
    (tmp_path / "x.ale").write_text(f"import functools, sys\nf = functools.lru_cache(lambda x: x)\nprint(f(5))\nsys.exit({code})\n"
                                    "class A(Exception): pass\n", encoding="utf-8")
    got = ale(tmp_path / "x.ale", tmp_path)
    assert (got.stdout, got.returncode) == ("5\n", code)


def test_files(tmp_path):
    (tmp_path / "a.txt").write_text("1 2\n3 4\n", encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=1\n", encoding="utf-8")
    src = "import functools\nf = functools.lru_cache(lambda n: n)\nname = 'a.txt'\nwith open(name) as g:\n    print([sum(map(int, l.split())) for l in g])\n"
    (tmp_path / "x.ale").write_text(src, encoding="utf-8")
    assert ale(tmp_path / "x.ale", tmp_path).stdout == "[3, 7]\n"
    (tmp_path / "y.ale").write_text(src.replace("'a.txt'", "'.e' + 'nv'"), encoding="utf-8")
    got = ale(tmp_path / "y.ale", tmp_path)
    assert "KEY" not in got.stdout and got.returncode != 0
    (tmp_path / "z.ale").write_text(src.replace("'a.txt'", "'../' + 'b.txt'"), encoding="utf-8")
    (tmp_path.parent / "b.txt").write_text("9 9\n", encoding="utf-8")
    got = ale(tmp_path / "z.ale", tmp_path)
    assert "18" not in got.stdout or "AppData" in str(tmp_path)          # the temporary folder may be read


def test_slow_programs_move(tmp_path):
    """A program that took long in Python runs on Node.js the next time."""
    src = "import functools\nf = functools.partial(int, '5')\ndef g(n):\n    return sum(1 for _ in range(n))\nprint(g(3), g(int('6' + '0' * 7)) > 0)\n"
    src = src.replace("f = functools.partial(int, '5')\n", "@functools.lru_cache\n")
    (tmp_path / "x.ale").write_text(src, encoding="utf-8")
    assert not pywork.heavy(ast.parse(src))
    assert ale(tmp_path / "x.ale", tmp_path, "auto").stdout == "3 True\n"
    assert [p.name for p in (tmp_path / "cache").glob("*.slow")]
    assert (next((tmp_path / "cache").glob("*.slow"))).read_bytes()
    assert ale(tmp_path / "x.ale", tmp_path, "auto").stdout == "3 True\n"


@pytest.mark.parametrize("show", ["print(d)", "print(list(d))", "print(d.popitem())", "for x in s: print(x)", "print(max(d, key=d.get))"])
def test_the_order_of_a_set(show, tmp_path):
    """A set of ints has CPython's order, where it shows."""
    src = "s = {10, 3, 7, 100, 64, 33}\nd = {}\nfor x in s:\n    d[x] = d.get(x, 0) + 1\n"
    pyjs.generate(ast.parse(src + "print(len(d))\n"))
    if sys.version_info[:2] != (3, 15):
        with pytest.raises(pyjs.NoJs):
            pyjs.generate(ast.parse(src + show + "\n"))
        return
    js, _ = pyjs.generate(ast.parse(src + show + "\n"))
    assert "new OSet(" in js
    (tmp_path / "x.ale").write_text(src + show + "\n", encoding="utf-8")
    assert ale(tmp_path / "x.ale", tmp_path).stdout == python(src + show + "\n", tmp_path).stdout


@pytest.mark.skipif(sys.version_info[:2] != (3, 15), reason="the sets of CPython 3.15")
@pytest.mark.parametrize("val", ["r.randrange(-40, 40)", "r.randrange(10 ** 9) * 1000003", "(r.randrange(9), r.randrange(9))"])
def test_sets_like_cpython(val, tmp_path):
    src = f"""
import random
r = random.Random(7)
pool = [set({val} for _ in range(r.randrange(40))) for _ in range(4)]
for step in range(300):
    i, j, k = r.randrange(4), r.randrange(4), r.randrange(4)
    a, b = pool[i], pool[j]
    op = r.randrange(14)
    if op == 0: pool[k] = a | b
    elif op == 1: pool[k] = a & b
    elif op == 2: pool[k] = a - b
    elif op == 3: pool[k] = a ^ b
    elif op == 4: a |= b
    elif op == 5: a -= b
    elif op == 6: a &= b
    elif op == 7 and a: print(a.pop())
    elif op == 8: pool[k] = set(a)
    elif op == 9: pool[k] = {{x for x in a if r.randrange(3)}}
    elif op == 10: pool[k] = set({{x: 1 for x in b}})
    elif op == 11: pool[k] = set(list(a) + list(b))
    elif op == 12:
        for x in list(a)[:9]: a.discard(x)
    for _ in range(r.randrange(20)): a.add({val})
    print(step, op, list(pool[i]), pool[k])
"""
    js, _ = pyjs.generate(ast.parse(src))
    assert "new OSet(" in js
    (tmp_path / "x.ale").write_text(src, encoding="utf-8")
    assert ale(tmp_path / "x.ale", tmp_path, "js").stdout == python(src, tmp_path).stdout


def test_ints_and_infinity(tmp_path):
    src = "import math\nINF = float('inf')\nd = [0, INF, 3]\nd[1] = min(d[1], d[0] + 7)\nprint(d, sum(x for x in d if x < INF), max(d), pow(3, 10 ** 18 + 9, 2 ** 89 - 1))\n"
    pyjs.generate(ast.parse(src))
    (tmp_path / "x.ale").write_text(src, encoding="utf-8")
    assert ale(tmp_path / "x.ale", tmp_path).stdout == python(src, tmp_path).stdout


def test_a_py_file(tmp_path):
    """`aleron run x.py`: checked before it runs, and long loops run on Node.js."""
    f = tmp_path / "x.py"
    f.write_text("def f(a):\n    return a\nprint('started')\nprint(f(1, 2), jsn)\n", encoding="utf-8")
    r = ale(f, tmp_path, "auto")
    assert r.returncode == 1 and "started" not in r.stdout and "E0202" in r.stdout and "E0101" in r.stdout
    src = "from helper import twice\ndef f(n):\n    s = 0\n    for i in range(n):\n        s += i % 7\n    return s\nprint(f(3000000), twice(2))\n"
    (tmp_path / "helper.py").write_text("def twice(x):\n    return x * 2\n", encoding="utf-8")
    f.write_text(src, encoding="utf-8")
    assert ale(f, tmp_path, "auto").stdout.split() == ["8999994", "4"]
    assert ale(f, tmp_path, "auto").stdout.split() == ["8999994", "4"]
    (tmp_path / "helper.py").write_text("def twice(x):\n    return x * 30\n", encoding="utf-8")
    assert ale(f, tmp_path, "auto").stdout.split() == ["8999994", "60"]
    (tmp_path / "helper.py").write_text("import subprocess\ndef twice(x):\n    subprocess.run(['x'])\n    return x * 3\n", encoding="utf-8")
    r = ale(f, tmp_path, "auto")
    assert r.returncode == 1 and "E0702" in r.stdout
    f.write_text(src.replace("from helper import twice\n", "").replace(", twice(2)", ""), encoding="utf-8")
    assert ale(f, tmp_path, "auto").stdout == "8999994\n"
    if launch.find_node():
        assert next((tmp_path / "cache").glob("x-*.js"))


def test_a_crash_shows_the_program_only(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("import json\ndef f(x):\n    return 1 // x\nprint(json.dumps(f(len(''))))\n", encoding="utf-8")
    r = ale(f, tmp_path, "auto")
    assert r.returncode == 1 and r.stderr.replace("integer division or modulo by zero", "division by zero") == (  # (Python 3.13 and older)
        "x.py:3 ZeroDivisionError: division by zero\n  return 1 // x  # x=0\n  called at 4\n")


def test_a_program_that_is_quick_after_all(tmp_path, monkeypatch, capfd):
    """It looked long, and Node.js was done in no time: from then on Python runs it."""
    if launch.find_node() is None:
        pytest.skip("no node")
    monkeypatch.setenv("ALERON_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("ALERON_ENGINE", raising=False)
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "q.py"
    f.write_text("def f(n):\n    t = 0\n    for i in range(n):\n        for j in range(n):\n            t += i * j\n    return t\n"
                 "for n in [3, 5]:\n    print(f(n))\nx = 100000000\nwhile x > 99999990:\n    for k in range(1000):\n"
                 "        for m in range(5000):\n            break\n    x -= 10\n")
    assert pywork.heavy(ast.parse(f.read_text()))
    ran = []
    js = launch.run_js
    monkeypatch.setattr(launch, "run_js", lambda *a: ran.append(js(*a)) or ran[-1])
    monkeypatch.setattr(launch, "run_fenced", lambda *a: ran.append("py") or 0)
    assert [launch.run(str(f)) for _ in range(3)] == [0, 0, 0]
    assert ran == [launch.QUICK, "py", "py"]


@pytest.mark.parametrize("src, said", [
    ("x = 1\nyield x\n", "x.{}:2 E0001 'yield' outside function\n"),
    ("def f():\n    print(1\nf()\n", "x.{}:2 E0001 '(' was never closed\n"),
    ('import re\nprint(re.findall("\\d", "a1"))\n', "['1']\n")])
@pytest.mark.parametrize("kind", ["py", "ale"])
def test_syntax_errors_are_one_line(src, said, kind, tmp_path):
    f = tmp_path / f"x.{kind}"
    f.write_text(src, encoding="utf-8")
    for _ in range(2):
        r = ale(f, tmp_path, "auto")
        assert (r.stdout + r.stderr) == said.format(kind)
