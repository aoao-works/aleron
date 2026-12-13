"""Python as it is written elsewhere: Aleron takes it and prints what Python prints."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aleron import plain
from aleron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = [
    r'''
def rank(w): return (len(w), w)
print(sorted(["bb", "a", "ccc"], key=rank), sorted(["bb", "a"], key=len), max(["x", "yyy"], key=len))
''',
    r'''
LIMIT = 3
class Box:
    def __init__(self, n):
        self.n = n
    def big(self):
        return self.n > LIMIT
print(Box(5).big(), Box(2).big())
''',
    r'''
a, *rest = [1, 2, 3]
print(a, rest)
first, *mid, last = "a b c d".split()
print(first, mid, last)
''',
    r'''
print("%s is %d years, %.2f" % ("Ann", 3, 2.5))
print("{} and {:>5}".format("a", 3))
''',
    r'''
def gen(n):
    for i in range(n):
        yield i * i
print(list(gen(4)), sum(gen(5)))
for x in gen(3): print(x)
''',
    r'''
xs = list(range(10))
print(xs[::2], xs[::-1], xs[1:8:3], "hello"[::-1])
''',
    r'''
f = lambda x: x * 2
ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b}
print(f(4), ops["+"](1, 2), ops["-"](5, 2))
''',
    r'''
class P:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __repr__(self):
        return f"P({self.x}, {self.y})"
    def __eq__(self, o):
        return self.x == o.x and self.y == o.y
print(P(1, 2), P(1, 2) == P(1, 2))
''',
    r'''
class A:
    def name(self): return "a"
    def hi(self): return "hi " + self.name()
class B(A):
    def name(self): return "b"
print(A().hi(), B().hi())
''',
    r'''
with open("out.txt", "w") as f:
    f.write("a\n")
with open("out.txt", "a") as f:
    f.write("b\n")
print(open("out.txt").read().split())
''',
    r'''
from itertools import groupby, combinations, permutations, product, accumulate, chain
print(list(combinations([1,2,3], 2)), len(list(permutations([1,2,3]))), list(product([1,2],[3,4])))
print(list(accumulate([1,2,3])), list(chain([1],[2,3])))
for k, g in groupby([1,1,2]): print(k, list(g))
''',
    r'''
from functools import lru_cache, reduce
@lru_cache(maxsize=None)
def fib(n):
    return n if n < 2 else fib(n-1) + fib(n-2)
print(fib(50), reduce(lambda a, b: a * b, [1,2,3,4]))
''',
    r'''
from collections import deque, Counter, OrderedDict, namedtuple
q = deque([1,2,3], maxlen=2)
print(list(q), Counter("abca").most_common(1))
Pt = namedtuple("Pt", "x y")
p = Pt(1, 2)
print(p.x + p.y)
''',
    r'''
import sys
def main():
    data = {}
    for k, v in [("a", 1), ("b", 2), ("a", 3)]:
        data.setdefault(k, []).append(v)
    print(data)
    if not data:
        sys.exit(1)
    return 0
if __name__ == "__main__":
    sys.exit(main())
''',
    r'''
import datetime
d = datetime.date(2024, 2, 28) + datetime.timedelta(days=2)
print(d, d.weekday())
''',
    r'''
from datetime import datetime
t = datetime.strptime("2024-01-02 03:04", "%Y-%m-%d %H:%M")
print(t.hour, t.strftime("%d/%m"))
''',
    r'''
import json
d = json.loads('{"a": [1, 2], "b": "x"}')
print(d["a"][1], json.dumps({"k": 1}))
''',
    r'''
x = 5
while (n := x - 1) > 2:
    x = n
print(x)
''',
    r'''
m = [[0] * 3 for _ in range(2)]
m[1][2] = 5
print(m, [list(r) for r in zip(*m)], sum(map(sum, m)))
''',
    r'''
s = {1, 2} | {3}
s.add(4); s.discard(1)
print(sorted(s), s & {2, 9}, 2 in s, s - {2}, {1} <= {1, 2})
''',
    r'''
d = {"a": 1}
for k in list(d): del d[k]
d.update(x=1) if False else d.update({"x": 1})
print(d, d.pop("x", 0), {**d, "z": 2}, [*range(3), 9])
''',
    r'''
from enum import Enum
class Color(Enum):
    RED = 1
    BLUE = 2
print(Color.RED.name, Color.BLUE.value, Color.RED == Color.RED)
''',
    r'''
def f(a, b=2, *args, key=None):
    return a + b + sum(args)
print(f(1), f(1, 2, 3, 4), f(1, key="x"))
''',
    r'''
match ("go", 3):
    case ("go", n): print("go", n)
    case _: print("other")
''',
    r'''
from decimal import Decimal, ROUND_HALF_UP
print((Decimal("1.005") * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP), Decimal("0.1") + Decimal("0.2"))
''',
    r'''
from fractions import Fraction
f = Fraction(1, 3) + Fraction(1, 6)
print(f, f.numerator, float(f))
''',
    r'''
print("a,b".partition(","), "x".center(5, "*"), "abc".translate(str.maketrans("ab", "xy")), ord("a"), chr(98), bin(5), hex(255), int("ff", 16), "Ab".swapcase(), "a b".title())
print(round(2.5), round(3.14159, 2), abs(-3), pow(2, 10), 7 % -3, -7 // 2, 2 ** -1, 1e6, 10 / 4)
print(any(x > 2 for x in [1, 3]), all([]), min(3, 1), max([1, 2], default=0), sum([0.1] * 3))
''',
    r'''
nums = [3, 1, 2]
nums.sort(reverse=True)
nums.insert(0, 9); nums.extend([7]); nums.remove(1)
print(nums, nums.index(3), nums.count(9), nums[-1], nums[:2], sorted(nums, key=lambda v: -v))
print(*nums, sep=", ")
print(f"{3.14159:8.3f}|{'a':^5}|{1234567:,}|{0.256:.1%}|{5:03d}|{nums!r}")
''',
    r'''
def add(x: int, acc: list[int] | None = None) -> list[int]:
    if acc is None:
        acc = []
    acc.append(x)
    return acc
print(add(1), add(2, [0]))
''',
    r'''
class Stack:
    size = 0
    def __init__(self): self.items = []
    def push(self, x): self.items.append(x)
    def __len__(self): return len(self.items)
    @property
    def top(self): return self.items[-1]
    @staticmethod
    def make(): return Stack()
s = Stack.make(); s.push(3); print(len(s), s.top)
''',
    r'''
import sys
for line in sys.stdin:
    print(line.strip())
print("no input", file=sys.stderr)
''',
    r'''
x = 3
assert x > 2, "small"
del x
print("ok" if not [] else "no", None or "dflt", 1 if True else 0)
''',
    r'''
import string, math
print(string.ascii_lowercase[:3], math.inf > 1, math.isqrt(17), math.gcd(12, 18), math.ceil(1.2), math.hypot(3, 4), math.log2(8))
''',
    r'''
def outer():
    total = 0
    def add(n):
        nonlocal total
        total += n
        return total
    for i in range(3): add(i)
    return total
print(outer())
''',
    r'''
from typing import NamedTuple
class Emp(NamedTuple):
    name: str
    pay: float = 1.0
e = Emp("a")
print(e.name, e.pay)
''',
    r'''
import heapq
h = []
for p, n in [(3, "c"), (1, "a"), (2, "b")]: heapq.heappush(h, (p, n))
print([heapq.heappop(h)[1] for _ in range(3)], heapq.nsmallest(2, [5, 1, 4]))
''',
    r'''
text = """line one
line two
"""
for i, ln in enumerate(text.splitlines(), start=1): print(i, ln)
print(text.strip().upper().replace("ONE", "1").find("1"), "a-b".rsplit("-", 1), "x".join(["1", "2"]), "abc".startswith(("a", "z")), "7".isdigit(), "7".zfill(3))
''',
    r'''
class InsufficientFunds(Exception):
    pass


class Account:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance
        self.history = []

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))

    def withdraw(self, amount):
        if amount > self.balance:
            raise InsufficientFunds(f"{self.owner} has {self.balance}, needs {amount}")
        self.balance -= amount
        self.history.append(("withdraw", amount))


def transfer(src, dst, amount):
    src.withdraw(amount)
    dst.deposit(amount)


accounts = {}
for line in ["open ann 100", "open bob 20", "move ann bob 30", "move bob ann 500", "put bob -5", "move cat ann 1", "bad"]:
    parts = line.split()
    try:
        cmd = parts[0]
        if cmd == "open":
            accounts[parts[1]] = Account(parts[1], int(parts[2]))
        elif cmd == "move":
            transfer(accounts[parts[1]], accounts[parts[2]], int(parts[3]))
        elif cmd == "put":
            accounts[parts[1]].deposit(int(parts[2]))
        else:
            raise ValueError(f"unknown command {cmd!r}")
    except InsufficientFunds as e:
        print("refused:", e)
    except (ValueError, IndexError) as e:
        print("error:", e)
    except KeyError as e:
        print("no account", e)
for name, acc in accounts.items():
    print(name, acc.balance, acc.history)
''',
    r'''
class ParseError(Exception):
    pass


class Parser:
    def __init__(self, text):
        self.text = text
        self.pos = 0

    def peek(self):
        while self.pos < len(self.text) and self.text[self.pos] == " ":
            self.pos += 1
        return self.text[self.pos] if self.pos < len(self.text) else None

    def number(self):
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos].isdigit():
            self.pos += 1
        if start == self.pos:
            raise ParseError(f"number expected at {start}")
        return int(self.text[start:self.pos])

    def factor(self):
        c = self.peek()
        if c == "(":
            self.pos += 1
            v = self.expr()
            if self.peek() != ")":
                raise ParseError("missing )")
            self.pos += 1
            return v
        if c == "-":
            self.pos += 1
            return -self.factor()
        if c is None:
            raise ParseError("unexpected end")
        return self.number()

    def term(self):
        v = self.factor()
        while self.peek() in ("*", "/"):
            op = self.peek()
            self.pos += 1
            w = self.factor()
            if op == "*":
                v *= w
            else:
                v //= w
        return v

    def expr(self):
        v = self.term()
        while self.peek() in ("+", "-"):
            op = self.text[self.pos]
            self.pos += 1
            w = self.term()
            v = v + w if op == "+" else v - w
        return v


def evaluate(text):
    p = Parser(text)
    v = p.expr()
    if p.peek() is not None:
        raise ParseError(f"extra input at {p.pos}")
    return v


for t in ["1 + 2 * 3", "(1+2)*3", "-4 / 2", "2 +", "1 2", "7 / 0"]:
    try:
        print(t, "=", evaluate(t))
    except ParseError as e:
        print(t, "-> error:", e)
    except ZeroDivisionError:
        print(t, "-> division by zero")
''',
    r'''
import heapq
from collections import defaultdict, deque

edges = [("a", "b", 4), ("a", "c", 1), ("c", "b", 2), ("b", "d", 5), ("c", "d", 8)]
graph = defaultdict(list)
for u, v, w in edges:
    graph[u].append((v, w))
    graph[v].append((u, w))


def dijkstra(graph, start):
    dist = {start: 0}
    prev = {}
    heap = [(0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def path(prev, start, goal):
    out = [goal]
    while out[-1] != start:
        if out[-1] not in prev:
            return None
        out.append(prev[out[-1]])
    return out[::-1]


def bfs(graph, start):
    seen = {start}
    queue = deque([start])
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v, _ in sorted(graph[u]):
            if v not in seen:
                seen.add(v)
                queue.append(v)
    return order


dist, prev = dijkstra(graph, "a")
for node in sorted(dist):
    print(node, dist[node], "-".join(path(prev, "a", node)))
print(path(prev, "a", "z"))
print(bfs(graph, "a"))
''',
    r'''
import json
from collections import defaultdict, Counter, deque
from dataclasses import dataclass, field


@dataclass
class Item:
    name: str
    qty: int = 0
    tags: list = field(default_factory=list)


class Inventory:
    """Holds items."""

    def __init__(self):
        self.items = {}
        self.log = []

    def add(self, name, qty):
        if name not in self.items:
            self.items[name] = Item(name)
        self.items[name].qty += qty
        self.log.append(f"add {name} {qty}")

    def remove(self, name, qty):
        if name not in self.items:
            raise KeyError(name)
        item = self.items[name]
        if item.qty < qty:
            raise ValueError(f"not enough {name}: {item.qty} < {qty}")
        item.qty -= qty
        self.log.append(f"remove {name} {qty}")

    def total(self):
        return sum(i.qty for i in self.items.values())


def main():
    inv = Inventory()
    inv.add("bolt", 10)
    inv.add("nut", 5)
    inv.add("bolt", 3)
    try:
        inv.remove("nut", 7)
    except ValueError as e:
        print("error:", e)
    try:
        inv.remove("gear", 1)
    except KeyError:
        print("no gear")
    for name, item in sorted(inv.items.items()):
        print(f"{name:<6}{item.qty:>4}")
    print(inv.total(), len(inv.log))


if __name__ == "__main__":
    main()
''',
    r'''
def transpose(m):
    return [list(row) for row in zip(*m)]


def mul(a, b):
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(r, c)) for c in bt] for r in a]


def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def power(m, k):
    result = identity(len(m))
    while k:
        if k & 1:
            result = mul(result, m)
        m = mul(m, m)
        k >>= 1
    return result


a = [[1, 1], [1, 0]]
print(power(a, 10))
print(transpose([[1, 2, 3], [4, 5, 6]]))
grid = [[0] * 3 for _ in range(2)]
grid[1][2] = 5
for row in grid:
    print(" ".join(map(str, row)))
rot = [list(r) for r in zip(*grid[::-1])]
print(rot)
''',
    r'''
import math
import sys


def sieve(n):
    flags = [True] * (n + 1)
    flags[0] = flags[1] = False
    for i in range(2, int(math.sqrt(n)) + 1):
        if flags[i]:
            for j in range(i * i, n + 1, i):
                flags[j] = False
    return [i for i, f in enumerate(flags) if f]


def factors(n):
    out = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1
    if n > 1:
        out.append(n)
    return out


def main():
    ps = sieve(100000)
    print(len(ps), ps[:5], ps[-1])
    for n in (360, 97, 1001):
        f = factors(n)
        print(n, "=", " x ".join(str(x) for x in f))
    for n in range(20, 30):
        for p in ps:
            if p * p > n:
                print(n, "prime")
                break
            if n % p == 0:
                break
    total = sum(ps)
    print(total)
    print(*ps[:4], sep=", ")
    sys.exit(0)


if __name__ == "__main__":
    main()
''',
    r'''
class Robot:
    DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]

    def __init__(self, x=0, y=0):
        self.x = x
        self.y = y
        self.d = 0
        self.seen = {(x, y)}

    def step(self, cmd):
        if cmd == "L":
            self.d = (self.d - 1) % 4
        elif cmd == "R":
            self.d = (self.d + 1) % 4
        else:
            dx, dy = self.DIRS[self.d]
            self.x += dx
            self.y += dy
            self.seen.add((self.x, self.y))

    def run(self, program):
        for c in program:
            self.step(c)
        return self


class Node:
    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None

    def insert(self, value):
        if value < self.value:
            if self.left is None:
                self.left = Node(value)
            else:
                self.left.insert(value)
        else:
            if self.right is None:
                self.right = Node(value)
            else:
                self.right.insert(value)


def inorder(node):
    if node is None:
        return []
    return inorder(node.left) + [node.value] + inorder(node.right)


r = Robot()
r.run("FFRFFLLF")
print(r.x, r.y, len(r.seen))
root = Node(5)
for v in [3, 8, 1, 4, 9]:
    root.insert(v)
print(inorder(root))
''',
    r'''
from typing import List, Optional, Tuple


def merge(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def first_gap(spans: List[Tuple[int, int]], need: int) -> Optional[int]:
    t = 0
    for s, e in merge(spans):
        if s - t >= need:
            return t
        t = e
    return None


def fmt(m: int) -> str:
    h, mm = divmod(m, 60)
    return f"{h:02d}:{mm:02d}"


spans = [(60, 90), (0, 30), (80, 120), (200, 230)]
print([f"{fmt(a)}-{fmt(b)}" for a, b in merge(spans)])
gap = first_gap(spans, 40)
print(fmt(gap) if gap is not None else "none")
print(first_gap([(0, 10)], 5) is None)
memo = {}


def fib(n):
    if n in memo:
        return memo[n]
    if n < 2:
        return n
    memo[n] = fib(n - 1) + fib(n - 2)
    return memo[n]


print(fib(50), len(memo))
''',
    r'''
import string


def caesar(s, k):
    out = []
    for ch in s:
        if ch in string.ascii_lowercase:
            out.append(chr((ord(ch) - ord("a") + k) % 26 + ord("a")))
        elif ch.isupper():
            out.append(chr((ord(ch) - 65 + k) % 26 + 65))
        else:
            out.append(ch)
    return "".join(out)


def rle(s):
    if not s:
        return ""
    out, prev, n = "", s[0], 1
    for ch in s[1:]:
        if ch == prev:
            n += 1
        else:
            out += f"{prev}{n}"
            prev, n = ch, 1
    return out + f"{prev}{n}"


def is_palindrome(s):
    t = [c.lower() for c in s if c.isalnum()]
    return t == t[::-1]


msg = "Hello, World"
enc = caesar(msg, 3)
print(enc, caesar(enc, -3) == msg)
print(rle("aaabbc"), repr(rle("")))
print(is_palindrome("A man, a plan, a canal: Panama"))
for left, right in [("id", "name"), ("1", "x")]:
    print(f"|{left:^6}|{right:>6}|")
print("-" * 10)
print("a,b,,c".split(","), "x=1".partition("="))
vowels = {c: msg.lower().count(c) for c in "aeiou"}
print({k: v for k, v in vowels.items() if v})
print(sorted(vowels, key=lambda c: (-vowels[c], c)))
''',
    r'''
from collections import Counter
import re

TEXT = """The quick brown fox jumps over the lazy dog.
The dog barks; the fox runs away. Quick, quick!"""


def words(text):
    return re.findall(r"[a-z]+", text.lower())


counts = Counter(words(TEXT))
for word, n in counts.most_common(3):
    print(word, n)
longest = max(counts, key=len)
print("longest:", longest)
by_len = {}
for w in counts:
    by_len.setdefault(len(w), []).append(w)
for n in sorted(by_len, reverse=True):
    print(n, sorted(by_len[n]))
''',
]


def run(args, cwd, text=""):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(ROOT)}
    p = subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                       input=text)
    return p.returncode, p.stdout, p.stderr


@pytest.mark.parametrize("k", range(len(PROGRAMS)))
def test_program(k, tmp_path):
    (tmp_path / "x.py").write_text(PROGRAMS[k], encoding="utf-8")
    (tmp_path / "x.ale").write_text(PROGRAMS[k], encoding="utf-8")
    rc, out, err = run(["x.py"], tmp_path)
    got = run(["-m", "aleron", "run", "x.ale"], tmp_path)
    assert got[:2] == (rc, out), got


def errors(src):
    r = analyze(src)
    return [d.code for d in r.diags], r.beyond is not None


BEYOND = "def gen():\n    yield 1\n"         # Python that Aleron does not know: plain.py checks the program


@pytest.mark.parametrize("src, code", [
    ("print(totl)", "E0101"),
    ("total = 1\ndef f():\n    return totl\nprint(f())", "E0101"),
    ("def f(a, b): return a\nprint(f(1))", "E0202"),
    ("def f(a, b=1): return a\nprint(f(1, 2, 3))", "E0202"),
    ("def f(a, *, k): return a\nprint(f(1, j=2))", "E0202"),
    ("class C:\n    def __init__(self, n):\n        self.n = n\n    def get(self):\n        return self.m\nprint(C(1).get())", "E0101"),
    ("class C:\n    def __init__(self, n):\n        self.n = n\nprint(C())", "E0202"),
    ("def f():\n    x = 1\n    return 2\nprint(f())", "W0108"),
    ("import subprocess\nsubprocess.run(['x'])", "E0702"),
    ("import os\nprint(os.environ)", "E0704"),
    ("print(open('../secret.txt').read())", "E0705"),
    ("print(eval('1'))", "E0701"),
])
def test_what_is_checked_beyond(src, code):
    assert errors(BEYOND + src) == ([code], True)


@pytest.mark.parametrize("src", [
    "def f(*a, **k): return g(*a)\ndef g(x): return x\nprint(f(1), [x for x in gen()])",
    "def f(x):\n    def h(): return x + y\n    y = 2\n    return h()\nprint(f(1))",
    "def f():\n    global n\n    n = 1\nf()\nprint(n)",
    "try:\n    pass\nexcept ValueError as e:\n    print(e)",
    "from math import *\nprint(sqrt(4))",
    "class A:\n    x = 1\n    def f(self): return self.x + self.g()\n    def g(self, y=2): return y\nprint(A().f())",
    "print((lambda q: q + 1)(2), {k: v for k, v in [(1, 2)]}, __name__)",
])
def test_right_programs_beyond(src):
    assert errors(BEYOND + src) == ([], True)


def test_python_errors_stay_errors():
    assert errors("def f(:\n    yield 1\n")[0] == ["E0001"]
    assert errors("x = read_csv('a.csv', cols=2)\nfor y in gen(): yield y\n")[1] is False       # an Aleron program
    assert errors("x = 1 + 'a'\n") == (["E0201"], False)
    codes, _ = errors("def f(n): f(n - 1)\nprint(f(1))")
    assert codes == ["E0201"]


def test_errors_that_python_has_not():
    """Where Aleron's own types say no and Python would say yes, Python is right."""
    assert errors("r = None\nfor s in range(3):\n    if s == 2:\n        r = (s, s + 1)\nprint('step %d repeats %d' % r)\n") == ([], True)
    src = "def score(xs):\n    ys = sorted(xs)\n    if ys[0] == 1:\n        return (7,) + tuple(ys)\n    return (8, ys[0])\nprint(max(score([1, 2]), score([3, 4])))\n"
    assert errors(src) == ([], True)
    assert errors("x = int() + 1\nprint(x)\n") == ([], True)
    # what a function gives without `return` is Aleron's: never run as Python
    assert errors("def f(x): x * 2\ny = int() + f(3)\nprint(y)\n")[1] is False


def test_modules_without_import(tmp_path):
    assert errors("o = json.loads('[1]')\nprint(o[0] + 1)\n") == ([], True)
    assert errors("print(read_csv('a.csv'), json.dumps(1))\n")[1] is False          # an Aleron program
    assert errors(BEYOND + "print(datetime.now() + timedelta(days=1), StringIO().getvalue(), sqrt(2), date(2024, 1, 1), bisect([1], 2))\n") == ([], True)
    assert errors(BEYOND + "print(datetime.date(2024, 1, 1) + datetime.timedelta(days=1), bisect.bisect([1], 2), time.time())\n") == ([], True)
    assert errors(BEYOND + "print(os.environ)\n") == (["E0704"], True)


def test_sets_as_python_has_them():
    assert errors("xs = {3, 1, 2}\nprint(xs)\n") == ([], True)
    assert errors("xs = {3, 1, 2}\nprint(xs + 1)\n")[0] == ["E0201"]


@pytest.mark.parametrize("src, code", [
    ('rows = [{"name": "a", "age": 3}]\nfor r in rows:\n    print(r["aeg"])\n', "E0301"),
    ('rows = [{"name": "a", "age": 3}]\nfor r in rows:\n    print(r["age"] + "x")\n', "E0201"),
    ("from datetime import datetime\nprint(datetime.strptime('%Y', '2024'))\n", "E0301"),
    ("import colections\n", "E0101"), ("import sys\nsys.stdout.write()\n", "E0202"),
    ("import json\nxs = [1]\nprint(xs - json.loads('1'))\n", "E0201"), ("xs = [1]\nprint(list(map(xs, str)))\n", "E0201"),
    ('rows = [{"s": "1"}]\nbest = None\nfor r in rows:\n    if best is None or r["s"] > float(best["s"]):\n        best = r\n', "E0201"),
    ("import statistics\nd = [1, 2]\nprint(statistics.mean(d))\nprint(sum(d) / d)\n", "E0201"),
])
def test_found_in_python(src, code):
    assert errors(BEYOND + src) == ([code], True)


@pytest.mark.parametrize("src", [
    'rows = [{"name": "b", "age": 3}, dict(name="a", age=1)]\nrows.sort(key=lambda r: r["age"])\nrows.sort(key=lambda r: (r["name"], r["age"]))\n',
    'p = {}\np["a"] = 1\np["b"] = "x"\nfor k in p:\n    print(sorted([p[k]]))\nprint(p["a"] + 1)\n',
    'es = {"k": ["v", 1, 2]}\nprint(min(es, key=lambda k: es[k][1]), ",".join([es["k"][0]]))\n',
    'd = {"a": 1}\ntry:\n    print(d["zz"])\nexcept KeyError:\n    print("no")\n',
    "try:\n    import nosuch\nexcept ImportError:\n    nosuch = None\n",
])
def test_not_wrong_in_python(src):
    assert errors(BEYOND + src) == ([], True)


@pytest.mark.parametrize("src, code", [
    # strings that only Aleron fills in: a mistake in it is told, the program does not run as Python instead
    ('def lcs(a, b):\n    n = 0\n    for j in range(b): n += 1\n    return n\nprint("lcs={lcs([1, 2], [3])}")\n', "E02"),
    # a name that never gets a first value
    ('struct P: x: Float\ndef f(xs):\n    for b in xs:\n        for o in xs: ax += o.x\n        print(ax)\nf([P(1.0)])\n', "E0101"),
])
def test_told_before_it_runs(src, code):
    r = analyze(src, "x.ale")
    assert [d for d in r.diags if d.severity == "error" and d.code.startswith(code)]


def test_names_of_their_own():
    src = "struct P: x: Int\ndef f(xs):\n    for b in xs:\n        row = [row for row in b]\n    print(row, P(1).x)\nf([[1], [2, 3]])\n"
    assert analyze(src, "x.ale").ok


EARLY = """
def f(xs):
    for seg in xs:
        s = seg + s
    while i < 3:
        i = 2
    return s
f([1])
"""
LEAK = "def f(rows):\n    for open in rows:\n        print(ch)\n    return [ch for ch in rows]\nf('ab')\n"
UNSET = "class A:\n    def go(self):\n        self.n += 1\nA().go()\n"
ODD = """
import json
def f(v):
    if isinstance(dict, v):
        v[0].append()
    return v[1].split(0)
f(json.loads("[]"))
s = {"hits": 0}
s["misses"] += 1
"""


@pytest.mark.parametrize("src, want", [(EARLY, [4, 5]), (LEAK, [3]), (UNSET, [3]), (ODD, [4, 5, 6, 9])])
def test_more_mistakes(src, want):
    assert sorted({d.line for d in plain.check(src, None, imports_all=True) if d.severity == "error"}) == want


KEYS = """caches = {}
for name in "ab":
    caches[name] = {"hits": 0, "misses": 0, "left": 3}
for c in caches.values():
    c["left"] -= 1
    c["hits"] += 1
    c["mises"] += 1
"""


@pytest.mark.parametrize("src, want", [(KEYS, [7]), (KEYS.replace("mises", "misses"), []), (KEYS + "print('mises' in c)", [])])
def test_a_key_that_nothing_puts_in(src, want):
    test_more_mistakes(src, want)


@pytest.mark.parametrize("src", [
    "def f(xs):\n    for x in xs:\n        if x > 2:\n            t = t + 1\n        else:\n            t = 0\n    return t\nprint(f([1, 3]))\n",
    "x = [ch for ch in 'ab']\ny = {ch: 1 for ch in x}\nprint(x, y, [i for i in range(3)], sum(i for i in y.values()))\n",
    "def f():\n    def g(): return h()\n    def h(): return 2\n    return g()\nprint(f())\n",
    "class A:\n    n = 0\n    def go(self):\n        self.n += 1\nA().go()\n",
    "def f(v, t):\n    return isinstance(v, t)\nprint(f(1, int), isinstance(int, type))\n",
])
def test_no_mistakes(src):
    assert not [d for d in plain.check(src, None, imports_all=True) if d.severity == "error"]


def test_a_last_line_without_return(tmp_path, capfd, monkeypatch):
    src = "class A:\n    def __len__(self): return 5\ndef safe(q, c):\n    q != c\nprint(safe(1, 2), len(A()))\n"
    assert [(d.line, d.code) for d in analyze(src).diags] == [(4, "E0201")]
    assert [(d.line, d.code) for d in plain.check(src, None, imports_all=True)] == [(4, "E0201")]
    assert not plain.check(src.replace("print(safe(1, 2), len(A()))", "safe(1, 2)"), None, imports_all=True)


@pytest.mark.parametrize("engine", ["py", "js"])
def test_only_aleron_reads_it_like_this(tmp_path, capfd, monkeypatch, engine):
    """A program that is Python to look at, and whose loops Aleron's JavaScript has no form of."""
    monkeypatch.setenv("ALERON_ENGINE", engine)
    monkeypatch.setenv("ALERON_CACHE", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "q.ale").write_text("""
def safe(queens, c):
    row = len(queens)
    all(q != c and abs(q - c) != row - r for r, q in enumerate(queens))

def solve(n, queens):
    if len(queens) == n: return 1
    sum(solve(n, queens + [c]) for c in range(n) if safe(queens, c))

print("solutions={solve(6, [])}")
""", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "q.ale"], capture_output=True, text=True, cwd=tmp_path,
                       env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.stdout == "solutions=4\n", r.stderr


@pytest.mark.parametrize("engine", ["py", "js"])
def test_braces_of_a_pattern(tmp_path, engine):
    (tmp_path / "q.ale").write_text(r'''import re
m = re.match(r"^(\d{4})-(\d{2,})$", "2026-10")
year = int(m.group(1))
print("year {year}", re.sub("a{2,3}", "b", "aaaab"), r"{year}")
''', encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "q.ale"], capture_output=True, text=True, cwd=tmp_path,
                       env={**os.environ, "PYTHONPATH": str(ROOT), "ALERON_ENGINE": engine, "ALERON_CACHE": str(tmp_path / "c")})
    assert r.stdout == "year 2026 bab {year}\n", r.stderr


KINDS = r'''import datetime, re
for line in open("a.txt"):
    parts = line.split()
    if parts == 3:
        print("x")
    if parts[0] == 3:
        print("y")
    if len(parts) == "3":
        print("z")
    m = re.match(r"(\d+)-(\d+)", line)
    a, b = m.groups()
    print(datetime.datetime(2020, 1, 1, int(a), b))
    print(datetime.date(2020, 1, b))

class T:
    def accept(self, kind):
        pass
    def go(self):
        if self.accept("x"):
            return 1
def f(e):
    if e[0] == "num":
        return e["1"]
    return e[2]
print(f((1, 2)), T().go())
d = {"hits": 0, 0: 0}
print(d)
'''
TEXTS = r'''import datetime, re
P = re.compile(r"(\d+)-(\d+)")
for line in open("a.txt"):
    m = P.match(line)
    if not m:
        continue
    x = m.group(1)
    print(x + 1)
    a, b = m.groups()
    print(a + 1)
    print(datetime.date(2020, 1, b))
for k, v in re.findall(r"(a)(b)", "ab"):
    print(k + 1)
print(re.findall(r"(a)", "ab")[0] + 1)
for m in P.finditer("1-2"):
    print(m.group(2) * 2 - 1, m["x"] - 1)
'''


@pytest.mark.parametrize("src, want", [(KINDS, [4, 6, 8, 12, 13, 19, 22, 24]), (TEXTS, [8, 10, 11, 13, 14, 16])])
def test_kinds_that_do_not_go_together(src, want):
    test_more_mistakes(src, want)


@pytest.mark.parametrize("src", [r'''def h(c):
    if c is None:
        return 1
    return len(c)
def h2(c):
    if not isinstance(c, str):
        raise TypeError("no")
    return len(c)
def h3(c):
    if not isinstance(c, str):
        raise TypeError("no")
    if not (len(c) == 1 and c.isascii()):
        raise ValueError(c)
    return 1
print(h(None), h(""), h2(None), h3(None))
''', r'''q = ("a",) * 2
print("%s%s" % q, q[1])
r = range(5, 9)
print(r.stop - 1, r.start)
from pathlib import Path
def f(p):
    return Path(p).parts[1], Path(p).suffixes[0], Path(p).parents[2]
print(f("a/b"))
def g(x, n=None):
    has = n is not None
    if has:
        return n.foo()
    if x > 3:
        return n.bar()
    if n is None:
        return 0
    return 1
print(g(1), g(9))

import argparse
def h(kind):
    if kind == "a":
        w = 1
    elif kind == "b":
        w = 2
    else:
        argparse.ArgumentParser().error(kind)
    return w
def k(xs):
    for x in xs:
        if x:
            v = x
            break
    else:
        raise ValueError(xs)
    return v
print(h("a"), k([1]))
class Mixin:
    def show(self):
        return self.name
class Made(Mixin):
    def __init__(self):
        self.name = "n"
print(Made().show())
'''])
def test_nothing_is_wrong_here(src):
    test_no_mistakes(src)


def test_a_name_that_a_comprehension_gives(tmp_path):
    from aleron import plain
    src = "print([k for k in range(5) if (j := k * k) > 3], j)\n"
    assert [d.msg for d in plain.check(src, "x.py")] == []


def test_aleron_has_no_say_in_the_kinds_of_a_pytorch_program(tmp_path):
    from aleron.cli import main
    f = tmp_path / "a.py"
    f.write_text("import torch, torch.nn as nn, torch.nn.functional as F\ntorch.manual_seed(0)\nX = torch.randn(256, 8); w = torch.randn(8, 1)\n"
                 "y = (X @ w).squeeze(1)\nm = nn.Linear(8, 1)\nprint(F.mse_loss(m(X).squeeze(1), y).item() > 0)\n", encoding="utf-8")
    assert main(["check", str(f)]) == 0
    f.write_text("import torch\nX = torch.randn(256, 8)\nprint(X.reshape(3, 5))\n", encoding="utf-8")
    assert main(["check", str(f)]) == 1


def test_loops_that_never_end():
    def lines(src):
        return [d.line for d in plain.check(src, None, imports_all=True) if d.code == "E0104"]
    for src in ("def f(n):\n    s, i = 0, 0\n    while i < n:\n        s += i\n    return s\nprint(f(3))\n",
                "x = 1\na, b = 1, 5\nwhile a < b:\n    c = a * b\n    if c > 3:\n        continue\n    print(c)\n",
                "xs = [1]\nk = 0\nwhile k < len([1]) and k < 5:\n    for x in xs:\n        break\n".replace("len([1])", "4")):
        assert lines(src) == [3], src
    for src in ("i = 0\nwhile i < 3:\n    i += 1\n", "i, q = 0, [1]\nwhile i < len(q):\n    q.pop()\n", "i = 0\nwhile i < 3:\n    break\n",
                "a, b = 1, 5\nwhile a < b:\n    step()\n", "a, b = 1, 5\nwhile a < b:\n    raise ValueError\n", "while True:\n    print(1)\n",
                "i = 0\ndef up():\n    global i\n    i += 1\nwhile i < 3:\n    print(i)\n", "a = 1\nb = 3\nwhile a < b:\n    for a in range(5):\n        print(a)\n",
                "import time\nt = [0]\nn = 3\nwhile t[0] < n:\n    t[0] += 1\n", "a, b = 1, 5\nwhile (a := a + 1) < b:\n    print(a)\n",
                "a, b = 1, 5\nwhile a < b:\n    try:\n        print(a)\n    finally:\n        a += 1\n", "done = False\nwhile not done:\n    print(1)\n",
                "a, b = 1, 5\nwhile a < b:\n    pass\n", "x = [3]\nwhile len(x) < 5:\n    x.append(1)\n", "x = [3]\nwhile len(x) < 5:\n    x += [1]\n"):
        assert lines(src) == [], src
