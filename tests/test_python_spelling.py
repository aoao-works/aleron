"""Programs in plain Python that Aleron runs as they are: the output must be what Python prints."""
import subprocess
import sys

import pytest

from test_engines import both, needs_node

PROGRAMS = {
    "changed_arguments": """
def add(d, k, v):
    d[k] = d.get(k, 0) + v
def visit(g, n, seen, out):
    if n in seen: return
    seen.add(n)
    for m in g[n]: visit(g, m, seen, out)
    out.append(n)
balances = {}
add(balances, "a", 3)
add(balances, "b", 4)
add(balances, "a", 4)
print(balances)
g = {"a": ["b", "c"], "b": ["c"], "c": []}
seen = set()
out = []
visit(g, "a", seen, out)
print(out, len(seen))
def flip(grid, r, c):
    grid[r][c] = 1 - grid[r][c]
def twice(grid):
    flip(grid, 0, 1)
    flip(grid, 1, 0)
grid = [[0, 0], [0, 0]]
twice(grid)
print(grid)
flip(grid, 1, 1)
print(grid)
def drain(q, log):
    x = q.pop(0)
    log.append(x * 2)
    if x > 2: q.append(x - 2)
q, log = [1, 5, 2], []
while q: drain(q, log)
print(q, log)
memo = {}
def fib(n):
    if n < 2: return n
    if n in memo: return memo[n]
    v = fib(n - 1) + fib(n - 2)
    memo[n] = v
    return v
print(fib(60), len(memo))
stack = []
def push(x):
    stack.append(x)
    return len(stack)
print(push(5), push(6), stack)
groups = {"x": [1], "y": []}
def put(xs, v): xs.append(v)
put(groups["y"], 7)
put(groups["x"], 8)
print(groups)
def outer(words):
    counts = {}
    def note(w): counts[w] = counts.get(w, 0) + 1
    for w in words: note(w)
    return counts
print(outer(["a", "b", "a"]))
""",
    "shared_lists": """
a = [1]
b = a
b.append(2)
a[0] = 7
print(a, b, a == b)
c = list(a)
d = a.copy()
e = a[:]
c.append(3)
d.append(4)
e.append(5)
print(a, c, d, e)
a = a + [9]
print(a, b)
def add(xs, v):
    xs.append(v)
    return xs
z = add(b, 5)
z.append(6)
print(b, z)
def grow(xs):
    xs += [1]
    xs = xs + [100]
    xs.append(200)
    return len(xs)
print(grow(b), b)
grid = [[0] * 3 for _ in range(2)]
for row in grid:
    row[1] = 5
    row.append(4)
first = grid[0]
first[0] = 1
print(grid)
stock = {"x": [(2, 1.5), (3, 2.0)], "y": []}
lots = stock["x"]
n, p = lots[0]
lots[0] = (n - 1, p)
lots.pop(0)
stock["x"].insert(0, (9, 9.0))
stock["y"].append((1, 1.0))
stock["y"].clear()
print(stock)
last = stock["x"].pop(0)
print(last, stock)
d1 = {"a": 1}
d2 = d1
d2["b"] = 2
d3 = dict(d1)
d4 = d1.copy()
d3["c"] = 3
d4["d"] = 4
v = d1.pop("a")
w = d1.pop("zz", 0)
print(d1, d2, d3, d4, v, w)
d1.update({"q": 5})
del d2["b"]
print(d1, d2)
def keep(xs, all):
    xs.append(0)
    all.append(xs)
    xs.append(9)
every, one = [], [5]
keep(one, every)
print(one, every)
words = ["pear", "fig", "apple"]
same = words
words.sort(key=len)
print(same)
words.reverse()
same.remove("fig")
print(words)
same.extend(["x"])
del words[0]
x = words.pop(1)
print(same, x)
by = {}
for w in ["ab", "ac", "b"]:
    by.setdefault(w[0], []).append(w)
hold = by["a"]
by["a"].append("az")
by["a"].sort(reverse=True)
by["a"] += ["end"]
print(by, hold)
s1 = {1, 2}
s2 = s1
s2.add(3)
s1.discard(1)
print(len(s1), len(s2), 3 in s1)
q = [1, 2, 3]
while q:
    h = q.pop(0)
    if h == 2: q.append(7)
    print(h, q)
""",
    "loop_variable_again": """
w = "start"
for w in ["a", "b"]: print(w)
print(w)
def total(x):
    n = 0
    for x in [x, x + 1]: n += x
    return n + x
print(total(3))
i = 10
for i, c in enumerate("ab"): print(i, c)
print(i)
for c in "xy":
    for i in range(2): pass
print(i)
""",
    "last_item": """
def merge(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out
print(merge([(5, 6), (1, 3), (2, 4)]))
rows = []
for n in range(3):
    if len(rows) > 0: print(rows[-1]["n"], rows[0]["n"])
    rows.append({"n": n})
""",
    "numbers": """
print(7 / 2, 7 // 2, -7 // 2, 7 % 3, 2 ** 10, 7 * 1.5, 1 + 0.5, 3 < 3.5, 2 == 2.0, abs(-3))
print(round(2.567, 2), round(2.5), round(3.5), round(3.7), int(3.7), max(1, 2.5), float("inf") > 1.0, 1 / 3)
total = 0.0
for n in [1, 2, 3]: total += n
print(total, total / 3, [1.0, 2.5], 1e20, 0.1 + 0.2, 2.0)
n = 3
if n % 2: print("odd")
""",
    "strings": """
s = "  Hello, World  "
print(s.strip(), "|" + s.lstrip() + "|", "|" + s.rstrip() + "|", s.lower().title(), "xxabxx".strip("x"), "a\\n".rstrip("\\n"))
print("ab".ljust(5) + "|", "ab".rjust(5), "ab".center(7) + "|", "abc".center(6) + "|", "7".zfill(3), "-7".zfill(4), "ab".rjust(4, "."))
print("a=b=c".split("=", 1), "a,b,,c".split(","), " a  b ".split(), "banana".count("an"), "banana".rfind("an"), "k: v".partition(": "))
print("abc".isalnum(), "a b".isalnum(), " ".isspace(), "AB".isupper(), "ab".islower(), "hELLO".capitalize())
print("prefix_x".removeprefix("prefix_"), "x.py".removesuffix(".py"), "x.py".removesuffix(".js"))
w = 6
print(f"{'ab':<{w}}|{'ab':>{w}}|{'ab':^6}|{1234567:,}|{0.5:.0%}|{3:+d}|{3.14159:8.2f}|{42:05d}|{1234.5:,.2f}")
print("x" in ("x", "y"), "q" not in ("x", "y"), ["a", "it's"], ("b", 1), True, {"k": 1.0}, sorted("hello"))
print("a", "b", sep="-")
print(*[1, 2, 3])
print(*["x", "y"], sep=", ")
""",
    "lists": """
xs = [3, 1, 2]
xs.sort()
ys = xs.copy()
ys.append(9)
ys.insert(1, 7)
ys.remove(9)
ys.extend([4, 5])
print(xs, ys, ys.index(7), ys.count(3), list(reversed(xs)), sum(xs), list(range(3)), list(range(2, 8, 3)))
print(max(xs, default=0), min([], default=5) if False else 5, max(["b", "a"]), min([(2, 1), (1, 9)]), max([(1, "z"), (1, "a")]))
for i, x in enumerate(["a", "b"], 1): print(i, x)
for i, x in enumerate(["a", "b"], start=5): print(i, x)
print(any(x > 2 for x in xs), all(x > 2 for x in xs), [x for x in xs if x % 2], max(4, 7, 5))
a, b = [1, 2], [3, 4]
print(a + b, [0] * 3, a == [1, 2], xs[-1], xs[1:], xs[:-1], xs[::-1])
grid = [[0] * 3 for _ in range(2)]
grid[1][2] = 5
print(grid, len(grid[0]))
""",
    "dicts": """
d = {}
for w in "b a b c a b".split():
    d[w] = d.get(w, 0) + 1
groups = {}
for w in ["apple", "avocado", "bean"]:
    groups.setdefault(w[0], []).append(w)
by = {}
for k, v in [("x", 1), ("y", 2), ("x", 3)]:
    if k not in by:
        by[k] = []
    by[k].append(v)
d.setdefault("z", 0)
print(d, groups, by, max(d, key=d.get), max(d, key=lambda k: d[k]), sorted(d), sorted(d, key=lambda k: (-d[k], k)))
print(list(d.keys()), list(d.values()), sum(d.values()), len(d), "q" in d, max(d.values()))
del d["z"]
d.update({"new": 9})
for k, v in sorted(d.items(), key=lambda kv: -kv[1]): print(k, v)
sums = {}
for k, v in [("a", 1.5), ("a", 2), ("b", 1)]:
    sums[k] = sums.get(k, 0) + v
print({k: v / 2 for k, v in sums.items()})
""",
    "sets": """
seen = set()
out = []
for x in [3, 1, 3, 2, 1]:
    if x in seen: continue
    seen.add(x)
    out.append(x)
seen.discard(3)
names = {"a", "b", "a"}
print(out, len(seen), 3 in seen, len(names), "a" in names, sorted(set([5, 5, 4])), len({x % 2 for x in out}))
for x in sorted(names): print(x)
""",
    "functions": """
LIMIT = 3
TABLE = [i * i for i in range(5)]
rates = {"a": 2.0, "b": 0.5}

def scale(name, x=1):
    return rates[name] * x + TABLE[2]

def twice(name): return scale(name, 2) * 2

def count(n):
    def odd(k): return k % 2 == 1
    def step(total, k):
        if odd(k): return total + k * LIMIT
        return total
    total = 0
    for k in range(n): total = step(total, k)
    return total

def fact(n: int) -> int:
    if n <= 1:
        return 1
    return n * fact(n - 1)

def main():
    print(scale("a"), scale("b", 4), twice("a"), count(6), fact(6))

if __name__ == "__main__":
    main()
""",
    "main_called": """
def main():
    print("main")

main()
""",
    "reads_latest": """
k = 1
def f(x): return x + k
print(f(1))
k = 10
print(f(1))
""",
}


@needs_node
@pytest.mark.parametrize("name", list(PROGRAMS))
def test_python_programs(name, tmp_path):
    src = PROGRAMS[name]
    (tmp_path / "x.py").write_text(src, encoding="utf-8")
    want = subprocess.run([sys.executable, str(tmp_path / "x.py")], capture_output=True, text=True, encoding="utf-8",
                          env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    assert want.returncode == 0, want.stderr
    assert both(src, tmp_path) == want.stdout


@needs_node
def test_match_on_literals_and_tuples(tmp_path):
    assert both("""def kind(c):
    match c:
        case "a": "first"
        case "b": "second"
        case _:
            x = c.upper()
            "other " + x
for c in ["a", "b", "c"]: print(kind(c))
def f(): ok((1, "q"))
match f():
    ok((k, s)): print(k, s)
    err(e): print(e)
""", tmp_path) == "first\nsecond\nother C\n1 q\n"


@pytest.mark.parametrize("src, code", [
    ("total = 0\ndef add(n): total += n\nadd(1)\n", "E0101"),                # Python: UnboundLocalError
    ("print(f(1))\nk = 1\ndef f(x): x + k\n", "E0101"),                     # k does not exist yet
])
def test_outside_variables_do_not_change(src, code):
    from aleron.compiler import analyze
    assert code in [d.code for d in analyze(src).diags]


@needs_node
def test_a_fn_keeps_value_semantics(tmp_path):
    """In a `fn` every variable owns its value; only a `def` shares it."""
    assert both("""fn grow(xs) {
  var ys = xs
  ys = push(ys, 9)
  ys
}
fn main() {
  var a = [1]
  let b = a
  a = push(a, 2)
  let c = grow(a)
  print(a, b, c)
}
""", tmp_path) == "[1, 2] [1] [1, 2, 9]\n"


def test_parameters_of_a_fn_stay_the_callers():
    from aleron.compiler import analyze
    src = "fn put(xs, v) {\n  xs[0] = v\n}\nfn main() {\n  put([1], 3)\n}\n"
    assert "E0502" in [d.code for d in analyze(src).diags]


def test_test_data_put_into_a_list_by_a_fn_is_still_test_data():
    from aleron.compiler import analyze
    src = """model Net = Linear(2 -> 2)
def load(path):
    d = read_csv(path, cols=3, header=True)?
    ok((d[:, :2], cast(d[:, 2], i64)))
def note(accs, a): accs.append(a)
x, y = load("train.csv")?
xt, yt = load("test.csv")?
m = Net(seed=0)
opt = adam(m, lr=0.1)
best = -1.0
accs = []
for e in range(5):
    step(opt, cross_entropy(m(x), y))
    note(accs, accuracy(m(xt), yt))
    if accs[-1] > best: best = accs[-1]
print(best)
"""
    assert "E0603" in [d.code for d in analyze(src).diags]
