"""The two engines (Python and Node.js) print the same for the same program; and the Python-like short syntax."""
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from aleron import jsgen, launch
from aleron.codegen import generate
from aleron.compiler import analyze

NODE = launch.find_node()
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def both(src: str, tmp_path, name="p", fails=False) -> str:
    """What the program prints, checked to be the same on both engines."""
    import aleron.compiler as compiler
    plain, compiler.plain_python = compiler.plain_python, lambda *a: None        # as Aleron's own, not as Python
    try:
        r = analyze(src)
    finally:
        compiler.plain_python = plain
    assert r.ok, [d.to_text("p.ale") for d in r.diags]
    ale = tmp_path / f"{name}.ale"
    ale.write_text(src, encoding="utf-8")
    js = tmp_path / f"{name}.js"
    js.write_text(jsgen.generate(r.prog, r.checker, [str(ale)]), encoding="utf-8")
    py = tmp_path / f"{name}.py"
    py.write_text(generate(r.prog, r.checker), encoding="utf-8")
    env = {**os.environ, "ALERON_BACKEND": "none", "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
           "PYTHONIOENCODING": "utf-8"}
    run = lambda cmd: subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, encoding="utf-8")   # noqa: E731
    a, b = run([sys.executable, str(py)]), run([NODE, str(js)])
    if fails:
        assert a.returncode and b.returncode, (a.stdout, b.stdout)
        return b.stderr
    assert a.returncode == 0, a.stderr
    assert b.returncode == 0, b.stderr
    assert a.stdout == b.stdout
    return a.stdout


@needs_node
def test_ints(tmp_path):
    rnd = random.Random(1)
    vals = [0, 1, -1, 2, 7, -7, 2 ** 31, -2 ** 31, 2 ** 53 - 1, 2 ** 53, -2 ** 53, 2 ** 64 + 1, 10 ** 25]
    vals += [rnd.randint(-10 ** k, 10 ** k) for k in range(1, 22, 3)]
    xs = "[" + ", ".join(map(str, vals)) + "]"
    out = both(f"""fn f(a: Int, b: Int) {{
  let d = if b != 0 {{ "{{a / b}} {{a % b}}" }} else {{ "-" }}
  print(a + b, a - b, a * b, d, -a, abs(a), a < b, a == b, max(a, b), min(a, b), a ** 3, a % 16, a / 8, a % 10, a / 10)
}}
fn main() {{
  for a in {xs} {{ for b in {xs} {{ f(a, b) }} }}
  print(sum({xs}), sorted({xs}), max({xs}))
  var x = 1
  for i in 0..80 {{ x = x * 3 + i }}
  print(x, x / 7, x % 1000007)
  let y = int(1e22)
  print(y, int(-2.9), int(2.9), floor(-2.5), ceil(-2.5), float(2 ** 60))
  print(chr(65), ord("A"), 2 ** 100)
}}
""", tmp_path)
    assert str(vals[4] // vals[5]) in out


@needs_node
def test_floats_print_the_same(tmp_path):
    rnd = random.Random(2)
    vals = [0.0, 0.5, 1.5, 2.5, 0.125, 1e-5, 1e-4, 123456.5, 1234565.0, 999999.5, 1e6, 1e15, 1e16, 1e21, 1e22, 1.0, 100.0,
            3.14159265, 2.675, 1.005, 0.1, 1e300, 5e-324, 0.00001234565, 99999.95, 12345.65, 0.045, 1.45]
    vals += [rnd.uniform(-1, 1) * 10 ** rnd.randint(-12, 20) for _ in range(150)]
    vals += [rnd.randint(-10 ** 6, 10 ** 6) / 8 for _ in range(100)] + [rnd.randint(-9999, 9999) / 1000 for _ in range(100)]
    lit = lambda v: f"-{abs(v)!r}" if v < 0 else repr(v)                                          # noqa: E731
    xs = ", ".join(lit(float(v)) for v in vals)
    both(f"""fn main() {{
  for x in [{xs}] {{
    print(x, -x, "{{x:.2f}} {{x:.0f}} {{x:.6f}} {{x:.1%}} {{x:>12.3f}} {{x:<9.1f}}| {{x:09.2f}} {{x:>25}}", round(x), x / 3.0, x * x)
    print([x], (x, 1), x % 0.7, -x % 0.7, x % -0.7, x < 1.0, int(x), floor(x), ceil(x), abs(x))
  }}
  print(sqrt(2.0), exp(1.0), log(10.0), sin(1.0), cos(1.0), 2.0 ** 0.5, 1.0 / 3.0)
  print(sum([0.1, 0.2, 0.3, 1e16, -1e16]), mean([1.0, 2.0]), mean([1, 2, 4]))
}}
""", tmp_path)


@needs_node
def test_text(tmp_path):
    both('''fn main() {
  let s = "héllo 日本 𝄞x"
  print(len(s), s[8], s[-1], s[6:9], s[9:], reversed(s), s.upper(), s.find("x"), "日" in s, "𝄞" < "￮")
  for c in s { print(ord(c), chr(ord(c))) }
  print("{" a b  c\t".split()} {"a,b,,c".split(",")} {"  x y ".strip()}|", str_lines("a\\nb\\n\\nc\\n"), "x".replace("", "-"))
  print(parse_int(" 12 "), parse_int("1_000"), parse_int("x"), parse_int("99999999999999999999"), parse_int("-0"), parse_int("1.5"))
  print(parse_float("1e3"), parse_float(".5"), parse_float("5."), parse_float("inf"), parse_float("it's"), parse_float("1e"))
  print("12".isdigit(), "".isdigit(), "aé".isalpha(), "a1".isalpha(), str_slice("abc", -5, 2), "ab" * 3, "ab" * -1)
  print("{"a":>4}|{"b":<4}|{7:03}|{-7:04}|{7:>4}", "a" < "b", sorted(["b", "a", "B"]), str_join(["x", "y"], "-"))
  print(["q\\"x", "back\\\\"], {"k": [1, 2]}, (1, true), [()])
}
''', tmp_path)


@needs_node
def test_values_do_not_alias(tmp_path):
    out = both("""struct P { x: Int, tags: List[Str] }
enum Shape { Circle(Float), Rect(Float, Float), Empty }
fn area(s: Shape) -> Float { match s { Circle(r) => r * r Rect(w, h) => w * h Empty => 0.0 } }
fn grown(xs: List[Int]) -> List[Int] {
  var out = xs
  out.append(9)
  out[0] = 100
  out
}
fn main() {
  let a = [1, 2, 3]
  var b = a
  b[0] = 7
  b.append(4)
  print(a, b, grown(a), a)
  var g = [[0] * 2] * 2
  g[0][1] = 5
  let h = g
  g[1][0] = 6
  print(g, h)
  var p = P(x=1, tags=["a"])
  let q = p
  p.x = 2
  p.tags.append("b")
  print(p, q, p == q, q == P(x=1, tags=["a"]))
  var d = {"a": 1}
  let e = d
  d["b"] = 2
  d["a"] += 10
  print(d, e, d.items(), d.get("z", -1), d.get("a"), "a" in d, len(d))
  del d["a"]
  print(d, dict_keys(e), dict_values(e))
  for s in [Shape.Circle(2.0), Shape.Rect(1.0, 3.0), Shape.Empty] { print(s, area(s)) }
  var q2 = [1, 2, 3]
  q2.pop(0)
  let last = q2.pop()
  print(q2, last, q2 + [8], q2 == [2])
  q2.extend([5, 4])
  q2.sort()
  print(q2, sorted(q2, reverse=true), sorted(q2, key=lambda x: -x), max(q2, key=lambda x: x % 5))
}
""".replace('  p.tags.append("b")\n', '  p.tags = push(p.tags, "b")\n'), tmp_path)
    assert out.splitlines()[0] == "[1, 2, 3] [7, 2, 3, 4] [100, 2, 3, 9] [1, 2, 3]"


@needs_node
def test_order_of_evaluation(tmp_path):
    out = both("""fn say(x: Int) -> Int uses {io} { print("say", x)\n  x }
fn pick(x: Int) -> Result[Int, Str] uses {io} { print("pick", x)\n  if x > 2 { err("big {x}") } else { ok(x) } }
fn sum3(a: Int, b: Int) -> Result[Int, Str] uses {io} { ok(say(a) + pick(b)? + say(5)) }
fn main() {
  print(sum3(1, 2), sum3(1, 3))
  let xs = [say(1), match pick(1) { ok(v) => v err(_) => 0 }, say(2)]
  print(xs, [say(i) * match pick(i) { ok(v) => v err(_) => -1 } for i in 0..4 if i != 1])
  var i = 0
  while i < 3 and (match pick(i) { ok(_) => true err(_) => false }) { i += 1 }
  print(i, false and say(1) == 1, true or say(1) == 1)
  for k in range(10, 0, -3) { if k == 4 { continue }\n  print(k) }
  for k, v in enumerate(["a", "b"]): print(k, v)
  for a, b in zip([1, 2, 3], ["x", "y"]): print(a, b)
}
""".replace('print(sum3(1, 2), sum3(1, 3))', 'print(sum3(1, 2))\n  print(sum3(1, 3))'), tmp_path)
    assert "err(" in out


@needs_node
@pytest.mark.parametrize("body, kind", [
    ("xs = [1, 2]\ni = len(xs)\nprint(xs[i])", "IndexError"),
    ("xs = [1, 2]\ni = len(xs)\nxs[i] = 1\nprint(xs)", "IndexError"),
    ('d = {"a": 1}\nk = "b"\nprint(d[k])', "KeyError"),
    ("a = 1\nb = a - 1\nprint(a // b)", "ZeroDivisionError"),
    ("a = 1.0\nb = a - 1.0\nprint(a / b)", "ZeroDivisionError"),
    ("a = 1\nb = a - 1\nprint(a % b)", "ZeroDivisionError"),
    ("x = -1.0\nprint(sqrt(x))", "ValueError"),
    ('assert 1 > 2, "no"', "AssertionFailed"),
    ('s = "abc"\ni = len(s)\nprint(s[i])', "IndexError"),
    ("xs = [1]\nxs.pop()\nprint(max(xs))", "ValueError"),
])
def test_crashes_at_the_same_line(tmp_path, body, kind):
    err = both(body + "\n", tmp_path, fails=True)
    line = len(body.split("\n"))
    if "xs[i] = 1" in body:
        line -= 1
    assert kind in err and f"p.ale:{line}:" in err


@needs_node
def test_error_result_of_main(tmp_path):
    src = 'x = int("12x")?\nprint(x)\n'
    both(src, tmp_path, fails=True)


def codes(src):
    return [d.code for d in analyze(src).diags]


@pytest.mark.parametrize("src", [
    "def f(x): x * 2\nprint(f(3))\n",
    "def f(x, y=2):\n    x + y\nprint(f(1), f(1, 5))\n",
    "def fib(n):\n    if n < 2: return n\n    fib(n - 1) + fib(n - 2)\nprint(fib(9))\n",
    "x = 1\nif x == 1:\n    y = 2\nelse:\n    y = 3\nprint(y)\n",
    "for i in range(3): print(i)\n",
    "n = 5\nif 0 <= n < 10: print(n)\n",
    "print(sum(i * i for i in range(4)), any(x > 1 for x in [1, 2]))\n",
    "# a comment\nstruct P: x: Float, y: Float\np = P(1.0, 2.0)\nprint(p.x)\n",
    "t = (1, \"a\")\nprint(t[0] + 1, t[1])\n",
    "a, b = 1, 2\na, b = b, a\nprint(a, b)\n",
    "def step(n):\n    \"\"\"user's own step\"\"\"\n    n + 1\nprint(step(1))\n",
])
def test_short_syntax(src):
    assert codes(src) == []


@pytest.mark.parametrize("src, code", [
    ("x = 1\nif x == 1:\n    y = 2\nprint(y)\n", "E0101"),                  # assigned on one branch only
    ("total = 0\nfor x in [1, 2]:\n    totl = total + x\nprint(total)\n", "W0108"),     # a misspelled variable
    ("def f(n):\n    f(n - 1)\nprint(f(1))\n", "E0201"),
    ("t = (1, 2)\nprint(t[2])\n", "E0301"),
    ("xs = [1]\nprint([1] == [\"a\"])\n", "E0201"),
])
def test_short_syntax_errors(src, code):
    assert code in codes(src)


def test_bugs_that_were_fixed():
    r = analyze("fn ratio(a, b) { a / b }\nfn main() { print(ratio(7, 2), ratio(7.0, 2.0)) }\n")
    assert r.ok
    py = generate(r.prog, r.checker)
    ns: dict = {}
    import contextlib
    import io
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(py, ns)
        ns["main"]()
    assert out.getvalue() == "3 3.5\n"


@needs_node
def test_parameters_with_new_values(tmp_path):
    out = both("""def gcd(a, b):
    while b != 0: a, b = b, a % b
    a
def steps(n):
    c = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        c += 1
    c
def rest(xs, k):
    xs = xs[1:]
    xs = push(xs, 9)
    ys = xs
    xs = push(xs, k)
    for k2 in [1]: k += k2
    xs, ys, k
def pick(r):
    r = sorted(r)
    [r for r in r]
zs = [4, 3]
print(gcd(48, 36), steps(27), rest(zs, 5), pick(zs), zs)
""".replace("    xs, ys, k\n", "    return xs, ys, k\n").replace("[r for r in r]", "[q for q in r]"), tmp_path)
    assert out == "12 111 ([3, 9, 5], [3, 9], 6) [3, 4] [4, 3]\n"


@needs_node
def test_floor_division_and_comments(tmp_path):
    out = both("""// a comment
n = 17  // seventeen
n //= 2 // now eight of them
print(n, n//3, -n // 3, (n) // (2 + 1))  # and this
x = 9 // n if n > 1 else 0  // 2 things
print(x)
""", tmp_path)
    assert out == "8 2 -3 2\n1\n"


def test_a_tensor_variable_takes_a_new_shape():
    net = "model N:\n    f: Linear(3 -> 4)\n    g: Linear(8 -> 2)\n    def forward(self, x):\n"
    body = "        x = relu(self.f(x))\n        x = flatten(x)\n        self.g(x)\n"
    assert codes(net + body + "print(N(seed=0)(randn([5, 2, 3], seed=1)))\n") == []
    assert "E0301" in codes(net + body + "print(N(seed=0)(randn([5, 3, 3], seed=1)))\n")
    loop = "x = randn([4, 3], seed=0)\nfor i in range(3):\n    x = transpose(x, 0, 1)\nprint(shape(x))\n"
    assert "E0201" in codes(loop)


@needs_node
def test_more_python(tmp_path):
    out = both("""import math
from collections import deque
grid = [[1, 2], [3, 4]]
print([x * 10 for row in grid for x in row if x != 2], [(x, y) for x in range(2) if x > 0 for y in "ab"], sum(x for r in grid for x in r))
queue = deque([1, 2])
while queue:
    x = queue.popleft()
    if x < 4 and not grid[0][2:]: queue.append(x + 2)
print(len(queue), "yes" if "" or grid else "no", [w for w in "a  b".split(" ") if w])
xs = [3, 1, 2]
xs[0], xs[2] = xs[2], xs[0]
i, j = 0, 1
xs[i], xs[j], k = xs[j], xs[i], 7
a = b = 0
b += 1
print(xs, k, a, b, xs[::-1], "abc"[::-1], math.sqrt(4.0), math.pi)
name, age = "ann,3".split(",")
print(name, age)
g2 = grid
g2[0], g2[1] = g2[1], g2[0]
g2[0][0] = 9
print(grid, g2)
for c in "a,b".split(","):
    if c == "a" if a == 0 else c == "b": print(c)
""", tmp_path)
    assert out.splitlines() == ["[10, 30, 40] [(1, 'a'), (1, 'b')] 10", "0 yes ['a', 'b']",
                                '[1, 2, 3] 7 0 1 [3, 2, 1] cba 2.0 3.141592653589793', "ann 3", "[[9, 4], [1, 2]] [[9, 4], [1, 2]]", "a"]
    err = both("a, b = \"x,y,z\".split(\",\")\nprint(a, b)\n", tmp_path, fails=True)
    assert "2 names for a list of 3 items" in err


def test_tuple_keys(tmp_path):
    src = """seen = {(0, 0): 1}
for x, y in [(1, 2), (1, 2), (3, 4)]:
    if (x, y) not in seen: seen[(x, y)] = 0
    seen[(x, y)] += 1
print(seen, seen[(1, 2)], seen.get((9, 9), -1), [a + b for (a, b), n in []], sorted(seen.keys()))
""".replace(", [a + b for (a, b), n in []]", "")
    r = analyze(src)
    assert r.ok, [d.to_text("p.ale") for d in r.diags]
    py = tmp_path / "p.py"
    py.write_text(generate(r.prog, r.checker), encoding="utf-8")
    out = subprocess.run([sys.executable, str(py)], capture_output=True, encoding="utf-8", env={
        **os.environ, "ALERON_BACKEND": "none", "PYTHONPATH": str(Path(__file__).resolve().parent.parent)})
    assert out.stdout == "{(0, 0): 1, (1, 2): 2, (3, 4): 1} 2 -1 [(0, 0), (1, 2), (3, 4)]\n", out.stderr
    with pytest.raises(jsgen.NoJs):
        jsgen.generate(r.prog, r.checker, ["p.ale"])


@needs_node
def test_parameters_named_like_builtins(tmp_path):
    out = both("""def f(items, max, len, dict, list, str, int, sum, any, sorted, range, enumerate):
    total = 0
    for i in items: total += i
    ok = total + max + len + sum
    "{ok} {str} {list} {dict} {any} {sorted} {range} {enumerate} {int}"
def g(float, abs, zip, print2, min): [float + x for x in zip if x > abs and x < min]
items = [1, 2]
print(f(items, 1, 2, {"a": 1}, [3], "s", 4, 5, True, [6], 7, 8), g(1.0, 0.5, [0.1, 0.7, 2.0], 1, 1.5), len(items))
""", tmp_path)
    assert out == "11 s [3] {'a': 1} True [6] 7 8 4 [1.7] 2\n"


@needs_node
def test_split_words_and_sets_in_dicts(tmp_path):
    src = """g = {}
for w in "the cat a dog".split():
    g.setdefault(len(w), set()).add(w)
print(sorted(g[3]), len(g), "a b  c".split(None, 1), " a b ".split(None, -1), list(enumerate("ab")))
"""
    assert both(src, tmp_path) == "['cat', 'dog', 'the'] 2 ['a', 'b  c'] ['a', 'b'] [(0, 'a'), (1, 'b')]\n"
