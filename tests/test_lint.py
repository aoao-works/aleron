"""lint.py: W0108 (more of it), W0111, W0112, W0113; and the programs it must leave alone."""
from pathlib import Path

import pytest

from aleron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent


def codes(src):
    return [d.code for d in analyze(src).diags]


@pytest.mark.parametrize("src, code", [
    ("xs = [1, 2]\nfor i in range(len(xs)):\n    print(xs[i + 1])\n", "W0111"),
    ("xs = [1, 2]\nfor i in range(len(xs) + 1): print(xs[i])\n", "W0111"),
    ("n = 5\nxs = [0] * n\nfor i in range(n + 1): xs[i] = i\nprint(xs)\n", "W0111"),
    ("n = 5\ng = [[0] * n for _ in range(n)]\nfor i in range(n):\n    for j in range(n): g[i][j + 1] = 1\nprint(g)\n", "W0111"),
    ("def f(xs):\n    n = len(xs)\n    sum(xs[n - i] for i in range(n))\nprint(f([1, 2]))\n", "W0111"),
    ("for i in range(10, 0): print(i)\n", "W0112"),
    ("n = 3\nfor i in range(n, n): print(i)\n", "W0112"),
    ("for i in range(0, 10, -1): print(i)\n", "W0112"),
    ("def f(key, value): key + \"=\" + value\nkey, value = \"a\", \"b\"\nprint(f(value, key))\n", "W0113"),
    ("for x in [1, 2]: print(0)\n", "W0108"),
    ("d = {\"a\": 1}\nfor k, v in d.items(): print(\"x\")\n", "W0108"),
    ("total = 0\nfor x in [1, 2]: total += x\nprint(0)\n", "W0108"),
    ("out = [0, 0]\nfor i in range(2): out[i] = i\nprint(1)\n", "W0108"),
])
def test_found(src, code):
    assert codes(src) == [code]


@pytest.mark.parametrize("src", [
    "xs = [1, 2]\nfor i in range(len(xs) - 1): print(xs[i], xs[i + 1])\n",
    "xs = [1, 2]\nfor i in range(len(xs)):\n    if i + 1 < len(xs): print(xs[i + 1])\n",
    "xs = [1, 2]\nfor i in range(len(xs)):\n    if i == len(xs) - 1: break\n    print(xs[i + 1])\n",
    "xs = [1, 2]\nfor i in range(len(xs)): print(xs[(i + 1) % len(xs)])\n",
    "xs = [1, 2]\nfor i in range(3):\n    xs = push(xs, i)\n    print(xs[i + 1])\n",
    "xs = [1, 2]\nn = len(xs)\nfor i in range(n): print(xs[n - 1 - i])\n",
    "xs = [1]\nfor i in range(len(xs)):\n    xs.append(i)\n    print(xs[i + 1])\n",
    "for i in range(10, 0, -1): print(i)\n",
    "N = 1\nfor i in range(1, N): print(i)\n",
    "for _ in [1, 2]: print(0)\n",
    "for k, _ in [(1, 2)]: print(k)\n",
    "def f(a, b): a - b\na, b = 1, 2\nprint(f(a, b))\n",
    "n = 4\ndp = [[0] * (n + 1) for _ in range(n + 1)]\nfor i in range(n):\n    for j in range(n): dp[i + 1][j + 1] = dp[i][j]\nprint(dp)\n",
])
def test_left_alone(src):
    assert codes(src) == []


@pytest.mark.parametrize("path", sorted(p.relative_to(ROOT).as_posix() for d in ("bench/general/aleron", "bench/reference/short")
                                        for p in (ROOT / d).glob("*.ale")))
def test_good_programs_have_no_warning(path, monkeypatch):
    monkeypatch.chdir(ROOT)
    r = analyze((ROOT / path).read_text(encoding="utf-8"), path)
    assert [d.to_text(path) for d in r.diags] == []
