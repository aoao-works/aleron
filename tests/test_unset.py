"""A variable that only some branches give a value (aleron/unset.py), and lists that grow under another name."""
import pytest

from aleron.compiler import analyze


def found(src):
    return [(d.line, d.code) for d in analyze(src, None).diags if d.severity == "error"]


HEAD = "import sys\na = sys.argv[1]\n"


@pytest.mark.parametrize("src, line", [
    ("if a == 'x':\n    n = 1\nprint(n)\n", 5),
    ("if a == 'x':\n    n = 1\nelif a == 'y':\n    print(a)\nelse:\n    n = 2\nprint(n)\n", 9),
    ("try:\n    n = int(a)\nexcept ValueError:\n    print('bad')\nprint(n)\n", 7),
    ("for w in [a]:\n    if w:\n        n = 1\n    else:\n        print(a)\n    print(n)\n", 8),
])
def test_found(src, line):
    assert found(HEAD + src) == [(line, "E0101")]


@pytest.mark.parametrize("src", [
    # the same test again, or another one that goes with it
    "if a == 'x':\n    n = 1\nif a == 'x':\n    print(n)\n",
    "if a == 'x':\n    n = 1\nelse:\n    m = 2\nif a == 'z':\n    print(m)\nelif a == 'x':\n    print(n)\n",
    "if a != 'x':\n    m = 2\nif a == 'x':\n    m = 1\nprint(m)\n",
    "if a == 'x':\n    n = 1\nif a != 'x':\n    sys.exit()\nprint(n)\n",
    # every case there is
    "if a == 'x':\n    n = 1\nelif a == 'y':\n    n = 2\nprint(n)\n",
    "try:\n    n = int(a)\nexcept ValueError:\n    sys.exit()\nprint(n)\n",
    "def stop():\n    print('no')\n    sys.exit()\ntry:\n    n = int(a)\nexcept ValueError:\n    stop()\nprint(n)\n",
    # from the last time through
    "for w in [a, a]:\n    if w:\n        n = 1\n    print(n)\n",
])
def test_not_found(src):
    assert found(HEAD + src) == []


@pytest.mark.parametrize("src", [
    "for x in [1, 2]:\n    ts.append(x)\nprint(ts)\n",
    "for x in [1, 2]:\n    ts.sort()\nprint(ts)\n",
    "import sys\nif len(sys.argv) > 1:\n    ts.append(1)\nelse:\n    ts.append(2)\nprint(ts)\n",
])
def test_append_to_nothing(src):
    assert "E0101" in {c for _, c in found(src)}


@pytest.mark.parametrize("src", [
    "import heapq\nxs = []\nheapq.heappush(xs, 3)\nfor i in range(1):\n    print(xs[i])\n",
    "xs = [1]\nys = xs\nys.extend([2])\nfor i in range(2):\n    print(xs[i])\n",
])
def test_grows_elsewhere(src):
    assert analyze(src, None).diags == []


@pytest.mark.parametrize("src", [
    "ts = []\nfor c in '1+2':\n    if c.isdigit():\n        ts.append(('num', int(c)))\n    else:\n        ts.append(('op', c))\nprint(ts[1][1] == '+')\n",
    "def f(s):\n    ts = []\n    for c in s:\n        if c == '-' and (not ts or ts[-1][1] in '+-('):\n            ts.append(('neg', 0))\n"
    "        elif c.isdigit():\n            ts.append(('num', int(c)))\n        else:\n            ts.append(('op', c))\n    return ts\nprint(f('-2'))\n",
    "C = ('a', 'b')\nprint('a' in C)\n",
])
def test_tagged_tuples(src):
    r = analyze(src, None)
    assert r.diags == [] and not r.beyond
