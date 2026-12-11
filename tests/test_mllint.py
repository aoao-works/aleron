import ast

import pytest

from aleron import mllint
from aleron.compiler import analyze


def codes(src):
    return [d.code for d in mllint.check(ast.parse(src))]


@pytest.mark.parametrize("x,y,bad", [
    ("d[:, :20]", "d[:, 19].long()", True), ("d[:, :20]", "d[:, 20].long()", False), ("d[:, :-1]", "d[:, -1].long()", False),
    ("d[:, 1:]", "d[:, 0].long()", False), ("d[:, 1:]", "d[:, 1].long()", True), ("d[:, 1:]", "d[:, -1].long()", True),
    ("d[:, :]", "d[:, 3].long()", True), ("d[:, :5]", "d[:, 2]", False), ("d[:, :n]", "d[:, 2].long()", False),
    ("d[:, :-2]", "d[:, -2].long()", False), ("d[:, :-1]", "d[:, -2].long()", True), ("d[:, :-1]", "d[:, 3].long()", False),
    ("d[:, 2:6]", "d[:, 1].long()", False)])
def test_the_label_among_the_inputs(x, y, bad):
    assert (codes(f"d = load('a')\nx = {x}\ny = {y}\n") == ["W0609"]) is bad
    assert (codes(f"d = load('a')\nx, y = {x}, {y}\n") == ["W0609"]) is bad


def test_layers_that_add_nothing():
    assert codes("m = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))") == ["W0610"]
    assert codes("m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))") == []
    assert codes("m = nn.Sequential(nn.Linear(4, 2), nn.ReLU())\nloss = F.cross_entropy(m(x), y)") == ["W0610"]
    assert codes("m = nn.Sequential(nn.Linear(4, 2), nn.ReLU())\nloss = F.cross_entropy(head(m(x)), y)") == []


def test_standardizing():
    assert codes("z = (x + x.mean(0)) / x.std(0)") == ["W0611"]
    assert codes("mu, sd = x.mean(0), x.std(0) + 1e-6\nz = (x + mu) / sd") == ["W0611"]
    assert codes("mu, sd = x.mean(0), x.std(0)\nz = (x - mu) / sd\ny = z * sd + mu") == []
    assert codes("x = (a + b) / 2") == []


def test_both_ways_of_running_warn():
    src = ("d = torch.randn(10, 21)\nX = d[:, :20]\ny = (d[:, 19] > 0).long()\ny = d[:, 19].long()\n"
           "m = nn.Sequential(nn.Linear(20, 8), nn.Linear(8, 2))\nprint(F.cross_entropy(m(X), y).item())\n")
    assert {"W0609", "W0610"} <= {d.code for d in analyze(src).diags}
