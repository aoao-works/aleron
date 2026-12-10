"""What Python programs do with their variables and models, and Aleron once refused."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aleron.compiler import analyze


ENV = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)}


def codes(src):
    return [d.code for d in analyze(src).diags if d.severity == "error"]


def run(tmp_path, src):
    f = tmp_path / "p.ale"
    f.write_text(src, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "aleron", "run", str(f)], capture_output=True, text=True, cwd=tmp_path, env=ENV)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.split()


REBIND = """
def parse(s):
    s = s.split(",")
    s = [int(x) for x in s]
    return s

def number(tok):
    if tok.isdigit():
        tok = int(tok)
    return tok

a = parse("1,2")
a = len(a)
val = 3
for k in range(2):
    val = f"<{val}>"
print(a + 1, number("4"), number("x"), val)
"""


def test_a_name_takes_a_value_of_another_type(tmp_path):
    assert run(tmp_path, REBIND) == ["3", "4", "x", "<<3>>"]


def test_the_new_type_is_checked():
    assert codes('s = "1,2"\ns = s.split(",")\nprint(s + 1)\n') != []
    assert codes('s = "1,2"\ns = len(s)\nprint(s + "a")\n') != []


def test_a_float_is_a_key(tmp_path):
    assert run(tmp_path, "d = {}\nfor lr in [0.1, 0.01]:\n    d[lr] = 1 - lr\nprint(max(d, key=d.get))\n") == ["0.01"]


TWO = """
model Enc = Linear(4 -> 2)
model Dec = Linear(2 -> 4)
x = randn([64, 4], seed=0)
enc, dec = Enc(seed=1), Dec(seed=2)
opt = adam({models}, lr=0.05)
first = item(mse(dec(enc(x)), x))
for _ in range(100):
    step(opt, mse(dec(enc(x)), x))
print(item(mse(dec(enc(x)), x)) < 0.8 * first)
"""


@pytest.mark.parametrize("models", ["[enc, dec]", "(enc, dec)", "list(enc.parameters()) + list(dec.parameters())"])
def test_one_optimizer_for_two_models(tmp_path, models):
    assert run(tmp_path, TWO.format(models=models))[-1] == "True"


SIZE = """
words = "a b c a".split()
vocab = {w: i for i, w in enumerate(sorted(set(words)))}
V = len(vocab)
model Net:
    emb: Embedding(V -> 8)
    out: Linear(8 -> 2)
    def forward(self, ids):
        return self.out(mean(self.emb(ids), dim=1))

ids = tensor([[vocab[w] for w in words], [0, 0, 0, 1]])
y = tensor([0, 1])
m = Net(seed=0)
opt = adam(m, lr=0.05)
for _ in range(50):
    loss = cross_entropy(m(ids), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
save_model(m, "m.pt")
m2 = Net(seed=1)
load_model(m2, "m.pt")
print(ids.shape[1], (m2(ids).argmax(dim=1) == y).float().mean().item(), item(max(abs(m(ids) - m2(ids)))))
"""


def test_a_size_from_the_data_and_pytorchs_training_loop(tmp_path):
    assert run(tmp_path, SIZE)[-3:] == ["4", "1.0", "0.0"]


def test_uneven_rows_are_not_a_tensor(tmp_path):
    f = tmp_path / "p.ale"
    f.write_text("print(tensor([[1, 2], [3]]))\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "aleron", "run", str(f)], capture_output=True, text=True, cwd=tmp_path, env=ENV)
    assert r.returncode != 0 and "different lengths" in r.stdout + r.stderr


def test_reading_a_test_file_line_by_line_selects_nothing():
    src = ('def read(p):\n    out = []\n    for line in read_file(p).splitlines():\n        if line.endswith("!"):\n'
           '            line = line[:-1]\n        out.append(line)\n    return out\nprint(len(read("test.tsv")))\n')
    assert codes(src) == []
