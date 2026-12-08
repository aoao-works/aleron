"""fns inside a model (Rust `impl`, PyTorch `forward`): `m(x)`, `x |> m.b1` and `self.attn(x)`."""
import os
import subprocess
import sys
from pathlib import Path

from aileron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent

SRC = """model Attn {
  q: Linear(8 -> 8)
  fn heads(self, x) { x |> reshape([-1, 4, 2, 4]) |> transpose(1, 2) }
  fn forward(self, x) {
    let h = self.heads(self.q(x))
    softmax(h @ h.transpose(2, 3), dim=-1) @ h
  }
}

model Net {
  attn: Attn
  out: Linear(8 -> 3)
  fn forward(self, x) {
    let a = self.attn(x) |> transpose(1, 2) |> reshape([-1, 4, 8])
    a |> self.out
  }
}

fn main() {
  let x = randn([5, 4, 8], seed=1)
  let m = Net(seed=0)
  let opt = adam(m, lr=0.01)
  let a = step(opt, mse(m(x), zeros([5, 4, 3])))
  let b = step(opt, mse(x |> m, zeros([5, 4, 3])))
  print("ok={b < a} {shape(m.attn.heads(x))}")
}
"""


def diags(src):
    return [(d.code, d.msg, d.fix) for d in analyze(src).diags]


def test_methods_check_and_run(tmp_path):
    assert diags(SRC) == []
    f = tmp_path / "p.ail"
    f.write_text(SRC, encoding="utf-8")
    for backend in ("torch", "numpy"):
        env = dict(os.environ, AILERON_BACKEND=backend, PYTHONPATH=str(ROOT))
        r = subprocess.run([sys.executable, "-m", "aileron", "run", str(f)], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == "ok=true [5, 2, 4, 4]", (backend, r.stdout)


def test_shape_errors_inside_a_method_name_the_method():
    d = diags(SRC.replace("out: Linear(8 -> 3)", "out: Linear(6 -> 3)"))
    assert d[0][0] == "E0301" and "Net.forward" in d[0][1]


def test_model_without_forward_says_how_to_add_one():
    d = diags(SRC.replace("fn forward(self, x) {\n    let a", "fn run(self, x) {\n    let a"))
    assert d[0][0] == "E0201" and "has no `forward`" in d[0][1]
    assert "fn forward(self, x)" in d[0][2]


def test_method_needs_self_first():
    d = diags(SRC.replace("fn heads(self, x)", "fn heads(x)"))
    assert d[0][0] == "E0001" and "takes `self` first" in d[0][1]


def test_unknown_member_lists_fields_and_fns():
    d = diags(SRC.replace("self.heads(self.q(x))", "self.head(self.q(x))"))
    assert d[0][0] == "E0101" and "`heads`" in d[0][2]
    d = diags(SRC.replace("let h = self.heads(self.q(x))", "let h = self.heads"))
    assert d[0][0] == "E0201" and "call it" in d[0][1]


def test_data_flow_sees_through_methods():
    src = """model M {
  fc: Linear(6 -> 2)
  fn forward(self, x) { x |> self.fc }
}
fn main() {
  let d = read_csv("train.csv", cols=7, header=true)?
  let t = read_csv("test.csv", cols=7, header=true)?
  let m = M(seed=0)
  let opt = adam(m, lr=0.01)
  step(opt, cross_entropy(m(cols(t, 0, 6)), cast(col(t, 6), i64)))
  print("{accuracy(m(cols(d, 0, 6)), cast(col(d, 6), i64))}")
}
"""
    assert [c for c, _, _ in diags(src)] == ["E0601"]
