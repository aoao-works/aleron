"""extern "lib.py" { fn ... }: Python functions with Aileron types, checked statically on the Aileron side and at
run time on the boundary."""
import os
import subprocess
import sys
from pathlib import Path

from aileron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent

LIB = '''import numpy as np

def pairs(n, k):
    return np.ones((n, k), dtype=np.float32), np.arange(n)

def uneven(n):
    return np.ones((n, 3), dtype=np.float32), np.arange(n + 1)

def floats(n):
    return np.zeros((n, 2))

def count(text):
    return len(text.split())

def fail(path):
    raise ValueError("no such thing: " + path)
'''


def setup(tmp_path, src):
    (tmp_path / "lib.py").write_text(LIB, encoding="utf-8")
    f = tmp_path / "p.ail"
    f.write_text(src, encoding="utf-8")
    return f


def check(tmp_path, src):
    f = setup(tmp_path, src)
    return [d for d in analyze(f.read_text(encoding="utf-8"), str(f)).diags if d.code != "W0108"]


def run(tmp_path, src, backend="numpy"):
    f = setup(tmp_path, src)
    env = dict(os.environ, AILERON_BACKEND=backend, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-m", "aileron", "run", str(f)], capture_output=True, text=True, env=env,
                          cwd=tmp_path)


DECL = '''extern "lib.py" {
  fn pairs(n: Int, k: Int) -> (Tensor[f32, n, k], Tensor[i64, n]) uses {}
  fn uneven(n: Int) -> (Tensor[f32, ?R, 3], Tensor[i64, ?R]) uses {}
  fn floats(n: Int) -> Tensor[f32, n, 2] uses {}
  fn count(text: Str) -> Int uses {}
  fn fail(path: Str) -> Result[Int, Str] uses {fs}
}
'''


def test_types_flow_from_the_declaration(tmp_path):
    src = DECL + '''fn main() {
  let (x, y) = pairs(5, 3)
  let a: Tensor[f32, 5, 3] = x
  let b: Tensor[i64, 5] = y
  print(count("a b c"), shape(x), shape(floats(2)))
}
'''
    assert [d.code for d in check(tmp_path, src)] == []
    assert [d.code for d in check(tmp_path, src.replace("Tensor[f32, 5, 3] = x", "Tensor[f32, 5, 4] = x"))] == ["E0201"]
    for backend in ("numpy", "torch"):
        r = run(tmp_path, src, backend)
        assert r.stdout == "3 [5, 3] [2, 2]\n", (backend, r.stderr)    # f64 from numpy becomes the declared f32


def test_signature_is_checked_against_the_python_file(tmp_path):
    def code(decl):
        return [(d.code, d.msg) for d in check(tmp_path, decl + "fn main() { print(1) }\n")]
    [(c, m)] = code('extern "lib.py" { fn pair(n: Int, k: Int) -> Int uses {} }\n')
    assert c == "E0101" and "`pair`" in m
    [(c, m)] = code('extern "lib.py" { fn count(a: Str, b: Str) -> Int uses {} }\n')
    assert c == "E0202" and "takes 1" in m
    [(c, _)] = code('extern "lib.py" { fn count(a: Str) -> Int }\n')
    assert c == "E0404"
    [(c, _)] = code('extern "nope.py" { fn count(a: Str) -> Int uses {} }\n')
    assert c == "E0103"
    [(c, _)] = code('model M { fc: Linear(2 -> 2) }\nextern "lib.py" { fn count(a: M) -> Int uses {} }\n')
    assert c == "E0201"
    [(c, _)] = code('extern "lib.py" { fn fail(p: Str) -> Result[Int, Int] uses {} }\n')
    assert c == "E0201"


def test_effects_are_the_declared_ones(tmp_path):
    src = DECL + 'fn get(p: Str) uses {} { fail(p) }\nfn main() { print(1) }\n'
    assert [d.code for d in check(tmp_path, src)] == ["E0401"]


def test_returned_values_are_checked_at_run_time(tmp_path):
    r = run(tmp_path, DECL + 'fn main() {\n  let (x, y) = uneven(4)\n  print("unreachable")\n}\n')
    assert r.returncode == 1 and "unreachable" not in r.stdout
    assert "ExternError" in r.stderr and "dim 0 is 5, but the declared type needs 4" in r.stderr, r.stderr
    assert "call path: main (line 9) -> uneven (line 3)" in r.stderr


def test_exception_is_err_for_a_result_and_a_stop_otherwise(tmp_path):
    r = run(tmp_path, DECL + 'fn main() {\n  let n = fail("x.csv")?\n}\n')
    assert r.returncode == 1 and r.stdout == "error: ValueError: no such thing: x.csv\n", r.stderr


def test_test_data_taint_flows_through_extern(tmp_path):
    src = '''extern "lib.py" { fn pairs(n: Int, k: Int) -> (Tensor[f32, n, k], Tensor[i64, n]) uses {} }
extern "lib.py" { fn load(path: Str) -> Result[(Tensor[f32, ?R, 3], Tensor[i64, ?R]), Str] uses {fs} }
model M { fc: Linear(3 -> 2) }
fn main() {
  let (x, y) = load("test.csv")?
  let m = M(seed=0)
  let opt = adam(m, lr=0.1)
  step(opt, cross_entropy(m.fc(x), y))
  print("done")
}
'''
    (tmp_path / "lib.py").write_text(LIB + "\ndef load(path):\n    pass\n", encoding="utf-8")
    f = tmp_path / "p.ail"
    f.write_text(src, encoding="utf-8")
    assert "E0601" in [d.code for d in analyze(src, str(f)).diags]


def test_rows_returned_by_extern_have_their_own_lineage(tmp_path):
    """Each extern call's rows are rows of their own (train vs val), so early stopping on the training rows is
    W0605 and on validation rows is fine; a fixed-size result (a column mean) is not rows at all, so
    normalising both with it does not make them overlap."""
    def src(decide_on):
        return f'''extern "lib.py" {{
  fn load(path: Str) -> Result[(Tensor[f32, ?R, 3], Tensor[i64, ?R]), Str] uses {{fs}}
  fn stats(path: Str) -> Result[Tensor[f32, 3], Str] uses {{fs}}
}}
model M {{ fc: Linear(3 -> 2) }}
fn main() {{
  let (x, y) = load("train.csv")?
  let (xv, yv) = load("val.csv")?
  let mu = stats("train.csv")?
  let m = M(seed=0)
  let opt = adam(m, lr=0.1)
  var best = 0.0
  for e in 0..5 {{
    step(opt, cross_entropy(m.fc(x - mu), y))
    let acc = accuracy(m.fc({decide_on} - mu), {"yv" if decide_on == "xv" else "y"})
    if acc > best {{ best = acc }}
  }}
  print(str(best))
}}
'''
    (tmp_path / "lib.py").write_text(LIB + "\ndef load(path):\n    pass\n\ndef stats(path):\n    pass\n", encoding="utf-8")
    f = tmp_path / "p.ail"
    for decide_on, want in (("xv", []), ("x", ["W0605"])):
        f.write_text(src(decide_on), encoding="utf-8")
        got = [d.code for d in analyze(src(decide_on), str(f)).diags if d.code != "W0108"]
        assert got == want, (decide_on, got)
