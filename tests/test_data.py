"""Datasets and minibatches: slices, Int variables as dims, read_csv, `?` dims, break, ()."""
import os

import numpy as np

from aleron import backend_numpy as B
from aleron.compiler import analyze, build

from test_backend_numpy import check, param


def codes(src: str) -> list[str]:
    # snippets bind values only to assert their types: unused bindings (W0108) are tested in test_unused.py
    return [d.code for d in analyze(src).diags if d.code != "W0108"]


HEAD = """
model M { fc: Linear(4 -> 3) }
fn f(m: M, x: Tensor[f32, N, 4]) -> Tensor[f32, N, 3] { m.fc(x) }
"""


def test_minibatch_slices_have_static_batch_size():
    src = HEAD + """
fn train(m: M, x: Tensor[f32, N, 4], y: Tensor[i64, N]) uses {train} {
  let opt = adam(m, lr=0.01)
  let bs = 16
  for i in 0..N / bs {
    let xb = x[i*bs..(i+1)*bs]
    let yb = y[i*bs..(i+1)*bs]
    let b: Tensor[f32, 16, 4] = xb
    step(opt, cross_entropy(f(m, xb), yb))
  }
}
"""
    assert codes(src) == []


def test_mismatched_batch_bounds_are_caught():
    src = HEAD + """
fn train(m: M, x: Tensor[f32, N, 4], y: Tensor[i64, N]) uses {train} {
  let opt = adam(m, lr=0.01)
  for i in 0..4 {
    step(opt, cross_entropy(f(m, x[i*8..i*8 + 8]), y[i*8..i*8 + 9]))
  }
}
"""
    assert codes(src) == ["E0301"]


def test_static_slice_out_of_range():
    assert codes("fn f(x: Tensor[f32, 10, 2]) -> Tensor[f32, 4, 2] { x[8..12] }") == ["E0301"]
    assert codes("fn f(x: Tensor[f32, 10, 2]) -> Tensor[f32, 4, 2] { x[2..6] }") == []


def test_int_variables_as_dims():
    assert codes("""
fn f(x: Tensor[f32, R, 3]) -> Tensor[f32, R, 2] {
  let n = rows(x)
  zeros([n, 2])
}
fn g(k: Int) -> Tensor[f32, ?, 2] { zeros([k, 2]) }
""") == []
    assert codes("fn f() { var n = 3\n let z = zeros([n, 2]) }") == ["E0304"]


def test_read_csv_types_and_unknown_rows():
    src = """
fn load(p: Str) -> Result[Tensor[f32, ?, 5], Str] uses {fs} { read_csv(p, cols=5, header=true) }
fn main() uses {io, fs} {
  match load("d.csv") {
    ok(d) => {
      let x = cols(d, 0, 4)
      let y = cast(col(d, 4), i64)
      let n = rows(d)
      let p = randperm(n, seed=0)
      let xs: Tensor[f32, ?, 4] = take(x, p)
      print(shape(xs), shape(y))
    }
    err(e) => print(e)
  }
}
"""
    assert codes(src) == []
    bad = src.replace("cols(d, 0, 4)", "cols(d, 0, 6)")
    assert codes(bad) == ["E0302"]


def test_two_csv_files_have_unrelated_row_counts():
    src = HEAD + """
fn main() uses {fs, train} {
  match read_csv("a.csv", cols=4) {
    ok(a) => match read_csv("b.csv", cols=4) {
      ok(b) => {
        let m = M(seed=0)
        let opt = adam(m, lr=0.1)
        step(opt, cross_entropy(f(m, a), cast(col(b, 0), i64)))
      }
      err(_) => 0.0
    }
    err(_) => 0.0
  }
}
"""
    assert "E0301" in codes(src)


def test_result_not_unwrapped_gets_fix():
    d = analyze('fn f() uses {fs} { let n = rows(read_csv("a.csv", cols=2)) }').diags[0]
    assert d.code == "E0201" and "?" in d.fix and "match" in d.fix


def test_break_and_unit_literal():
    assert codes("fn f() -> Result[Unit, Str] { for i in 0..3 { if i == 1 { break } }\n ok(()) }") == []
    assert codes("fn f() { break }") == ["E0201"]


def test_backend_grads_for_rows_and_columns():
    x = param((6, 4), 20)
    w = param((3, 2), 21)
    idx = B.Tensor(np.array([4, 0, 0]))
    check(lambda: B.b_sum(B.b_cols(B.b_take(B.b_slice(x, 1, 6), idx), 1, 3) * w), x)
    check(lambda: B.b_sum(B.b_sqrt(x * x + 1.0)) + B.b_sum(B.b_col(x, 2) * B.b_col(x, 1)), x)


def test_read_csv_runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # a program reads its working folder only
    from aleron import runtime as rt
    p = tmp_path / "d.csv"
    p.write_text("a,b\n1,2\n3,4.5\n", encoding="utf-8")
    t = rt.b_read_csv(str(p), cols=2, header=True)
    assert isinstance(t, rt.Ok) and list(t.value.shape) == [2, 2]
    assert isinstance(rt.b_read_csv(str(p), cols=3, header=True), rt.Err)
    assert isinstance(rt.b_read_csv(str(tmp_path / "missing.csv"), cols=2), rt.Err)


def test_minibatch_program_runs(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 4))
    y = (x @ rng.standard_normal((4, 3))).argmax(1)
    (tmp_path / "d.csv").write_text("\n".join(",".join(f"{v:.4f}" for v in r) + f",{c}" for r, c in zip(x, y)),
                                    encoding="utf-8")
    code, r = build(HEAD + """
fn main() uses {io, fs, train} {
  match read_csv("d.csv", cols=5) {
    ok(d) => {
      let x = cols(d, 0, 4)
      let y = cast(col(d, 4), i64)
      let n = rows(d)
      let m = M(seed=0)
      let opt = adam(m, lr=0.05)
      for e in 0..30 {
        let p = randperm(n, seed=e)
        let xs = take(x, p)
        let ys = take(y, p)
        for i in 0..n / 20 {
          step(opt, cross_entropy(f(m, xs[i*20..(i+1)*20]), ys[i*20..(i+1)*20]))
        }
      }
      print("acc=" + str(accuracy(f(m, x), y)))
    }
    err(e) => print("error: " + e)
  }
}
""")
    assert code is not None, [d.to_text("t") for d in r.diags]
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "t.py", "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(cwd)
    assert float(buf.getvalue().strip().split("=")[1]) > 0.9


def test_frozen_features_reused_across_steps():
    code, r = build("""
model Enc { fc: Linear(4 -> 3) }
model Head { fc: Linear(3 -> 2) }
fn main() uses {io, train} {
  let e = Enc(seed=0)
  let h = Head(seed=1)
  let x = randn([16, 4], seed=2)
  let y = randint([16], 0, 2, seed=3)
  let z = relu(e.fc(x))
  let opt = adam(h, lr=0.1)
  for i in 0..5 { step(opt, cross_entropy(h.fc(z), y)) }
  print("ok")
}
""")
    assert code is not None, [d.to_text("t") for d in r.diags]
    exec(compile(code, "t.py", "exec"), {"__name__": "__main__"})


EVAL_SRC = """
model Net { fc: Linear(4 -> 2) }
fn f(m: Net, x: Tensor[f32, N, 4]) -> Tensor[f32, N, 2] { m.fc(x) }
fn fit(m: Net, opt: Optim[Net], x: Tensor[f32, N, 4], y: Tensor[i64, N]) -> Float uses {train} {
  step(opt, cross_entropy(f(m, x), y))
}
fn main() uses {io, train} {
  let m = Net(seed=0)
  let opt = adam(m, lr=0.1)
  let x = randn([32, 4], seed=1)
  let y = randint([32], 0, 2, seed=2)
  for i in 0..20 { fit(m, opt, x, y) }
  print("acc=" + str(accuracy(f(m, x), y)))
  print("loss=" + str(item(cross_entropy(f(m, x), y))))
  print("pred=" + str(item(sum(cast(argmax(f(m, x), dim=1), f32)))))
}
"""


def test_evaluation_builtins_run_without_autograd():
    code, r = build(EVAL_SRC)
    assert code is not None, [d.to_text("t") for d in r.diags]
    # accuracy / item / argmax arguments are wrapped; the training call is not
    assert code.count("_rt.no_grad(lambda: _rt.b_accuracy(") == 1
    assert code.count("_rt.no_grad(lambda: _rt.b_item(") == 2
    assert "no_grad(lambda: fit(" not in code
    exec(compile(code, "t.py", "exec"), {"__name__": "__main__"})


def test_expressions_that_train_are_never_wrapped():
    code, _ = build("""
model Net { fc: Linear(4 -> 1) }
fn main() uses {io, train} {
  let m = Net(seed=0)
  let opt = sgd(m, lr=0.1)
  let x = randn([8, 4], seed=1)
  let y = randn([8, 1], seed=2)
  print("loss=" + str(step(opt, mse(m.fc(x), y))))
}
""")
    assert "no_grad" not in code
