import pytest

from aleron.compiler import analyze


def codes(src: str) -> list[str]:
    # snippets bind values only to assert their types: unused bindings (W0108) are tested in test_unused.py
    return [d.code for d in analyze(src).diags if d.code != "W0108"]


def first(src: str):
    return analyze(src).diags[0]


MLP = """
model MLP {
  fc1: Linear(784 -> 256)
  fc2: Linear(256 -> 10)
}
fn forward(m: MLP, x: Tensor[f32, B, 784]) -> Tensor[f32, B, 10] {
  x |> m.fc1 |> relu |> m.fc2
}
"""


def test_valid_program_has_no_diagnostics():
    assert codes(MLP) == []


def test_dims_are_bound_per_call_and_flow_to_return_type():
    src = MLP + """
fn main() {
  let m = MLP(seed=0)
  let y: Tensor[f32, 32, 10] = forward(m, randn([32, 784], seed=1))
}
"""
    assert codes(src) == []


def test_wrong_shape_argument():
    d = first(MLP + """
fn main() {
  let y = forward(MLP(seed=0), randn([32, 512], seed=1))
}
""")
    assert d.code == "E0301"
    assert d.expected == "[32, 784]" and d.got == "[32, 512]"


def test_missing_flatten_gets_fix():
    d = first("""
model C {
  conv: Conv2d(1 -> 4, k=3)
  fc: Linear(4*26*26 -> 10)
}
fn f(m: C, x: Tensor[f32, B, 1, 28, 28]) -> Tensor[f32, B, 10] {
  x |> m.conv |> m.fc
}
""")
    assert d.code == "E0301"
    assert "flatten" in d.fix


def test_symbolic_dims_normalize():
    src = """
fn f(x: Tensor[f32, B, T, D]) -> Tensor[f32, B, D*T] {
  flatten(x)
}
"""
    assert codes(src) == []


def test_conv_output_shape_and_stride_divisibility():
    ok = """
model C { conv: Conv2d(3 -> 8, k=3, stride=2, pad=1) }
fn f(m: C, x: Tensor[f32, B, 3, 32, 32]) -> Tensor[f32, B, 8, 16, 16] { m.conv(x) }
"""
    assert codes(ok) == []
    bad = """
model C { conv: Conv2d(3 -> 8, k=3, stride=2) }
fn f(m: C, x: Tensor[f32, B, 3, H, H]) -> Tensor[f32, B, 8, H, H] { m.conv(x) }
"""
    assert "E0305" in codes(bad)


def test_rank_and_dtype_mismatch():
    assert first("""
fn f(x: Tensor[f32, N]) -> Tensor[i64, N] { x }
""").code == "E0201"
    d = first("""
fn f(x: Tensor[f32, N], y: Tensor[i64, N]) -> Tensor[f32, N] { x + y }
""")
    assert d.code == "E0303" and "cast" in d.fix
    d = first("""
fn f(x: Tensor[f32, N, 3]) -> Tensor[f32, N] { x |> relu |> g }
fn g(x: Tensor[f32, N]) -> Tensor[f32, N] { x }
""")
    assert d.code == "E0302"


def test_matmul_inner_dim():
    d = first("""
fn f(a: Tensor[f32, N, 3], b: Tensor[f32, 4, 3]) -> Tensor[f32, N, 4] { a @ b }
""")
    assert d.code == "E0301" and "transpose" in d.fix


def test_no_implicit_numeric_conversion():
    d = first("fn f(a: Float) -> Float { a * 2 }")
    assert d.code == "E0201" and d.fix == "2.0"


def test_effects_must_be_declared_and_propagate():
    src = """
fn str(x: Float) uses {io} { print(x) }
fn main() { str(1.0) }
"""
    assert codes(src)[0] == "E0102"  # `str` is a builtin name
    src = """
fn show(x: Float) uses {io} { print(x) }
fn main() uses {} { show(1.0) }
"""
    d = first(src)                   # a written uses clause is a contract (`uses {}`: pure)
    assert d.code == "E0401" and d.fix == "fn main(...) uses {io}"
    src = """
fn show(x) { print(x) }
fn fit(m, opt, x) { step(opt, mean(m(x))) }
fn main() { show(1.0) }
"""
    r = analyze(src)                 # no uses clause: inferred, and propagated to callers
    assert r.ok and r.checker.fns["main"].effects == {"io"} and r.checker.fns["show"].effects == {"io"}


def test_unused_effect_is_warning():
    d = first("fn f() uses {io} { }")
    assert d.code == "W0403" and d.severity == "warning"
    assert analyze("fn f() uses {io} { }").ok


def test_net_hosts_checked_statically():
    assert codes("""
fn f() -> Result[Str, Str] uses {net("a.com")} { http_get("https://b.com/x") }
""") == ["W0403", "E0402"]
    assert codes("""
fn f() -> Result[Str, Str] uses {net("a.com")} { http_get("https://a.com/x") }
""") == []


def test_api_call_requires_its_host():
    d = first("""
api W at "https://w.example" {
  get now(city: Str) -> Result[Str, Str] = "/now"
}
fn f() -> Result[Str, Str] uses {} { W.now(city="tokyo") }
""")
    assert d.code == "E0402" and 'net("w.example")' in d.fix
    r = analyze("""
api W at "https://w.example" {
  get now(city: Str) -> Result[Str, Str] = "/now"
}
fn f() { W.now(city="tokyo") }
fn g(u: Str) { http_get(u) }
""")
    assert r.checker.fns["f"].effects == {"net:w.example"}
    assert [d.code for d in r.diags] == ["E0402"]      # a computed URL: the host must be written


def test_match_must_be_exhaustive():
    d = first("""
fn f(r: Result[Int, Str]) -> Int {
  match r {
    ok(v) => v
  }
}
""")
    assert d.code == "E0501"


def test_try_needs_result_return():
    d = first("""
fn g() -> Result[Int, Str] { ok(1) }
fn f() -> Int { g()? }
""")
    assert d.code == "E0201"
    assert codes("""
fn g() -> Result[Int, Str] { ok(1) }
fn f() -> Result[Int, Str] {
  let v = g()?
  ok(v + 1)
}
""") == []


def test_immutability_and_no_shadowing():
    assert codes("fn f() { let a = 1\n a = 2 }") == ["E0502"]
    assert codes("fn f() { let a = 1\n let a = 2 }") == ["E0102"]
    assert codes("fn f() { var a = 1\n a = 2 }") == []


def test_seed_is_required_keyword():
    d = first("fn f() -> Tensor[f32, 3] { randn([3]) }")
    assert d.code == "E0202" and "seed" in d.msg
    d = first("fn f() -> Tensor[f32, 3] { randn([3], 1) }")
    assert d.code == "E0202"


def test_unknown_name_suggestion():
    d = first("fn f(x: Tensor[f32, N]) -> Tensor[f32, N] { rellu(x) }")
    assert d.code == "E0101" and "relu" in d.fix


def test_dim_symbol_usable_as_value():
    assert codes("""
fn f(x: Tensor[f32, B, 4]) -> Tensor[f32, B, 10] { zeros([B, 10]) }
""") == []


def test_return_dim_must_come_from_params():
    assert "E0304" in codes("fn f(x: Tensor[f32, N]) -> Tensor[f32, M] { x }")


def test_syntax_error_has_location():
    d = first("fn f( { }")
    assert d.code == "E0001" and d.line == 1


def test_pipe_continuation_and_else_on_next_line():
    src = """
fn f(x: Float) -> Float {
  if x > 0.0 {
    x
  }
  else {
    -x
  }
}
fn g(x: Tensor[f32, N, 4]) -> Tensor[f32, N, 4] {
  x
    |> relu
    |> softmax(dim=-1)
}
"""
    assert codes(src) == []


@pytest.mark.parametrize("path", ["examples/mlp.ale", "examples/cnn.ale", "examples/api.ale"])
def test_examples_check_clean(path):
    with open(path, encoding="utf-8") as f:
        assert codes(f.read()) == []


def test_rank_lift_to_square_is_an_error():
    # the classic silent bug: predictions [N, 1] against targets [N] broadcast to [N, N]
    src = """
fn loss(p: Tensor[f32, N, 1], y: Tensor[f32, N]) -> Tensor[f32] {
  mean((p - y) * (p - y))
}
"""
    d = first(src)
    assert d.code == "E0306"
    assert "[N, N]" in d.msg and "reshape(y, [N, 1])" in d.fix and "reshape(y, [1, N])" in d.fix
    # the same with the vector on the left, and for a comparison (accuracy with [N, 1] labels)
    assert codes(src.replace("p - y", "y - p")) == ["E0306", "E0306"]  # each occurrence
    assert codes("""
fn acc(pred: Tensor[i64, N], y: Tensor[i64, N, 1]) -> Tensor[bool, N] {
  pred == y
}
""") == ["E0306"]


def test_intended_broadcasts_are_allowed():
    assert codes("""
fn ok1(x: Tensor[f32, B, D], b: Tensor[f32, D]) -> Tensor[f32, B, D] { x + b }
fn ok2(p: Tensor[f32, N, 1], y: Tensor[f32, N, 1]) -> Tensor[f32, N, 1] { p - y }
fn ok3(a: Tensor[f32, N, 1], b: Tensor[f32, M]) -> Tensor[f32, N, M] { a * b }
fn ok4(a: Tensor[f32, N, 1], b: Tensor[f32, 1, N]) -> Tensor[f32, N, N] { a - b }
fn ok5(x: Tensor[f32, B, T, D], s: Tensor[f32, B, T, 1]) -> Tensor[f32, B, T, D] { x / s }
""") == []


def test_axis_by_dim_name():
    src = """
fn pool(h: Tensor[f32, B, T, D]) -> Tensor[f32, B, D] { mean(h, dim=T) }
fn probs(h: Tensor[f32, B, C]) -> Tensor[f32, B, C] { softmax(h, dim=C) }
fn swap(h: Tensor[f32, B, T, D]) -> Tensor[f32, B, D, T] { transpose(h, T, D) }
fn ids(h: Tensor[f32, B, C]) -> Tensor[i64, B] { argmax(h, dim=C) }
"""
    assert codes(src) == []
    from aleron.compiler import build
    code, _ = build(src)
    assert "b_mean(x=h, dim=1)" in code and "b_softmax(x=h, dim=1)" in code
    assert "b_transpose(x=h, a=1, b=2)" in code and "b_argmax(x=h, dim=1)" in code


def test_axis_by_dim_name_must_be_unique_and_present():
    d = first("fn f(h: Tensor[f32, N, N]) -> Tensor[f32, N] { sum(h, dim=N) }")
    assert d.code == "E0302" and "2 axes of size N" in d.msg
    d = first("fn f(h: Tensor[f32, B, T], g: Tensor[f32, K]) -> Tensor[f32, T] { sum(h, dim=K) }")
    assert d.code == "E0302" and "no axis of size K" in d.msg


TUPLES = """
fn split(d: Tensor[f32, N, 9]) -> (Tensor[f32, N, 8], Tensor[i64, N]) {
  (cols(d, 0, 8), cast(col(d, 8), i64))
}
fn load(p: Str) -> Result[(Tensor[f32, ?, 8], Tensor[i64, ?]), Str] uses {fs} {
  let d = read_csv(p, cols=9)?
  ok(split(d))
}
fn main() -> Result[Unit, Str] uses {io, fs} {
  let (x, y) = load("train.csv")?
  let (_, yt) = load("test.csv")?
  print(shape(x), shape(y), shape(yt))
  ok(())
}
"""


def test_tuples_return_and_destructure():
    assert codes(TUPLES) == []
    from aleron.compiler import build
    code, _ = build(TUPLES)
    assert "x, y = _rt.try_(load('train.csv'))" in code
    assert "return (_rt.b_cols(" in code


def test_tuple_arity_and_item_types_are_checked():
    d = first(TUPLES.replace("let (x, y) = load", "let (x, y, z) = load"))
    assert d.code == "E0201" and "needs a tuple of 3 items" in d.msg
    d = first(TUPLES.replace("(cols(d, 0, 8), cast(col(d, 8), i64))", "(cols(d, 0, 8), col(d, 8))"))
    assert d.code == "E0201"
    d = first("fn f() -> (Int, Float) { (1, 2) }")
    assert d.code == "E0201"


def test_tuple_items_rows_are_followed_separately():
    src = """
model M { fc: Linear(8 -> 3) }
fn load(p: Str) -> Result[(Tensor[f32, ?R, 8], Tensor[i64, ?R]), Str] uses {fs} {
  let d = read_csv(p, cols=9)?
  ok((cols(d, 0, 8), cast(col(d, 8), i64)))
}
fn main() -> Result[Unit, Str] uses {fs, train} {
  let (x, y) = load("train.csv")?
  let n = rows(x)
  let m = M(seed=0)
  let opt = adam(m, lr=0.01)
  let p = randperm(n, seed=0)
  step(opt, cross_entropy(m.fc(take(x, p)), take(y, p)))
  step(opt, cross_entropy(m.fc(take(x, p)), y))
  ok(())
}
"""
    assert codes(src) == ["E0604"]


def test_named_runtime_size_is_shared_within_a_type():
    shared = TUPLES.replace("Result[(Tensor[f32, ?, 8], Tensor[i64, ?]), Str]", "Result[(Tensor[f32, ?R, 8], Tensor[i64, ?R]), Str]")
    ok = shared.replace("print(shape(x), shape(y), shape(yt))", "print(item(mse(cast(y, f32), col(x, 0))))")
    assert codes(ok) == []
    # with two anonymous `?` the row counts are unrelated
    assert codes(TUPLES.replace("print(shape(x), shape(y), shape(yt))", "print(item(mse(cast(y, f32), col(x, 0))))")) == ["E0301"]
    # each call gets its own size
    bad = shared.replace("print(shape(x), shape(y), shape(yt))", "print(item(mse(cast(yt, f32), col(x, 0))))")
    assert codes(bad) == ["E0301"]
    d = first("fn f(x: Tensor[f32, ?R, 8]) -> Int { rows(x) }")
    assert d.code == "E0304" and "?R" in d.msg


INT_DIMS = """fn load(p: Str, k: Int) -> Result[Tensor[f32, ?, k], Str] uses {fs} {
  read_csv(p, cols=k, header=true)
}

fn first(x: Tensor[f32, N, D], k: Int) -> Tensor[f32, k, D] {
  x[0..k]
}

fn main() -> Result[Unit, Str] uses {io, fs} {
  let u = load("u.csv", 20)?
  let h: Tensor[f32, 10, 20] = first(u, 10)
  print(shape(h), shape(cols(u, 0, 20)))
  ok(())
}
"""


def test_int_parameter_as_a_return_dim():
    from aleron.compiler import analyze
    assert [d.code for d in analyze(INT_DIMS).diags] == []
    bad = INT_DIMS.replace("Tensor[f32, 10, 20] = first(u, 10)", "Tensor[f32, 11, 20] = first(u, 10)")
    assert [d.code for d in analyze(bad).diags] == ["E0201"]
    bad = INT_DIMS.replace("shape(cols(u, 0, 20))", "shape(cols(u, 0, 21))")
    assert [d.code for d in analyze(bad).diags] == ["E0302"]
    bad = INT_DIMS.replace("fn first(x: Tensor[f32, N, D], k: Int) -> Tensor[f32, k, D]",
                           "fn first(x: Tensor[f32, N, D], k: Float) -> Tensor[f32, k, D]")
    assert "E0304" in [d.code for d in analyze(bad).diags]


INDEX = """fn main() uses {io} {
  let x = randn([6, 4, 16], seed=1)
  let p: Tensor[f32, 6, 16] = x[.., 1]
  let q: Tensor[f32, 6, 2, 16] = x[.., 1..3]
  let r: Tensor[f32, 3, 8] = x[0..3, 2, 0..8]
  let s: Tensor[f32, 4, 16] = x[5]
  print(shape(p), shape(q), shape(r), shape(s))
}
"""


def test_indexing_other_dims():
    assert codes(INDEX) == []
    assert codes(INDEX.replace("x[.., 1]", "x[.., 4]")) == ["E0301"]
    assert codes(INDEX.replace("x[0..3, 2, 0..8]", "x[0..3, 2, 0..17]")) == ["E0301"]
    assert codes(INDEX.replace("x[5]", "x[5, 0, 0, 0]")) == ["E0302"]
    assert codes(INDEX.replace("Tensor[f32, 6, 16] = x[.., 1]", "Tensor[f32, 6, 4] = x[.., 1]")) == ["E0201"]


CONSTS = """const SIDE = 8
const N_PIX = SIDE * SIDE
const N_FEAT = 3
const N_COLS = N_PIX + N_FEAT + 1
const HIDDEN = 16
const LR = 0.01
const DATA = "train.csv"

model Net {
  c1: Conv2d(1 -> 4, k=3, pad=1)
  pool: MaxPool2d(2)
  img: Linear(4 * (SIDE / 2) * (SIDE / 2) -> HIDDEN)
  head: Linear(HIDDEN + N_FEAT -> 2)
}

fn images(d: Tensor[f32, R, N_COLS]) -> Tensor[f32, R, 1, SIDE, SIDE] {
  reshape(cols(d, 0, N_PIX), [R, 1, SIDE, SIDE])
}

fn forward(m: Net, x: Tensor[f32, B, 1, SIDE, SIDE], f: Tensor[f32, B, N_FEAT]) -> Tensor[f32, B, 2] {
  concat([x |> m.c1 |> relu |> m.pool |> flatten |> m.img, f], dim=1) |> m.head
}

fn main() -> Result[Unit, Str] uses {io, fs, train} {
  let d = read_csv(DATA, cols=N_COLS, header=true)?
  let m = Net(seed=0)
  let opt = adam(m, lr=LR)
  step(opt, cross_entropy(forward(m, images(d), cols(d, N_PIX, N_PIX + N_FEAT)), cast(col(d, N_COLS - 1), i64)))
  print(SIDE, LR)
  ok(())
}
"""


def test_constants_in_types_layers_and_static_arguments():
    r = analyze(CONSTS)
    assert r.ok, [d.to_text("x") for d in r.diags]
    assert r.checker.consts["N_COLS"][1] == 68
    fields = r.checker.model_fields["Net"]
    assert fields["img"].args == (64, 16) and fields["head"].args == (19, 2)


def test_single_letter_constant_is_a_fixed_size():
    src = ("const D = 8\n"
           "fn proj(x: Tensor[f32, B, D]) -> Tensor[f32, B, 2] { x @ ones([D, 2]) }\n"
           "fn main() uses {io} { print(proj(zeros([4, D]))) }\n")
    assert codes(src) == []
    assert "E0301" in codes(src.replace("zeros([4, D])", "zeros([4, 9])"))


def test_constant_errors():
    bad = CONSTS.replace("const LR = 0.01", "const lr = 0.01")
    assert "E0102" in codes(bad)                                              # not UPPER_CASE
    assert "E0201" in codes(CONSTS.replace("const LR = 0.01", "const LR = 2 * 0.5"))
    assert "E0101" in codes("const A2 = B2 + 1\nconst B2 = 1\n")              # defined before use
    assert "E0102" in codes(CONSTS.replace("let m = Net(seed=0)", "let SIDE = 3\n  let m = Net(seed=0)"))
    d = first(CONSTS.replace("f: Tensor[f32, B, N_FEAT]", "f: Tensor[f32, B, N_FEATS]"))
    assert d.code == "W0107" and "`N_FEAT`" in d.msg
    assert "E0201" in codes(CONSTS.replace("1, SIDE, SIDE] {\n  reshape", "1, LR, SIDE] {\n  reshape"))
    assert "E0305" in codes(CONSTS.replace("(SIDE / 2) * (SIDE / 2)", "(SIDE / 3) * (SIDE / 2)"))


def test_constant_test_path_is_still_test_data():
    assert "E0601" in codes(CONSTS.replace('const DATA = "train.csv"', 'const DATA = "test.csv"'))


def test_concat_shapes():
    src = """fn f(a: Tensor[f32, B, 3], b: Tensor[f32, B, 5], c: Tensor[f32, N, 3]) -> Tensor[f32, B + N, 3] {
  concat([a, c], dim=0)
}
fn g(a: Tensor[f32, B, 3], b: Tensor[f32, B, 5]) -> Tensor[f32, B, 8] {
  concat([a, b], dim=-1)
}
"""
    assert codes(src) == []
    assert codes(src.replace("concat([a, b], dim=-1)", "concat([a, b], dim=0)")) == ["E0301"]
    assert codes(src.replace("concat([a, b], dim=-1)", "concat([a], dim=1)")) == ["E0201"]
    assert codes(src.replace("concat([a, b], dim=-1)", "concat([a, cast(b, i64)], dim=1)")) == ["E0303"]


def test_string_interpolation():
    src = 'const SIDE = 4\nfn f(e: Int, x: Float) -> Str {\n  "epoch={e} loss={x * 2.0} side={SIDE} {{lit}}"\n}\n'
    assert codes(src) == []
    d = first(src.replace("{e}", "{ee}"))
    assert d.code == "E0101" and (d.line, d.col) == (3, 11)
    assert codes(src.replace("{e}", "{e:.3f}")) == []           # a format spec
    assert codes(src.replace("{e}", "{e:zz}")) == ["E0001"]
    assert codes(src.replace("{e}", "{}")) == ["E0001"]
    assert codes(src.replace("{{lit}}", "}")) == ["E0001"]


BATCHES = """const BATCH = 16
fn main() {
  let x = randn([100, 8], seed=0)
  let y = randint([100], 0, 3, seed=1)
  for (xb, yb) in batches((x, y), size=BATCH, seed=2) {
    let a: Tensor[f32, BATCH, 8] = xb
    let b: Tensor[i64, 16] = yb
  }
  for xb in batches(x, size=10) {
    let c: Tensor[f32, 10, 8] = xb
  }
}
"""


def test_batches_types_and_errors():
    assert codes(BATCHES) == []
    assert codes(BATCHES.replace("for (xb, yb) in batches((x, y)", "for (xb) in batches((x, y)"))[0] == "E0201"
    assert codes(BATCHES.replace("batches((x, y),", "batches((x, randint([99], 0, 3, seed=1)),")) == ["E0301"]
    assert codes(BATCHES.replace("size=10)", "size=0)")) == ["E0201"]
    assert codes(BATCHES.replace("batches(x, size=10)", "batches(x, 10)")) == ["E0202"]
    assert codes(BATCHES.replace("let c: Tensor[f32, 10, 8] = xb", "let c = batches(x, size=10)")) == ["E0201"]
    d = first(BATCHES.replace("let a: Tensor[f32, BATCH, 8] = xb", "let a: Tensor[f32, 32, 8] = xb"))
    assert d.code == "E0201" and "Tensor[f32, 16, 8]" in d.msg
    d = first("fn main() { for (a, b) in 0..3 { } }")
    assert d.code == "E0001" and "batches" in d.fix


def test_tuple_index_suggests_destructuring():
    d = first('fn f() { (1, 2.0) }\nfn main() {\n  let t = f()\n  print("{t.0}")\n}\n')
    assert d.code == "E0001" and "let (a, b) = t" in d.fix


def test_check_output_is_short(capsys):
    from aleron.cli import _report
    src = 'fn main() {\n  let n: Int = 2.0\n  print("{n}")\n}\n'
    _report(analyze(src, "t.ale"), "/a/long/path/t.ale", False)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0] == "t.ale:2 E0201 `n` is declared as Int but the value is Float; fix: int(2.0)"
    _report(analyze("\n".join(f"print(q{i})" for i in range(30)), "t.ale"), "t.ale", False)
    assert capsys.readouterr().out.splitlines()[-1] == "and 20 more"
    _report(analyze("print(q)\nprint(q)\n", "t.ale"), "t.ale", False)
    assert capsys.readouterr().out.startswith("t.ale:1,2 E0101 ")


def test_guide_example_checks_clean():
    from pathlib import Path
    ml = (Path(__file__).resolve().parent.parent / "aleron" / "guide" / "ml.md").read_text(encoding="utf-8")
    for part in ml.split("```python")[1:]:
        assert codes(part.split("```")[0]) == []


def test_shuffle_types():
    src = """fn main() {
  let x = randn([10, 3], seed=0)
  let y = randint([10], 0, 4, seed=1)
  let (xs, ys) = shuffle((x, y), seed=5)
  let a: Tensor[f32, 10, 3] = xs
  let b: Tensor[i64, 10] = ys
  let c: Tensor[f32, 10, 3] = shuffle(x, seed=2)
}
"""
    assert codes(src) == []
    assert codes(src.replace("shuffle((x, y), seed=5)", "shuffle((x, randint([9], 0, 4, seed=1)), seed=5)"))[0] == "E0301"
    assert codes(src.replace("shuffle(x, seed=2)", "shuffle(x)"))[0] == "E0202"


def test_cols_accepts_int_parameters_as_dims():
    src = """fn patch(x: Tensor[f32, N, 64], a: Int) -> Tensor[f32, N, 4] {
  cols(x, a, a + 4)
}
fn pick(x: Tensor[f32, N, 64], k: Int) -> Tensor[f32, N] {
  col(x, k)
}
"""
    assert codes(src) == []
    assert codes(src.replace("-> Tensor[f32, N, 4]", "-> Tensor[f32, N, 5]")) == ["E0201"]
    assert codes(src.replace("cols(x, a, a + 4)", "cols(x, a + 4, a)").replace("N, 4]", "N, 0]"))[0] == "E0302"


INFER = """model Net {
  fc: Linear(8 -> 3)
}
fn main() {
  let m = Net(seed=0)
  let y: Tensor[f32, 4, 3] = forward(m, randn([4, 8], seed=0))
  let z: Tensor[f32, 6, 2] = first_rows(randn([10, 2], seed=1), 6)
  let (a, b) = pair(randn([5, 8], seed=2))
  let c: Tensor[f32, 5, 3] = a
  let d: Tensor[f32, 5] = b
}
fn forward(m: Net, x: Tensor[f32, B, 8]) {        // return type inferred: Tensor[f32, B, 3]
  x |> m.fc |> relu
}
fn first_rows(x: Tensor[f32, N, D], k: Int) {
  x[0..k]
}
fn pair(x: Tensor[f32, R, 8]) {
  (forward(Net(seed=1), x), sum(x, dim=1))
}
"""


def test_return_type_is_inferred_when_omitted():
    assert codes(INFER) == []
    d = first(INFER.replace("let y: Tensor[f32, 4, 3]", "let y: Tensor[f32, 4, 4]"))
    assert d.code == "E0201" and "Tensor[f32, 4, 3]" in d.msg
    # an Int parameter in the result is bound per call: grow(3) is [6, 2], grow(4) is [8, 2]
    src = ("fn main() {\n  let a = grow(3)\n  let b = grow(4)\n  let c = a + b\n}\n"
           "fn grow(k: Int) {\n  let n = k * 2\n  zeros([n, 2])\n}\n")
    d = first(src)
    assert d.code == "E0301" and "[6, 2]" in d.msg and "[8, 2]" in d.msg
    # a dim of a local becomes a run-time size
    r = analyze("fn main() {\n  let a = local()\n}\nfn local() {\n  let n = int(2.5)\n  zeros([n, 2])\n}\n")
    assert r.ok and str(r.checker.fns["local"].ret).startswith("Tensor[f32, ?")
    # so is the type of a `return`; `?` needs a fn that returns a Result
    assert codes("fn f(x: Int) {\n  return x\n}\n") == []
    assert codes('fn f() uses {fs} {\n  let d = read_csv("a.csv", cols=2)?\n  d\n}\n')[0] == "E0201"
    assert "E0201" in codes("fn f(x: Int) {\n  f(x)\n}\n")
    # a fn that only trains still works as a statement
    assert codes("fn main() {\n  loop_it(3)\n}\nfn loop_it(n: Int) {\n  for i in 0..n {\n  }\n}\n") == []


UNTYPED = """const D = 8
model Net {
  fc: Linear(D -> 3)
}
fn inner(x) {
  let N = rows(x)
  reshape(x, [N, 2, 4])
}
fn outer(x: Tensor[f32, N, D]) -> Tensor[f32, N, 2, 4] { inner(x) }
fn head(m, x) { x |> m.fc }
fn main() uses {io} {
  let m = Net(seed=0)
  let a: Tensor[f32, 5, 3] = head(m, zeros([5, D]))
  let b: Tensor[f32, 7, 2, 4] = inner(zeros([7, D]))
  print(a, b, outer(zeros([2, D])))
}
"""


def test_untyped_params_are_checked_per_call():
    assert codes(UNTYPED) == []
    d = first(UNTYPED.replace("head(m, zeros([5, D]))", "head(m, zeros([5, 9]))"))
    assert d.code == "E0301" and "in `head` called at line 13" in d.msg and d.line == 10
    r = analyze(UNTYPED.replace("zeros([7, D])", "zeros([7, 9])"))
    assert [x.code for x in r.diags].count("E0305") + [x.code for x in r.diags].count("E0301") >= 1


def test_untyped_recursion():
    d = first("fn g(n) { g(n) }\nfn main() { g(1) }\n")
    assert d.code == "E0201" and "can never return" in d.msg
    src = "fn fib(n) {\n  if n < 2 { return n }\n  fib(n - 1) + fib(n - 2)\n}\nfn main() {\n  let x: Int = fib(20)\n  print(x)\n}\n"
    assert codes(src) == []
    assert "E0201" in codes(src.replace("x: Int", "x: Str"))
    # arguments of ever new types would never end
    d = first("fn g(x, n: Int) -> Int { if n < 1 { 0 } else { g([x], n - 1) } }\nfn main() { print(g(1, 3)) }\n")
    assert d.code == "E0201" and "ever new types" in d.msg


def test_try_in_fns_without_return_types():
    src = """fn load(p) {
  let d = read_csv(p, cols=3, header=true)?
  ok(cols(d, 0, 2))
}
fn main() {
  let x: Tensor[f32, ?, 2] = load("a.csv")?
  print(x)
}
"""
    r = analyze(src)
    assert r.ok, [d.to_text("x") for d in r.diags]
    assert str(r.checker.fns["main"].ret) == "Result[Unit, Str]"
    assert r.checker.fns["main"].effects == {"io", "fs"}
    d = first(src.replace("  ok(cols(d, 0, 2))\n", "  cols(d, 0, 2)\n"))
    assert d.code == "E0201" and "must end with ok(...)" in d.msg
    assert codes("fn main() { 3 }") == ["E0201"]      # main ends with Unit or Result[Unit, Str]


def test_save_and_load_model_types():
    src = MLP + """
fn main() {
  let m = load_model(MLP, "w.npz")?
  let y: Tensor[f32, 4, 10] = forward(m, randn([4, 784], seed=0))
  save_model(m, "w2.npz")?
}
"""
    assert codes(src) == []
    d = first(src.replace("load_model(MLP,", "load_model(MPL,"))
    assert d.code == "E0201" and "load_model(MLP" in d.fix
    assert codes(src.replace('"w.npz")?', '3)?')) == ["E0201"]
    assert codes(src.replace("save_model(m,", "save_model(1,")) == ["E0201"]
    d = first(src.replace('load_model(MLP, "w.npz")?', 'load_model(MLP, "w.npz")'))
    assert d.code == "E0201" and "let m = ...?" in d.fix


def test_discarded_result_warns():
    src = """fn main() {
  write_file("a.txt", "x")
  print("done")
}
"""
    d = first(src)
    assert d.code == "W0503" and d.severity == "warning" and 'write_file(...)?' in d.fix
    assert codes(src.replace('write_file("a.txt", "x")', 'write_file("a.txt", "x")?')) == []
    # a Result that is the value of main is not discarded: main reports its err
    assert codes('fn main() {\n  write_file("a.txt", "x")\n}\n') == []


BAG = """model Bag(vocab: Int, classes: Int) {
  emb: Embedding(vocab -> 8)
  fc: Linear(8 -> classes)
}
fn forward(m, x) { mean(m.emb(x), dim=1) |> m.fc }
fn main() {
  let v = 50
  let k = 3
  let m = Bag(vocab=v, classes=k, seed=0)
  let y: Tensor[f32, 4, 3] = forward(m, randint([4, 6], 0, 50, seed=1))
  let back = load_model(Bag, "w.npz", vocab=v, classes=k)?
  print(shape(forward(back, randint([2, 6], 0, 50, seed=1))))
}
"""


def test_model_parameters_are_sizes():
    assert codes(BAG) == []
    # the output dim is the `classes` given at creation
    assert codes(BAG.replace("Tensor[f32, 4, 3]", "Tensor[f32, 4, 2]")) == ["E0201"]
    d = first(BAG.replace("Bag(vocab=v, classes=k, seed=0)", "Bag(vocab=v, seed=0)"))
    assert d.code == "E0202" and "classes=" in d.msg and d.fix == "Bag(vocab=..., classes=..., seed=0)"
    d = first(BAG.replace('load_model(Bag, "w.npz", vocab=v, classes=k)', 'load_model(Bag, "w.npz")'))
    assert d.code == "E0202" and "vocab=..." in d.fix
    assert codes(BAG.replace("model Bag(vocab: Int, classes: Int)", "model Bag(vocab: Float, classes: Int)"))[0] == "E0201"
    # MaxPool2d needs a constant; a size that is not a parameter suggests one
    d = first("model M { fc: Linear(V -> 2) }\n")
    assert d.code == "E0304" and "model M(V: Int)" in d.fix


def test_model_parameter_checks_layer_inputs():
    src = """model Head(d: Int) { fc: Linear(d -> 2) }
fn main() {
  let n = 4
  let m = Head(d=n, seed=0)
  print(shape(m.fc(randn([3, 4], seed=0))))
  print(shape(m.fc(randn([3, 5], seed=0))))
}
"""
    # d is bound to n = 4: the [3, 5] input is caught, the [3, 4] one passes
    d = first(src)
    assert codes(src) == ["E0301"] and d.line == 6 and "Linear(4 -> 2)" in d.msg


def test_reshape_infers_one_minus_one_dim():
    src = ('fn f(x: Tensor[f32, N, 64]) -> Tensor[f32, N, 4, 16] { reshape(x, [N, -1, 16]) }\n'
           'fn main() {\n  let a: Tensor[f32, 32, 1, 16] = reshape(randn([8, 4, 16], seed=0), [-1, 1, 16])\n'
           '  print("{shape(a)} {shape(f(randn([3, 64], seed=0)))}")\n}\n')
    assert codes(src) == []
    assert codes(src.replace("[-1, 1, 16]", "[-1, -1, 16]")) == ["E0304"]
    assert codes(src.replace("[-1, 1, 16]", "[-1, 3, 16]")) == ["E0301"]


def test_for_over_a_list_of_values():
    src = 'fn main() {\n  var s = 0.0\n  for lr in [0.1, 0.01] {\n    s = s + lr\n  }\n  print("{s}")\n}\n'
    assert codes(src) == []
    assert codes(src.replace("[0.1, 0.01]", "[0.1, 1]")) == ["E0201"]


def test_slices_inside_interpolation_are_not_format_specs():
    assert codes('fn main() {\n  let x = randn([4, 3, 2], seed=0)\n  print("{sum(x[:, 1, :])} {x[1:].sum()}")\n}\n') == []
    assert codes('fn main() {\n  let e = 1.5\n  print("{e:.3f}")\n}\n') == []


def test_letters_and_digits_beyond_ascii():
    for src in ("fn main() {\n  let é = 1\n}\n", "fn main() {\n  let a = ²\n}\n", "fn main() {\n  let a = ٣\n}\n"):
        assert codes(src) == ["E0001"], src
