"""General-purpose features: struct, enum + match, while, Dict, and text functions."""
import os
import subprocess
import sys
from pathlib import Path

from aleron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent

PROGRAM = """struct Point {
  x: Float
  y: Float
}

enum Shape {
  Circle(Float)
  Rect(Float, Float)
  Empty
}

fn area(s: Shape) -> Float {
  match s {
    Circle(r) => 3.0 * r * r
    Rect(w, h) => w * h
    Empty => 0.0
  }
}

fn collatz(n: Int) -> Int {
  var x = n
  var steps = 0
  while x != 1 {
    if x % 2 == 0 {
      x = x / 2
    } else {
      x = 3 * x + 1
    }
    steps = steps + 1
  }
  steps
}

fn count_words(text: Str) -> Dict[Str, Int] {
  var counts = dict_new()
  for w in str_split(str_lower(text), " ") {
    let c = match dict_get(counts, w) {
      ok(n) => n + 1
      err(_) => 1
    }
    counts = dict_put(counts, w, c)
  }
  counts
}

fn main() {
  let p = Point(x=1.5, y=2.0)
  print("p={p} x={p.x}")
  let shapes = [Shape.Circle(1.0), Shape.Rect(2.0, 3.0), Shape.Empty]
  for s in shapes {
    print(s, area(s))
  }
  print("collatz", collatz(27))
  let counts = count_words("The cat and the hat")
  for k in dict_keys(counts) {
    print(k, dict_get(counts, k)?)
  }
  print(len(counts), dict_has(counts, "dog"), len(dict_remove(counts, "the")), str_join(["a", "b"], "-"))
  let n = parse_int(" 42 ")?
  print(n + 1, str_trim("  hi  "), str_replace("a-b", "-", "+"), "csv".str_upper(), str_slice("abcdef", 1, 3))
  match parse_float("x") {
    ok(v) => print(v)
    err(e) => print("bad", e)
  }
}
"""

EXPECTED = """p=Point(x=1.5, y=2) x=1.5
Circle(1) 3
Rect(2, 3) 6
Empty 0
collatz 111
the 2
cat 1
and 1
hat 1
4 false 3 a-b
43 hi a+b CSV bc
bad not a number: 'x'
"""


def codes(src):
    return [d.code for d in analyze(src).diags]


def test_general_features_check_and_run(tmp_path):
    assert codes(PROGRAM) == []
    f = tmp_path / "p.ale"
    f.write_text(PROGRAM, encoding="utf-8")
    env = dict(os.environ, ALERON_BACKEND="numpy", PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, "-m", "aleron", "run", str(f)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    out = [l for l in p.stdout.splitlines() if not l.startswith("//")]
    assert "\n".join(out) + "\n" == EXPECTED


def test_enum_match_must_be_exhaustive():
    src = """enum Shape {
  Circle(Float)
  Empty
}
fn area(s: Shape) -> Float {
  match s {
    Circle(r) => r
  }
}
"""
    assert codes(src) == ["E0501"]


def test_enum_pattern_arity_and_unknown_variant():
    src = """enum Shape {
  Rect(Float, Float)
  Empty
}
fn area(s: Shape) -> Float {
  match s {
    Rect(w) => w
    Square => 0.0
    _ => 0.0
  }
}
fn main() {
  print(area(Shape.Rect(1.0)), area(Shape.Square))
}
"""
    assert sorted(codes(src)) == ["E0101", "E0101", "E0201", "E0202"]


def test_struct_fields_are_checked():
    src = """struct Point {
  x: Float
  y: Float
}
fn main() {
  let p = Point(x=1)
  print(p.z)
}
"""
    assert sorted(codes(src)) == ["E0101", "E0201", "E0202"]


def test_dict_keys_and_values_have_one_type():
    src = """fn main() {
  var d = dict_new()
  d = dict_put(d, "a", 1)
  d = dict_put(d, 2, 1)
  d = dict_put(d, "b", 1.0)
  print(len(d))
}
"""
    assert codes(src) == ["E0201", "E0201"]


def test_while_needs_a_bool_and_break_works():
    assert codes("fn main() {\n  while 1 {\n    break\n  }\n}\n") == ["E0201"]
    assert codes("fn main() {\n  var i = 0\n  while true {\n    i = i + 1\n    if i > 3 {\n      break\n    }\n  }\n  print(i)\n}\n") == []


def test_text_functions_check_their_arguments():
    d = analyze("fn main() {\n  print(str_split(3, \",\"))\n}\n").diags
    assert [x.code for x in d] == ["E0201"]
    assert d[0].fix == "str(x) makes a Str"


def test_result_match_rejects_variant_patterns():
    src = """fn main() {
  match parse_int("1") {
    ok(v) => print(v)
    Circle(r) => print(r)
  }
}
"""
    assert "E0201" in codes(src)


DATA = """model Net {
  l: Linear(4 -> 2)
}
struct Split {
  xtr: Tensor[f32, ?A, 4]
  xte: Tensor[f32, ?B, 4]
}
fn main() {
  let d = read_csv("train.csv", cols=5)?
  let t = read_csv("test.csv", cols=5)?
  let s = Split(xtr=cols(d, 0, 4), xte=cols(t, 0, 4))
  let y = cast(col(d, 4), i64)
  let m = Net(seed=0)
  let opt = adam(m, lr=0.01)
  step(opt, cross_entropy(m.l(TRAIN), LABELS))
  print(accuracy(m.l(s.xte), cast(col(t, 4), i64)))
}
"""


def test_struct_fields_keep_their_own_data_lineage():
    # one struct holding training and test data: training on s.xtr is clean (no false positive)
    assert codes(DATA.replace("TRAIN", "s.xtr").replace("LABELS", "y")) == []
    # training on s.xte is training on test data
    assert codes(DATA.replace("TRAIN", "s.xte").replace("LABELS", "cast(col(t, 4), i64)")) == ["E0601"]


def test_struct_fields_share_named_run_time_sizes():
    src = """struct Data {
  x: Tensor[f32, ?N, 4]
  y: Tensor[i64, ?N]
}
model Net {
  l: Linear(4 -> 2)
}
fn load(path: Str) -> Result[Data, Str] {
  let d = read_csv(path, cols=5)?
  ok(Data(x=cols(d, 0, 4), y=cast(col(d, 4), i64)))
}
fn main() {
  let tr = load("train.csv")?
  let m = Net(seed=0)
  print(accuracy(m.l(tr.x), tr.y), shape(tr.x + tr.x))
}
"""
    assert codes(src) == []
    # with a plain `?` the two sizes are unrelated, so the rows of x and y cannot be assumed equal
    assert codes(src.replace("?N", "?")) == ["E0301"]


def test_structs_and_enums_compare_with_eq():
    src = """struct P {
  a: Int
}
enum M {
  Fast
  Slow(Int)
}
fn main() {
  print(P(a=1) == P(a=1), M.Slow(1) != M.Fast)
}
"""
    assert codes(src) == []


def test_containers_print_in_aleron_style(tmp_path):
    src = """struct Odd {
  _name: Str
}
fn main() {
  var d = dict_new()
  d = dict_put(d, "k", [true, false])
  print(d, [1.5, 2.0], ("x", 1), Odd(_name="n"))
}
"""
    f = tmp_path / "p.ale"
    f.write_text(src, encoding="utf-8")
    env = dict(os.environ, ALERON_BACKEND="numpy", PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, "-m", "aleron", "run", str(f)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[-1] == '{"k": [true, false]} [1.5, 2] ("x", 1) Odd(_name=n)'
