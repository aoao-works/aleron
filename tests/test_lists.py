"""List[T]: per-epoch metrics and sweep results kept as values (push, len, xs[i], xs[a..b], for x in xs)."""
import os
import subprocess
import sys
from pathlib import Path

from aileron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent

LISTS = """fn main() uses {io} {
  var h = []
  var res = []
  for e in 0..5 {
    let acc = float(e) * 0.5
    h = push(h, acc)
    res = push(res, (acc, 0.1, e))
  }
  var best = -1.0
  var at = 0
  for r in res[1:] {
    let (a, _, e) = r
    if a > best {
      best = a
      at = e
    }
  }
  var s = 0.0
  for a in h[0..2] {
    s = s + a
  }
  let lrs = [0.03, 0.003]
  print("{len(h)} {max(h)} {min(h)} {sum(h)} {mean(h)} {best} {at} {s} {h[1]} {lrs[1]}")
}
"""

SELECT = """model Net {
  l: Linear(4 -> 3)
}
fn main() uses {io, train, fs} {
  let d = read_csv("train.csv", cols=5)?
  let dt = read_csv("test.csv", cols=5)?
  let x = cols(d, 0, 4)
  let y = cast(col(d, 4), i64)
  let xt = cols(dt, 0, 4)
  let yt = cast(col(dt, 4), i64)
  let m = Net(seed=0)
  let opt = adam(m, lr=0.01)
  var h = []
  var t = []
  for e in 0..10 {
    step(opt, cross_entropy(m.l(x), y))
    h = push(h, accuracy(m.l(x), y))
    t = push(t, (accuracy(m.l(xt), yt), e))
  }
  var best = -1.0
  var at = 0
  for i in 0..len(h) {
    if h[i] > best {
      best = h[i]
      at = i
    }
  }
  var bt = -1.0
  var be = 0
  for r in t {
    let (a, e) = r
    if a > bt {
      bt = a
      be = e
    }
  }
  print("{at} {bt} {be}")
}
"""


def codes(src):
    return [d.code for d in analyze(src).diags]


def test_lists_check_and_run(tmp_path):
    assert codes(LISTS) == []
    f = tmp_path / "p.ail"
    f.write_text(LISTS, encoding="utf-8")
    env = dict(os.environ, AILERON_BACKEND="numpy", PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, "-m", "aileron", "run", str(f)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    assert p.stdout.split()[-10:] == ["5", "2", "0", "5", "1", "2", "4", "0.5", "0.5", "0.003"]


def test_selection_through_lists_is_still_checked():
    # a history of training accuracies (W0605) and a list of (test accuracy, epoch) pairs (E0603)
    assert sorted(codes(SELECT)) == ["E0603", "W0605"]


def test_list_items_have_one_type():
    src = """fn main() uses {io} {
  var h = []
  h = push(h, 1.0)
  h = push(h, "a")
  print(len(h))
}
"""
    assert codes(src) == ["E0201"]


def test_len_of_a_tensor_points_to_rows():
    d = [d for d in analyze("""fn main() uses {io} {
  print(len(randn([3, 2], seed=0)))
}
""").diags]
    assert d[0].code == "E0201" and "rows(x)" in (d[0].fix or "")
