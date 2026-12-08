"""W0108 (rustc's unused_variables): a value computed and never used is often the bug itself."""
from aileron.compiler import analyze

SRC = """model M { fc: Linear(4 -> 3) }
fn main() {
  let d = randn([50, 4], seed=0)
  let y = randint([50], 0, 3, seed=1)
  let dt = randn([20, 4], seed=2)
  let yt = randint([20], 0, 3, seed=3)
  let m = M(seed=0)
  let opt = adam(m, lr=0.01)
  for e in 0..5 {
    step(opt, cross_entropy(m.fc(d), y))
  }
  print("test_acc={accuracy(m.fc(dt), yt)}")
}
"""


def w(src):
    return [(d.code, d.msg, d.line) for d in analyze(src).diags]


def test_clean_program_has_no_warning():
    assert w(SRC) == []          # the loop variable `e` is exempt


def test_score_against_training_labels():
    bad = SRC.replace("accuracy(m.fc(dt), yt)", "accuracy(m.fc(dt), y[0:20])")
    assert w(bad) == [("W0108", "`yt` is never used", 6)]


def test_underscore_silences_and_errors_come_first():
    bad = SRC.replace("accuracy(m.fc(dt), yt)", "accuracy(m.fc(dt), y[0:20])")
    assert w(bad.replace("let yt", "let _yt")) == []
    assert [c for c, _, _ in w(bad.replace("seed=3)", "seed=3.0)"))] == ["E0201"]   # no W0108 next to an error


def test_keyword_arguments_count_as_uses():
    assert w(SRC.replace("let opt = adam(m, lr=0.01)", "let r = 0.01\n  let opt = adam(m, lr=r)")) == []


def test_the_loss_from_step_may_go_unused():
    assert w(SRC.replace("    step(opt,", "    let loss = step(opt,")) == []


def test_tuple_bindings():
    src = SRC.replace("let dt = randn([20, 4], seed=2)\n  let yt = randint([20], 0, 3, seed=3)",
                      "let (dt, yt) = (randn([20, 4], seed=2), randint([20], 0, 3, seed=3))")
    assert w(src) == []
    assert w(src.replace("m.fc(dt)", "m.fc(d[0:20])")) == [("W0108", "`dt` is never used", 5)]
