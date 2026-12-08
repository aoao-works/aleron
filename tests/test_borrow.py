"""E0605 (after Rust's borrow checker): an optimizer updates the model it was created from, and only that one."""
from aileron.compiler import analyze

SRC = """model Head { fc: Linear(8 -> 3) }
model M {
  body: Linear(4 -> 8)
  head: Head
  fn forward(self, x) { x |> self.body |> relu |> self.head.fc }
}
fn fit(m, opt, x, y) {
  for e in 0..5 {
    step(opt, cross_entropy(m(x), y))
  }
}
fn main() {
  let x = randn([50, 4], seed=0)
  let y = randint([50], 0, 3, seed=1)
  var m = M(seed=0)
  let opt = adam(m, lr=0.01)
  fit(m, opt, x, y)
  let best = copy(m)
  print("{accuracy(m(x), y)} {accuracy(best(x), y)}")
}
"""


def codes(src):
    return [(d.code, d.line) for d in analyze(src).diags]


def test_optimizer_and_model_agree():
    assert codes(SRC) == []
    # an optimizer over a part of the model (fine-tuning the head) is fine
    assert codes(SRC.replace("adam(m, lr=0.01)", "adam(m.head, lr=0.01)")) == []


def test_loss_from_a_snapshot():
    bad = SRC.replace("  fit(m, opt, x, y)\n  let best = copy(m)", "  let best = copy(m)\n  fit(best, opt, x, y)")
    d = analyze(bad).diags
    assert [x.code for x in d] == ["E0605"]
    assert "`M(...)` (line 15)" in d[0].msg and "`copy(...)` (line 17)" in d[0].msg and "step changes nothing" in d[0].msg


def test_model_recreated_after_the_optimizer():
    bad = SRC.replace("  fit(m, opt, x, y)", "  m = M(seed=1)\n  fit(m, opt, x, y)")
    assert codes(bad) == [("E0605", 9)]
    # re-creating the optimizer with it is the fix
    good = bad.replace("let opt = adam(m, lr=0.01)", "var opt = adam(m, lr=0.01)").replace(
        "  m = M(seed=1)\n", "  m = M(seed=1)\n  opt = adam(m, lr=0.01)\n")
    assert codes(good) == []
