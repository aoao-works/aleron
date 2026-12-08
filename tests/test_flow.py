"""Data-flow checks (aileron/flow.py): bugs that type-check and run but give wrong results."""
from pathlib import Path

from aileron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent
TABULAR = (ROOT / "bench" / "reference" / "aileron" / "tabular.ail").read_text(encoding="utf-8")
STEP = "tot = tot + step(opt, cross_entropy(forward(m, xs[i*bs..(i+1)*bs]), ys[i*bs..(i+1)*bs]))"
PRINT_EPOCH = '          print("epoch=" + str(e) + " loss=" + str(tot / float(n / bs)))\n'


def codes(src):
    # snippets bind values only to assert their types: unused bindings (W0108) are tested in test_unused.py
    return [d.code for d in analyze(src).diags if d.code != "W0108"]


def mutate(old, new, src=TABULAR):
    assert src.count(old) == 1, old
    return src.replace(old, new)


def test_reference_is_clean():
    assert codes(TABULAR) == []


def test_unshuffled_targets_are_an_error():
    d = analyze(mutate("ys[i*bs..(i+1)*bs]))", "y[i*bs..(i+1)*bs]))")).diags
    assert [x.code for x in d] == ["E0604"]
    assert "shuffled by randperm at line 26" in d[0].msg and "original order" in d[0].msg
    assert "take(y, p)" in d[0].fix


def test_same_permutation_on_both_sides_is_fine():
    src = mutate(STEP, "let idx = p[i*bs..(i+1)*bs]\n            "
                       "tot = tot + step(opt, cross_entropy(forward(m, take(xn, idx)), take(y, idx)))")
    assert codes(src) == []


def test_test_set_normalized_with_its_own_statistics():
    src = mutate("let xt = (cols(te, 0, 8) - mu) / sd",
                 "let xt = (cols(te, 0, 8) - mean(cols(te, 0, 8), dim=0)) / sd")
    d = analyze(src).diags
    assert [x.code for x in d] == ["E0602"]
    assert "mean(..., dim=0) of test data" in d[0].msg


def test_training_on_test_data():
    d = analyze(mutate(STEP, "tot = tot + step(opt, cross_entropy(forward(m, xt), yt))")).diags
    assert [x.code for x in d] == ["E0601"]
    assert '"test.csv"' in d[0].msg


def test_training_on_test_data_through_a_function():
    src = mutate("fn main()", "fn fit(m: MLP, x: Tensor[f32, N, 8], y: Tensor[i64, N]) uses {train} {\n"
                 "  let opt = adam(m, lr=0.01)\n  step(opt, cross_entropy(forward(m, x), y))\n}\n\nfn main()")
    assert codes(mutate("        let opt = adam(m, lr=0.01)\n", "        fit(m, xt, yt)\n        let opt = adam(m, lr=0.01)\n", src)) == ["E0601"]
    assert codes(mutate("        let opt = adam(m, lr=0.01)\n", "        fit(m, xn, y)\n        let opt = adam(m, lr=0.01)\n", src)) == []


def test_test_file_through_a_path_variable():
    src = mutate('match read_csv("test.csv", cols=9, header=true)', 'match read_csv(dir + "test.csv", cols=9, header=true)')
    src = mutate("fn main() uses {io, fs, train} {\n", 'fn main() uses {io, fs, train} {\n  let dir = "data/"\n', src)
    assert codes(mutate(STEP, "tot = tot + step(opt, cross_entropy(forward(m, xt), yt))", src)) == ["E0601"]


def test_model_selection_on_test_data():
    stop = PRINT_EPOCH + "          if accuracy(forward(m, xt), yt) > 0.9 { break }\n"
    assert codes(mutate(PRINT_EPOCH, stop)) == ["E0603"]
    report = PRINT_EPOCH + '          if accuracy(forward(m, xt), yt) > 0.9 { print("good") }\n'
    assert codes(mutate(PRINT_EPOCH, report)) == []


def test_softmax_before_cross_entropy():
    for f in ("softmax", "sigmoid", "log_softmax"):
        src = mutate("cross_entropy(forward(m, xs[i*bs..(i+1)*bs])", f"cross_entropy({f}(forward(m, xs[i*bs..(i+1)*bs]))")
        d = analyze(src).diags
        assert [x.code for x in d] == ["E0307"], f
        assert f"remove {f}(...)" in d[0].fix


def test_probabilities_through_a_function_and_log():
    src = mutate("x |> m.fc1 |> relu |> m.fc2", "log(softmax(x |> m.fc1 |> relu |> m.fc2))")
    assert codes(src) == ["E0307"]
    # accuracy on probabilities is fine (argmax is unchanged)
    src = mutate('print("test_acc=" + str(accuracy(forward(m, xt), yt)))',
                 'print("test_acc=" + str(accuracy(softmax(forward(m, xt)), yt)))')
    assert codes(src) == []


DROPOUT = """
model Net {
  fc1: Linear(16 -> 64)
  drop: Dropout(0.5)
  fc2: Linear(64 -> 3)
}
fn forward(m: Net, x: Tensor[f32, B, 16]) -> Tensor[f32, B, 3] {
  x |> m.fc1 |> relu |> m.drop |> m.fc2
}
fn main() uses {io, train} {
  let x = randn([256, 16], seed=1)
  let y = argmax(x @ randn([16, 3], seed=2), dim=1)
  let m = Net(seed=0)
  let opt = adam(m, lr=0.01)
  for i in 0..100 {
    let loss = cross_entropy(forward(m, x), y)
    step(opt, loss)
  }
  let logits = forward(m, x)
  print("same", item(mse(logits, forward(m, x))), "acc", accuracy(logits, y))
}
"""


def test_evaluation_calls_run_without_autograd_and_dropout(capsys):
    from aileron.compiler import build
    code, r = build(DROPOUT)
    assert r.ok
    assert "loss = _rt.b_cross_entropy(logits=forward(m, x), target=y)" in code      # training: autograd, dropout on
    assert "logits = _rt.no_grad(lambda: forward(m, x))" in code                     # evaluation: neither
    for backend in ("torch", "numpy"):
        import os
        import subprocess
        import sys
        env = dict(os.environ, AILERON_BACKEND=backend, PYTHONPATH=str(ROOT))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env).stdout
        assert out.startswith("same 0 acc "), (backend, out)
        assert float(out.split()[-1]) > 0.9, (backend, out)


def test_dropout_needs_a_probability():
    assert codes("model M { d: Dropout(0.1) }") == []
    for bad in ("Dropout(1.5)", "Dropout(2)"):
        assert codes(f"model M {{ d: {bad} }}") == ["E0201"]
    assert codes("model M { fc: Linear(0.5 -> 3) }") == ["E0201"]


HOLDOUT = (ROOT / "bench" / "reference" / "aileron" / "holdout.ail").read_text(encoding="utf-8")
DECIDE = "let acc = accuracy(forward(m, xv), yv)"


def test_holdout_reference_is_clean():
    assert codes(HOLDOUT) == []


def test_early_stopping_on_training_rows_is_a_warning():
    d = analyze(mutate(DECIDE, "let acc = accuracy(forward(m, xn), y)", HOLDOUT)).diags
    # W0108 sees the same bug from the other side: the validation rows are read and never used
    assert [(x.code, x.msg) for x in d if x.code == "W0108"] == [("W0108", "`xv` is never used"), ("W0108", "`yv` is never used")]
    d = [x for x in d if x.code != "W0108"]
    assert [x.code for x in d] == ["W0605"]
    assert "training rows" in d[0].msg and "shuffle" in d[0].fix
    # the whole file before the split also contains the training rows
    src = mutate(DECIDE, "let acc = accuracy(forward(m, (cols(all, 0, 8) - mu) / sd), cast(col(all, 8), i64))", HOLDOUT)
    assert codes(src) == ["W0605"]


def test_split_by_take_and_index_slices_is_fine():
    src = mutate("  let tr = sh[0..640]\n  let va = sh[640..800]\n",
                 "  let tr = take(all, p0[0..640])\n  let va = take(all, p0[640..800])\n", HOLDOUT)
    assert codes(src) == []
    src2 = mutate("  let va = take(all, p0[640..800])\n", "  let va = take(all, p0[0..160])\n", src)
    assert codes(src2) == ["W0605"]   # validation rows 0..160 are inside the training rows 0..640
    src3 = mutate("  let va = take(all, p0[640..800])\n", "  let va = take(all, p0[600..800])\n", src)
    assert codes(src3) == ["W0605"]   # overlap 600..640
    src4 = mutate("  let va = take(all, p0[640..800])\n", "  let va = take(all, p0[640:])\n", src)
    assert codes(src4) == []          # Python spelling, disjoint


def test_python_spellings_slices_and_methods():
    from aileron.compiler import analyze
    src = ('fn main() {\n  let d = randn([100, 11], seed=0)\n  let tr = d[:80]\n  let va = d[80:]\n'
           '  let x = tr[:, 0:10]\n  let mu = x.mean(dim=0)\n'
           '  let z = randn([8, 4, 32], seed=0).reshape([-1, 2, 16]).transpose(1, 2)\n'
           '  let a: Tensor[f32, 20, 11] = va\n  let b: Tensor[f32, 10] = mu\n  let c: Tensor[f32, 32, 16, 2] = z\n'
           '  print("{shape(a)} {shape(b)} {shape(c)} {x.std(dim=0).sum().item()}")\n}\n')
    r = analyze(src, "t.ail")
    assert [d.code for d in r.diags] == [], [d.to_text("t") for d in r.diags]


def test_copy_snapshots_a_model():
    src = HOLDOUT.replace("  var test_at_best = 0.0\n", "  var best_m = copy(m)\n")
    src = src.replace("      test_at_best = accuracy(forward(m, xt), yt)\n", "      best_m = copy(m)\n")
    src = src.replace('str(test_at_best)', 'str(accuracy(forward(best_m, xt), yt))')
    assert codes(src) == []
    assert "E0201" in codes(src.replace("var best_m = copy(m)", "var best_m = copy(xn)"))
    from aileron.compiler import build
    import os
    import subprocess
    import sys
    code, r = build(src)
    assert r.ok
    for backend in ("torch", "numpy"):
        env = dict(os.environ, AILERON_BACKEND=backend, PYTHONPATH=str(ROOT))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                             cwd=ROOT / "bench" / "data" / "holdout").stdout
        assert "test_acc=0.955" in out, (backend, out)


FULL = (ROOT / "bench" / "reference" / "aileron" / "full.ail").read_text(encoding="utf-8")
REPORT = 'print("test_acc=" + str(test_at_best))'


def test_full_reference_is_clean():
    assert codes(FULL) == []


def test_reporting_the_last_epoch_after_selecting_a_best_one():
    d = analyze(mutate(REPORT, 'print("test_acc=" + str(accuracy(forward(m, xt), yt)))', FULL)).diags
    assert [x.msg for x in d if x.code == "W0108"] == ["`test_at_best` is never used"]
    d = [x for x in d if x.code != "W0108"]
    assert [x.code for x in d] == ["W0606"]
    assert "line 44" in d[0].msg and "copy(m)" in d[0].fix


def test_reporting_a_snapshot_or_a_retrained_model_is_fine():
    src = mutate("  var test_at_best = 0.0\n", "  var best_m = copy(m)\n", FULL)
    src = mutate("      test_at_best = accuracy(forward(m, xt), yt)\n", "      best_m = copy(m)\n", src)
    assert codes(mutate(REPORT, 'print("test_acc=" + str(accuracy(forward(best_m, xt), yt)))', src)) == []
    # retrained afterwards without a selection: the model is no longer past its best
    retrain = ('for e2 in 0..best_epoch + 1 {\n    step(opt, cross_entropy(forward(m, xn), y))\n  }\n'
               '  print("test_acc=" + str(accuracy(forward(m, xt), yt)))')
    assert codes(mutate(REPORT, retrain, FULL)) == []
    # selecting on test data is already E0603: no second diagnostic
    sel = mutate("let acc = accuracy(forward(m, xv), yv)", "let acc = accuracy(forward(m, xt), yt)", FULL)
    assert codes(mutate(REPORT, 'print("test_acc=" + str(accuracy(forward(m, xt), yt)))', sel)) == ["E0603"]


OLD_LOOP = """          let p = randperm(n, seed=e)
          let xs = take(xn, p)
          let ys = take(y, p)
          var tot = 0.0
          for i in 0..n / bs {
            tot = tot + step(opt, cross_entropy(forward(m, xs[i*bs..(i+1)*bs]), ys[i*bs..(i+1)*bs]))
          }"""
BATCHED = mutate(OLD_LOOP, """          var tot = 0.0
          for (xb, yb) in batches((xn, y), size=bs, seed=e) {
            tot = tot + step(opt, cross_entropy(forward(m, xb), yb))
          }""")


def test_batches_keeps_the_data_flow_facts():
    assert codes(BATCHED) == []
    # one tensor shuffled, its targets not: rows in different orders
    src = mutate("for (xb, yb) in batches((xn, y), size=bs, seed=e) {", "for (xb, yb) in batches((xn, y), size=bs) {", BATCHED)
    assert codes(src) == []
    src = mutate("for (xb, yb) in batches((xn, y), size=bs, seed=e) {\n            tot = tot + step(opt, cross_entropy(forward(m, xb), yb))",
                 "for (xb) in batches(xn, size=bs, seed=e) {\n            tot = tot + step(opt, cross_entropy(forward(m, xb), y[0..bs]))", BATCHED)
    d = analyze(src).diags
    assert [x.code for x in d] == ["E0604"] and "shuffled by batches at line 27" in d[0].msg
    assert "batches((x, y)" in d[0].fix
    # training on test data through batches
    assert codes(mutate("batches((xn, y),", "batches((xt, yt),", BATCHED)) == ["E0601"]
    # early stopping on the rows the batches came from
    stop = PRINT_EPOCH + "          if accuracy(forward(m, xn), y) > 0.99 { break }\n"
    assert codes(mutate(PRINT_EPOCH, stop, BATCHED)) == codes(mutate(PRINT_EPOCH, stop)) == ["W0605", "W0606"]


def test_std_is_a_statistic_like_mean():
    src = mutate("let sd = sqrt(mean((x - mu) * (x - mu), dim=0)) + 0.000001", "let sd = std(x, dim=0) + 0.000001")
    assert codes(src) == []
    bad = mutate("let xt = (cols(te, 0, 8) - mu) / sd", "let xt = (cols(te, 0, 8) - mu) / std(cols(te, 0, 8), dim=0)", src)
    d = analyze(bad).diags
    assert [x.code for x in d] == ["E0602"] and "std(..., dim=0) of test data" in d[0].msg


def test_shuffle_keeps_rows_paired_and_splits_stay_apart():
    src = mutate("  let p0 = randperm(rows(all), seed=123)\n  let sh = take(all, p0)\n", "  let sh = shuffle(all, seed=123)\n", HOLDOUT)
    assert codes(src) == []
    assert codes(mutate(DECIDE, "let acc = accuracy(forward(m, xn), y)", src)) == ["W0605"]
    # shuffling the inputs only
    bad = mutate("          let ys = take(y, p)\n", "", TABULAR)
    bad = mutate("          let xs = take(xn, p)\n", "          let (xs, ys) = (shuffle(xn, seed=e), y)\n", bad)
    d = analyze(bad).diags
    assert [x.code for x in d] == ["E0604"] and "shuffled by shuffle" in d[0].msg and "batches((x, y)" in d[0].fix
    ok = mutate("          let ys = take(y, p)\n", "", TABULAR)
    assert codes(mutate("          let xs = take(xn, p)\n", "          let (xs, ys) = shuffle((xn, y), seed=e)\n", ok)) == []


def test_a_frozen_encoder_feeding_the_loss_is_not_trained_by_the_selection_loop():
    """t105 semi: the head is trained (its optimizer holds only the head) on features of a pretrained encoder;
    the loop selects the best head with copy, so a test score with the copy and the encoder is fine. The
    head itself as trained last is still W0606."""
    def src(final):
        return f'''model Enc {{
  fc: Linear(4 -> 3)
  fn forward(self, x) {{ self.fc(x) }}
}}
model Head {{
  fc: Linear(3 -> 2)
  fn forward(self, x) {{ self.fc(x) }}
}}
fn main() {{
  let d = read_csv("train.csv", cols=4, header=true)?
  let y = cast(d[:, 0] > 0.0, i64)
  let te = read_csv("test.csv", cols=4, header=true)?
  let yt = cast(te[:, 0] > 0.0, i64)
  let enc = Enc(seed=0)
  let eo = adam(enc, lr=0.01)
  for e in 0..3 {{ step(eo, mse(enc(d), enc(d) * 0.0)) }}
  let h = enc(d[0..80])
  let hv = enc(d[80..100])
  let head = Head(seed=1)
  let opt = adam(head, lr=0.01)
  var best = copy(head)
  var best_acc = -1.0
  for e in 0..10 {{
    step(opt, cross_entropy(head(h), y[0..80]))
    let acc = accuracy(head(hv), y[80..100])
    if acc > best_acc {{
      best_acc = acc
      best = copy(head)
    }}
  }}
  print(str(accuracy({final}(enc(te)), yt)))
}}
'''
    assert codes(src("best")) == []
    assert codes(src("head")) == ["W0606"]
