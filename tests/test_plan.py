"""`aileron run` picks numpy for small workloads (fast start-up) and torch for large ones."""
from pathlib import Path

from aileron import plan
from aileron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent


def choose(path, cwd):
    r = analyze(path.read_text(encoding="utf-8"), str(path))
    assert r.ok
    return plan.choose(r.prog, r.checker, str(cwd))


def test_small_tabular_program_uses_numpy():
    b, est = choose(ROOT / "bench/reference/aileron/tabular.ail", ROOT / "bench/data/tabular")
    assert b == "numpy" and est["rows"] > 900 and est["epochs"] == 30


def test_large_cnn_uses_torch():
    b, est = choose(ROOT / "bench/speed/train_eval.ail", ROOT)
    assert b == "torch" and est["numpy_seconds"] > 10


def test_paths_through_parameters_are_found_and_missing_data_means_torch(tmp_path):
    b, est = choose(ROOT / "bench/reference/aileron/full.ail", ROOT / "bench/data/full")
    assert est["rows"] > 1000 and not est["unknown"]
    src = 'fn main() -> Result[Unit, Str] uses {io, fs} {\n  let p = "train" + ".data"\n' \
          '  let d = read_csv(p, cols=3)?\n  print(rows(d))\n  ok(())\n}\n'
    f = tmp_path / "m.ail"
    f.write_text(src, encoding="utf-8")
    b, est = choose(f, tmp_path)
    assert b == "torch" and est["unknown"]
