"""`use "file.ail"`: programs split over several files, with diagnostics and run-time errors in the right file."""
import os
import subprocess
import sys
from pathlib import Path

from aileron.compiler import analyze

ROOT = Path(__file__).resolve().parent.parent

DATA = """fn load(path: Str) -> Result[(Tensor[f32, ?R, 8], Tensor[i64, ?R]), Str] uses {fs} {
  let d = read_csv(path, cols=9, header=true)?
  ok((cols(d, 0, 8), cast(col(d, 8), i64)))
}

fn shuffled(x: Tensor[f32, N, 8], seed: Int) -> Tensor[f32, N, 8] {
  take(x, randperm(N, seed=seed))
}

fn first(x: Tensor[f32, N, 8], k: Int) -> Tensor[f32, ?, 8] {
  x[0..k]
}

fn main() uses {io} {
  print("data.ail tests itself")
}
"""

MODEL = """use "data.ail"
model MLP {
  fc1: Linear(8 -> 64)
  fc2: Linear(64 -> 3)
}

fn forward(m: MLP, x: Tensor[f32, B, 8]) -> Tensor[f32, B, 3] {
  x |> m.fc1 |> relu |> m.fc2
}
"""

MAIN = """use "lib/data.ail"
use "lib/model.ail"

fn main() -> Result[Unit, Str] uses {io, fs, train} {
  let (x, y) = load("train.csv")?
  let (xt, yt) = load("test.csv")?
  let mu = mean(x, dim=0)
  let sd = sqrt(mean((x - mu) * (x - mu), dim=0)) + 0.000001
  let m = MLP(seed=0)
  let opt = adam(m, lr=0.01)
  for e in 0..30 {
    step(opt, cross_entropy(forward(m, (x - mu) / sd), y))
  }
  print("test_acc=" + str(accuracy(forward(m, (xt - mu) / sd), yt)))
  ok(())
}
"""


def project(tmp_path, main=MAIN, data=DATA, model=MODEL):
    (tmp_path / "lib").mkdir(exist_ok=True)
    (tmp_path / "lib" / "data.ail").write_text(data, encoding="utf-8")
    (tmp_path / "lib" / "model.ail").write_text(model, encoding="utf-8")
    f = tmp_path / "main.ail"
    f.write_text(main, encoding="utf-8")
    return f


def check(f):
    return analyze(f.read_text(encoding="utf-8"), str(f))


def test_files_are_merged_once_and_used_mains_are_dropped(tmp_path):
    r = check(project(tmp_path))
    assert r.ok, [d.to_text("x") for d in r.diags]
    assert set(r.checker.fns) == {"load", "shuffled", "first", "forward", "main"}
    assert r.checker.fns["main"].node.line < 1_000_000          # the main file's own main


def test_errors_are_reported_in_the_used_file(tmp_path):
    r = check(project(tmp_path, model=MODEL.replace("Linear(64 -> 3)", "Linear(32 -> 3)")))
    (d,) = r.diags
    assert d.code == "E0301" and d.file.endswith(os.path.join("lib", "model.ail")) and d.line == 8
    assert "lib" + os.sep + "model.ail:8:" in d.to_text("main.ail")


def test_missing_file_and_syntax_error_in_a_used_file(tmp_path):
    r = check(project(tmp_path, main=MAIN.replace("lib/data.ail", "lib/nope.ail")))
    assert [d.code for d in r.diags] == ["E0103"] and r.diags[0].file is None and r.diags[0].line == 1
    r = check(project(tmp_path, data=DATA + "fn broken( {\n"))
    assert [d.code for d in r.diags] == ["E0001"] and r.diags[0].file.endswith("data.ail")


def test_duplicate_names_across_files(tmp_path):
    r = check(project(tmp_path, main=MAIN + "\nfn forward(x: Int) -> Int { x }\n"))
    assert "E0102" in [d.code for d in r.diags]


def test_flow_messages_name_the_file(tmp_path):
    main = MAIN.replace("forward(m, (x - mu) / sd), y)", "forward(m, shuffled((x - mu) / sd, e)), y)")
    (d,) = check(project(tmp_path, main=main)).diags
    assert d.code == "E0604" and "randperm at line data.ail:7" in d.msg


def test_run_and_runtime_error_in_a_used_file(tmp_path):
    f = project(tmp_path)
    env = dict(os.environ, AILERON_BACKEND="torch", PYTHONPATH=str(ROOT))
    data_dir = ROOT / "bench" / "data" / "tabular"
    r = subprocess.run([sys.executable, "-m", "aileron", "run", str(f)], capture_output=True, text=True, env=env, cwd=data_dir)
    assert r.returncode == 0 and "test_acc=" in r.stdout, r.stderr
    f = project(tmp_path, main=MAIN.replace("  let m = MLP(seed=0)\n", "  print(shape(first(x, 100000)))\n  let m = MLP(seed=0)\n"))
    r = subprocess.run([sys.executable, "-m", "aileron", "run", str(f)], capture_output=True, text=True, env=env, cwd=data_dir)
    assert r.returncode == 1
    assert "data.ail:11: runtime error: IndexError" in r.stderr, r.stderr
    assert "x[0..k]" in r.stderr
    assert "call path: main (line 9) -> first (data.ail line 11)" in r.stderr


def test_argument_mismatch_points_at_the_parameter_in_the_other_file(tmp_path):
    model = MODEL.replace("Linear(8 -> 64)", "Linear(10 -> 64)").replace("Tensor[f32, B, 8]", "Tensor[f32, B, 10]")
    r = check(project(tmp_path, model=model))
    assert r.diags and all(d.code == "E0301" and d.file is None for d in r.diags)
    assert "parameter `x` of `forward` is declared at model.ail:7; if this argument" in r.diags[0].fix
    r = check(project(tmp_path, main=MAIN + "\nfn twice(x: Tensor[f32, B, 4]) -> Tensor[f32, B, 4] { x }\n"
                      "fn use_it(x: Tensor[f32, B, 8]) -> Tensor[f32, B, 4] { twice(x) }\n"))
    (d,) = r.diags
    assert d.code == "E0301" and d.fix is None                  # same file: no pointer
    data = DATA.replace("Tensor[f32, N, 8], k: Int) -> Tensor[f32, ?, 8]", "Tensor[f32, N, 8], k: Int) -> Tensor[f32, ?, 10]")
    r = check(project(tmp_path, data=data, main=MAIN.replace("forward(m, (xt - mu) / sd)", "forward(m, first(xt, 10))")))
    d = r.diags[0]
    assert "declared at model.ail:7; the argument comes from `first` (data.ail:10); change whichever side" in d.fix
