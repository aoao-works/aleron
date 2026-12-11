"""`aleron run`: run-time failures are reported at the .ale line, and training stops at the first nan/inf loss."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DIVERGES = """model Reg { fc: Linear(8 -> 1) }

fn fit(m: Reg, x: Tensor[f32, N, 8], y: Tensor[f32, N, 1]) uses {train} {
  let opt = sgd(m, lr=10.0)
  for i in 0..300 {
    step(opt, mse(m.fc(x), y))
  }
}

fn main() uses {io, train} {
  let x = randn([256, 8], seed=1)
  let y = x @ randn([8, 1], seed=2)
  let m = Reg(seed=0)
  fit(m, x, y)
  print("done")
}
"""

OUT_OF_RANGE = """fn main() uses {io} {
  let x = randn([10, 3], seed=1)
  let n = 20
  print(shape(take(x, randperm(n, seed=0))))
}
"""


def run(tmp_path, src, backend):
    f = tmp_path / "p.ale"
    f.write_text(src, encoding="utf-8")
    env = dict(os.environ, ALERON_BACKEND=backend, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-m", "aleron", "run", str(f)], capture_output=True, text=True, env=env, cwd=tmp_path)


def test_divergence_stops_at_the_step_line(tmp_path):
    for backend in ("torch", "numpy"):
        r = run(tmp_path, DIVERGES, backend)
        assert r.returncode == 1, backend
        assert "done" not in r.stdout
        assert "p.ale:6: runtime error: Diverged: loss is" in r.stderr, r.stderr
        assert "call path: main (line 14) -> fit (line 6)" in r.stderr
        assert "Traceback" not in r.stderr


def test_index_error_reports_the_aleron_line(tmp_path):
    r = run(tmp_path, OUT_OF_RANGE, "torch")
    assert r.returncode == 1
    assert "p.ale:4: runtime error: IndexError" in r.stderr, r.stderr
    assert "print(shape(take(x, randperm(n, seed=0))))" in r.stderr
    assert "call path" not in r.stderr


def test_index_out_of_range_on_another_dim(tmp_path):
    src = "fn main() uses {io} {\n  let x = randn([3, 4], seed=1)\n  let k = int(item(sum(ones([4]))))\n  print(shape(x[.., k]))\n}\n"
    for backend in ("torch", "numpy"):
        r = run(tmp_path, src, backend)
        assert r.returncode == 1
        assert "p.ale:4: runtime error: IndexError: index 4 is out of range for dim 1 of size 4" in r.stderr, r.stderr


CONCAT = """const WIDTH = 3
fn main() uses {io} {
  let a = ones([2, WIDTH])
  let b = zeros([2, 2])
  let c = concat([a, b], dim=1)
  print(shape(c), item(sum(c)), WIDTH * 2)
}
"""


def test_constants_and_concat_run_on_both_backends(tmp_path):
    for backend in ("torch", "numpy"):
        r = run(tmp_path, CONCAT, backend)
        assert r.returncode == 0, r.stderr
        assert r.stdout.split() == ["[2,", "5]", "6", "6"], r.stdout


def test_string_interpolation_runs(tmp_path):
    src = 'fn main() uses {io} {\n  let e = 3\n  print("epoch={e} loss={0.1234567} ok={e > 2} {{x}}")\n}\n'
    for backend in ("torch", "numpy"):
        r = run(tmp_path, src, backend)
        assert r.stdout.strip() == "epoch=3 loss=0.123457 ok=true {x}", r.stderr


BATCH_SAME = """fn main() uses {io} {
  let x = randn([50, 3], seed=0)
  let y = randint([50], 0, 4, seed=1)
  let p = randperm(50, seed=7)
  let xs = take(x, p)
  let ys = take(y, p)
  for (xb, yb) in batches((x, y), size=8, seed=7) {
    print("{item(sum(xb))} {item(sum(cast(yb, f32)))}")
  }
  for i in 0..50 / 8 {
    print("{item(sum(xs[i*8..(i+1)*8]))} {item(sum(cast(ys[i*8..(i+1)*8], f32)))}")
  }
  for xb in batches(x, size=20) {
    print(rows(xb))
  }
}
"""


def test_batches_equal_randperm_take_and_slices(tmp_path):
    for backend in ("torch", "numpy"):
        r = run(tmp_path, BATCH_SAME, backend)
        assert r.returncode == 0, r.stderr
        lines = r.stdout.splitlines() + [""]
        assert lines[:6] == lines[6:12] and lines[12:14] == ["20", "20"] and lines[14] == "", (backend, r.stdout)


SHUFFLE_SAME = """fn main() uses {io} {
  let x = randn([10, 3], seed=0)
  let y = randint([10], 0, 4, seed=1)
  let (xs, ys) = shuffle((x, y), seed=5)
  let p = randperm(10, seed=5)
  print(item(sum(xs - take(x, p))), item(sum(cast(ys - take(y, p), f32))), item(sum(shuffle(x, seed=5) - xs)))
}
"""


def test_shuffle_equals_randperm_take(tmp_path):
    for backend in ("torch", "numpy"):
        r = run(tmp_path, SHUFFLE_SAME, backend)
        assert r.returncode == 0 and r.stdout.split() == ["0", "0", "0"], (backend, r.stdout, r.stderr)


def test_check_types_lists_locals(tmp_path):
    f = tmp_path / "t.ale"
    f.write_text("fn main() {\n  let x = randn([8, 3], seed=0)\n  let _s = sum(x, dim=1)\n}\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "aleron", "check", "--types", str(f)], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert r.returncode == 0
    assert r.stdout.split("\n")[:4] == ["ok", "fn main -> Unit", "  2  x: Tensor[f32, 8, 3]", "  3  _s: Tensor[f32, 8]"], r.stdout


SAVE = """model Net {
  fc1: Linear(4 -> 8)
  norm: LayerNorm(8)
  fc2: Linear(8 -> 2)
}

fn forward(m, x) { x |> m.fc1 |> relu |> m.norm |> m.fc2 }

fn main() {
  let x = randn([3, 4], seed=1)
  let m = Net(seed=7)
  save_model(m, "w.npz")?
  let back = load_model(Net, "w.npz")?
  print(item(sum(forward(m, x) - forward(back, x))))
  let other = load_model(Other, "w.npz")?
  print("unreachable")
}

model Other { fc1: Linear(4 -> 16) }
"""


def test_save_load_roundtrip_and_shape_mismatch(tmp_path):
    for backend in ("numpy", "torch"):
        r = run(tmp_path, SAVE.replace('"w.npz"', f'"{(tmp_path / "w.npz").as_posix()}"'), backend)
        lines = r.stdout.splitlines()
        assert lines[0] == "0", (backend, r.stdout, r.stderr)
        assert lines[1].startswith("error: ") and "does not hold a Other" in lines[1] and "fc1.weight" not in lines[1] \
            or "fc1.weight is [8, 4], but Other needs [16, 4]" in lines[1], lines
        assert r.returncode == 1


def test_saved_weights_load_on_the_other_backend(tmp_path):
    """The file uses PyTorch state_dict names and layout on both backends."""
    import numpy as np
    w = tmp_path / "w.npz"
    src = SAVE.split("fn main()")[0] + f"""fn main() {{
  save_model(Net(seed=3), "{w.as_posix()}")?
}}
"""
    assert run(tmp_path, src, "numpy").returncode == 0
    z = np.load(w)
    assert sorted(z.files) == ["fc1.bias", "fc1.weight", "fc2.bias", "fc2.weight", "norm.bias", "norm.weight"]
    assert z["fc1.weight"].shape == (8, 4)          # [out, in], as torch.nn.Linear


def test_untyped_fn_that_is_never_called_compiles(tmp_path):
    src = 'model Net { fc: Linear(4 -> 2) }\nfn forward(m, x) { x |> m.fc |> relu }\nfn main() { print("hi") }\n'
    r = run(tmp_path, src, "numpy")
    assert r.returncode == 0 and r.stdout == "hi\n", r.stderr


def test_model_with_parameters_runs_and_reloads(tmp_path):
    w = (tmp_path / "w.npz").as_posix()
    src = f"""model Bag(vocab: Int) {{
  emb: Embedding(vocab -> 4)
  fc: Linear(4 -> 2)
}}
fn main() {{
  let v = 7
  let m = Bag(vocab=v, seed=0)
  let x = randint([3, 5], 0, 7, seed=1)
  save_model(m, "{w}")?
  let back = load_model(Bag, "{w}", vocab=v)?
  print(item(max(abs(mean(m.emb(x), dim=1) - mean(back.emb(x), dim=1)))))
  let wrong = load_model(Bag, "{w}", vocab=8)?
}}
"""
    for backend in ("numpy", "torch"):
        r = run(tmp_path, src, backend)
        lines = r.stdout.splitlines()
        assert lines[0] == "0", (backend, r.stdout, r.stderr)
        assert "emb.weight is [7, 4], but Bag needs [8, 4]" in lines[1], lines
