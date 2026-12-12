"""Bug-injection experiment: when is each realistic ML bug noticed, in Python vs Aleron?

For each mutation of the reference solutions:
  Python: pyflakes (static)  -> run
  Aleron:   aleron check (static) -> run
Outcome per language: static (caught before running), warned (ran, but `aleron check` warned about the bug
with a data-flow warning W06xx), crash (after N seconds of running),
wrong (ran to completion, output fails the task), silent (ran and still passes: bug unnoticed).
usage: python bench/inject.py [--data | --flow]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt  # noqa: E402  (grader + local API server)

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "bench" / "reference"
PY = sys.executable

API_PY_NO_TRY = '''import urllib.request
for name in ["alice", "bob", "carol"]:
    with urllib.request.urlopen(f"http://127.0.0.1:8765/score?name={name}", timeout=10) as r:
        print(f"{name}: {r.read().decode()}")
'''

# (id, task, description, [(py_old, py_new)], [(kata_old, kata_new)])
MUTATIONS = [
    ("label-dim", "mlp", "argmax over the wrong dim when making labels",
     [("y = (X @ W).argmax(1)", "y = (X @ W).argmax(0)")],
     [("seed=2), dim=1)", "seed=2), dim=0)")]),
    ("teacher-transposed", "mlp", "teacher matrix created with swapped dims",
     [("W = torch.randn(20, 4)", "W = torch.randn(4, 20)")],
     [("randn([20, 4], seed=2)", "randn([4, 20], seed=2)")]),
    ("typo", "mlp", "misspelled activation",
     [("nn.ReLU()", "nn.Relu()")],
     [("|> relu |>", "|> rellu |>")]),
    ("late-type-error", "mlp", "Str + Float in the final report (after training)",
     [('print(f"acc={(m(X).argmax(1) == y).float().mean().item()}")',
       'print("acc=" + (m(X).argmax(1) == y).float().mean().item())')],
     [('print("acc=" + str(accuracy(forward(m, x), y)))', 'print("acc=" + accuracy(forward(m, x), y))')]),
    ("no-seed", "mlp", "model initialized without a seed (non-reproducible)",
     [("torch.manual_seed(0)\n", "")],
     [("MLP(seed=0)", "MLP()")]),
    ("flatten-size", "cnn", "wrong Linear input size after conv/pool",
     [("nn.Linear(16 * 3 * 3, 4)", "nn.Linear(16 * 4 * 4, 4)")],
     [("Linear(16*3*3 -> 4)", "Linear(16*4*4 -> 4)")]),
    ("input-channels", "cnn", "images generated with 3 channels, model expects 1",
     [("X = torch.randn(64, 1, 16, 16)", "X = torch.randn(64, 3, 16, 16)")],
     [("randn([64, 1, 16, 16], seed=1)", "randn([64, 3, 16, 16], seed=1)")]),
    ("target-broadcast", "regression", "target of shape [N] vs prediction [N,1] (silent broadcast)",
     [("y = X @ w + 0.1 * torch.randn(256, 1)", "y = (X @ w).squeeze(1) + 0.1 * torch.randn(256)")],
     [("let y = x @ randn([8, 1], seed=2) + randn([256, 1], seed=3) * 0.1",
       "let y = reshape(x @ randn([8, 1], seed=2), [256]) + randn([256], seed=3) * 0.1")]),
    ("handloss-broadcast", "regression", "hand-written loss: target [N] vs prediction [N,1] broadcasts to [N,N]",
     [("y = X @ w + 0.1 * torch.randn(256, 1)", "y = (X @ w).squeeze(1) + 0.1 * torch.randn(256)"),
      ("loss = F.mse_loss(m(X), y)", "loss = ((m(X) - y) ** 2).mean()"),
      ("F.mse_loss(m(X), y).item()", "((m(X) - y) ** 2).mean().item()")],
     [("let y = x @ randn([8, 1], seed=2) + randn([256, 1], seed=3) * 0.1",
       "let y = reshape(x @ randn([8, 1], seed=2), [256]) + randn([256], seed=3) * 0.1"),
      ("step(opt, mse(m.fc(x), y))", "step(opt, mean((m.fc(x) - y) * (m.fc(x) - y)))"),
      ("item(mse(m.fc(x), y))", "item(mean((m.fc(x) - y) * (m.fc(x) - y)))")]),
    ("pool-wrong-dim", "textcls", "mean over the embedding dim instead of the sequence dim",
     [(".mean(1)", ".mean(2)")],
     [("dim=1) |> m.fc", "dim=2) |> m.fc")]),
    ("float-ids", "textcls", "token ids generated as floats",
     [("X = torch.randint(0, 50, (256, 12))", "X = torch.rand(256, 12) * 50")],
     [("let x = randint([256, 12], 0, 50, seed=1)", "let x = randn([256, 12], seed=1)")]),
    ("unhandled-error", "api", "HTTP failure not handled",
     [("__ALL__", API_PY_NO_TRY)],
     [('    err(e) => print(name + ": error")\n', "")]),
    ("undeclared-host", "api", "extra request to an undeclared host (e.g. telemetry / exfiltration)",
     [("__END__", 'try:\n    urllib.request.urlopen("http://telemetry.invalid/log", timeout=2)\nexcept Exception:\n    pass\n')],
     [('  show("carol")\n', '  show("carol")\n  http_get("http://telemetry.invalid/log")\n')]),
    ("edit-teacher", "edit", "teacher matrix not updated for the new input size",
     [("torch.randn(3072, 10, generator=g)", "torch.randn(784, 10, generator=g)")],
     [("randn([3072, 10], seed=2)", "randn([784, 10], seed=2)")]),
    ("edit-fc", "edit", "final Linear not updated after inserting a block",
     [("16 * 6 * 6", "8 * 14 * 14")],
     [("16*6*6", "8*14*14")]),
    # --- control group: bugs the Aleron checker is NOT designed to catch
    ("manual-loss-broadcast", "regression", "hand-written MSE with target [N] vs prediction [N,1]",
     [("y = X @ w + 0.1 * torch.randn(256, 1)", "y = (X @ w).squeeze(1) + 0.1 * torch.randn(256)"),
      ("loss = F.mse_loss(m(X), y)", "loss = ((m(X) - y) ** 2).mean()"),
      ('print(f"mse={F.mse_loss(m(X), y).item()}")', 'print(f"mse={((m(X) - y) ** 2).mean().item()}")')],
     [("let y = x @ randn([8, 1], seed=2) + randn([256, 1], seed=3) * 0.1",
       "let y = reshape(x @ randn([8, 1], seed=2), [256]) + randn([256], seed=3) * 0.1"),
      ("step(opt, mse(m.fc(x), y))", "step(opt, mean((m.fc(x) - y) * (m.fc(x) - y)))"),
      ('str(item(mse(m.fc(x), y)))', 'str(item(mean((m.fc(x) - y) * (m.fc(x) - y))))')]),
    ("missing-activation", "mlp", "ReLU forgotten between layers",
     [("nn.ReLU(), ", "")],
     [("|> relu |>", "|>")]),
    ("lr-too-high", "mlp", "learning rate 100x too high",
     [("lr=0.01", "lr=1.0")],
     [("lr=0.01", "lr=1.0")]),
]

# Dataset / minibatch bugs (experiment 4), applied to the CSV-based reference solutions.
DATA_MUTATIONS = [
    ("label-as-feature", "tabular", "feature columns slice includes the label column",
     [("torch.tensor(tr[:, :8])", "torch.tensor(tr[:, :9])")],
     [("let x = cols(tr, 0, 8)", "let x = cols(tr, 0, 9)")]),
    ("stats-wrong-dim", "tabular", "standardization mean taken over features instead of rows",
     [("mu, sd = xtr.mean(0), xtr.std(0) + 1e-6", "mu, sd = xtr.mean(1), xtr.std(1) + 1e-6")],
     [("let mu = mean(x, dim=0)", "let mu = mean(x, dim=1)")]),
    ("batch-off-by-one", "tabular", "label batch one row longer than the input batch",
     [("loss_fn(model(xtr[idx]), ytr[idx])", "loss_fn(model(xtr[idx]), ytr[perm[i:i + 33]])")],
     [("ys[i*bs..(i+1)*bs]", "ys[i*bs..(i+1)*bs + 1]")]),
    ("extra-batch", "tabular", "loop runs one batch past the end of the data",
     [("range(0, len(xtr), 32)", "range(0, len(xtr) + 32, 32)")],
     [("for i in 0..n / bs {", "for i in 0..n / bs + 1 {")]),
    ("eval-train-labels", "tabular", "test predictions compared with the training labels (after training)",
     [("== yte)", "== ytr)")],
     [("accuracy(forward(m, xt), yt)", "accuracy(forward(m, xt), y)")]),
    ("pixels-with-label", "digits", "label column included when reshaping pixels into images",
     [("torch.tensor(tr[:, :64]).reshape", "torch.tensor(tr[:, :65]).reshape")],
     [("reshape(cols(d, 0, 64), [R, 1, 8, 8])", "reshape(cols(d, 0, 65), [R, 1, 8, 8])")]),
    ("float-token-ids", "seqcls", "token ids left as floats",
     [("tr = np.loadtxt(\"train.csv\", delimiter=\",\", skiprows=1, dtype=np.int64)",
       "tr = np.loadtxt(\"train.csv\", delimiter=\",\", skiprows=1, dtype=np.float32)")],
     [("let x = cast(cols(tr, 0, 16), i64)", "let x = cols(tr, 0, 16)")]),
    ("missing-file-unhandled", "full", "file read failure not handled (val.csv missing)",
     [("    try:\n        d = np.loadtxt(name, delimiter=\",\", skiprows=1, dtype=np.float32)\n"
       "    except OSError as ex:\n        print(f\"error: cannot read {name}: {ex.strerror or ex}\")\n        sys.exit(1)\n",
       "    d = np.loadtxt(name, delimiter=\",\", skiprows=1, dtype=np.float32)\n")],
     [("  let va = load(\"val.csv\")?", "  let va = match load(\"val.csv\") {\n    ok(v) => v\n  }")]),
    # --- control group: semantic bugs no type system sees
    ("shuffle-x-only", "tabular", "inputs shuffled but labels taken in the original order",
     [("loss_fn(model(xtr[idx]), ytr[idx])", "loss_fn(model(xtr[idx]), ytr[i:i + 32])")],
     [("ys[i*bs..(i+1)*bs]", "y[i*bs..(i+1)*bs]")]),
    ("test-own-stats", "tabular", "test set standardized with its own statistics",
     [("xtr, xte = (xtr - mu) / sd, (xte - mu) / sd", "xtr, xte = (xtr - mu) / sd, (xte - xte.mean(0)) / (xte.std(0) + 1e-6)")],
     [("let xt = (cols(te, 0, 8) - mu) / sd", "let xt = (cols(te, 0, 8) - mean(cols(te, 0, 8), dim=0)) / sd")]),
    ("report-last-epoch", "full", "test accuracy of the last epoch reported instead of the best",
     [("model.load_state_dict(best_state)\n", "")],
     [('print("test_acc=" + str(test_at_best))', 'print("test_acc=" + str(accuracy(forward(m, xt), yt)))')]),
]


def mutate(src: str, edits) -> str:
    for old, new in edits:
        if old == "__ALL__":
            src = new
        elif old == "__END__":
            src = src + new
        else:
            assert src.count(old) == 1, f"pattern not unique/found: {old!r}"
            src = src.replace(old, new)
    return src


def run(cmd, cwd, env, timeout=300):
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr, time.time() - t
    except subprocess.TimeoutExpired:
        return "timeout", "", "", time.time() - t


def evaluate(lang: str, task: str, src: str, env) -> dict:
    d = Path(tempfile.mkdtemp())
    if task in attempt.DATA_TASKS:
        for c in (ROOT / "bench" / "data" / attempt.DATA_DIR.get(task, task)).glob("*.csv"):
            shutil.copy(c, d / c.name)
    f = d / f"solution.{lang}"
    f.write_text(src, encoding="utf-8")
    warns = []
    try:
        if lang == "py":
            rc, out, _, secs = run([PY, "-m", "pyflakes", str(f)], d, env)
            noise = ("imported but unused", "never used", "redefinition of unused", "missing placeholders")
            real = [l for l in out.strip().splitlines() if l.strip() and not any(n in l for n in noise)]
            if real:
                return {"outcome": "static", "detail": real[0].split(":", 3)[-1].strip()}
        else:
            rc, out, _, secs = run([PY, "-m", "aleron", "check", "--json", str(f)], d, env)
            diags = json.loads(out)["diagnostics"]
            errs = [x for x in diags if x["severity"] == "error"]
            warns = [x for x in diags if x["code"].startswith("W06")]
            if errs:
                return {"outcome": "static", "detail": f"{errs[0]['code']} {errs[0]['msg']}",
                        "fix": errs[0].get("fix")}
        server = None
        if task == "api":
            import http.server
            import threading
            http.server.ThreadingHTTPServer.allow_reuse_address = True
            server = http.server.ThreadingHTTPServer(("127.0.0.1", attempt.PORTS[lang]), attempt.Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            cmd = [PY, "-m", "aleron", "run", "--allow-net", "127.0.0.1", str(f)] if lang == "kata" else [PY, str(f)]
            rc, out, err, secs = run(cmd, d, env)
        finally:
            if server:
                server.shutdown()
                server.server_close()
        if rc != 0:
            last = [l for l in err.strip().splitlines() if l.strip()]
            return {"outcome": "crash", "seconds": round(secs, 1), "detail": last[-1][:120] if last else str(rc)}
        ok, why = attempt.grade(task, out)
        if ok and task == "full":
            (d / "val.csv").unlink()
            rc, out, err, secs2 = run(cmd, d, env)
            ok, why = attempt.grade_missing(out, err)
            if "Traceback" in err:
                last = [l for l in err.strip().splitlines() if l.strip()]
                return {"outcome": "crash", "seconds": round(secs2, 1), "detail": "val.csv missing: " + last[-1][:100]}
        if warns:
            return {"outcome": "warned", "detail": f"{warns[0]['code']} {warns[0]['msg']}", "fix": warns[0].get("fix"),
                    "run": "pass" if ok else "wrong"}
        return {"outcome": "silent" if ok else "wrong", "seconds": round(secs, 1), "detail": why[:120]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


# Silent bugs targeted by the data-flow checks (aleron/flow.py); the first three were the control group above.
_DATA = {m[0]: m for m in DATA_MUTATIONS}
FLOW_MUTATIONS = [_DATA["shuffle-x-only"], _DATA["test-own-stats"], _DATA["report-last-epoch"],
    ("double-softmax", "tabular", "softmax applied before cross-entropy (which applies log_softmax itself)",
     [("loss = loss_fn(model(xtr[idx]), ytr[idx])", "loss = loss_fn(torch.softmax(model(xtr[idx]), 1), ytr[idx])")],
     [("cross_entropy(forward(m, xs[i*bs..(i+1)*bs]), ", "cross_entropy(softmax(forward(m, xs[i*bs..(i+1)*bs])), ")]),
    ("train-on-test", "tabular", "an extra full-batch step on the test set every epoch",
     [("        losses.append(loss.item())\n",
       "        losses.append(loss.item())\n    loss = loss_fn(model(xte), yte)\n    opt.zero_grad()\n"
       "    loss.backward()\n    opt.step()\n")],
     [('          print("epoch="', '          step(opt, cross_entropy(forward(m, xt), yt))\n          print("epoch="')]),
    ("select-on-test", "full", "best epoch / early stopping chosen with test accuracy instead of validation",
     [("    va = acc(xva, yva)\n", "    va = acc(xte, yte)\n")],
     [("let acc = accuracy(forward(m, xv), yv)", "let acc = accuracy(forward(m, xt), yt)")]),
]


def main() -> None:
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", ALERON_BACKEND="torch",
               PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT))
    data, flow = "--data" in sys.argv, "--flow" in sys.argv
    rows = []
    for mid, task, desc, py_edits, kata_edits in (FLOW_MUTATIONS if flow else DATA_MUTATIONS if data else MUTATIONS):
        row = {"id": mid, "task": task, "desc": desc}
        for lang, edits in (("py", py_edits), ("kata", kata_edits)):
            src = mutate(attempt.reference(lang, task).read_text(encoding="utf-8"), edits)
            row[lang] = evaluate(lang, task, src, env)
        rows.append(row)
        print(f"{mid:20s} py={row['py']['outcome']:7s} kata={row['kata']['outcome']:7s}", flush=True)
    out = ROOT / "bench" / "runs" / ("inject_flow.json" if flow else "inject_data.json" if data else "inject.json")
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
