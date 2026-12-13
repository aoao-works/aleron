"""`aleron from-python`: checked PyTorch is translated to Aleron, then checked like Aleron."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aleron.compiler import analyze
from aleron.frompy import Unsupported, translate

ROOT = Path(__file__).resolve().parent.parent

TRAIN = '''import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, d=4, h=16, k=3):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, k)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

def main():
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    y = torch.randint(0, 3, (64,))
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(20):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).float().mean().item()
    print(f"acc={acc:.3f}")

if __name__ == "__main__":
    main()
'''


def errors(aleron):
    return [d for d in analyze(aleron).diags if d.code.startswith("E")]


def test_translates_training_idioms():
    aleron, lmap, _ = translate(TRAIN)
    assert "model MLP" in aleron
    assert "step(opt, " in aleron
    assert "accuracy(" in aleron
    assert "zero_grad" not in aleron and "backward" not in aleron
    assert errors(aleron) == []
    assert len(lmap) == len(aleron.splitlines())


def test_rebinding_becomes_ssa_or_var():
    src = '''import torch
def main():
    x = torch.randn(4, 4)
    x = x * 2
    t = 0.0
    for i in range(3):
        t = t + 1.0
    print(f"{x.sum().item()} {t}")
main()
'''
    aleron, _, _ = translate(src)
    assert "let x2 = " in aleron
    assert "var t = " in aleron
    assert errors(aleron) == []


def test_unsupported_names_the_construct():
    src = '''import torch
def main():
    xs = {}
    xs["a"] = 1
    print(f"{xs['a']}")
main()
'''
    with pytest.raises(Unsupported):
        translate(src)


def test_state_dict_alias_is_rejected():
    src = TRAIN.replace('    print(f"acc={acc:.3f}")', '    best = model.state_dict()\n    print(f"acc={acc:.3f}")')
    with pytest.raises(Unsupported) as e:
        translate(src)
    assert "state_dict" in str(e.value)


def test_cli_maps_diagnostics_back_to_python(tmp_path):
    p = tmp_path / "bad.py"
    # the loss is computed with a copy of the model: E0605 in Aleron, silent in PyTorch
    p.write_text(TRAIN.replace("loss = F.cross_entropy(model(x), y)",
                               "loss = F.cross_entropy(shadow(x), y)")
                      .replace("    opt = torch.optim", "    shadow = copy.deepcopy(model)\n    opt = torch.optim")
                      .replace("import torch\n", "import copy\nimport torch\n", 1))
    r = subprocess.run([sys.executable, "-m", "aleron", "from-python", str(p)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0
    assert "E0605" in r.stdout
    assert "bad.py:" in r.stdout and "as aleron:" in r.stdout


def test_cli_reference_solution_checks(tmp_path):
    out = tmp_path / "vit.ale"
    r = subprocess.run([sys.executable, "-m", "aleron", "from-python", str(ROOT / "bench/reference/py/vit.py"),
                        "-o", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.exists()


def test_size_unsqueeze_and_take():
    src = '''fn main() {
  let x = randn([6, 4], seed=1)
  let idx = randperm(6, seed=2)
  let y = x[idx]
  let z = unsqueeze(y, 0)
  print("{size(x, 0)} {shape(z)}")
}
'''
    assert errors(src) == []
    bad = src.replace("size(x, 0)", "size(x, 5)")
    assert any(d.code.startswith("E") for d in analyze(bad).diags)


def test_rebinding_after_a_loop_may_change_type():
    src = '''import torch
def main():
    h = torch.randn(4, 2, 8)
    for i in range(2):
        h = h * 2
    B, T, C = h.shape
    h = h.reshape(B, 16)
    print(f"{h.sum().item()}")
main()
'''
    aleron, _, _ = translate(src)
    assert "var h = " in aleron and "let h2 = " in aleron
    assert "let _ = " not in aleron
    diags = analyze(aleron).diags
    assert [d.code for d in diags] == []


def test_same_sequential_is_one_model_type():
    src = '''import torch
import torch.nn as nn
def main():
    x = torch.randn(8, 4)
    m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    for lr in [0.1, 0.01]:
        m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    print(f"{m(x).sum().item()}")
main()
'''
    aleron, _, _ = translate(src)
    assert aleron.count("model Net") == 1
    assert errors(aleron) == []


def test_function_reads_script_variables():
    src = '''import torch
import torch.nn as nn
x = torch.randn(8, 4)
model = nn.Sequential(nn.Linear(4, 2))
def score(a):
    return model(a).sum().item()
print(f"{score(x)}")
'''
    aleron, _, _ = translate(src)
    assert "fn score(a, model_)" in aleron and "score(x, model_)" in aleron
    assert errors(aleron) == []


def test_accuracy_variables_and_counts():
    src = '''import torch
import torch.nn as nn
def evaluate(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        correct = (pred == y).sum().item()
    return correct / len(y)
def acc(model, x, y):
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(1)
        return (pred == y).float().mean().item()
def main():
    x = torch.randn(8, 4)
    y = torch.randint(0, 3, (8,))
    m = nn.Sequential(nn.Linear(4, 3))
    print(f"{evaluate(m, x, y)} {acc(m, x, y)}")
main()
'''
    aleron, _, _ = translate(src)
    assert [d.code for d in analyze(aleron).diags] == []


def test_numpy_count_of_a_comparison():
    src = '''import numpy as np
import torch
import torch.nn as nn
def main():
    x = torch.randn(8, 4)
    y = torch.randint(0, 3, (8,)).numpy()
    m = nn.Sequential(nn.Linear(4, 3))
    with torch.no_grad():
        pred = m(x).argmax(dim=1).numpy()
    a = float(np.sum(pred == y)) / len(y)
    b = float(np.mean(pred == y))
    print(f"{a} {b}")
main()
'''
    aleron, _, _ = translate(src)
    assert "cast(pred == y, i64)" in aleron
    assert [d.code for d in analyze(aleron).diags] == []


def test_best_kept_as_a_tuple():
    src = '''import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
def main():
    x = torch.randn(8, 4)
    y = torch.randint(0, 3, (8,))
    best = None
    top = (-1.0, None, None, None)
    for lr in (0.03, 0.003):
        m = nn.Sequential(nn.Linear(4, 3))
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        for e in range(1, 4):
            opt.zero_grad()
            F.cross_entropy(m(x), y).backward()
            opt.step()
            acc = (m(x).argmax(1) == y).float().mean().item()
            if best is None or acc > best[0]:
                best = (acc, lr, e)
            if acc > top[0]:
                top = (acc, lr, e, copy.deepcopy(m))
    _, lr, e = best
    acc, lr2, e2, m2 = top
    print(f"{lr} {e} {lr2} {e2} {(m2(x).argmax(1) == y).float().mean().item()}")
main()
'''
    aleron, _, _ = translate(src)
    assert "best__set" in aleron and "best_0" in aleron and "top_3" in aleron
    assert [d.code for d in analyze(aleron).diags] == []


CALLBACKS = '''import torch
import torch.nn as nn
import torch.nn.functional as F


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def train(x, y, lr, epochs, on_epoch=None):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
        if on_epoch is not None:
            on_epoch(model, epoch)
    return model


def fit(x, y, lr, epochs, eval_fn=None):
    model = train(x, y, lr, epochs)
    scores = []
    if eval_fn is not None:
        scores.append(eval_fn(model))
    return model, scores


def main():
    x = torch.randn(64, 4)
    y = torch.randint(0, 3, (64,))
    xv = torch.randn(32, 4)
    yv = torch.randint(0, 3, (32,))
    results = []
    for lr in (0.1, 0.01):
        def record(model, epoch, lr=lr):
            results.append((accuracy(model, xv, yv), lr, epoch))
        train(x, y, lr, 5, on_epoch=record)
    best_acc, best_lr, best_epochs = results[0]
    for acc, lr, epoch in results[1:]:
        if acc > best_acc:
            best_acc, best_lr, best_epochs = acc, lr, epoch
    _, scores = fit(x, y, best_lr, best_epochs, eval_fn=lambda m: accuracy(m, xv, yv))
    model = train(x, y, best_lr, best_epochs)
    print(f"{len(results)} {best_lr} {best_epochs} {len(scores)} {accuracy(model, xv, yv)}")


main()
'''


def test_callbacks_are_inlined_into_copies():
    aleron, _, _ = translate(CALLBACKS)
    import re
    assert re.search(r"fn train_cb[0-9]+[(]", aleron) and re.search(r"fn fit_cb[0-9]+[(]", aleron)
    assert "results = push(results, " in aleron
    assert [d.code for d in analyze(aleron).diags] == []


def test_criterion_passed_to_a_function():
    src = '''import torch
import torch.nn as nn
def step_once(model, opt, crit, x, y):
    opt.zero_grad()
    loss = crit(model(x), y)
    loss.backward()
    opt.step()
    return loss.item()
def main():
    x = torch.randn(8, 4)
    y = torch.randint(0, 3, (8,))
    m = nn.Sequential(nn.Linear(4, 3))
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    crit = nn.CrossEntropyLoss()
    print(f"{step_once(m, opt, crit, x, y)}")
main()
'''
    aleron, _, _ = translate(src)
    assert "cross_entropy(" in aleron
    assert [d.code for d in analyze(aleron).diags] == []


def test_open_csv_points_to_loadtxt():
    src = '''import csv
def main():
    with open("train.csv") as f:
        rows = list(csv.reader(f))
main()
'''
    with pytest.raises(Unsupported) as e:
        translate(src)
    assert "np.loadtxt" in e.value.fix


def test_early_stopping_on_training_rows_through_a_helper(tmp_path):
    """Hand-written accuracy in a helper (run t90): W0605 must still see the training rows, with a Python fix."""
    (tmp_path / "train.csv").write_text("a,b,c\n" + "".join(f"{i % 7}.0,{i % 5}.0,{i % 3}\n" for i in range(60)))
    p = tmp_path / "es.py"
    p.write_text('''import copy
import numpy as np
import torch
import torch.nn as nn
def accuracy(model, x, y):
    with torch.no_grad():
        pred = torch.argmax(model(x), dim=1)
        correct = (pred == y).float()
        return correct.mean().item()
d = np.loadtxt("train.csv", delimiter=",", skiprows=1)
x = torch.tensor(d[:, 0:2], dtype=torch.float32)
y = torch.tensor(d[:, 2], dtype=torch.long)
model = nn.Sequential(nn.Linear(2, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
best, best_state = -1.0, None
for epoch in range(10):
    opt.zero_grad()
    nn.functional.cross_entropy(model(x), y).backward()
    opt.step()
    acc = accuracy(model, x, y)
    if acc > best:
        best = acc
        best_state = copy.deepcopy(model.state_dict())
model.load_state_dict(best_state)
print(f"acc={accuracy(model, x, y)}")
''')
    r = subprocess.run([sys.executable, "-m", "aleron", "from-python", str(p)], capture_output=True, text=True, cwd=tmp_path)
    assert "W0605" in r.stdout, r.stdout + r.stderr
    assert "np.random.default_rng" in r.stdout
    assert "not ok: with a W06xx the result cannot be trusted" in r.stdout, r.stdout


HERE_LOADER = '''import copy
import csv
import os
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name), newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        rows = [r for r in reader if r]
    x = torch.tensor([[float(v) for v in r[:2]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[2])) for r in rows], dtype=torch.long)
    return x, y


def main():
    x, y = load("train.csv")
    model = nn.Sequential(nn.Linear(2, 3))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    def accuracy(a, b):
        with torch.no_grad():
            return (model(a).argmax(dim=1) == b).float().mean().item()

    best, best_state = -1.0, None
    for epoch in range(10):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
        acc = accuracy(x, y)
        if acc > best:
            best = acc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"acc={accuracy(x, y)}")


if __name__ == "__main__":
    main()
'''


def test_a_file_name_joined_to_the_folder_of_the_script(tmp_path):
    """os.path.join(HERE, name) in a loader that takes the name (bench/mcp, m1 none holdout-10): it stopped the
    translation, so the early stopping on training rows went unseen and `aleron check` said ok."""
    (tmp_path / "train.csv").write_text("a,b,c\n" + "".join(f"{i % 7}.0,{i % 5}.0,{i % 3}\n" for i in range(60)))
    (tmp_path / "es.py").write_text(HERE_LOADER)
    r = subprocess.run([sys.executable, "-m", "aleron", "check", "es.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "W0605" in r.stdout and "note:" not in r.stdout, r.stdout + r.stderr


def test_check_says_what_it_could_not_follow(tmp_path):
    """A program the translation stops on gets the other checks, and `ok` says that the data-flow checks did not run."""
    (tmp_path / "train.csv").write_text("a,b,c\n" + "".join(f"{i % 7}.0,{i % 5}.0,{i % 3}\n" for i in range(60)))
    src = HERE_LOADER.replace("    model = nn.Sequential", "    print(*x.shape)\n    model = nn.Sequential")
    (tmp_path / "es.py").write_text(src)
    r = subprocess.run([sys.executable, "-m", "aleron", "check", "es.py"], capture_output=True, text=True, cwd=tmp_path)
    lines = r.stdout.splitlines()
    assert lines[-1] == "ok" and lines[-2].startswith("note: line ") and "W06xx" in lines[-2], r.stdout + r.stderr
    r = subprocess.run([sys.executable, "-m", "aleron", "check", "--json", "es.py"], capture_output=True, text=True, cwd=tmp_path)
    got = json.loads(r.stdout)
    assert got["ok"] and got["untranslated"]["line"] > 0 and "W06xx" in got["untranslated"]["note"]
    (tmp_path / "b.py").write_text("print(1)\n")
    r = subprocess.run([sys.executable, "-m", "aleron", "check", "--github", "es.py", "b.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "::notice file=es.py," in r.stdout and "b.py" not in r.stdout.split("::notice")[1], r.stdout
    (tmp_path / "es.py").write_text(HERE_LOADER.replace("acc = accuracy(x, y)", "acc = 1.0"))
    r = subprocess.run([sys.executable, "-m", "aleron", "check", "es.py"], capture_output=True, text=True, cwd=tmp_path)
    assert r.stdout.strip() == "ok", r.stdout        # translated: no note


def test_constant_lists_in_for_loops():
    src = '''import torch
LRS = [0.03, 0.003]
def main():
    sizes = (8, 16)
    t = 0.0
    for lr in LRS:
        for h in sizes:
            t = t + lr * h
    print(f"{t}")
main()
'''
    aleron, _, _ = translate(src)
    assert "for lr in [0.03, 0.003]" in aleron and "for h in [8, 16]" in aleron
    assert errors(aleron) == []


def test_criterion_as_parameter_default():
    src = '''import torch
import torch.nn as nn
def loss_of(model, x, y, crit=nn.CrossEntropyLoss()):
    return crit(model(x), y)
def main():
    x = torch.randn(8, 4)
    y = torch.randint(0, 3, (8,))
    m = nn.Sequential(nn.Linear(4, 3))
    print(f"{loss_of(m, x, y).item()}")
main()
'''
    aleron, _, _ = translate(src)
    assert "cross_entropy(" in aleron
    assert errors(aleron) == []


def test_running_lists_percent_format_round():
    src = '''import numpy as np
import torch
def main():
    x = torch.randn(64, 4)
    for epoch in range(3):
        losses = []
        for i in range(0, 64, 16):
            losses.append(x[i:i + 16].sum().item())
        print("epoch=%d loss=%.4f n=%d" % (epoch, sum(losses) / len(losses), len(losses)))
        print(f"mean={round(np.mean(losses), 3)}")
main()
'''
    aleron, _, _ = translate(src)
    assert "losses__sum" in aleron and "epoch={" in aleron
    assert errors(aleron) == []


def test_csv_row_collector(tmp_path):
    (tmp_path / "train.csv").write_text("a,b,c,label\n" + "".join(f"{i}.0,{i % 3}.0,1.5,{i % 2}\n" for i in range(10)))
    p = tmp_path / "load.py"
    p.write_text('''import csv
import sys
import torch
def load(path):
    try:
        with open(path, newline="") as fh:
            reader = csv.reader(fh)
            next(reader)
            xs, ys = [], []
            for row in reader:
                if not row:
                    continue
                xs.append([float(v) for v in row[:3]])
                ys.append(int(row[3]))
    except OSError:
        print(f"error: cannot read {path}")
        sys.exit(1)
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)
def main():
    x, y = load("train.csv")
    print(f"{x.shape[0]} {x.sum().item()} {y.sum().item()}")
main()
''')
    aleron, _, _ = translate(p.read_text(), str(p))
    assert "read_csv(" in aleron and "cols=4" in aleron
    assert errors(aleron) == []
    r = subprocess.run([sys.executable, "-m", "aleron", "from-python", "load.py"], capture_output=True, text=True, cwd=tmp_path)
    assert r.stdout.startswith("ok"), r.stdout
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "load.ale"], capture_output=True, text=True, cwd=tmp_path)
    assert r.stdout.strip().endswith("10 69 5"), r.stdout + r.stderr


def test_index_tensor_then_slices():
    src = '''import numpy as np
import torch
def main():
    d = torch.randn(10, 5)
    rows = torch.randperm(10)[:6]
    x = d[rows, 0:4]
    y = d[rows, 4]
    print(f"{x.shape[1]} {y.shape[0]}")
main()
'''
    aleron, _, _ = translate(src)
    assert errors(aleron) == []


def warnings(aleron):
    return [d for d in analyze(aleron).diags if d.code.startswith("W")]


COMPOSE = '''import torch
import torch.nn as nn

class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    def forward(self, x):
        return self.net(x)

def main():
    torch.manual_seed(0)
    x = torch.randn(64, 8)
    y = (x[:, 0] > 0).long()
    encoder = Enc()
    decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 8))
    VARIANT
    for epoch in range(5):
        loss = ((decoder(encoder(x)) - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in encoder.parameters():
        p.requires_grad_(False)
    head = nn.Linear(4, 2)
    opt2 = torch.optim.Adam(head.parameters(), lr=0.01)
    for epoch in range(5):
        loss = nn.functional.cross_entropy(head(encoder(x)), y)
        opt2.zero_grad()
        loss.backward()
        opt2.step()
    print(head(encoder(x)).shape[1])
main()
'''


@pytest.mark.parametrize("variant", [
    "opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=0.01)",
    "params = list(encoder.parameters()) + list(decoder.parameters())\n    opt = torch.optim.Adam(params, lr=0.01)",
    "both = nn.ModuleList([encoder, decoder])\n    opt = torch.optim.Adam(both.parameters(), lr=0.01)",
    "ae = nn.Sequential(encoder, decoder)\n    opt = torch.optim.Adam(ae.parameters(), lr=0.01)",
])
def test_one_optimizer_over_two_models(variant):
    """the models become fields of one joint model; the optimizer trains both; freezing is a no-op"""
    aleron, _, notes = translate(COMPOSE.replace("VARIANT", variant))
    assert "model Joint" in aleron and ("adam(joint" in aleron or "adam(ae" in aleron), aleron
    assert ".m0(" in aleron and ".m1(" in aleron
    assert errors(aleron) == [] and warnings(aleron) == [], aleron


def test_two_optimizers_one_backward_says_how():
    src = COMPOSE.replace("VARIANT", "opt = torch.optim.Adam(encoder.parameters())\n    opt_d = torch.optim.Adam(decoder.parameters())")
    src = src.replace("        opt.step()\n    for p", "        opt.step()\n        opt_d.step()\n    for p", 1)
    with pytest.raises(Unsupported) as e:
        translate(src)
    assert "list(a.parameters()) + list(b.parameters())" in str(e.value.fix)


def test_parts_of_a_sequential():
    src = '''import torch
import torch.nn as nn
def main():
    torch.manual_seed(0)
    x = torch.randn(32, 6)
    ae = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3), nn.Linear(3, 6))
    enc = ae[:3]
    first = ae[0]
    opt = torch.optim.Adam(ae.parameters(), lr=0.01)
    for epoch in range(3):
        loss = ((ae(x) - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(enc(x).shape[1], ae[2](ae[1](first(x))).shape[1])
main()
'''
    aleron, _, _ = translate(src)
    assert "ae.l2(relu(ae.l0(x)))" in aleron.replace("_", ""), aleron
    assert errors(aleron) == []


def test_sequential_attribute_called_from_outside():
    src = '''import torch
import torch.nn as nn
class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(6, 3), nn.ReLU())
        self.decoder = nn.Linear(3, 6)
    def forward(self, x):
        return self.decoder(self.encoder(x))
def main():
    m = AE()
    x = torch.randn(4, 6)
    m.encoder.requires_grad_(False)
    print(m.encoder(x).shape[1])
main()
'''
    aleron, _, _ = translate(src)
    assert "fn encoder(self, x)" in aleron
    assert errors(aleron) == []


CV = '''import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.randn(100, 4)
y = (x[:, 0] > 0).long()
rng = np.random.default_rng(0)
folds = torch.from_numpy(rng.permutation(np.arange(100) % 5))


def fit(xa, ya, xv, yv, epochs):
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    history = []
    for epoch in range(epochs):
        loss = nn.functional.cross_entropy(model(xa), ya)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            history.append((model(xv).argmax(dim=1) == yv).float().mean().item())
    return model, history


curve = torch.zeros(10)
for k in range(5):
    _, h = fit(x[folds != k], y[folds != k], x[folds == k], y[folds == k], 10)
    for e in range(len(h)):
        curve = curve + (torch.arange(10) == e).float() * h[e]
    print(f"n={len(h)} {max(h) <= 1.0}")
best = torch.argmax(curve).item()
print(f"best={best}")
'''


def test_cross_validation_masks_arange_and_histories(tmp_path):
    aleron, _, _ = translate(CV)
    assert "select(x, folds != k)" in aleron and "arange(" in aleron
    assert "var history: Tensor[f32, ?] = zeros([0])" in aleron
    assert errors(aleron) == [] and warnings(aleron) == [], aleron
    p = tmp_path / "cv.py"
    p.write_text(CV)
    r = subprocess.run([sys.executable, "-m", "aleron", "from-python", "cv.py"], capture_output=True, text=True, cwd=tmp_path)
    assert r.stdout.startswith("ok"), r.stdout
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "cv.ale"], capture_output=True, text=True, cwd=tmp_path)
    assert "n=10 true" in r.stdout.lower(), r.stdout + r.stderr


def test_select_rows_by_mask_and_growing_var():
    ok = '''fn main() {
  let x = randn([10, 3], seed=0)
  let y = randint([10], 0, 2, seed=1)
  let folds = arange(10) % 5
  let xa = select(x, folds != 0)
  let ya = select(y, folds != 0)
  print(rows(xa), rows(ya))
  var h: Tensor[f32, ?] = zeros([0])
  for i in 0..3 { h = concat([h, zeros([1]) + 0.5], dim=0) }
  print(rows(h))
}
'''
    assert errors(ok) == []
    bad = ok.replace("select(x, folds != 0)", "select(x, cast(folds, f32))")
    assert any(d.code == "E0303" for d in analyze(bad).diags)


ES_CV = '''import numpy as np
import torch
import torch.nn as nn

d = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
x = torch.tensor(d[:, :4])
y = torch.tensor(d[:, 4]).long()
folds = torch.arange(x.shape[0]) % 5
fit_x, fit_y = x[folds != 0], y[folds != 0]
val_x, val_y = x[VAL], y[VAL]
torch.manual_seed(0)
model = nn.Linear(4, 2)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
best = -1.0
best_epoch = 0
for epoch in range(10):
    loss = nn.functional.cross_entropy(model(fit_x), fit_y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        acc = (model(val_x).argmax(dim=1) == val_y).float().mean().item()
    if acc > best:
        best = acc
        best_epoch = epoch
print(f"best_epoch={best_epoch}")
'''


def test_early_stopping_on_the_training_fold_is_caught(tmp_path):
    (tmp_path / "train.csv").write_text("a,b,c,d,y\n" + "\n".join("1,2,3,4,0" for _ in range(10)) + "\n")
    codes = {}
    for val in ("folds == 0", "folds != 0"):
        aleron, _, _ = translate(ES_CV.replace("VAL", val), str(tmp_path / "es.py"))
        codes[val] = [d.code for d in analyze(aleron).diags]
    assert "W0605" not in codes["folds == 0"], codes
    assert "W0605" in codes["folds != 0"], codes


OPTIONAL = '''import os
import torch
import torch.nn as nn


def find_file(name):
    for d in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


LRS = [0.03, 0.003]


def train(x, y, lr, epochs, eval_x=None, eval_y=None, seed=0):
    torch.manual_seed(seed)
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if eval_x is not None:
            with torch.no_grad():
                history.append((model(eval_x).argmax(dim=1) == eval_y).float().mean().item())
    return model, history


x = torch.randn(40, 4)
y = (x[:, 0] > 0).long()
best_acc = -1.0
best_lr = None
best_epochs = None
for i in range(2):
    _, history = train(x[:30], y[:30], LRS[i], 5, x[30:], y[30:])
    for e in range(len(history)):
        if history[e] > best_acc:
            best_acc = history[e]
            best_lr = LRS[i]
            best_epochs = e + 1
final, _ = train(x, y, best_lr, best_epochs)
print(f"lr={best_lr} epochs={best_epochs}")
'''


def test_optional_arguments_constant_lists_and_none_starts():
    aleron, _, notes = translate(OPTIONAL)
    assert "fn train(" in aleron and "fn train_2(" in aleron, aleron      # with and without the evaluation rows
    assert "var best_lr = 0.0" in aleron and "var best_epochs = 0" in aleron
    assert "if i == 0 { 0.03 } else { 0.003 }" in aleron
    assert "find_file" not in aleron
    assert errors(aleron) == [] and warnings(aleron) == [], aleron


def test_columns_read_through_a_copy():
    src = '''import numpy as np
import torch
d_np = np.loadtxt("nowhere.csv", delimiter=",", skiprows=1, dtype=np.float32)
d = torch.tensor(d_np)
x = d[:, :20]
y = d[:, 20].long()
print(x.shape[1], y.shape[0])
'''
    aleron, _, _ = translate(src)
    assert "cols=21" in aleron, aleron


CURVES = '''import numpy as np
import torch
import torch.nn as nn

x = torch.randn(50, 4)
y = (x[:, 0] > 0).long()
folds = np.arange(50) % 5


def train(xa, ya, xv, yv, lr, epochs):
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    for epoch in range(epochs):
        loss = nn.functional.cross_entropy(model(xa), ya)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            curve.append((model(xv).argmax(dim=1) == yv).float().mean().item())
    return model, curve


def cv_curve(lr):
    total = np.zeros(6)
    for k in range(5):
        _, c = train(x[folds != k], y[folds != k], x[folds == k], y[folds == k], lr, 6)
        total += np.array(c)
    return total / 5


curve_a = cv_curve(0.05)
curve_b = cv_curve(0.005)
best_a = curve_a.argmax().item()
best_b = curve_b.argmax().item()
if curve_a[best_a].item() >= curve_b[best_b].item():
    best_lr = 0.05
    best_epochs = best_a + 1
else:
    best_lr = 0.005
    best_epochs = best_b + 1
print(f"lr={best_lr} epochs={best_epochs}")
'''


def test_cv_curves_branch_values_and_lengths(tmp_path):
    aleron, _, _ = translate(CURVES)
    assert "reshape(curve, [epochs])" in aleron, aleron
    assert "= if " in aleron                                  # best_lr / best_epochs come out of the if
    assert errors(aleron) == [] and warnings(aleron) == [], aleron
    p = tmp_path / "cv.py"
    p.write_text(CURVES)
    subprocess.run([sys.executable, "-m", "aleron", "from-python", "cv.py"], capture_output=True, text=True, cwd=tmp_path)
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "cv.ale"], capture_output=True, text=True, cwd=tmp_path)
    assert r.stdout.strip().splitlines()[-1].startswith("lr="), r.stdout + r.stderr


PERMUTE = '''import numpy as np
import torch
d = np.loadtxt("d.csv", delimiter=",", skiprows=1, dtype=np.float32)
g = d[:, :24].reshape(-1, 2, 3, 4)
p = g.transpose(0, 3, 1, 2)
q = np.transpose(g, (0, 2, 3, 1))
w = torch.arange(24).float().reshape(1, 4, 2, 3)
print(f"{(torch.tensor(p) * w).sum().item():.6f}")
t = torch.tensor(d)
print(f"{t.std(dim=0)[0].item():.6f} {d.std(axis=0)[0].item():.6f} {q.shape[3]}")
'''


def test_axis_permutations_and_std_keep_their_python_meaning(tmp_path):
    """x.transpose(0, 3, 1, 2) is a permutation of all axes (not a swap of two), and torch's std is
    the sample std while numpy's is the population std: the translation must print what Python prints."""
    rng = np.random.default_rng(0)
    d = rng.standard_normal((5, 24)).round(3)
    np.savetxt(tmp_path / "d.csv", d, delimiter=",", header=",".join(f"c{i}" for i in range(24)), comments="", fmt="%.3f")
    (tmp_path / "tp.py").write_text(PERMUTE)
    py = subprocess.run([sys.executable, "tp.py"], capture_output=True, text=True, cwd=tmp_path)
    subprocess.run([sys.executable, "-m", "aleron", "from-python", "tp.py"], capture_output=True, text=True, cwd=tmp_path)
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "tp.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [[float(v) for v in line.split()] for line in py.stdout.split("\n") if line.strip()]
    got = [[float(v) for v in line.split()] for line in r.stdout.split("\n") if line.strip() and not line.startswith("//")]
    assert len(got) == len(want), r.stdout + r.stderr
    for a, b in zip(got, want):
        assert np.allclose(a, b, rtol=1e-4), (got, want)


FILES = '''import os
import numpy as np
import torch

FILES = ["train.csv", "test.csv"]


def read_file(name):
    try:
        return np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32)  # cols=3
    except OSError:
        return None


def main():
    for name in FILES:
        if not os.path.exists(name):
            print("error: cannot read " + name)
            return
    data = {}
    for name in FILES:
        data[name] = read_file(name)
    tr = data["train.csv"]
    if tr is None:
        print("error: cannot read train.csv")
        return
    x = torch.tensor(data["test.csv"][:, :2])
    print(f"rows={tr.shape[0] + x.shape[0]}")


main()
'''


def test_file_lists_dicts_existence_checks_and_handlers(tmp_path):
    """A list of file names, a dict filled per file, os.path.exists checks and a try/except that returns None:
    Aleron stops with `error: cannot read <file>` itself, so all of these fold away."""
    aleron, _, notes = translate(FILES)
    assert "data_train" in aleron and "FILES" not in aleron and "exists" not in aleron, aleron
    assert errors(aleron) == [] and warnings(aleron) == [], aleron
    for f, n in (("train.csv", 4), ("test.csv", 2)):
        (tmp_path / f).write_text("a,b,c\n" + "1,2,0\n" * n)
    (tmp_path / "f.py").write_text(FILES)
    subprocess.run([sys.executable, "-m", "aleron", "from-python", "f.py"], capture_output=True, text=True, cwd=tmp_path)
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "f.ale"], capture_output=True, text=True, cwd=tmp_path)
    assert r.stdout.strip().splitlines()[-1] == "rows=6", r.stdout + r.stderr
    (tmp_path / "test.csv").unlink()
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "f.ale"], capture_output=True, text=True, cwd=tmp_path)
    assert "error: cannot read test.csv" in r.stdout + r.stderr, r.stdout + r.stderr


GRIDS = '''import numpy as np
import torch
import torch.nn as nn

x = torch.randn(40, 4)
y = (x[:, 0] > 0).long()


def train(lr, epochs):
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    curve = []
    for epoch in range(epochs):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(loss.item())
    return model, curve


def add_curves(total, curve):
    return [t + c for t, c in zip(total, curve)]


lrs = [0.1, 0.01]
curves = np.zeros((2, 5))
total = [0.0] * 5
for k in range(3):
    for li in range(2):
        model, curve = train(lrs[li], 5)
        curves[li] += np.array(curve)
        total = add_curves(total, curve)
curves[0, 0] = 100.0
model, curve = train(0.1, 5)
print(f"{curves[0, 0].item():.3f} {curves[1, 4].item() / 3:.3f} {total[2]:.3f}")
'''


def test_rows_of_a_grid_lists_of_numbers_and_unused_unpacked_values():
    """curves[li] += row and curves[0, 0] = v on np.zeros((2, 5)); [0.0] * 5 and [t + c for t, c in zip(...)];
    `model` unpacked and not read before its next assignment is `_` (no W0108)."""
    aleron, _, _ = translate(GRIDS)
    assert "var curves = zeros([2, 5])" in aleron and "arange(2) == li" in aleron, aleron
    assert "total + curve" in aleron and "item(curves2[0, 0])" in aleron, aleron
    assert errors(aleron) == [] and warnings(aleron) == [], aleron


ACCS = '''import numpy as np
import torch
import torch.nn as nn

TRAIN = "train.csv"


def main():
    d = np.loadtxt(TRAIN, delimiter=",", skiprows=1, dtype=np.float32)  # cols=3
    x = torch.tensor(d[:, :2])
    y = torch.tensor(d[:, 2]).long()
    print(curve(x, y, 4)[3])


def curve(x, y, max_epochs):
    model = nn.Linear(2, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    accs = [0.0] * max_epochs
    for e in range(max_epochs):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        accs[e] = (model(x).argmax(dim=1) == y).float().mean().item()
    return accs


main()
'''


def test_string_constants_next_to_main_and_a_list_filled_by_index():
    aleron, _, _ = translate(ACCS)
    assert 'read_csv("train.csv"' in aleron and "zeros([max_epochs])" in aleron, aleron
    assert errors(aleron) == [] and warnings(aleron) == [], aleron


LOOPS = '''import numpy as np
import torch
import torch.nn as nn

LRS = [0.03, 0.003]
x = torch.randn(30, 4)
y = (x[:, 0] > 0).long()


def accuracy(model, X, Y):
    with torch.no_grad():
        pred = model(X).argmax(dim=1).numpy()
    return float((pred == Y.numpy()).mean())


def run(lr):
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hd = 4
    accs = []
    losses = []
    for epoch in range(5):
        loss = nn.functional.cross_entropy(model(x) / (hd ** 0.5), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        accs.append(accuracy(model, x, y))
    print(float(np.mean(losses)))
    return accs


best_lr = None
best_epochs = None
best = -1.0
for i, lr in enumerate(LRS):
    curve = run(lr)
    for e, acc in enumerate(curve, start=1):
        if acc > best:
            best = acc
            best_lr = lr
            best_epochs = e
print(f"lr={best_lr} epochs={best_epochs}")
'''


def test_enumerate_over_histories_scalar_math_and_numpy_means():
    """for e, acc in enumerate(curve, start=1); for i, lr in enumerate(LRS); hd ** 0.5 of an Int;
    float(np.mean(losses)) of a running mean; (pred == y).mean() of booleans."""
    aleron, _, _ = translate(LOOPS)
    assert "sqrt(hd)" in aleron and "cast(" in aleron, aleron
    assert errors(aleron) == [] and warnings(aleron) == [], aleron


CSVREAD = '''import csv
import numpy as np
import torch


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [r for r in reader if r]
    x = np.array([[float(v) for v in r[:2]] for r in rows], dtype=np.float32)
    y = np.array([int(float(r[2])) for r in rows], dtype=np.int64)
    return torch.tensor(x), torch.tensor(y)


x, y = load("d.csv")
s = x.std(dim=0).clamp_min(1e-12)
print(f"{x.shape[0]} {y.sum().item()} {x.clamp(min=0.0, max=1.5).sum().item():.4f} {s.sum().item():.4f}")
'''


def test_csv_reader_rows_and_clamp_keep_their_python_meaning(tmp_path):
    (tmp_path / "d.csv").write_text("a,b,c\n0.5,2.0,1\n-1.0,1.0,0\n\n3.0,0.25,1\n")
    (tmp_path / "r.py").write_text(CSVREAD)
    py = subprocess.run([sys.executable, "r.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "r.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "ok" in t.stdout, t.stdout + t.stderr
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "r.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.split("\n")[-2].split()] if r.stdout.strip() else []
    assert np.allclose(got, want, rtol=1e-4), (r.stdout + r.stderr, py.stdout)


def test_column_count_read_at_run_time_when_the_file_is_elsewhere(tmp_path):
    """No file next to the .py and no slice that tells the width: read_csv without cols (Tensor[f32, ?, ?])."""
    src = '''import numpy as np
import torch
import torch.nn as nn
u = np.loadtxt("u.csv", delimiter=",", skiprows=1, dtype=np.float32)
m = u.mean(axis=0)
x = torch.tensor(u - m)
enc = nn.Linear(3, 2)
print(f"{enc(x).shape[1]} {x.shape[0]}")
'''
    aleron, _, notes = translate(src, str(tmp_path / "elsewhere" / "u.py"))
    assert 'read_csv("u.csv", header=true)' in aleron, aleron
    assert errors(aleron) == [], aleron
    (tmp_path / "u.py").write_text(src)
    (tmp_path / "u.csv").write_text("a,b,c\n1,2,3\n4,5,6\n")
    subprocess.run([sys.executable, "-m", "aleron", "from-python", "u.py"], capture_output=True, text=True, cwd=tmp_path)
    (tmp_path / "u.ale").write_text(aleron)
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "u.ale"], capture_output=True, text=True, cwd=tmp_path)
    assert r.stdout.strip().splitlines()[-1] == "2 2", r.stdout + r.stderr


NEGINDEX = '''import numpy as np
import torch


def correct(p, y):
    return int((p == y).sum().item())


def curve(x):
    accs = []
    for k in range(1, 5):
        accs.append(float(x[:k].mean()))
    return accs


def main():
    x = torch.arange(8).float()
    y = (torch.arange(8) % 3 == 0).long()
    p = (torch.arange(8) % 2 == 0).long()
    accs = curve(x)
    last = accs[-1]
    first = accs[-4]
    best, at = 0.0, 0
    for k in range(4):
        if accs[k] > best:
            best, at = accs[k], k
    rate = correct(p, y) / len(y)
    print(f"{last:.4f} {first:.4f} {best:.4f} {at} {rate:.4f}")


if __name__ == "__main__":
    main()
'''


def test_negative_indexes_of_a_history_and_ints_returned_by_helpers(tmp_path):
    """accs[-1] of a history returned by a helper (t100 tune) and `return int(...)` in a helper used with `/`."""
    (tmp_path / "n.py").write_text(NEGINDEX)
    py = subprocess.run([sys.executable, "n.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "n.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "ok" in t.stdout, t.stdout + t.stderr
    aleron = (tmp_path / "n.ale").read_text()
    assert "item(accs[rows(accs) - 1])" in aleron, aleron
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "n.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


MIXEDWIDTH = '''import numpy as np
import torch


def load(path):
    try:
        return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    except FileNotFoundError:
        print(f"missing {path}")
        raise


def main():
    tr = load("train.csv")
    un = load("unlabeled.csv")
    x = torch.tensor(tr[:, :2])
    u = torch.tensor(un)
    print(f"{x.shape[1]} {u.shape[1]} {float(u.sum()):.1f} {float(x.sum()):.1f}")


if __name__ == "__main__":
    main()
'''


def test_one_reader_for_files_of_different_widths_inside_a_try(tmp_path):
    """A program's reader function (try/except FileNotFoundError around np.loadtxt) used for train.csv (3 columns)
    and unlabeled.csv (2): the handler is dropped and the column count is read from each file at run time."""
    (tmp_path / "m.py").write_text(MIXEDWIDTH)
    (tmp_path / "train.csv").write_text("a,b,y\n1,2,0\n3,4,1\n")
    (tmp_path / "unlabeled.csv").write_text("a,b\n5,6\n7,8\n")
    py = subprocess.run([sys.executable, "m.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "m.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "ok" in t.stdout, t.stdout + t.stderr
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "m.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


LOOPREAD = '''import csv

import torch

FILES = ["u.csv", "t.csv"]


def read_rows(name):
    rows = []
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            rows.append([float(v) for v in row])
    return rows


def main():
    data = {}
    for name in FILES:
        try:
            data[name] = read_rows(name)
        except (OSError, ValueError, StopIteration):
            print(f"error: cannot read {name}")
            return
    u = torch.tensor(data["u.csv"], dtype=torch.float32)
    mean = u.mean(dim=0)

    def split(name):
        t = torch.tensor(data[name], dtype=torch.float32)
        x = t[:, :2] - mean
        y = t[:, 2].long()
        return x, y

    x, y = split("t.csv")
    print(f"{float(x.sum()):.4f} {int(y.sum())} {x.shape[0]}")


if __name__ == "__main__":
    main()
'''


def test_loop_reader_nested_function_and_a_width_known_only_at_run_time(tmp_path):
    """t100 semi: rows.append([float(v) for v in row]) in a csv.reader loop, a dict of files filled in a
    try, and `def split(name)` inside main(). The files are not next to the .py, so u.csv (2 columns) and
    t.csv (3) are read with run-time widths, and `t[:, :2] - mean` must still check through read_rows."""
    aleron, _, notes = translate(LOOPREAD, str(tmp_path / "elsewhere" / "r.py"))
    assert "fn split" not in aleron and "split(" not in aleron, aleron
    assert errors(aleron) == [], aleron
    (tmp_path / "r.py").write_text(LOOPREAD)
    (tmp_path / "u.csv").write_text("a,b\n1,2\n3,4\n\n")
    (tmp_path / "t.csv").write_text("a,b,y\n1,1,0\n5,2,1\n0,0,1\n")
    py = subprocess.run([sys.executable, "r.py"], capture_output=True, text=True, cwd=tmp_path)
    (tmp_path / "r.ale").write_text(aleron)
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "r.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


CSVFORMS = '''import csv

import torch


def load_whole(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    x = torch.tensor([[float(v) for v in r[:2]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[2])) for r in rows], dtype=torch.long)
    return x, y


def load_header(name):
    with open(name, newline="") as f:
        rows = list(csv.reader(f))
    data = [[float(v) for v in r] for r in rows[1:] if r]
    return torch.tensor(data, dtype=torch.float32)


def load_loop(path):
    xs = []
    ys = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row:
                continue
            vals = [float(v) for v in row]
            xs.append(vals[:2])
            ys.append(int(vals[2]))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def main():
    data = {}
    for name in ["d.csv"]:
        data[name] = load_header(name)
    a, b = load_whole("d.csv")
    c, d = load_loop("d.csv")
    t = data["d.csv"]
    r = (t[:, :2] * 1.5).round()
    print(f"{float(a.sum()):.4f} {int(b.sum())} {float(c.sum()):.4f} {int(d.sum())} {float(r.sum()):.4f} "
          f"{abs(float(a.sum()) - 10.0):.4f} {round(2.5)}")


if __name__ == "__main__":
    main()
'''


TUPLEINIT = '''import csv

import torch


def load(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row:
                continue
            xs.append([float(v) for v in row[:-1]])
            ys.append(int(float(row[-1])))
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def main():
    x, y = load("d.csv")
    n_val = int(x.shape[0] * 0.5)
    print(f"{n_val} {int(y.sum())}")


if __name__ == "__main__":
    main()
'''


def test_csv_reader_forms_round_and_abs_keep_their_python_meaning(tmp_path):
    """list(csv.reader(f))[1:], rows[1:] of a whole read, a reader loop filling two lists through
    `vals = [float(v) for v in row]`; a local `data` of a reader fn next to a `data` dict of main;
    x.round() and round(n) (halves to even), abs(n) of a number."""
    (tmp_path / "d.csv").write_text("a,b,y\n0.5,1.0,1\n2.5,-1.0,0\n\n1.5,3.0,2\n")
    (tmp_path / "c.py").write_text(CSVFORMS.replace("for r in rows], dtype", "for r in rows if r], dtype"))
    aleron, _, _ = translate(TUPLEINIT, str(tmp_path / "c.py"))
    assert "rows_reader" in aleron and "rows(x) * 0.5" not in aleron and "float(rows(x)) * 0.5" in aleron, aleron
    py = subprocess.run([sys.executable, "c.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "c.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "ok" in t.stdout, t.stdout + t.stderr
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "c.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


GENARG = '''import numpy as np
import torch
import torch.nn as nn


def epoch(model, opt, x, y, gen):
    perm = torch.randperm(x.shape[0], generator=gen)
    for i in range(0, x.shape[0], 16):
        idx = perm[i:i + 16]
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        opt.step()


def main():
    x = torch.randn(64, 4)
    y = (x[:, 0] > 0).long()
    model = nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    gen = torch.Generator().manual_seed(2)
    means = np.zeros(5)
    for e in range(5):
        epoch(model, opt, x, y, gen)
        with torch.no_grad():
            means[e] = (model(x).argmax(1) == y).float().mean().item()
    best = int(np.argmax(means))
    print(f"best={best}")


if __name__ == "__main__":
    main()
'''


def test_a_generator_passed_to_a_function_and_int_of_np_argmax():
    """t96 tune: torch.Generator().manual_seed(2) passed to a training fn; t101 tune: int(np.argmax(means))."""
    aleron, _, _ = translate(GENARG, "g.py")
    assert errors(aleron) == [], aleron
    assert "int(item(argmax(" in aleron, aleron


CLOSURES = '''import sys

import numpy as np
import torch
import torch.nn as nn


def load(name, labeled):
    try:
        d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
        if d.shape[0] == 0:
            raise ValueError("empty")
    except (OSError, ValueError):
        print(f"error: cannot read {name}")
        sys.exit(1)
    if labeled:
        return torch.tensor(d[:, :-1]), torch.tensor(d[:, -1]).long()
    return torch.tensor(d)


def main():
    torch.manual_seed(0)
    (xa, ya), (xb, yb) = load("a.csv", True), load("b.csv", True)
    u = load("u.csv", False)
    mean = u.mean(0)
    model = nn.Linear(2, 2)
    best_test = None

    def accuracy(x, y):
        with torch.no_grad():
            return (model(x - mean).argmax(1) == y).float().mean().item()

    best_test = accuracy(xb, yb) + accuracy(xa, ya)
    print(f"{best_test:.4f} {xa.shape[1]} {u.shape[0]}")


if __name__ == "__main__":
    main()
'''


def test_nested_unpacking_closures_and_flag_parameters(tmp_path):
    """(xa, ya), (xb, yb) = load(...), load(...); a closure `accuracy` used inside an expression (lifted, with
    `model` and `mean` passed); load(name, True) / load(name, False) returning a pair or one tensor; a
    `best_test = None` start value is not reported; `if d.shape[0] == 0: raise` inside the handled read."""
    aleron, _, _ = translate(CLOSURES, str(tmp_path / "elsewhere" / "c.py"))
    assert errors(aleron) == [], aleron
    assert "fn load_2" in aleron and "fn accuracy" in aleron, aleron
    (tmp_path / "c.py").write_text(CLOSURES)
    (tmp_path / "a.csv").write_text("p,q,y\n1,2,0\n3,1,1\n0,0,1\n")
    (tmp_path / "b.csv").write_text("p,q,y\n2,2,1\n1,3,0\n")
    (tmp_path / "u.csv").write_text("p,q\n1,1\n2,0\n")
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "c.py"], capture_output=True, text=True, cwd=tmp_path)
    assert t.stdout.startswith("ok"), t.stdout + t.stderr
    py = subprocess.run([sys.executable, "c.py"], capture_output=True, text=True, cwd=tmp_path)
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "c.ale"], capture_output=True, text=True, cwd=tmp_path)
    got = r.stdout.strip().splitlines()[-1].split()
    want = py.stdout.split()
    assert got[1:] == want[1:], (r.stdout + r.stderr, py.stdout)     # the accuracies differ: Aleron draws its own weights


TUPLEIDX = '''import csv

import numpy as np
import torch

FILES = ("a.csv", "b.csv")


def read_matrix(name):
    feats = []
    labels = []
    try:
        with open(name, newline="") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if not row:
                    continue
                vals = [float(v) for v in row]
                if len(vals) < 3:
                    raise ValueError("short row")
                feats.append(vals[:2])
                labels.append(int(vals[2]))
    except (OSError, ValueError, StopIteration):
        return None
    return feats, labels


def read_ints(name):
    xs = []
    with open(name) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            vals = [int(v) for v in row]
            xs.append(vals[:2])
    return np.array(xs, dtype=np.float32)


def main():
    loaded = {}
    for name in FILES:
        result = read_matrix(name)
        if result is None:
            print(f"error: cannot read {name}")
            return
        loaded[name] = result
    xa = torch.tensor(loaded["a.csv"][0], dtype=torch.float32)
    yb = torch.tensor(loaded["b.csv"][1], dtype=torch.long)
    c = torch.from_numpy(np.ascontiguousarray(read_ints("c.csv")))
    best = (0.0, -1)
    for e in range(3):
        score = float(xa.sum().item()) * (e - 1) ** 2
        if score > best[0]:
            best = (score, e)
    print(f"{xa.sum().item():.4f} {yb.sum().item()} {c.sum().item():.4f} {best[0]:.4f} {best[1]}")


if __name__ == "__main__":
    main()
'''


def test_tuple_indexes_a_reader_inside_a_try_and_int_columns(tmp_path):
    """t103 full: `feats = []` before `try: with open(...)` with a check that raises inside the loop, the pair it
    returns kept in a dict and read back as loaded[name][0]; `best = (score, e)` read as best[0] / best[1];
    t103 digits: np.ascontiguousarray; seqcls: `vals = [int(v) for v in row]`."""
    (tmp_path / "a.csv").write_text("u,v,y\n0.5,1.0,1\n2.5,-1.0,0\n")
    (tmp_path / "b.csv").write_text("u,v,y\n1.5,3.0,2\n\n0.0,0.5,1\n")
    (tmp_path / "c.csv").write_text("u,v,w\n1,2,9\n3,4,9\n")
    (tmp_path / "t.py").write_text(TUPLEIDX)
    aleron, _, notes = translate(TUPLEIDX, str(tmp_path / "t.py"))
    assert "best_0" in aleron and "loaded_a_0" in aleron.replace("loaded_a_csv_0", "loaded_a_0"), aleron
    py = subprocess.run([sys.executable, "t.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "t.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "ok" in t.stdout, t.stdout + t.stderr
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "t.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


MISSINGFLAG = '''import numpy as np


def read_file(name):
    try:
        return np.loadtxt(name, delimiter=",", skiprows=1, ndmin=2)
    except OSError:
        return None


names = ["a.csv", "b.csv"]
arrays = []
missing = None
for name in names:
    arr = read_file(name)
    if arr is None:
        missing = name
        break
    arrays.append(arr)

if missing is not None:
    print("error: cannot read " + missing)
else:
    a = arrays[0]
    b = arrays[1]
    print(f"{a.sum():.4f} {b.sum():.4f}")
'''


def test_a_missing_file_flag_that_only_a_failed_read_sets(tmp_path):
    """t98 semi: `missing = None`, set to the file name only where a read failed, then
    `if missing is not None: print(error) else: <the program>`: once the reads cannot fail it is always None."""
    (tmp_path / "a.csv").write_text("u,v\n0.5,1.0\n2.5,-1.0\n")
    (tmp_path / "b.csv").write_text("u,v\n1.5,3.0\n")
    (tmp_path / "m.py").write_text(MISSINGFLAG)
    aleron, _, _ = translate(MISSINGFLAG, str(tmp_path / "m.py"))
    assert "missing" not in aleron, aleron
    py = subprocess.run([sys.executable, "m.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "m.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "ok" in t.stdout, t.stdout + t.stderr
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "m.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


TEXTPREP = '''import sys
from collections import Counter

import torch
import torch.nn as nn

LEN = 4


def tokenize(text):
    return text.strip().lower().split()


def read(path):
    labels, toks = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            label, text = line.rstrip("\\n").split("\\t")
            labels.append(int(label))
            toks.append(tokenize(text))
    return labels, toks


class Bag(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.emb = nn.Embedding(v, 3)
        self.fc = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(1))


def main():
    labels, toks = read("d.tsv")
    counts = Counter(w for ws in toks for w in ws)
    vocab = {w: i + 2 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= 2))}
    x = torch.tensor([[vocab.get(w, 1) for w in ws[:LEN]] + [0] * (LEN - len(ws[:LEN])) for ws in toks])
    y = torch.tensor(labels)
    torch.manual_seed(0)
    m = Bag(len(vocab) + 2)
    torch.save(m.state_dict(), "m.pt")
    back = Bag(len(vocab) + 2)
    back.load_state_dict(torch.load("m.pt"))
    with torch.no_grad():
        diff = (m(x) - back(x)).abs().max().item()
    print(f"{x.sum().item()} {y.sum().item()} {diff}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def test_text_preparation_runs_as_python_behind_extern(tmp_path):
    """reviews: reading text, a vocabulary from word counts and word ids have no Aleron values. The statements
    before the model run as Python (solution_prep.py, `extern`); the vocabulary size is read when translating,
    as a CSV's column count is; back.load_state_dict(torch.load(p)) is load_model; main's last `return 0` goes."""
    (tmp_path / "d.tsv").write_text("1\tGood good movie\n0\tbad Movie bad\n1\tgood fun\n0\tbad film\n")
    (tmp_path / "t.py").write_text(TEXTPREP)
    py = subprocess.run([sys.executable, "t.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "t.py"], capture_output=True, text=True, cwd=tmp_path)
    assert t.stdout.startswith("ok"), t.stdout + t.stderr
    aleron = (tmp_path / "t.ale").read_text()
    assert 'extern "t_prep.py"' in aleron
    assert "fn prep(f0: Str) -> Result[(Tensor[i64, ?N1, 4], Tensor[i64, ?N1]), Str]" in aleron and 'prep("d.tsv")' in aleron
    assert "Embedding(5 -> 3)" in aleron and "load_model(Bag" in aleron and "Bag(seed" in aleron.split("load_model")[0], aleron
    assert "def prep(f0):" in (tmp_path / "t_prep.py").read_text()
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "t.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


TEXTLEAK = TEXTPREP.replace('''    labels, toks = read("d.tsv")''', '''    labels, toks = read("d.tsv")
    tlabels, ttoks = read("test.tsv")''').replace('''    y = torch.tensor(labels)''', '''    y = torch.tensor(labels)
    xt = torch.tensor([[vocab.get(w, 1) for w in ws[:LEN]] + [0] * (LEN - len(ws[:LEN])) for ws in ttoks])
    yt = torch.tensor(tlabels)''').replace('''    m = Bag(len(vocab) + 2)
''', '''    m = Bag(len(vocab) + 2)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    for _ in range(3):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(xt), yt)
        loss.backward()
        opt.step()
''')


def test_test_data_prepared_in_python_is_still_test_data(tmp_path):
    """The extern functions take the data files' names: what prep reads from test.tsv is test data to Aleron,
    so training on it is E0601 as it would be for data Aleron read itself."""
    (tmp_path / "d.tsv").write_text("1\tGood good movie\n0\tbad Movie bad\n1\tgood fun\n0\tbad film\n")
    (tmp_path / "test.tsv").write_text("1\tgood movie\n0\tbad fun\n")
    (tmp_path / "t.py").write_text(TEXTLEAK)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "t.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "E0601" in t.stdout + t.stderr, t.stdout + t.stderr
    aleron = (tmp_path / "t.ale").read_text()
    assert 'prep("d.tsv")' in aleron and 'prep_2("test.tsv")' in aleron, aleron


def test_generated_tensors_moved_to_python_keep_their_sizes():
    """Only data read from a file gets a row symbol; torch.randn(3 * 30 * 30, 6) stays [2700, 6]."""
    from aleron.pyprep import _aleron_type
    assert _aleron_type(("T", "float32", [2700, 6]), None) == "Tensor[f32, 2700, 6]"
    assert _aleron_type(("T", "float32", [64, 3]), {}) == "Tensor[f32, ?N1, 3]"


def test_numbers_read_from_csv_lines_are_not_moved_to_python():
    """strip().split(",") of CSV lines is reading numbers, which Aleron can check: only word work moves out."""
    from aleron.pyprep import _textual
    import ast
    assert not _textual([ast.parse("rows = [list(map(float, l.strip().split(','))) for l in f]")])
    assert _textual([ast.parse("ws = text.lower().split()")])
    assert _textual([ast.parse("ids = [vocab.get(w, 1) for w in ws]")])


LABELFLAG = '''import csv

import torch


def load(name, has_label):
    with open(name, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        feats = []
        labels = []
        for row in reader:
            if not row:
                continue
            feats.append([float(v) for v in row[:2]])
            if has_label:
                labels.append(int(row[2]))
    x = torch.tensor(feats, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long) if has_label else None
    return x, y


def main():
    names = ["u.csv", "a.csv"]
    loaded = {}
    for name in names:
        try:
            loaded[name] = load(name, name != "u.csv")
        except Exception:
            print(f"error: cannot read {name}")
            return
    U, _ = loaded["u.csv"]
    X, y = loaded["a.csv"]
    print(f"{U.sum().item():.4f} {X.sum().item():.4f} {y.sum().item()}")


if __name__ == "__main__":
    main()
'''


def test_a_label_flag_computed_from_the_file_name(tmp_path):
    """t104 semi: load(name, name != "u.csv") in a loop over the files, labels appended under `if has_label:`
    inside the reader loop, and (x, None) for the unlabeled file whose second part every caller drops."""
    (tmp_path / "u.csv").write_text("p,q\n0.5,1.0\n2.5,-1.0\n")
    (tmp_path / "a.csv").write_text("p,q,y\n1.5,3.0,2\n\n0.0,0.5,1\n")
    (tmp_path / "f.py").write_text(LABELFLAG)
    py = subprocess.run([sys.executable, "f.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "f.py"], capture_output=True, text=True, cwd=tmp_path)
    assert "ok" in t.stdout, t.stdout + t.stderr
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "f.ale"], capture_output=True, text=True, cwd=tmp_path)
    want = [float(v) for v in py.stdout.split()]
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, want), (r.stdout + r.stderr, py.stdout)


PATCHES = '''import csv

import numpy as np
import torch


def load(path):
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        rows = [[int(v) for v in row] for row in reader]
    data = np.array(rows)
    return data[:, :16], data[:, 16]


def patches(x):
    img = x.reshape(-1, 4, 4)
    parts = []
    for r in (0, 2):
        for c in range(2):
            p = img[:, r:r + 2, c * 2:c * 2 + 2].reshape(-1, 4)
            parts.append(p)
    return np.stack(parts, axis=1)


def main():
    X, y = load("d.csv")
    t = patches(X.astype(np.float64))
    s = t[:, 1, :].sum()
    scale = float(X.max()) if X.max() > 0 else 1.0
    if s == int(s):
        s = int(s)
    z = torch.tensor(t / scale, dtype=torch.float32)
    print(f"{s} {scale} {z.sum().item():.4f} {y.sum()}")


if __name__ == "__main__":
    main()
'''


def test_fixed_lists_of_parts_and_numpy_totals(tmp_path):
    """vit/seqcls solutions: rows of ints read with a comprehension over csv.reader; a list of patches filled
    by loops with fixed bounds, then np.stack; X.max() / X.sum() of a numpy array are Python numbers (in a
    comparison and bound to a name); s = int(s) to print a whole number keeps s a Float in Aleron."""
    rows = ["%s,%d" % (",".join(str((i * 7 + j * 3) % 10) for j in range(16)), i % 3) for i in range(5)]
    head = ",".join([f"p{j}" for j in range(16)] + ["y"])
    (tmp_path / "d.csv").write_text(head + "\n" + "\n".join(rows) + "\n")
    (tmp_path / "p.py").write_text(PATCHES)
    py = subprocess.run([sys.executable, "p.py"], capture_output=True, text=True, cwd=tmp_path)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "p.py"], capture_output=True, text=True, cwd=tmp_path)
    assert t.stdout.startswith("ok"), t.stdout + t.stderr
    aleron = (tmp_path / "p.ale").read_text()
    assert "read_csv" in aleron and "concat([" in aleron, aleron
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "p.ale"], capture_output=True, text=True, cwd=tmp_path)
    got = [float(v) for v in r.stdout.strip().splitlines()[-1].split()]
    assert np.allclose(got, [float(v) for v in py.stdout.split()]), (r.stdout + r.stderr, py.stdout)


def test_a_loop_over_the_data_files_is_followed_per_file():
    """t8 semi: for name in names: rows[name] = load(name); if name == "unlabeled.csv": X_unl = ... -- X_unl
    (and a mean of it) comes from unlabeled.csv only, so normalizing with it does not make every value test
    data; the same loop with the test file's branch is still test data."""
    import ast
    from aleron.pyprep import _deps
    def deps(branch):
        src = f'''names = ["unlabeled.csv", "train.csv", "test.csv"]
rows = {{}}
for name in names:
    try:
        rows[name] = load(name)
        if name == "{branch}":
            X_unl = feats(rows[name])
    except OSError:
        pass
mean = X_unl.mean(axis=0)
X_train = rows["train.csv"]
'''
        return _deps(ast.parse(src).body, {}, {"unlabeled.csv", "train.csv", "test.csv"})[0]
    d = deps("unlabeled.csv")
    assert d["X_unl"] == {"unlabeled.csv"} and d["mean"] == {"unlabeled.csv"} and d["X_train"] == {"train.csv"}
    assert deps("test.csv")["mean"] == {"test.csv"}


DROPOUT = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 16)
        self.drop = nn.Dropout(0.3)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.drop(F.relu(self.fc1(x))))


def accuracy(model, x, y):
    EVAL
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def main():
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    y = (x[:, 0] > 0).long()
    xv = torch.randn(32, 4)
    yv = (xv[:, 0] > 0).long()
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(5):
        TRAIN
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        print(f"val_acc={accuracy(model, xv, yv)}")


if __name__ == "__main__":
    main()
'''


@pytest.mark.parametrize("ev,tr,want", [("pass", "pass", ["W0607"]), ("model.eval()", "pass", ["W0608"]),
                                        ("model.eval()", "model.train()", [])])
def test_train_and_eval_modes_of_the_python_program(ev, tr, want):
    """Aleron switches Dropout off where a call never reaches a loss; the Python program that runs has its own
    modes: no .eval() at all (W0607), or .eval() in the training loop without .train() (W0608)."""
    from aleron.pycheck import mode_checks
    src = DROPOUT.replace("EVAL", ev).replace("TRAIN", tr)
    assert [d.code for d in mode_checks(src)] == want


def test_a_fresh_model_per_setting_is_in_training_mode():
    """for lr in lrs: model = Net(); train; accuracy(model) with .eval() inside: each setting's model starts in
    training mode, and its epoch loop never evaluates, so nothing trains in eval mode."""
    from aleron.pycheck import mode_checks
    main = (
        "def main():\n"
        "    x = torch.randn(64, 4)\n"
        "    y = (x[:, 0] > 0).long()\n"
        "    for lr in (0.1, 0.01):\n"
        "        model = Net()\n"
        "        opt = torch.optim.Adam(model.parameters(), lr=lr)\n"
        "        for epoch in range(5):\n"
        "            opt.zero_grad()\n"
        "            F.cross_entropy(model(x), y).backward()\n"
        "            opt.step()\n"
        "        print(accuracy(model, x, y))\n")
    src = DROPOUT.replace("EVAL", "model.eval()").split("def main():")[0] + main
    assert [d.code for d in mode_checks(src)] == []
    # the same with the evaluation inside the epoch loop: that loop trains in eval mode
    src2 = src.replace("            opt.step()\n        print(", "            opt.step()\n            print(")
    assert [d.code for d in mode_checks(src2)] == ["W0608"]


TEXTGLOBAL = '''import torch
import torch.nn as nn

LEN = 4
toks = []
with open("d.tsv", encoding="utf-8") as f:
    for line in f:
        toks.append(line.rstrip("\\n").split("\\t")[1].lower().split())
vocab = {}
for ws in toks:
    for w in ws:
        if w not in vocab:
            vocab[w] = len(vocab) + 2
vocab_size = len(vocab) + 2
x = torch.tensor([[vocab.get(w, 1) for w in ws[:LEN]] + [0] * (LEN - len(ws[:LEN])) for ws in toks])


class Bag(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 3)
        self.fc = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(1))


m = Bag()
print(m(x).sum().item())
'''


def test_a_model_class_reading_a_size_the_data_sets(tmp_path):
    """t109 reviews: `self.emb = nn.Embedding(vocab_size, 32)` in __init__, with vocab_size a global set from
    the words of the data: the statements up to it run as Python, and the size is read when translating."""
    (tmp_path / "d.tsv").write_text("1\tGood good movie\n0\tbad Movie bad\n1\tgood fun\n0\tbad film\n")
    (tmp_path / "t.py").write_text(TEXTGLOBAL)
    t = subprocess.run([sys.executable, "-m", "aleron", "from-python", "t.py"], capture_output=True, text=True,
                       cwd=tmp_path)
    assert t.stdout.startswith("ok"), t.stdout + t.stderr
    assert "Embedding(7 -> 3)" in (tmp_path / "t.ale").read_text()
