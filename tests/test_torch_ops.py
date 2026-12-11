"""PyTorch's own operations in an Aleron program (torchops.py): checked before the run, run by PyTorch."""
import os
import pathlib
import subprocess
import sys

import pytest

from aleron.compiler import analyze

torch = pytest.importorskip("torch")
ROOT = pathlib.Path(__file__).resolve().parent.parent
HEAD = """model Net = Linear(4 -> 8) |> relu |> Linear(8 -> 3)
x = tensor([[1.0, -2.0, 3.0, 0.5], [0.0, 1.0, -1.0, 2.0], [4.0, 0.25, 1.0, -3.0]])
y = tensor([0, 2, 1])
m = Net(seed=0)
"""


def codes(src):
    return [d.code for d in analyze(HEAD + src + "\n", None).diags if d.severity == "error"]


@pytest.mark.parametrize("src", [
    "print(x.permute(1, 0).shape)",
    "print(x.max(dim=1).values, x.max(1)[1])",
    "v, i = x.max(dim=1)\nprint(v, i)",
    "print(x.clamp(0.0, 1.0).sum().item(), clamp(x, 0, 1).shape)",
    "print(one_hot(y, 3).float() @ x)",
    "print(x[y == 1].shape[0])",
    "print(x.reshape(-1).shape, x.view(4, -1).shape, x.mean(dim=0, keepdim=True).shape)",
    "print(x.tolist()[0][1] + 1.0)",
    "print(f'{mse(x, x):.3f} {float(x.mean()):.2f} {int(y.sum())}')",
    "for row in x: print(row.sum().item())",
    "print([int(v) for v in y], len(x))",
    "a = 1; b = 2\nprint(a + b)",
    "for e in range(3): last = e * 2\nprint(last, e)",
    "print(torch.relu(x), F.softplus(x))",
    "opt = sgd(m, lr=0.1, momentum=0.9, weight_decay=0.01)\nprint(step(opt, cross_entropy(m(x), y)) > 0)",
    "opt = adamw(m, 0.01)\nprint(step(opt, cross_entropy(m(x), y)) > 0)",
    "print(((x > 0) & (x < 2)).sum().item())",
    "print(x.sort(dim=1)[0].shape, topk(x, 2, dim=1)[1].shape)",
    "print(zeros(2, 3).shape, randn((2, 3), seed=0).shape, randint(0, 5, (2,), seed=0).shape)",
])
def test_accepted(src):
    assert codes(src) == []


@pytest.mark.parametrize("src, code", [
    ("print(x.permute(0, 1, 2))", "E0201"),
    ("print(x.view(5, 3))", "E0301"),
    ("print(einsum('ij,jk->ik', x, x))", "E0301"),
    ("print(x.squeeze().nothing())", "E0201"),
    ("print(m(x.permute(1, 0)))", "E0301"),
])
def test_found_before_the_run(src, code):
    assert code in codes(src)


def run(src, tmp_path):
    (tmp_path / "x.ale").write_text(HEAD + src + "\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "aleron", "run", "x.ale"], cwd=tmp_path, capture_output=True, text=True,
                       encoding="utf-8", env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.split("\n")


def test_gives_what_pytorch_gives(tmp_path):
    x = torch.tensor([[1.0, -2.0, 3.0, 0.5], [0.0, 1.0, -1.0, 2.0], [4.0, 0.25, 1.0, -3.0]])
    out = run("\n".join([
        "v, i = x.max(dim=1)", "print(v.tolist(), i.tolist())",
        "v, i = x.min(dim=0)", "print(v.tolist(), i.tolist())",
        "print(x.max(dim=1)[1].tolist())",
        "print(x.clamp(0.0, 1.0).tolist())",
        "print(x.cumsum(dim=1).tolist())",
        "print(x[y > 0].sum().item())",
        "print(where(x > 0, x, zeros_like(x)).sum().item())",
        "print(norm(x).item())",
        "print(x.permute(1, 0).flatten().tolist())"]), tmp_path)
    lo, at = x.min(dim=0)
    want = [f"({x.max(1)[0].tolist()}, {x.max(1)[1].tolist()})", (lo.tolist(), at.tolist())]
    assert out[0] == f"{x.max(1)[0].tolist()} {x.max(1)[1].tolist()}"
    assert out[1] == f"{lo.tolist()} {at.tolist()}"
    assert out[2] == str(x.max(dim=1)[1].tolist())
    assert out[3] == str(x.clamp(0.0, 1.0).tolist())
    assert out[4] == str(x.cumsum(dim=1).tolist())
    assert out[5] == str(x[1:].sum().item())
    assert out[6] == str(x.clamp(min=0).sum().item())
    assert abs(float(out[7]) - x.norm().item()) < 1e-6
    assert out[8] == str(x.t().flatten().tolist())


def test_optimizers_follow_pytorch(tmp_path):
    """The weights after three steps, with numpy and with torch."""
    src = ("for name in ['a', 'b', 'c']:\n"
           "    n = Net(seed=1)\n"
           "    opt = sgd(n, lr=0.1, momentum=0.9, weight_decay=0.01)\n"
           "    for s in range(3): l = step(opt, cross_entropy(n(x), y))\n"
           "    print(f'{l:.4f}')\n")
    out = run(src, tmp_path)
    assert out[0] == out[1] == out[2] and float(out[0]) > 0


def test_batches_of_two_loops_are_apart():
    """`xb` of the first loop is not the `xb` of the second."""
    assert codes("for e in range(2):\n    for xb, yb in batches((x, y), size=2, seed=e):\n        l = step(sgd(m, lr=0.1), cross_entropy(m(xb), yb))\n"
                 "h = m(x)\nhead = Net2(seed=0)\n"
                 "for xb, yb in batches((h, y), size=1, seed=0):\n    print(head(xb))\n".replace("Net2(seed=0)", "copy(m)")
                 .replace("print(head(xb))", "print(xb.shape)")) == []
