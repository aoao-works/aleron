"""Idioms of widely used PyTorch code (pytorch/examples, nanoGPT, minGPT, ...). Each was once reported wrongly by the
checks: a correct program must pass, and the same idiom turned unsafe must still be refused."""
import pytest

from aleron import plain
from aleron.pysafe import safety_checks


def errors(src: str, tmp_path) -> list:
    f = tmp_path / "prog.py"
    f.write_text(src, encoding="utf-8")
    return [(d.code, d.line) for d in plain.check(src, str(f), imports_all=True) if d.severity == "error"]


def test_attributes_that_nn_module_sets_in_its_init(tmp_path):
    """`self.training` is set by nn.Module.__init__ and only declared on the class (pytorch/examples gat)."""
    src = ("import torch\nfrom torch import nn\nimport torch.nn.functional as F\n\n"
           "class Layer(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lin = nn.Linear(4, 4)\n\n"
           "    def forward(self, x):\n        return F.dropout(self.lin(x), 0.5, training=self.training)\n\n"
           "print(Layer()(torch.zeros(2, 4)).shape)\n")
    assert errors(src, tmp_path) == []
    assert ("E0101", 11) in errors(src.replace("self.training", "self.trainning"), tmp_path)


@pytest.mark.parametrize("src", [
    # pytorch/examples word_language_model: the kind of RNN named by an option
    "import torch.nn as nn\nkind = input()\nrnn = getattr(nn, kind)(4, 8, 2, dropout=0.1)\n",
    "import torch\nfrom torch import nn\nk = input()\nm = getattr(nn, k)(3, 4)\nopt = getattr(torch.optim, k)(m.parameters(), lr=0.1)\n",
    "import torch\nimport torch.nn.functional as F\nact = input()\ny = getattr(F, act)(torch.zeros(3))\n",
    "import torch\nname = input()\nsched = getattr(torch.optim.lr_scheduler, name)(None)\n",
])
def test_pytorch_classes_picked_by_name(src):
    assert [d.code for d in safety_checks(src)] == []


@pytest.mark.parametrize("src", [
    "import torch.nn.functional as F\nk = input()\nm = getattr(F, k)\n",                  # F.importlib, kept for later
    "import torch\nk = input()\ngetattr(torch, k)(1)\n",                                  # torch.load, torch.os
    "from torch import nn\nimport os\nnn = os\nk = input()\ngetattr(nn, k)('ls')\n",      # not PyTorch any more
    "import torch.nn.functional as F\ngetattr = lambda a, b: print\nk = input()\ngetattr(F, k)(1)\n",
    # lr_scheduler holds functools.partial: what it is given is still looked at
    "import os\nimport torch\nk = input()\ngetattr(torch.optim.lr_scheduler, k)(os.system, 'ls')()\n",
])
def test_names_worked_out_elsewhere_stay_refused(src):
    assert any(d.code in ("E0702", "E0706") for d in safety_checks(src))


def test_from_python_checks_what_it_cannot_translate(tmp_path, monkeypatch, capsys):
    """A program the translator cannot read yet still gets every other check, and a note of what was left out."""
    import types

    from aleron import cli, frompy

    def stop(*a, **k):
        raise frompy.Unsupported(types.SimpleNamespace(lineno=3), "`nn.Thing` is not supported")
    monkeypatch.setattr(frompy, "translate_files", stop)
    f = tmp_path / "train.py"
    f.write_text("import torch\nx = torch.zeros(3)\nprint(x, y)\n", encoding="utf-8")
    assert cli.main(["from-python", str(f)]) == 1
    out = capsys.readouterr().out
    assert "E0101" in out and "line 3" in out and "X0001" not in out
    f.write_text("import torch\nx = torch.zeros(3)\nprint(x)\n", encoding="utf-8")
    assert cli.main(["from-python", str(f)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "ok"


MODEL = '''import torch
from torch import nn

H = 16


class Net(nn.Module):
    def __init__(self, hidden, classes=3):
        super().__init__()
        self.rnn = nn.LSTM(8, hidden, batch_first=True)
        self.head = nn.Linear(HEAD_IN, classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


m = Net(H)
x = torch.randn(4, 10, 8)
y = torch.randint(0, 3, (BATCH,))
print(nn.functional.cross_entropy(m(x), y))
'''


@pytest.mark.parametrize("head_in,batch,want", [
    ("hidden", "4", []),
    ("H", "4", []),
    ("hidden + 1", "4", [("E0301", 15)]),            # sizes given to the model's __init__ and worked out of them
    ("H * 2", "4", [("E0301", 15)]),                 # a size worked out of a constant of the module
    ("hidden", "5", [("E0301", 21)]),                # 4 scores, 5 labels
])
def test_shapes_through_the_programs_own_modules(head_in, batch, want, tmp_path):
    assert errors(MODEL.replace("HEAD_IN", head_in).replace("BATCH", batch), tmp_path) == want


def test_which_layer_of_a_sequential(tmp_path):
    src = ("import torch\nfrom torch import nn\n"
           "net = nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.Conv2d(8, 32, 3))\n"
           "print(net(torch.randn(2, 3, 28, 28)))\n")
    f = tmp_path / "prog.py"
    f.write_text(src, encoding="utf-8")
    [d] = plain.check(src, str(f), imports_all=True)
    assert d.msg.startswith("item 2 of `Sequential`: `Conv2d` takes 8 channels") and d.fix.startswith("nn.Conv2d(16, 32")


def test_split_of_a_shape_that_is_not_known(tmp_path):
    """`q, k, v = x.chunk(3, -1)` where x comes from a layer of unknown size (pytorch/tutorials sdpa)."""
    src = ("import torch\nfrom torch import nn\n\nclass A(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n"
           "        self.c = nn.Linear(d, 3 * d)\n\n    def forward(self, x):\n        q, k, v = self.c(x).chunk(3, -1)\n"
           "        return q + k + v\n\nprint(A(int(input()))(torch.randn(2, 4)))\n")
    assert errors(src, tmp_path) == []


def test_attributes_that_parametrize_adds(tmp_path):
    """register_parametrization gives a layer `.parametrizations` (pytorch/tutorials parametrizations)."""
    src = ("import torch\nfrom torch import nn\nimport torch.nn.utils.parametrize as parametrize\n\n"
           "class Sym(nn.Module):\n    def forward(self, X):\n        return X.triu() + X.triu(1).transpose(-1, -2)\n\n"
           "layer = nn.Linear(3, 3)\nparametrize.register_parametrization(layer, 'weight', Sym())\n"
           "print(layer.parametrizations.weight.original)\n")
    assert errors(src, tmp_path) == []
    assert errors("import torch\nfrom torch import nn\nlayer = nn.Linear(3, 3)\nprint(layer.wieght)\n", tmp_path) == [("E0101", 4)]


def test_a_library_that_is_not_installed(tmp_path):
    f = tmp_path / "prog.py"
    f.write_text("import cv2\nprint(cv2)\n", encoding="utf-8")
    [d] = [d for d in plain.check(f.read_text(), str(f), imports_all=True) if d.code == "E0101"]
    assert "not installed" in d.msg and d.fix.startswith("pip install opencv-python")


@pytest.mark.parametrize("layers,want", [
    ("nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Linear(256, 10)", [("E0301", 3)]),
    ("nn.Conv2d(1, 32, 3), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3), nn.BatchNorm2d(32)", [("E0301", 3)]),
    ("nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(16, 64, 3)", [("E0301", 3)]),
    ("nn.Linear(10, 20), nn.LayerNorm(20), nn.GELU(), nn.Dropout(0.1), nn.Linear(20, 5)", []),
    ("nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(100, 10)", []),      # (what Flatten gives depends on the input)
    ("nn.Linear(10, 20), nn.Unflatten(1, (4, 5)), nn.Linear(5, 3)", []),
])
def test_layers_of_a_sequential_that_cannot_follow_each_other(layers, want, tmp_path):
    """Whatever the input is: the shapes of a DataLoader's batches are often not known before running."""
    src = f"import torch\nfrom torch import nn\nnet = nn.Sequential({layers})\nprint(net)\n"
    assert errors(src, tmp_path) == want


def test_the_same_slice_of_inputs_and_labels(tmp_path):
    """x[i % 64:i % 64 + 32] and y[i % 64:i % 64 + 32]: as many rows, though the length is known only when it runs."""
    src = ("import torch\nimport torch.nn.functional as F\nfrom torch import nn\n\nx = torch.randn(64, 20)\n"
           "y = (x[:, 0] > 0).long()\nmodel = nn.Linear(20, 2)\nfor i in range(0, 256, 32):\n"
           "    xb, yb = x[i % 64:i % 64 + 32], y[i % 64:i % 64 + 32]\n    print(F.cross_entropy(model(xb), yb))\n")
    assert errors(src, tmp_path) == []


SCORES = '''import torch
import torch.nn.functional as F
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(20, 3)
        self.attn = nn.Linear(20, 1)

    def forward(self, x):
        w = F.softmax(self.attn(x), dim=0)     # weights over the rows of x, on purpose
        return self.fc(x * w)


model = Net()
x = torch.randn(64, 20)
LINE
'''


def warnings_of(src, tmp_path):
    f = tmp_path / "prog.py"
    f.write_text(src, encoding="utf-8")
    return [(d.code, d.line) for d in plain.check(src, str(f), imports_all=True)]


@pytest.mark.parametrize("line,want", [
    ("print(F.softmax(model(x), dim=0))", [("W0619", 19)]),
    ("p = model(x).softmax(0)\nprint(p)", [("W0619", 19)]),
    ("p = torch.softmax(model(x), 1)\nprint(p.argmax(0))", [("W0619", 20)]),
    ("print(F.log_softmax(model(x), dim=-2))", [("W0619", 19)]),
    ("print(F.softmax(model(x), dim=1), model(x).argmax(1), model(x).argmax(dim=-1))", []),
    ("print(F.softmax(model(x)[0], dim=0))", []),                  # one example: its classes
    ("print(F.softmax(model(x[0]), dim=0))", []),
])
def test_softmax_and_argmax_across_the_examples(line, want, tmp_path):
    assert warnings_of(SCORES.replace("LINE", line), tmp_path) == want


@pytest.mark.parametrize("line,want", [
    ("pred = torch.argmax(model(x))\nprint(pred)", [("W0619", 19)]),
    ("print((model(x).argmax() == torch.zeros(64)).float().mean())", [("W0619", 19)]),
    ("print(model(x).argmax(dim=1), torch.argmax(model(x), 1))", []),
    ("print(F.softmax(model(x)))", []),       # (PyTorch picks dim 1 for two dims, and warns)
])
def test_argmax_of_all_the_numbers(line, want, tmp_path):
    assert warnings_of(SCORES.replace("LINE", line), tmp_path) == want


@pytest.mark.parametrize("slices,want", [
    ("x[i:i + 32]", [("E0301", 8)]),                  # a whole batch of 32 rows into a layer that takes 10 features
    ("x[i * 32:(i + 1) * 32]", [("E0301", 8)]),
    ("x[i:i + n]", []),                               # (n known only when it runs)
    ("x[i:j]", []),
])
def test_a_batch_cut_out_where_it_starts_is_known_only_when_it_runs(slices, want, tmp_path):
    src = ("import torch\nfrom torch import nn\nx = torch.randn(256, 20)\nmodel = nn.Linear(10, 2)\n"
           "n = int(input())\nj = int(input())\nfor i in range(int(input())):\n"
           f"    print(model({slices}))\n")
    assert errors(src, tmp_path) == want
