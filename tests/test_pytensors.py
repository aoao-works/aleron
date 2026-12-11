"""PyTorch programs followed as Python (aleron/pytensors.py): what PyTorch would refuse is found before the run."""
import pytest

pytest.importorskip("torch")
from aleron import plain  # noqa: E402

HEAD = """x = torch.randn(64, 20)
y = torch.randint(0, 3, (64,))
model = nn.Sequential(nn.Linear(20, 16), nn.ReLU(), nn.Linear(16, 3))
opt = adam(model, lr=0.01)
"""
NET = """class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 8)
        self.fc = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))
net = Net(10)
"""


def found(src):
    return [(d.line, d.code) for d in plain.check(src, None) if d.severity == "error"]


@pytest.mark.parametrize("line, code", [
    ("m = nn.eLU()", "E0101"),
    ("a = F.mse_lloss(x, x)", "E0101"),
    ("torch.maanual_seed(0)", "E0101"),
    ("a = torch.optim.Adamm(model.parameters())", "E0101"),
    ("a = x.reshpe(-1)", "E0101"),
    ("a = model.pparameters()", "E0101"),
    ("loss = step(F.cross_entropy(model(x), y), opt)", "E0201"),
    ("loss = step(opt)", "E0202"),
    ("loss = F.cross_entropy(y)", "E0202"),
    ("a = model()", "E0202"),
    ("a = nn.Linear(3)", "E0202"),
    ("a = nn.Linear(20, '16')", "E0202"),
    ("a = torch.randn('64', 20)", "E0202"),
    ("a = torch.optim.SGD(model.parameters(), lr='0.1')", "E0202"),
    ("a = torch.optim.SGD(model, lr=0.1)", "E0201"),
    ("a = x.mean(dim='0')", "E0202"),
    ("a = model(x[:, :19])", "E0301"),
    ("a = x @ x", "E0301"),
    ("a = x[:, 20]", "E0301"),
    ("a = nn(x)", "E0201"),
    ("a = opt(x)", "E0201"),
    ("save_model('m.pt', model)", "E0201"),
    ("t = read_csv('a.csv')[:, 3].epoch()", "E0101"),
    ("for a, b in batches(x, y, size='32'): print(a, b)", "E0201"),
    ("ls = [step(opt, F.cross_entropy(model(x), y))]\nprint(sum(ls) / ls)", "E0201"),
])
def test_found(line, code):
    assert [c for _, c in found(HEAD + line + "\n")] == [code]


@pytest.mark.parametrize("line, code", [
    ("a = net()", "E0202"),
    ("a = Net()", "E0202"),
    ("a = net.embed", "E0101"),
])
def test_found_in_class(line, code):
    assert [c for _, c in found(NET + line + "\n")] == [code]


def test_class():
    assert found(NET.replace("self.fc = nn.Linear(8, 2)", "pass") + "net(torch.zeros(3, 4).long())\n") == [(8, "E0101")]
    assert found(NET.replace("def forward", "def forwaard") + "net(torch.zeros(3, 4).long())\n") == [(10, "E0202")]


@pytest.mark.parametrize("src", [
    HEAD + "for a, b in batches(x, y, size=32):\n    loss = step(opt, F.cross_entropy(model(a), b))\nprint(f'{loss:.3f}')\nprint(accuracy(model(x), y))\n",
    HEAD + "acc = (model(x).argmax(1) == y).float().mean().item()\nprint(f'{acc:.2f}')\n",
    HEAD + "m, s = x.mean(0), x.std(0)\ns = torch.where(s == 0, torch.ones_like(s), s)\nz = (x - m) / s\nprint(z.max(dim=1).values)\n",
    NET + "opt = torch.optim.Adam(net.parameters(), lr=0.1)\nloss = net(torch.zeros(3, 4).long()).sum()\nopt.zero_grad()\nloss.backward()\nopt.step()\n",
    "d = read_csv('a.csv')\nx, y = d[:, :-1], d[:, -1].long()\nmodel = nn.Linear(x.shape[1], 3)\nprint(model(x).shape)\n",
    "from torch.utils.data import DataLoader, TensorDataset\nx = torch.randn(8, 2)\nfor (b,) in DataLoader(TensorDataset(x), batch_size=4, shuffle=True):\n    print(b)\n",
    "class B(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.register_buffer('p', torch.zeros(3))\n"
    "    def forward(self, x):\n        return x + self.p\nprint(B()(torch.ones(3)))\n",
    "x = torch.randn(4, 4)\nfor _ in range(3):\n    x = torch.cat([x, x])\nprint(x[x > 0].sum(), x.nonzero())\n",
    "h = nn.LSTM(4, 8, batch_first=True)\nout, (a, b) = h(torch.randn(2, 5, 4))\nprint(out.shape)\n",
])
def test_not_found(src):
    assert found(src) == []
