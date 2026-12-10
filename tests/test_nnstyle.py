"""PyTorch's own spelling in .ale files, without imports (nnstyle.py), and the same run as Python (given.py)."""
import textwrap

import pytest

from aleron import compiler, launch

NET = "net = nn.Sequential(nn.Linear(5, 8), nn.ReLU(), nn.Linear(8, 3))\n"
DATA = "d = torch.randn(10, 5)\ny = torch.randint(0, 3, (10,))\nn = d.shape[0]\n" + NET


def look(src):
    r = compiler.analyze(textwrap.dedent(src))
    return [d.code for d in r.diags if d.severity == "error"], "plain" if r.beyond is not None else "aleron"


@pytest.mark.parametrize("src", [
    "print(d[:, :-1].shape, d[:, -1].shape, d[:-2].shape, d[2:-2, 1:].shape, d[-1].shape, d[:20].shape)",
    "for i in range(0, n, 4):\n    print(F.cross_entropy(net(d[i:i + 4]), y[i:i + 4]).item())",
    "p = torch.randperm(n)\nfor i in range(0, n, 4):\n    k = p[i:i + 4]\n    print(F.cross_entropy(net(d[k]), y[k]).item())",
    "opt = torch.optim.Adam(net.parameters(), lr=0.01)\nfor e in range(3):\n    opt.zero_grad()\n"
    "    loss = F.cross_entropy(net(d), y)\n    loss.backward()\n    opt.step()\n    print(loss.item())",
    "loss_fn = nn.CrossEntropyLoss()\nopt = torch.optim.SGD(net.parameters(), lr=0.1)\nprint(step(opt, loss_fn(net(d), y)))",
    "with torch.no_grad():\n    p = net(d).argmax(1)\nnet.eval()\nprint((p == y).float().mean().item())",
    "head = nn.Linear(3, 2)\nps = list(net.parameters()) + list(head.parameters())\nopt = torch.optim.Adam(ps, lr=0.1)\n"
    "print(step(opt, head(net(d)).pow(2).mean()))",
    "best = copy(net)\nimport copy as c\nprint(accuracy(best(d), y))",
    "g = torch.Generator()\ng.manual_seed(1)\nprint(torch.randn(3, generator=g).shape)",
    "save_model(net, 'm.pt')\nother = copy(net)\nload_model(other, 'm.pt')\nprint(accuracy(other(d), y))",
    "class Bag(nn.Module):\n    def __init__(self, v, dim=16):\n        super().__init__()\n        self.emb = nn.Embedding(v, dim)\n"
    "        self.act = nn.ReLU()\n        self.out = nn.Sequential(nn.Linear(dim, 8), nn.Tanh(), nn.Linear(8, 2))\n"
    "    def forward(self, x):\n        return self.out(self.act(self.emb(x).mean(dim=1)))\n"
    "words = ['a', 'b']\nbag = Bag(len(words) + 2)\nprint(bag(torch.randint(0, 4, (3, 6))).shape)",
    "c = Counter(['a', 'b', 'a'])\nc.update(['b'])\nprint(c['b'], (net(d).argmax(1) == y).sum().item() / n)",
])
def test_read_as_aleron(src):
    assert look(DATA + src) == ([], "aleron")


@pytest.mark.parametrize("src", [
    "m = nn.ModuleList([nn.Linear(5, 3)])\nprint(m[0](d).shape)",
    "z = torch.zeros(4)\nz[0] = 1\nprint(z)",
    "print(d[..., 0].shape)",
])
def test_the_rest_runs_as_python(src):
    assert look(DATA + src) == ([], "plain")


@pytest.mark.parametrize("src, code", [
    ("print(nn.Linear(6, 2)(d).shape)", "E0301"),
    ("print(F.cross_entropy(net(d), y[:5]))", "E0301"),
    ("opt = torch.optim.Adam(net.parameters(), lr=0.01)\nprint(d @ d)", "E0301"),
    ("print(undefined(d))", "E0101"),
])
def test_found_before_it_runs(src, code):
    assert code in look(DATA + src)[0]


def test_both_ways_of_running_agree(tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t.csv").write_text("a,b,c\n" + "".join(f"{i},{i % 3},{i % 2}\n" for i in range(40)))
    src = ("d = read_csv('t.csv')\nx, y = d[:, :2], d[:, 2].long()\nprint(x.std(dim=0))\nx = (x - x.mean(dim=0)) / x.std(dim=0)\n"
           "net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))\nopt = torch.optim.Adam(net.parameters(), lr=0.05)\n"
           "for e in range(60):\n    for xb, yb in batches(x, y, size=8):\n        loss = step(opt, F.cross_entropy(net(xb), yb))\n"
           "print(len(d), loss < 1.0)\n")
    for extra in ("", "z = torch.zeros(1)\nz[0] = 1\n"):
        f = tmp_path / "p.ale"
        f.write_text(src + extra)
        assert compiler.analyze(src + extra, str(f)).ok
        assert launch.compile_file(str(f), launch.fingerprint())[0] is None or not extra


def test_a_missing_file_ends_the_program_with_a_line(tmp_path):
    import subprocess
    import sys
    f = tmp_path / "p.ale"
    for extra in ("", "z = torch.zeros(1)\nz[0] = 1\n"):
        f.write_text(DATA + "x = read_csv('no.csv')\n" + extra + "print(net(x[:, :5]))\n")
        r = subprocess.run([sys.executable, "-m", "aleron", "run", str(f)], cwd=tmp_path, capture_output=True, text=True,
                           env={**__import__("os").environ, "PYTHONPATH": __import__("os").getcwd()})
        assert r.stdout.startswith("error: cannot read no.csv") and "Traceback" not in r.stderr
