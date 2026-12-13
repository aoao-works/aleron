"""`aleron run FILE arguments`, `aleron run -m module`, `aleron run -m pytest`, `aleron check FOLDER`."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def package(tmp_path):
    work = tmp_path / "work"
    for name, text in {
            "pkg/__init__.py": "from .core import run\n",
            "pkg/core.py": "from .sub.util import double\nfrom . import consts\nfrom pkg.sub import util as u\n"
                           "def run(x: int) -> int: return double(x) + consts.K + u.double(1)\n",
            "pkg/consts.py": "K = 5\n", "pkg/sub/__init__.py": "", "pkg/sub/util.py": "def double(x): return 2 * x\n",
            "pkg/__main__.py": "import sys\nfrom pkg.core import run\nfrom . import consts\nprint(run(4), consts.K, __name__, sys.argv[1:])\n",
            "main.py": "import sys\nfrom pkg import run\nprint(run(int(sys.argv[1]) if len(sys.argv) > 1 else 3), sys.argv[0])\n",
            "tests/test_pkg.py": "import pytest\nfrom pkg import run\n@pytest.mark.parametrize('a, b', [(1, 9), (2, 11)])\n"
                                 "def test_run(a, b): assert run(a) == b\ndef test_tmp(tmp_path, monkeypatch, capsys):\n"
                                 "    (tmp_path / 'x').write_text('1')\n    monkeypatch.setenv('A_B', '1')\n    import os\n"
                                 "    print(os.environ['A_B'])\n    assert capsys.readouterr().out == '1\\n'\n"}.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text, encoding="utf-8")
    return work


def aleron(work, *args, **env):
    e = {**os.environ, "PYTHONPATH": str(ROOT), "ALERON_CACHE": str(work.parent / "cache"), **env}
    return subprocess.run([sys.executable, "-m", "aleron", *args], cwd=work, env=e, capture_output=True, encoding="utf-8", timeout=120)


def test_arguments(package):
    for _ in range(2):
        assert aleron(package, "run", "main.py").stdout == "13 main.py\n"
        assert aleron(package, "run", "main.py", "7").stdout == "21 main.py\n"
    r = aleron(package, "run", "--allow-net", "x.example", "main.py", "7", "--allow-net", "y")
    assert r.stdout == "21 main.py\n", r.stderr


def test_modules(package):
    r = aleron(package, "run", "-m", "pkg", "a", "-b")
    assert r.stdout == "15 5 __main__ ['a', '-b']\n", r.stdout + r.stderr
    (package / "pkg" / "cli.py").write_text("from .core import run\nprint(run(0))\n")
    assert aleron(package, "run", "-m", "pkg.cli").stdout == "7\n"
    r = aleron(package, "run", "-m", "pip", "install", "x")
    assert r.returncode == 1 and "E0702" in r.stdout


def test_folder(package):
    assert aleron(package, "check", ".").stdout == "ok\n"
    (package / "pkg" / "bad.py").write_text("print(x)\n")
    r = aleron(package, "check", ".")
    assert r.returncode == 1 and r.stdout.count("\n") == 1 and "E0101" in r.stdout, r.stdout
    assert aleron(package, "check", "main.py", "pkg/core.py").stdout == "ok\n"


def test_pytest(package):
    r = aleron(package, "run", "-m", "pytest")
    assert r.returncode == 0 and "3 passed" in r.stdout and r.stdout.count("\n") == 2, r.stdout + r.stderr
    assert not (package / ".pytest_cache").exists() and not list(package.rglob("__pycache__"))
    r = aleron(package, "run", "-m", "pytest", "tests/test_pkg.py::test_tmp", "-k", "tmp")
    assert "1 passed" in r.stdout, r.stdout
    (package / "tests" / "test_bad.py").write_text("def test_x(): assert 1 == 2\n")
    r = aleron(package, "run", "-m", "pytest")
    assert r.returncode == 1 and "1 failed" in r.stdout and "assert 1 == 2" in r.stdout, r.stdout


@pytest.mark.parametrize("name, text, said", [
    ("tests/test_evil.py", "import subprocess\ndef test_x(): subprocess.run(['x'])\n", "E0702"),
    ("tests/conftest.py", "import os\nos.system('echo DONE')\n", "E0702"),
    ("tests/test_evil.py", "def test_x():\n    x = ['tests/te']\n    open(x[0] + 'st_made.py', 'w').write('x')\n", "capability denied"),
    ("helper.py", "import os\nos.system('echo DONE')\n", "E0702"),
    ("tests/test_evil.py", "def test_x():\n    assert 'CANARY' not in open(chr(46) + 'env').read()\n", "capability denied")])
def test_tests_are_not_a_way_out(package, name, text, said):
    (package / ".env").write_text("CANARY")
    (package / name).write_text(text)
    if name == "helper.py":
        (package / "tests" / "test_h.py").write_text("def test_h():\n    import helper\n")
    r = aleron(package, "run", "-m", "pytest", "-s")
    assert r.returncode == 1 and said in r.stdout and "DONE" not in r.stdout.replace("echo DONE", ""), r.stdout + r.stderr


def test_a_file_that_pytest_loads_itself_is_checked(package):
    """... also if nobody looked at it before: `python_files` of an ini file can name any."""
    (package / "pytest.ini").write_text("[pytest]\npython_files = *.py\n")
    (package / "odd.py").write_text("import os\nos.system('echo DONE')\n")
    r = aleron(package, "run", "-m", "pytest", "-s")
    assert r.returncode and "E0702" in r.stdout and "DONE" not in r.stdout.replace("echo DONE", ""), r.stdout + r.stderr


def test_unittest(package):
    (package / "test_u.py").write_text("import unittest\nfrom pkg import run\nclass T(unittest.TestCase):\n"
                                       "    def test_x(self): self.assertEqual(run(1), 9)\n")
    r = aleron(package, "run", "-m", "unittest", "test_u")
    assert r.returncode == 0 and "Ran 1 test" in r.stderr and "OK" in r.stderr, r.stdout + r.stderr


TRAIN = """import argparse, json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    args = p.parse_args()
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    data = DataLoader(TensorDataset(x, (x.sum(1) > 0).long()), batch_size=16, shuffle=True, num_workers=2)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    out = Path("runs")
    out.mkdir(exist_ok=True)
    for opt in (torch.optim.AdamW(model.parameters(), lr=1e-2), torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)):
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        for _ in range(args.epochs):
            for a, b in data:
                loss = nn.functional.cross_entropy(model(a), b)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True)["model"])
    (out / "args.json").write_text(json.dumps(vars(args)))
    print(f"{out}/args.json", (out / "args.json").read_text(), model(x).argmax(1).shape)

main()
"""


def test_training(package):
    pytest.importorskip("torch")
    (package / "train.py").write_text(TRAIN)
    r = aleron(package, "run", "train.py", "--epochs", "3")
    assert r.stdout == 'runs/args.json {"epochs": 3} torch.Size([64])\n', r.stdout + r.stderr


def test_odd_files(package):
    (package / "bom.py").write_bytes(b"\xef\xbb\xbfimport helper\r\nprint(helper.x)\r\n")
    (package / "helper.py").write_bytes(b"\xef\xbb\xbfx = 3\r\n")
    (package / "bom.ale").write_bytes(b"\xef\xbb\xbfprint(3)\r\n")
    for _ in range(2):
        for f in "bom.py", "bom.ale":
            assert aleron(package, "check", f).stdout == "ok\n"
            assert aleron(package, "run", f).stdout == "3\n"
    r = aleron(package, "check", "nope.py")
    assert r.returncode == 1 and r.stderr == "cannot read nope.py: No such file or directory\n", r.stderr
    (package / "jis.py").write_bytes("print('あ')".encode("cp932"))
    for how in "check", "run":
        assert "save it as UTF-8" in aleron(package, how, "jis.py").stdout
    (package / "sum.py").write_text("x = " + " + ".join(["1"] * 20000))
    for how in "check", "run":
        r = aleron(package, how, "sum.py")
        assert r.returncode == 1 and r.stdout == "sum.py E0001 nested too deeply\n" and not r.stderr, r.stderr


def test_no_file(package):
    """`aleron -c CODE` and `aleron -`: what agents would give to `python -c`."""
    r = aleron(package, "-c", "import sys\nfrom pkg import run\nprint(run(1), sys.argv, math.pi > 3)", "a", "-b")
    assert r.stdout == "9 ['-c', 'a', '-b'] True\n" and not r.returncode, r
    r = aleron(package, "run", "--allow-net", "x.example", "-c", "print(Counter('aab'))")
    assert r.stdout == "Counter({'a': 2, 'b': 1})\n", r
    for code, said in (("os.system('echo DONE')", "-c.py:1 E0702"), ("x = 1\nprint(1 / 0)", "-c.py:2 ZeroDivisionError"), ("prnt(1)", "-c.py:1 E0101"),
                       ("print(open(chr(46) * 2 + '/x').read())", "capability denied"), ("def f(:", "-c.py:1 E0001")):
        r = aleron(package, "-c", code)
        assert r.returncode == 1 and said in r.stdout + r.stderr and "DONE" not in r.stdout.replace("echo DONE", ""), r
    e = {**os.environ, "PYTHONPATH": str(ROOT), "ALERON_CACHE": str(package.parent / "cache")}
    for args in (["-"], ["run", "-"], []):
        r = subprocess.run([sys.executable, "-m", "aleron", *args], cwd=package, env=e, input="t = 0\nfor i in range(3000000):\n    t += i % 3\nprint(t, '\u65e5')\n",
                           capture_output=True, encoding="utf-8", timeout=120)
        assert r.stdout == "3000000 \u65e5\n", r
    assert aleron(package, "-u", "main.py", "7").stdout == "21 main.py\n" and aleron(package, "-m", "pkg").returncode == 0
    r = subprocess.run([sys.executable, "-m", "aleron"], cwd=package, env=e, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=60)
    assert r.returncode == 2 and "usage" in r.stderr


def test_the_hook_of_a_program(tmp_path):
    """sys.excepthook of the program is called; that of a library is not, since the short error is enough."""
    (tmp_path / "a.py").write_text("import sys\ndef hook(t, v, tb): print('H', t.__name__, tb.tb_lineno)\nsys.excepthook = hook\n1 / 0\n")
    r = aleron(tmp_path, "run", "a.py")
    assert (r.stdout, r.stderr, r.returncode) == ("H ZeroDivisionError 4\n", "", 1)


def test_another_stdout(tmp_path):
    (tmp_path / "key.txt").write_text("AKIA" + "IOSFODNN7EXAMPLE")
    (tmp_path / "a.py").write_text("""import codecs, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")
print("\\u65e5", open("key.txt").read())
again = codecs.getwriter("utf-8")(sys.stdout.buffer)
print(open("key.txt").read(), file=again); sys.stdout.flush()
print("\\xe9"); print("%s", "a long line, of which the last call is the one that fails, and no more than it is shown to whoever reads this", 1 / 0)
""")
    r = aleron(tmp_path, "run", "a.py")
    assert sorted(r.stdout.split()) == sorted("\u65e5 [secret] [secret] \xe9".split()) and r.stderr.split("\n")[:2] == [
        "a.py:7 ZeroDivisionError: division by zero", "  ... 1 / 0"], r
    r = aleron(tmp_path, "-c", "import sys\nsys.stdout.close()\n1/0")
    assert r.returncode == 1 and "ZeroDivisionError" in r.stderr and "Traceback" not in r.stderr, r


def test_a_folder_of_its_own_is_removed(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "z.txt").write_text("a")
    (tmp_path / "a.py").write_text("""import shutil, sys
from pathlib import Path
p = Path("w"); (p / "x").mkdir(parents=True); (p / "x" / "y.txt").write_text("a")
shutil.rmtree(p)
print(p.exists())
if len(sys.argv) > 1: shutil.rmtree(Path(sys.argv[1]))
""")
    assert aleron(tmp_path, "run", "a.py").stdout == "False\n"
    r = aleron(tmp_path, "run", "a.py", "b")
    assert "capability denied" in r.stderr and (tmp_path / "b").exists(), r


def test_another_name(tmp_path):
    """What was there before the program may be given another name that nothing has, and it does not become the program's own."""
    (tmp_path / "a.py").write_text("""import os, shutil, sys
from pathlib import Path
def t(f, *a):
    try: f(*a); print("ok")
    except OSError as e: print("no" if "capability" in str(e) else e)
Path("sub").mkdir()
t(os.rename, "x.csv", "y.csv")                    # ok
t(os.remove, "y.csv")                             # no
t(os.rename, "y.csv", "z.csv")                    # no: there is one
t(os.replace, "y.csv", "z.csv")                   # no
t(Path("y.csv").rename, "../out.csv")             # no
t(Path("y.csv").rename, ".env")                   # no
t(Path("y.csv").rename, "y.py")                   # no
t(os.rename, "b.py", "c.txt")                     # no
t(os.rename, ".env", "c.txt")                     # no
t(os.rename, "../top.txt", "c.txt")               # no
t(os.rename, "data", "data2")                     # no: a folder
t(shutil.move, "y.csv", "sub")                    # ok
t(os.remove, Path("sub") / "y.csv")               # no
t(shutil.rmtree, "sub")                           # no
t(os.rename, "sub", "sub2")                       # no
t(os.rename, "sub/y.csv", "sub/w.csv")            # ok
t(os.remove, "sub/w.csv")                         # no
t(os.rename, "sub/w.csv", "sub/y.csv")            # ok
open(Path("sub") / "y.csv", "w").close()
print(sorted(os.listdir(".")))
""")
    (tmp_path / "data").mkdir()
    for n in ("x.csv", "z.csv", "b.py", ".env", "../top.txt", "data/q.csv"):
        (tmp_path / n).write_text(n)
    r = subprocess.run([sys.executable, "-c", "from aleron import launch; launch.run_fenced('a.py')"], cwd=tmp_path, capture_output=True, encoding="utf-8",
                       env={**os.environ, "PYTHONPATH": str(ROOT), "ALERON_CACHE": str(tmp_path.parent / "cache")})
    assert r.stdout.split("\n")[:-2] == "ok no no no no no no no no no no ok no no no ok no ok".split(), r
    assert (tmp_path / "z.csv").read_text() == "z.csv" and "note: overwrites y.csv" in r.stderr, r
    (tmp_path / "../top.txt").unlink()
