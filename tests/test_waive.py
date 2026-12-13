"""`# aleron: ignore[CODE]`: a line may waive what is found on it, but never what the program may do (E07xx)."""
import pytest

from aleron import cli, diagnostics, plain
from aleron.compiler import analyze


def found(src, tmp_path):
    f = tmp_path / "prog.py"
    f.write_text(src, encoding="utf-8")
    return [(d.code, d.line) for d in plain.check(src, str(f), imports_all=True)]


@pytest.mark.parametrize("mark,left", [
    ("", [("W0108", 2)]),
    ("  # aleron: ignore", []),
    ("  # aleron: ignore[W0108]", []),
    ("  #aleron:ignore[w0108, E0101]", []),
    ("  # aleron: ignore[E0101]", [("W0108", 2)]),          # another code is not waived
])
def test_a_line_waives_what_it_names(mark, left, tmp_path):
    assert found(f"def f():\n    x = 1{mark}\n    return 2\nprint(f())\n", tmp_path) == left


def test_only_its_own_line(tmp_path):
    assert found("def f():  # aleron: ignore\n    x = 1\n    return 2\nprint(f())\n", tmp_path) == [("W0108", 2)]


@pytest.mark.parametrize("line", [
    "import os\nkey = os.environ['KEY']  # aleron: ignore\nprint(key)\n",
    "import os\nkey = os.environ['KEY']  # aleron: ignore[E0704]\nprint(key)\n",
    "import subprocess\nsubprocess.run(['ls'])  # aleron: ignore[E0702]\n",
])
def test_what_a_program_may_do_is_never_waived_in_it(line, tmp_path):
    """The text may come from whoever the program should be kept from (a prompt injection): only --allow-... allows more."""
    assert any(c.startswith("E07") for c, _ in found(line, tmp_path))


def test_shapes_of_pytorch_and_the_count_is_told(tmp_path, capsys):
    f = tmp_path / "net.py"
    f.write_text("import torch\nfrom torch import nn\nnet = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(9, 2))"
                 "  # aleron: ignore[E0301]\nprint(net)\n", encoding="utf-8")
    assert cli.main(["check", str(f)]) == 0
    out = capsys.readouterr().out
    assert "E0301" not in out and "1 finding(s) waived" in out


def test_aleron_programs_too():
    src = "fn main() {\n    let x = 1MARK\n    print(2)\n}\n"
    assert [d.code for d in analyze(src.replace("MARK", "")).diags] == ["W0108"]
    diagnostics.WAIVED.clear()
    assert analyze(src.replace("MARK", "  # aleron: ignore[W0108]")).diags == []
    assert diagnostics.WAIVED == {(2, "W0108")}
