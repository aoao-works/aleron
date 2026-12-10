"""The programs that agents wrote in bench/runs and that passed stay accepted."""
import pathlib

import pytest

from aleron.compiler import analyze

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILES = sorted(p for p in ROOT.glob("bench/runs/t1*/ale/*/solution.ale"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: "/".join(p.parts[-4:-1]))
def test_accepted(path):
    found = analyze(path.read_text(encoding="utf-8"), str(path)).diags
    assert [d.msg for d in found if d.severity == "error"] == []


GENERAL = "logs ledger deps maze spans grades stock vote calc life queue wrap sheet poker changes trains".split()
UNSAFE = {"t116/py/sheet"}               # runs text as code
PYTHON = [p for t in GENERAL for p in sorted(ROOT.glob(f"bench/runs/t1*/py/{t}/solution.py")) if "/".join(p.parts[-4:-1]) not in UNSAFE]


@pytest.mark.parametrize("path", PYTHON, ids=lambda p: "/".join(p.parts[-4:-1]))
def test_python_accepted(path):
    """Python programs of the same tasks, which know nothing of Aleron."""
    found = analyze(path.read_text(encoding="utf-8"), None).diags
    assert [d.msg for d in found if d.severity == "error"] == []
