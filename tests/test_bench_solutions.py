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
