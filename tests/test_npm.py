"""The npm launcher (npm/bin/aleron.js) runs this version of Aleron, and nothing from the folder it is run in."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import aleron

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def launch(*args, cwd, **env):
    return subprocess.run([NODE, str(ROOT / "npm/bin/aleron.js"), *args], cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", env={**os.environ, **env})


def test_same_version():
    assert json.loads((ROOT / "npm/package.json").read_text(encoding="utf-8"))["version"] == aleron.__version__


@needs_node
@pytest.mark.parametrize("file, code, output", [("mlp.ale", 0, "ok"), ("errors/shape.ale", 1, "E0301")])
def test_check(tmp_path, file, code, output):
    r = launch("check", str(ROOT / "examples" / file), cwd=tmp_path,
               ALERON_PYTHON=sys.executable, PYTHONPATH=str(ROOT))
    assert (r.returncode, r.stderr) == (code, "")
    assert output in r.stdout


@needs_node
def test_does_not_run_the_folder(tmp_path):
    for name in ("json.py", "argparse.py", "aleron.py"):
        (tmp_path / name).write_text("raise SystemExit('planted file was run')", encoding="utf-8")
    r = launch("check", str(ROOT / "examples/mlp.ale"), cwd=tmp_path,
               ALERON_PYTHON=sys.executable, PYTHONPATH=str(ROOT))
    assert (r.returncode, r.stdout.strip(), r.stderr) == (0, "ok", "")


@needs_node
def test_without_python_or_uv(tmp_path):
    r = launch("check", "x.ale", cwd=tmp_path, PATH=str(tmp_path), ALERON_PYTHON="")
    assert r.returncode == 127
    assert "pip install aleron==" in r.stderr
