"""The VS Code extension: findings of `aleron check --json` become diagnostics on the lines of the file."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "editors" / "vscode"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def node(code: str) -> str:
    return subprocess.run([NODE, "-e", code], cwd=HERE, capture_output=True, text=True, check=True).stdout


@needs_node
def test_parse_keeps_the_file_and_the_fix():
    out = {"ok": False, "diagnostics": [
        {"code": "E0301", "severity": "error", "file": "a/net.py", "line": 3, "col": 7, "msg": "wrong size", "fix": "nn.Linear(16, 3)"},
        {"code": "W0108", "severity": "warning", "file": "other.ale", "line": 9, "col": 1, "msg": "unused"}]}
    said = json.dumps("note\n" + json.dumps(out))                 # (a backslash in an f-string is 3.12+)
    got = json.loads(node(f"console.log(JSON.stringify(require('./findings').parse({said}, 'b/net.py')))"))
    assert got == {"ok": False, "findings": [{"line": 2, "col": 6, "severity": "error", "code": "E0301",
                                              "message": "wrong size\nfix: nn.Linear(16, 3)"}]}
    assert node("console.log(require('./findings').parse('No module named aleron', 'x.py'))").strip() == "null"


@needs_node
def test_the_extension_shows_what_aleron_finds(tmp_path):
    f = tmp_path / "net.py"
    f.write_text("import torch\nfrom torch import nn\nnet = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(9, 2))\nprint(net)\n",
                 encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run([NODE, str(HERE / "test_extension.js"), sys.executable, str(f)], capture_output=True, text=True,
                         timeout=300, env=env).stdout
    [got] = json.loads(out.strip().splitlines()[-1])
    assert (got["line"], got["severity"], got["code"]) == (3, 0, "E0301") and "fix: nn.Linear(8, 2)" in got["message"]


def test_the_package_has_the_code_and_asks_for_trust():
    pkg = json.loads((HERE / "package.json").read_text(encoding="utf-8"))
    assert pkg["main"] == "./extension.js" and pkg["capabilities"]["untrustedWorkspaces"]["supported"] is False
    build = (HERE / "build_vsix.py").read_text(encoding="utf-8")
    assert '"extension.js"' in build and '"findings.js"' in build
