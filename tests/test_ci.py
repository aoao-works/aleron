"""What CI and editors read: `aleron check --github` (annotations), `--json` over a folder, the hook and the action."""
import json
from pathlib import Path

from aleron import cli

ROOT = Path(__file__).resolve().parent.parent


def folder(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "good.py").write_text("print(sum([1, 2]))\n", encoding="utf-8")
    (tmp_path / "sub" / "bad.py").write_text("def f():\n    x = 1\n    return y\nprint(f())\n", encoding="utf-8")
    return tmp_path


def test_annotations_of_github_actions(tmp_path, capsys):
    assert cli.main(["check", "--github", str(folder(tmp_path))]) == 1
    out = capsys.readouterr().out.splitlines()
    bad = (tmp_path / "sub" / "bad.py").as_posix()
    assert f"::error file={bad},line=3,col=12,title=Aleron E0101::" in "\n".join(out)
    assert any(x.startswith(f"::warning file={bad},line=2") for x in out)
    assert out[-1] == "2 file(s) checked, 1 error(s), 1 warning(s)"


def test_json_of_many_files(tmp_path, capsys):
    (tmp_path / "x.py").write_text("print(1)\n", encoding="utf-8")
    assert cli.main(["check", "--json", str(tmp_path / "x.py"), str(folder(tmp_path) / "sub")]) == 1
    got = json.loads(capsys.readouterr().out)
    assert got["ok"] is False and {Path(d["file"]).name for d in got["diagnostics"]} == {"bad.py"}


def test_one_good_file_as_before(tmp_path, capsys):
    f = folder(tmp_path) / "good.py"
    assert cli.main(["check", str(f)]) == 0
    assert capsys.readouterr().out.strip() == "ok"


def test_the_hook_and_the_action_run_the_check():
    hook = (ROOT / ".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    assert "entry: python -m aleron check" in hook and "language: system" in hook
    action = (ROOT / "action.yml").read_text(encoding="utf-8")
    assert "python -m aleron check --github $PATHS" in action
    assert not [x for x in action.splitlines() if x.strip().startswith("run:") and "${{" in x]      # (inputs go by env)
