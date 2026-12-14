"""`aleron mcp`: the MCP server an agent starts, spoken to as a client does (JSON-RPC, one message a line)."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GOOD = """import torch
import torch.nn as nn

model = nn.Linear(4, 2)
x = torch.randn(8, 4)
print(model(x).sum().item())
"""
BAD = GOOD.replace("torch.randn(8, 4)", "torch.randn(8, 5)")


def talk(messages, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    text = "".join(json.dumps(m) + "\n" for m in messages)
    r = subprocess.run([sys.executable, "-m", "aleron", "mcp"], input=text, capture_output=True, text=True,
                       encoding="utf-8", cwd=cwd, env=env, timeout=600)
    return {m["id"]: m for m in map(json.loads, r.stdout.splitlines())}


def test_handshake_tools_and_check(tmp_path):
    (tmp_path / "good.py").write_text(GOOD, encoding="utf-8")
    (tmp_path / "bad.py").write_text(BAD, encoding="utf-8")
    got = talk([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "check", "arguments": {"paths": ["good.py"]}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "check", "arguments": {"paths": ["bad.py"]}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "check", "arguments": {"paths": ["nope.py"]}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "explain", "arguments": {"code": "w0605"}}},
        {"jsonrpc": "2.0", "id": 7, "method": "no/such"},
        {"jsonrpc": "2.0", "id": 8, "method": "ping"},
    ], tmp_path)
    init = got[1]["result"]
    assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"] and init["instructions"]
    assert [t["name"] for t in got[2]["result"]["tools"]] == ["check", "explain"]
    assert got[3]["result"] == {"content": [{"type": "text", "text": "ok"}], "isError": False}
    bad = got[4]["result"]["content"][0]["text"]
    assert bad.startswith("bad.py:6 ") and "fix" in bad, bad
    assert got[5]["result"]["isError"] and "not found" in got[5]["result"]["content"][0]["text"]
    assert got[6]["result"]["content"][0]["text"].startswith("W0605: ")
    assert got[7]["error"]["code"] == -32601
    assert got[8]["result"] == {}
    assert len(got) == 8                     # the notification has no reply


def test_a_python_that_cannot_run_aleron_is_told(tmp_path):
    """ALERON_PYTHON names the project's Python; one that cannot run Aleron is said so, and this Python checks instead."""
    (tmp_path / "good.py").write_text(GOOD, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "ALERON_PYTHON": str(tmp_path / "no-python")}
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "check", "arguments": {"paths": ["good.py"]}}}]
    r = subprocess.run([sys.executable, "-m", "aleron", "mcp"], input=json.dumps(msgs[0]) + "\n", capture_output=True, text=True,
                       encoding="utf-8", cwd=tmp_path, env=env, timeout=600)
    text = json.loads(r.stdout)["result"]["content"][0]["text"]
    assert text.startswith("note: ALERON_PYTHON names ") and "cannot run Aleron" in text and text.endswith("\nok"), text


def test_server_json_names_this_version():
    """server.json (the MCP Registry's entry) and the PyPI README's mcp-name go out with each release."""
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    from aleron import __version__
    assert server["version"] == __version__ and [p["version"] for p in server["packages"]] == [__version__]
    assert len(server["description"]) <= 100
    assert f"<!-- mcp-name: {server['name']} -->" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_claude_code_plugin_runs_this_version():
    """editors/claude pins Aleron on PyPI: its MCP server and its hook run the version this repository releases."""
    from aleron import __version__
    plugin = ROOT / "editors" / "claude"
    manifest = json.loads((plugin / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    hooks = json.loads((plugin / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    assert manifest["version"] == __version__
    assert manifest["mcpServers"]["aleron"]["args"] == [f"aleron@{__version__}", "mcp"]
    assert [h["command"] for h in hooks["hooks"]["PostToolUse"][0]["hooks"]] == [f"uvx aleron@{__version__} hook"]
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert [(p["name"], (ROOT / p["source"]).resolve()) for p in market["plugins"]] == [("aleron", plugin.resolve())]
    assert json.loads((ROOT / "npm" / "package.json").read_text(encoding="utf-8"))["version"] == __version__
    # the same folder, for Antigravity (Codex reads the Claude Code files)
    agy = json.loads((plugin / ".antigravity-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert agy["name"] == "aleron" and agy["version"] == __version__ and (plugin / agy["logo"]).is_file()
    servers = json.loads((plugin / "mcp_config.json").read_text(encoding="utf-8"))["mcpServers"]
    assert servers["aleron"]["args"] == [f"aleron@{__version__}", "mcp"]
    hooks = json.loads((plugin / "hooks.json").read_text(encoding="utf-8"))
    assert [h["command"] for h in hooks["aleron-check"]["PostToolUse"][0]["hooks"]] == [f"uvx aleron@{__version__} hook"]
    assert hooks["aleron-check"]["PostToolUse"][0]["matcher"] == "write_file|edit_file"
    # the Hugging Face Space, and what llms.txt tells an AI to install
    assert f"aleron=={__version__}" in (ROOT / "space" / "requirements.txt").read_text(encoding="utf-8").split()
    assert f"aoao-works/aleron@v{__version__}" in (ROOT / "llms.txt").read_text(encoding="utf-8")
