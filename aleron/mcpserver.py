"""`aleron mcp`: Aleron's check as an MCP server (Model Context Protocol, over stdin and stdout), for AI agents that
take tools from such servers (Claude Code, Cursor, Codex, ...). No library: the protocol is JSON-RPC, one message
a line.

Two tools: `check` (files or folders, as `aleron check`) and `explain` (a code such as W0605). Each check runs in a
process of its own, with the Python the project runs with, so that its libraries (torch, ...) are there: ALERON_PYTHON,
else the virtual environment the client was started in, else this Python. Started by `uvx aleron mcp`, this Python
is one of uv's own, without the project's libraries. A Python in the working folder is never picked by itself: the
folder holds code nobody has reviewed yet. Nothing is run of the program that is checked."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from . import __version__

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = (
    "Aleron reads Python and PyTorch code without running it and reports mistakes that a run would show late or never: "
    "tensor shapes and dtypes, training-loop errors (no zero_grad, eval()/train(), softmax before cross_entropy), "
    "test or validation data used for training or selection, and unsafe actions (network, secrets, processes). "
    "Call `check` on a Python file after you write or change it and before it runs; fix what it reports. "
    "Its output is `ok` or one line per finding, each with a fix.")

TOOLS = [
    {"name": "check",
     "title": "Check Python / PyTorch code before it runs",
     "description": (
         "Check .py (or .ale) files or folders without running them: shapes, dtypes, method errors of machine learning "
         "(data leaks, early stopping on training data, a model left in eval mode), and what the program may do (network, "
         "secrets, processes). Returns `ok`, or one line per finding: FILE:LINE CODE message; fix: what to change. "
         "Use it after writing or editing Python and before running it."),
     "inputSchema": {"type": "object",
                     "properties": {"paths": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                                              "description": "files or folders, absolute or relative to the working folder"}},
                     "required": ["paths"]},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "explain",
     "title": "Explain an Aleron finding",
     "description": "What a finding's code (such as W0605 or E0307) means.",
     "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
]

TIMEOUT = 600
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # the folder that holds this aleron package
# another Python runs this Aleron: from HOME, but HOME's other packages (numpy, built for this Python) come last
BOOT = ("import sys; h = sys.argv.pop(1); sys.path.insert(0, h); import aleron; sys.path.remove(h); sys.path.append(h); "
        "from aleron.__main__ import main; sys.argv[0] = 'aleron'; sys.exit(main())")
_python: list = []          # [command, None or why the project's Python was not taken], found once


def python_of(env_dir: str) -> str:
    return os.path.join(env_dir, "Scripts", "python.exe") if os.name == "nt" else os.path.join(env_dir, "bin", "python")


def python() -> tuple[list, str | None]:
    """The command that runs `aleron ...` with the project's Python; and why it is this Python, if one was asked for."""
    if _python:
        return _python[0], _python[1]
    asked, why = os.environ.get("ALERON_PYTHON", "").strip(), "ALERON_PYTHON"
    if asked.startswith("${"):          # an option the person left unset, as a plugin passes it
        asked = ""
    venv = os.environ.get("VIRTUAL_ENV")
    if not asked and venv and os.path.realpath(venv) != os.path.realpath(sys.prefix):
        asked, why = python_of(venv), "VIRTUAL_ENV"
    cmd, note = [sys.executable, "-m", "aleron"], None
    if asked and os.path.realpath(asked) != os.path.realpath(sys.executable):
        try:
            ok = subprocess.run([asked, "-P", "-c", BOOT, HOME, "-V"], capture_output=True, text=True, timeout=120,
                                stdin=subprocess.DEVNULL).stdout.startswith("Aleron ")
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        if ok:
            cmd = [asked, "-P", "-c", BOOT, HOME]
        else:
            note = f"{why} names {asked}, which cannot run Aleron (Python 3.11 or newer, with numpy): checked with {sys.executable}"
    _python[:] = [cmd, note]
    return cmd, note


def check(paths: list) -> tuple[str, bool]:
    if not paths or not all(isinstance(p, str) and p for p in paths):
        return "paths: a list of files or folders", True
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        return f"not found: {', '.join(missing)} (working folder: {os.getcwd()})", True
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    cmd, note = python()
    try:
        r = subprocess.run([*cmd, "check", *paths], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT, env=env, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return f"the check took longer than {TIMEOUT} s", True
    out = (r.stdout.strip() + ("\n" + r.stderr.strip() if r.stderr.strip() else "")).strip()
    if "not installed for this Python" in out and cmd[0] == sys.executable:
        note = note or (f"Aleron checked with {sys.executable}, which lacks the program's libraries: set ALERON_PYTHON to the "
                        "Python the project runs with (in the Claude Code plugin: its option `python`)")
    if note:
        out = f"note: {note}\n{out}"
    return out or f"the check ended with code {r.returncode} and said nothing", False


def explain(code) -> tuple[str, bool]:
    from .diagnostics import CODES
    code = str(code or "").strip().upper()
    if code not in CODES:
        return f"unknown code {code!r}", True
    return f"{code}: {CODES[code]}", False


def answer(msg: dict):
    """The reply to one message, or None for a notification."""
    method, params, mid = msg.get("method"), msg.get("params") or {}, msg.get("id")
    if mid is None:
        return None
    if method == "initialize":
        asked = params.get("protocolVersion")
        return {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "aleron", "title": "Aleron", "version": __version__},
                "instructions": INSTRUCTIONS}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if name == "check":
            text, bad = check(args.get("paths") or ([args["path"]] if args.get("path") else []))
        elif name == "explain":
            text, bad = explain(args.get("code"))
        else:
            return {"error": {"code": -32602, "message": f"unknown tool {name!r}"}}
        return {"content": [{"type": "text", "text": text}], "isError": bad}
    if method in ("resources/list", "prompts/list"):
        return {method.split("/")[0]: []}
    return {"error": {"code": -32601, "message": f"method not found: {method}"}}


def serve(inp=None, out=None) -> int:
    inp = inp or sys.stdin.buffer
    out = out or sys.stdout.buffer
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "not JSON"}}
        else:
            if not isinstance(msg, dict):
                continue
            try:
                got = answer(msg)
            except Exception as ex:          # a fault of the server is told to the client, not a crash of the server
                got = {"error": {"code": -32603, "message": f"{type(ex).__name__}: {ex}"}}
            if got is None:
                continue
            reply = {"jsonrpc": "2.0", "id": msg.get("id")}
            reply.update(got if "error" in got and len(got) == 1 else {"result": got})
        out.write(json.dumps(reply, ensure_ascii=False).encode("utf-8") + b"\n")
        out.flush()
    return 0
