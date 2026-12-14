"""Aleron on Hugging Face Spaces: paste Python or PyTorch code and see what Aleron finds before it runs.

The same two functions are MCP tools (Gradio's MCP server, at /gradio_api/mcp/), so Claude, ChatGPT and other agents
that take remote tools can call them. The code is written to a temporary folder, read there and deleted: it is never
run, stored or logged. What the check may import is the libraries installed here, never a file of the code."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import gradio as gr
from aleron import __version__
from aleron.diagnostics import CODES

LIMIT = 200_000         # characters of code
TIMEOUT = 60            # seconds a check may take
LIBRARIES = "torch, torchvision, numpy, pandas and scikit-learn"
FINDING = re.compile(r"^\S+:\d[\d,]* [EWX]\d{4} ")
LACKING = re.compile(r"^\S+:\d+ E0101 there is no module `([\w.]+)` \(not installed for this Python\).*$")
REPO = "https://github.com/aoao-works/aleron"

EXAMPLE = '''import torch
import torch.nn as nn
import torch.nn.functional as F

x_train = torch.randn(512, 20)
y_train = torch.randint(0, 3, (512,))
x_test = torch.randn(128, 20)
y_test = torch.randint(0, 3, (128,))

model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(32, 3))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    probs = F.softmax(model(x_train), dim=1)
    loss = F.cross_entropy(probs, y_train)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    acc = (model(x_test).argmax(1) == y_test).float().mean()
print(f"test accuracy: {acc:.3f}")
'''


def check(code: str) -> str:
    """Check Python or PyTorch code for mistakes without running it.

    Finds what a run would show late or never: tensor shape and dtype mismatches (a Linear or Conv layer that gets the
    wrong number of features), training-loop errors (no optimizer.zero_grad(), softmax before cross_entropy, a model
    left in eval() mode), test or validation data used for training or model selection, method errors, and unsafe
    actions (network, secrets, processes). Use it on a Python file you wrote or were given, before it runs.

    Args:
        code: The full text of one Python file.

    Returns:
        `ok`, or one line per finding: main.py:LINE CODE message; fix: what to change. A line starting with `note:`
        says what could not be checked.
    """
    code = code or ""
    if not code.strip():
        return "Paste the text of a Python file."
    if len(code) > LIMIT:
        return f"The code is longer than {LIMIT:,} characters: check it on your machine with `pip install aleron`."
    with tempfile.TemporaryDirectory(prefix="aleron-") as folder:
        with open(os.path.join(folder, "main.py"), "w", encoding="utf-8") as f:
            f.write(code)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "HOME": folder, "TMPDIR": folder}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        try:
            r = subprocess.run([sys.executable, "-m", "aleron", "check", "main.py"], cwd=folder, env=env,
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return f"The check took longer than {TIMEOUT} s: check it on your machine with `pip install aleron`."
        out = (r.stdout.strip() + "\n" + r.stderr.strip()).strip().replace(folder + os.sep, "").replace(folder, ".")
    lines, lacking = [], []
    for line in out.splitlines():
        m = LACKING.match(line)
        if m:
            lacking.append(m.group(1))
        elif line.strip() and line != "ok":
            lines.append(line)
    if lacking:
        lines.append(f"note: this server has only {LIBRARIES}, not {', '.join(dict.fromkeys(lacking))}: what the code does "
                     "with those was not checked. For a full check, run `pip install aleron` and `aleron check FILE` "
                     "in the project's environment.")
    if not any(FINDING.match(x) for x in lines):
        lines.insert(0, "ok")
    return "\n".join(lines)


def explain(code: str) -> str:
    """Explain a finding of Aleron's check by its code.

    Args:
        code: A code from a finding, such as E0301 or W0612.

    Returns:
        What the code means.
    """
    code = (code or "").strip().upper()
    return f"{code}: {CODES[code]}" if code in CODES else f"Unknown code {code!r}: codes look like E0301 or W0612."


INTRO = f"""
# Aleron: check PyTorch code before it runs

Paste a Python file. Aleron reads it **without running it** and reports what a run would show late or never: a
tensor shape that does not fit a layer, a missing `optimizer.zero_grad()`, `softmax` before `cross_entropy`, test
data used for training, and unsafe actions. Each finding comes with a fix.

The code is checked in a temporary folder and deleted at once; it is not run, kept or logged. This server has
{LIBRARIES}; for code that uses other libraries, run it where they are installed: `pip install aleron`, then
`aleron check train.py`. [GitHub]({REPO}) · [PyPI](https://pypi.org/project/aleron/) · Aleron {__version__}
"""

USE = """
### Use it from an AI assistant

This Space is also an MCP server with two tools, `check` and `explain`. Its address:

```
https://aoao-works-aleron.hf.space/gradio_api/mcp/
```

- **Claude (claude.ai, the desktop app):** add a custom connector in the settings, with this address.
- **ChatGPT:** in developer mode, add a connector (an app) with this address.
- **Other MCP clients:** add a remote (streamable HTTP) server with this address.
- **Hugging Face:** the MCP badge of this Space → Add to MCP tools.

For code on your own machine, with your project's libraries, the local version is better: the plugin for Claude Code,
Codex and Antigravity, or `uvx aleron mcp`. [How to install]({repo}#quick-start)
""".format(repo=REPO)

with gr.Blocks(title="Aleron: check PyTorch code before it runs", analytics_enabled=False) as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Check"):
        code = gr.Code(language="python", label="Python code", lines=22)
        go = gr.Button("Check", variant="primary")
        found = gr.Textbox(label="What Aleron found", lines=8, buttons=["copy"])
        go.click(check, inputs=code, outputs=found, api_name="check")
    with gr.Tab("Explain a code"):
        name = gr.Textbox(label="Code", placeholder="E0301")
        ask = gr.Button("Explain")
        meaning = gr.Textbox(label="Meaning", lines=4)
        ask.click(explain, inputs=name, outputs=meaning, api_name="explain")
    gr.Markdown(USE)
    demo.load(lambda: EXAMPLE, outputs=code, api_visibility="private")

demo.queue(default_concurrency_limit=4, max_size=64)

if __name__ == "__main__":
    demo.launch(mcp_server=True)
