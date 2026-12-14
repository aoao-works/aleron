---
title: Aleron
emoji: 🔍
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Check PyTorch code before it runs; also an MCP server
tags:
  - mcp-server
  - pytorch
  - static-analysis
  - linter
  - code-review
---

# Aleron: check PyTorch code before it runs

Paste a Python file and [Aleron](https://github.com/aoao-works/aleron) reads it without running it. It reports what a
run would show late or never: a tensor shape that does not fit a layer, a missing `optimizer.zero_grad()`, `softmax`
before `cross_entropy`, test data used for training, and unsafe actions. Each finding comes with a fix.

This Space is also an MCP server with two tools, `check` (the text of a Python file) and `explain` (a finding's code).
Add it to Claude, ChatGPT or another MCP client as a remote server:

```
https://aoao-works-aleron.hf.space/gradio_api/mcp/
```

The code is written to a temporary folder, checked and deleted: it is never run, kept or logged. This server has torch,
torchvision, numpy, pandas and scikit-learn. For code on your own machine, with your project's libraries, install
Aleron there (`pip install aleron`, or the plugin for Claude Code, Codex and Antigravity).

The files of this Space are kept in [`space/`](https://github.com/aoao-works/aleron/tree/main/space) of the Aleron
repository.
