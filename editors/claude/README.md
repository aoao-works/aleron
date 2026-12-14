# Aleron for Claude Code, Codex and Antigravity

The agent checks the Python and PyTorch code it writes before the code runs. It catches tensor shapes and dtypes, data
leaks, early stopping on training data, a model left in eval mode, and unsafe actions (network, secrets, processes).

In Claude Code:

```
/plugin marketplace add aoao-works/aleron
/plugin install aleron@aoao-works
```

or, from a terminal:

```sh
claude plugin marketplace add aoao-works/aleron
claude plugin install aleron@aoao-works
```

In Codex (then trust its hook in `/hooks`):

```sh
codex plugin marketplace add aoao-works/aleron
codex plugin add aleron@aoao-works
```

In Antigravity:

```sh
git clone https://github.com/aoao-works/aleron
agy plugin install ./aleron/editors/claude
```

It needs [uv](https://docs.astral.sh/uv/) (`uvx` on your PATH). It runs Aleron from PyPI and installs nothing in your
project.

## What it does

- **After every edit.** When the agent writes or edits a `.py` or `.ale` file, Aleron checks it (a `PostToolUse` hook)
  and the agent reads the findings before anything runs. When nothing is found, nothing is said, so no tokens are spent.
- **On demand.** The MCP tools `check` (files or folders) and `explain` (a code such as `W0605`), for code the agent did not
  edit, such as a whole project before a long training run.
- **When to use it.** A skill tells the agent what the findings mean, and that the `W06xx` findings come before anything
  else.

## The project's Python

Checks follow shapes through your project's libraries (torch and the rest), so Aleron runs them with your project's
Python:

- the plugin's option **`python`** (for example `/path/to/project/.venv/bin/python`; set it with
  `/plugin configure aleron@aoao-works`), or
- in Codex and Antigravity, `ALERON_PYTHON` set before the agent starts, or
- the virtual environment the agent was started in.

Without any of these, the agent is told once per session that it could not check fully. Aleron never runs a Python it finds in
the project folder on its own, because that folder may hold code nobody has reviewed yet.

More: [Aleron](https://github.com/aoao-works/aleron) · [benchmark](https://github.com/aoao-works/aleron/blob/main/bench/RESULTS.md)
