# Changelog

## 0.3.3 (2026-12-14)

- In Codex, `aleron hook` gives what it finds after an `apply_patch` as context ("The patch was applied. ..."), not as a
  block. Codex showed a block as a patch that failed: the agent read the file, saw the change, and went on without a
  word about the findings. Tried with Codex 0.177.4: asked only to change the number of epochs, the agent now says the
  check found an input-size mismatch.

## 0.3.2 (2026-12-14)

- **The plugin in Codex and Antigravity.** The same folder (`editors/claude`) is a plugin of Codex, which reads the
  Claude Code files (`codex plugin marketplace add aoao-works/aleron`, then `codex plugin add aleron@aoao-works`), and of
  Antigravity (`.antigravity-plugin/plugin.json`, `mcp_config.json`, `hooks.json`; `agy plugin install https://github.com/aoao-works/aleron/tree/main/editors/claude`).
- `aleron hook` checks the files of a Codex `apply_patch` (the patch names them) and of an Antigravity `write_file` or
  `edit_file` (what Aleron finds goes after what the tool gave back).
- The install line of 0.3.1 was wrong: `/plugin marketplace add aoao-works/aleron`, then `/plugin install aleron@aoao-works`.

## 0.3.1 (2026-12-13)

- **Claude Code plugin** (`editors/claude`; `/plugin install aleron --marketplace aoao-works/aleron`). After Claude writes
  or edits a `.py` or `.ale` file, Aleron checks it and Claude reads the findings before anything runs. When nothing is
  found, nothing is said. It also brings the MCP tools `check` and `explain`, and a skill on what the findings mean. It
  runs Aleron with `uvx` and installs nothing in the project. The option `python` names the project's Python.
- `aleron hook`, after an Edit or a Write of a `.py` or `.ale` file, gives the agent the check of that file. When the
  project's Python is not known, it says so once a session.

## 0.3.0 (2026-12-13)

Aleron was tried on the code a newcomer runs first: pytorch/examples, the PyTorch tutorials, nanoGPT and makemore
(63 files). What it reports there is now either a real mistake or a refusal by design.

**Real-world code**

- `aleron from-python` no longer stops with X0001 on code it cannot translate (18 of 21 canonical files did): it gives
  every check of `aleron check` and a note of the line.
- Shapes are followed through the program's own `nn.Module` classes: sizes given to `__init__`, and arithmetic on known
  numbers (`nn.Linear(H + 1, 3)`). A wrong size behind an LSTM, or 4 scores against 5 labels, was silent.
- The layers of an `nn.Sequential` are checked against each other when it is built, whatever the input is.
- `Linear`, `Conv`, `BatchNorm`, `LSTM`/`GRU`/`RNN` and each item of a `Sequential` say what they take and which layer
  would take the tensor.
- False alarms removed: `self.training`; `getattr(nn, kind)(...)`; `q, k, v = x.chunk(3, -1)` on an unknown shape;
  `layer.parametrizations`; the same slice of inputs and labels (`x[i % 64:i % 64 + 32]`); `long == float` and other
  dtype mixes that PyTorch allows.
- A library that is not installed says so, with its pip name.
- `os.path.join(HERE, name)`, with the file name given to a loader function, is translated (it stopped the translation).
- When a program cannot be translated, `aleron check` no longer says a bare `ok`: a note says which line stopped it and
  that the data-flow checks (W06xx) did not run (`--json`: `untranslated`; `--github`: a notice).

**New checks**

- W0619: `softmax`, `log_softmax` or `argmax` over dim 0 (or `argmax` without a dim) of a model's scores `[N, C]`.
- W0620: `F.dropout` in a module without `training=self.training`.
- W0621: gradients clipped after `optimizer.step()`.
- W0608 in `aleron check` too: `.eval()` after the step in the loop over batches, with no `.train()` in it.
- A batch cut out at a place known only when it runs (`x[i:i + 32]`, `x[i * 32:(i + 1) * 32]`) is checked as
  a whole batch: a layer of the wrong size behind it was silent.
- `bench/silent`: 17 well-known mistakes of PyTorch training code, each one line; `aleron check` finds all 17 before
  running, pyflakes none.

**Tools**

- `# aleron: ignore[CODE]` waives a finding on its line; safety findings (E07xx) cannot be waived inside the program,
  and the number of waived findings is printed.
- `aleron check` takes several files and folders; `--github` prints annotations for GitHub Actions.
- A pre-commit hook (`.pre-commit-hooks.yaml`) and a GitHub Action (`action.yml`).
- VS Code extension 0.2.0: findings on the lines as you save, for `.py` and `.ale` files.
- `aleron mcp`: an MCP server (stdio, no new dependency) with the tools `check` and `explain`, for AI agents.
  `bench/mcp`: with the server attached and not named in the prompt, 46 of 46 Haiku agents called `check`. Early
  stopping on training accuracy went from 4 of 10 solutions to 0 of 10, for 24% more tokens.
  In the MCP Registry as `io.github.aoao-works/aleron` (`uvx aleron mcp`); `ALERON_PYTHON` names the project's
  Python, so that checks see its libraries.

**Safety** (from the fence work of December 2026)

- Five more ways out of the fence closed (end of a run, garbage collection, SQLite, `sys.monitoring`, replaced standard
  library helpers); tracing and monitoring hooks are refused. 75 attacks in `bench/security`, none of which works.
- Checks for web apps and training loops.

## 0.2.0

Check and run any Python program behind a fence (`aleron run x.py`, `aleron -c`, `aleron hook` for Claude Code);
the npm launcher; the VS Code extension.

## 0.1.0

First release, as `aileron-lang` (withdrawn; renamed to Aleron).
