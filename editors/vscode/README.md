# Aleron for Visual Studio Code

[Aleron](https://github.com/aoao-works/aleron) in the editor: mistakes in PyTorch and Python programs that running
them would not show (tensor shapes, data leaks, ML method, unsafe calls), on the line where they are, as you save.
Also syntax highlighting and editing support for Aleron (`.ale`), a small language for machine-learning code.

![An Aleron program with syntax highlighting](https://raw.githubusercontent.com/aoao-works/aleron/main/editors/vscode/images/highlighting.png)

## Features

**Findings as you save**, in Python and Aleron files: wrong tensor shapes, data leaks and ML method errors (early
stopping on training rows, softmax over the batch, dropout left on at evaluation), and what a program may not do
(secrets, processes, hosts that were not allowed). Each one has its code, the line and a fix.

For `.ale` files also: syntax highlighting (expressions inside strings too), a file icon, comment toggling, bracket
matching, auto-closing pairs and indentation.

## Set up

The extension runs Aleron with your project's Python, so that the libraries your program imports are there:

```sh
pip install "aleron[torch]"
```

It uses the interpreter chosen in the Python extension, or `python`. To use another, set **Aleron: Python**
(`aleron.python`). The command **Aleron: Check this file** checks the file now.

| Setting | Default | |
|---|---|---|
| `aleron.enable` | `true` | check files when they are opened and saved |
| `aleron.checkPython` | `true` | check `.py` files too |
| `aleron.python` | | the Python that has Aleron installed |
| `aleron.timeoutSeconds` | `60` | stop a check that takes longer |

The extension is off in workspaces that VS Code does not trust: checking may run the part of a program that reads
its data (fenced in), to learn its shapes.

To waive a finding on one line: `# aleron: ignore[CODE]`. Safety findings cannot be waived inside the program.

## On the command line

| Command | What it does |
|---|---|
| `aleron check FILE.py` | check a Python or PyTorch program |
| `aleron check FILE.ale` | check an Aleron program |
| `aleron run FILE` | check it, then run it fenced in |

Aleron is a research prototype. To learn the language, start with the
[examples](https://github.com/aoao-works/aleron/tree/main/examples) and the
[README](https://github.com/aoao-works/aleron#readme).

## Feedback

Please report problems and ideas in [GitHub issues](https://github.com/aoao-works/aleron/issues).

## License

[Apache License 2.0](https://github.com/aoao-works/aleron/blob/main/LICENSE)
