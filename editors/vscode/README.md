# Aleron for Visual Studio Code

Syntax highlighting and editing support for [Aleron](https://github.com/aoao-works/aleron), a small language for
machine-learning code. Tensor shapes are part of the types, so mistakes are found before the program runs.

![An Aleron program with syntax highlighting](https://raw.githubusercontent.com/aoao-works/aleron/main/editors/vscode/images/highlighting.png)

## Features

For `.ale` files:

- Syntax highlighting, including expressions inside strings (`"loss={loss}"`)
- A file icon in the Explorer and on editor tabs
- Comment toggling, bracket matching, auto-closing pairs and indentation

The file icon appears with the default file icon theme (Seti), and with any theme that has no icon of its own for
`.ale` files.

## Check your code

This extension does not run the checker. Install Aleron (Python 3.11 or newer) and run it in the terminal:

```sh
pip install "aleron[torch]"
aleron check model.ale
```

Every error has the line and a fix:

```text
model.ale:7:15 E0301 `m.fc` is Linear(21632 -> 10): last dim must be 21632
  expected: [..., 21632]
  got:      [B, 32, 26, 26]
  fix:      insert `flatten` before `m.fc`:  ... |> flatten |> m.fc
```

| Command | What it does |
|---|---|
| `aleron check FILE.ale` | check an Aleron program |
| `aleron run FILE.ale` | check and run it |
| `aleron from-python FILE.py` | check a PyTorch program you already have |

Aleron is a research prototype. To learn the language, start with the
[examples](https://github.com/aoao-works/aleron/tree/main/examples) and the
[README](https://github.com/aoao-works/aleron#readme).

## Feedback

Please report problems and ideas in [GitHub issues](https://github.com/aoao-works/aleron/issues).

## License

[Apache License 2.0](https://github.com/aoao-works/aleron/blob/main/LICENSE)
