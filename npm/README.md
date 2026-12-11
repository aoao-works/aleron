# Aleron

[Aleron](https://github.com/aoao-works/aleron) checks machine-learning code before it runs: tensor shapes, data
leaks, method errors, and what the program is allowed to do. Start with the PyTorch you already have:

```sh
npx aleron from-python train.py
```

```text
early_stopping.py:34:21 W0606 this test score uses the model as it is after the last epoch, but the loop
selected a best epoch (line 26): the reported model is not the selected one
  fix:  keep the selected weights: best_state = copy.deepcopy(model.state_dict()) when the metric improves,
        and model.load_state_dict(best_state) before the test score
```

(Output shortened.)

## Requirements

Aleron is written in Python. This package is a small launcher for the same version on
[PyPI](https://pypi.org/project/aleron/), and needs one of:

- [uv](https://docs.astral.sh/uv/) (recommended). The first run downloads Aleron, and Python if needed.
- Python 3.11 or newer with Aleron installed: `pip install aleron`

It downloads nothing when you install it. If you work in Python anyway, `pip install aleron` is all you need.

## Commands

| Command | What it does |
|---|---|
| `npx aleron from-python FILE.py` | check a PyTorch program |
| `npx aleron check FILE.ale` | check an Aleron program |
| `npx aleron run FILE.ale` | check and run it |
| `npx aleron guide` | print the whole language on one page, for AI agents |
| `npx aleron explain CODE` | explain a diagnostic |

Aleron is a research prototype. Reports of what it gets wrong are welcome in
[GitHub issues](https://github.com/aoao-works/aleron/issues).

## License

[Apache License 2.0](https://github.com/aoao-works/aleron/blob/main/LICENSE)
