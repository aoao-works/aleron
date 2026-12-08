# Contributing

Thank you for looking at Aileron. The project is young, and outside feedback is what it needs most.

## What helps most

1. **Run `aileron from-python` on real PyTorch code** and open an issue with what happened:
   - a **false positive**: a warning or error on code that is correct;
   - a **missed bug**: a mistake in shapes, data handling or ML method that it did not report;
   - an **X0001**: a construct it cannot read yet. Please include a minimal snippet.
2. **Ways around the safety checks** (E07xx): a program that reaches the network, the environment, processes or
   files outside its folder without being flagged. Small ones can be public issues; see [SECURITY.md](SECURITY.md)
   for anything sensitive.
3. **Silent ML bugs you have seen in practice**: wrong results with no error. These become new data-flow checks.

## Development

```sh
git clone https://github.com/aoao-works/aileron
cd aileron
python -m venv .venv
.venv/bin/python -m pip install -e ".[torch,test]"     # Windows: .venv\Scripts\python
.venv/bin/python -m pytest -q
```

Principles every change follows are in [docs/VISION.md](docs/VISION.md). In short:

- **No false positives.** Run a new check over the past solutions before proposing it:
  `python bench/frompy_eval.py --run` must not change any result.
- **Measure.** Changes to the language or to what agents see are judged by the benchmark ([bench/](bench/)).
- **Short diagnostics.** A fixed code, the line, and a concrete fix.
- **Tests.** Every behaviour change comes with a test in `tests/`.

## Licence

Contributions are accepted under the Apache License 2.0 (see [LICENSE](LICENSE)).
