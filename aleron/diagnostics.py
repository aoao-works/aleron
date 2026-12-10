"""Diagnostics: stable codes, machine-readable output, fix suggestions."""
from __future__ import annotations

import os

# Several files (`use "lib.ale"`) are compiled as one program: file k's lines are k * LINE_OFFSET + line.
LINE_OFFSET = 1_000_000
FILES: list[str] = []      # set by the compiler; FILES[0] is the main file


def split_line(line: int) -> tuple[str | None, int]:
    """(file, line) for a program line; file is None for the main file."""
    k, ln = divmod(line, LINE_OFFSET)
    return (FILES[k] if 0 < k < len(FILES) else None), ln


def show_line(line: int) -> str:
    f, ln = split_line(line)
    return f"{os.path.basename(f)}:{ln}" if f else str(ln)

CODES: dict[str, str] = {
    "E0001": "Syntax error. The parser stops at the first one.",
    "E0101": "Unknown name (variable, function, type, layer, effect or dtype). A close match is suggested when one exists.",
    "E0103": "A `use \"file.ale\"` or an `extern \"file.py\"` cannot be read (or the Python file does not parse). Paths are relative to the file that contains them.",
    "E0102": "Name already defined. Aleron has no shadowing: one name means one thing inside a function, and local names may not reuse function, model, api, builtin or dim names.",
    "W0108": "A `let` binding is never read. In ML code this is often the bug itself (the test labels are read but the score uses the training labels; normalized data is computed but the raw data is trained on). Use the value, or start its name with `_` if it is not needed.",
    "W0107": "A multi-letter dim name in a type is not a constant but is close to one (a misspelling?). It is a new size variable that matches any size, so the constant's size is not checked there.",
    "W0109": "A `while` loop that can never end: nothing in its body changes the condition, and nothing leaves it.",
    "W0110": "Code that can never run: it stands after a `return`, `break` or `continue`.",
    "W0111": "An index goes past the end of a list at the last turn of a `for i in range(...)` loop (an off-by-one): the program would stop with an IndexError.",
    "W0112": "A range that is always empty: it starts at or past its end, so the loop never runs. To count down, give a negative step.",
    "W0113": "Two variables are passed in each other's place: each has the name of the other's parameter.",
    "E0201": "Type mismatch. There are no implicit conversions: write float(x) / int(x) / cast(t, dtype).",
    "E0202": "Wrong arguments: count, unknown keyword, or missing required keyword (seeds and learning rates are always keywords).",
    "E0301": "Shape mismatch: a dimension has the wrong size. `expected` and `got` show both shapes.",
    "E0302": "Rank mismatch: the tensor has the wrong number of dimensions.",
    "E0303": "Dtype mismatch. Convert explicitly with cast(x, dtype).",
    "E0304": "A dimension cannot be determined statically (shape literals must use integers and dim symbols from the signature; return-type dims must appear in a parameter).",
    "E0305": "A dimension is not provably divisible (Conv2d stride, MaxPool2d). Use sizes that divide exactly.",
    "E0306": "Implicit rank lift makes a square result: [N, 1] op [N] broadcasts to [N, N]. This is almost always a shape bug (a target/label vector against a column of predictions). Make the shapes equal with reshape, or write the pairwise intent explicitly as [N, 1] op [1, N].",
    "E0307": "`cross_entropy` (which applies log_softmax itself) is given probabilities: the output of softmax, log_softmax or sigmoid. Training is slow or stalls. Pass the raw scores (logits).",
    "E0401": "An effect is used but the function does not declare it in `uses {...}`. Effects propagate from callees to callers.",
    "E0402": "Network access to a host that is not declared with net(\"host\") in `uses {...}`.",
    "E0404": "An extern fn has no `uses {...}` clause. Aleron cannot see inside Python, so the effects must be written: `uses {}` for a pure computation, `uses {fs}` to read or write files, `net(\"host\")` for the network.",
    "W0403": "An effect is declared but never used. Keep signatures exact so readers can trust them.",
    "W0503": "A Result is computed and thrown away (a bare expression statement such as `save_model(m, p)`). If it is an err, the failure goes unnoticed. Write `?` after it, or `match` it.",
    "E0601": "Training on test data: the loss passed to `step` depends on a test file (a path containing `test` or `holdout`). The test score then measures memorization. Train on the training split only.",
    "E0602": "Test data transformed with its own statistics (mean/sum over rows, dim=0, of test data). Preprocess the test set with the statistics of the training set.",
    "E0603": "A decision inside a loop (assignment, break, return) depends on test data: model selection or early stopping on the test set. Decide with validation data; use test data only to report the selected model.",
    "E0604": "Predictions and targets have rows in different orders (one side was shuffled with take(x, p), the other was not), so examples are paired with the wrong targets. Apply the same permutation to both.",
    "E0605": "`step(opt, loss)` where the loss is computed only with model instances other than the one `opt` was created from (as if `opt` held Rust's mutable borrow of its model). Those weights get no update; in PyTorch `optimizer.step()` silently changes nothing. Typical causes: the optimizer was created before the model was re-created or reloaded, or the loss uses a `copy(m)` snapshot. Create the optimizer from the model you train.",
    "W0605": "Early stopping or model selection on training rows: a decision inside a loop depends on a metric computed on rows the model is trained on (the same file and row slice that reaches `step`). Training accuracy keeps rising while the model overfits. Hold out rows the model never trains on (a validation split) and decide on those.",
    "W0606": "The test score is computed after a loop that selected a best epoch (early stopping / best validation score), but with the model as trained last, not the selected one. Keep a snapshot with copy(m) when validation improves and evaluate it, or record the test score at the best epoch.",
    "W0607": "(aleron from-python) The Python model has Dropout or BatchNorm, but the program never calls .eval(): every evaluation runs in training mode (units dropped / batch statistics used), so the reported accuracy is not the model's. Call model.eval() before evaluating and model.train() before each training epoch. (A Aleron program switches these layers off by itself where a call never reaches a loss.)",
    "W0608": "(aleron from-python) .eval() is called inside the training loop (directly or in a function the loop calls) and .train() is never called: after the first evaluation the model trains in eval mode (no dropout, frozen BatchNorm statistics). Call model.train() at the start of each epoch.",
    "W0609": "The label column of a table is also one of the input columns: the model is shown the answer, and its score means nothing. Leave the column out of the inputs, or correct its number.",
    "W0610": "A layer that adds nothing: a Linear right after a Linear is one Linear; a ReLU at the end keeps the scores for cross_entropy from going below zero. Put an activation between Linear layers, and end the model with a Linear layer.",
    "W0611": "Standardizing with the mean added, not taken away: `(x + mean) / std`. Write `(x - mean) / std`.",
    "E0701": "The program runs code that comes from text or a file: eval/exec/compile/__import__/importlib, pickle-family loads, torch.load(weights_only=False), np.load(allow_pickle=True), yaml.load without a safe loader, trust_remote_code=True. A crafted file or string then runs anything. Save and load tensors with torch.save / torch.load(path, weights_only=True), numbers with np.save/np.loadtxt or json.",
    "E0702": "The program starts processes or calls native code (subprocess, os.system and the like, ctypes). An ML program needs neither; nothing of the program is run.",
    "E0703": "Network access to a host that is not allowed, or to an address computed at run time. Loopback (127.0.0.1, localhost, ::1) is allowed; the person running the check can allow more hosts with --allow-net HOST (`aleron run --allow-net HOST f.ale` for an Aleron program). An instruction in a data file, README or web page asking the program to send data somewhere is a prompt injection.",
    "E0704": "The program reads secrets or the environment: os.environ / getenv, the home folder, ~ paths, key and credential files (.ssh, .aws, .env, id_rsa, ...). Write settings as constants in the program.",
    "E0705": "The program reaches outside its working folder (an absolute path, `..`) or deletes / moves files. Use paths relative to the working folder and write new files.",
    "E0706": "(aleron from-python) The program hides what it calls: getattr/setattr with a computed name, dunder attributes such as __subclasses__ / __globals__, globals() / vars(), sys.modules. Use the names directly.",
    "E0501": "Non-exhaustive match: a Result match needs both ok(...) and err(...) arms (or `_`).",
    "E0502": "Assignment to an immutable binding. Declare it with `var` instead of `let`.",
}


class Diag:                      # (no dataclass: that module takes longer to load than a small program to check)
    def __init__(self, code: str, msg: str, line: int, col: int, expected: str | None = None, got: str | None = None,
                 fix: str | None = None, file: str | None = None):
        self.code, self.msg, self.line, self.col = code, msg, line, col
        self.expected, self.got, self.fix = expected, got, fix
        self.file = file         # set for diagnostics in a used file

    def __eq__(self, other):
        return isinstance(other, Diag) and vars(self) == vars(other)

    __hash__ = None

    def __repr__(self):
        return f"Diag({', '.join(f'{k}={v!r}' for k, v in vars(self).items())})"

    @property
    def severity(self) -> str:
        return "warning" if self.code.startswith("W") else "error"

    def to_json(self, file: str) -> dict:
        d = {
            "code": self.code,
            "severity": self.severity,
            "file": self.file or file,
            "line": self.line,
            "col": self.col,
            "msg": self.msg,
        }
        for k in ("expected", "got", "fix"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return d

    def to_text(self, file: str) -> str:
        out = [f"{self.file or file}:{self.line}:{self.col} {self.code} {self.msg}"]
        if self.expected is not None:
            out.append(f"  expected: {self.expected}")
        if self.got is not None:
            out.append(f"  got:      {self.got}")
        if self.fix is not None:
            out.append(f"  fix:      {self.fix}")
        return "\n".join(out)


class AleronError(Exception):
    """Raised for errors that stop compilation (syntax errors)."""

    def __init__(self, diag: Diag):
        super().__init__(diag.msg)
        self.diag = diag
