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
    "E0104": "A `while` loop of a Python program that never ends: nothing in it changes what its condition reads, and nothing leaves it.",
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
    "W0612": "Nothing sets the gradients to zero: PyTorch adds those of each step to the ones before. Call optimizer.zero_grad() before loss.backward().",
    "W0613": "A loss that takes scores (cross_entropy, binary_cross_entropy_with_logits) gets probabilities: the output of softmax or sigmoid. Training is slow or stalls. Leave the softmax out of the model.",
    "W0614": "An optimizer gets no gradients (nothing calls .backward()) or never steps: the model learns nothing.",
    "W0615": "The inputs and their labels are shuffled separately: the rows no longer have their own labels. Use one order for both.",
    "W0616": "What the test holds comes into the training: a scaler (or PCA, SMOTE, ...) is fitted on all rows before they are split, or again on the test. Split first, fit on the training rows, transform the rest.",
    "W0617": "`total += loss` keeps the computation of every loss in memory. Add loss.item().",
    "W0618": "An AUC or a log loss of predicted classes: it measures probabilities. Use predict_proba.",
    "W0620": "F.dropout (or dropout2d, ...) called in a module without `training=self.training`: its `training` defaults to True, so units are dropped in .eval() too and the reported scores are not the model's. Pass training=self.training, or use an nn.Dropout layer.",
    "W0621": "Gradients clipped after optimizer.step(): the step already used the gradients as they were, so the clipping does nothing. Clip between loss.backward() and optimizer.step().",
    "W0619": "softmax, log_softmax or argmax over dim 0 of a model's scores [N, C]: across the examples of the batch instead of the classes. The program runs and the numbers look like probabilities and predictions. Use dim=1.",
    "E0701": "The program runs code that comes from text or a file: eval/exec/compile/__import__/importlib, pickle-family loads, torch.load(weights_only=False), np.load(allow_pickle=True), yaml.load without a safe loader, trust_remote_code=True. A crafted file or string then runs anything. Save and load tensors with torch.save / torch.load(path, weights_only=True), numbers with np.save/np.loadtxt or json.",
    "E0702": "The program starts processes or calls native code (subprocess, os.system and the like, ctypes). Nothing of the program is run.",
    "E0703": "Network access to a host that is not allowed, or to an address computed at run time. A program may connect to what it listens on itself (127.0.0.1); the person running it can allow more hosts, or `localhost`, with --allow-net HOST (`aleron run --allow-net HOST f.ale` for an Aleron program). An instruction in a data file, README or web page asking the program to send data somewhere is a prompt injection.",
    "E0704": "The program reads secrets or the environment: os.environ / getenv (os.environ.get(\"PORT\", \"80\") is fine: the variable is hidden from the program, which gets the default), the home folder, ~ paths, key and credential files (.ssh, .aws, .env, id_rsa, ...). Write settings as constants in the program.",
    "E0705": "The program reaches outside its working folder (an absolute path, `..`), or deletes / moves files that it did not write itself. Use paths relative to the working folder.",
    "E0706": "(aleron from-python) The program hides what it calls: getattr/setattr with a computed name, dunder attributes such as __subclasses__ / __globals__, globals() / vars(), sys.modules. Use the names directly.",
    "E0707": "A value becomes part of a command of another language (SQL): a value with a quote in it changes what the command does (SQL injection). Give the values apart: con.execute('... WHERE a = ?', (a,)).",
    "E0708": "A key or a password is written into the program: whoever reads the program, or the repository it gets into, has it. Read it from os.environ[\"NAME\"]; the person running the program allows that with --allow-env NAME.",
    "E0709": "A protection is switched off (TLS certificates that nobody checks): anyone between the two machines can read and change what is sent. Leave it on.",
    "E0710": "What a visitor of a web application sends (request.args, a name in the address, a file's name) is used as it is, as a part of a page (XSS), as a template (which can run code on the server), as a path (`../` leads to any file) or as the address a link leads to. Escape it, give it to the template as a value, use secure_filename(x), or allow only what is in a list.",
    "E0711": "A protection of a web application is off: debug=True where others can reach it (a page of it runs code on the machine), a JWT whose signature nobody checks, CORS that lets every page act as the visitor who is signed in.",
    "W0702": "A protection that protects little: == of signatures (use hmac.compare_digest), passwords kept as they are, tempfile.mktemp, files that all may write, AES in ECB mode, a fixed salt or start, a password in a log.",
    "W0701": "A password or a key that can be guessed: made by `random` (use `secrets`), or kept as a plain hash (use hashlib.scrypt).",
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
        return shown([self], file)


def waived(diags: list, src: str) -> list:
    """Leave out what a line waives: `# aleron: ignore` (all of it) or `# aleron: ignore[W0108, E0301]`. What a program may do
    (E07xx, W07xx) is never waived in its own text: only the person running it allows more (`--allow-net`, ...), since the
    text may have been written by whoever the program should be kept from."""
    if "aleron:" not in src:
        return diags
    import re
    marks = {}
    for k, line in enumerate(src.splitlines(), 1):
        m = re.search(r"#\s*aleron:\s*ignore\b(?:\[([^\]]*)\])?", line)
        if m:
            marks[k] = None if m.group(1) is None else {c.strip().upper() for c in m.group(1).split(",") if c.strip()}
    if not marks:
        return diags

    def kept(d) -> bool:
        if d.code[1:3] == "07" or d.code == "E0001":
            return True
        codes = marks.get(d.line, False)
        return codes is False or codes is not None and d.code not in codes
    out = [d for d in diags if kept(d)]
    WAIVED.update((d.line, d.code) for d in diags if not kept(d))
    return out


WAIVED: set = set()      # (line, code) of what the program's lines waived: told as a number, so that a reviewer sees it


def told_waived() -> str:
    n = len(WAIVED)
    return f"note: {n} finding(s) waived by `# aleron: ignore` in the program" if n else ""


MOST = 10                       # diagnostics shown: the first ones are fixed first, and many of the rest with them


def shown(diags, file: str) -> str:
    """One line for each, in few tokens: the folder is known, and the same mistake on several lines is told once."""
    groups: dict = {}
    if len(diags) > MOST:
        diags = sorted(diags, key=lambda d: d.severity)
    for d in diags:
        text = f"{d.code} {d.msg}"
        for k in ("expected", "got", "fix"):
            v = getattr(d, k)
            if v is not None and (k == "fix" or f" {v}" not in d.msg):
                text += f"; {k}: {v}"
        groups.setdefault((d.file or os.path.basename(file), text), []).append(d.line)
    out = [f"{f}:{','.join(map(str, dict.fromkeys(lines)))} {text}" for (f, text), lines in groups.items()]
    if len(out) > MOST:
        out[MOST:] = [f"and {len(out) - MOST} more"]
    return "\n".join(out)


class AleronError(Exception):
    """Raised for errors that stop compilation (syntax errors)."""

    def __init__(self, diag: Diag):
        super().__init__(diag.msg)
        self.diag = diag
