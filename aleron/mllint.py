"""Mistakes in a PyTorch program that leave it running: found in its text, whichever way it will run.

  W0609  a label column that is also one of the inputs
  W0610  layers that add nothing: a Linear right after a Linear; a ReLU on the scores that cross_entropy gets
  W0611  standardizing that adds the mean
  W0612  gradients that nothing clears
  W0613  probabilities where a loss takes scores
  W0614  an optimizer that gets no gradients, or that makes no step
  W0615  rows and their labels shuffled apart
  W0616  what is learned from all rows before they are split, or from the rows of the test
  W0617  a loss kept with all that it was computed from
  W0618  an AUC of predicted classes
  W0620  F.dropout in a model without `training=self.training`: it drops units at evaluation too
  W0621  gradients clipped after the step that used them
  W0608  .eval() after the step in the loop over batches, and .train() only outside it: the next batches train in eval mode
"""
from __future__ import annotations

import ast
import re
import sys

from . import trees
from .diagnostics import Diag

SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def check(tree) -> list:
    out = []
    for scope in [tree, *(n for n in trees.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))]:
        nodes = list(inside(scope))
        nodes.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
        out += labels(nodes) + standardized(nodes) + shuffled(nodes) + split(nodes) + kept(nodes) + classes(nodes) + answers(nodes)
    out += layers(tree) + training(tree) + probabilities(tree) + dropping(tree) + clipping(tree) + modes(tree)
    return sorted(out, key=lambda d: (d.line, d.col))


def inside(scope):
    """The nodes of this scope, not of the functions in it."""
    todo = list(scope.body)
    while todo:
        n = todo.pop(0)
        yield n
        if not isinstance(n, SCOPES):
            todo = list(ast.iter_child_nodes(n)) + todo


def whole(x) -> bool:
    return isinstance(x, ast.Slice) and x.lower is None and x.upper is None and x.step is None


def number(x):
    if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
        v = number(x.operand)
        return None if v is None else -v
    return x.value if isinstance(x, ast.Constant) and type(x.value) is int else None


def strip(e):
    """`d[:, 3].long()` is a look at `d[:, 3]`."""
    integer = False
    while True:
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in (
                "long", "int", "float", "to", "view", "reshape", "clone", "squeeze", "astype", "unsqueeze"):
            integer |= e.func.attr in ("long", "int") or any(isinstance(a, ast.Attribute) and a.attr in ("long", "int64") for a in e.args)
            e = e.func.value
        else:
            return e, integer


def columns(e):
    """(table, first, end) of `d[:, a:b]`; (table, k, None) of `d[:, k]`."""
    if not (isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and isinstance(e.slice, ast.Tuple)
            and len(e.slice.elts) == 2 and whole(e.slice.elts[0])):
        return None
    c = e.slice.elts[1]
    if isinstance(c, ast.Slice) and c.step is None:
        lo, hi = (None if x is None else number(x) for x in (c.lower, c.upper))
        if c.lower is not None and lo is None or c.upper is not None and hi is None:
            return None
        return e.value.id, lo or 0, "end" if hi is None else hi
    k = number(c)
    return None if k is None else (e.value.id, k, None)


def labels(nodes) -> list:
    stored, inputs, given, out = {}, {}, [], []
    for n in nodes:
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            stored[n.id] = stored.get(n.id, 0) + 1
    for n in nodes:
        if not isinstance(n, ast.Assign) or len(n.targets) != 1:
            continue
        t, v = n.targets[0], n.value
        for x, y in zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]:
            e, integer = strip(y)
            c = columns(e)
            if c is None or not isinstance(x, ast.Name):
                continue
            if c[2] is not None:
                inputs.setdefault(c[0], []).append(c)
            elif integer:                                # whole numbers: a class
                given.append((c, y))
    for (table, k, _), e in given:
        for _, lo, hi in inputs.get(table, ()):
            if stored.get(table, 0) > 1:
                continue
            same = type(hi) is str or (k >= 0) == (hi >= 0) and k < hi if lo >= 0 else False
            if k < 0 and lo > 0 and type(hi) is str:
                same = True
            if same and (k < 0 or k >= lo):
                out.append(Diag("W0609", f"column {k} of `{table}`, the label, is also one of the inputs "
                                         f"(`{table}[:, {lo or ''}:{'' if type(hi) is str else hi}]`): the model is shown the answer",
                                e.lineno, e.col_offset + 1, fix="leave the label's column out of the inputs, or correct its number"))
                break
    return out


def name_of(e) -> str:
    f = e.func if isinstance(e, ast.Call) else e
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def layers(tree) -> list:
    out, ends = [], {}
    for n in trees.walk(tree):
        if not (isinstance(n, ast.Call) and name_of(n) == "Sequential"):
            continue
        for a, b in zip(n.args, n.args[1:]):
            if isinstance(a, ast.Call) and isinstance(b, ast.Call) and name_of(a) == name_of(b) == "Linear" and not any(
                    k.arg == "bias" for k in a.keywords):                    # (a matrix of low rank, as two)
                out.append(Diag("W0610", "two Linear layers with nothing between them do no more than one", b.lineno, b.col_offset + 1,
                                fix="put an activation between them: nn.ReLU()"))
    for n in trees.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call) \
                and name_of(n.value) == "Sequential" and n.value.args and name_of(n.value.args[-1]) in ("ReLU", "Softplus", "ELU"):
            ends[n.targets[0].id] = n.value.args[-1]
    for n in trees.walk(tree):
        if isinstance(n, ast.Call) and name_of(n) == "cross_entropy" and n.args and isinstance(n.args[0], ast.Call) \
                and isinstance(n.args[0].func, ast.Name) and n.args[0].func.id in ends:
            e = ends.pop(n.args[0].func.id)
            out.append(Diag("W0610", f"the model ends with {name_of(e)}, so its scores for cross_entropy cannot fall below a fixed value",
                            e.lineno, e.col_offset + 1, fix="end the model with the Linear layer"))
    return out


def standardized(nodes) -> list:
    """`(x + mean) / std`"""
    kinds = {}

    def kind(e):
        if isinstance(e, ast.Name):
            return kinds.get(e.id)
        for n in trees.walk(e):
            if isinstance(n, ast.Call) and name_of(n) in ("mean", "std"):
                return name_of(n)
        return None
    for n in nodes:
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t, v = n.targets[0], n.value
            for x, y in zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]:
                if isinstance(x, ast.Name):
                    k = name_of(y) if isinstance(y, ast.Call) and name_of(y) in ("mean", "std") else \
                        "std" if isinstance(y, (ast.Call, ast.BinOp)) and kind(y) == "std" else None
                    kinds[x.id] = k if kinds.get(x.id, k) == k else None
    out = []
    for n in nodes:
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.left, ast.BinOp) and isinstance(n.left.op, ast.Add) \
                and kind(n.left.right) == "mean" and kind(n.right) == "std":
            out.append(Diag("W0611", f"standardizing takes the mean away: `{ast.unparse(n)}` adds it", n.lineno, n.col_offset + 1,
                            fix=f"`({ast.unparse(n.left.left)} - {ast.unparse(n.left.right)}) / {ast.unparse(n.right)}`"))
    return out


KNOWN = {"torch", "torchvision", "torchaudio", "numpy", "pandas", "sklearn", "matplotlib", "tqdm", "einops", "scipy", "seaborn"}
OPTIMIZERS = {"SGD", "Adam", "AdamW", "RMSprop", "Adagrad", "Adadelta", "NAdam", "RAdam", "Adamax", "LBFGS"}


def said(code, msg, n, fix=None) -> Diag:
    return Diag(code, msg, n.lineno, n.col_offset + 1, fix=fix)


def alone(tree) -> bool:
    """A PyTorch program that needs no other file: what it does not do, nothing does."""
    tops = {m.split(".")[0] for n in trees.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
            for m in ([n.module or "."] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names])}
    return "torch" in tops and not tops - KNOWN - sys.stdlib_module_names


def training(tree) -> list:
    """The three steps that a training loop needs."""
    if not alone(tree):
        return []
    nodes = list(trees.walk(tree))
    attrs = {n.attr for n in nodes if isinstance(n, ast.Attribute)}
    optims = {trees.text(n.targets[0]): n for n in nodes if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and name_of(n.value) in OPTIMIZERS}
    steps = [n for n in nodes if isinstance(n, ast.Call) and name_of(n) == "step" and isinstance(n.func, ast.Attribute) and trees.text(n.func.value) in optims]
    if not optims or attrs & {"grad", "autograd", "state_dict", "load_state_dict"} or any(isinstance(n, ast.Constant) and n.value == "closure" for n in nodes):
        return [] if not steps or "zero_grad" in attrs or "grad" in attrs or "backward" not in attrs else \
            [said("W0612", "the gradients are never set to zero: each step adds those of all the steps before", steps[0], "optimizer.zero_grad() before loss.backward()")]
    first = next(iter(optims.values()))
    if "backward" not in attrs:
        return [said("W0614", "nothing calls `.backward()`: the model learns nothing", steps[0] if steps else first, "loss.backward() before the step")]
    if not steps and "step" not in attrs:
        return [said("W0614", "the optimizer never steps: the model learns nothing", first, "optimizer.step() after loss.backward()")]
    if steps and "zero_grad" not in attrs:
        return [said("W0612", "the gradients are never set to zero: each step adds those of all the steps before", steps[0],
                     "optimizer.zero_grad() before loss.backward()")]
    return []


FUNCTIONAL = ("F", "functional", "nn.functional", "torch.nn.functional")


def dropping(tree) -> list:
    """F.dropout(x, p) in a method of a module: its `training` is True unless it is given, so it is on in .eval() too."""
    out = []
    for c in trees.walk(tree):
        if not (isinstance(c, ast.ClassDef) and any("Module" in trees.text(b) for b in c.bases)):
            continue
        for n in trees.walk(c):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in (
                    "dropout", "dropout1d", "dropout2d", "dropout3d", "alpha_dropout", "feature_alpha_dropout") and \
                    trees.text(n.func.value) in FUNCTIONAL and len(n.args) < 3 and not any(k.arg in ("training", None) for k in n.keywords):
                out.append(said("W0620", f"`{trees.text(n.func)}` drops units whenever it runs, in .eval() too: "
                                         f"its `training` is True unless it is given", n,
                                f"{trees.text(n.func)}(..., training=self.training), or an nn.Dropout layer"))
    return out


def clipping(tree) -> list:
    """clip_grad_norm_ after optimizer.step(): the step has used the gradients, and they are cleared before the next."""
    out = []
    for loop in trees.walk(tree):
        if not isinstance(loop, (ast.For, ast.While, ast.AsyncFor)):
            continue
        calls = sorted((n for s in loop.body for n in trees.walk(s) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)),
                       key=lambda n: (n.lineno, n.col_offset))
        stepped = False
        for n in calls:
            if n.func.attr == "step" and not n.args and not n.keywords and "sched" not in trees.text(n.func.value).lower() or \
                    n.func.attr == "step" and "scaler" in trees.text(n.func.value).lower():
                stepped = True
            elif n.func.attr in ("backward", "zero_grad"):
                stepped = False
            elif n.func.attr in ("clip_grad_norm_", "clip_grad_value_") and stepped:
                out.append(said("W0621", f"`{n.func.attr}` comes after the optimizer's step: the step used the gradients as they were",
                                n, f"{n.func.attr}(...) between loss.backward() and optimizer.step()"))
    return out


def modes(tree) -> list:
    """for xb in batches: ... opt.step(); model.eval() ...: the loop goes on with the model in eval mode."""
    src = ast.unparse(tree)
    if not any(k in src for k in ("Dropout", "BatchNorm", "dropout", "batch_norm")):
        return []
    out = []
    for loop in trees.walk(tree):
        if not isinstance(loop, (ast.For, ast.While, ast.AsyncFor)):
            continue
        inner = [n for s in loop.body for n in trees.walk(s) if not isinstance(n, SCOPES)]
        if any(isinstance(n, (ast.For, ast.While, ast.AsyncFor)) for n in inner):
            continue                                    # (the innermost loop that steps)
        calls = sorted((n for n in inner if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and not n.args),
                       key=lambda n: (n.lineno, n.col_offset))
        steps = [n for n in calls if n.func.attr == "step" and "sched" not in trees.text(n.func.value).lower()]
        if not steps or any(n.func.attr == "train" for n in calls):
            continue
        late = [n for n in calls if n.func.attr == "eval" and (n.lineno, n.col_offset) > (steps[0].lineno, steps[0].col_offset)]
        if late:
            m = trees.text(late[0].func.value)
            out.append(said("W0608", f"`{m}.eval()` after the step, and `{m}.train()` is not called in this loop: the next "
                                     f"batches train in eval mode (no dropout, frozen BatchNorm statistics)", late[0],
                            f"{m}.train() at the start of the loop, or evaluate after it"))
    return out


PROBS = {"softmax": "softmax", "Softmax": "softmax", "sigmoid": "sigmoid", "Sigmoid": "sigmoid"}
LOSSES = {"CrossEntropyLoss": "cross_entropy", "cross_entropy": "cross_entropy", "BCEWithLogitsLoss": "binary_cross_entropy_with_logits",
          "binary_cross_entropy_with_logits": "binary_cross_entropy_with_logits"}


def probabilities(tree) -> list:
    nodes = list(trees.walk(tree))
    if not any(isinstance(n, ast.Call) and name_of(n) in LOSSES for n in nodes):
        return []

    def last(e, own):
        """What a model ends with: the name of softmax or sigmoid, or None."""
        if isinstance(e, ast.Call):
            name = name_of(e)
            if name in PROBS:
                return PROBS[name]
            if name == "Sequential" and e.args:
                return last(e.args[-1], own)
            if isinstance(e.func, ast.Attribute) and isinstance(e.func.value, ast.Name) and e.func.value.id == "self":
                return own.get(e.func.attr)
        return None
    models, makers, losses, stored = {}, {}, {}, {}
    for n in nodes:
        for x in ast.walk(n.target) if isinstance(n, (ast.For, ast.AugAssign, ast.NamedExpr)) else n.targets if isinstance(n, ast.Assign) else ():
            stored[trees.text(x)] = stored.get(trees.text(x), 0) + 1
    for c in nodes:
        if isinstance(c, ast.ClassDef):
            own = {n.targets[0].attr: p for n in trees.walk(c) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute) and (p := last(n.value, {}))}
            for f in c.body:
                if isinstance(f, ast.FunctionDef) and f.name == "forward":
                    gives = [n for n in inside(f) if isinstance(n, ast.Return)]
                    ends = {last(n.value, own) if not isinstance(n.value, ast.Name) else next(
                        (last(a.value, own) for a in reversed(list(inside(f))) if isinstance(a, ast.Assign) and trees.text(a.targets[0]) == n.value.id), None) for n in gives}
                    if len(ends) == 1 and (p := ends.pop()):
                        makers[c.name] = p
    for n in nodes:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.value, ast.Call):
            t, e = trees.text(n.targets[0]), n.value
            while isinstance(e.func, ast.Attribute) and e.func.attr in ("to", "cuda", "double", "float") and isinstance(e.func.value, ast.Call):
                e = e.func.value
            if stored.get(t, 0) > 1:
                continue
            if name_of(e) in ("CrossEntropyLoss", "BCEWithLogitsLoss"):
                losses[t] = LOSSES[name_of(e)]
            elif p := makers.get(name_of(e)) or (last(e, {}) if name_of(e) == "Sequential" else None):
                models[t] = p
    out = []
    for scope in [tree, *(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))]:
        here = list(inside(scope))
        values: dict = {}
        for n in here:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                values.setdefault(n.targets[0].id, []).append(n.value)
        for n in here:
            if not isinstance(n, ast.Call) or not n.args:
                continue
            f = n.func
            loss = losses.get(trees.text(f)) or (LOSSES[name_of(n)] if name_of(n) in ("cross_entropy", "binary_cross_entropy_with_logits") else None) or (
                LOSSES.get(name_of(f)) if isinstance(f, ast.Call) else None)
            if loss is None:
                continue
            e = n.args[0]
            if isinstance(e, ast.Name) and len(v := values.get(e.id, [])) >= 1 and len({trees.text(x) for x in v}) == 1:
                e = v[0]
            while isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in ("squeeze", "view", "reshape", "float") and not isinstance(
                    e.func.value, ast.Name):
                e = e.func.value
            p = models.get(trees.text(e.func)) if isinstance(e, ast.Call) else None
            p = p or (PROBS.get(name_of(e)) if isinstance(e, ast.Call) else None)
            if p and not (p == "softmax" and loss != "cross_entropy"):
                out.append(said("W0613", f"`{loss}` takes scores, and it gets what {p} gives: training is slow or stalls", n, f"leave out the {p}"))
    return out


def shuffled(nodes) -> list:
    """np.random.shuffle(X); np.random.shuffle(y)"""
    out, before = [], None
    for n in nodes:
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            c = n.value
            if trees.text(c.func).endswith("random.shuffle") and len(c.args) == 1 and isinstance(c.args[0], ast.Name):
                if before and n.lineno - before[1] <= 2 and paired(before[0], c.args[0].id):
                    out.append(said("W0615", f"`{before[0]}` and `{c.args[0].id}` are shuffled each in its own way: the rows no longer have their labels", n,
                                    "one order for both: p = np.random.permutation(len(X)); X, y = X[p], y[p]"))
                before = c.args[0].id, n.lineno
            elif "seed" in trees.text(c.func) or "set_state" in trees.text(c.func):
                before = None
    orders = [n for n in nodes if isinstance(n, ast.Assign) and isinstance(n.value, ast.Subscript) and isinstance(n.value.slice, ast.Call) and name_of(
        n.value.slice) in ("randperm", "permutation") and isinstance(n.value.value, ast.Name)]
    for a, b in zip(orders, orders[1:]):
        if paired(a.value.value.id, b.value.value.id):
            out.append(said("W0615", f"`{a.value.value.id}` and `{b.value.value.id}` each get an order of their own: the rows no longer have their labels", b,
                            "one order for both: p = torch.randperm(len(X)); X, y = X[p], y[p]"))
    return out


def paired(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    data, label = r"(x|data|features?|inputs?|images?|texts?|samples?|sentences?)(_.*)?$", r"(y|labels?|targets?|outputs?)(_.*)?$"
    return any(re.match(data, x) and re.match(label, y) for x, y in ((a, b), (b, a)))


FITS = {"StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "PowerTransformer", "QuantileTransformer", "PCA", "SelectKBest", "TargetEncoder", "SMOTE",
        "ADASYN", "RandomOverSampler", "BorderlineSMOTE"}


def split(nodes) -> list:
    """What a scaler learns from the rows of the test."""
    made, out, changed, fitted = {}, [], {}, set()
    for n in nodes:
        if not isinstance(n, (ast.Assign, ast.Expr)) or not isinstance(n.value, ast.Call):
            continue
        e, f = n.value, n.value.func
        if isinstance(n, ast.Assign) and name_of(e) in FITS:
            made[trees.text(n.targets[0])] = name_of(e)
            continue
        kind = made.get(trees.text(f.value)) or (name_of(f.value) if isinstance(f.value, ast.Call) and name_of(f.value) in FITS else None) if isinstance(
            f, ast.Attribute) else None
        if kind and f.attr in ("fit", "fit_transform", "fit_resample") and e.args:
            given = trees.text(e.args[0])
            who = trees.text(f.value)
            if who in fitted and re.search(r"(^|_)(test|val|valid|holdout)(_|$)", given.lower()) and f.attr != "fit_resample":
                out.append(said("W0616", f"`{kind}` is fitted again, on `{given}`: the test no longer looks as the model learned it", n,
                                f"{who}.transform({given})"))
            fitted.add(who)
            if isinstance(n, ast.Assign) and f.attr != "fit":
                for x in n.targets[0].elts if isinstance(n.targets[0], ast.Tuple) else n.targets:
                    changed[trees.text(x)] = kind, n
        elif name_of(e) == "train_test_split" and isinstance(n, ast.Assign):
            for a in e.args:
                if trees.text(a) in changed:
                    kind, at = changed.pop(trees.text(a))
                    out.append(said("W0616", f"`{kind}` sees all rows, and `{trees.text(a)}` is split after that: what the test holds has come into the training",
                                    at, "split first; fit on the training rows only"))
                    break
    return out


def kept(nodes) -> list:
    backs = {n.func.value.id for n in nodes if isinstance(n, ast.Call) and name_of(n) == "backward" and isinstance(n.func, ast.Attribute) and isinstance(
        n.func.value, ast.Name)}
    return [said("W0617", f"`{trees.text(n.target)}` keeps all that each `{n.value.id}` was computed from: memory grows with every step", n,
                 f"{trees.text(n.target)} += {n.value.id}.item()")
            for n in nodes if isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add) and isinstance(n.value, ast.Name) and n.value.id in backs
            and trees.text(n.target) not in backs]


def classes(nodes) -> list:
    """roc_auc_score(y, model.predict(X))"""
    models, predicted, out = set(), set(), []
    for n in nodes:
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t, e = trees.text(n.targets[0]), n.value
            if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "fit" and isinstance(e.func.value, ast.Call):
                e = e.func.value
            models.discard(t)
            predicted.discard(t)
            if isinstance(e, ast.Call) and (name_of(e).endswith("Classifier") or name_of(e) in ("LogisticRegression", "SVC", "GaussianNB", "LinearSVC", "MultinomialNB")):
                models.add(t)
            elif hard(e, models):
                predicted.add(t)
        elif isinstance(n, ast.Call) and name_of(n) in ("roc_auc_score", "log_loss", "average_precision_score") and len(n.args) > 1 and (
                trees.text(n.args[1]) in predicted or hard(n.args[1], models)):
            out.append(said("W0618", f"`{name_of(n)}` of predicted classes: it measures probabilities", n, "model.predict_proba(X)[:, 1]"))
    return out


def hard(e, models) -> bool:
    return isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "predict" and trees.text(e.func.value) in models


def answers(nodes) -> list:
    """y = df["t"]; X = df, or X = df.drop(columns=["id"]): the label is one of the inputs."""
    stored: dict = {}
    for n in nodes:
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            stored[n.id] = stored.get(n.id, 0) + 1
    ys, out = {}, []
    removed = {x.value for n in nodes if isinstance(n, (ast.Call, ast.Delete)) and (isinstance(n, ast.Delete) or name_of(n) in ("drop", "pop"))
               for x in ast.walk(n) if isinstance(x, ast.Constant) and isinstance(x.value, str)}
    for n in nodes:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(t := n.targets[0], ast.Name) and t.id in ("y", "Y", "target", "labels", "y_all"):
            e = n.value.value if isinstance(n.value, ast.Attribute) and n.value.attr == "values" else n.value
            if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and isinstance(e.slice, ast.Constant) and isinstance(e.slice.value, str):
                ys[e.value.id] = e.slice.value
    for n in nodes:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(t := n.targets[0], ast.Name) and t.id in ("X", "x", "features", "X_all") and stored.get(t.id) == 1:
            e = n.value.value if isinstance(n.value, ast.Attribute) and n.value.attr == "values" else n.value
            if isinstance(e, ast.Call) and name_of(e) == "drop" and isinstance(e.func.value, ast.Name) and (y := ys.get(e.func.value.id)):
                named = [x for a in [*e.args[:1], *(k.value for k in e.keywords if k.arg in ("columns", "labels"))] for x in (a.elts if isinstance(a, (ast.List, ast.Tuple)) else [a])]
                rows = any(k.arg == "index" or k.arg == "axis" and trees.text(k.value) in ("0", "'index'") for k in e.keywords)
                if named and not rows and all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in named) and y not in removed:
                    out.append(said("W0609", f"column {y!r} of `{e.func.value.id}`, the label, is also one of the inputs: the model is shown the answer", n,
                                    f"drop {y!r} too"))
            elif isinstance(e, ast.Name) and e.id in ys and ys[e.id] not in removed and stored.get(e.id) == 1:
                out.append(said("W0609", f"column {ys[e.id]!r} of `{e.id}`, the label, is also one of the inputs: the model is shown the answer", n,
                                f"{t.id} = {e.id}.drop(columns=[{ys[e.id]!r}])"))
    return out
