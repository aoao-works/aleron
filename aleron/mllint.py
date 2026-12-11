"""Mistakes in a PyTorch program that leave it running: found in its text, whichever way it will run.

  W0609  a label column that is also one of the inputs
  W0610  layers that add nothing: a Linear right after a Linear; a ReLU on the scores that cross_entropy gets
  W0611  standardizing that adds the mean
"""
from __future__ import annotations

import ast

from . import trees
from .diagnostics import Diag

SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def check(tree) -> list:
    out = []
    for scope in [tree, *(n for n in trees.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))]:
        nodes = list(inside(scope))
        out += labels(nodes) + standardized(nodes)
    out += layers(tree)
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
            if isinstance(a, ast.Call) and isinstance(b, ast.Call) and name_of(a) == name_of(b) == "Linear":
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
