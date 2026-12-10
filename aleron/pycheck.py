"""Checks on the Python program itself, for what the Aleron translation does not keep.

The translation drops `model.train()` / `model.eval()`: a Aleron program switches Dropout and BatchNorm off by
itself where a call never reaches a loss. When the Python program is what runs (checked PyTorch), its modes
are its own, and two mistakes go unnoticed in Python:

  W0607  the program has Dropout / BatchNorm but never calls .eval(): every evaluation (validation accuracy,
         the test score) runs in training mode, with units dropped / batch statistics
  W0608  .eval() is called inside the training loop (directly or in a function the loop calls) and .train()
         is never called: from the second epoch on the model trains in eval mode (no dropout)
"""
from __future__ import annotations

import ast

from . import trees
from .diagnostics import Diag

_MODE_LAYERS = ("Dropout", "Dropout1d", "Dropout2d", "AlphaDropout", "BatchNorm1d", "BatchNorm2d", "BatchNorm3d")


def _method(n, name: str) -> bool:
    return isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == name


def _sets_eval(n) -> bool:
    """m.eval() / m.train(False)."""
    if _method(n, "eval") and not n.args and not n.keywords:
        return True
    return _method(n, "train") and len(n.args) == 1 and isinstance(n.args[0], ast.Constant) and n.args[0].value is False


def _sets_train(n) -> bool:
    """m.train() / m.train(True) / m.train(mode)."""
    return _method(n, "train") and not _sets_eval(n) and len(n.args) <= 1


def mode_checks(src: str) -> list:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    layers = [n for n in trees.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Attribute, ast.Name))
              and (n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id) in _MODE_LAYERS]
    if not layers:
        return []
    kind = "Dropout" if any("Dropout" in (n.func.attr if isinstance(n.func, ast.Attribute) else n.func.id)
                            for n in layers) else "BatchNorm"
    evals = [n for n in trees.walk(tree) if _sets_eval(n)]
    trains = [n for n in trees.walk(tree) if _sets_train(n)]
    out = []
    if not evals:
        at = next((w for w in trees.walk(tree) if isinstance(w, ast.With) and any(
            isinstance(i.context_expr, ast.Call) and isinstance(i.context_expr.func, ast.Attribute)
            and i.context_expr.func.attr in ("no_grad", "inference_mode") for i in w.items)), layers[0])
        out.append(Diag("W0607", f"the model has {kind} but .eval() is never called: evaluation runs in training "
                        f"mode ({'units are dropped' if kind == 'Dropout' else 'batch statistics are used'} "
                        "when measuring), so the reported accuracy is not the model's",
                        at.lineno, at.col_offset + 1,
                        fix="call model.eval() before evaluating (and model.train() before each training epoch)"))
        return out
    if trains:
        return out
    fns = {f.name: f for f in trees.walk(tree) if isinstance(f, ast.FunctionDef)}

    def reaches(node, pred, seen=()) -> ast.AST | None:
        for n in trees.walk(node):
            if pred(n):
                return n
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fns and n.func.id not in seen:
                hit = reaches(fns[n.func.id], pred, seen + (n.func.id,))
                if hit is not None:
                    return n
        return None
    modules = {c.name for c in trees.walk(tree) if isinstance(c, ast.ClassDef) and any(
        (b.attr if isinstance(b, ast.Attribute) else getattr(b, "id", "")) == "Module" for b in c.bases)}

    def builds(n) -> bool:      # a new model each pass (for lr in lrs: model = Net(); ...) starts in training mode
        if not isinstance(n, ast.Call):
            return False
        f = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
        return f in modules or f == "Sequential"
    for loop in (n for n in trees.walk(tree) if isinstance(n, (ast.For, ast.While))):
        if reaches(loop, lambda n: _method(n, "step") and not n.args) is None or reaches(loop, builds) is not None:
            continue
        ev = reaches(loop, _sets_eval)
        if ev is not None:
            out.append(Diag("W0608", "this puts the model in eval mode inside the training loop, and .train() is "
                            f"never called: from the second epoch on it trains without {kind} "
                            f"({'no units dropped' if kind == 'Dropout' else 'running statistics frozen'})",
                            ev.lineno, ev.col_offset + 1,
                            fix="call model.train() at the start of each epoch, before the training batches"))
            break
    return out
