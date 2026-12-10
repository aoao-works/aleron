"""How long is a Python program likely to run?"""
from __future__ import annotations

import ast

from . import trees


def heavy(tree) -> bool:
    """Is it likely to run long? Loops are counted, with the largest number of the program as their unknown length."""
    values = [n.value for n in trees.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int]
    values += [10 ** n.right.value for n in trees.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and isinstance(n.left, ast.Constant) and
               n.left.value == 10 and isinstance(n.right, ast.Constant) and type(n.right.value) is int and 0 < n.right.value < 9]
    big = max([30, *(v for v in values if v < 10 ** 8)])
    fns = {n.name: n for n in trees.walk(tree) if isinstance(n, ast.FunctionDef)}
    memo: dict = {}

    def turns(e) -> float:
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "range" and e.args:
            x = e.args[0] if len(e.args) == 1 else e.args[1]
            return float(x.value) if isinstance(x, ast.Constant) and type(x.value) is int else float(big)
        if isinstance(e, (ast.Tuple, ast.List)):
            return len(e.elts) or 1
        if isinstance(e, ast.Call) and (e.func.attr if isinstance(e.func, ast.Attribute) else getattr(e.func, "id", "")) in (
                "permutations", "combinations", "product"):
            return 100_000.0
        return 100.0 if big < 1000 else 300.0

    def work(n) -> float:
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            return 0.0
        t = 1.0 + sum(work(c) for c in ast.iter_child_nodes(n))
        if isinstance(n, ast.For):
            t *= max(1.0, turns(n.iter))
        elif isinstance(n, ast.While):
            t *= 100.0
        elif isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for g in n.generators:
                t *= max(1.0, turns(g.iter))
        elif isinstance(n, ast.Call):
            name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else ""
            if name in fns:
                if name not in memo:
                    memo[name] = 1000.0
                    memo[name] = sum(work(s) for s in fns[name].body)
                t += memo[name]
        return min(t, 1e12)

    body = sum(work(s) for s in tree.body if not isinstance(s, (ast.FunctionDef, ast.ClassDef)))
    return body > 3_000_000
