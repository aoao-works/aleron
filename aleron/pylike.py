"""Is a .ale program simply Python? Nothing here loads the rest of the compiler: such a program starts sooner without."""
from __future__ import annotations

import ast
import builtins
import re

from . import given, trees
from .builtins import BUILTINS

FOUND: list = []        # what the last check of one found
_FSTR = re.compile(r"""(?<!\w)[fF][rR]?["']""")


def checked(src: str, path: str | None) -> bool:
    """Is it Python, and is nothing wrong with it? Then it runs as Python. Else the compiler looks at it, and
    reports what is wrong."""
    if any(w in src for w in ("torch", "nn.", "numpy", "cross_entropy", ".std(")):
        return False                         # (the checks of tensors and of machine learning are the compiler's)
    if (tree := ast_of(src)) is None or interpolates(src) or own_returns(tree) or given.lone_main(tree):
        return False
    from . import plain
    found = plain.check(src, path)
    FOUND[:] = found or []
    return found is not None and not any(d.severity == "error" for d in found)


def ast_of(src: str):
    """The tree of a program that is Python, with nothing in it that only Aleron has."""
    try:
        tree = trees.parse(src)
    except (SyntaxError, ValueError):
        return None
    own = given.OTHER.keys() - BUILTINS.keys() | {"__file__"}
    for n in trees.walk(tree):
        if isinstance(n, ast.Name):
            if not isinstance(n.ctx, ast.Load):
                own.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            own.add(n.name)
        elif isinstance(n, ast.arg):
            own.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            own |= {(a.asname or a.name).split(".")[0] for a in n.names}
    if any(isinstance(n, ast.Name) and n.id not in own and not hasattr(builtins, n.id) for n in trees.walk(tree)):
        return None                             # it calls something that only Aleron has
    return tree


def own_returns(tree) -> bool:
    """Does the program use what a function gives without a `return`, as only Aleron has it?"""
    statements = {id(n.value) for n in trees.walk(tree) if isinstance(n, ast.Expr)}
    used = {n.func.id if isinstance(n.func, ast.Name) else n.func.attr for n in trees.walk(tree)
            if isinstance(n, ast.Call) and id(n) not in statements and isinstance(n.func, (ast.Name, ast.Attribute))}

    def gives(s) -> bool:
        if isinstance(s, ast.If):
            return gives(s.body[-1]) or bool(s.orelse) and gives(s.orelse[-1])
        return isinstance(s, ast.Expr) and not isinstance(s.value, (ast.Yield, ast.YieldFrom, ast.Await)) and not (
            isinstance(s.value, ast.Constant)) and not (isinstance(s.value, ast.Call) and not (
                isinstance(s.value.func, ast.Name) and s.value.func.id != "print"))

    return any(isinstance(n, ast.FunctionDef) and n.name in used and gives(n.body[-1]) for n in trees.walk(tree))


def interpolates(src: str) -> bool:
    """Does a string without an `f` hold names of the program in braces, as only Aleron reads them: "total={total}"?"""
    if _FSTR.search(src) or ".format" in src or (tree := ast_of(src)) is None:
        return False
    nodes = list(trees.walk(tree))
    names = {n.id for n in nodes if isinstance(n, ast.Name)} | {a.arg for a in nodes if isinstance(a, ast.arg)} | {
        f.name for f in nodes if isinstance(f, (ast.FunctionDef, ast.ClassDef))}
    docs = {id(n.value) for n in nodes if isinstance(n, ast.Expr)}
    for n in nodes:
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            for m in re.finditer(r"\{([^{}:\n]*\w[^{}:\n]*)(?::[^{}\n]*)?\}", n.value):
                try:
                    inside = [x.id for x in trees.walk(ast.parse(m[1].strip(), mode="eval")) if isinstance(x, ast.Name)]
                except (SyntaxError, ValueError):
                    continue
                if inside and names.issuperset(inside):
                    return True
    return False
