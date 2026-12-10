"""What can fail, in Python's spelling: `n = int(text)` is the number, or the end of the program with the error (or
of the `try` around it), as in Python. The failure is a Result only where the program handles it as one:

    n = int(text)?                       match int(text):                  n = int(text)
                                             ok(v): ...                    match n: ...
                                             err(e): ...

Run once on the program, after parsing. In a `fn` nothing changes: there a Result is always a Result.
"""
from __future__ import annotations

from . import ast as A
from .lift import walk

FALLIBLE = {"int", "float", "parse_int", "parse_float", "read_file", "write_file", "read_csv", "load_model",
            "save_model"}


def mark(prog: A.Program) -> None:
    fns = [it for it in prog.items if isinstance(it, A.FnDef) and it.body is not None and getattr(it, "py", False)]
    fns += [n for f in fns for n in walk(f.body, True) if isinstance(n, A.FnDef)]
    mine = {it.name for it in prog.items if isinstance(it, A.FnDef)}
    plain = {"ok", "err"} - mine
    asked = set()               # fns whose callers expect a Result
    for f in fns:
        for n in walk(f.body, True):
            for e in ([n.expr] if isinstance(n, A.Try) and not getattr(n, "need", False) else
                      [n.subject] if isinstance(n, A.Match) else []):
                if isinstance(e, A.Call) and isinstance(e.func, A.Name):
                    asked.add(e.func.name)
    for f in fns:
        results = f.name in asked or any(isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.name in plain
                                         for n in walk(f.body))
        Fn(mine, results).run(f)


class Fn:
    def __init__(self, mine: set, results: bool):
        self.mine, self.results = mine, results

    def run(self, fn: A.FnDef) -> None:
        # a variable that is matched, or has `?` after it, holds a Result
        self.held = set()
        for n in walk(fn.body):
            e = n.expr if isinstance(n, A.Try) else n.subject if isinstance(n, A.Match) else None
            if isinstance(e, A.Name):
                self.held.add(e.name)
        self.fn, self.depth = fn, 0
        self.visit(fn.body, "tail" if self.results else "value")

    def fallible(self, e) -> bool:
        return (isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name in FALLIBLE
                and e.func.name not in self.mine)

    def visit(self, n, ctx: str) -> None:
        """ctx: "value", or "tail": the node's value is what the fn returns, which is a Result."""
        if isinstance(n, A.FnDef):
            return
        if isinstance(n, A.Attempt):
            self.depth += 1
            self.visit(n.body, ctx)
            self.depth -= 1
            for b in (*n.handlers, n.els, n.final):
                self.visit(b, ctx) if b is not None else None
            return
        if isinstance(n, A.Try):
            n.py = True
            if self.depth:
                n.need = True
            self.children(n.expr)
            return
        if isinstance(n, A.Call) and isinstance(n.func, A.Field) and n.func.name == "get" and len(n.args) == 1 \
                and not n.kwargs and ctx == "value":
            n.args.append(A.NoneLit(line=n.line, col=n.col))       # d.get(k): None when k is missing
        if isinstance(n, A.Match):
            self.children(n.subject)
            for a in n.arms:
                self.put(a, "body", ctx)
            return
        if isinstance(n, A.Block):
            for i, s in enumerate(n.stmts):
                self.visit(s, ctx if i == len(n.stmts) - 1 else "value")
            return
        if isinstance(n, A.If):
            self.put(n, "cond", "value")
            for k in ("then", "els"):
                if getattr(n, k) is not None:
                    self.visit(getattr(n, k), ctx)
            return
        if isinstance(n, A.ExprStmt):
            return self.put(n, "expr", ctx)
        if isinstance(n, A.Return):
            return self.children(n, "tail" if self.results else "value")
        if isinstance(n, (A.Let, A.Assign)) and n.name in self.held:
            return self.children(n.value) if isinstance(n.value, A.Call) else self.children(n)
        if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.name in ("ok", "err"):
            return self.children(n)
        self.children(n)

    def put(self, owner, k: str, ctx: str) -> None:
        e = getattr(owner, k)
        self.visit(e, ctx)
        if ctx == "value" and self.fallible(e):
            setattr(owner, k, need(e))

    def children(self, n, ctx: str = "value") -> None:
        if not isinstance(n, A.Node):
            return
        for k, v in vars(n).items():
            if isinstance(v, A.Node):
                self.put(n, k, ctx)
            elif isinstance(v, list):
                for i, x in enumerate(v):
                    self.item(v, i, x)
            elif isinstance(v, dict):
                continue

    def item(self, xs: list, i: int, x) -> None:
        if isinstance(x, A.Node):
            self.visit(x, "value")
            if self.fallible(x):
                xs[i] = need(x)
        elif isinstance(x, tuple):           # (name, expr) of a keyword argument, ("at", expr) of an index
            parts = list(x)
            for j, y in enumerate(parts):
                if isinstance(y, (A.Node, list, tuple)):
                    self.item(parts, j, y)
            xs[i] = tuple(parts)
        elif isinstance(x, list):
            for j, y in enumerate(x):
                self.item(x, j, y)


def need(call) -> A.Try:
    t = A.Try(call, line=call.line, col=call.col)
    t.need = t.py = True
    return t
