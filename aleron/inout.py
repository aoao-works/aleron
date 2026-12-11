"""Functions that change a list, dict or struct they are given, as in Python:

    def add(counts, word):
        counts[word] = counts.get(word, 0) + 1

    counts = {}
    add(counts, "tea")           # counts is now {"tea": 1}

Run once on the program, after `lift` (so a fn that changes a variable from outside it takes it as a parameter too)
and before `scopes.declare`. Only fns in Python's spelling; in a `fn` a parameter keeps the caller's value.

  FnDef.inout    the parameters the fn changes in place, itself or through a fn it calls
  Call.changes   [(parameter, variable)]: the caller's variables that the call changes

Each variable owns its value (own.py), so the only names that see the change are the parameter and the variable
given for it.
"""
from __future__ import annotations

from . import ast as A
from .lift import calls as found, walk


def root(e) -> str | None:
    """The variable of `xs`, `grid[i]`, `p.items`."""
    while isinstance(e, (A.Index, A.Field)):
        e = e.obj
    return e.name if isinstance(e, A.Name) else None


def arguments(call: A.Call, fn: A.FnDef):
    """(parameter name, argument) of a call, as far as they match."""
    names = [p.name for p in fn.params]
    yield from zip(names, call.args)
    yield from ((k, v) for k, v in call.kwargs if k in names)


def rebound(body) -> set:
    """Names given a new value (`xs = ...`, `n += 1`): from there on they are the fn's own."""
    out = set()
    for n in walk(body):
        if isinstance(n, A.Assign) and getattr(n, "rebind", None):
            out.add(n.name)
        elif isinstance(n, A.LetTuple):
            out.update(n.names)
    return out


def mark(prog: A.Program) -> None:
    every = [it for it in prog.items if isinstance(it, A.FnDef) and it.body is not None]
    fns = {f.name: f for f in every if getattr(f, "py", False) and not getattr(f, "prelude", False)}
    calls, own = {}, {}         # fn -> its calls of such fns, -> its parameters that stay the caller's value
    for f in every:
        calls[f.name] = found(f.body, fns)
        if f.name in fns:
            own[f.name] = {p.name for p in f.params} - rebound(f.body)
            f.inout = {n.name for n in walk(f.body) if isinstance(n, (A.Assign, A.AssignAt))} & own[f.name]
    again = True
    while again:
        again = False
        for f in fns.values():
            for c in calls[f.name]:
                g = fns[c.func.name]
                more = {root(a) for p, a in arguments(c, g) if p in g.inout} & own[f.name]
                if more - f.inout:
                    f.inout |= more
                    again = True
    for f in every:
        for c in calls[f.name]:
            g = fns[c.func.name]
            c.changes = [(p, root(a)) for p, a in arguments(c, g) if p in g.inout and root(a) is not None]


def changed(body) -> set:
    """The variables that the calls in this body change."""
    return {v for n in walk(body) if isinstance(n, A.Call) for _, v in getattr(n, "changes", ())}
