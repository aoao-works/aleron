"""A variable that only some branches of a Python program give a value, read where every branch comes together.

    find(tree)  the E0101s

Python has no such rule, and a program may know more than its text says (`if cmd == "pay": who = ...`, later
`if cmd == "pay": send(who)`). So a use counts only where nothing between it and the branches tests anything."""
from __future__ import annotations

import ast
import builtins
import collections
import io

from . import trees
from .diagnostics import Diag

YES, MAYBE, FREE = "yes", "maybe", "who knows"
ENDS = {"exit", "quit", "_exit", "abort"}
FAILS = {"error", "fail", "die", "fatal", "skip", "raise_error", "unimplemented"}        # methods that seldom come back
LEAVES = (ast.Return, ast.Raise, ast.Break, ast.Continue)
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def find(tree) -> list:
    ends = set(ENDS)
    funcs = [n for n in trees.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for f in funcs:                     # a function that never comes back
        last = f.body[-1]
        if isinstance(last, ast.Raise) or f.returns is not None and trees.text(f.returns).split(".")[-1] in ("NoReturn", "Never") or isinstance(last, ast.Expr) and called(last.value) in ENDS:
            ends.add(f.name)
    out = []
    dynamic = any(isinstance(n, ast.Name) and n.id in ("exec", "globals", "locals", "vars", "NameError", "UnboundLocalError") or
                  isinstance(n, ast.ImportFrom) and n.names[0].name == "*" for n in trees.walk(tree))
    shared = {x for n in trees.walk(tree) if isinstance(n, ast.Global) for x in n.names}
    if any(isinstance(n, ast.ImportFrom) and n.names[0].name == "*" for n in trees.walk(tree)):
        return out
    for scope in [tree, *funcs]:
        mine = Scope(scope, ends, {f.name for f in funcs}).out
        if not dynamic:
            mine += [d for d in early(scope, shared | set(dir(builtins)) if scope is tree else set()) if d.line not in {m.line for m in mine}]
        out += mine
    asked = {f"`{n.id}` may" for t in trees.walk(tree) if isinstance(t, ast.Try) and any(h.type is not None and "NameError" in trees.text(h.type)
             for h in t.handlers) for s in t.body for n in trees.walk(s) if isinstance(n, ast.Name)}
    asked |= {f"`{n.left.value}` may" for n in trees.walk(tree) if isinstance(n, ast.Compare) and isinstance(n.left, ast.Constant) and isinstance(
        n.comparators[0], ast.Call) and called(n.comparators[0]) in ("globals", "locals", "vars", "dir")}
    return [d for d in out if not any(d.msg.startswith(a) for a in asked)]


def early(scope, skip) -> list:
    """Names that are read before anything gives them a value: all that does comes after, in the same block."""
    skip = set(skip)
    a = getattr(scope, "args", None)
    for x in (*a.args, *a.posonlyargs, *a.kwonlyargs, a.vararg, a.kwarg) if a else ():
        if x:
            skip.add(x.arg)
    first, last = {}, {}

    def bind(name, n):
        at = (n.lineno, n.col_offset)
        first[name], last[name] = min(first.get(name, at), at), max(last.get(name, at), at)

    todo = list(scope.body)
    while todo:
        n = todo.pop()
        if isinstance(n, DEFS):
            bind(n.name, n)
            todo += n.decorator_list
            continue
        if isinstance(n, ast.Lambda):
            continue
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for x in trees.walk(n):
                if isinstance(x, ast.NamedExpr):
                    skip.add(x.target.id)
            continue
        if isinstance(n, ast.NamedExpr):
            skip.add(n.target.id)
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            bind(n.id, n)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for x in n.names:
                bind((x.asname or x.name).split(".")[0], n)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            skip.update(n.names)
        else:
            for f in ("name", "rest"):
                if isinstance(getattr(n, f, None), str):
                    skip.add(getattr(n, f))
        todo += trees.children(n)
    out: list = []

    def reads(e):
        """What is read in any case."""
        if isinstance(e, ast.Name):
            if isinstance(e.ctx, ast.Load):
                yield e
        elif isinstance(e, ast.Lambda):
            return
        elif isinstance(e, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            yield from reads(e.generators[0].iter)
        elif isinstance(e, ast.IfExp):
            yield from reads(e.test)
        elif isinstance(e, ast.BoolOp):
            yield from reads(e.values[0])
        elif isinstance(e, ast.Compare):
            yield from reads(e.left)
            yield from reads(e.comparators[0])
        else:
            for x in trees.children(e):
                yield from reads(x)

    def block(stmts):
        if not stmts:
            return
        end = (stmts[-1].end_lineno or 0, stmts[-1].end_col_offset or 0)
        for s in stmts:
            if isinstance(s, (*DEFS, ast.Try, getattr(ast, "TryStar", ast.Try), ast.Match)):
                if not isinstance(s, DEFS):
                    for f in ("body", "orelse", "finalbody"):
                        if getattr(s, f, None):
                            block(getattr(s, f))
                    for h in (*getattr(s, "handlers", ()), *getattr(s, "cases", ())):
                        block(h.body)
                continue
            if isinstance(s, (ast.If, ast.While)):
                got = [s.test]
            elif isinstance(s, (ast.For, ast.AsyncFor)):
                got = [s.iter]
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                got = [s.items[0].context_expr]
            elif isinstance(s, ast.AugAssign):
                got = [s.value, *([ast.copy_location(ast.Name(s.target.id, ast.Load()), s.target)] if isinstance(s.target, ast.Name) else [s.target])]
            elif isinstance(s, (ast.Delete, ast.Global, ast.Nonlocal)):
                got = []
            elif isinstance(s, ast.AnnAssign):          # (nobody reads the type)
                got = [s.value] if s.value is not None else []
            else:
                got = [s]
            for e in got:
                for n in reads(e):
                    if n.id in first and n.id not in skip and first[n.id] >= (s.lineno, s.col_offset) and last[n.id] <= end:
                        skip.add(n.id)
                        out.append(Diag("E0101", f"`{n.id}` has no value yet", n.lineno, n.col_offset + 1,
                                        fix="give it a value before"))
            for f in ("body", "orelse"):
                if isinstance(getattr(s, f, None), list) and getattr(s, f):
                    block(getattr(s, f))

    block(scope.body)
    return out


def args_of(scope):
    return getattr(scope, "args", None)


def called(e) -> str | None:
    if isinstance(e, ast.Call):
        return e.func.id if isinstance(e.func, ast.Name) else e.func.attr if isinstance(e.func, ast.Attribute) else None
    return None


class Scope:
    def __init__(self, scope, ends, mine):
        self.mine = mine                        # the functions of the file
        self.ends, self.out, self.told, self.loops, self.why, self.open = ends, [], set(), 0, {}, set()
        self.free = {x for n in trees.walk(scope) if isinstance(n, (ast.Global, ast.Nonlocal)) for x in n.names} | {
            n.target.id for n in trees.walk(scope) if isinstance(n, ast.NamedExpr)}
        if not args_of(scope):                  # (a builtin has a value already)
            self.free |= set(dir(builtins))
        st = {}
        args = getattr(scope, "args", None)
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if args else ():
            if a:
                st[a.arg] = YES
        self.block(scope.body, st)

    def strange(self, e) -> bool:
        """A call of something that is written elsewhere, and may not come back: usage()"""
        if not isinstance(e, ast.Call):
            return False
        name = called(e)
        if name is None or name in self.mine:
            return False
        if isinstance(e.func, ast.Name):
            return not hasattr(builtins, name)
        return not any(hasattr(t, name) for t in (list, dict, set, str, io.TextIOWrapper, collections.deque))

    # `st`: name -> YES, MAYBE or FREE (nobody can say); a name that is not in it says nothing. A block gives its end's `st`, None if it has none
    def block(self, stmts, st):
        for s in stmts:
            st = self.stmt(s, st)
            if st is None:
                return None
        return st

    def sure(self, st) -> dict:
        return {k: v for k, v in st.items() if v != MAYBE}

    def gives(self, target, st) -> None:
        for n in trees.walk(target):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                st[n.id] = YES

    def read(self, e, st) -> None:
        if e is None or isinstance(e, ast.Lambda):
            return
        if isinstance(e, ast.Name):
            if isinstance(e.ctx, ast.Load) and st.get(e.id) == MAYBE and e.id not in self.told and e.id not in self.free:
                self.told.add(e.id)
                line, what = self.why[e.id]
                self.out.append(Diag("E0101", f"`{e.id}` may have no value here: the `{what}` of line {line} gives it one in some "
                                              "cases only", e.lineno, e.col_offset + 1,
                                     fix="give it a value before, or in every branch"))
            return
        if isinstance(e, ast.NamedExpr):
            self.read(e.value, st)
            st[e.target.id] = YES
        elif isinstance(e, ast.IfExp):
            self.read(e.test, st)
            self.read(e.body, self.sure(st))
            self.read(e.orelse, self.sure(st))
        elif isinstance(e, ast.BoolOp):
            self.read(e.values[0], st)
            for v in e.values[1:]:
                self.read(v, self.sure(st))
        elif isinstance(e, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.read(e.generators[0].iter, st)
        else:
            for x in trees.children(e):
                self.read(x, st)

    def join(self, before, ways, node, what, whole=True):
        """What holds after the branches `ways`; `whole`: one of them is always taken."""
        live = [w for w in ways if w is not None]
        if not live:
            return None
        if len(live) < len(ways):               # what comes next runs only in some cases
            before = self.sure(before)
            live = [self.sure(w) if len(live) == 1 else w for w in live]
        out = {}
        for k in dict.fromkeys(k for w in live for k in w):
            got = [w.get(k) for w in live]
            if all(g == YES for g in got):
                out[k] = YES
            elif before.get(k) == MAYBE:        # (another branch that gives a value: the two belong together)
                out[k] = FREE if YES in got else MAYBE
            elif before.get(k) is None and FREE not in got and len(live) == len(ways) and (whole or not self.loops):
                out[k] = MAYBE
                self.why.setdefault(k, (node.lineno, what))
            else:
                out[k] = FREE
        return out

    def stmt(self, s, st):
        if isinstance(s, LEAVES):
            for x in trees.children(s):
                self.read(x, st)
            return None
        if isinstance(s, DEFS):
            for x in s.decorator_list:
                self.read(x, st)
            st[s.name] = YES
        elif isinstance(s, (ast.Import, ast.ImportFrom)):
            for a in s.names:
                st[(a.asname or a.name).split(".")[0]] = YES
        elif isinstance(s, ast.If):
            self.read(s.test, st)
            last = s
            while len(last.orelse) == 1 and isinstance(last.orelse[0], ast.If):
                last = last.orelse[0]
            if last is not s and not last.orelse:       # `if ... elif ...`: one of them is taken, as far as one can see
                self.open.add(last)
            if s in self.open:
                return self.block(s.body, self.sure(st)) or self.sure(st)
            ways = [self.block(b, self.sure(st)) for b in (s.body, s.orelse)]
            for w, b in zip(ways, (s.body, s.orelse)):
                if w is not None and b and isinstance(b[-1], ast.Expr) and self.strange(b[-1].value):
                    for k in {k for x in ways if x for k in x}:
                        w.setdefault(k, FREE)
            ways = [w if w is None else {**{k: v for k, v in st.items() if v == MAYBE and k not in w}, **w} for w in ways]
            return self.join(st, ways, s, "if", bool(last.orelse))
        elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            self.read(s.test if isinstance(s, ast.While) else s.iter, st)
            kept, inner = dict(st), dict(st) if isinstance(s, ast.While) and isinstance(s.test, ast.Constant) else self.sure(st)
            if not isinstance(s, ast.While):
                self.gives(s.target, inner)
            changed = {n.id for b in s.body for n in trees.walk(b) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
            for k in changed:                   # (it may come from the last time through)
                if inner.get(k) == MAYBE:
                    del inner[k]
                    kept.pop(k, None)
            self.loops += 1
            self.block(s.body, inner)
            self.loops -= 1
            forever = isinstance(s, ast.While) and isinstance(s.test, ast.Constant) and s.test.value
            if forever and not any(isinstance(n, ast.Break) for b in s.body for n in trees.walk(b)):
                return None
            if not isinstance(s, ast.While):
                changed |= {n.id for n in trees.walk(s.target) if isinstance(n, ast.Name)}
            for k in changed:                   # the loop may have given it a value
                if st.get(k) != MAYBE:
                    kept.setdefault(k, FREE)
            return self.block(s.orelse, kept)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            for i in s.items:
                self.read(i.context_expr, st)
                if i.optional_vars is not None:
                    self.gives(i.optional_vars, st)
            end = self.block(s.body, dict(st))
            if any("suppress" in trees.text(i.context_expr.func if isinstance(i.context_expr, ast.Call) else i.context_expr) for i in s.items):
                return st
            return end
        elif isinstance(s, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            start = dict(st)
            end = self.block(s.body, dict(st))
            if end is not None:
                end = self.block(s.orelse, end)
            ways = [end]
            for h in s.handlers:
                w = self.sure(start)
                if h.name:
                    w[h.name] = YES
                w = self.block(h.body, w)
                if w is not None and h.name:
                    w.pop(h.name, None)
                ways.append(w)
            out = end if all(w is None for w in ways[1:]) else self.join(start, ways, s, "try")
            return out if not s.finalbody else self.block(s.finalbody, self.sure(start) if out is None else out) and out
        elif isinstance(s, ast.Match):
            self.read(s.subject, st)
            ways, whole = [], False
            for c in s.cases:
                w = self.sure(st)
                for n in trees.walk(c.pattern):
                    if getattr(n, "name", None):
                        w[n.name] = YES
                    if getattr(n, "rest", None):
                        w[n.rest] = YES
                whole |= isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None and c.guard is None
                ways.append(self.block(c.body, w))
            if whole:
                return self.join(st, ways, s, "match")
            return self.sure(st)
        elif isinstance(s, ast.Assert):
            return None if isinstance(s.test, ast.Constant) and not s.test.value else self.sure(st)
        elif isinstance(s, ast.Delete):
            for t in s.targets:
                if isinstance(t, ast.Name):
                    st.pop(t.id, None)
        elif isinstance(s, ast.AugAssign):
            self.read(s.value, st)
            if isinstance(s.target, ast.Name):
                self.read(ast.copy_location(ast.Name(s.target.id, ast.Load()), s.target), st)
            else:
                self.read(s.target, st)
        elif isinstance(s, (ast.Assign, ast.AnnAssign)):
            self.read(s.value, st)
            for t in s.targets if isinstance(s, ast.Assign) else [s.target]:
                self.read(t, st)
                if s.value is not None:
                    self.gives(t, st)
        else:
            for x in trees.children(s):
                self.read(x, st)
            if isinstance(s, ast.Expr) and (called(s.value) in self.ends or called(s.value) in FAILS and isinstance(
                    s.value.func, ast.Attribute)):
                return None
        return st
