"""A variable that only some branches of a Python program give a value, read where every branch comes together.

    find(tree)  the E0101s

Python has no such rule, and a program may know more than its text says (`if cmd == "pay": who = ...`, later
`if cmd == "pay": send(who)`). So a use counts only where nothing between it and the branches tests anything."""
from __future__ import annotations

import ast

from . import trees
from .diagnostics import Diag

YES, MAYBE = "yes", "maybe"
ENDS = {"exit", "quit", "_exit", "abort"}
FAILS = {"error", "fail", "die", "fatal", "skip", "raise_error", "unimplemented"}        # methods that seldom come back
LEAVES = (ast.Return, ast.Raise, ast.Break, ast.Continue)
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def find(tree) -> list:
    ends = set(ENDS)
    funcs = [n for n in trees.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for f in funcs:                     # a function that never comes back
        last = f.body[-1]
        if isinstance(last, ast.Raise) or isinstance(last, ast.Expr) and called(last.value) in ENDS:
            ends.add(f.name)
    out = []
    for scope in [tree, *funcs]:
        out += Scope(scope, ends).out
    return out


def called(e) -> str | None:
    if isinstance(e, ast.Call):
        return e.func.id if isinstance(e.func, ast.Name) else e.func.attr if isinstance(e.func, ast.Attribute) else None
    return None


class Scope:
    def __init__(self, scope, ends):
        self.ends, self.out, self.told, self.loops, self.why, self.open = ends, [], set(), 0, {}, set()
        self.free = {x for n in trees.walk(scope) if isinstance(n, (ast.Global, ast.Nonlocal)) for x in n.names}
        st = {}
        args = getattr(scope, "args", None)
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if args else ():
            if a:
                st[a.arg] = YES
        self.block(scope.body, st)

    # `st`: name -> YES or MAYBE; a name that is not in it says nothing. A block gives its end's `st`, None if it has none
    def block(self, stmts, st):
        for s in stmts:
            st = self.stmt(s, st)
            if st is None:
                return None
        return st

    def sure(self, st) -> dict:
        return {k: v for k, v in st.items() if v == YES}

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
            for x in ast.iter_child_nodes(e):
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
            elif before.get(k) == MAYBE:
                if not any(g == YES for g in got):       # (another branch that gives a value: the two belong together)
                    out[k] = MAYBE
            elif before.get(k) is None and len(live) == len(ways) and (whole or not self.loops):
                out[k] = MAYBE
                self.why.setdefault(k, (node.lineno, what))
        return out

    def stmt(self, s, st):
        if isinstance(s, LEAVES):
            for x in ast.iter_child_nodes(s):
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
            ways = [w if w is None else {**{k: v for k, v in st.items() if v == MAYBE and k not in w}, **w} for w in ways]
            return self.join(st, ways, s, "if", bool(last.orelse))
        elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            self.read(s.test if isinstance(s, ast.While) else s.iter, st)
            kept, inner = dict(st), dict(st)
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
            return self.block(s.orelse, kept)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            for i in s.items:
                self.read(i.context_expr, st)
                if i.optional_vars is not None:
                    self.gives(i.optional_vars, st)
            end = self.block(s.body, dict(st))
            if any("suppress" in ast.unparse(i.context_expr) for i in s.items):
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
            return self.sure(st)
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
            for x in ast.iter_child_nodes(s):
                self.read(x, st)
            if isinstance(s, ast.Expr) and (called(s.value) in self.ends or called(s.value) in FAILS and isinstance(
                    s.value.func, ast.Attribute)):
                return None
        return st
