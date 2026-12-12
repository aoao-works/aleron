"""`match`, for pyjs.py: as `if`, `elif` and `else`."""
from __future__ import annotations

import ast
import copy

from . import trees

TYPES = {"int", "float", "bool", "str", "list", "tuple", "dict", "set"}


def rewrite(tree, NoJs) -> None:
    """Every `match` of this program becomes `if`s; NoJs if that would not be the same."""
    if not any(isinstance(n, ast.Match) for n in trees.walk(tree)):
        return
    given = {n.name for n in trees.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | {
        n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)} | {
        n.arg for n in trees.walk(tree) if isinstance(n, ast.arg)}
    if given & {"isinstance", "len", "list", "dict", "tuple"}:
        raise NoJs("match")
    Rewrite(tree, NoJs, given).visit(tree)
    ast.fix_missing_locations(tree)


def names(pattern) -> set:
    return {x for n in ast.walk(pattern) for x in (getattr(n, "name", None), getattr(n, "rest", None)) if isinstance(x, str)}


def load(name):
    return ast.Name(name, ast.Load())


def call(f, *args):
    return ast.Call(load(f), list(args), [])


class Rewrite(ast.NodeTransformer):
    def __init__(self, tree, NoJs, given):
        self.NoJs, self.given = NoJs, given
        self.n = 0
        self.scopes = [tree]
        self.classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}

    def no(self):
        raise self.NoJs("match")

    def visit_FunctionDef(self, n):
        self.scopes.append(n)
        self.generic_visit(n)
        self.scopes.pop()
        return n

    def fields(self, c) -> tuple:
        """(what a class has by position, what every object of it has), or NoJs"""
        order, has = [], set()
        for b in c.bases:
            if isinstance(b, ast.Name) and b.id in self.classes and b.id != c.name:
                o, h = self.fields(self.classes[b.id])
                order += o
                has |= h
            elif not (isinstance(b, (ast.Name, ast.Subscript)) and getattr(getattr(b, "value", b), "id", "") in ("ABC", "Protocol", "Generic", "object")):
                self.no()
        made = any("dataclass" in ast.dump(d) for d in c.decorator_list)
        for s in c.body:
            if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and made:
                if "ClassVar" in ast.dump(s.annotation) or "InitVar" in ast.dump(s.annotation) or s.value is not None and "kw_only" in ast.dump(s.value):
                    self.no()
                if s.target.id not in order:
                    order.append(s.target.id)
                has.add(s.target.id)
            elif isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__match_args__" for t in s.targets):
                try:
                    order = list(ast.literal_eval(s.value))
                except ValueError:
                    self.no()
            elif isinstance(s, ast.FunctionDef) and s.name == "__init__":
                me = s.args.args[0].arg if s.args.args else ""
                for x in s.body:
                    for t in x.targets if isinstance(x, ast.Assign) else [x.target] if isinstance(x, ast.AnnAssign) and x.value else ():
                        for a in t.elts if isinstance(t, ast.Tuple) else [t]:
                            if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id == me:
                                has.add(a.attr)
        if any("kw_only" in ast.dump(d) or "match_args" in ast.dump(d) for d in c.decorator_list):
            self.no()
        return order, has

    def test(self, p, at, conds: list, binds: list) -> bool:
        """Adds what must be true of the value `at` (an expression), and what gets a name. False: it never fits."""
        def here():
            return copy.deepcopy(at)
        if isinstance(p, ast.MatchValue):
            conds.append(ast.Compare(here(), [ast.Eq()], [p.value]))
        elif isinstance(p, ast.MatchSingleton):
            conds.append(ast.Compare(here(), [ast.Is()], [ast.Constant(p.value)]))
        elif isinstance(p, ast.MatchAs):
            if p.pattern is not None and not self.test(p.pattern, at, conds, binds):
                return False
            if p.name is not None:
                binds.append((p.name, here()))
        elif isinstance(p, ast.MatchOr):
            ways, bound = [], None
            for q in p.patterns:
                c, b = [], []
                if not self.test(q, at, c, b):
                    continue
                key = sorted((n, ast.dump(e)) for n, e in b)
                if bound is not None and key != bound[0]:
                    self.no()
                bound = (key, b)
                ways.append(ast.BoolOp(ast.And(), c) if len(c) > 1 else c[0] if c else ast.Constant(True))
            if not ways:
                return False
            binds += bound[1]
            conds.append(ast.BoolOp(ast.Or(), ways) if len(ways) > 1 else ways[0])
        elif isinstance(p, ast.MatchSequence):
            star = next((i for i, q in enumerate(p.patterns) if isinstance(q, ast.MatchStar)), None)
            k = len(p.patterns) - (star is not None)
            if isinstance(at, ast.Tuple):
                if star is not None:
                    self.no()
                return len(at.elts) == k and all(self.test(q, e, conds, binds) for q, e in zip(p.patterns, at.elts))
            kind = call("isinstance", here(), ast.Tuple([load("list"), load("tuple")], ast.Load()))
            kind.sequence = True
            conds.append(kind)
            conds.append(ast.Compare(call("len", here()), [ast.Eq() if star is None else ast.GtE()], [ast.Constant(k)]))
            for i, q in enumerate(p.patterns):
                def part(i):
                    return ast.Constant(i) if i >= 0 else ast.UnaryOp(ast.USub(), ast.Constant(-i))
                if i == star:
                    if q.name is not None:
                        end = part(i - k) if i < k else None
                        binds.append((q.name, call("list", ast.Subscript(here(), ast.Slice(ast.Constant(i), end), ast.Load()))))
                    continue
                j = i if star is None or i < star else i - k - 1
                if not self.test(q, ast.Subscript(here(), part(j), ast.Load()), conds, binds):
                    return False
        elif isinstance(p, ast.MatchMapping):
            if p.rest is not None:
                self.no()
            conds.append(call("isinstance", here(), load("dict")))
            for key, q in zip(p.keys, p.patterns):
                if not isinstance(key, ast.Constant):
                    self.no()
                conds.append(ast.Compare(copy.deepcopy(key), [ast.In()], [here()]))
                if not self.test(q, ast.Subscript(here(), copy.deepcopy(key), ast.Load()), conds, binds):
                    return False
        elif isinstance(p, ast.MatchClass):
            if not isinstance(p.cls, ast.Name):
                self.no()
            n = p.cls.id
            conds.append(call("isinstance", here(), load(n)))
            if n in TYPES and n not in self.given:
                if p.kwd_attrs or len(p.patterns) > 1:
                    self.no()
                return all(self.test(q, at, conds, binds) for q in p.patterns)
            if n not in self.classes:
                self.no()
            if not p.patterns and not p.kwd_attrs:
                return True
            order, has = self.fields(self.classes[n])
            if len(p.patterns) > len(order):
                self.no()
            for a, q in [*zip(order, p.patterns), *zip(p.kwd_attrs, p.kwd_patterns)]:
                if a not in has:
                    self.no()
                if not self.test(q, ast.Attribute(here(), a, ast.Load()), conds, binds):
                    return False
        else:
            self.no()
        return True

    def visit_Match(self, s):
        bound = {id(n) for c in s.cases for n in ast.walk(c)}
        for c in s.cases:            # a name that a failed guard leaves behind is read by nothing
            if c.guard is not None and (left := names(c.pattern)):
                for m in ast.walk(self.scopes[-1]):
                    if isinstance(m, ast.Match):
                        for d in m.cases:
                            if left <= names(d.pattern):
                                bound |= {id(n) for n in ast.walk(d)}
                if any(isinstance(n, ast.Name) and n.id in left and isinstance(n.ctx, ast.Load) and id(n) not in bound for n in ast.walk(self.scopes[-1])):
                    self.no()
                if any(left - names(d.pattern) and any(isinstance(n, ast.Name) and n.id in left - names(d.pattern) for n in ast.walk(d)) for d in s.cases):
                    self.no()
        self.generic_visit(s)
        out = []

        def keep(e):
            if isinstance(e, ast.Constant):
                return e
            self.n += 1
            t = f"match${self.n}"
            out.append(ast.copy_location(ast.Assign([ast.Name(t, ast.Store())], e), s))
            return load(t)
        one = s.subject
        if isinstance(one, ast.Tuple) and not any(isinstance(e, ast.Starred) for e in one.elts):
            at = ast.Tuple([keep(e) for e in one.elts], ast.Load())
        else:
            at = keep(one)
        chain: list = []
        for c in reversed(s.cases):
            conds, binds = [], []
            if not self.test(c.pattern, at, conds, binds):
                continue
            if c.guard is not None:
                conds.append(Put(dict(binds), self.no).visit(c.guard))
            body = [ast.copy_location(ast.Assign([ast.Name(n, ast.Store())], e), c.pattern) for n, e in binds] + c.body
            if not conds:
                chain = body
                continue
            test = ast.BoolOp(ast.And(), conds) if len(conds) > 1 else conds[0]
            chain = [ast.copy_location(ast.If(ast.copy_location(test, c.pattern), body, chain), c.pattern)]
        return out + chain or [ast.copy_location(ast.Pass(), s)]


class Put(ast.NodeTransformer):
    """In a guard: where the value is, for the name that it gets after it."""
    def __init__(self, binds, no):
        self.binds, self.no = binds, no

    def visit_Name(self, n):
        if n.id not in self.binds:
            return n
        if not isinstance(n.ctx, ast.Load):
            self.no()
        return ast.copy_location(copy.deepcopy(self.binds[n.id]), n)

    def visit_arg(self, n):
        if n.arg in self.binds:
            self.no()
        return n
