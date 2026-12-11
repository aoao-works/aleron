"""Specialize Python functions on their optional (None-default) parameters, before translation to Aleron.

Aleron has no null. A parameter `eval_x=None` that some calls pass and others leave out becomes two functions:
one with the parameter (where `eval_x is not None` is True) and one without it (where it is False), and each
call names the one it needs. `if` / conditional expressions whose test becomes a constant keep one branch.
"""
from __future__ import annotations

import ast
import copy

from . import trees


def _is_none(e) -> bool:
    return isinstance(e, ast.Constant) and e.value is None


class _Fold(ast.NodeTransformer):
    """`p is None` / `p is not None` for the parameters in `absent` (None) and `present` (a value) -> constants;
    then constant `if`, `x if c else y`, `and` / `or` / `not`."""

    def __init__(self, absent: set, present: set):
        self.absent, self.present = absent, present

    def visit_Compare(self, e):
        self.generic_visit(e)
        if (len(e.ops) == 1 and isinstance(e.ops[0], (ast.Is, ast.IsNot, ast.Eq, ast.NotEq))
                and isinstance(e.left, ast.Name) and _is_none(e.comparators[0])):
            n = e.left.id
            if n in self.absent or n in self.present:
                none = n in self.absent
                val = none if isinstance(e.ops[0], (ast.Is, ast.Eq)) else not none
                return ast.copy_location(ast.Constant(val), e)
        return e

    def visit_BoolOp(self, e):
        self.generic_visit(e)
        is_and = isinstance(e.op, ast.And)
        vals = []
        for v in e.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, bool):
                if v.value != is_and:          # False in `and`, True in `or`: decides
                    return ast.copy_location(ast.Constant(v.value), e)
                continue                        # True in `and`, False in `or`: drop
            vals.append(v)
        if not vals:
            return ast.copy_location(ast.Constant(is_and), e)
        if len(vals) == 1:
            return vals[0]
        e.values = vals
        return e

    def visit_UnaryOp(self, e):
        self.generic_visit(e)
        if isinstance(e.op, ast.Not) and isinstance(e.operand, ast.Constant) and isinstance(e.operand.value, bool):
            return ast.copy_location(ast.Constant(not e.operand.value), e)
        return e

    def visit_IfExp(self, e):
        self.generic_visit(e)
        if isinstance(e.test, ast.Constant) and isinstance(e.test.value, bool):
            return e.body if e.test.value else e.orelse
        return e

    def visit_If(self, st):
        self.generic_visit(st)
        if isinstance(st.test, ast.Constant) and isinstance(st.test.value, bool):
            return (st.body if st.test.value else st.orelse) or [ast.copy_location(ast.Pass(), st)]
        return st


def _supplied(fn: ast.FunctionDef, call: ast.Call, opt: list) -> tuple | None:
    """Which optional parameters this call passes a value for (None as a value counts as left out)."""
    names = [a.arg for a in fn.args.args]
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return None
    got = {}
    for i, a in enumerate(call.args):
        if i < len(names):
            got[names[i]] = a
    for k in call.keywords:
        got[k.arg] = k.value
    return tuple(p for p in opt if p in got and not _is_none(got[p]))


def specialize(tree: ast.Module) -> dict:
    """Rewrite `tree` in place; returns {variant name: python name} for messages."""
    fns = {d.name: d for d in tree.body if isinstance(d, ast.FunctionDef)}
    renamed: dict = {}
    for name, fn in list(fns.items()):
        args = fn.args
        if args.vararg or args.kwarg or args.kwonlyargs:
            continue
        names = [a.arg for a in args.args]
        defaults = dict(zip(names[len(names) - len(args.defaults):], args.defaults))
        opt = [p for p in names if p in defaults and _is_none(defaults[p])]
        if not opt:
            continue
        calls = [c for c in trees.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == name]
        if not calls:
            continue
        sets = [_supplied(fn, c, opt) for c in calls]
        if any(s is None for s in sets):
            continue
        variants = {}
        for s in sets:
            if s not in variants:
                variants[s] = name if not variants else f"{name}_{len(variants) + 1}"
        new_defs = []
        for s, vname in variants.items():
            absent = [p for p in opt if p not in s]
            d = copy.deepcopy(fn)
            d.name = vname
            # the parameters this variant has; defaults stay trailing (a received optional one keeps its unused None)
            d.args.defaults = [defaults[a.arg] for a in d.args.args if a.arg not in absent and a.arg in defaults]
            d.args.args = [a for a in d.args.args if a.arg not in absent]
            _Fold(set(absent), set(s)).visit(d)
            ast.fix_missing_locations(d)
            new_defs.append(d)
            if vname != name:
                renamed[vname] = name
        for c, s in zip(calls, sets):
            c.func = ast.copy_location(ast.Name(variants[s], ast.Load()), c.func)
            absent = {p for p in opt if p not in s}
            idx = {p: i for i, p in enumerate(names)}
            c.args = [a for i, a in enumerate(c.args) if i >= len(names) or names[i] not in absent]
            c.keywords = [k for k in c.keywords if k.arg not in absent]
        at = tree.body.index(fn)
        tree.body[at:at + 1] = new_defs
    return renamed


class _FoldConst(ast.NodeTransformer):
    """`if True: a else: b` -> a; `x if False else y` -> y; statements after a `return` in the same block go."""
    def fold(self, stmts):
        out = []
        for st in stmts:
            st = self.visit(st)
            for s in st if isinstance(st, list) else [st]:
                out.append(s)
                if isinstance(s, ast.Return):
                    return out
        return out

    def generic_visit(self, node):
        for field in ("body", "orelse", "finalbody"):
            if isinstance(getattr(node, field, None), list) and getattr(node, field) \
                    and isinstance(getattr(node, field)[0], ast.stmt):
                setattr(node, field, self.fold(getattr(node, field)))
        for field, val in ast.iter_fields(node):
            if isinstance(val, ast.AST):
                setattr(node, field, self.visit(val))
        return node

    @staticmethod
    def const(t):
        if isinstance(t, ast.Constant) and isinstance(t.value, bool):
            return t.value
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not) and isinstance(t.operand, ast.Constant) \
                and isinstance(t.operand.value, bool):
            return not t.operand.value
        return None

    def visit_If(self, st):
        c = self.const(st.test)
        if c is None:
            return self.generic_visit(st)
        return self.fold(st.body if c else st.orelse) or [ast.copy_location(ast.Pass(), st)]

    def visit_IfExp(self, e):
        c = self.const(e.test)
        if c is None:
            return self.generic_visit(e)
        return self.visit(e.body if c else e.orelse)


def drop_none_parts(tree: ast.Module) -> list:
    """`return x, y` where y is always None (load(name) of unlabeled rows, after specialize_flags) and every
    caller drops that part (`U, _ = load(p)`, or `d = load(p); U, _ = d`): the function returns x alone."""
    done = []
    for fn in [d for d in tree.body if isinstance(d, ast.FunctionDef)]:
        rets = [n for n in trees.walk(fn) if isinstance(n, ast.Return)]
        if not rets or not all(isinstance(r.value, ast.Tuple) for r in rets):
            continue
        k = {len(r.value.elts) for r in rets}
        if len(k) != 1:
            continue
        k = k.pop()
        nones = {n.targets[0].id for n in trees.walk(fn) if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name) and _is_none(n.value)}
        stored = [n.id for n in trees.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        nones = {x for x in nones if stored.count(x) == 1}

        def none_at(i):
            return all(_is_none(r.value.elts[i]) or isinstance(r.value.elts[i], ast.Name) and r.value.elts[i].id in nones
                       for r in rets)
        drop = [i for i in range(k) if none_at(i)]
        if not drop or len(drop) == k:
            continue
        calls = [c for c in trees.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                 and c.func.id == fn.name]
        uses = [n for n in trees.walk(tree) if isinstance(n, ast.Name) and n.id == fn.name]
        if not calls or len(uses) != len(calls):
            continue
        parent = {}
        for n in trees.walk(tree):
            for c in ast.iter_child_nodes(n):
                parent[id(c)] = n
        unpacks, ok = [], True
        for c in calls:
            a = parent.get(id(c))
            if not (isinstance(a, ast.Assign) and len(a.targets) == 1 and a.value is c):
                ok = False
                break
            t = a.targets[0]
            if isinstance(t, ast.Tuple):
                unpacks.append(t)
            elif isinstance(t, ast.Name):       # d = load(p) ... U, _ = d
                loads = [n for n in trees.walk(tree) if isinstance(n, ast.Name) and n.id == t.id]
                for n in loads:
                    if n is t:
                        continue
                    b = parent.get(id(n))
                    if isinstance(b, ast.Assign) and b.value is n and len(b.targets) == 1 \
                            and isinstance(b.targets[0], ast.Tuple):
                        unpacks.append(b.targets[0])
                    else:
                        ok = False
            else:
                ok = False
        if not ok or not all(len(t.elts) == k and all(isinstance(t.elts[i], ast.Name) and t.elts[i].id == "_"
                                                        for i in drop) for t in unpacks):
            continue
        keep = [i for i in range(k) if i not in drop]
        for r in rets:
            elts = [r.value.elts[i] for i in keep]
            r.value = elts[0] if len(elts) == 1 else ast.copy_location(ast.Tuple(elts, ast.Load()), r.value)
        for t in unpacks:
            elts = [t.elts[i] for i in keep]
            new = elts[0] if len(elts) == 1 else ast.copy_location(ast.Tuple(elts, ast.Store()), t)
            a = parent[id(t)]
            a.targets = [new]
        done.append(fn.name)
    for fn in [d for d in tree.body if isinstance(d, ast.FunctionDef) and d.name in done]:
        refs = [n.id for n in trees.walk(fn) if isinstance(n, ast.Name)]
        for owner in [n for n in trees.walk(fn) if isinstance(getattr(n, "body", None), list)]:
            for field in ("body", "orelse"):
                stmts = getattr(owner, field, None)
                if isinstance(stmts, list):    # labels = [] / y = None that nothing reads any more
                    keep = [b for b in stmts if not (
                        isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name)
                        and refs.count(b.targets[0].id) == 1
                        and (_is_none(b.value) or isinstance(b.value, ast.List) and not b.value.elts))]
                    if len(keep) != len(stmts):
                        setattr(owner, field, keep or ([ast.copy_location(ast.Pass(), owner)] if field == "body" else []))
    ast.fix_missing_locations(tree)
    return done


def specialize_flags(tree: ast.Module) -> dict:
    """A parameter that every call passes as True or False (to_tensors(arr, False) / to_tensors(arr, True)) and
    that the function only tests (`if with_label:`): one copy per value, with those ifs decided. The copies can
    then return different things (x, y / x) as Python does."""
    renamed = {}
    for c in list(trees.walk(tree)):        # load("train.csv", "train.csv" != "unlabeled.csv") once unrolled
        for field, v in ast.iter_fields(c):
            vals = v if isinstance(v, list) else [v]
            for j, e in enumerate(vals):
                if isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], (ast.Eq, ast.NotEq)) \
                        and isinstance(e.left, ast.Constant) and isinstance(e.left.value, str) \
                        and isinstance(e.comparators[0], ast.Constant) and isinstance(e.comparators[0].value, str):
                    same = e.left.value == e.comparators[0].value
                    k = ast.copy_location(ast.Constant(same if isinstance(e.ops[0], ast.Eq) else not same), e)
                    if isinstance(v, list):
                        v[j] = k
                    else:
                        setattr(c, field, k)
    for fn in [d for d in tree.body if isinstance(d, ast.FunctionDef)]:
        a = fn.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
            continue
        names = [x.arg for x in a.args]
        defaults = dict(zip(names[len(names) - len(a.defaults):], a.defaults))
        calls = [c for c in trees.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == fn.name]
        uses = [n for n in trees.walk(tree) if isinstance(n, ast.Name) and n.id == fn.name]
        if not calls or len(uses) != len(calls) or any(any(isinstance(x, ast.Starred) for x in c.args)
                                                        or any(k.arg is None for k in c.keywords) for c in calls):
            continue

        def value(c, i, p):
            v = c.args[i] if i < len(c.args) else next((k.value for k in c.keywords if k.arg == p), defaults.get(p))
            return v.value if isinstance(v, ast.Constant) and isinstance(v.value, bool) else None

        def only_tested(p):
            tests = set()
            for n in trees.walk(fn):
                if isinstance(n, (ast.If, ast.IfExp)):
                    t = n.test.operand if isinstance(n.test, ast.UnaryOp) and isinstance(n.test.op, ast.Not) else n.test
                    if isinstance(t, ast.Name) and t.id == p:
                        tests.add(id(t))
            refs = [n for n in trees.walk(fn) if isinstance(n, ast.Name) and n.id == p]
            return refs and all(id(n) in tests for n in refs)
        flags = [(i, p) for i, p in enumerate(names)
                 if all(value(c, i, p) is not None for c in calls) and only_tested(p)]
        if not flags:
            continue
        keys = [tuple(value(c, i, p) for i, p in flags) for c in calls]
        variants = {}
        for k in keys:
            if k not in variants:
                variants[k] = fn.name if not variants else f"{fn.name}_{len(variants) + 1}"
        drop = {p for _, p in flags}
        new_defs = []
        for k, vname in variants.items():
            d = copy.deepcopy(fn)
            d.name = vname
            d.args.defaults = [defaults[x.arg] for x in d.args.args if x.arg not in drop and x.arg in defaults]
            d.args.args = [x for x in d.args.args if x.arg not in drop]
            d = _Rename({}, {p: ast.Constant(v) for (_, p), v in zip(flags, k)}).visit(d)
            d.body = _FoldConst().fold(d.body)
            ast.fix_missing_locations(d)
            new_defs.append(d)
            if vname != fn.name:
                renamed[vname] = fn.name
        for c, k in zip(calls, keys):
            c.func = ast.copy_location(ast.Name(variants[k], ast.Load()), c.func)
            c.args = [x for i, x in enumerate(c.args) if i >= len(names) or names[i] not in drop]
            c.keywords = [kw for kw in c.keywords if kw.arg not in drop]
        at = tree.body.index(fn)
        tree.body[at:at + 1] = new_defs
    ast.fix_missing_locations(tree)
    return renamed


class _Inline(ast.NodeTransformer):
    def __init__(self, names: set):
        self.names = names

    def visit_Call(self, c):
        self.generic_visit(c)
        if isinstance(c.func, ast.Name) and c.func.id in self.names and len(c.args) == 1 and not c.keywords:
            return c.args[0]
        return c


def drop_path_helpers(tree: ast.Module) -> list:
    """A helper that only finds a file (`def find_file(name): ... os.path.join(d, name) ... return p`) is the file
    name itself in Aleron (read_csv opens it relative to where the program runs)."""
    helpers = []
    for d in list(tree.body):
        if not (isinstance(d, ast.FunctionDef) and len(d.args.args) == 1 and not d.args.defaults):
            continue
        p = d.args.args[0].arg
        dotted = [ast.unparse(n) for n in trees.walk(d) if isinstance(n, ast.Attribute)]
        uses_os = any(s.startswith(("os.path", "os.getcwd", "pathlib", "Path")) for s in dotted)
        other = any(s.startswith(("torch", "np", "numpy", "nn", "F.", "csv")) for s in dotted)
        joins = any(isinstance(n, ast.Call) and ast.unparse(n.func) in ("os.path.join", "Path") and any(
            isinstance(a, ast.Name) and a.id == p for a in n.args) for n in trees.walk(d))
        if uses_os and joins and not other and not any(isinstance(n, (ast.With, ast.Global)) for n in trees.walk(d)):
            helpers.append(d.name)
            tree.body.remove(d)
    if helpers:
        _Inline(set(helpers)).visit(tree)
        ast.fix_missing_locations(tree)
    return helpers


def _key_name(d: str, key: str) -> str:
    import re as _re
    return d + "_" + (_re.sub(r"\W+", "_", key.rsplit(".", 1)[0]).strip("_") or "x")


class _Subst(ast.NodeTransformer):
    def __init__(self, name: str, value: str):
        self.name, self.value = name, value

    def visit_Name(self, n):
        if n.id == self.name and isinstance(n.ctx, ast.Load):
            return ast.copy_location(ast.Constant(self.value), n)
        return n


class _Rename(ast.NodeTransformer):
    """Names by a mapping: a name -> another name, or -> an expression (loads only)."""
    def __init__(self, names: dict, exprs: dict):
        self.names, self.exprs = names, exprs

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Load) and n.id in self.exprs:
            return ast.copy_location(copy.deepcopy(self.exprs[n.id]), n)
        if n.id in self.names:
            return ast.copy_location(ast.Name(self.names[n.id], n.ctx), n)
        return n


def split_nested_unpacking(tree: ast.Module) -> int:
    """(xtr, ytr), (xva, yva) = load("train.csv"), load("val.csv")  ->  xtr, ytr = load("train.csv");
    xva, yva = load("val.csv"), when the values do not read any of the names assigned."""
    count = 0
    for node in list(trees.walk(tree)):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            out = []
            for st in body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Tuple) \
                        and isinstance(st.value, ast.Tuple) and len(st.targets[0].elts) == len(st.value.elts) \
                        and any(isinstance(t, ast.Tuple) for t in st.targets[0].elts):
                    stored = {n.id for n in trees.walk(st.targets[0]) if isinstance(n, ast.Name)}
                    read = {n.id for n in trees.walk(st.value) if isinstance(n, ast.Name)}
                    if not stored & read and not any(isinstance(n, ast.Starred) for n in trees.walk(st.targets[0])):
                        for t, v in zip(st.targets[0].elts, st.value.elts):
                            out.append(ast.copy_location(ast.Assign([t], v), st))
                        count += 1
                        continue
                out.append(st)
            setattr(node, field, out)
    ast.fix_missing_locations(tree)
    return count


def inline_nested_defs(tree: ast.Module) -> list:
    """A function defined inside another one (def split(name): ...; return x, y inside main) and only called as
    a statement (`a, b = split("train.csv")`) is inlined at each call: its locals get a suffix, a constant or
    name argument replaces the parameter, any other argument is bound to the parameter first. Only for a body
    without loops' returns: straight statements, then one final `return`."""
    done = []
    for outer in [n for n in trees.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for g in [b for b in outer.body if isinstance(b, ast.FunctionDef)]:
            a = g.args
            if g.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.defaults or a.posonlyargs:
                continue
            params = [x.arg for x in a.args]
            if not g.body or not isinstance(g.body[-1], ast.Return) or g.body[-1].value is None:
                continue
            inner = [n for b in g.body for n in trees.walk(b)]
            if any(isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom, ast.Nonlocal, ast.Global, ast.FunctionDef,
                                  ast.Lambda, ast.ClassDef)) for b in g.body[:-1] for n in trees.walk(b)):
                continue
            if any(isinstance(n, ast.Name) and n.id == g.name for n in inner):
                continue           # recursive
            uses = [n for b in outer.body if b is not g for n in trees.walk(b) if isinstance(n, ast.Name) and n.id == g.name]
            sites = [b for b in outer.body if isinstance(b, (ast.Assign, ast.Expr)) and isinstance(b.value, ast.Call)
                     and isinstance(b.value.func, ast.Name) and b.value.func.id == g.name]
            if not sites or len(uses) != len(sites) or any(
                    len(b.value.args) != len(params) or b.value.keywords
                    or any(isinstance(x, ast.Starred) for x in b.value.args) for b in sites)                     or any(isinstance(b, ast.Assign) and len(b.targets) != 1 for b in sites):
                continue
            local = {n.id for n in inner if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | set(params)
            outer_names = {n.id for n in trees.walk(outer) if isinstance(n, ast.Name)} - local
            body = []
            k = 0
            for b in outer.body:
                if b is g:
                    continue
                if b not in sites:
                    body.append(b)
                    continue
                k += 1
                ren = {}
                for v in sorted(local):
                    nv = f"{v}_{g.name}{k}"
                    while nv in outer_names:
                        nv += "_"
                    ren[v] = nv
                exprs = {}
                for pname, arg in zip(params, b.value.args):
                    stored = any(isinstance(n, ast.Name) and n.id == pname and isinstance(n.ctx, ast.Store) for n in inner)
                    if not stored and (isinstance(arg, ast.Constant) or isinstance(arg, ast.Name) and arg.id not in local):
                        exprs[pname] = arg
                    else:
                        body.append(ast.copy_location(ast.Assign([ast.Name(ren[pname], ast.Store())], arg), b))
                for st in g.body[:-1]:
                    body.append(ast.copy_location(_Rename(ren, exprs).visit(copy.deepcopy(st)), b))
                ret = _Rename(ren, exprs).visit(copy.deepcopy(g.body[-1].value))
                if isinstance(b, ast.Assign):
                    body.append(ast.copy_location(ast.Assign(b.targets, ret), b))
                else:
                    body.append(ast.copy_location(ast.Expr(ret), b))
            outer.body = body
            done.append(g.name)
    done += _lift_nested_defs(tree)
    ast.fix_missing_locations(tree)
    return done


def _bound(fn: ast.FunctionDef) -> set:
    names = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
    for n in trees.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
    return names


def _lift_nested_defs(tree: ast.Module) -> list:
    """A function defined inside another one and called inside expressions (acc = accuracy(xva, yva)) moves to
    the top level; the outer function's names it reads become extra parameters, passed at each call (a
    closure reads them when it is called, so passing them then is the same)."""
    done = []
    top = {f.name for f in tree.body if isinstance(f, (ast.FunctionDef, ast.ClassDef))}
    for k, outer in enumerate(list(tree.body)):
        if not isinstance(outer, ast.FunctionDef):
            continue
        for g in [b for b in outer.body if isinstance(b, ast.FunctionDef)]:
            a = g.args
            if g.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults or g.name in top:
                continue
            if any(isinstance(n, (ast.Nonlocal, ast.Global, ast.Yield, ast.YieldFrom, ast.FunctionDef, ast.Lambda,
                                  ast.ClassDef)) for b in g.body for n in trees.walk(b)):
                continue
            uses = [n for b in outer.body if b is not g for n in trees.walk(b) if isinstance(n, ast.Name) and n.id == g.name]
            calls = [n for b in outer.body if b is not g for n in trees.walk(b) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == g.name]
            if not calls or len(uses) != len(calls) or any(
                    any(isinstance(x, ast.Starred) for x in c.args) or any(kw.arg is None for kw in c.keywords)
                    for c in calls):
                continue
            own = _bound(g)
            outer_names = _bound(outer) - {g.name}
            free = sorted({n.id for n in trees.walk(g) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                           and n.id not in own and n.id in outer_names})
            g.args.args = g.args.args + [ast.arg(x) for x in free]
            for c in calls:
                if c.keywords:
                    c.keywords = c.keywords + [ast.keyword(x, ast.Name(x, ast.Load())) for x in free]
                else:
                    c.args = c.args + [ast.Name(x, ast.Load()) for x in free]
            outer.body = [b for b in outer.body if b is not g]
            tree.body.insert(tree.body.index(outer), g)
            top.add(g.name)
            done.append(g.name)
    return done


def _str_list(e, consts: dict):
    if isinstance(e, ast.Name) and e.id in consts:
        e = consts[e.id]
    if isinstance(e, (ast.List, ast.Tuple)) and e.elts and all(
            isinstance(x, ast.Constant) and isinstance(x.value, str) for x in e.elts):
        return [x.value for x in e.elts]
    return None


def unroll_file_lists(tree: ast.Module) -> list:
    """arrays = []; for name in ["train.csv", "val.csv"]: ... arrays.append(d)  then  train, val = arrays (or
    arrays[0]): the loop is unrolled and each append is one variable (arrays_0, arrays_1)."""
    notes = []
    consts = {}
    for st in trees.walk(tree):
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) \
                and _str_list(st.value, {}) is not None:
            consts[st.targets[0].id] = st.value
    for owner in [n for n in trees.walk(tree) if isinstance(getattr(n, "body", None), list)]:
        body = owner.body
        for i, st in enumerate(body):
            if not (isinstance(st, ast.For) and isinstance(st.target, ast.Name) and not st.orelse
                    and _str_list(st.iter, consts) is not None):
                continue
            apps = [n for n in trees.walk(st) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "append" and isinstance(n.func.value, ast.Name) and len(n.args) == 1]
            if len(apps) != 1 or not any(isinstance(b, ast.Expr) and b.value is apps[0] for b in st.body):
                continue
            lst = apps[0].func.value.id
            init = next((j for j in range(i - 1, -1, -1) if isinstance(body[j], ast.Assign) and len(body[j].targets) == 1
                         and isinstance(body[j].targets[0], ast.Name) and body[j].targets[0].id == lst), None)
            if init is None or not (isinstance(body[init].value, ast.List) and not body[init].value.elts):
                continue
            keys = _str_list(st.iter, consts)
            # every other use of the list: `a, b = lst` (as many names as files) or lst[k]
            uses = [n for n in trees.walk(owner) if isinstance(n, ast.Name) and n.id == lst]
            unpacks = [n for n in trees.walk(owner) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name)
                       and n.value.id == lst and len(n.targets) == 1 and isinstance(n.targets[0], ast.Tuple)
                       and len(n.targets[0].elts) == len(keys)]
            subs = [n for n in trees.walk(owner) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                    and n.value.id == lst and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, int)
                    and -len(keys) <= n.slice.value < len(keys)]
            if len(uses) != 2 + len(unpacks) + len(subs):     # the `= []` and the append
                continue
            names = [f"{lst}_{k}" for k in range(len(keys))]
            out = []
            for k, key in enumerate(keys):
                for b in st.body:
                    b2 = _Subst(st.target.id, key).visit(copy.deepcopy(b))
                    if isinstance(b2, ast.Expr) and isinstance(b2.value, ast.Call) and isinstance(b2.value.func, ast.Attribute) \
                            and b2.value.func.attr == "append" and isinstance(b2.value.func.value, ast.Name) \
                            and b2.value.func.value.id == lst:
                        b2 = ast.copy_location(ast.Assign([ast.Name(names[k], ast.Store())], b2.value.args[0]), b)
                    out.append(b2)
            for u in unpacks:
                u.value = ast.copy_location(ast.Tuple([ast.Name(x, ast.Load()) for x in names], ast.Load()), u.value)

            class _Sub(ast.NodeTransformer):
                def visit_Subscript(self, n):
                    self.generic_visit(n)
                    if n in subs:
                        return ast.copy_location(ast.Name(names[n.slice.value], ast.Load()), n)
                    return n
            _Sub().visit(owner)
            body[i:i + 1] = out
            body[init] = ast.copy_location(ast.Pass(), body[init])
            notes.append(f"`{lst}` filled in a loop over file names: one variable per file")
            break
    ast.fix_missing_locations(tree)
    return notes


def unroll_file_dicts(tree: ast.Module) -> list:
    """`for name in ["a.csv", "b.csv"]: data[name] = np.loadtxt(name)` and `data = {n: load(n) for n in files}`:
    one variable per file (data_a, data_b); data["a.csv"] reads it. Only for dicts used with literal keys."""
    notes = []
    # module-level and function-level string lists: FILES = ["a.csv", ...]
    consts = {}
    for st in trees.walk(tree):
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) \
                and _str_list(st.value, {}) is not None:
            consts[st.targets[0].id] = st.value
    dicts = set()
    for body_owner in [n for n in trees.walk(tree) if hasattr(n, "body") and isinstance(getattr(n, "body"), list)]:
        for field in ("body", "orelse"):
            stmts = getattr(body_owner, field, None)
            if not isinstance(stmts, list):
                continue
            out = []
            for st in stmts:
                # data = {n: f(n) for n in files}
                if (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                        and isinstance(st.value, ast.DictComp) and len(st.value.generators) == 1
                        and isinstance(st.value.generators[0].target, ast.Name)
                        and not st.value.generators[0].ifs
                        and _str_list(st.value.generators[0].iter, consts) is not None):
                    d, g = st.targets[0].id, st.value.generators[0]
                    for key in _str_list(g.iter, consts):
                        k = ast.copy_location(ast.Constant(key), st)
                        kv = _Subst(g.target.id, key).visit(copy.deepcopy(st.value.key))
                        vv = _Subst(g.target.id, key).visit(copy.deepcopy(st.value.value))
                        tgt = ast.Subscript(ast.Name(d, ast.Load()), kv, ast.Store())
                        out.append(ast.copy_location(ast.Assign([tgt], vv), st))
                    dicts.add(d)
                    continue
                # for name in files: ... data[name] = ...
                if (isinstance(st, ast.For) and isinstance(st.target, ast.Name) and not st.orelse
                        and _str_list(st.iter, consts) is not None
                        and any(isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
                                and isinstance(n.slice, ast.Name) and n.slice.id == st.target.id
                                and isinstance(n.value, ast.Name) for n in trees.walk(st))):
                    for key in _str_list(st.iter, consts):
                        for b in st.body:
                            out.append(_Subst(st.target.id, key).visit(copy.deepcopy(b)))
                    for n in trees.walk(st):
                        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
                            dicts.add(n.value.id)
                    continue
                out.append(st)
            setattr(body_owner, field, out)
    # every use of those dicts must now be d["literal"] (or the `d = {}` start)
    ok = {}

    def scope_of(d):
        """The function that fills `d` (a local dict: a `d` of another function is another variable), else the module."""
        for f in tree.body:
            if isinstance(f, ast.FunctionDef) and any(
                    isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)
                    and n.value.id == d for n in trees.walk(f)) and not any(
                    isinstance(n, ast.Global) and d in n.names for n in trees.walk(f)):
                return f
        return tree
    for d in dicts:
        scope = scope_of(d)
        uses = [n for n in trees.walk(scope) if isinstance(n, ast.Name) and n.id == d]
        subs = [n for n in trees.walk(scope) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                and n.value.id == d]
        inits = [n for n in trees.walk(scope) if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == d
                 and isinstance(n.value, ast.Dict) and not n.value.keys]
        if all(isinstance(s.slice, ast.Constant) and isinstance(s.slice.value, str) for s in subs) \
                and len(uses) == len(subs) + len(inits):
            ok[d] = scope

    class _Flat(ast.NodeTransformer):
        def __init__(self, ok):
            self.ok = ok

        def visit_Subscript(self, n):
            self.generic_visit(n)
            if isinstance(n.value, ast.Name) and n.value.id in self.ok:
                return ast.copy_location(ast.Name(_key_name(n.value.id, n.slice.value), n.ctx), n)
            return n

        def visit_Assign(self, n):
            self.generic_visit(n)
            if (len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in self.ok
                    and isinstance(n.value, ast.Dict) and not n.value.keys):
                return None
            return n
    for d, scope in ok.items():
        _Flat({d}).visit(scope)
    ast.fix_missing_locations(tree)
    for d in sorted(ok):
        notes.append(f"`{d}[...]` with file names: one variable per file")
    return notes


class _Exists(ast.NodeTransformer):
    """os.path.exists(p) / os.path.isfile(p) -> True: Aleron stops with `error: cannot read <p>: ...` itself when
    the file is missing."""
    def __init__(self):
        self.n = 0

    def visit_Call(self, c):
        self.generic_visit(c)
        if ast.unparse(c.func) in ("os.path.exists", "os.path.isfile", "Path.exists") or (
                isinstance(c.func, ast.Attribute) and c.func.attr in ("exists", "is_file") and not c.args
                and "Path" in ast.unparse(c.func.value)):
            self.n += 1
            return ast.copy_location(ast.Constant(True), c)
        return c


def assume_files_exist(tree: ast.Module) -> int:
    t = _Exists()
    t.visit(tree)
    if t.n:
        _Fold(set(), set()).visit(tree)
        ast.fix_missing_locations(tree)
    return t.n


def drop_dead_lists(tree: ast.Module) -> None:
    """After the rewrites above: loops left with nothing to do (`for n in names: pass`) and lists of file names
    nothing reads any more (`names = ["a.csv", ...]`) are removed."""
    for owner in [n for n in trees.walk(tree) if isinstance(getattr(n, "body", None), list)]:
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(owner, field, None)
            if isinstance(stmts, list):
                setattr(owner, field, [s for s in stmts if not (
                    isinstance(s, ast.For) and not s.orelse and all(isinstance(b, ast.Pass) for b in s.body))])
    loads = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    for owner in [n for n in trees.walk(tree) if isinstance(getattr(n, "body", None), list)]:
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(owner, field, None)
            if isinstance(stmts, list):
                keep = [s for s in stmts if not (
                    isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                    and s.targets[0].id not in loads and _str_list(s.value, {}) is not None)]
                if not keep and field == "body":
                    keep = [ast.copy_location(ast.Pass(), owner)]
                setattr(owner, field, keep)


def _own_nodes(fn: ast.FunctionDef):
    """The nodes of `fn` outside the functions and lambdas defined inside it."""
    todo = list(ast.iter_child_nodes(fn))
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(n))


def unpack_tuple_indexes(tree: ast.Module) -> list:
    """`d = load(p)` (load returns a pair) used only as d[0] / d[1] -> `d_0, d_1 = load(p)`: Aleron takes a tuple
    apart with `let (a, b) = ...` and has no t[0]. The size of the tuple comes from a tuple literal, from a function
    of the program whose every return is a tuple of that size, or from another such name (`d = result`)."""
    arity = {}
    for g in tree.body:
        if isinstance(g, ast.FunctionDef):
            rets = [n for n in _own_nodes(g) if isinstance(n, ast.Return)]
            sizes = {len(r.value.elts) if isinstance(r.value, ast.Tuple) else None for r in rets}
            if len(sizes) == 1 and None not in sizes:
                arity[g.name] = sizes.pop()
    names = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name)}
    done = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        nodes = list(_own_nodes(fn))
        parent = {}
        for n in nodes:
            for c in ast.iter_child_nodes(n):
                parent[id(c)] = n
        for c in ast.iter_child_nodes(fn):
            parent[id(c)] = fn
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        inner = {n.id for d in nodes if isinstance(d, (ast.FunctionDef, ast.Lambda)) for n in trees.walk(d)
                 if isinstance(n, ast.Name)}
        assigns = {}        # name -> its Assign statements, or None when it is bound another way
        for n in nodes:
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                a = parent.get(id(n))
                if isinstance(a, ast.Assign) and len(a.targets) == 1 and a.targets[0] is n:
                    if assigns.get(n.id, []) is not None:
                        assigns.setdefault(n.id, []).append(a)
                else:
                    assigns[n.id] = None

        def size(e, seen=()):
            if isinstance(e, ast.Tuple) and not any(isinstance(x, ast.Starred) for x in e.elts):
                return len(e.elts)
            if isinstance(e, ast.Call) and isinstance(e.func, ast.Name):
                return arity.get(e.func.id)
            if isinstance(e, ast.Name) and e.id not in seen and assigns.get(e.id):
                ks = {size(a.value, seen + (e.id,)) for a in assigns[e.id]}
                return ks.pop() if len(ks) == 1 and None not in ks else None
            return None

        for x, stmts in sorted(assigns.items(), key=lambda kv: kv[0]):
            if not stmts or x in params or x in inner:
                continue
            loads = [n for n in nodes if isinstance(n, ast.Name) and n.id == x and isinstance(n.ctx, ast.Load)]
            subs = [parent.get(id(n)) for n in loads]
            if not loads or not all(isinstance(sb, ast.Subscript) and sb.value is n and isinstance(sb.ctx, ast.Load)
                                    and isinstance(sb.slice, ast.Constant) and type(sb.slice.value) is int
                                    and sb.slice.value >= 0 for sb, n in zip(subs, loads)):
                continue
            k = size(ast.Name(x, ast.Load()))
            used = {sb.slice.value for sb in subs}
            if k is None or max(used) >= k:
                continue
            parts = {}
            for i in sorted(used):
                v = f"{x}_{i}"
                while v in names:
                    v += "_"
                names.add(v)
                parts[i] = v
            for a in stmts:
                a.targets = [ast.copy_location(ast.Tuple([ast.Name(parts.get(i, "_"), ast.Store()) for i in range(k)],
                                                         ast.Store()), a.targets[0])]
            for sb in subs:
                holder = parent[id(sb)]
                for field, val in ast.iter_fields(holder):
                    if val is sb:
                        setattr(holder, field, ast.copy_location(ast.Name(parts[sb.slice.value], ast.Load()), sb))
                    elif isinstance(val, list):
                        for j, y in enumerate(val):
                            if y is sb:
                                val[j] = ast.copy_location(ast.Name(parts[sb.slice.value], ast.Load()), sb)
            done.append(x)
    ast.fix_missing_locations(tree)
    return done


def _scope_nodes(scope):
    """The nodes of a function or of the module's own statements, outside the functions, lambdas and classes in it."""
    todo = list(ast.iter_child_nodes(scope))
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        yield n
        todo.extend(ast.iter_child_nodes(n))


def _none_test(c, x: str):
    """`x is None` -> True, `x is not None` -> False, anything else -> None."""
    if (isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.left, ast.Name) and c.left.id == x
            and _is_none(c.comparators[0]) and isinstance(c.ops[0], (ast.Is, ast.IsNot))):
        return isinstance(c.ops[0], ast.Is)
    return None


def split_tuple_vars(tree: ast.Module) -> list:
    """A running best kept as one tuple, `best = (acc, lr, e, copy.deepcopy(m))` (or starting as `best = None`, or
    with None slots `(-1.0, None, None, None)`), read as best[0], taken apart (`acc, lr, e, m = best`) or tested with
    `best is None` -> one variable per slot (best_0 ... best_3), and a flag best__set when it starts as None. Aleron has
    no t[0] and no null; each slot then starts like any `x = None` that is set later."""
    names = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name)} | {
        a.arg for a in trees.walk(tree) if isinstance(a, ast.arg)}
    scopes = [tree] + [f for f in tree.body if isinstance(f, ast.FunctionDef)]
    done = []
    for scope in scopes:
        nodes = list(_scope_nodes(scope))
        parent = {}
        for n in [scope] + nodes:
            for c in ast.iter_child_nodes(n):
                parent[id(c)] = n
        params = {a.arg for a in scope.args.args + scope.args.kwonlyargs} if isinstance(scope, ast.FunctionDef) else set()
        declared = {g for n in nodes if isinstance(n, (ast.Global, ast.Nonlocal)) for g in n.names}
        inner = {n.id for d in trees.walk(scope) if d is not scope and isinstance(
            d, (ast.FunctionDef, ast.Lambda, ast.ClassDef)) for n in trees.walk(d) if isinstance(n, ast.Name)}
        if scope is tree:      # a module name is also read by the functions
            inner |= {n.id for f in tree.body if isinstance(f, (ast.FunctionDef, ast.ClassDef))
                      for n in trees.walk(f) if isinstance(n, ast.Name)}
        cand = {}
        for n in nodes:
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                a = parent.get(id(n))
                ok = isinstance(a, ast.Assign) and len(a.targets) == 1 and a.targets[0] is n and (
                    isinstance(a.value, ast.Tuple) and not any(isinstance(e, ast.Starred) for e in a.value.elts)
                    or _is_none(a.value))
                if cand.get(n.id, []) is not None:
                    cand[n.id] = cand.get(n.id, []) + [a] if ok else None
                else:
                    cand[n.id] = None
        for x, stmts in sorted((k, v) for k, v in cand.items() if v):
            if x in params or x in declared or x in inner:
                continue
            sizes = {len(a.value.elts) for a in stmts if isinstance(a.value, ast.Tuple)}
            if len(sizes) != 1:
                continue
            k = sizes.pop()
            if k < 2:
                continue
            loads = [n for n in nodes if isinstance(n, ast.Name) and n.id == x and isinstance(n.ctx, ast.Load)]
            reads, ok = [], True
            for n in loads:
                p = parent.get(id(n))
                if isinstance(p, ast.Subscript) and p.value is n and isinstance(p.slice, ast.Constant) \
                        and type(p.slice.value) is int and -k <= p.slice.value < k:
                    reads.append(("sub", p))
                elif isinstance(p, ast.Assign) and p.value is n and len(p.targets) == 1 \
                        and isinstance(p.targets[0], ast.Tuple) and len(p.targets[0].elts) == k \
                        and not any(isinstance(e, ast.Starred) for e in p.targets[0].elts):
                    reads.append(("unpack", p))
                elif _none_test(p, x) is not None:
                    reads.append(("none", p))
                else:
                    ok = False
                    break
            if not ok or not loads:
                continue
            parts = []
            for i in range(k):
                v = f"{x}_{i}"
                while v in names:
                    v += "_"
                names.add(v)
                parts.append(v)
            starts_none = any(_is_none(a.value) for a in stmts)
            flag = None
            if starts_none and any(r[0] == "none" for r in reads):
                flag = f"{x}__set"
                while flag in names:
                    flag += "_"
                names.add(flag)

            def part(i, at):
                return ast.copy_location(ast.Name(parts[i % k], ast.Load()), at)

            def replace(old, new):
                holder = parent[id(old)]
                for field, val in ast.iter_fields(holder):
                    if val is old:
                        setattr(holder, field, new)
                    elif isinstance(val, list):
                        for j, y in enumerate(val):
                            if y is old:
                                val[j] = new
                parent[id(new)] = holder

            for kind, p in reads:
                if kind == "sub":
                    replace(p, part(p.slice.value, p))
                elif kind == "unpack":
                    p.value = ast.copy_location(ast.Tuple([part(i, p.value) for i in range(k)], ast.Load()), p.value)
                else:
                    is_none = _none_test(p, x)
                    if flag is None:              # never None: `x is None` is False
                        new = ast.Constant(not is_none)
                    else:
                        new = ast.Name(flag, ast.Load())
                        if is_none:
                            new = ast.UnaryOp(ast.Not(), new)
                    replace(p, ast.copy_location(new, p))
            subst = {}
            for a in stmts:
                if _is_none(a.value):
                    new = [ast.Assign([ast.Name(parts[i], ast.Store())], ast.Constant(None)) for i in range(k)]
                    if flag:
                        new.append(ast.Assign([ast.Name(flag, ast.Store())], ast.Constant(False)))
                else:
                    elts = a.value.elts
                    reads_parts = any(isinstance(n, ast.Name) and n.id in parts for e in elts for n in trees.walk(e))
                    if reads_parts:     # best = (acc, best[1]): every slot from the old values at once
                        new = [ast.Assign([ast.Tuple([ast.Name(v, ast.Store()) for v in parts], ast.Store())],
                                          ast.Tuple(list(elts), ast.Load()))]
                    else:
                        new = [ast.Assign([ast.Name(parts[i], ast.Store())], elts[i]) for i in range(k)]
                    if flag:
                        new.append(ast.Assign([ast.Name(flag, ast.Store())], ast.Constant(True)))
                for s in new:
                    ast.copy_location(s, a)
                    for c in trees.walk(s):
                        if not hasattr(c, "lineno") and isinstance(c, (ast.expr,)):
                            ast.copy_location(c, a)
                subst[id(a)] = new
            for holder in [scope] + nodes:
                for field, val in ast.iter_fields(holder):
                    if isinstance(val, list) and any(id(s) in subst for s in val):
                        out = []
                        for s in val:
                            out += subst.get(id(s), [s])
                        setattr(holder, field, out)
            done.append(x)
            nodes = list(_scope_nodes(scope))
            parent = {}
            for n in [scope] + nodes:
                for c in ast.iter_child_nodes(n):
                    parent[id(c)] = n
    ast.fix_missing_locations(tree)
    return done


def _module_names(tree: ast.Module) -> set:
    """Names a callback may read without capturing them: the program's functions, classes, imports and module
    variables, and Python's builtins."""
    import builtins
    out = set(dir(builtins))
    for st in tree.body:
        if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
            out.add(st.name)
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in st.names}
        elif isinstance(st, ast.Assign):
            out |= {n.id for t in st.targets for n in trees.walk(t) if isinstance(n, ast.Name)}
    return out


def _callback(cb, outer: ast.FunctionDef):
    """A callback passed to a function: (params, body expression or None, body statements or None, the nested def
    or None). A lambda, or a def nested in `outer` (defined once) whose body is one `return e` or statements without
    a return. Parameters with a default (`lr=lr`, `history=history`) are replaced by it."""
    if isinstance(cb, ast.Lambda):
        a, expr, stmts, g = cb.args, cb.body, None, None
    elif isinstance(cb, ast.Name):
        defs = [d for d in _own_nodes(outer) if isinstance(d, ast.FunctionDef) and d.name == cb.id]
        if len(defs) != 1:
            return None
        g = defs[0]
        a = g.args
        if len(g.body) == 1 and isinstance(g.body[0], ast.Return) and g.body[0].value is not None:
            expr, stmts = g.body[0].value, None
        elif not any(isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom, ast.Nonlocal, ast.Global, ast.FunctionDef,
                                    ast.Lambda)) for b in g.body for n in trees.walk(b)):
            expr, stmts = None, g.body
        else:
            return None
    else:
        return None
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or g is not None and g.decorator_list:
        return None
    names = [x.arg for x in a.args]
    dflt = dict(zip(names[len(names) - len(a.defaults):], a.defaults))
    if any(not isinstance(v, (ast.Name, ast.Constant)) for v in dflt.values()):
        return None
    params = [n for n in names if n not in dflt]
    sub = _Rename({}, dflt)
    if expr is not None:
        expr = sub.visit(copy.deepcopy(expr))
    else:
        stmts = [sub.visit(copy.deepcopy(s)) for s in stmts]
    return params, expr, stmts, g


def inline_callbacks(tree: ast.Module) -> list:
    """train(x, y, lr, 40, on_epoch=record) with `def record(model, epoch): history.append(acc(model, xv, yv))`
    nested in the caller, or eval_fn=lambda m: accuracy(m, x_va, y_va): Aleron has no function values, so each such
    call gets its own copy of the function (train_cb1) with the callback's body where the function calls it. The
    callback's free variables become parameters of the copy (passed by keyword). A list the callback appends to is
    a list of the copy, returned with its result; the caller appends the returned items to its own list."""
    fns = {d.name: d for d in tree.body if isinstance(d, ast.FunctionDef)}
    module = _module_names(tree)
    names = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name)} | {
        a.arg for a in trees.walk(tree) if isinstance(a, ast.arg)} | set(fns)

    def unique(base):
        v = base
        while v in names:
            v += "_"
        names.add(v)
        return v

    done, count = [], 0
    for outer in [d for d in tree.body if isinstance(d, ast.FunctionDef)]:
        for st in list(_own_nodes(outer)):
            if not isinstance(st, (ast.Expr, ast.Assign)) or not isinstance(st.value, ast.Call):
                continue
            call = st.value
            if not (isinstance(call.func, ast.Name) and call.func.id in fns) or (
                    isinstance(st, ast.Assign) and len(st.targets) != 1):
                continue
            f = fns[call.func.id]
            if f is outer or f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.args.posonlyargs:
                continue
            fparams = [x.arg for x in f.args.args]
            bound = dict(zip(fparams, call.args))
            bound.update({k.arg: k.value for k in call.keywords if k.arg})
            cbs = [(p, v) for p, v in bound.items() if isinstance(v, ast.Lambda) or isinstance(v, ast.Name) and any(
                isinstance(d, ast.FunctionDef) and d.name == v.id for d in _own_nodes(outer))]
            if len(cbs) != 1 or any(isinstance(x, ast.Starred) for x in call.args) or any(
                    k.arg is None for k in call.keywords):
                continue
            p, cbnode = cbs[0]
            info = _callback(cbnode, outer)
            if info is None:
                continue
            params, expr, stmts, g = info
            own = list(_own_nodes(f))
            uses = [n for n in own if isinstance(n, ast.Name) and n.id == p]
            fparent = {}
            for n in [f] + own:
                for c in ast.iter_child_nodes(n):
                    fparent[id(c)] = n
            calls = [fparent[id(n)] for n in uses if isinstance(fparent.get(id(n)), ast.Call)
                     and fparent[id(n)].func is n]
            tests = [fparent[id(n)] for n in uses if _none_test(fparent.get(id(n)), p) is not None]
            if len(calls) + len(tests) != len(uses) or not calls or any(
                    len(c.args) != len(params) or c.keywords
                    or any(not isinstance(x, (ast.Name, ast.Constant)) for x in c.args) for c in calls):
                continue
            if expr is None and any(not isinstance(fparent.get(id(c)), ast.Expr) for c in calls):
                continue          # a callback with statements, used for its value
            body_nodes = [expr] if expr is not None else stmts
            local = {n.id for b in body_nodes for n in trees.walk(b) if isinstance(n, ast.Name)
                     and isinstance(n.ctx, ast.Store)} | set(params)
            loads = [n for b in body_nodes for n in trees.walk(b) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
            parent = {}
            for b in body_nodes:
                for n in trees.walk(b):
                    for c in ast.iter_child_nodes(n):
                        parent[id(c)] = n
            outs = sorted({n.id for n in loads if n.id not in local and isinstance(parent.get(id(n)), ast.Attribute)
                           and parent[id(n)].attr == "append"})
            free = sorted({n.id for n in loads if n.id not in local and n.id not in module} - set(outs))
            if local - set(params):
                continue          # the callback's own variables: not inlined
            fnames = {n.id for n in trees.walk(f) if isinstance(n, ast.Name)} | set(fparams)
            ren = {}
            for v in free + outs:
                ren[v] = v if v not in fnames else unique(f"{v}_cb")
            count += 1
            d = copy.deepcopy(f)
            d.name = unique(f"{f.name}_cb{count}")
            keep = [x for x in d.args.args if x.arg != p]
            dflt_names = [x.arg for x in d.args.args][len(d.args.args) - len(d.args.defaults):]
            pairs = {x.arg: v for x, v in zip(d.args.args[len(d.args.args) - len(d.args.defaults):], d.args.defaults)}
            required = [x for x in keep if x.arg not in dflt_names]
            optional = [x for x in keep if x.arg in dflt_names]
            d.args.args = required + [ast.arg(ren[v]) for v in free] + optional
            d.args.defaults = [pairs[x.arg] for x in optional]
            _Fold(set(), {p}).visit(d)
            dparent = {}
            for n in trees.walk(d):
                for c in ast.iter_child_nodes(n):
                    dparent[id(c)] = n
            sites = [n for n in trees.walk(d) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == p]
            for c in sites:
                exprs = dict(zip(params, c.args))
                holder = dparent[id(c)]
                if expr is not None:
                    new = _Rename(ren, exprs).visit(copy.deepcopy(expr))
                    for field, val in ast.iter_fields(holder):
                        if val is c:
                            setattr(holder, field, ast.copy_location(new, c))
                        elif isinstance(val, list):
                            for j, y in enumerate(val):
                                if y is c:
                                    val[j] = ast.copy_location(new, c)
                else:
                    new = [ast.copy_location(_Rename(ren, exprs).visit(copy.deepcopy(s)), holder) for s in stmts]
                    box = dparent[id(holder)]
                    for field, val in ast.iter_fields(box):
                        if isinstance(val, list) and any(y is holder for y in val):
                            j = next(j for j, y in enumerate(val) if y is holder)
                            val[j:j + 1] = new
            returns_value = any(isinstance(n, ast.Return) and n.value is not None for n in _own_nodes(f))
            flat = returns_value and all(isinstance(n.value, ast.Tuple) for n in _own_nodes(f)
                                         if isinstance(n, ast.Return) and n.value is not None)
            if outs:
                lnames = [ren[v] for v in outs]
                d.body[:0] = [ast.copy_location(ast.Assign([ast.Name(v, ast.Store())], ast.List([], ast.Load())), d.body[0])
                              for v in lnames]
                for r in [n for n in _own_nodes(d) if isinstance(n, ast.Return)]:
                    extra = [ast.Name(v, ast.Load()) for v in lnames]
                    if r.value is None:
                        r.value = ast.Tuple(extra, ast.Load()) if len(extra) > 1 else extra[0]
                    elif isinstance(r.value, ast.Tuple):
                        r.value.elts = list(r.value.elts) + extra
                    else:
                        r.value = ast.Tuple([r.value] + extra, ast.Load())
                if not isinstance(d.body[-1], ast.Return):
                    extra = [ast.Name(v, ast.Load()) for v in lnames]
                    d.body.append(ast.Return(ast.Tuple(extra, ast.Load()) if len(extra) > 1 else extra[0]))
            ast.fix_missing_locations(d)
            tree.body.insert(tree.body.index(f), d)
            fns[d.name] = d
            # the call: the copy, without the callback, with the free variables by keyword
            call.func = ast.copy_location(ast.Name(d.name, ast.Load()), call.func)
            call.args = [x for i, x in enumerate(call.args) if i >= len(fparams) or fparams[i] != p]
            call.keywords = [k for k in call.keywords if k.arg != p] + [
                ast.keyword(ren[v], ast.Name(v, ast.Load())) for v in free]
            if outs:
                tmps = [unique(f"{v}_new") for v in outs]
                tn = [ast.Name(t, ast.Store()) for t in tmps]
                if isinstance(st, ast.Assign):
                    t0 = st.targets[0]
                    elts = (list(t0.elts) if flat and isinstance(t0, ast.Tuple) else [t0]) + tn
                    st.targets = [ast.Tuple(elts, ast.Store())]
                    new_st = st
                else:
                    elts = ([ast.Name("_", ast.Store())] if returns_value else []) + tn
                    new_st = ast.Assign([ast.Tuple(elts, ast.Store()) if len(elts) > 1 else elts[0]], call)
                after = []
                for v, t in zip(outs, tmps):
                    item = unique(f"{v}_item")
                    after.append(ast.For(ast.Name(item, ast.Store()), ast.Name(t, ast.Load()), [ast.Expr(ast.Call(
                        ast.Attribute(ast.Name(v, ast.Load()), "append", ast.Load()), [ast.Name(item, ast.Load())], []))],
                        []))
                ostparent = {}
                for n in trees.walk(outer):
                    for c in ast.iter_child_nodes(n):
                        ostparent[id(c)] = n
                box = ostparent[id(st)]
                for field, val in ast.iter_fields(box):
                    if isinstance(val, list) and any(y is st for y in val):
                        j = next(j for j, y in enumerate(val) if y is st)
                        val[j:j + 1] = [ast.copy_location(s, st) for s in [new_st] + after]
            if g is not None and not any(isinstance(n, ast.Name) and n.id == g.name for n in trees.walk(outer)):
                gparent = {}
                for n in trees.walk(outer):
                    for c in ast.iter_child_nodes(n):
                        gparent[id(c)] = n
                box = gparent[id(g)]
                for field, val in ast.iter_fields(box):
                    if isinstance(val, list) and any(y is g for y in val):
                        val.remove(g)
                        if not val and field == "body":
                            val.append(ast.copy_location(ast.Pass(), g))
            done.append(f.name)
    for name in set(done):          # an original no call is left to (its copies took them)
        f = next((d for d in tree.body if isinstance(d, ast.FunctionDef) and d.name == name), None)
        if f is not None and not any(isinstance(n, ast.Name) and n.id == name for d in tree.body if d is not f
                                     for n in trees.walk(d)):
            tree.body.remove(f)
    ast.fix_missing_locations(tree)
    return done


_READS = ("loadtxt", "genfromtxt", "load", "read_csv")
_FILE_ERRORS = ("OSError", "IOError", "FileNotFoundError", "Exception", "ValueError", "StopIteration")


def _reads_file(node) -> bool:
    for n in trees.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr in _READS and isinstance(f.value, ast.Name) \
                    and f.value.id in ("np", "numpy", "pd", "pandas", "torch"):
                return True
            if isinstance(f, ast.Name) and f.id == "open":
                return True
    return False


def _catches_file_errors(h: ast.ExceptHandler) -> bool:
    if h.type is None:
        return True
    names = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
    return all(isinstance(t, ast.Name) and t.id in _FILE_ERRORS for t in names)


def _validation(b) -> bool:
    """`if <test>: raise ...` / `if <test>: return None` with no else, and a test without calls of the program."""
    return isinstance(b, ast.If) and not b.orelse and len(b.body) == 1 and (
        isinstance(b.body[0], ast.Raise) or isinstance(b.body[0], ast.Return)
        and (b.body[0].value is None or _is_none(b.body[0].value)))


def drop_file_handlers(tree: ast.Module) -> int:
    """`try: d = np.loadtxt(p) except OSError: <anything>` -> `d = np.loadtxt(p)`: the handler only runs when a
    file cannot be read, and Aleron then stops itself with `error: cannot read <p>: <reason>` (exit 1). Afterwards a
    name that only ever holds a loaded array (or the result of a function that only returns one) is never None:
    `x is None` folds to False."""
    count = 0
    readers = {f.name for f in tree.body if isinstance(f, ast.FunctionDef) and _reads_file(f)}

    def reads(stmts) -> bool:          # a reader call, or a call of a function of the program that reads a file
        return _reads_file(ast.Module(stmts, [])) or any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in readers
            for s in stmts for n in trees.walk(s))

    class _Drop(ast.NodeTransformer):
        def visit_Try(self, st):
            nonlocal count
            self.generic_visit(st)
            if reads(st.body) and st.handlers and not st.finalbody and not st.orelse \
                    and all(_catches_file_errors(h) for h in st.handlers):
                count += 1
                # checks of the file read (`if d.shape[1] != 7: raise ValueError(...)`, `if X.ndim != 2: return
                # None`) only send a bad file to the handler: the check reads the program as if the read succeeded
                body = [b for b in st.body if not _validation(b)]
                return body or [ast.copy_location(ast.Pass(), st)]
            return st
    _Drop().visit(tree)
    if not count:
        return 0
    # functions that can no longer return None
    never = set()
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        rets = [r for r in trees.walk(fn) if isinstance(r, ast.Return)]
        if rets and all(r.value is not None and not _is_none(r.value) for r in rets) and _reads_file(fn):
            never.add(fn.name)
    assigned: dict = {}
    for n in trees.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigned.setdefault(t.id, []).append(n.value)
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign, ast.For)) and isinstance(getattr(n, "target", None), ast.Name):
            assigned.setdefault(n.target.id, []).append(None)

    def loaded(v, present) -> bool:      # a loaded array, a function that returns one, or a copy of either
        if isinstance(v, ast.Call):
            return _reads_file(v) and isinstance(v.func, ast.Attribute) or isinstance(v.func, ast.Name) and v.func.id in never
        return isinstance(v, ast.Name) and v.id in present
    present: set = set()
    while True:
        more = {k for k, vs in assigned.items() if k not in present and all(v is not None and loaded(v, present) for v in vs)}
        if not more:
            break
        present |= more
    if present:
        _Fold(set(), present).visit(tree)
    # a flag only ever None once the dead branches are gone (`missing = None`, set to a name only where a read
    # failed): `missing is not None` is False, and `missing = None` itself goes when nothing else reads it
    none_only = {}
    for n in trees.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and _is_none(n.value):
            none_only.setdefault(n.targets[0].id, True)
    for n in trees.walk(tree):
        bound = []
        if isinstance(n, ast.Assign):
            if len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and _is_none(n.value):
                continue
            bound = [t for tg in n.targets for t in trees.walk(tg) if isinstance(t, ast.Name)]
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign, ast.For, ast.comprehension, ast.withitem, ast.NamedExpr)):
            tg = getattr(n, "target", None) or getattr(n, "optional_vars", None)
            bound = [t for t in trees.walk(tg) if isinstance(t, ast.Name)] if tg is not None else []
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            for x in n.names:
                none_only[x] = False
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)):
            for a in n.args.args + n.args.kwonlyargs + n.args.posonlyargs:
                none_only[a.arg] = False
        for t in bound:
            none_only[t.id] = False
    absent = {x for x, ok in none_only.items() if ok}
    tests = [c for c in trees.walk(tree) if isinstance(c, ast.Compare) and len(c.ops) == 1
             and isinstance(c.ops[0], (ast.Is, ast.IsNot)) and isinstance(c.left, ast.Name) and c.left.id in absent
             and _is_none(c.comparators[0])]
    absent = {c.left.id for c in tests}
    if absent:
        _Fold(absent, set()).visit(tree)
        loads = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        dead = absent - loads
        for owner in [n for n in trees.walk(tree) if isinstance(getattr(n, "body", None), list)]:
            for field in ("body", "orelse", "finalbody"):
                stmts = getattr(owner, field, None)
                if isinstance(stmts, list):
                    keep = [b for b in stmts if not (isinstance(b, ast.Assign) and len(b.targets) == 1
                                                     and isinstance(b.targets[0], ast.Name) and b.targets[0].id in dead)]
                    if not keep and field == "body":
                        keep = [ast.copy_location(ast.Pass(), owner)]
                    setattr(owner, field, keep)
    ast.fix_missing_locations(tree)
    return count


def inline_str_consts(tree: ast.Module) -> list:
    """Module-level `TRAIN = "train.csv"` never assigned again: every read becomes the string itself (Aleron has
    constants for numbers; a file name is only ever passed to a reader)."""
    stores: dict = {}
    for n in trees.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            stores[n.id] = stores.get(n.id, 0) + 1
    consts = {}
    for st in tree.body:
        if (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str)
                and stores.get(st.targets[0].id) == 1):
            consts[st.targets[0].id] = st.value.value
    if not consts:
        return []
    tree.body = [st for st in tree.body if not (isinstance(st, ast.Assign) and len(st.targets) == 1
                                                and isinstance(st.targets[0], ast.Name) and st.targets[0].id in consts)]

    class _Use(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id in consts and isinstance(n.ctx, ast.Load):
                return ast.copy_location(ast.Constant(consts[n.id]), n)
            return n
    _Use().visit(tree)
    ast.fix_missing_locations(tree)
    return sorted(consts)


def _static_iter(it):
    """The values a loop with fixed bounds takes: range(k) / range(a, b[, s]) / a literal tuple or list of
    constants (or of tuples of constants); None if not fixed."""
    def const(x):
        if isinstance(x, ast.Constant) and isinstance(x.value, (int, float, str)) and not isinstance(x.value, bool):
            return True
        return isinstance(x, ast.Tuple) and all(const(v) for v in x.elts)
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" and not it.keywords \
            and 1 <= len(it.args) <= 3 and all(isinstance(a, ast.Constant) and isinstance(a.value, int) for a in it.args):
        r = range(*[a.value for a in it.args])
        return [ast.Constant(v) for v in r] if len(r) <= 16 else None
    if isinstance(it, (ast.Tuple, ast.List)) and it.elts and len(it.elts) <= 16 and all(const(x) for x in it.elts):
        return list(it.elts)
    return None


def unroll_static_appends(tree: ast.Module) -> None:
    """patches = []; for r in (0, 4): for c in (0, 4): p = img[:, r:r + 4, c:c + 4]; patches.append(p)
    -> p_1 = img[:, 0:0 + 4, 0:0 + 4]; ...; patches = [p_1, p_2, p_3, p_4]: a list of fixed length, which
    torch.stack / np.stack take. Only loops with fixed bounds whose bodies only bind names and append."""
    count = [0]
    owners = [n for n in trees.walk(tree) if isinstance(getattr(n, "body", None), list)]
    for owner in owners:
        body = owner.body
        i = 0
        while i < len(body):
            st = body[i]
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                    and isinstance(st.value, ast.List) and not st.value.elts):
                i += 1
                continue
            name = st.targets[0].id
            j = i + 1
            out_stmts, elts, ok = [], [], True
            while j < len(body) and isinstance(body[j], ast.For) and ok:
                loop = body[j]
                if not any(isinstance(n, ast.Attribute) and n.attr == "append" and isinstance(n.value, ast.Name)
                           and n.value.id == name for n in trees.walk(loop)):
                    break
                res = _unroll(loop, name, {}, count)
                if res is None:
                    ok = False
                    break
                out_stmts += res[0]
                elts += res[1]
                j += 1
            if not ok or j == i + 1:
                i += 1
                continue
            rest = body[j:]
            reads = [n for st2 in rest for n in trees.walk(st2) if isinstance(n, ast.Name) and n.id == name]
            ok_reads = {id(c.args[0]) for st2 in rest for c in trees.walk(st2) if isinstance(c, ast.Call) and c.args
                        and isinstance(c.func, (ast.Name, ast.Attribute))
                        and (c.func.id if isinstance(c.func, ast.Name) else c.func.attr)
                        in ("stack", "cat", "concat", "concatenate", "vstack", "hstack")}
            ok_reads |= {id(g.iter) for st2 in rest for g in trees.walk(st2) if isinstance(g, ast.comprehension)}
            if not reads or any(id(n) not in ok_reads for n in reads):
                i += 1          # a history (losses.append(...)) and the like: not a list of parts
                continue
            if any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == name
                   for st2 in rest for n in trees.walk(st2)) or any(
                    isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
                    for st2 in rest for n in trees.walk(st2)):
                i += 1          # appended to or rebound later: not a fixed list
                continue
            new = out_stmts + [ast.copy_location(ast.Assign([ast.Name(name, ast.Store())], ast.List(elts, ast.Load())), st)]
            body[i:j] = new
            i += len(new)
    ast.fix_missing_locations(tree)


def _unroll(loop, name, env, count):
    """-> (statements, appended expressions) for one loop with fixed bounds, or None."""
    vals = _static_iter(loop.iter)
    if vals is None or loop.orelse:
        return None
    t = loop.target
    if isinstance(t, ast.Name):
        names = [t.id]
    elif isinstance(t, ast.Tuple) and all(isinstance(v, ast.Name) for v in t.elts):
        names = [v.id for v in t.elts]
    else:
        return None
    stmts, elts = [], []
    for v in vals:
        if len(names) > 1:
            if not (isinstance(v, ast.Tuple) and len(v.elts) == len(names)):
                return None
            parts = v.elts
        else:
            parts = [v]
        local = dict(env)
        for n, pv in zip(names, parts):
            local[n] = pv
        for b in loop.body:
            if isinstance(b, ast.For):
                res = _unroll(b, name, local, count)
                if res is None:
                    return None
                stmts += res[0]
                elts += res[1]
            elif isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name):
                val = _subst_all(b.value, local)
                count[0] += 1
                new = f"{b.targets[0].id}_{count[0]}"
                stmts.append(ast.copy_location(ast.Assign([ast.Name(new, ast.Store())], val), b))
                local[b.targets[0].id] = ast.Name(new, ast.Load())
            elif isinstance(b, ast.Expr) and isinstance(b.value, ast.Call) and isinstance(b.value.func, ast.Attribute) \
                    and b.value.func.attr == "append" and isinstance(b.value.func.value, ast.Name) \
                    and b.value.func.value.id == name and len(b.value.args) == 1 and not b.value.keywords:
                elts.append(_subst_all(b.value.args[0], local))
            else:
                return None
    return stmts, elts


def _subst_all(e, env: dict):
    e = copy.deepcopy(e)
    for n, v in env.items():
        e = _Subst2(n, v).visit(e)
    return e


def expand_literal_comps(tree: ast.Module) -> None:
    """`parts = [a, b, c]` (assigned once, only read as the iterable of comprehensions) and
    `[f(p) for p in parts]` -> `[f(a), f(b), f(c)]`, which torch.stack / torch.cat take."""
    owners = [n for n in trees.walk(tree) if isinstance(getattr(n, "body", None), list)]
    for owner in owners:
        for st in list(owner.body):
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                    and isinstance(st.value, (ast.List, ast.Tuple)) and st.value.elts):
                continue
            name = st.targets[0].id
            elts = st.value.elts
            uses = [n for n in trees.walk(owner) if isinstance(n, ast.Name) and n.id == name]

            def target_ok(t):
                if isinstance(t, ast.Name):
                    return True
                return isinstance(t, ast.Tuple) and all(isinstance(v, ast.Name) for v in t.elts) and all(
                    isinstance(x, ast.Tuple) and len(x.elts) == len(t.elts) for x in elts)
            comps = [c for c in trees.walk(owner) if isinstance(c, ast.ListComp) and len(c.generators) == 1
                     and not c.generators[0].ifs and target_ok(c.generators[0].target)
                     and isinstance(c.generators[0].iter, ast.Name) and c.generators[0].iter.id == name]
            stacks = [c for c in trees.walk(owner) if isinstance(c, ast.Call) and c.args and isinstance(c.args[0], ast.Name)
                      and c.args[0].id == name and isinstance(c.func, (ast.Name, ast.Attribute))
                      and (c.func.id if isinstance(c.func, ast.Name) else c.func.attr)
                      in ("stack", "cat", "concat", "concatenate", "vstack", "hstack")]
            if not (comps or stacks) or len(uses) != len(comps) + len(stacks) + 1:
                continue

            def one(c, x):
                t, e = c.generators[0].target, copy.deepcopy(c.elt)
                if isinstance(t, ast.Name):
                    return _Subst2(t.id, x).visit(e)
                for v, xv in zip(t.elts, x.elts):
                    e = _Subst2(v.id, xv).visit(e)
                return e

            class _Exp(ast.NodeTransformer):
                def visit_ListComp(self, c):
                    self.generic_visit(c)
                    if c in comps:
                        return ast.copy_location(ast.List([one(c, x) for x in elts], ast.Load()), c)
                    return c

                def visit_Call(self, c):
                    self.generic_visit(c)
                    if c in stacks:
                        c.args[0] = ast.copy_location(ast.List(copy.deepcopy(elts), ast.Load()), c.args[0])
                    return c
            _Exp().visit(owner)
            owner.body = [b for b in owner.body if b is not st]
    ast.fix_missing_locations(tree)


class _Subst2(ast.NodeTransformer):
    """A name -> a copy of an expression."""
    def __init__(self, name: str, value):
        self.name, self.value = name, value

    def visit_Name(self, n):
        if n.id == self.name and isinstance(n.ctx, ast.Load):
            return ast.copy_location(copy.deepcopy(self.value), n)
        return n


def _is_call(n, name: str) -> bool:
    return isinstance(n, ast.Call) and (isinstance(n.func, ast.Name) and n.func.id == name
                                        or isinstance(n.func, ast.Attribute) and n.func.attr == name
                                        and isinstance(n.func.value, ast.Name) and n.func.value.id == "csv")


def _np(attr: str):
    return ast.Attribute(ast.Name("np", ast.Load()), attr, ast.Load())


def _floats_of(e, var: str):
    """[float(v) for v in r] / [float(v) for v in r[a:b]] / list(map(float, r)) -> the slice of r (None if not)."""
    if isinstance(e, ast.ListComp) and len(e.generators) == 1 and not e.generators[0].ifs \
            and isinstance(e.generators[0].target, ast.Name) and _is_call(e.elt, "float") and len(e.elt.args) == 1 \
            and isinstance(e.elt.args[0], ast.Name) and e.elt.args[0].id == e.generators[0].target.id:
        src = e.generators[0].iter
    elif _is_call(e, "list") and len(e.args) == 1 and _is_call(e.args[0], "map") and len(e.args[0].args) == 2 \
            and isinstance(e.args[0].args[0], ast.Name) and e.args[0].args[0].id == "float":
        src = e.args[0].args[1]
    else:
        return None
    if isinstance(src, ast.Name) and src.id == var:
        return ast.Slice(None, None, None)
    if isinstance(src, ast.Subscript) and isinstance(src.value, ast.Name) and src.value.id == var \
            and isinstance(src.slice, ast.Slice) and src.slice.step is None:
        return src.slice
    return None


def _only_len(tree, name: str) -> bool:
    """Is `name` read only as len(name) (besides being bound)?"""
    lens = {id(c.args[0]) for c in trees.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
            and c.func.id == "len" and len(c.args) == 1 and isinstance(c.args[0], ast.Name) and c.args[0].id == name}
    return all(id(n) in lens for n in trees.walk(tree) if isinstance(n, ast.Name) and n.id == name
               and isinstance(n.ctx, ast.Load))


def _blank_skip(c, var: str) -> bool:
    """A filter that only skips blank lines of a CSV file (as np.loadtxt does): `if r`,
    `if r and any(c.strip() for c in r)`, `if any(...)`, `if len(r) > 0`."""
    if isinstance(c, ast.Name) and c.id == var:
        return True
    if isinstance(c, ast.BoolOp) and isinstance(c.op, ast.And):
        return all(_blank_skip(v, var) for v in c.values)
    if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "any" and len(c.args) == 1 \
            and isinstance(c.args[0], ast.GeneratorExp) and len(c.args[0].generators) == 1:
        g = c.args[0].generators[0]
        e = c.args[0].elt
        return isinstance(g.iter, ast.Name) and g.iter.id == var and isinstance(g.target, ast.Name) and not g.ifs \
            and isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "strip" \
            and isinstance(e.func.value, ast.Name) and e.func.value.id == g.target.id and not e.args
    if isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], (ast.Gt, ast.NotEq)) \
            and isinstance(c.comparators[0], ast.Constant) and c.comparators[0].value == 0:
        return isinstance(c.left, ast.Call) and isinstance(c.left.func, ast.Name) and c.left.func.id == "len" \
            and len(c.left.args) == 1 and isinstance(c.left.args[0], ast.Name) and c.left.args[0].id == var
    return False


def _whole_row_of(e, var: str, fn: str) -> bool:
    """[fn(v) for v in r] / list(map(fn, r)): every field of row r converted with fn."""
    if isinstance(e, ast.ListComp) and len(e.generators) == 1 and not e.generators[0].ifs \
            and isinstance(e.generators[0].target, ast.Name) and _is_call(e.elt, fn) and len(e.elt.args) == 1 \
            and isinstance(e.elt.args[0], ast.Name) and e.elt.args[0].id == e.generators[0].target.id:
        src = e.generators[0].iter
    elif _is_call(e, "list") and len(e.args) == 1 and _is_call(e.args[0], "map") and len(e.args[0].args) == 2 \
            and isinstance(e.args[0].args[0], ast.Name) and e.args[0].args[0].id == fn:
        src = e.args[0].args[1]
    else:
        return False
    return isinstance(src, ast.Name) and src.id == var


def _column_of(e, var: str):
    """The column a per-row expression reads, as (index or slice, int?): r / r[a:b] / [float(v) for v in r[a:b]] /
    r[k] / float(r[k]) / int(r[k]) / int(float(r[k]))."""
    as_int = False
    while _is_call(e, "int") or _is_call(e, "float"):
        if len(e.args) != 1:
            return None
        as_int = as_int or _is_call(e, "int")
        e = e.args[0]
    if isinstance(e, ast.Name) and e.id == var:
        return ast.Slice(None, None, None), as_int
    sl = _floats_of(e, var)
    if sl is not None:
        return sl, as_int
    if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name) and e.value.id == var:
        if isinstance(e.slice, ast.Slice) and e.slice.step is None or isinstance(e.slice, ast.Constant) \
                or isinstance(e.slice, ast.Name) or isinstance(e.slice, ast.UnaryOp):
            return e.slice, as_int
    return None


def _blank_test(t, var: str) -> bool:
    """`not r`, or `not r or <a test on r alone>` (all(c.strip() == "" for c in r)): the skip of a blank line."""
    def is_not(x):
        return isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.Not) and isinstance(x.operand, ast.Name) \
            and x.operand.id == var
    if is_not(t):
        return True
    if not (isinstance(t, ast.BoolOp) and isinstance(t.op, ast.Or) and is_not(t.values[0])):
        return False
    for v in t.values[1:]:
        bound = {n.id for n in trees.walk(v) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        free = {n.id for n in trees.walk(v) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound
        if free - {var, "all", "any", "len"}:
            return False
    return True


def _row_only(e, var: str) -> bool:
    """An expression of the row `var` alone (and of names it binds itself): float(v) for v in row[:8], row[3]."""
    bound = {n.id for n in trees.walk(e) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    free = {n.id for n in trees.walk(e) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound
    return not free - {var, "float", "int", "map", "list"}


def _whole_reads(node, body: list, i: int, st: ast.With) -> bool:
    """with open(p) as f: rows = list(csv.reader(f))[1:]   (or `rows = list(csv.reader(f))` used only as rows[1:])
    -> with open(p) as f: rows_reader = csv.reader(f); next(rows_reader); rows = [r for r in rows_reader if r]."""
    if len(st.body) != 1 or not isinstance(st.body[0], ast.Assign) or len(st.body[0].targets) != 1 \
            or not isinstance(st.body[0].targets[0], ast.Name):
        return False
    f = st.items[0].optional_vars
    v = st.body[0].value
    if isinstance(v, ast.ListComp) and len(v.generators) == 1 and isinstance(v.generators[0].target, ast.Name) \
            and isinstance(v.elt, ast.Name) and v.elt.id == v.generators[0].target.id \
            and all(isinstance(c, ast.Name) and c.id == v.elt.id for c in v.generators[0].ifs):
        v = ast.Call(ast.Name("list", ast.Load()), [v.generators[0].iter], [])   # [r for r in csv.reader(f) if r]
    sliced = isinstance(v, ast.Subscript) and isinstance(v.slice, ast.Slice) and v.slice.step is None \
        and v.slice.upper is None and isinstance(v.slice.lower, ast.Constant) and v.slice.lower.value == 1
    if sliced:
        v = v.value
    if not (_is_call(v, "list") and len(v.args) == 1 and _is_call(v.args[0], "reader") and len(v.args[0].args) == 1
            and not v.args[0].keywords and isinstance(v.args[0].args[0], ast.Name) and isinstance(f, ast.Name)
            and v.args[0].args[0].id == f.id):
        return False
    rows = st.body[0].targets[0].id
    if not sliced:
        uses = [n for n in trees.walk(node) if isinstance(n, ast.Name) and n.id == rows and isinstance(n.ctx, ast.Load)]
        subs = [n for n in trees.walk(node) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                and n.value.id == rows and isinstance(n.slice, ast.Slice) and n.slice.step is None
                and n.slice.upper is None and isinstance(n.slice.lower, ast.Constant) and n.slice.lower.value == 1]
        if not uses or len(uses) != len(subs):
            return False
        for n in trees.walk(node):
            for field, val in ast.iter_fields(n):
                if isinstance(val, ast.AST) and val in subs:
                    setattr(n, field, ast.copy_location(ast.Name(rows, ast.Load()), val))
                elif isinstance(val, list):
                    for k, x in enumerate(val):
                        if x in subs:
                            val[k] = ast.copy_location(ast.Name(rows, ast.Load()), x)
    rd = f"{rows}_reader"
    st.body = [ast.Assign([ast.Name(rd, ast.Store())], v.args[0]),
               ast.Expr(ast.Call(ast.Name("next", ast.Load()), [ast.Name(rd, ast.Load())], [])),
               ast.Assign([ast.Name(rows, ast.Store())],
                          ast.ListComp(ast.Name("r", ast.Load()), [ast.comprehension(
                              ast.Name("r", ast.Store()), ast.Name(rd, ast.Load()), [ast.Name("r", ast.Load())], 0)]))]
    for x in st.body:
        ast.copy_location(x, st)
    return True


def _ints_of(e, var: str) -> bool:
    """[int(v) for v in row]: the whole row as ints."""
    return isinstance(e, ast.ListComp) and len(e.generators) == 1 and not e.generators[0].ifs \
        and isinstance(e.generators[0].target, ast.Name) and isinstance(e.generators[0].iter, ast.Name) \
        and e.generators[0].iter.id == var and _is_call(e.elt, "int") and len(e.elt.args) == 1 \
        and isinstance(e.elt.args[0], ast.Name) and e.elt.args[0].id == e.generators[0].target.id


class _IntCols(ast.NodeTransformer):
    """vals[3] / vals[:16] of `vals = [int(v) for v in row]` -> int(row[3]) / int(row[:16]) (an int column)."""
    def __init__(self, names: set, var: str):
        self.names, self.var = names, var

    def visit_Subscript(self, n):
        if isinstance(n.value, ast.Name) and n.value.id in self.names:
            sub = ast.Subscript(ast.Name(self.var, ast.Load()), n.slice, ast.Load())
            return ast.copy_location(ast.Call(ast.Name("int", ast.Load()), [sub], []), n)
        return self.generic_visit(n)

    def visit_Name(self, n):
        if n.id in self.names:
            return ast.copy_location(ast.Call(ast.Name("int", ast.Load()), [ast.Name(self.var, ast.Load())], []), n)
        return n


def _empty_lists(b) -> bool:
    return isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Tuple) \
        and isinstance(b.value, ast.Tuple) and len(b.targets[0].elts) == len(b.value.elts) \
        and all(isinstance(t, ast.Name) for t in b.targets[0].elts) \
        and all(isinstance(v, ast.List) and not v.elts for v in b.value.elts)


def _loop_reads(tree: ast.Module):
    """rows = []; with open(p) as f: reader = csv.reader(f); next(reader); for r in reader: [if not r: continue]
    [vals = [float(v) for v in r]]; xs.append(<e1>); ys.append(<e2>)  ->  with open(p) as f: ...;
    rows_reader = [r for r in reader if r]; then xs = [<e1> for r in rows_reader], ys = [...]: the form
    csv_to_loadtxt reads. Also `rows = list(csv.reader(f))[1:]` (see _whole_reads)."""
    names = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name)}
    for node in list(trees.walk(tree)):        # xs, ys = [], []  ->  xs = []; ys = []
        for field in ("body", "orelse", "finalbody"):
            body = getattr(node, field, None)
            if isinstance(body, list) and any(_empty_lists(b) for b in body):
                out = []
                for b in body:
                    if _empty_lists(b):
                        out += [ast.copy_location(ast.Assign([ast.Name(t.id, ast.Store())], ast.List([], ast.Load())), b)
                                for t in b.targets[0].elts]
                    else:
                        out.append(b)
                setattr(node, field, out)
    holder = {}         # a statement -> (the list it is in, its index)
    for node in trees.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            for k, b in enumerate(stmts if isinstance(stmts, list) else []):
                if isinstance(b, ast.stmt):
                    holder[id(b)] = (getattr(node, field), k)
    for node in list(trees.walk(tree)):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            after = {}
            for i, st in enumerate(body):
                if not (isinstance(st, ast.With) and len(st.items) == 1 and _is_call(st.items[0].context_expr, "open")
                        and st.body):
                    continue
                if _whole_reads(node, body, i, st):
                    continue
                if not isinstance(st.body[-1], ast.For):
                    continue
                loop = st.body[-1]
                if not (isinstance(loop.target, ast.Name) and isinstance(loop.iter, ast.Name) and not loop.orelse):
                    continue
                var = loop.target.id
                lb = loop.body
                if len(lb) >= 2 and isinstance(lb[0], ast.If) and not lb[0].orelse and len(lb[0].body) == 1 \
                        and isinstance(lb[0].body[0], ast.Continue) and _blank_test(lb[0].test, var):
                    lb = lb[1:]
                alias, appends, ok = {}, [], True
                ints = set()
                for b in lb:
                    if _validation(b) or isinstance(b, ast.Pass):   # if len(vals) < 7: raise ValueError(...)
                        continue
                    if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name) \
                            and not appends and _ints_of(b.value, var):
                        ints.add(b.targets[0].id)       # vals = [int(v) for v in row]
                        continue
                    if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name) \
                            and not appends and _row_only(b.value, var) and b.targets[0].id != var:
                        sl = _floats_of(b.value, var)
                        full = isinstance(sl, ast.Slice) and sl.lower is None and sl.upper is None
                        alias[b.targets[0].id] = ast.Name(var, ast.Load()) if full else b.value
                    elif isinstance(b, ast.Expr) and isinstance(b.value, ast.Call) \
                            and isinstance(b.value.func, ast.Attribute) and b.value.func.attr == "append" \
                            and isinstance(b.value.func.value, ast.Name) and len(b.value.args) == 1 \
                            and not b.value.keywords:
                        e = b.value.args[0]
                        if ints:
                            e = _IntCols(ints, var).visit(copy.deepcopy(e))
                        for a, x in alias.items():
                            e = _Rename({}, {a: x}).visit(copy.deepcopy(e))
                        if not _row_only(e, var):
                            ok = False
                        appends.append((b.value.func.value.id, e))
                    else:
                        ok = False
                if not ok or not appends or len({a for a, _ in appends}) != len(appends):
                    continue
                inits = []

                def find_init(stmts, end, lst):
                    j = next((j for j in range(end - 1, -1, -1) if isinstance(stmts[j], ast.Assign)
                              and len(stmts[j].targets) == 1 and isinstance(stmts[j].targets[0], ast.Name)
                              and stmts[j].targets[0].id == lst), None)
                    if j is None or not (isinstance(stmts[j].value, ast.List) and not stmts[j].value.elts) \
                            or any(isinstance(n, ast.Name) and n.id == lst for b in stmts[j + 1:end] for n in trees.walk(b)):
                        return None
                    return j
                for lst, _ in appends:
                    j = find_init(st.body, len(st.body) - 1, lst)      # rows = [] inside the with
                    if j is not None:
                        inits.append((st.body, j))
                        continue
                    j = find_init(body, i, lst)
                    if j is not None:
                        inits.append((body, j))
                        continue
                    if isinstance(node, ast.Try) and field == "body" and id(node) in holder:
                        ob, oi = holder[id(node)]     # feats = [] before `try: with open(p) as f: ...`
                        j = None if oi >= len(ob) or ob[oi] is not node else find_init(ob, oi, lst)
                        if j is not None:
                            inits.append((ob, j))
                            continue
                    break
                else:
                    tmp = f"rows_{loop.iter.id}"
                    while tmp in names:
                        tmp += "_"
                    names.add(tmp)
                    raw = ast.ListComp(ast.Name(var, ast.Load()), [ast.comprehension(
                        ast.Name(var, ast.Store()), loop.iter, [ast.Name(var, ast.Load())], 0)])
                    st.body[-1] = ast.copy_location(ast.Assign([ast.Name(tmp, ast.Store())], raw), loop)
                    for stmts, j in inits:
                        if stmts is not st.body:
                            stmts[j] = ast.copy_location(ast.Pass(), stmts[j])
                    drop = {j for stmts, j in inits if stmts is st.body}
                    st.body = [b for k, b in enumerate(st.body) if k not in drop]
                    after[i] = [ast.copy_location(ast.Assign([ast.Name(lst, ast.Store())], ast.ListComp(e, [
                        ast.comprehension(ast.Name(var, ast.Store()), ast.Name(tmp, ast.Load()), [], 0)])), st)
                        for lst, e in appends]
            if after:
                out = []
                for i, st in enumerate(body):
                    out.append(st)
                    out += after.get(i, [])
                setattr(node, field, out)
    ast.fix_missing_locations(tree)


def csv_to_loadtxt(tree: ast.Module) -> list:
    """with open(p, newline="") as f: reader = csv.reader(f); next(reader); rows = [r for r in reader if r]
    -> rows = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2), a numeric matrix (blank lines skipped, as
    `if r` does); then [[float(v) for v in r[:8]] for r in rows] -> rows[:, :8], [int(float(r[8])) for r in rows]
    -> rows[:, 8].astype(np.int64). Only for a csv file of numbers read whole."""
    names = []
    _loop_reads(tree)

    class _With(ast.NodeTransformer):
        def visit_With(self, st):
            self.generic_visit(st)
            if len(st.items) != 1 or not _is_call(st.items[0].context_expr, "open") \
                    or not isinstance(st.items[0].optional_vars, ast.Name) or not st.items[0].context_expr.args:
                return st
            op = st.items[0].context_expr
            mode = op.args[1] if len(op.args) > 1 else next((k.value for k in op.keywords if k.arg == "mode"), None)
            if mode is not None and not (isinstance(mode, ast.Constant) and mode.value in ("r", "rt")):
                return st
            f = st.items[0].optional_vars.id
            reader, skip, rows, conv, header = None, 0, None, None, None
            for b in st.body:
                if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name) \
                        and _is_call(b.value, "reader") and len(b.value.args) == 1 and not b.value.keywords \
                        and isinstance(b.value.args[0], ast.Name) and b.value.args[0].id == f and reader is None:
                    reader = b.targets[0].id
                elif isinstance(b, ast.Expr) and _is_call(b.value, "next") and len(b.value.args) == 1 \
                        and isinstance(b.value.args[0], ast.Name) and b.value.args[0].id == reader and rows is None:
                    skip += 1
                elif isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name) \
                        and _is_call(b.value, "next") and len(b.value.args) == 1 and rows is None \
                        and isinstance(b.value.args[0], ast.Name) and b.value.args[0].id == reader \
                        and _only_len(tree, b.targets[0].id):
                    skip += 1           # header = next(reader), read only as len(header): the column count
                    header = b.targets[0].id
                elif isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name) \
                        and isinstance(b.value, ast.ListComp) and len(b.value.generators) == 1 and rows is None \
                        and isinstance(b.value.generators[0].iter, ast.Name) and b.value.generators[0].iter.id == reader \
                        and isinstance(b.value.generators[0].target, ast.Name):
                    g = b.value.generators[0]
                    var = g.target.id
                    if not all(_blank_skip(c, var) for c in g.ifs):
                        return st        # only `if r` (skip blank lines)
                    e = b.value.elt
                    if isinstance(e, ast.Name) and e.id == var:
                        conv = "raw"
                    elif _floats_of(e, var) is not None and isinstance(_floats_of(e, var), ast.Slice) \
                            and _floats_of(e, var).lower is None and _floats_of(e, var).upper is None:
                        conv = "float"
                    elif _whole_row_of(e, var, "int"):
                        conv = "int"     # [[int(v) for v in row] for row in reader]: a matrix of int64
                    else:
                        return st
                    rows = b.targets[0].id
                else:
                    return st
            if reader is None or rows is None or skip > 1:
                return st
            call = ast.Call(_np("loadtxt"), [op.args[0]],
                            [ast.keyword("delimiter", ast.Constant(",")), ast.keyword("skiprows", ast.Constant(skip)),
                             ast.keyword("ndmin", ast.Constant(2))])
            if conv == "int":
                call = ast.Call(ast.Attribute(call, "astype", ast.Load()), [_np("int64")], [])
            else:
                names.append(rows)
            out = ast.Assign([ast.Name(rows, ast.Store())], call)
            if header is not None:
                headers[header] = rows
            return ast.copy_location(out, st)
    headers: dict = {}
    _With().visit(tree)

    class _Len(ast.NodeTransformer):     # len(header) -> rows.shape[1]
        def visit_Call(self, c):
            self.generic_visit(c)
            if isinstance(c.func, ast.Name) and c.func.id == "len" and len(c.args) == 1 \
                    and isinstance(c.args[0], ast.Name) and c.args[0].id in headers:
                return ast.copy_location(ast.Subscript(ast.Attribute(ast.Name(headers[c.args[0].id], ast.Load()),
                                                                     "shape", ast.Load()), ast.Constant(1), ast.Load()), c)
            return c
    if headers:
        _Len().visit(tree)
        ast.fix_missing_locations(tree)
    if not names:
        return []
    while True:          # data = rows: another name for the matrix
        more = [n.targets[0].id for n in trees.walk(tree) if isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Name) and n.value.id in names
                and n.targets[0].id not in names]
        if not more:
            break
        names += more

    class _Cols(ast.NodeTransformer):
        def visit_ListComp(self, c):
            self.generic_visit(c)
            if len(c.generators) != 1:
                return c
            g = c.generators[0]
            if not (isinstance(g.iter, ast.Name) and g.iter.id in names and isinstance(g.target, ast.Name)
                    and all(isinstance(x, ast.Name) and x.id == g.target.id for x in g.ifs)):
                return c
            col = _column_of(c.elt, g.target.id)
            if col is None:
                return c
            idx, as_int = col
            sub = ast.Subscript(ast.Name(g.iter.id, ast.Load()),
                                ast.Tuple([ast.Slice(None, None, None), copy.deepcopy(idx)], ast.Load()), ast.Load())
            out = ast.Call(ast.Attribute(sub, "astype", ast.Load()), [_np("int64")], []) if as_int else sub
            return ast.copy_location(out, c)
    _Cols().visit(tree)
    ast.fix_missing_locations(tree)
    return names
