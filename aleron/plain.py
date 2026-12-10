"""A program in Python that goes beyond the Python Aleron knows (`yield`, `json`, inheritance, ...).

Aleron does not refuse it: it checks what can be checked without knowing every type, and runs it with Python, fenced in
(guard.py). What is checked:

  safety     everything in pysafe.py: no processes, no network, no secrets, no code built at run time
  names      a name nobody defined (E0101), a value nobody reads (W0108)
  calls      too many, missing or unknown arguments of the program's own functions and classes (E0202)
  attributes `self.x` that the class never sets (E0101)
  PyTorch    shapes, dtypes and method, as `aleron from-python` checks them
"""
from __future__ import annotations

import ast
import builtins
import symtable

from . import trees
from .diagnostics import Diag

_OWN = {"__name__", "__file__", "__doc__", "__builtins__", "__spec__", "__package__", "__annotations__"}


def check(src: str, path: str | None, imports_all=False) -> list | None:
    """What is wrong with this Python program; None if it is not Python at all. imports_all: it must import what it uses."""
    try:
        tree = ast.parse(src)
        table = symtable.symtable(src, path or "<main>", "exec")
    except (SyntaxError, ValueError):
        return None
    from . import given
    from .guard import allowed_hosts
    from .pysafe import safety_checks, safety_tree
    lacks = [] if imports_all else given.missing(src, tree)
    if lacks:                       # what it uses without importing it
        unsafe = safety_checks("; ".join(lacks) + "\n" + src, allowed_hosts())
        for d in unsafe:
            d.line -= 1
    else:
        unsafe = []
    unsafe = unsafe or ([here(d, f, path) for f, d in safety_tree([path], allowed_hosts())] if path else
                        safety_checks(src, allowed_hosts()))
    whole = given.program(src) if lacks else tree
    known = {n for text in lacks for n in given.gives(text)}
    from . import unset
    if unsafe:                      # (the shapes of a PyTorch program are found by running a part of it)
        out = names(tree, table, known) + calls(tree) + attributes(tree) + unset.find(tree)
        return sorted(unsafe + out + types(whole, path, {(d.line, d.code) for d in out}), key=lambda d: (d.line, d.col))
    out = names(tree, table, known) + calls(tree) + attributes(tree) + unset.find(tree)
    out += lost(tree) + keys(tree)
    out += types(whole, path, {(d.line, d.code) for d in out})
    if path and any(m == "torch" or m.startswith("torch.") for m in imports(tree)):
        out += pytorch(path)
    return sorted(out, key=lambda d: (d.line, d.col))


def lost(tree) -> list:
    """A function whose value is used, and whose last line works something out that nobody gets: no `return`."""
    empty = {n.name for n in trees.walk(tree) if isinstance(n, ast.FunctionDef) and not n.decorator_list and isinstance(n.body[0], ast.Pass)}
    alone = {id(n.value.func) for n in trees.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)}
    used = {n.id if isinstance(n, ast.Name) else n.attr for n in trees.walk(tree) if isinstance(n, (ast.Name, ast.Attribute)) and id(
        n) not in alone}
    out = []
    names = [n.name for n in trees.walk(tree) if isinstance(n, ast.FunctionDef)]
    if any(isinstance(n, ast.ClassDef) and n.name not in used for n in trees.walk(tree)):
        empty = set()                    # a class for others to build on
    for n in trees.walk(tree):
        if isinstance(n, ast.Call) and id(n.func) not in alone and isinstance(n.func, (ast.Name, ast.Attribute)):
            name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func.value, ast.Name) and n.func.value.id == "self" else ""
            if name in empty and names.count(name) == 1:
                empty.discard(name)
                out.append(Diag("E0201", f"`{name}` gives nothing back: there is nothing in it but `pass`", n.lineno, n.col_offset + 1))
        if isinstance(n, ast.FunctionDef) and n.name in used and isinstance(s := n.body[-1], ast.Expr) and isinstance(s.value, (
                ast.Compare, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.IfExp, ast.JoinedStr, ast.List, ast.Tuple, ast.Dict, ast.Name)):
            out.append(Diag("E0201", f"`{n.name}` gives nothing back: its last line has no `return`", s.lineno, s.col_offset + 1,
                            fix="write `return` in front of it"))
    return out


FROM_OUTSIDE = {"json", "csv", "pickle", "marshal", "shelve", "configparser", "tomllib", "yaml", "sqlite3", "argparse", "string",
                "plistlib", "xml", "requests", "urllib", "http", "dataclasses", "typing", "ast", "inspect", "struct", "re"}


def keys(tree) -> list:
    """c["misses"] += 1, where nothing in the program ever puts "misses" into a dict: c is made by a literal that has
    the other keys that the program reads from it."""
    if any(m.split(".")[0] in FROM_OUTSIDE for m in imports(tree)):
        return []
    read: dict = {}                          # variable -> key -> the first place that reads it
    slices, loose, texts, made = set(), set(), [], []
    changed = {id(n.target) for n in trees.walk(tree) if isinstance(n, ast.AugAssign)}
    for n in trees.walk(tree):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            fixed = isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)
            if fixed and (isinstance(n.ctx, ast.Load) or id(n) in changed):
                slices.add(id(n.slice))
                read.setdefault(n.value.id, {}).setdefault(n.slice.value, n)
            elif not fixed and not isinstance(n.ctx, ast.Load):
                loose.add(n.value.id)        # c[k] = 1: any key
        elif isinstance(n, ast.Dict) and len(n.keys) > 1:
            if any(k is None for k in n.keys):
                return []                    # {**a, ...}
            made.append({k.value for k in n.keys if isinstance(k, ast.Constant)})
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == "dict" and (n.args or n.keywords) or isinstance(f, ast.Attribute) and f.attr == "update":
                return []
        elif isinstance(n, ast.DictComp):
            return []
    for n in trees.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in slices:
            texts.append(n.value)
    out = []
    for v, ks in read.items():
        if v in loose:
            continue
        for k, n in ks.items():
            others = ks.keys() - {k}
            if len(others) > 1 and not any(k in t for t in texts) and any(others <= m for m in made):
                out.append(Diag("E0101", f"nothing puts {k!r} into `{v}`", n.lineno, n.col_offset + 1))
    return out


def here(d: Diag, file: str, path: str) -> Diag:
    """A problem of a file that the program imports, told at the top of the program."""
    if file != path:
        d.msg, d.line, d.col = f"{file}:{d.line}: {d.msg}", 1, 1
    return d


def types(tree, path: str | None, known=frozenset(), implicit=False) -> list:
    """What following the program with kinds of values finds (pytypes.py), without what is already known."""
    from . import pytypes
    import os
    files = [f.rsplit(".", 1)[0] for f in os.listdir(os.path.dirname(os.path.abspath(path)))] if path and os.path.exists(path) else []
    try:
        return [d for d in pytypes.find(tree, files, implicit) if (d.line, d.code) not in known]
    except Exception:                           # a fault of the checker is not one of the program
        if os.environ.get("ALERON_STRICT"):
            raise
        return []


def imports(tree) -> set:
    out = set()
    for n in trees.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
    return out


def pytorch(path: str) -> list:
    """The findings of `aleron from-python`, unless it cannot read the program."""
    import contextlib
    import io
    import json
    import os
    import tempfile
    from types import SimpleNamespace
    from . import diagnostics, guard
    from .cli import cmd_from_python
    out, files = io.StringIO(), list(diagnostics.FILES)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
        try:
            cmd_from_python(SimpleNamespace(file=path, json=True, output=os.path.join(tmp, "out.ale"),
                                            allow_net=sorted(guard.allowed_hosts() - guard.LOOPBACK)))
        except Exception:                        # a fault of the translator is not one of the program
            return []
        finally:
            diagnostics.FILES[:] = files
    try:
        found = json.loads(out.getvalue())["diagnostics"]
    except (ValueError, KeyError):               # X0001: it cannot be translated
        return []
    return [Diag(d["code"], d["msg"], d["line"], d["col"], d.get("expected"), d.get("got"), d.get("fix"))
            for d in found]


def suggest(name: str, known) -> str | None:
    import difflib
    near = difflib.get_close_matches(name, list(known), 1, 0.7)
    return f"did you mean `{near[0]}`?" if near else None


def names(tree, table, given=frozenset()) -> list:
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in trees.walk(tree)):
        return []
    known = set(dir(builtins)) | _OWN | given
    tables = [table]
    for t in tables:
        tables += t.get_children()
        for s in t.get_symbols():
            if (t is table or s.is_declared_global()) and (s.is_assigned() or s.is_imported() or s.is_namespace()):
                known.add(s.get_name())
    only, loose = comprehended(tree)
    known -= only - set(dir(builtins)) - _OWN - given
    unknown = set()
    for t in tables:
        for s in t.get_symbols():
            if s.is_referenced() and s.get_name() not in known and (s.get_name() not in only if t is table else s.is_global()):
                unknown.add(s.get_name())
    if any(isinstance(n, ast.Name) and n.id in ("globals", "exec", "vars") or isinstance(n, ast.Attribute) and n.attr == "_convert_" or
           isinstance(n, ast.FunctionDef) and n.name == "__getattr__" for n in trees.walk(tree)):
        unknown, loose = set(), []              # a program that makes names
    out, told = [], set()
    uses = sorted((n for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)),
                  key=lambda n: (n.lineno, n.col_offset))
    defined = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for n in uses:
        if n.id in unknown - told and not local(tree, n) and (n.id not in only or scopes(tree, n)):
            told.add(n.id)
            out.append(Diag("E0101", f"unknown name `{n.id}`", n.lineno, n.col_offset + 1,
                            fix=suggest(n.id, (known | defined) - set(dir(builtins)) - {n.id})))
    for n in loose:
        if n.id not in known | told:
            told.add(n.id)
            out.append(Diag("E0101", f"unknown name `{n.id}`", n.lineno, n.col_offset + 1, fix=suggest(n.id, known - set(dir(builtins)))))
    for t in tables:
        if t.get_type() == "function" or str(t.get_type()).lower().endswith("function"):
            out += unused(tree, t)
    return out


def comprehended(tree) -> tuple:
    """The module's names that only a comprehension has, and the uses of such a name outside of it: the symbol table
    of Python 3.12 and later counts them as variables of the function that the comprehension is in."""
    loose: list = []

    def look(scope, around):
        real, own, loads = set(), set(), []
        a = getattr(scope, "args", None)
        for x in (*a.args, *a.posonlyargs, *a.kwonlyargs, a.vararg, a.kwarg) if a else ():
            if x:
                real.add(x.arg)
        inner = []

        def visit(n, inside):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                real.add(n.name)
                for x in n.decorator_list:
                    visit(x, inside)
                if isinstance(n, ast.ClassDef):
                    for x in n.body:
                        (inner.append(x) if isinstance(x, ast.FunctionDef) else None)
                else:
                    inner.append(n)
                return
            if isinstance(n, ast.Lambda):
                return
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                visit(n.generators[0].iter, inside)
                mine = {x.id for g in n.generators for x in trees.walk(g.target) if isinstance(x, ast.Name)}
                own.update(mine)
                for x in [*(g.iter for g in n.generators[1:]), *(x for g in n.generators for x in g.ifs),
                          *([n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt])]:
                    visit(x, inside | mine)
                return
            if isinstance(n, ast.Name):
                if isinstance(n.ctx, ast.Load):
                    if n.id not in inside:
                        loads.append(n)
                else:
                    real.add(n.id)
                return
            for x in getattr(n, "names", ()) if isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)) else ():
                real.add(x if isinstance(x, str) else (x.asname or x.name).split(".")[0])
            for f in ("name", "rest"):
                if isinstance(getattr(n, f, None), str):
                    real.add(getattr(n, f))
            for x in ast.iter_child_nodes(n):
                visit(x, inside)

        for s in scope.body:
            visit(s, frozenset())
        only = own - real
        loose.extend(n for n in loads if n.id in only and n.id not in around)
        for f in inner:
            look(f, around | (real if scope is not tree else set()))
        return only

    return look(tree, frozenset()), sorted(loose, key=lambda n: (n.lineno, n.col_offset))


def scopes(tree, n):
    """The functions around a node, the innermost last."""
    return [f for f in trees.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            and f.lineno <= n.lineno <= (f.end_lineno or f.lineno)
            and (f.lineno, f.col_offset) <= (n.lineno, n.col_offset)]


def local(tree, n) -> bool:
    """Is this use of a name that some other function lacks one of a variable of its own function?"""
    for f in scopes(tree, n):
        a = f.args
        if n.id in {x.arg for x in (*a.args, *a.posonlyargs, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg)))}:
            return True
        if any(isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) and x.id == n.id
               or isinstance(x, ast.FunctionDef) and x is not f and x.name == n.id
               or isinstance(x, ast.ExceptHandler) and x.name == n.id for x in trees.walk(f)):
            return True
    return False


def unused(tree, t) -> list:
    out = []
    inner = list(t.get_children())          # (a variable that a function inside reads)
    for x in inner:
        inner += x.get_children()
    read = {s.get_name() for x in inner for s in x.get_symbols() if s.is_free()}
    gone = {s.get_name() for s in t.get_symbols()
            if s.is_local() and s.is_assigned() and not s.is_referenced() and not s.is_parameter()
            and s.get_name() not in read and not s.is_namespace() and not s.is_imported() and not s.get_name().startswith("_")}
    if not gone:
        return out
    f = next((f for f in trees.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == t.get_name()
              and f.lineno == t.get_lineno()), None)
    if f is not None:               # (symtable overlooks what only a comprehension reads)
        gone -= {n.id for n in trees.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    for n in trees.walk(f) if f is not None else ():
        x = n.targets[0] if isinstance(n, ast.Assign) and len(n.targets) == 1 else None
        if isinstance(x, ast.Name) and x.id in gone:
            gone.discard(x.id)
            out.append(Diag("W0108", f"`{x.id}` is never read", x.lineno, x.col_offset + 1,
                            fix=f"use it, or name it `_{x.id}`"))
    return out


def once(tree) -> dict:
    """The functions and classes that are defined once, at the top of the file, and whose name means nothing else."""
    out, seen = {}, set()
    for n in trees.walk(tree):
        bound = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound = [n.name]
        elif isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            bound = [n.id]
        elif isinstance(n, ast.arg):
            bound = [n.arg]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound = [(a.asname or a.name).split(".")[0] for a in n.names]
        for b in bound:
            if b in seen:
                out[b] = None
            else:
                seen.add(b)
                out[b] = n if n in tree.body and isinstance(n, (ast.FunctionDef, ast.ClassDef)) else None
    return {k: v for k, v in out.items() if v is not None}


def calls(tree) -> list:
    out = []
    fns = once(tree)
    for n in trees.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Name) or n.func.id not in fns:
            continue
        f, skip = fns[n.func.id], 0
        if isinstance(f, ast.ClassDef):
            if f.bases or f.keywords or f.decorator_list:
                continue
            f, skip = next((m for m in f.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None), 1
            if f is None:
                continue
        why = None if f.decorator_list else mismatch(f.args, skip, n)
        if why:
            out.append(Diag("E0202", f"`{n.func.id}` {why}", n.lineno, n.col_offset + 1))
    for c in fns.values():              # self.method(...)
        if not isinstance(c, ast.ClassDef) or c.bases:
            continue
        own = {}
        for m in c.body:
            if isinstance(m, ast.FunctionDef):
                own[m.name] = None if m.name in own or m.decorator_list else m
        for n in trees.walk(c):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                    and n.func.value.id == "self" and own.get(n.func.attr) is not None:
                why = mismatch(own[n.func.attr].args, 1, n)
                if why:
                    out.append(Diag("E0202", f"`self.{n.func.attr}` {why}", n.lineno, n.col_offset + 1))
    return out


def mismatch(a: ast.arguments, skip: int, call: ast.Call) -> str | None:
    if any(isinstance(x, ast.Starred) for x in call.args) or any(k.arg is None for k in call.keywords):
        return None
    pos = [x.arg for x in (*a.posonlyargs, *a.args)][skip:]
    only = [x.arg for x in a.kwonlyargs]
    if len(call.args) > len(pos) and a.vararg is None:
        return f"takes {len(pos)} argument(s), got {len(call.args)}"
    given = set(pos[:len(call.args)])
    for k in call.keywords:
        if k.arg not in pos + only and a.kwarg is None:
            return f"has no parameter `{k.arg}`"
        given.add(k.arg)
    free = set(pos[len(pos) - len(a.defaults):] if a.defaults else []) | {
        x for x, d in zip(only, a.kw_defaults) if d is not None}
    missing = [x for x in pos + only if x not in given | free]
    return f"needs `{missing[0]}`" if missing else None


def attributes(tree) -> list:
    """`self.x` in a class without a base, when nothing in the file gives an object an `x`."""
    out = []
    asked = {n.args[1].value for n in trees.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hasattr" and len(
        n.args) > 1 and isinstance(n.args[1], ast.Constant)}
    below = {b.id for c in trees.walk(tree) if isinstance(c, ast.ClassDef) for b in c.bases if isinstance(b, ast.Name)}
    added = {id(n.target) for n in trees.walk(tree) if isinstance(n, ast.AugAssign)}        # `self.n += 1` needs one
    stored = {n.attr for n in trees.walk(tree) if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load) and id(n) not in added}
    if any(isinstance(n, ast.Name) and n.id in ("setattr", "getattr") or
           isinstance(n, ast.FunctionDef) and n.name in ("__getattr__", "__getattribute__") for n in trees.walk(tree)):
        return out
    made = {n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - {
        b.id for c in trees.walk(tree) if isinstance(c, ast.ClassDef) for b in c.bases if isinstance(b, ast.Name)}
    for c in (n for n in trees.walk(tree) if isinstance(n, ast.ClassDef) and not n.bases and not n.keywords):
        if c.name not in made:           # (a part of other classes, which have the rest)
            continue
        if any(trees.text(d.func if isinstance(d, ast.Call) else d).split(".")[-1] not in ("dataclass", "total_ordering") for d in c.decorator_list):
            continue
        where = tree if c.name in below else c          # (another class may have what its base reads)
        own = stored | asked | {m.name for m in trees.walk(where) if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))} | {
            x.id for x in trees.walk(where) if isinstance(x, ast.Name) and not isinstance(x.ctx, ast.Load)} | {
            (a.asname or a.name).split(".")[0] for x in c.body if isinstance(x, (ast.Import, ast.ImportFrom)) for a in x.names}
        for s in c.body:
            if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "__slots__":
                own |= {x.value for x in trees.walk(s.value) if isinstance(x, ast.Constant)}
        for n in trees.walk(c):
            if isinstance(n, ast.Attribute) and (isinstance(n.ctx, ast.Load) or id(n) in added) and isinstance(n.value, ast.Name) \
                    and n.value.id == "self" and n.attr not in own and not n.attr.startswith("__"):
                out.append(Diag("E0101", f"class `{c.name}` has no `{n.attr}`", n.lineno, n.col_offset + 1,
                                fix=suggest(n.attr, own)))
    return out
