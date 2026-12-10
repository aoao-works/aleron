"""Pipeline: source -> tokens -> AST -> checked AST -> Python."""
from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field

from . import trees
from . import ast as A
from . import flow
from . import failures, given, inout, lift
from . import lint
from . import scopes
from .checker import Checker
from .codegen import generate
from . import diagnostics
from .diagnostics import LINE_OFFSET, Diag, AleronError
from .lexer import lex
from .parser import parse


@dataclass
class Result:
    prog: A.Program | None
    checker: Checker | None
    diags: list[Diag] = field(default_factory=list)
    beyond: Diag | None = None      # set for a Python program checked by plain.py: what Aleron does not know in it
    python: bool = False            # Aleron knows all of it, but it is a Python program: it means what Python says

    @property
    def ok(self) -> bool:
        return not any(d.severity == "error" for d in self.diags)


def load(src: str, path: str | None) -> tuple[A.Program | None, list[Diag]]:
    """Parse a file and, recursively, the files it `use`s (each once) into one program.
    The `main` of a used file is left out, so a library can keep a `main` that tests it."""
    files = [os.path.normpath(path) if path else "<main>"]
    diagnostics.FILES[:] = files
    seen = {files[0]}
    items: list = []
    diags: list[Diag] = []

    def visit(text: str, k: int, base: str) -> bool:
        try:
            toks = lex(text)
            for t in toks:
                t.line += k * LINE_OFFSET
            prog = parse(toks)
        except AleronError as e:
            diags.append(e.diag)
            return False
        for it in prog.items:
            if getattr(it, "extern", None) is not None:     # extern "lib.py": relative to the declaring file
                it.pyfile = os.path.normpath(os.path.join(base, it.extern))
            if isinstance(it, A.Use):
                p = os.path.normpath(os.path.join(base, it.path))
                if p in seen:
                    continue
                seen.add(p)
                try:
                    with open(p, encoding="utf-8") as f:
                        sub = f.read()
                except OSError as ex:
                    diags.append(Diag("E0103", f"cannot read used file \"{it.path}\" ({ex.strerror or ex})",
                                      it.line, it.col, fix=f"a path relative to this file; looked for {p}"))
                    continue
                files.append(p)
                diagnostics.FILES[:] = files
                visit(sub, len(files) - 1, os.path.dirname(p))
            elif not (k and isinstance(it, A.FnDef) and it.name == "main"):
                items.append(it)
        return True

    ok = visit(src, 0, os.path.dirname(path) if path else ".")
    return (A.Program(items, line=1, col=1) if ok or items else None), diags


def place(diags: list[Diag]) -> list[Diag]:
    for d in diags:
        f, d.line = diagnostics.split_line(d.line)
        d.file = d.file or f
    return diags


def analyze(src: str, path: str | None = None) -> Result:
    try:
        return learning(src, examine(src, path))
    except Exception:                        # a fault of the checker: a Python program is checked and run as Python
        if os.environ.get("ALERON_STRICT") or (r := as_python(src, path)) is None:
            raise
        return r


def learning(src: str, r: Result) -> Result:
    """The mistakes of machine learning that leave a program running (mllint.py)."""
    if ("nn." in src or "cross_entropy" in src or "torch" in src or ".std(" in src) and len(diagnostics.FILES) <= 1:
        import ast
        from . import mllint
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError):
            return r
        told = {d.line for d in r.diags}
        r.diags += [d for d in mllint.check(tree) if d.line not in told]
    return r


def as_python(src: str, path: str | None) -> Result | None:
    return plain_python(src, path, [Diag("E0001", "", 1, 1)])


def examine(src: str, path: str | None) -> Result:
    if ("nn." in src or "torch" in src) and given.torch_style(src):
        r = None
        try:                                 # PyTorch that Aleron can read: its shapes are checked, and it starts faster
            r = native(src, path)
            if r.ok or any(d.code[:3] in ("E03", "E06", "E07") for d in r.diags):
                return r
        except Exception:
            if os.environ.get("ALERON_STRICT"):
                raise
        return as_python(src, path) or r or native(src, path)
    return native(src, path)


def native(src: str, path: str | None) -> Result:
    prog, diags = load(src, path)
    if prog is None or any(d.severity == "error" for d in diags):
        return plain_python(src, path, [d for d in diags if d.code == "E0001"]) or Result(None, None, place(diags))
    failures.mark(prog)
    lift.lift(prog)
    inout.mark(prog)
    scopes.declare(prog)
    chk, diags = check(prog)
    if chk.beyond and (r := plain_python(src, path, chk.beyond)):
        return r
    if not any(d.severity == "error" for d in diags):   # data-flow checks need a well-typed program
        diags = diags + flow.check(prog, chk)
        if not any(d.severity == "error" for d in diags):
            diags += chk.check_unused() + lint.check(prog, chk)
        diags = sorted(diags, key=lambda d: (d.line, d.col))
        if not any(d.severity == "error" for d in diags) and (beyond := chk.vague or unlike(src)) and (
                r := plain_python(src, path, beyond)):
            return r
    errors = [d for d in diags if d.severity == "error"]
    if errors and all((d.code == "E0101" or d.code.startswith("E02")) and not d.msg.startswith("cannot compare") for d in errors) \
            and (tree := ast_of(src)) is not None and not own_returns(tree):
        r = plain_python(src, path, errors)  # a type that Aleron has no better idea of: is it wrong in Python as well?
        if r is not None and r.ok:
            return r
    told, python = {d.line for d in place(diags)}, False
    if not any(d.severity == "error" for d in diags) and len(diagnostics.FILES) == 1 and (tree := ast_of(src)) is not None:
        from . import plain              # it is Python too: it is also followed the way Python would run it
        if chk.pyfiles or interpolates(src) or own_returns(tree) or given.lone_main(tree):
            more = plain.types(tree, path, implicit=True)
        else:
            more = plain.check(src, path)
            python = not any(d.severity == "error" for d in more)
        diags += [d for d in more if d.line not in told]
    return Result(chk.prog, chk, diags + extern_safety(chk), python=python)


def ast_of(src: str):
    """The tree of a program that is Python, with nothing in it that only Aleron has."""
    import ast
    import builtins
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    from . import given
    from .builtins import BUILTINS
    own = given.OTHER.keys() - BUILTINS.keys() | {n.id for n in trees.walk(tree) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)} | {
        n.name for n in trees.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | {
        a.arg for a in trees.walk(tree) if isinstance(a, ast.arg)} | {
        (a.asname or a.name).split(".")[0] for n in trees.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    if any(isinstance(n, ast.Name) and n.id not in own and not hasattr(builtins, n.id) for n in trees.walk(tree)):
        return None                             # it calls something that only Aleron has
    return tree


def unlike(src: str) -> list:
    """What Aleron knows but does in its own way, in a program that is Python: it runs as Python does it."""
    import ast
    if (tree := ast_of(src)) is None or own_returns(tree):
        return []

    def own(n) -> bool:
        if isinstance(n, ast.Name):
            return n.id in ("set", "frozenset")
        if isinstance(n, ast.Call):
            f = n.func
            return (isinstance(f, ast.Attribute) and f.attr == "groups" or
                    isinstance(f, ast.Name) and f.id == "round" and len(n.args) == 2 and isinstance(n.args[1], ast.UnaryOp))
        return isinstance(n, (ast.Set, ast.SetComp)) or (
            isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and isinstance(n.right, ast.UnaryOp))

    return [Diag("E0001", "", n.lineno, n.col_offset + 1) for n in trees.walk(tree) if own(n)][:1]


def own_returns(tree) -> bool:
    """Does the program use what a function gives without a `return`, as only Aleron has it?"""
    import ast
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
    import ast
    from .lexer import _FSTR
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


def plain_python(src: str, path: str | None, beyond: list) -> Result | None:
    """A Python program with something in it that Aleron does not know (`beyond`)."""
    if not beyond or len(diagnostics.FILES) > 1 or interpolates(src):
        return None
    from . import plain
    found = plain.check(src, path)
    from .builtins import BUILTINS
    mine = {f"unknown name `{n}`" for n in BUILTINS}
    return None if found is None or any(d.msg in mine for d in found) else Result(None, None, found, place(beyond)[0])


def check(prog: A.Program) -> tuple:
    """What the fields of a class hold comes from the values they get: a program with classes is checked until that
    is known."""
    if not any(getattr(it, "cls", False) for it in prog.items):
        chk = Checker(prog)
        return chk, chk.check()
    known: dict = {}
    for _ in range(5):
        chk = Checker(copy.deepcopy(prog), known)
        diags = chk.check()
        if {k: {f: str(t) for f, t in v.items()} for k, v in chk.struct_fields.items()} == \
                {k: {f: str(t) for f, t in v.items()} for k, v in known.items()}:
            break
        known = {k: dict(v) for k, v in chk.struct_fields.items()}
    return chk, diags


def extern_safety(chk) -> list[Diag]:
    """What the Python behind `extern` may not do (pysafe.py): found before any of it runs."""
    if not chk.pyfiles or os.environ.get("ALERON_TRUST_EXTERN"):
        return []
    from .guard import allowed_hosts
    from .pysafe import safety_tree
    out = []
    for path, d in safety_tree([p for p, tree in chk.pyfiles.items() if tree is not None], allowed_hosts()):
        d.file = path
        out.append(d)
    return out


def build(src: str, path: str | None = None) -> tuple[str | None, Result]:
    r = analyze(src, path)
    if not r.ok:
        return None, r
    if r.beyond is not None:
        return src, r
    try:
        return generate(r.prog, r.checker), r
    except Exception:
        if os.environ.get("ALERON_STRICT") or (p := as_python(src, path)) is None:
            raise
        return (src if p.ok else None), p
