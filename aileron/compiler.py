"""Pipeline: source -> tokens -> AST -> checked AST -> Python."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import ast as A
from . import flow
from .checker import Checker
from .codegen import generate
from . import diagnostics
from .diagnostics import LINE_OFFSET, Diag, AileronError
from .lexer import lex
from .parser import parse


@dataclass
class Result:
    prog: A.Program | None
    checker: Checker | None
    diags: list[Diag] = field(default_factory=list)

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
        except AileronError as e:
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
    prog, diags = load(src, path)
    if prog is None or any(d.severity == "error" for d in diags):
        return Result(None, None, place(diags))
    chk = Checker(prog)
    diags = chk.check()
    if not any(d.severity == "error" for d in diags):   # data-flow checks need a well-typed program
        diags = diags + flow.check(prog, chk)
        if not any(d.severity == "error" for d in diags):
            diags += chk.check_unused()
        diags = sorted(diags, key=lambda d: (d.line, d.col))
    return Result(prog, chk, place(diags))


def build(src: str, path: str | None = None) -> tuple[str | None, Result]:
    r = analyze(src, path)
    if not r.ok:
        return None, r
    return generate(r.prog, r.checker), r
