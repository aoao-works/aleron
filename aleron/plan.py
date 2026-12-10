"""Choose a backend for `aleron run` from a static estimate of the work.

numpy starts in ~0.1 s, torch in ~1.5 s (import), but torch computes much faster. For a small program the
start-up dominates, so numpy finishes first; for a large one torch does. The estimate:

    work = 3 (forward + backward) * per-row multiply-adds (from the checked layer and `@` shapes)
           * rows of data (CSV size / line length, or the first dim of randn/zeros/... shapes)
           * epochs (the largest product of constant `for` bounds in one loop nest)

Epochs count every iteration, so early stopping makes the estimate an upper bound. Anything unknown chooses
torch. Break-even: numpy takes ~0.25 s + t, torch ~1.9 s + t/3 (t = numpy compute time), so numpy wins while
t < ~2.4 s.
"""
from __future__ import annotations

import dataclasses
import os

from . import ast as A
from .scopes import REBOUND

CONV_COST = 0.5                   # im2col + GEMM convolution, relative to plain matmul (measured on fusion)
NUMPY_BUDGET = 2.5e9              # weighted multiply-adds numpy does in about a second (measured, 2 threads)
NUMPY_MAX_SECONDS = 2.4          # break-even against torch's start-up (see above)
GENERATORS = {"randn", "zeros", "ones", "randint"}


def _walk(node):
    if isinstance(node, list):
        for x in node:
            yield from _walk(x)
    elif isinstance(node, tuple):
        for x in node:
            yield from _walk(x)
    elif dataclasses.is_dataclass(node):
        yield node
        for f in dataclasses.fields(node):
            yield from _walk(getattr(node, f.name))


def _static_int(e, chk):
    if isinstance(e, A.Num):
        return e.value
    if isinstance(e, A.Name) and e.name in chk.consts and isinstance(chk.consts[e.name][1], int):
        return chk.consts[e.name][1]
    d = chk.dim_of_expr(e) if isinstance(e, (A.Binary, A.Unary)) else None
    return d.value() if d is not None and d.is_const() else None


def _static_str(e, chk):
    if isinstance(e, A.StrLit):
        return e.value
    if isinstance(e, A.Name) and e.name in chk.consts and isinstance(chk.consts[e.name][1], str):
        return chk.consts[e.name][1]
    return None


def _csv_rows(path: str) -> int | None:
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(65536)
    except OSError:
        return None
    lines = head.splitlines()[:50]
    if not lines:
        return 0
    return int(size / (sum(len(l) + 1 for l in lines) / len(lines)))


def _arguments(prog, chk) -> dict:
    """The largest Int each parameter is given by a call or by its default (`for i in range(steps)`)."""
    fns = {it.name: it for it in prog.items if isinstance(it, A.FnDef)}
    out: dict = {}

    def note(p, e):
        v = _static_int(e, chk) if e is not None else None
        if v is not None:
            out[p] = max(out.get(p, 1), v)
    for fn in fns.values():
        for p in fn.params:
            note(p.name, p.default)
    for n in _walk(prog.items):
        if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.name in fns:
            names = [p.name for p in fns[n.func.name].params]
            for p, e in [*zip(names, n.args), *n.kwargs]:
                note(p, e)
    return out


def _epochs(node, chk, given: dict) -> int:
    """Largest product of constant `for` bounds along one nest of loops."""
    best = 1
    for n in _walk(node):
        if isinstance(n, A.For):
            if n.end is None:
                own = len(n.start.items) if isinstance(n.start, A.ListLit) else 1
            else:
                a, b = (given.get(x.name.removesuffix(REBOUND)) if isinstance(x, A.Name) and v is None else v
                        for x, v in ((n.start, _static_int(n.start, chk)), (n.end, _static_int(n.end, chk))))
                own = b - a if a is not None and b is not None and b > a else 1
            best = max(best, own * max((_epochs(s, chk, given) for s in n.body.stmts), default=1))
    return best


def estimate(prog: A.Program, chk, cwd: str = ".") -> dict:
    lin = sum(w for k, w in chk.work.values() if k != "conv")
    conv = sum(w for k, w in chk.work.values() if k == "conv")
    rows, unknown = 0, []
    # data files: every string literal or constant naming a .csv (paths often reach read_csv through a parameter)
    paths = {n.value for n in _walk(prog.items) if isinstance(n, A.StrLit) and n.value.endswith(".csv")}
    paths |= {v for _, v, _ in chk.consts.values() if isinstance(v, str) and v.endswith(".csv")}
    reads = any(isinstance(n, A.Call) and getattr(n, "target", None) == "read_csv" for n in _walk(prog.items))
    if reads and not paths:
        unknown.append("read_csv path")
    for p in sorted(paths):
        r = _csv_rows(os.path.join(cwd, p))
        if r is not None:
            rows += r
    for n in _walk(prog.items):
        if not isinstance(n, A.Call) or getattr(n, "kind", None) != "builtin":
            continue
        if n.target in GENERATORS and n.args and isinstance(n.args[0], A.ListLit) and len(n.args[0].items) >= 2:
            r = _static_int(n.args[0].items[0], chk)
            if r is None:
                unknown.append(n.target)
            else:
                rows += r
    given = _arguments(prog, chk)
    epochs = max((_epochs(it.body, chk, given) for it in prog.items if isinstance(it, A.FnDef)), default=1)
    work = 3 * (lin + CONV_COST * conv) * max(rows, 1) * epochs
    return {"work": work, "rows": rows, "epochs": epochs, "per_row": lin + conv, "unknown": unknown,
            "numpy_seconds": work / NUMPY_BUDGET}


def choose(prog: A.Program, chk, cwd: str = ".") -> tuple[str, dict]:
    """'numpy' when numpy is expected to finish before torch (start-up included), else 'torch'."""
    est = estimate(prog, chk, cwd)
    if any(isinstance(n, A.Call) and getattr(n, "target", None) == "torch_op" for n in _walk(prog.items)):
        return "torch", est                   # PyTorch's own operations (torchops.py)
    small = not est["unknown"] and est["numpy_seconds"] < NUMPY_MAX_SECONDS
    return ("numpy" if small else "torch"), est
