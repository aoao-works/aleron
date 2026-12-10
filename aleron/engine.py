"""Which engine runs a program: does it use tensors, and is it long enough for Node.js to pay off?"""
from __future__ import annotations

from . import ast as A
from .jsgen import live_fns, walk
from .types import LayerT, ModelT, OptimT, TensorT

HEAVY = 300_000           # loop turns after which Node.js finishes first although it starts later
TENSOR_CALLS = {"read_csv", "load_model", "save_model", "http_get"}


def tensor_type(t) -> bool:
    if isinstance(t, (TensorT, ModelT, OptimT, LayerT)):
        return True
    return any(tensor_type(x) for k in ("ok", "err", "elem", "key", "val") if (x := getattr(t, k, None)) is not None) or \
        any(tensor_type(x) for x in (getattr(t, "items", None) or ()) if not callable(getattr(t, "items", None)))


def uses_tensors(prog, chk) -> bool:
    """Does the program need numpy or torch?"""
    if chk.model_defs or any(isinstance(it, A.FnDef) and it.body is None for it in prog.items):
        return True
    for fn in live_fns(prog, chk).values():
        for n in walk(fn.body):
            if getattr(n, "is_dtype", False) or tensor_type(getattr(n, "ty", None)):
                return True
            if isinstance(n, A.Call) and getattr(n, "kind", None) == "builtin" and n.target in TENSOR_CALLS:
                if n.target != "http_get":
                    return True
    return False


def calls(prog, name: str) -> bool:
    return any(isinstance(n, A.Call) and getattr(n, "kind", None) == "builtin" and n.target == name
               for it in prog.items if isinstance(it, A.FnDef) for n in walk(it.body or []))


def work(prog, chk) -> float:
    """A rough count of the loop turns in one run. A bound that is not a literal counts as the largest Int in
    the program; a list of unknown length as 1000 items."""
    fns = live_fns(prog, chk)
    ints = [n.value for fn in fns.values() for n in walk(fn.body) if isinstance(n, A.Num)]
    ints += [v for _, v, _ in chk.consts.values() if isinstance(v, int)]
    big = min(10 ** 7, max([30, *(v for v in ints if v < 10 ** 8)]))
    memo: dict = {}

    def fn_work(name: str) -> float:
        if name in memo:
            return memo[name] if memo[name] is not None else 30.0      # it calls itself
        memo[name] = None
        memo[name] = total(fns[name].body)
        return memo[name]

    def size(a) -> float:
        return float(a.value) if isinstance(a, A.Num) else float(big)

    def turns(s) -> float:
        if isinstance(s, A.While):
            return big
        if s.end is None:
            return len(s.start.items) if isinstance(s.start, A.ListLit) else 1000
        return max(1.0, size(s.end) - (s.start.value if isinstance(s.start, A.Num) else 0))

    def total(x) -> float:
        if isinstance(x, (list, tuple)):
            return sum(total(y) for y in x)
        if not isinstance(x, A.Node):
            return 0.0
        t = sum(total(v) for k, v in vars(x).items() if k not in ("ty", "ordered", "bound", "target"))
        if isinstance(x, (A.For, A.While, A.ListComp)):
            t = turns(x) * (1 + t)
        elif isinstance(x, A.Call) and getattr(x, "kind", None) == "user" and x.target in fns:
            t += fn_work(x.target)
        return min(t, 1e12)

    return fn_work("main")
