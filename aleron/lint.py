"""Mistakes that are certain enough to name before running, in a program that is otherwise correct (warnings):

  W0108  a loop's items, or a variable that only its own updates read, are never used
  W0111  an index that is outside the list at the last turn of a `for i in range(...)` loop
  W0112  a range that is always empty
  W0113  two arguments in each other's place

W0111 compares sizes as sums of names and numbers (`len(xs) + 1`, `n - i`): a size it cannot write that way, a name
that changes, or a loop that tests its variable (`if i + 1 < len(xs)`) is left alone.
"""
from __future__ import annotations

from . import ast as A
from .scopes import REBOUND

SKIP = ("ty", "bound", "ordered", "func", "margs")


def children(n):
    for k, v in vars(n).items():
        if k not in SKIP and not (k == "target" and isinstance(v, str)):
            yield v
    f = getattr(n, "func", None)
    if isinstance(f, A.Field):           # xs.f(...)
        yield f


def walk(n):
    todo = [n]
    while todo:
        x = todo.pop()
        if isinstance(x, (list, tuple)):
            todo.extend(x)
        elif isinstance(x, A.Node):
            yield x
            todo.extend(children(x))


def check(prog: A.Program, chk) -> list:
    n = len(chk.diags)
    for fn in chk.fn_defs.values():
        if fn.body is not None:
            unused(fn, chk)
            swapped(fn, chk)
            Bounds(fn, chk).run()
    return chk.diags[n:]


# ---------------------------------------------------------------- W0108
def unused(fn, chk) -> None:
    nodes = list(walk(fn.body))
    reads: dict = {}                     # name -> how many times it is read
    own: dict = {}                       # ... of those, inside an update of itself
    for n in nodes:
        if isinstance(n, A.Name):
            reads[n.name] = reads.get(n.name, 0) + 1
        elif isinstance(n, (A.Assign, A.AssignAt)):
            own[n.name] = own.get(n.name, 0) + sum(isinstance(x, A.Name) and x.name == n.name for x in walk(
                [v for k, v in vars(n).items() if k != "ty"]))
    for n in nodes:
        if isinstance(n, (A.For, A.ListComp)) and n.end is None:
            names = n.names or [n.var]
            if not any(x in reads or x.startswith("_") for x in names):
                what = " and ".join(f"`{x}`" for x in names)
                chk.error("W0108", f"the items of this loop, {what}, are never used", n,
                          fix="use them in the body, or name them `_`")
        elif isinstance(n, A.Let) and reads.get(n.name) and reads[n.name] == own.get(n.name) \
                and not n.name.startswith("_") and not n.name.endswith(REBOUND) and not (
                    isinstance(n.value, A.Name) and getattr(n.value, "ty", None) is not None and shared(n.value.ty)):
            writes = [x.value for x in nodes if isinstance(x, (A.Assign, A.AssignAt)) and x.name == n.name]
            if any(isinstance(y, A.Call) and isinstance(y.func, A.Name) and y.func.name == "step"
                   for v in [n.value, *writes] for y in walk(v)):
                continue                 # losses collected and not shown: harmless
            chk.error("W0108", f"`{n.name}` is updated but its value is never used", n,
                      fix="use the result where it was meant to go (return it, store it, print it)")


def shared(ty) -> bool:
    """Is a second name for such a value the same value, as in Python?"""
    return type(ty).__name__ in ("ListT", "DictT")


# ---------------------------------------------------------------- W0113
def swapped(fn, chk) -> None:
    for n in walk(fn.body):
        if not (isinstance(n, A.Call) and isinstance(n.func, A.Name)):
            continue
        callee = chk.fn_defs.get(n.func.name.split("#")[0])
        if callee is None or callee is fn:       # a recursive call may swap on purpose
            continue
        params = [p.name for p in callee.params]
        args = [a.name.removesuffix(REBOUND) if isinstance(a, A.Name) else None for a in n.args]
        for i in range(min(len(args), len(params))):
            for j in range(i + 1, min(len(args), len(params))):
                if args[i] and args[j] and args[i] != args[j] and args[i] == params[j] and args[j] == params[i]:
                    chk.error("W0113", f"`{args[i]}` is passed as `{params[i]}`, and `{args[j]}` as `{params[j]}`", n,
                              fix=f"swap them: `{n.func.name}({', '.join(params)})`")


# ---------------------------------------------------------------- W0111, W0112
class Lin:
    """A sum: const + coefficient * name ..."""

    def __init__(self, const=0, terms=None):
        self.const, self.terms = const, {k: v for k, v in (terms or {}).items() if v}

    def plus(self, o, k=1):
        t = dict(self.terms)
        for n, v in o.terms.items():
            t[n] = t.get(n, 0) + k * v
        return Lin(self.const + k * o.const, t)

    def times(self, k):
        return Lin(self.const * k, {n: v * k for n, v in self.terms.items()})

    def swap(self, name, o):
        """With `o` in the place of `name`."""
        k = self.terms.get(name, 0)
        return Lin(self.const, {n: v for n, v in self.terms.items() if n != name}).plus(o, k)


class Bounds:
    def __init__(self, fn, chk):
        self.fn, self.chk = fn, chk
        made, self.grown, deep = {}, set(), {}
        for p in fn.params:
            made[p.name] = made.get(p.name, 0) + 1
        for n in walk(fn.body):
            if isinstance(n, A.Let):
                made[n.name] = made.get(n.name, 0) + 1
            elif isinstance(n, A.Declare):
                made[n.name] = 2
            elif isinstance(n, A.LetTuple):
                for x in n.names:
                    made[x] = made.get(x, 0) + 1
            elif isinstance(n, (A.For, A.ListComp, A.ForBatch)):
                for x in (getattr(n, "names", None) or [n.var]):
                    made[x] = made.get(x, 0) + 1
            elif isinstance(n, A.Arm):
                for x in [n.bind, *(n.binds or [])]:
                    made[x] = made.get(x, 0) + 1
            elif isinstance(n, A.Lambda):
                made[n.var] = made.get(n.var, 0) + 1
            elif isinstance(n, A.Assign):
                made[n.name] = 2
            elif isinstance(n, A.AssignAt):
                deep[n.name] = min(deep.get(n.name, 99), len(n.path))
            elif isinstance(n, A.Call):
                for _, x in getattr(n, "changes", ()):
                    made[x] = 2
            # a list with two names may grow under the other one
            also = [n.value] if isinstance(n, (A.Let, A.Assign, A.AssignAt)) else n.items if isinstance(
                n, (A.ListLit, A.TupleLit)) else []
            for x in also:
                if isinstance(x, A.Name) and getattr(x, "ty", None) is not None and shared(x.ty):
                    made[x.name] = 2
                    if isinstance(n, A.Let):
                        made[n.name] = 2
        self.made, self.deep = made, deep
        self.values = {n.name: n.value for n in walk(fn.body) if isinstance(n, A.Let) and made[n.name] == 1}
        self.busy: set = set()

    def fixed(self, name: str) -> bool:
        return self.made.get(name, 0) <= 1

    def lin(self, e):
        if isinstance(e, A.Num) and isinstance(e.value, int):
            return Lin(e.value)
        if isinstance(e, A.Name):
            if not self.fixed(e.name):
                return None
            if e.name in self.values and e.name not in self.busy and e.name not in self.deep:
                self.busy.add(e.name)
                v = self.lin(self.values[e.name])
                self.busy.discard(e.name)
                if v is not None:
                    return v
            return Lin(0, {e.name: 1})
        if isinstance(e, A.Binary) and e.op in ("+", "-"):
            a, b = self.lin(e.left), self.lin(e.right)
            return a.plus(b, 1 if e.op == "+" else -1) if a and b else None
        if isinstance(e, A.Binary) and e.op == "*":
            a, b = self.lin(e.left), self.lin(e.right)
            if a and b and not b.terms:
                return a.times(b.const)
            return b.times(a.const) if a and b and not a.terms else None
        if isinstance(e, A.Unary) and e.op == "-":
            a = self.lin(e.operand)
            return a and a.times(-1)
        if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name == "len" and len(e.args) == 1 \
                and "len" not in self.chk.fn_defs:
            s = self.shape(e.args[0])
            return s[0] if s else None
        return None

    def shape(self, e):
        """(length, the shape of an item or None) of a list."""
        if isinstance(e, A.Name):
            if not self.fixed(e.name):
                return None
            s = None
            if e.name in self.values and e.name not in self.busy:
                self.busy.add(e.name)
                s = self.made_shape(self.values[e.name])
                self.busy.discard(e.name)
            if s is None:
                s = (Lin(0, {f"len({e.name})": 1}), None)
            return (s[0], None) if self.deep.get(e.name) == 1 and s[1] is not None else s
        if isinstance(e, A.Index) and len(e.parts) == 1 and e.parts[0][0] == "at":
            s = self.shape(e.obj)
            return s and s[1]
        return None

    def made_shape(self, e):
        if isinstance(e, A.ListLit):
            inner = [self.made_shape(x) for x in e.items]
            same = inner and all(inner) and len({(s[0].const, tuple(s[0].terms.items())) for s in inner}) == 1
            return Lin(len(e.items)), inner[0] if same else None
        if isinstance(e, A.Binary) and e.op == "*" and isinstance(e.left, A.ListLit):
            n = self.lin(e.right)
            return (n.times(len(e.left.items)), None) if n else None
        if isinstance(e, A.ListComp) and e.cond is None and e.step is None and not e.flat:
            if e.end is None:
                s = self.shape(e.start)
                return (s[0], self.made_shape(e.elt)) if s else None
            a, b = self.lin(e.start), self.lin(e.end)
            return (b.plus(a, -1), self.made_shape(e.elt)) if a and b else None
        if isinstance(e, A.Name):
            return self.shape(e)
        return None

    # ---- the walk
    def run(self) -> None:
        self.visit(self.fn.body, [])

    def visit(self, n, loops: list) -> None:
        if isinstance(n, (list, tuple)):
            for x in n:
                self.visit(x, loops)
            return
        if not isinstance(n, A.Node):
            return
        if isinstance(n, (A.For, A.ListComp)) and n.end is not None:
            a, b = self.lin(n.start), self.lin(n.end)
            step = n.step.value if isinstance(n.step, A.Num) else -n.step.operand.value if (
                isinstance(n.step, A.Unary) and isinstance(n.step.operand, A.Num)) else None if n.step else 1
            if a and b and step:
                gap = a.plus(b, -1).times(1 if step > 0 else -1)
                if not gap.terms and gap.const >= 0:
                    self.chk.error("W0112", "this range is always empty: it starts at or past its end", n,
                                   fix="range(start, end), or range(start, end, -1) to count down")
            body = n.body if isinstance(n, A.For) else [n.elt, n.cond]
            self.visit([n.start, n.end, n.step], loops)
            if a and b and n.step is None and self.fixed(n.var) and not self.tested(body, n.var):
                loops = loops + [(n.var, a, b)]
            self.visit(body, loops)
            return
        if isinstance(n, A.Index) and len(n.parts) == 1 and n.parts[0][0] == "at" and loops:
            self.index(n, loops)
        for c in children(n):
            self.visit(c, loops)

    def tested(self, body, var: str) -> bool:
        """Does the loop compare its variable (`if i + 1 < n`)? Then an index may be safe."""
        for n in walk(body):
            if isinstance(n, A.Binary) and n.op in ("<", "<=", ">", ">=", "==", "!=", "in"):
                for side in (n.left, n.right):
                    if any(isinstance(x, A.Name) and x.name == var for x in plain(side)):
                        return True
        return False

    def index(self, n: A.Index, loops: list) -> None:
        idx, size = self.lin(n.parts[0][1]), self.shape(n.obj)
        if idx is None or size is None or not any(v in idx.terms for v, _, _ in loops):
            return
        top = idx
        for var, a, b in reversed(loops):
            k = top.terms.get(var, 0)
            if k == 1:
                top = top.swap(var, b.plus(Lin(1), -1))
            elif k == -1:
                top = top.swap(var, a)
            elif k:
                return
        over = top.plus(size[0], -1)
        if not over.terms and over.const >= 0:
            src = A.src_of(n.obj)
            self.chk.error("W0111", f"this index goes past the end of `{src}` at the last turn of the loop", n.parts[0][1],
                           fix="end the loop earlier: `range(len(xs) - 1)` for `xs[i + 1]`" if over.const == 0 else
                           "check the loop's end against the length")


def plain(e):
    """The parts of a sum (not what is inside an index or a call)."""
    if isinstance(e, A.Binary):
        yield from plain(e.left)
        yield from plain(e.right)
    elif isinstance(e, A.Unary):
        yield from plain(e.operand)
    else:
        yield e
