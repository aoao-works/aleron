"""Which list, dict and struct variables can be changed in place.

Values are immutable: `h = push(h, x)` makes a new list, and no other name sees `h` change. Copying every time
would make a loop of pushes quadratic, so a variable that is updated (`h = push(h, x)`, `xs[i] = v`,
`d[k] = v`, `p.x = v`) owns its value, and the update is done in place. Ownership is kept by copying where the
value could get a second name:

  * where the variable is stored under another name (`let a = h`, an item of a list, an argument of a fn that
    keeps or returns it), the other name gets a copy;
  * where the variable starts from a value something else may hold (`var h = xs`), it starts from a copy.

In a `def` (Python's spelling) names share values as they do in Python: `b = a` is a second name for the list, and
`xs.append(v)` is seen through every name. There nothing is copied, and what changes a value in place is what
changes it in Python (`share` below).

A variable with nested updates (`grid[i][j] = v`) owns its inner values too, so its copies are deep.

The result is written on the AST, for both code generators:
  Assign.inplace / AssignAt.inplace   the update to make instead of building a new value
  <expr>.copy = "shallow" | "deep"    copy this expression's value
  For.copy_iter                       iterate over a copy: the body updates the list
"""
from __future__ import annotations

from . import ast as A
from .types import DictT, EnumT, ListT, ResultT, StructT, TupleT, UNKNOWN

FRESH = {"push", "dict", "dict_new", "dict_put", "dict_remove", "dict_keys", "dict_values", "items", "sorted", "reversed",
         "enumerate", "zip", "str_split", "str_lines"}
FLAT = {"dict_new", "str_split", "str_lines"}        # fresh all the way down
SKIP = ("ty", "bound", "ordered", "target", "api", "margs")


def holds(t) -> bool:
    """Can a value of this type share a list, dict or struct with another value?"""
    if t is None or t is UNKNOWN:
        return True
    return isinstance(t, (ListT, DictT, StructT, TupleT, ResultT, EnumT))


def elem(t):
    return t.elem if isinstance(t, ListT) else t.val if isinstance(t, DictT) else None


def kids(n):
    for k, v in vars(n).items():
        if k not in SKIP:
            yield from flat(v)
    if isinstance(n, A.Call) and getattr(n, "kind", None) == "model":
        yield from flat([v for _, v in getattr(n, "margs", [])])


def flat(v):
    if isinstance(v, A.Node):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from flat(x)


def walk(n):
    todo = list(flat(n))
    while todo:
        x = todo.pop()
        yield x
        todo.extend(kids(x))


def mentions(n) -> set:
    return {x.name for x in walk(n) if isinstance(x, A.Name)}


def same(a, b) -> bool:
    """The same place, written the same way."""
    if type(a) is not type(b):
        return False
    if isinstance(a, A.Name):
        return a.name == b.name
    if isinstance(a, (A.Num, A.StrLit, A.BoolLit, A.FloatLit)):
        return a.value == b.value
    if isinstance(a, A.Field):
        return a.name == b.name and same(a.obj, b.obj)
    if isinstance(a, A.Index):
        return (len(a.parts) == len(b.parts) == 1 and a.parts[0][0] == b.parts[0][0] == "at"
                and same(a.parts[0][1], b.parts[0][1]) and same(a.obj, b.obj))
    if isinstance(a, A.Binary):
        return a.op == b.op and same(a.left, b.left) and same(a.right, b.right)
    if isinstance(a, A.Unary):
        return a.op == b.op and same(a.operand, b.operand)
    return False


def builtin(e, *names) -> bool:
    return isinstance(e, A.Call) and getattr(e, "kind", None) == "builtin" and e.target in names


def is_num(e, v) -> bool:
    if v < 0:
        return isinstance(e, A.Unary) and e.op == "-" and is_num(e.operand, -v)
    return isinstance(e, A.Num) and e.value == v


def update_of(name: str, value):
    """How `name = value` can be done in place, or None."""
    me = lambda e: isinstance(e, A.Name) and e.name == name          # noqa: E731
    t = getattr(value, "ty", None)
    if builtin(value, "push") and me(value.bound["xs"]):
        return ("push", value.bound["x"])
    if builtin(value, "dict_put") and me(value.bound["d"]):
        return ("put", value.bound["k"], value.bound["v"])
    if builtin(value, "dict_remove") and me(value.bound["d"]):
        return ("del", value.bound["k"])
    if not isinstance(t, ListT):
        return None
    if isinstance(value, A.Slice) and me(value.obj) and is_num(value.start, 0) and is_num(value.end, -1):
        return ("pop_last",)
    if isinstance(value, A.Index) and me(value.obj) and value.parts[0][0] == "from" and is_num(value.parts[0][1], 1):
        return ("pop_first",)
    if isinstance(value, A.Binary) and value.op == "+" and me(value.left):
        return ("extend", value.right)
    if builtin(value, "sorted") and me(value.bound["xs"]) and "key" not in value.bound:
        return ("sort", value.bound.get("reverse"))
    if builtin(value, "reversed") and me(value.bound["xs"]):
        return ("reverse",)
    return None


def share(fn: A.FnDef) -> None:
    """The updates of a `def`."""
    for s in walk(fn.body):
        if isinstance(s, A.Assign):
            t = getattr(s.value, "ty", None)
            if getattr(s, "mutates", False):
                s.inplace = update_of(s.name, s.value) or ("replace", s.value)
            elif getattr(s, "rebind", None) == "+=" and isinstance(t, ListT) and isinstance(s.value, A.Binary):
                s.inplace = ("extend", s.value.right)
        elif isinstance(s, A.AssignAt):
            s.inplace = update_at(s)
        elif isinstance(s, A.For) and s.end is None:
            s.copy_iter = isinstance(getattr(s.start, "ty", None), DictT) and any(
                isinstance(n, (A.Assign, A.AssignAt)) for n in walk(s.body))


def update_at(s: A.AssignAt) -> tuple:
    """How `d[k] = value` is done: ("set",), or ("at", an update of the value that is there)."""
    v, t = s.value, getattr(s.value, "ty", None)
    if builtin(v, "push"):
        xs = v.bound["xs"]
        if same(xs, s.target):
            return ("push_at", v.bound["x"])
        if builtin(xs, "dict_get") and "default" in xs.bound and same(A.Index(
                xs.bound["d"], [("at", xs.bound["k"])], line=0, col=0), s.target):
            return ("default_push", xs.bound["default"], v.bound["x"])      # d.setdefault(k, []).append(x)
    if isinstance(t, ListT) and isinstance(v, A.Binary) and v.op == "+" and same(v.left, s.target):
        return ("at", ("extend", v.right))
    if builtin(v, "sorted") and same(v.bound["xs"], s.target) and getattr(s, "mutates", False):
        return ("at", ("replace", v) if "key" in v.bound else ("sort", v.bound.get("reverse")))
    return ("set",)


class Own:
    def __init__(self, prog: A.Program):
        every = {it.name: it for it in prog.items if isinstance(it, A.FnDef) and it.body is not None}
        self.fns = {n: f for n, f in every.items() if not getattr(f, "py", False) or getattr(f, "prelude", False)}
        self.keeps: dict = {}         # (fn, parameter index) -> the argument may live on after the call
        self.fresh = {n: True for n in self.fns}       # the value fn returns is held by nothing else
        self.every = every
        for n, f in every.items():
            if n not in self.fns:
                share(f)
                self.fresh[n] = False
                for i in range(len(f.params)):
                    self.keeps[(n, i)] = True
        self.leaks: dict = {}         # fn -> local names whose value gets a second name
        self.mark = False
        for _ in range(50):
            before = (dict(self.keeps), dict(self.fresh), {k: set(v) for k, v in self.leaks.items()})
            for fn in self.fns.values():
                self.run(fn)
            if before == (self.keeps, self.fresh, self.leaks):
                break
        else:                         # did not settle (cannot happen: every fact only grows): assume the worst
            self.fresh = {n: False for n in every}
            self.keeps = {(n, i): True for n, f in every.items() for i in range(len(f.params))}
        self.mark = True
        for fn in self.fns.values():
            self.run(fn)

    # ---- one function
    def run(self, fn: A.FnDef) -> None:
        self.fn = fn
        self.params = {p.name: i for i, p in enumerate(fn.params)}
        self.leak = self.leaks.setdefault(fn.name, set())
        nodes = list(walk(fn.body))
        self.owned: dict = {}         # variable -> "shallow" | "deep"
        for s in nodes:
            if isinstance(s, A.Call):
                for (p, v), (_, arg) in zip(getattr(s, "changes", ()), self.given(s)):
                    self.owned[v] = "deep"
            elif isinstance(s, A.Assign) and s.name not in self.params and update_of(s.name, s.value):
                self.owned.setdefault(s.name, "shallow")
            elif isinstance(s, A.AssignAt):
                nested = len(s.path) > 1 or self.push_at(s) is not None
                self.owned[s.name] = "deep" if nested else self.owned.get(s.name, "shallow")
        self.block(fn.body, "ret")

    def given(self, call: A.Call) -> list:
        """[(position, argument)] of the arguments that the call changes."""
        names = {p.name: i for i, p in enumerate(self.every[call.target].params)} if getattr(call, "changes", None) else {}
        return [(names[p], call.ordered[names[p]]) for p, _ in getattr(call, "changes", ()) if p in names]

    def push_at(self, s: A.AssignAt):
        """`d[k] = push(d[k], x)`: the pushed item."""
        v = s.value
        return v.bound["x"] if builtin(v, "push") and same(v.bound["xs"], s.target) else None

    def block(self, b: A.Block, ctx: str) -> None:
        for i, s in enumerate(b.stmts):
            self.stmt(s, ctx if i == len(b.stmts) - 1 else "read")

    def stmt(self, s, ctx: str) -> None:
        if isinstance(s, A.Let):
            self.bind([s.name], s.value)
        elif isinstance(s, A.LetTuple):
            self.bind(s.names, s.value)
        elif isinstance(s, A.Assign):
            up = update_of(s.name, s.value) if s.name in self.owned else None
            if up is None:
                self.bind([s.name], s.value)
                return
            if self.mark:
                s.inplace = up
            for x in up[1:]:
                if isinstance(x, A.Node):
                    self.store(s.name, x, up[0])
        elif isinstance(s, A.AssignAt):
            for kind, at in s.path:
                if kind == "at":
                    self.expr(at, "read")
            item = self.push_at(s)
            if self.mark:
                s.inplace = ("push_at", item) if item is not None else ("set",)
            self.store(s.name, item if item is not None else s.value, "push")
        elif isinstance(s, A.For):
            self.loop_iter(s, s.body)
            self.block(s.body, "read")
        elif isinstance(s, A.While):
            self.expr(s.cond, "read")
            self.block(s.body, "read")
        elif isinstance(s, A.ForBatch):
            self.expr(s.call, "read")
            self.block(s.body, "read")
        elif isinstance(s, A.Return):
            if s.value is not None:
                self.expr(s.value, "ret")
                self.returned(s.value)
        elif isinstance(s, A.ExprStmt):
            self.expr(s.expr, ctx)
            if ctx == "ret":
                self.returned(s.expr)

    def bind(self, names: list, value) -> None:
        """`let a = value`: a name for a value."""
        mine = [n for n in names if n in self.owned]
        if mine and holds(value.ty) and not self.is_fresh(value, self.owned[mine[0]] == "deep"):
            deep = self.owned[mine[0]] == "deep"
            self.expr(value, "read" if deep or not holds(elem(value.ty)) else "retain")
            if self.mark:
                value.copy = "deep" if deep else "shallow"
            return
        kept = bool(mine) or any(n in self.leak for n in names) or bool(mentions(value) & set(self.owned))
        self.expr(value, "retain" if kept else "read")

    def store(self, name: str, x, how: str) -> None:
        """A value that goes into the list / dict / struct `name`."""
        t = getattr(x, "ty", None)
        self.expr(x, "read" if how in ("extend", "del", "sort") and not holds(elem(t)) else "retain")
        deep = self.owned.get(name) == "deep"
        if deep and self.mark and holds(t) and how != "sort" and not self.is_fresh(x, True):
            x.copy = "deep"

    def loop_iter(self, s, body) -> None:
        """`for x in xs`: may the items be read without a copy?"""
        if s.end is not None:
            self.expr(s.start, "read")
            self.expr(s.end, "read")
            if s.step is not None:
                self.expr(s.step, "read")
            return
        written = {n.name for n in walk(body) if isinstance(n, (A.Assign, A.AssignAt))}
        written |= {v for n in walk(body) if isinstance(n, A.Call) for _, v in getattr(n, "changes", ())}
        changed = bool(mentions(s.start) & written)
        names = s.names or [s.var]
        items = elem(getattr(s.start, "ty", None))
        kept = holds(items) and (changed or any(n in self.leak for n in names))
        self.expr(s.start, "retain" if kept else "read")
        if self.mark:
            s.copy_iter = changed

    def returned(self, e) -> None:
        if not self.is_fresh(e, False):
            self.fresh[self.fn.name] = False

    # ---- expressions: ctx is what happens to the value
    #   read    looked at and dropped        retain  gets another name       ret  leaves the fn
    def expr(self, e, ctx: str) -> None:
        if isinstance(e, A.Name):
            if ctx != "read":
                if e.name in self.params:
                    self.keeps[(self.fn.name, self.params[e.name])] = True
                self.leak.add(e.name)
                if ctx == "retain" and e.name in self.owned and self.mark:
                    e.copy = self.owned[e.name]
            return
        if isinstance(e, A.If):
            self.expr(e.cond, "read")
            self.block(e.then, ctx)
            if isinstance(e.els, A.Block):
                self.block(e.els, ctx)
            elif e.els is not None:
                self.expr(e.els, ctx)
            return
        if isinstance(e, A.Match):
            names = [n for a in e.arms for n in ([a.bind] if a.bind else []) + list(a.binds or [])]
            kept = any(n in self.leak for n in names) or bool(mentions(e.subject) & set(self.owned))
            self.expr(e.subject, "retain" if kept else "read")
            for a in e.arms:
                if isinstance(a.body, A.Block):
                    self.block(a.body, ctx)
                else:
                    self.expr(a.body, ctx)
            return
        if isinstance(e, (A.TupleLit, A.ListLit)):
            for x in e.items:
                self.expr(x, self.part(e, x, ctx))
            return
        if isinstance(e, A.ListComp):
            self.loop_iter(e, e.elt)
            if e.cond is not None:
                self.expr(e.cond, "read")
            self.expr(e.elt, "read" if ctx == "read" else "retain")
            self.inner(e, ctx)
            return
        if isinstance(e, A.Try):
            self.expr(e.expr, ctx)
            return
        if isinstance(e, A.Call):
            self.call(e, ctx)
            self.inner(e, ctx)
            return
        for x in kids(e):
            self.expr(x, "read")
        self.inner(e, ctx)

    def part(self, whole, x, ctx: str) -> str:
        """An item of a tuple, list or struct: returned as is when nothing else in it names the same value."""
        if ctx == "ret" and isinstance(x, A.Name):
            return "ret" if sum(n.name == x.name for n in walk(whole) if isinstance(n, A.Name)) == 1 else "retain"
        return ctx if ctx == "read" else "retain"

    def call(self, e: A.Call, ctx: str) -> None:
        k = getattr(e, "kind", None)
        if k == "user":
            given = {i for i, _ in self.given(e)}
            for i, a in enumerate(e.ordered):
                self.expr(a, "retain" if self.keeps.get((e.target, i)) and i not in given else "read")
            return
        if k == "builtin":
            if e.target == "print":
                args = [(a, "read") for a in e.args]
            else:
                held = {"push": ("x",), "dict_put": ("v",), "dict_get": ("default",), "ok": ("value",), "err": ("error",)}
                args = [(a, ctx if n in held.get(e.target, ()) else "read") for n, a in e.bound.items()]
            for a, c in args:
                self.expr(a, "retain" if c == "ret" and not isinstance(a, A.Name) else c)
            return
        if k in ("struct", "variant"):
            for a in [v for _, v in e.kwargs] + list(e.args):
                self.expr(a, self.part(e, a, ctx))
            return
        for x in kids(e):
            if x is not e.func:
                self.expr(x, "read")
        if isinstance(e.func, A.Node):
            self.expr(e.func, "read")

    def aliases(self, e) -> set:
        """Names whose inner values the value of `e` may share."""
        if not holds(getattr(e, "ty", None)):
            return set()
        if isinstance(e, A.Name):
            return {e.name}
        if isinstance(e, (A.Index, A.Slice, A.Field)):
            return self.aliases(e.obj)
        if isinstance(e, A.Call) and getattr(e, "kind", None) == "user":
            return set().union(*(self.aliases(a) for i, a in enumerate(e.ordered) if self.keeps.get((e.target, i))), set())
        return mentions(e)

    def inner(self, e, ctx: str) -> None:
        """`e` is not a plain name, but its value may be part of one (`grid[0]`, `dict_get(d, k)`)."""
        if ctx == "read" or self.is_fresh(e, True):
            return
        names = self.aliases(e)
        for n in names:
            if n in self.params:
                self.keeps[(self.fn.name, self.params[n])] = True
            self.leak.add(n)
        if ctx == "retain" and self.mark and any(self.owned.get(n) == "deep" for n in names):
            e.copy = "deep"

    def is_fresh(self, e, deep: bool) -> bool:
        """Is the value of `e` held by nothing else (deep: nor anything inside it)?"""
        t = getattr(e, "ty", None)
        if not holds(t):
            return True
        if isinstance(e, A.Name):
            return e.name in self.owned      # it was copied on the way here, or the fn is ending
        if isinstance(e, A.ListLit):
            return not deep or all(self.is_fresh(x, True) for x in e.items)
        if isinstance(e, A.ListComp):
            return not deep or self.is_fresh(e.elt, True)
        if isinstance(e, A.Binary):
            return e.op == "*" or not deep or not holds(elem(t))
        if isinstance(e, A.Slice):
            return not deep or not holds(elem(t))
        if isinstance(e, A.Index):
            return e.parts[0][0] == "from" and (not deep or not holds(elem(t)))
        if isinstance(e, A.If):
            tails = [e.then, e.els]
            return all(isinstance(b, A.If) and self.is_fresh(b, deep) or isinstance(b, A.Block) and b.stmts
                       and isinstance(b.stmts[-1], A.ExprStmt) and self.is_fresh(b.stmts[-1].expr, deep) for b in tails)
        if isinstance(e, A.Call):
            k = getattr(e, "kind", None)
            if k == "user":
                return self.fresh.get(e.target, False) and (not deep or not holds(elem(t)))
            if k == "builtin" and e.target in FRESH:
                return not deep or e.target in FLAT or not holds(elem(t))
            if k == "struct":
                return all(self.is_fresh(v, True) for _, v in e.kwargs) if deep else True
            if k == "builtin" and e.target in ("ok", "err"):
                return self.is_fresh(next(iter(e.bound.values())), deep)
        if getattr(e, "copy", None) == "deep":
            return True
        return False


def analyze(prog: A.Program) -> None:
    Own(prog)
