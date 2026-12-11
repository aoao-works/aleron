"""Variables without `let` / `var`: `x = 3` makes the variable the first time.

Run once on each fn, before the checker. The first assignment to a name that is not visible becomes a `let` (or a
`var` when the fn assigns it again), so the rest of the compiler sees declared variables only. A name that every
branch of an `if` / `match` assigns is declared before it, and stays visible after it; a name that only some
branches (or the body of a loop) assign belongs to that block, so using it later is an unknown name: the mistake
Python finds only when that line runs.
"""
from __future__ import annotations

from . import ast as A


REBOUND = "__p"        # `n__p`: the variable of a fn that gives its parameter `n` new values


def declare(prog: A.Program) -> None:
    consts = {it.name for it in prog.items if isinstance(it, A.ConstDef)}
    for it in prog.items:
        if isinstance(it, A.FnDef) and it.body is not None:
            Fn(it, consts).run()


class Fn:
    def __init__(self, fn: A.FnDef, consts: set):
        self.fn, self.consts = fn, consts
        self.writes: dict = {}       # name -> how many statements assign it
        self.n = 0
        self.count(fn.body)

    def count(self, n) -> None:
        todo = [n]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, A.Assign):
                    self.writes[x.name] = self.writes.get(x.name, 0) + 1
                elif isinstance(x, A.AssignAt):
                    self.writes[x.name] = self.writes.get(x.name, 0) + 2
                elif isinstance(x, A.LetTuple) and getattr(x, "bare", False):
                    for name in x.names:
                        self.writes[name] = self.writes.get(name, 0) + 1
                elif isinstance(x, (A.For, A.ForBatch)) and getattr(self.fn, "py", False):
                    for name in x.names or [x.var]:
                        self.writes[name] = self.writes.get(name, 0) + 1
                elif isinstance(x, A.Call):
                    for _, name in getattr(x, "changes", ()):
                        self.writes[name] = self.writes.get(name, 0) + 2
                todo.extend(vars(x).values())

    def rebound(self) -> list:
        """Parameters that get new values (`n = n // 2`, `a, b = b, a % b`). In a `fn`, not one that is also changed in
        place (`xs.append(x)`): the caller would not see that change, so it stays an error."""
        params = {p.name for p in self.fn.params}
        names, changed, todo = set(), set(), [self.fn.body]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, A.Assign) and getattr(x, "rebind", None):
                    names.add(x.name)
                elif isinstance(x, (A.Assign, A.AssignAt)):
                    changed.add(x.name)
                elif isinstance(x, A.LetTuple):
                    names.update(x.names)
                elif isinstance(x, (A.For, A.ForBatch)) and getattr(self.fn, "py", False):
                    names.update(x.names or [x.var])
                todo.extend(vars(x).values())
        return sorted((names if getattr(self.fn, "py", False) else names - changed) & params)

    def rebind(self, name: str) -> None:
        """A parameter that gets new values is a variable that starts as the parameter."""
        new = name + REBOUND
        self.rename(self.fn.body, name, new)
        at = {"line": self.fn.line, "col": self.fn.col}
        self.fn.body.stmts.insert(0, A.Let(new, True, None, A.Name(name, **at), **at))
        self.fn.body.stmts[0].bare = True

    def inner(self, body) -> set:
        """The names that a loop's body gives a value."""
        out, todo = set(), [body]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, A.Assign):
                    if not getattr(x, "mutates", False) and not self.mentions(x.value, x.name):
                        out.add(x.name)     # `xs.append(v)` and `n += 1` give no value to a name that has none
                elif isinstance(x, A.LetTuple) and getattr(x, "bare", False):
                    out.update(x.names)
                elif isinstance(x, (A.For, A.ForBatch)):
                    out.update(x.names or [x.var])
                todo.extend(vars(x).values())
        return out

    def mentions(self, node, name: str) -> bool:
        """Is `name` read here, and not one of that name that a comprehension or a lambda has of its own?"""
        todo = [node]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, A.Name) and x.name == name:
                    return True
                names = [*(getattr(x, "names", None) or ()), *(getattr(x, "params", None) or ()), getattr(x, "var", None), getattr(x, "bind", None)]
                if any(n == name or getattr(n, "name", None) == name for n in names):
                    return False
                todo.extend(vars(x).values())
        return False

    def read_after(self, loop, name: str) -> bool:
        """Is `name`, which this loop gives a value, read below the loop before it gets another one?"""
        last, todo = (loop.line, loop.col), [loop.body]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                last = max(last, (getattr(x, "line", 0), getattr(x, "col", 0)))
                todo.extend(vars(x).values())
        uses, todo = [], [self.fn.body]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node) and x is not loop:
                own = False
                if isinstance(x, (A.Name, A.AssignAt, A.Assign)) and x.name == name:
                    new = isinstance(x, A.Assign) and getattr(x, "rebind", None) == "="
                    uses.append((x.line, 10 ** 6 if new else x.col, new))
                elif isinstance(x, A.LetTuple) and name in x.names:
                    uses.append((x.line, 10 ** 6, True))
                elif isinstance(x, (A.For, A.ForBatch)) and name in (x.names or [x.var]):
                    uses.append((x.line, 10 ** 6, True))
                elif isinstance(x, A.ListComp) and name in (x.names or [x.var]):
                    own = True
                todo.extend([x.start, x.end] if own else vars(x).values())
        below = [u for u in uses if u[:2] > last]
        return bool(below) and not min(below)[2]

    def read_outside(self, loop, name: str) -> bool:
        """May anything outside this loop read `name` after the loop gave it a value?"""
        todo, loops = [(self.fn.body, False)], False
        while todo:
            x, again = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend((y, again) for y in x)
            elif x is loop:
                loops = loops or again
            elif isinstance(x, A.Node):
                todo.extend((y, again or isinstance(x, (A.For, A.While, A.ForBatch))) for y in vars(x).values())
        todo = [self.fn.body]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node) and x is not loop:
                if isinstance(x, (A.Name, A.AssignAt, A.Assign)) and x.name == name \
                        and not (isinstance(x, A.Assign) and getattr(x, "rebind", None) == "=") \
                        and (loops or (x.line, x.col) > (loop.line, loop.col)):
                    return True
                if isinstance(x, (A.For, A.ListComp)) and name in (x.names or [x.var]):
                    todo.extend([x.start, x.end])        # its own variable of that name
                else:
                    todo.extend(vars(x).values())
        return False

    def reassigned(self, body, name: str) -> bool:
        """Does this body give the variable a new value?"""
        todo = [body]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, A.Assign) and x.name == name and getattr(x, "rebind", None) or \
                        isinstance(x, A.LetTuple) and getattr(x, "bare", False) and name in x.names or \
                        isinstance(x, (A.For, A.ForBatch)) and name in (x.names or [x.var]):
                    return True
                todo.extend(vars(x).values())
        return False

    def rename(self, node, name: str, new: str) -> None:
        todo = [node]
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, (A.Name, A.Assign, A.AssignAt, A.Let)) and x.name == name:
                    x.name = new
                if isinstance(x, A.Call) and getattr(x, "changes", None):
                    x.changes = [(p, new if n == name else n) for p, n in x.changes]
                for k in ("var", "bind"):
                    if getattr(x, k, None) == name:
                        setattr(x, k, new)
                for k in ("names", "binds"):
                    if isinstance(getattr(x, k, None), list):
                        setattr(x, k, [new if n == name else n for n in getattr(x, k)])
                todo.extend(vars(x).values())

    def run(self) -> None:
        # a fn that writes `let` / `var` declares all its variables: there, assigning an unknown name is a mistake
        todo, self.strict = [self.fn.body], False
        while todo:
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, (A.Let, A.LetTuple)) and not getattr(x, "bare", False):
                    self.strict = True
                todo.extend(vars(x).values())
        self.fn.bare = not self.strict
        if not self.strict:
            for name in self.rebound():
                self.rebind(name)
                self.writes[name + REBOUND] = self.writes.pop(name, 0)
        self.fn.written = set(self.writes)
        self.block(self.fn.body, {p.name for p in self.fn.params} | self.consts)

    def block(self, b: A.Block, outer: set) -> set:
        """Returns the names the block makes visible to itself (not those of blocks inside it)."""
        seen = set(outer)
        out: list = []
        for s in b.stmts:
            self.stmt(s, seen, out)
        b.stmts[:] = out
        return seen - outer

    def stmt(self, s, seen: set, out: list) -> None:
        if isinstance(s, A.Let):
            self.inside(s.value, seen)
            if s.type is not None and s.mutable and s.name in seen and s.name not in self.consts:
                out.append(A.Assign(s.name, s.value, line=s.line, col=s.col))      # `x: Int = 3` a second time
                return
            seen.add(s.name)
        elif isinstance(s, A.Assign):
            self.inside(s.value, seen)
            if s.name not in seen and not self.strict:
                seen.add(s.name)
                out.append(A.Let(s.name, self.writes[s.name] > 1, None, s.value, line=s.line, col=s.col))
                out[-1].bare = True
                return
        elif isinstance(s, A.LetTuple):
            self.inside(s.value, seen)
            if getattr(s, "bare", False):
                return self.tuple(s, seen, out)
            seen.update(s.names)
        elif isinstance(s, A.ExprStmt):
            self.branches(s.expr, seen, out)
            self.inside(s.expr, seen)
        elif isinstance(s, (A.For, A.ForBatch)):
            names = s.names or [s.var]
            if getattr(self.fn, "py", False) and not self.strict:     # what the loop leaves behind, read after it
                for n in sorted(self.inner(s.body) | set(names)):
                    if n not in seen and n != "_" and not n.startswith("_t") and self.read_after(s, n):
                        seen.add(n)
                        self.writes[n] = max(2, self.writes.get(n, 0))
                        out.append(A.Declare(n, line=s.line, col=s.col))
            for e in ((s.start, s.end, s.step) if isinstance(s, A.For) else (s.call,)):
                self.inside(e, seen)
            again = [n for n in names if n in seen and n not in self.consts and n != "_"]
            if getattr(self.fn, "py", False) and not self.strict:     # `for line in xs: line = line.strip()`
                at = {"line": s.line, "col": s.col}
                for n in [n for n in names if n not in seen and self.reassigned(s.body, n)]:
                    self.n += 1
                    temp = f"_t{self.n}_{n}"
                    s.body.stmts.insert(0, A.Assign(n, A.Name(temp, **at), **at))
                    self.writes[temp], self.writes[n] = 2, max(2, self.writes.get(n, 0))
                    names = [temp if x == n else x for x in names]
                if s.names:
                    s.names = names
                else:
                    s.var = names[0]
            if again and getattr(self.fn, "py", False) and not self.strict:     # `for x in xs` where x is a variable
                at = {"line": s.line, "col": s.col}
                self.n += 1
                new = {n: f"_t{self.n}_{n}" for n in again}
                for n in list(again):
                    if not self.read_outside(s, n):       # a name of its own, which may have another type
                        again.remove(n)
                        self.rename(s.body, n, new[n])
                        self.writes[new[n]] = 2
                s.body.stmts[:0] = [A.Assign(n, A.Name(new[n], **at), **at) for n in again]
                names = [new.get(n, n) for n in names]
                if s.names:
                    s.names = names
                else:
                    s.var = names[0]
            self.block(s.body, seen | set(names))
        elif isinstance(s, A.While):
            if getattr(self.fn, "py", False) and not self.strict:
                for n in sorted(self.inner(s.body)):
                    if n not in seen and n != "_" and not n.startswith("_t") and self.read_after(s, n):
                        seen.add(n)
                        self.writes[n] = max(2, self.writes.get(n, 0))
                        out.append(A.Declare(n, line=s.line, col=s.col))
            self.inside(s.cond, seen)
            self.block(s.body, seen)
        elif isinstance(s, A.AssignAt):
            self.inside([at for _, at in s.path], seen)
            self.inside(s.value, seen)
        elif isinstance(s, A.Attempt):
            for n in sorted(self.tried(s) or ()):
                if n not in seen and not self.strict:
                    seen.add(n)
                    out.append(A.Declare(n, line=s.line, col=s.col))
            inner = self.block(s.body, seen)
            for h in s.handlers:
                self.block(h.body, seen | ({h.bind} if h.bind else set()))
            for b, more in ((s.els, inner), (s.final, set())):
                if b is not None:
                    self.block(b, seen | more)
        elif isinstance(s, A.Raise):
            self.inside(s.msg, seen)
        elif isinstance(s, A.Return):
            self.inside(s.value, seen)
        out.append(s)

    def tuple(self, s: A.LetTuple, seen: set, out: list) -> None:
        """`a, b = e` where some of the names exist: through temporaries, then one assignment each."""
        at = {"line": s.line, "col": s.col}
        if not any(n in seen for n in s.names) and not any(self.writes[n] > 1 for n in s.names if n != "_"):
            seen.update(s.names)
            out.append(s)
            return
        self.n += 1
        temps = [n if n == "_" else f"_t{self.n}_{i}" for i, n in enumerate(s.names)]
        out.append(A.LetTuple(temps, s.value, **at))
        for n, t in zip(s.names, temps):
            if n == "_":
                continue
            value = A.Name(t, **at)
            if n in seen:
                out.append(A.Assign(n, value, **at))
            else:
                seen.add(n)
                out.append(A.Let(n, self.writes[n] > 1, None, value, **at))

    def branches(self, e, seen: set, out: list) -> None:
        """Names that every branch of this `if` / `match` assigns: declare them before it."""
        names = self.assigned(e)
        for n in sorted(names or ()):
            if n not in seen and not self.strict:
                seen.add(n)
                out.append(A.Declare(n, line=e.line, col=e.col))

    def assigned(self, e):
        """The names an expression's branches all assign; None: control never comes out of it."""
        if isinstance(e, A.If):
            parts = [e.then, e.els]
        elif isinstance(e, A.Match):
            parts = [a.body for a in e.arms]
        else:
            return set()
        found = [set() if p is None else self.after(p) if isinstance(p, A.Block) else self.assigned(p) for p in parts]
        live = [f for f in found if f is not None]
        return set.intersection(*live) if live else None

    def tried(self, s: A.Attempt):
        """The names that every way through this `try` assigns; None: control never comes out of it."""
        ways = [self.after(A.Block(s.body.stmts + (s.els.stmts if s.els is not None else [])))]
        ways += [self.after(h.body) for h in s.handlers]
        live = [w for w in ways if w is not None]
        end = self.after(s.final) if s.final is not None else set()
        return None if not live or end is None else set.intersection(*live) | end

    def after(self, b: A.Block):
        """Names assigned for certain when the block ends; None if it never ends."""
        names: set = set()
        for s in b.stmts:
            if isinstance(s, (A.Return, A.Break, A.Continue)):
                return None
            if isinstance(s, A.Assign) and not getattr(s, "mutates", False):
                names.add(s.name)
            elif isinstance(s, A.Attempt):
                inner = self.tried(s)
                if inner is None:
                    return None
                names |= inner
            elif isinstance(s, A.LetTuple) and getattr(s, "bare", False):
                names.update(n for n in s.names if n != "_")
            elif isinstance(s, A.ExprStmt):
                inner = self.assigned(s.expr)
                if inner is None:
                    return None
                names |= inner
        return names

    def inside(self, n, seen: set) -> None:
        """The blocks inside an expression (the branches of an `if`, the arms of a `match`)."""
        if isinstance(n, (list, tuple)):
            for x in n:
                self.inside(x, seen)
        elif isinstance(n, A.If):
            self.inside(n.cond, seen)
            self.block(n.then, seen)
            if isinstance(n.els, A.Block):
                self.block(n.els, seen)
            else:
                self.inside(n.els, seen)
        elif isinstance(n, A.Match):
            self.inside(n.subject, seen)
            for a in n.arms:
                names = seen | ({a.bind} if a.bind else set()) | set(a.binds or [])
                if isinstance(a.body, A.Block):
                    self.block(a.body, names)
                else:
                    self.inside(a.body, names)
        elif isinstance(n, A.ListComp):
            self.inside([n.start, n.end, n.step], seen)
            self.inside([n.elt, n.cond], seen | set(n.names or [n.var]))
        elif isinstance(n, A.Node):
            for v in vars(n).values():
                if isinstance(v, (list, tuple, A.Node)):
                    self.inside(v, seen)
