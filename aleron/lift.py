"""Functions that read variables from outside them, and functions inside functions.

Run once on the program, before `scopes.declare`. Both become plain top-level fns whose extra parameters are the
outside variables they read (or change in place, inout.py), and every call passes the values along:

    rates = load()                                   def price(x, rates): x * rates[0]
    def price(x): x * rates[0]               ->      rates = load()
    print(price(3.0))                                print(price(3.0, rates=rates))

A call reads the value the variable has at that moment, as in Python. Giving an outside variable a new value inside
a fn stays an error (a fn gives its result back with `return`), and a call before the variable exists is an unknown
name.
"""
from __future__ import annotations

from . import ast as A


def python_style(prog: A.Program) -> bool:
    """Is the program written in Python's spelling? Then its values print as in Python."""
    return any(isinstance(it, A.FnDef) and getattr(it, "py", False) and not getattr(it, "prelude", False)
               for it in prog.items)


def walk(n, into_fns: bool = False):
    """The nodes under `n`, not those of fns defined inside it."""
    todo = [n]
    while todo:
        x = todo.pop()
        if isinstance(x, (list, tuple)):
            todo.extend(x)
        elif isinstance(x, A.Node):
            yield x
            if into_fns or not isinstance(x, A.FnDef):
                todo.extend(vars(x).values())


def bound(body) -> set:
    """Names that get a value of their own in this body, as Python sees it: plain assignments, loops, patterns."""
    out = set()
    for n in walk(body):
        if isinstance(n, A.Let):
            out.add(n.name)
        elif isinstance(n, A.Assign) and getattr(n, "rebind", None) == "=":
            out.add(n.name)
        elif isinstance(n, A.LetTuple):
            out.update(n.names)
        elif isinstance(n, (A.For, A.ForBatch)):
            out.update(n.names or [n.var])
        elif isinstance(n, A.ListComp):
            out.update(n.names or [n.var])
        elif isinstance(n, A.Lambda):
            out.add(n.var)
        elif isinstance(n, A.Arm):
            out.update([n.bind] if n.bind else [], n.binds or [])
    return out


def assigned(body) -> set:
    """Names a statement of the body gives a value (not loop variables inside comprehensions)."""
    out = set()
    for n in walk(body):
        if isinstance(n, (A.Let, A.Assign)):
            out.add(n.name)
        elif isinstance(n, A.LetTuple):
            out.update(n.names)
        elif isinstance(n, (A.For, A.ForBatch)):
            out.update(n.names or [n.var])
    return out


def augmented(body) -> set:
    """`total += 1`: in Python this makes the name local (or needs `global`), so it never means the outside one."""
    return {n.name for n in walk(body) if isinstance(n, A.Assign) and getattr(n, "rebind", "=") not in ("=", None)}


def reads(body) -> set:
    return ({n.name for n in walk(body) if isinstance(n, A.Name)}
            | {n.name for n in walk(body) if isinstance(n, A.AssignAt)}
            | {n.name for n in walk(body) if isinstance(n, A.Assign) and not getattr(n, "rebind", None)})


def calls(body, fns) -> list:
    """Calls of these fns (`xs.append(v)` is a call of the builtin `push`, not of a fn `push` of the program)."""
    return [n for n in walk(body) if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.name in fns
            and not getattr(n.func, "builtin", False)]


def boxes(prog: A.Program) -> None:
    """`nonlocal n` / `global n`: n becomes a list of one item, which every fn that gets it can change."""
    tops = [it for it in prog.items if isinstance(it, A.FnDef) and it.body is not None]
    script = next((f for f in tops if getattr(f, "script", False)), None)

    def declared(f) -> set:
        return {x for n in walk(f.body) if isinstance(n, A.Nonlocal) for x in n.names}

    def inner(f) -> list:
        return [n for n in walk(f.body) if isinstance(n, A.FnDef)]

    def visit(f, more=()):
        fns = inner(f) + [g for g in more if g is not f]
        names = set().union(*(declared(g) for g in fns), set()) & (assigned(f.body) | {p.name for p in f.params})
        if names:
            box(f, names, True)
            for g in fns:
                mine = names - {p.name for p in g.params} - (bound(g.body) - declared(g))
                box(g, mine, False)
                for h in inner(g):
                    box(h, mine - {p.name for p in h.params} - (bound(h.body) - declared(h)), False)
        for g in inner(f):
            visit(g)
    for f in tops:
        visit(f, tops if f is script else ())
    for f in tops:
        for n in walk(f.body, True):
            if isinstance(n, A.Block):
                n.stmts[:] = [s for s in n.stmts if not isinstance(s, A.Nonlocal)]


def box(f: A.FnDef, names: set, owner: bool) -> None:
    def at(n):
        return {"line": n.line, "col": n.col}

    def cell(n, name):
        return A.Index(A.Name(name, **at(n)), [("at", A.Num(0, **at(n)))], **at(n))

    def change(stmts: list) -> None:
        out = []
        for s in stmts:
            if isinstance(s, A.LetTuple) and set(s.names) & names:
                new = {n: f"_b{s.line}_{s.col}_{n}" for n in s.names if n in names}
                s.names = [new.get(n, n) for n in s.names]
                out.append(s)
                for n, t in new.items():
                    v = A.Name(t, **at(s))
                    out.append(A.Assign(n, A.ListLit([v], **at(s)), **at(s)) if owner else
                               A.AssignAt(n, [("at", A.Num(0, **at(s)))], v, cell(s, n), **at(s)))
                    if owner:
                        out[-1].rebind = "="
            elif isinstance(s, A.Assign) and s.name in names:
                if owner and getattr(s, "rebind", None) == "=":
                    s.value = A.ListLit([s.value], **at(s))
                    out.append(s)
                elif getattr(s, "rebind", None):
                    out.append(A.AssignAt(s.name, [("at", A.Num(0, **at(s)))], s.value, cell(s, s.name), **at(s)))
                else:                        # xs.append(v)
                    out.append(A.AssignAt(s.name, [("at", A.Num(0, **at(s)))], s.value, cell(s, s.name), **at(s)))
            elif isinstance(s, A.AssignAt) and s.name in names:
                s.path = [("at", A.Num(0, **at(s)))] + list(s.path)
                out.append(s)
            else:
                out.append(s)
        stmts[:] = out
    made = set()
    for n in list(walk(f.body)):             # the names first: what `change` makes is not changed again
        if isinstance(n, A.Name) and n.name in names and id(n) not in made and not getattr(n, "builtin", False):
            c = cell(n, n.name)
            made.add(id(c.obj))
            n.__class__, n.__dict__ = c.__class__, dict(vars(c))
    for n in list(walk(f.body)):
        if isinstance(n, A.Block):
            change(n.stmts)
    if owner:
        for p in f.params:
            if p.name in names:
                s = A.Assign(p.name, A.ListLit([A.Name(p.name, **at(f))], **at(f)), **at(f))
                s.rebind = "="
                f.body.stmts.insert(0, s)


def sizes(prog: A.Program) -> None:
    """`model Net: emb: Embedding(V -> 32)` where the script computed V: the model gets a parameter `V`, and the calls
    that make such a model pass the variable along."""
    script = next((it for it in prog.items if isinstance(it, A.FnDef) and getattr(it, "script", False)), None)
    if script is None:
        return
    here, need = assigned(script.body) - {it.name for it in prog.items if isinstance(it, A.ConstDef)}, {}
    for md in prog.items:
        if isinstance(md, A.ModelDef):
            found = {n.name for f in md.fields for n in walk([f.args, list(f.kwargs.values())]) if isinstance(n, A.DSym)}
            found &= here - {p.name for p in md.params or []}
            if found:
                need[md.name] = sorted(found)
                md.params = list(md.params or []) + [A.Param(n, A.TypeName("Int", [], line=md.line, col=md.col),
                                                             line=md.line, col=md.col) for n in sorted(found)]
    for f in prog.items if need else ():
        if not isinstance(f, A.FnDef) or f.body is None:
            continue
        for c in walk(f.body, True):
            if isinstance(c, A.Call) and isinstance(c.func, A.Name):
                name = c.args[0].name if c.func.name == "load_model" and c.args and isinstance(c.args[0], A.Name) else c.func.name
                given = {k for k, _ in c.kwargs}
                c.kwargs = list(c.kwargs) + [(v, A.Name(v, line=c.line, col=c.col)) for v in need.get(name, ()) if v not in given]


def training(prog: A.Program) -> None:
    """PyTorch's `opt.zero_grad()`, `loss.backward()`, `opt.step()` are Aleron's `step(opt, loss)`; `m.train()` and
    `m.eval()` need no words here."""
    def method(s, *names):
        e = s.expr if isinstance(s, A.ExprStmt) else None
        f = e.func if isinstance(e, A.Call) else None
        return f.obj if isinstance(f, A.Field) and f.name in names and isinstance(f.obj, A.Name) and len(e.args) < 2 else None

    mine = {it.name.split(".")[-1] for it in prog.items if isinstance(it, A.FnDef)}
    if not any(isinstance(it, A.ModelDef) for it in prog.items) or mine & {"step", "backward"}:
        return
    for f in prog.items:
        for b in walk(f.body, True) if isinstance(f, A.FnDef) and f.body is not None else ():
            if not isinstance(b, A.Block):
                continue
            loss, out = None, []
            for s in b.stmts:
                if method(s, "zero_grad", "train", "eval") is not None:
                    continue
                if (x := method(s, "backward")) is not None:
                    loss = x
                    continue
                if loss is not None and (x := method(s, "step")) is not None:
                    at = {"line": s.line, "col": s.col}
                    s = A.ExprStmt(A.Call(A.Name("step", **at), [x, loss], [], **at), **at)
                out.append(s)
            b.stmts[:] = out or b.stmts[:1]


def lift(prog: A.Program) -> None:
    training(prog)
    sizes(prog)
    boxes(prog)
    fns = {it.name: it for it in prog.items if isinstance(it, A.FnDef) and it.body is not None}
    for f in list(fns.values()):
        hoist(prog, f, fns)
    script = next((f for f in fns.values() if getattr(f, "script", False)), None)
    if script is None:
        return
    known = {it.name for it in prog.items if hasattr(it, "name")}
    share([f for f in fns.values() if f is not script and "." not in f.name and not getattr(f, "lifted", False)],
          assigned(script.body) - known, fns)


def hoist(prog: A.Program, outer: A.FnDef, fns: dict) -> None:
    """Move the fns defined inside `outer` to the top level."""
    inner = []
    for b in [n for n in walk(outer.body) if isinstance(n, A.Block)]:
        inner += [s for s in b.stmts if isinstance(s, A.FnDef)]
        b.stmts[:] = [s for s in b.stmts if not isinstance(s, A.FnDef)]
    if not inner:
        return
    names = {}
    for f in inner:
        new = f.name
        while new in fns:
            new = f"{outer.name.replace('.', '_')}_{new}"
        names[f.name] = f
        for body in [outer.body] + [g.body for g in inner]:
            for n in walk(body):
                if isinstance(n, A.Name) and n.name == f.name and not getattr(n, "builtin", False):
                    n.name = new
        f.name = new
        fns[new] = f
        prog.items.append(f)
    here = {p.name for p in outer.params} | assigned(outer.body)
    share(inner, here, {f.name: f for f in inner}, callers=[outer])
    for f in inner:
        f.lifted = True
        hoist(prog, f, fns)


def share(fns: list, outside: set, targets: dict, callers: list = ()) -> None:
    """Give each of `fns` the variables of `outside` that it reads as parameters, and pass them in every call."""
    own = {f.name: {p.name for p in f.params} | bound(f.body) for f in fns}
    need = {f.name: (reads(f.body) & outside) - own[f.name] - augmented(f.body) for f in fns}
    again = True
    while again:
        again = False
        for f in fns:
            for c in calls(f.body, need):
                more = need[c.func.name] - need[f.name] - own[f.name]
                if more:
                    need[f.name] |= more
                    again = True
    if not any(need.values()):
        return
    everyone = list(targets.values()) + [f for f in callers if f not in targets.values()]
    for f in everyone:
        for c in calls(f.body, need):
            at = {"line": c.line, "col": c.col}
            given = {k for k, _ in c.kwargs}
            c.kwargs = list(c.kwargs) + [(v, A.Name(v, **at)) for v in sorted(need[c.func.name] - given)]
    for f in fns:
        f.params = list(f.params) + [A.Param(v, None, line=f.line, col=f.col) for v in sorted(need[f.name])]
