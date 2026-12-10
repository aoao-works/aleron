"""Data-flow checks that run after type checking: mistakes that type-check and run but give wrong results.

Each value gets an abstract fact (V): which test-data sources it depends on, whether it is a per-feature
statistic of test data, whether it is a probability (softmax/sigmoid output), and in which order its rows
are (the permutations applied to them). User functions are analyzed per call site with the facts of the
actual arguments, so `load("test.csv")` and `load("train.csv")` are told apart.

  E0307  cross_entropy given probabilities (softmax applied twice)
  E0601  the training loss depends on test data
  E0602  data transformed with a statistic computed on test data
  E0603  a decision in a loop depends on test data (model selection / early stopping on the test set)
  E0604  predictions and targets whose rows are in different orders (one side shuffled, the other not)
  E0605  `step(opt, loss)` where the loss is computed with a model other than the one `opt` updates
  W0605  early stopping / model selection on the data the model is trained on
  W0606  a loop selected a best epoch, but the test score after it uses the model as trained last

Row data also carries its lineage: the file it was read from and the row slices taken from it
(`d[0..640]`, `take(d, p[640..800])`). A metric remembers the lineage of the rows it was computed on, and
`step` records the lineage of the rows the model is trained on. A decision on a metric whose rows contain
training rows (its lineage is a prefix of a trained lineage) is W0605.

Model values carry their identity (the constructor or `copy` call), and so do the tensors computed with
them. A loop that trains a model and selects (an `if` on a metric that assigns / breaks) leaves that model
"past its best": a test metric computed with it after the loop is W0606, unless it is trained again
without selection. `copy(m)` makes a new identity, so `best_m = copy(m)` is the fix.

It also finds evaluation-only calls: user-function and layer calls whose result never reaches the loss of a
`step`. They are marked `eval_only`, and codegen runs them without autograd (less memory, Dropout off).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from . import ast as A
from .ast import expr_key, src_of
from .diagnostics import Diag, show_line
from .types import ListT, StructT, TensorT

TEST_NAME = re.compile(r"(?i)(^|[^a-z])(test|holdout)([^a-z]|$)")
PROB_FNS = ("softmax", "sigmoid", "log_softmax")


@dataclass(frozen=True)
class V:
    test: frozenset = frozenset()     # origins (line, col, text) of test data this value depends on
    stat: frozenset = frozenset()     # origins of per-feature statistics of test data
    prob: str | None = None           # "softmax" / "sigmoid" / "log_softmax" if the value is a probability
    order: tuple | None = None        # permutations applied to the rows; () = original; None = not row data
    perm: tuple | None = None         # origin of the randperm this index tensor comes from
    sites: frozenset = frozenset()    # ids of the user-function and layer calls this value is computed from
    src: frozenset = frozenset()      # row lineages: (file key, slice ids...) for row data
    mon: frozenset = frozenset()      # row lineages a metric (accuracy, loss) was computed on
    strs: frozenset = frozenset()     # string literals a Str value is built from (to name files)
    models: frozenset = frozenset()   # identities of the model instances this value is computed with


ROWS = V(order=())
PLAIN = V()


def join(a, b):
    if isinstance(a, tuple) or isinstance(b, tuple):
        if a == PLAIN or b == PLAIN:      # an empty list joined with its first (tuple) item: the item, slot by slot
            return b if a == PLAIN else a
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return tuple(join(x, y) for x, y in zip(a, b))
        return join(taint(a), taint(b))
    return V(a.test | b.test, a.stat | b.stat, a.prob if a.prob == b.prob else None,
             a.order if a.order == b.order else None, a.perm if a.perm == b.perm else None, a.sites | b.sites,
             a.src | b.src, a.mon | b.mon, a.strs | b.strs, a.models | b.models)


def taint(*vs: V) -> V:
    """Only the dependence on test data (for values that are not row data)."""
    out = PLAIN
    for v in vs:
        if isinstance(v, tuple):
            v = taint(*v)
        out = V(out.test | v.test, out.stat | v.stat, sites=out.sites | v.sites, mon=out.mon | v.mon,
                models=out.models | v.models)
    return out


def origin(node, text: str) -> tuple:
    return (node.line, node.col, text)


def where(origins) -> str:
    line, _, text = min(origins)
    return f"{text} at line {show_line(line)}"


def rank(e) -> int:
    t = getattr(e, "ty", None)
    return len(t.dims) if isinstance(t, TensorT) else 0


class Flow:
    def __init__(self, prog: A.Program, chk):
        self.prog, self.chk = prog, chk
        self.diags: list[Diag] = []
        self.seen: set = set()
        self.mute = 0            # > 0 while iterating loops to a fixed point: do not report yet
        self.loops = 0
        self.stack: list[str] = []
        self.memo: dict = {}
        self.memo_ends: dict = {}         # the same -> the parameters a fn changes, at its end
        self.ends: dict = {}              # fn -> the same, for the call just analyzed
        self.ret: list = []
        self.calls: dict = {}    # id -> user/layer Call node analyzed
        self.trained: set = set()
        self.trained_src: set = set()
        self.loopctx: list[dict] = []   # per enclosing loop: models trained, line of a selection
        self.stale: dict = {}           # model identity -> line of the selection that left it past its best
        self.model_at: dict = {}        # model identity id -> (line, source) of the call that made it

    def error(self, code, msg, node, fix=None, key=None):
        if self.mute:
            return
        k = key or (code, node.line, node.col)
        if k in self.seen:
            return
        self.seen.add(k)
        self.diags.append(Diag(code, msg, node.line, node.col, fix=fix))

    def run(self) -> list[Diag]:
        if "main" in self.chk.fns:
            self.call_fn("main", [])
            for i, node in self.calls.items():
                node.eval_only = i not in self.trained
        self.diags.sort(key=lambda d: (d.line, d.col))
        return self.diags

    # ---- functions
    def call_fn(self, name: str, args: list) -> V:
        if name in self.stack:           # recursion: assume the result depends on every argument
            out = PLAIN
            for a in args:
                out = join(out, a) if out is not PLAIN else a
            return out
        key = (name, tuple(args), self.mute > 0, self.loops > 0)
        if key in self.memo:
            self.ends[name] = self.memo_ends[key]
            return self.memo[key]
        sig = self.chk.fns[name]
        if sig.node.body is None:       # extern (Python): the result depends on every argument
            out = taint(*args)
            items = getattr(sig.ret, "ok", sig.ret)
            strs = tuple(sorted(s for a in args if not isinstance(a, tuple) for s in a.strs))

            def part(t, i):            # a tensor it returns is rows of its own: load("train") / load("test")
                if not isinstance(t, TensorT):
                    return out
                index = t.dtype in ("i64", "i32") and len(t.dims) == 1      # val_idx = split(...): rows chosen
                if not t.dims or t.dims[0].is_const() and not index:     # fixed sizes: not rows (a column mean)
                    return replace(out, order=None, src=frozenset())
                return replace(out, order=(), src=frozenset({(("extern", name, strs, i),)}))
            self.ends.pop(name, None)
            return tuple(part(t, i) for i, t in enumerate(items.items)) if hasattr(items, "items") else part(items, 0)
        env = {pname: a for (pname, _), a in zip(sig.params, args)}
        self.stack.append(name)
        self.ret.append([])
        tail = self.block(sig.node.body, env)
        rets = self.ret.pop() + [tail]
        self.stack.pop()
        out = rets[0]
        for r in rets[1:]:
            out = join(out, r)
        self.memo[key] = out
        self.ends[name] = self.memo_ends[key] = {p: env[p] for p in getattr(sig.node, "inout", ()) if p in env}
        return out

    def change(self, e: A.Call, out, env: dict):
        """The variables that a call changes (`add(rows, line)`) now also depend on what the fn put in them."""
        ends = self.ends.get(e.target, {})
        for p, v in getattr(e, "changes", ()):
            if p in ends and v in env:
                env[v] = join(env[v], ends[p])
        return out

    # ---- statements
    def block(self, b: A.Block, env: dict) -> V:
        val = PLAIN
        for s in b.stmts:
            val = PLAIN
            if isinstance(s, (A.Let, A.Assign)):
                env[s.name] = self.expr(s.value, env)
            elif isinstance(s, A.AssignAt):
                self.assign_at(s, env)
            elif isinstance(s, A.Declare):
                env[s.name] = PLAIN
            elif isinstance(s, A.LetTuple):
                v = self.expr(s.value, env)
                for i, n in enumerate(s.names):
                    env[n] = v[i] if isinstance(v, tuple) and len(v) == len(s.names) else taint(v)
            elif isinstance(s, A.For) and s.end is None and not isinstance(s.start, A.ListLit):
                self.loop(s, env, self.item_vars(s, self.expr(s.start, env)))      # for acc in history: an item
            elif isinstance(s, A.For) and s.end is None:
                v = PLAIN
                for item in s.start.items:
                    v = join(v, self.expr(item, env))
                self.loop(s, env, self.item_vars(s, v))
            elif isinstance(s, A.For):
                self.expr(s.start, env)
                self.expr(s.end, env)
                if s.step is not None:
                    self.expr(s.step, env)
                self.loop(s, env, {s.var: PLAIN})
            elif isinstance(s, A.ForBatch):
                self.loop(s, env, self.batch_vars(s, env))
            elif isinstance(s, A.While):
                self.expr(s.cond, env)
                self.loop(s, env, {})
            elif isinstance(s, A.Attempt):
                self.block(s.body, env)
                if s.handlers:
                    self.branches(env, [lambda e: PLAIN] + [lambda e, h=h: self.handler(h, e) for h in s.handlers])
                for b in (s.els, s.final):
                    if b is not None:
                        self.block(b, env)
            elif isinstance(s, A.Return):
                if s.value is not None:
                    self.ret[-1].append(self.expr(s.value, env))
            elif isinstance(s, A.ExprStmt):
                val = self.expr(s.expr, env)
        return val

    def handler(self, h: A.Handler, env: dict) -> V:
        if h.bind:
            env[h.bind] = PLAIN
        return self.block(h.body, env)

    def item_vars(self, s, v) -> dict:
        """The loop variables of `for x in xs` / `for (a, b) in pairs`, given what the list holds."""
        if not s.names:
            return {s.var: v}
        if isinstance(v, tuple) and len(v) == len(s.names):
            return dict(zip(s.names, v))
        return {n: taint(v) for n in s.names}

    def assign_at(self, s: A.AssignAt, env: dict) -> None:
        """xs[i] = e: the list now also holds e. p.x = e: that field is now e."""
        for kind, at in s.path:
            if kind == "at":
                self.expr(at, env)
        v, old = self.expr(s.value, env), env.get(s.name, PLAIN)
        st = getattr(s.target.obj, "ty", None)
        if len(s.path) == 1 and s.path[0][0] == "field" and isinstance(st, StructT) and isinstance(old, tuple):
            names = list(self.chk.struct_fields.get(st.name, {}))
            if s.path[0][1] in names and len(old) == len(names):
                env[s.name] = tuple(v if n == s.path[0][1] else o for n, o in zip(names, old))
                return
        env[s.name] = join(old, taint(v) if isinstance(v, tuple) and not isinstance(old, tuple) and old != PLAIN else v)

    def batch_vars(self, s: A.ForBatch, env: dict) -> dict:
        """`batches` is randperm + take (one permutation for every tensor) + a row slice per batch."""
        b = s.call.bound if hasattr(s.call, "bound") else {}
        if "data" not in b:
            return {n: PLAIN for n in s.names}
        v = self.expr(b["data"], env)
        self.expr(b["size"], env)
        perm = None
        if "seed" in b:
            self.expr(b["seed"], env)
            perm = origin(s.call, "batches")
        items = list(v) if isinstance(v, tuple) else [v]
        out = {}
        for n, x in zip(s.names, items):
            order = x.order + (perm,) if perm is not None and x.order is not None else x.order
            out[n] = V(x.test, x.stat, x.prob, order, None, x.sites, frozenset(t + (id(s),) for t in x.src),
                       x.mon, models=x.models)
        return out

    def loop(self, s, env: dict, binds: dict) -> None:
        self.loopctx.append({"trained": set(), "select": None})
        self.loop_body(s, env, binds)
        ctx = self.loopctx.pop()
        for mdl in ctx["trained"]:
            if ctx["select"] is not None:
                self.stale[mdl] = ctx["select"]
            else:
                self.stale.pop(mdl, None)
        if self.loopctx:
            outer = self.loopctx[-1]
            outer["trained"] |= ctx["trained"]
            outer["select"] = outer["select"] or ctx["select"]

    def loop_body(self, s, env: dict, binds: dict) -> None:
        self.loops += 1
        self.mute += 1
        for _ in range(6):
            inner = dict(env)
            inner.update(binds)
            self.block(s.body, inner)
            new = {k: (join(v, inner[k]) if k in inner else v) for k, v in env.items()}
            if new == env:
                break
            env.update(new)
        self.mute -= 1
        inner = dict(env)
        inner.update(binds)
        self.block(s.body, inner)
        for k in env:
            env[k] = join(env[k], inner[k])
        self.loops -= 1

    def branches(self, env: dict, bodies) -> V:
        """Analyze alternative bodies (fn(env) -> V) and join the environments and values."""
        outs, envs = [], []
        for body in bodies:
            e = dict(env)
            outs.append(body(e))
            envs.append(e)
        for k in env:
            v = envs[0][k]
            for e in envs[1:]:
                v = join(v, e[k])
            env[k] = v
        out = outs[0]
        for o in outs[1:]:
            out = join(out, o)
        return out

    def body(self, b):
        if b is None:
            return lambda env: PLAIN
        if isinstance(b, A.Block):
            return lambda env: self.block(b, env)
        return lambda env: self.expr(b, env)

    # ---- expressions
    def expr(self, e, env: dict) -> V:
        if isinstance(e, A.StrLit):
            t = frozenset({origin(e, f'"{e.value}"')}) if TEST_NAME.search(e.value) else frozenset()
            return V(test=t, strs=frozenset({e.value}))
        if isinstance(e, A.Name):
            if e.name not in env and e.name in self.chk.consts:     # a constant: its literal's taint ("test.csv")
                return self.expr(self.chk.consts[e.name][2].value, {})
            return env.get(e.name, PLAIN)
        if isinstance(e, A.ListLit):
            if getattr(e, "is_list", False):        # a List value: its items' lineage, joined
                out = PLAIN
                for i in e.items:
                    out = join(out, self.expr(i, env))
                return out
            return taint(*(self.expr(i, env) for i in e.items))
        if isinstance(e, A.ListComp):
            inner = dict(env)
            v = self.expr(e.start, env)
            if e.end is not None:
                self.expr(e.end, env)
                v = PLAIN
            inner.update(self.item_vars(e, v))
            if e.cond is not None:
                v = self.expr(e.cond, inner)
            return self.expr(e.elt, inner)
        if isinstance(e, A.TupleLit):
            return tuple(self.expr(i, env) for i in e.items)
        if isinstance(e, A.Field):
            v = self.expr(e.obj, env)
            st = getattr(e.obj, "ty", None)
            if isinstance(st, StructT) and isinstance(v, tuple):
                # a struct is tracked field by field: reading s.train does not carry what s.test holds
                names = list(self.chk.struct_fields.get(st.name, {}))
                if e.name in names and len(v) == len(names):
                    return v[names.index(e.name)]
            return v
        if isinstance(e, A.Unary):
            v = self.expr(e.operand, env)
            return replace(taint(v) if isinstance(v, tuple) else v, prob=None, perm=None)
        if isinstance(e, A.Binary):
            return self.binary(e, env)
        if isinstance(e, (A.Index, A.Slice)) and isinstance(getattr(e.obj, "ty", None), ListT):
            for b in ([e.start, e.end] if isinstance(e, A.Slice) else [p for part in e.parts for p in part[1:]]):
                self.expr(b, env)
            return self.expr(e.obj, env)        # history[i] / history[1:]: what the list holds
        if isinstance(e, A.Index) and getattr(e, "take", False):
            return self.take(self.expr(e.obj, env), self.expr(e.parts[0][1], env))
        if isinstance(e, A.Index):
            v = self.expr(e.obj, env)
            if isinstance(v, tuple):               # t[0] of a tuple
                i = e.parts[0][1]
                k = i.value if isinstance(i, A.Num) else None
                return v[k] if k is not None and k < len(v) else taint(v)
            for part in e.parts:
                for b in part[1:]:
                    self.expr(b, env)
            first = e.parts[0][0]
            if first in ("range", "from"):
                tag = self.rows_tag(e, e.parts[0][1], e.parts[0][2] if first == "range" else None)
                return replace(v, perm=None, prob=None, src=frozenset(t + (tag,) for t in v.src))
            if first == "at":
                return replace(v, perm=None, prob=None, order=None, src=frozenset())
            return replace(v, perm=None, prob=None)
        if isinstance(e, (A.Slice, A.Try)):
            v = self.expr(e.obj if isinstance(e, A.Slice) else e.expr, env)
            if isinstance(e, A.Slice):
                self.expr(e.start, env)
                self.expr(e.end, env)
                tag = self.rows_tag(e, e.start, e.end)
                v = replace(v, src=frozenset(t + (tag,) for t in v.src))
            return v
        if isinstance(e, A.If):
            c = self.expr(e.cond, env)
            if isinstance(c, tuple):
                c = taint(c)
            if c.test and (c.models or c.mon) and self.loops and decides(e):      # (not: reading the test file)
                self.error("E0603", "a decision inside a loop depends on test data "
                           f"({where(c.test)}): this selects the model on the test set, so the reported "
                           "test score is optimistic", e.cond,
                           fix="decide with validation data; evaluate on test data only to report the selected model")
            if c.mon and not c.test and self.loopctx and decides(e) and self.loopctx[-1]["select"] is None:
                self.loopctx[-1]["select"] = e.cond.line
            if not c.test and self.loops and decides(e) and self.on_trained(c.mon):
                self.error("W0605", "a decision inside a loop depends on a metric computed on training rows "
                           "(all or some of the rows the model is trained on): it keeps improving while the model "
                           "overfits, so early stopping / the selected setting say nothing about unseen data", e.cond,
                           fix="decide on rows the model never trains on: let sh = shuffle(d, seed=0); "
                           "train on sh[:k], decide on sh[k:] (no overlap)")
            return self.branches(env, [self.body(e.then), self.body(e.els)])
        if isinstance(e, A.Match):
            s = self.expr(e.subject, env)

            def arm_body(arm):
                def run(env2):
                    if arm.bind is not None:
                        env2[arm.bind] = s if arm.kind == "ok" else taint(s)
                    for b in arm.binds or []:
                        env2[b] = taint(s)
                    return self.body(arm.body)(env2)
                return run
            return self.branches(env, [arm_body(a) for a in e.arms])
        if isinstance(e, A.Call):
            return self.call(e, env)
        return PLAIN

    def binary(self, e: A.Binary, env: dict) -> V:
        l, r = self.expr(e.left, env), self.expr(e.right, env)
        if isinstance(l, tuple) or isinstance(r, tuple):      # `p == q` of two structs: a Bool from both
            return taint(l, r)
        for stat_side, data_side, data_e in ((l, r, e.right), (r, l, e.left)):
            if stat_side.stat and rank(data_e) >= 2 and not data_side.stat:
                self.error("E0602", f"`{e.op}` transforms data with a statistic of the test set "
                           f"({where(stat_side.stat)}): the test set must be preprocessed exactly like the "
                           "training set", e,
                           fix="compute mean/std on the training data and reuse them: (x_test - mu_train) / sd_train",
                           key=("E0602", min(stat_side.stat)))
        if l.order is None or l.order == r.order:
            order = r.order if l.order is None else l.order
        elif r.order is None:
            order = l.order
        else:
            order = l.order if len(l.order) > len(r.order) else r.order
        mon = l.mon | r.mon
        if e.op in ("==", "!=", "-") and bool(l.models) != bool(r.models) and l.src and r.src:
            # a hand-written metric: predictions compared with (or subtracted from) the rows' labels
            mon = mon | l.src | r.src
        return V(l.test | r.test, l.stat | r.stat, None, order, None, l.sites | r.sites,
                 l.src | r.src, mon, l.strs | r.strs, l.models | r.models)

    def call(self, e: A.Call, env: dict) -> V:
        k = getattr(e, "kind", None)
        if k == "user":
            self.calls[id(e)] = e
            return site_of(self.change(e, self.call_fn(e.target, [self.expr(a, env) for a in e.ordered]), env), e)
        if k == "layer":
            self.calls[id(e)] = e
            x = self.expr(e.args[0], env)
            obj = self.expr(e.func.obj, env) if isinstance(e.func, A.Field) else PLAIN
            return V(x.test, x.stat, None, x.order, None, x.sites | {id(e)}, x.src, x.mon, models=x.models | obj.models)
        if k == "model":
            self.model_at[id(e)] = (e.line, src_of(e))
            return V(models=frozenset({("new", id(e))}))
        if k == "struct":
            given = {n: self.expr(v, env) for n, v in e.kwargs}
            return tuple(given.get(n, PLAIN) for n in self.chk.struct_fields.get(e.target, {}))
        if k != "builtin":
            vs = [self.expr(a, env) for a in e.args] + [self.expr(v, env) for _, v in e.kwargs]
            return taint(*vs)
        name = e.target
        if name == "print":
            for a in e.args:
                self.expr(a, env)
            return PLAIN
        a = {n: self.expr(x, env) for n, x in e.bound.items() if n != "key"}
        x = a.get("x")
        if name in ("sorted", "max", "min") and "key" in e.bound:
            lam = e.bound["key"]
            xs = a["xs"] if name == "sorted" else x
            inner = dict(env)
            inner[lam.var] = xs
            self.expr(lam.body, inner)
            return xs if name == "sorted" else taint(xs)
        if name == "push":
            return join(a["xs"], a["x"])
        if name in ("sorted", "reversed"):
            return a["xs"]
        if name == "enumerate":
            return (PLAIN, a["xs"])
        if name == "zip":
            return (a["a"], a["b"])
        if name == "items":
            return (taint(a["d"]), a["d"])
        if name == "len":
            return taint(a["xs"])
        if name in ("max", "min") and "a" in a:
            return taint(*a.values())
        if name in ("sum", "mean", "max", "min") and isinstance(getattr(e.bound["x"], "ty", None), ListT):
            return taint(x)            # max(history): a number from the list's metrics
        if name in PROB_FNS:
            return replace(x, prob=name, perm=None)
        if name == "log":
            return replace(x, prob="log_softmax" if x.prob == "softmax" else None, perm=None)
        if name in ("relu", "gelu", "tanh", "exp", "sqrt", "abs"):
            return replace(x, prob=None, perm=None)
        if name in ("sum", "mean", "std", "argmax", "max", "min"):
            ax = getattr(e, "axis", None)
            stat = x.stat
            if x.test and ax == 0 and rank(e.bound["x"]) >= 2:
                stat = stat | {origin(e, f"{name}(..., dim=0) of test data")}
            rows = ax not in (None, 0)
            return V(x.test, stat, None, x.order if rows else None, None, x.sites, x.src if rows else frozenset(), x.mon,
                     models=x.models)
        if name in ("flatten", "reshape", "transpose", "unsqueeze", "cast", "col", "cols"):
            return replace(x, perm=None, prob=x.prob if name in ("reshape", "transpose") else None)
        if name == "take":
            return self.take(x, a["idx"])
        if name == "select":
            m = a["mask"]
            tag = ("mask", expr_key(e.bound["mask"]))     # the same mask picks the same rows
            return V(x.test | m.test, x.stat, None, None, None, x.sites | m.sites,
                     frozenset(t + (tag,) for t in x.src), x.mon, models=x.models)
        if name == "copy":
            self.model_at[id(e)] = (e.line, src_of(e))
            return V(models=frozenset({("copy", id(e))}))
        if name == "load_model":
            self.model_at[id(e)] = (e.line, src_of(e))
            return V(models=frozenset({("load", id(e))}))
        if name == "shuffle":
            perm = origin(e, "shuffle")
            def one(v):
                return replace(v, order=v.order + (perm,) if v.order is not None else None, perm=None)
            d = a["data"]
            return tuple(one(v) for v in d) if isinstance(d, tuple) else one(d)
        if name == "randperm":
            return V(perm=origin(e, "randperm"), src=frozenset({(("perm", e.line, e.col),)}))
        if name in ("randn", "randint", "zeros", "ones"):
            return ROWS
        if name == "read_csv":
            key = ("file", *sorted(a["path"].strs)) if a["path"].strs else ("file", e.line, e.col)
            return V(test=a["path"].test, order=(), src=frozenset({(key,)}))
        if name in ("ok", "err"):
            return next(iter(a.values()))
        if name in ("cross_entropy", "accuracy", "mse"):
            self.pair(e, name, a)
            self.past_best(e, name, a)
            return replace(taint(*a.values()), mon=frozenset().union(*(v.src | v.mon for v in a.values())))
        if name == "step":
            loss = a["loss"]
            self.borrow(e, a["opt"], loss)
            self.trained |= loss.sites
            self.trained_src |= loss.mon
            if self.loopctx:
                # the models the optimizer holds (a frozen encoder whose outputs feed the loss is not trained)
                self.loopctx[-1]["trained"] |= a["opt"].models or loss.models
            if loss.test:
                self.error("E0601", f"the training loss depends on test data ({where(loss.test)}): "
                           "the model is trained on the data it will be evaluated on", e,
                           fix="train on the training split; use test data only for the final evaluation"
                           + ("; an extern call's results all count as test data when any argument is a test "
                              "path: load training and test data with separate calls"
                              if any(s.node.body is None for s in self.chk.fns.values()) else ""))
            return PLAIN
        return taint(*a.values())

    def take(self, x: V, idx: V) -> V:
        order = x.order + (idx.perm,) if x.order is not None and idx.perm is not None else None
        # randperm(n)[:k]: the selection is the slice after the permutation; an index tensor from an extern
        # function (val_idx, fit_idx = split(...) in Python) is a selection of its own
        tails = {t if t and t[0][0] == "extern" else t[1:] for t in idx.src} or {()}
        src = frozenset(t + tail for t in x.src for tail in tails)
        return V(x.test | idx.test, x.stat, x.prob, order, None, x.sites | idx.sites, src, x.mon, models=x.models)

    def borrow(self, e: A.Call, opt: V, loss: V) -> None:
        """E0605: an optimizer updates the weights of the model it was created from (Rust: it holds a mutable
        borrow of that model). A loss computed only with other model instances gives those weights no update:
        in PyTorch `step()` silently changes nothing."""
        if not opt.models or not loss.models or opt.models & loss.models:
            return
        def name(ids):
            line, text = min(self.model_at.get(i[1], (0, "?")) for i in ids)
            return f"`{text}` (line {show_line(line)})"
        self.error("E0605", f"the optimizer updates the model from {name(opt.models)}, but this loss is computed with "
                   f"the model from {name(loss.models)}: step changes nothing", e.bound["loss"],
                   fix="compute the loss with the model the optimizer was created from, or create the optimizer "
                       "from the model you train: let opt = adam(m2, lr=...)")

    def past_best(self, e: A.Call, name: str, a: dict) -> None:
        test = frozenset().union(*(v.test for v in a.values()))
        models = frozenset().union(*(v.models for v in a.values()))
        hits = sorted(self.stale[mdl] for mdl in models if mdl in self.stale)
        if test and hits:
            self.error("W0606", f"this test score uses the model as it is after the last epoch, but the loop "
                       f"selected a best epoch (line {show_line(hits[0])}): the reported model is not the selected one", e,
                       fix="keep the selected weights: var best_m = copy(m) before the loop, best_m = copy(m) on a "
                       "new best, and evaluate best_m (or record the test score when validation improves)")

    def rows_tag(self, e, lo, hi):
        """Lineage step for a row slice: ("rows", lo, hi) when the bounds are known (hi None = to the end),
        so equal or overlapping ranges of the same rows are recognized; otherwise a unique id."""
        if isinstance(hi, A.Call) and isinstance(hi.func, A.Name) and hi.func.name == "rows":
            hi = None                      # x[k..rows(x)]: to the end
        a = self.static_int(lo)
        b = self.static_int(hi) if hi is not None else None
        if a is None or (hi is not None and b is None):
            return id(e)
        return ("rows", a, b)

    def static_int(self, e):
        if isinstance(e, A.Num):
            return e.value
        if isinstance(e, A.Name) and e.name in self.chk.consts and isinstance(self.chk.consts[e.name][1], int):
            return self.chk.consts[e.name][1]
        d = self.chk.dim_of_expr(e) if isinstance(e, (A.Binary, A.Unary)) else None
        return d.value() if d is not None and d.is_const() else None

    def on_trained(self, mon) -> bool:
        """Do the measured rows include rows a loss was computed on (same rows, a superset, or an overlap)?"""
        return any(overlaps(m, t) for m in mon for t in self.trained_src)

    def pair(self, e: A.Call, name: str, a: dict) -> None:
        pk, tk = ("a", "b") if name == "mse" else ("logits", "target")
        p, t = a[pk], a[tk]
        if name == "cross_entropy" and p.prob:
            self.error("E0307", f"`cross_entropy` applies log_softmax itself, but `logits` is the output of "
                       f"`{p.prob}`: the loss is computed on probabilities and training is slow or stalls",
                       e.bound[pk], fix=f"pass the raw scores: remove {p.prob}(...) before cross_entropy")
        if p.order is not None and t.order is not None and p.order != t.order:
            self.error("E0604", f"rows of `{A.src_of(e.bound[pk])}` and `{A.src_of(e.bound[tk])}` are in different "
                       f"orders: {describe(p.order)} vs {describe(t.order)}, so examples are paired with the "
                       "wrong targets", e,
                       fix="batch inputs and targets together: for (xb, yb) in batches((x, y), size=K, seed=e)"
                       if any(o[2] in ("batches", "shuffle") for o in p.order + t.order)
                       else "apply the same permutation to inputs and targets: take(x, p) and take(y, p)")


def site_of(v, e):
    if isinstance(v, tuple):
        return tuple(site_of(x, e) for x in v)
    return replace(v, sites=v.sites | {id(e)})


def describe(order: tuple) -> str:
    if not order:
        return "original order"
    return " then ".join(f"shuffled by {p[2]} at line {show_line(p[0])}" for p in order)


def decides(e: A.If) -> bool:
    """Does this `if` change state or control flow (assign a var, break, return), not just print?"""
    def walk(n) -> bool:
        if isinstance(n, (A.Assign, A.AssignAt, A.Break, A.Return)):
            return True
        if isinstance(n, A.Block):
            return any(walk(s) for s in n.stmts)
        if isinstance(n, A.If):
            return walk(n.then) or walk(n.els)
        if isinstance(n, A.ExprStmt):
            return walk(n.expr)
        if isinstance(n, (A.For, A.ForBatch, A.While)):
            return walk(n.body)
        return False
    return walk(e.then) or walk(e.els)


def overlaps(m: tuple, t: tuple) -> bool:
    for a, b in zip(m, t):
        if a == b:
            continue
        if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "rows":
            hi_a = a[2] if a[2] is not None else float("inf")
            hi_b = b[2] if b[2] is not None else float("inf")
            return max(a[1], b[1]) < min(hi_a, hi_b)
        return False
    return len(m) <= len(t)


def check(prog: A.Program, chk) -> list[Diag]:
    return Flow(prog, chk).run()
