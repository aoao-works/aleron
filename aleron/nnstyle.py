"""PyTorch's own spelling of models and training, read as Aleron's.

    class Net(nn.Module): ...                       a model
    net = nn.Sequential(nn.Linear(8, 4), nn.ReLU()) a model made from layers in a row, and one such model
    torch.optim.Adam(net.parameters(), lr=0.01)     adam(net, lr=0.01)
    opt.zero_grad(); loss.backward(); opt.step()    step(opt, loss)
    with torch.no_grad(): / net.eval()              nothing: Aleron knows by itself

What is random and has no seed= gets one. A program with something else of PyTorch's in it is not read this way: Odd is
raised, and the program is checked and run as Python (plain.py).
"""
from __future__ import annotations

from . import ast as A
from .diagnostics import AleronError, Diag

STEPS = {"ReLU": "relu", "GELU": "gelu", "Sigmoid": "sigmoid", "Tanh": "tanh", "Flatten": "flatten"}
LAYERS = {"Linear": ("in_features", "out_features"), "Conv2d": ("in_channels", "out_channels", "kernel_size", "stride", "padding"),
          "MaxPool2d": ("kernel_size", "stride"), "Embedding": ("num_embeddings", "embedding_dim"),
          "LayerNorm": ("normalized_shape",), "Dropout": ("p",)}
LOSSES = {"CrossEntropyLoss": "cross_entropy", "MSELoss": "mse"}
NN = {*STEPS, *LAYERS, *LOSSES, "Sequential", "Module"}
OPTIMS = {"Adam": "adam", "AdamW": "adamw", "SGD": "sgd"}
RANDOM = {"randn", "randint", "randperm", "shuffle"}


def odd(n, what="this part of PyTorch"):
    raise AleronError(Diag("E0001", f"Aleron does not know {what}", n.line, n.col))


def at(n) -> dict:
    return {"line": n.line, "col": n.col}


def nn_call(e) -> str | None:
    """`Linear` for the expression `nn.Linear(...)`."""
    if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name.startswith("nn."):
        return e.func.name[3:]
    return None


def method(e, name: str):
    """x, when the expression is `x.name(...)`."""
    return e.func.obj if isinstance(e, A.Call) and isinstance(e.func, A.Field) and e.func.name == name else None


def walk(x):
    todo = [x]
    while todo:
        n = todo.pop()
        if isinstance(n, (list, tuple)):
            todo.extend(reversed(n))
        elif isinstance(n, dict):
            todo.extend(n.values())
        elif isinstance(n, A.Node):
            yield n
            todo.extend(reversed(list(vars(n).values())))


def become(node, other) -> None:
    node.__class__, node.__dict__ = other.__class__, dict(vars(other))


class Reader:
    def __init__(self, items: list):
        self.items = items
        self.new: list = []             # the models that the layers in the program's expressions make
        self.models: dict = {}
        self.modules: set = set()       # the models that a class describes
        self.sources: set = set()       # variables that hold a `torch.Generator()`
        self.held: dict = {}            # variable -> the models whose parameters it holds
        self.seeds = 0

    @property
    def consts(self) -> set:
        return {it.name for it in self.items if isinstance(it, A.ConstDef)}

    # ---- layers
    def dim(self, e, outer: dict):
        """A size in a layer; outer: names -> what they stand for (a size, or None: a size the model is created with)."""
        if isinstance(e, A.Num):
            return A.DNum(e.value, **at(e))
        if isinstance(e, A.FloatLit):
            return e
        if isinstance(e, A.Name):
            if e.name in self.consts:
                return A.DSym(e.name, **at(e))
            v = outer.get(e.name)
            if v is not None:
                return v
            outer[e.name] = None
            return A.DSym(e.name, **at(e))
        if isinstance(e, A.Binary) and e.op in ("+", "-", "*", "/", "//"):
            return A.DBin(e.op[0], self.dim(e.left, outer), self.dim(e.right, outer), **at(e))
        if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name == "len" and len(e.args) == 1 and \
                isinstance(e.args[0], A.Name):
            name = f"n_{e.args[0].name}"
            outer[name] = e
            return A.DSym(name, **at(e))
        if isinstance(e, A.Field) and isinstance(e.obj, A.Name) and e.obj.name == "self" and "self." + e.name in outer:
            return outer["self." + e.name]
        odd(e, "a size like this one")

    def layer(self, e, name: str, outer: dict) -> A.ModelField:
        kind = nn_call(e)
        names = LAYERS[kind]
        given = dict(zip(names, e.args))
        for k, v in e.kwargs:
            if k not in names or k in given:
                odd(e, f"`{k}=` of nn.{kind}")
            given[k] = v
        if len(e.args) > len(names):
            odd(e, f"these arguments of nn.{kind}")
        if kind == "Dropout" and "p" not in given:
            given["p"] = A.FloatLit(0.5, "0.5", **at(e))
        d = {k: self.dim(v, outer) for k, v in given.items()}
        if kind == "MaxPool2d" and "stride" in d:
            if not (isinstance(d["stride"], A.DNum) and isinstance(d["kernel_size"], A.DNum) and
                    d["stride"].value == d["kernel_size"].value):
                odd(e, "a stride of nn.MaxPool2d")
            del d["stride"]
        kw = {}
        if kind == "Conv2d":
            for k, short in (("kernel_size", "k"), ("stride", "stride"), ("padding", "pad")):
                if k in d:
                    kw[short] = d.pop(k)
        need = {"Linear": 2, "Conv2d": 2, "Embedding": 2}.get(kind, 1)
        if len(d) != need:
            odd(e, f"these arguments of nn.{kind}")
        return A.ModelField(name, kind, [d[n] for n in names if n in d], kw, need == 2, True, **at(e))

    def row(self, e, outer: dict, out: list) -> list:
        """The layers and functions of `nn.Sequential(...)`, in order."""
        kind = nn_call(e)
        if kind == "Sequential":
            for x in e.args:
                self.row(x, outer, out)
            if e.kwargs:
                odd(e)
        elif kind in STEPS:
            if e.args or e.kwargs:
                odd(e, f"these arguments of nn.{kind}")
            out.append((STEPS[kind], e))
        elif kind in LAYERS:
            out.append((self.layer(e, f"l{len(out) + 1}", outer), e))
        else:
            odd(e, "this layer")
        return out

    def in_a_row(self, e, name: str, outer: dict) -> A.ModelDef:
        x, fields = A.Name("x", **at(e)), []
        for what, n in self.row(e, outer, []):
            if isinstance(what, str):
                x = A.Call(self.builtin(what, n), [x], [], **at(n))
            else:
                fields.append(what)
                x = A.Call(A.Field(A.Name("self", **at(n)), what.name, **at(n)), [x], [], **at(n))
        fwd = A.FnDef(f"{name}.forward", [A.Param("self", None, **at(e)), A.Param("x", None, **at(e))], None, None,
                      A.Block([A.ExprStmt(x, **at(e))], **at(e)), **at(e))
        m = A.ModelDef(name, fields, self.params(outer, e), [fwd], **at(e))
        self.add(m)
        return m

    def params(self, outer: dict, e) -> list:
        return [A.Param(k, A.TypeName("Int", [], **at(e)), **at(e)) for k, v in outer.items() if self.open(v)]

    @staticmethod
    def open(v) -> bool:
        """A size that the model is created with: None, or `len(xs)`."""
        return v is None or isinstance(v, A.Call)

    def add(self, m) -> None:
        self.new.append(m)
        self.models[m.name] = m

    def builtin(self, name: str, n) -> A.Name:
        out = A.Name(name, **at(n))
        out.builtin = True
        return out

    def seed(self, n):
        self.seeds += 1
        return A.Num(self.seeds, **at(n))

    def made(self, e) -> None:
        """The expression `nn.Sequential(...)` becomes the creation of the model it describes."""
        outer: dict = {}
        m = self.in_a_row(e, f"Layers{len(self.new) + 1}", outer)
        kw = [(k, A.Name(k, **at(e)) if v is None else v) for k, v in outer.items() if self.open(v)]
        become(e, A.Call(A.Name(m.name, **at(e)), [], kw + [("seed", self.seed(e))], **at(e)))

    # ---- classes
    def module(self, name: str, body: A.Block, n) -> list:
        """`class Net(nn.Module): ...`"""
        fns = [s for s in body.stmts if isinstance(s, A.FnDef)]
        for s in body.stmts:
            if not isinstance(s, A.FnDef) and not (isinstance(s, A.ExprStmt) and isinstance(s.expr, A.StrLit)):
                odd(s, "this in a module")
        init = next((f for f in fns if f.name == "__init__"), None)
        if init is None or not init.params:
            odd(n, "a module without `__init__`")
        fns.remove(init)
        me = init.params[0].name
        outer: dict = {}
        for p in init.params[1:]:
            outer[p.name] = None
            if p.default is not None:
                if not isinstance(p.default, (A.Num, A.FloatLit)):
                    odd(p, "this default")
                outer[p.name] = p.default if isinstance(p.default, A.FloatLit) else A.DNum(p.default.value, **at(p))
        own = [p.name for p in init.params[1:]]
        fields, acts = [], {}
        for s in init.body.stmts:
            if isinstance(s, A.ExprStmt) and method(s.expr, "__init__") is not None:
                continue
            if not (isinstance(s, A.AssignAt) and s.name == me and len(s.path) == 1 and s.path[0][0] == "field"):
                odd(s, "this in `__init__`")
            f, v = s.path[0][1], s.value
            kind = nn_call(v)
            if kind in STEPS and not v.args and not v.kwargs:
                acts[f] = STEPS[kind]
            elif kind in LAYERS:
                fields.append(self.layer(v, f, outer))
            elif kind == "Sequential":
                inner = {k: x for k, x in outer.items() if not self.open(x)}
                m = self.in_a_row(v, f"{name}_{f}", inner)
                if m.params:
                    odd(v, "a size like this one")
                fields.append(A.ModelField(f, m.name, [], {}, False, True, **at(v)))
            elif isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.name in self.modules and not v.args and not v.kwargs:
                fields.append(A.ModelField(f, v.func.name, [], {}, False, True, **at(v)))
            elif isinstance(v, (A.Num, A.Name, A.Binary)):
                outer["self." + f] = self.dim(v, outer)
            else:
                odd(v, "this in `__init__`")
        for f in fns:
            if not f.params:
                odd(f)
            me = f.params[0].name
            for x in walk(f.body):
                if isinstance(x, A.Call) and isinstance(x.func, A.Field) and isinstance(x.func.obj, A.Name) and \
                        x.func.obj.name == me:
                    if x.func.name in acts:
                        x.func = self.builtin(acts[x.func.name], x)
                    elif x.func.name == "forward":
                        odd(x)
                elif isinstance(x, A.Field) and isinstance(x.obj, A.Name) and x.obj.name == me and "self." + x.name in outer:
                    d = outer["self." + x.name]
                    if not isinstance(d, A.DNum):
                        odd(x, "a size like this one")
                    become(x, A.Num(d.value, **at(x)))
            f.name = f"{name}.{f.name}"
        m = A.ModelDef(name, fields, [], fns, **at(n))
        m.outer, m.own, m.defaults = outer, own, {p.name: p.default for p in init.params[1:]}
        m.params = self.params(outer, n)
        self.models[name] = m
        self.modules.add(name)
        return [m, *fns]

    # ---- the program
    def convert(self) -> None:
        self.models.update({it.name: it for it in self.items if isinstance(it, A.ModelDef)})
        names = {}                      # variable -> the function it holds: loss_fn = nn.CrossEntropyLoss()
        makers = {}                     # variable -> the call that made its model
        for n in walk(self.items):
            if isinstance(n, A.Assign) and nn_call(n.value) in LOSSES:
                if n.value.args or n.value.kwargs or n.name in names:
                    odd(n)
                names[n.name] = LOSSES[nn_call(n.value)]
        for it in self.items:
            for n in list(walk(it)):
                if isinstance(n, A.Assign):
                    g = method(n.value, "manual_seed") or n.value
                    if isinstance(g, A.Call) and isinstance(g.func, A.Name) and g.func.name == "Generator":
                        self.sources.add(n.name)
                if isinstance(n, A.Assign) and any(method(x, "parameters") is not None for x in walk(n.value)) and not (
                        isinstance(n.value, A.Call) and isinstance(n.value.func, A.Name) and n.value.func.name in OPTIMS.values()):
                    if n.name in self.held:                         # params = list(a.parameters()) + list(b.parameters())
                        odd(n)
                    self.held[n.name] = self.trained(n.value)
        for it in self.items:
            for n in list(walk(it)):
                if isinstance(n, A.Call):
                    self.call(n, names)
        for it in self.items:
            for n in list(walk(it)):
                if isinstance(n, A.Assign) and isinstance(n.value, A.Call) and isinstance(n.value.func, A.Name):
                    f = n.value.func.name
                    if f in self.models:
                        makers[n.name] = n.value
                    elif f == "copy" and n.value.args and isinstance(n.value.args[0], A.Name) and n.value.args[0].name in makers:
                        makers[n.name] = makers[n.value.args[0].name]
        for it in self.items:
            for n in list(walk(it)):
                if isinstance(n, A.Block):
                    n.stmts = self.block(n.stmts, names, makers)
                elif isinstance(n, A.Call):
                    self.random(n)
                elif isinstance(n, A.ForBatch):
                    self.batches(n)
        for it in [*self.items, *self.new]:
            for n in walk(it):
                if isinstance(n, A.Name) and n.name.startswith("nn."):
                    odd(n)
                if isinstance(n, A.Field) and n.name in ("parameters", "backward", "zero_grad", "state_dict", "load_state_dict",
                                                         "requires_grad", "requires_grad_", "grad", "named_parameters", "data"):
                    odd(n, f"`.{n.name}` here")
        for m in self.new:
            self.items += [m, *m.methods]

    def call(self, n: A.Call, names: dict) -> None:
        kind = nn_call(n)
        if kind in ("Sequential", *LAYERS):
            return self.made(n)
        if nn_call(n.func) in LOSSES:                               # nn.CrossEntropyLoss()(a, b)
            n.func = self.builtin(LOSSES[nn_call(n.func)], n)
            return
        f = n.func.name if isinstance(n.func, A.Name) else None
        if f == "concat" and len(n.args) == 1 and "dim" not in dict(n.kwargs):
            n.kwargs = [*n.kwargs, ("dim", A.Num(0, **at(n)))]
        if f in ("concat", "stack") and n.args and isinstance(n.args[0], A.TupleLit):
            n.args[0] = A.ListLit(n.args[0].items, **at(n.args[0]))
        if any(k == "generator" for k, _ in n.kwargs):              # where a random number comes from
            n.kwargs = [(k, v) for k, v in n.kwargs if not (k == "generator" and isinstance(v, A.Name) and v.name in self.sources)]
        if f == "shuffle" and len(n.args) > 1:
            n.args = [A.TupleLit(n.args, **at(n))]
        if (f == "std" or isinstance(n.func, A.Field) and n.func.name == "std") and not {"sample", "keepdim"} & {k for k, _ in n.kwargs}:
            kw = dict(n.kwargs)                                     # PyTorch divides by n - 1
            how = kw.pop("unbiased", A.BoolLit(True, **at(n)))
            n.kwargs = [*kw.items(), ("sample", how)]
        if f in names:
            n.func = self.builtin(names[f], n)
        elif f in ("adam", "adamw", "sgd") and n.args:
            n.args[0] = self.trained(n.args[0])
        elif f == "deepcopy" and len(n.args) == 1:
            x = method(n.args[0], "state_dict")
            n.func, n.args = self.builtin("copy", n), [x if x is not None else n.args[0]]
        elif f in self.models:
            self.create(n, self.models[f])

    def create(self, n: A.Call, m: A.ModelDef) -> None:
        kw = dict(n.kwargs)
        if hasattr(m, "own"):
            if len(n.args) > len(m.own) or not set(kw) <= {*m.own, "seed"}:
                odd(n, "these arguments")
            kw.update(zip(m.own, n.args))
            n.args = []
            for k in m.own:
                d = m.defaults[k]
                if d is not None and k in kw:
                    v = kw.pop(k)
                    if not (type(v) is type(d) and v.value == d.value):
                        odd(n, "another value than the default")
            for k, v in m.outer.items():
                if self.open(v) and k not in kw:
                    if k in m.own:
                        odd(n, "a size that is missing")
                    kw[k] = A.Name(k, **at(n)) if v is None else v
        kw.setdefault("seed", self.seed(n))
        n.kwargs = list(kw.items())

    def trained(self, e):
        """The models whose parameters are trained: `net.parameters()`, `list(a.parameters()) + list(b.parameters())`."""
        def models(e) -> list:
            x = method(e, "parameters")
            if x is not None:
                return [x]
            if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name in ("list", "_chain", "chain"):
                return [y for x in e.args for y in models(x)]
            if isinstance(e, A.Binary) and e.op == "+":
                return models(e.left) + models(e.right)
            if isinstance(e, A.ListLit):
                return [y for x in e.items for y in models(x)]
            if isinstance(e, A.Unary) and e.op == "*":
                return models(e.operand)
            if isinstance(e, A.Name) and e.name in self.held:
                return models(self.held[e.name])
            return [e]
        out = models(e)
        return out[0] if len(out) == 1 else A.ListLit(out, **at(e))

    def block(self, stmts: list, names: dict, makers: dict) -> list:
        out, losses = [], []
        for s in stmts:
            c = s.expr if isinstance(s, A.ExprStmt) else None
            if isinstance(s, A.Assign) and s.name in names and nn_call(s.value) in LOSSES:
                continue
            if isinstance(s, A.Assign) and s.name in self.held or isinstance(s, A.Assign) and s.name in self.sources:
                continue
            if c is not None and isinstance(method(c, "manual_seed"), A.Name) and method(c, "manual_seed").name in self.sources:
                continue
            if isinstance(s, A.For) and method(s.start, "parameters") is not None and all(
                    isinstance(x, A.AssignAt) and x.path == [("field", "requires_grad")] or
                    isinstance(x, A.ExprStmt) and method(x.expr, "requires_grad_") is not None for x in s.body.stmts):
                continue
            if c is not None:
                if method(c, "zero_grad") is not None or method(c, "eval") is not None or method(c, "train") is not None:
                    continue
                x = method(c, "backward")
                if x is not None:
                    if c.args or c.kwargs or losses:
                        odd(c)
                    losses.append(x)
                    continue
                x = method(c, "step")
                if x is not None and not c.args and losses:
                    s = A.ExprStmt(A.Call(self.builtin("step", c), [x, losses.pop()], [], **at(c)), **at(c))
                x = method(c, "load_state_dict")
                f = c.func.name if isinstance(c, A.Call) and isinstance(c.func, A.Name) else None
                if x is not None and isinstance(x, A.Name) and len(c.args) == 1 and isinstance(c.args[0], A.Name):
                    s = A.Assign(x.name, A.Call(self.builtin("copy", c), [c.args[0]], [], **at(c)), **at(c))
                    s.rebind = "="
                elif f == "load_model" and c.args and isinstance(c.args[0], A.Name) and c.args[0].name not in self.models:
                    x = c.args[0].name
                    if x not in makers:
                        odd(c)
                    make = makers[x]
                    s = A.Assign(x, A.Call(c.func, [A.Name(make.func.name, **at(c)), *c.args[1:]], [
                        kv for kv in make.kwargs if kv[0] != "seed"], **at(c)), **at(c))
                    s.rebind = "="
            out.append(s)
        if losses:
            odd(losses[0], "`.backward()` without a step after it")
        return out

    def random(self, n: A.Call) -> None:
        if isinstance(n.func, A.Name) and n.func.name in RANDOM and "seed" not in dict(n.kwargs):
            n.kwargs = [*n.kwargs, ("seed", self.any_seed(n))]

    def any_seed(self, n):
        """Another seed every time."""
        out = A.Num(0, **at(n))
        out.auto = True
        return out

    def batches(self, s: A.ForBatch) -> None:
        if "seed" not in dict(s.call.kwargs):
            s.call.kwargs = [*s.call.kwargs, ("seed", self.any_seed(s))]
