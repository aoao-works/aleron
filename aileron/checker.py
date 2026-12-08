"""Static checker: types, shapes, dtypes, effects, exhaustiveness.

Every error is a Diag with a stable code. After an error the offending
expression gets UNKNOWN, which is compatible with everything, so one mistake
does not cascade into many.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from . import ast as A
from .ast import expr_key, src_of
from .builtins import BUILTINS, EFFECTS, LAYERS, layer_params
from .diagnostics import Diag, show_line, split_line
from .dims import ONE, Dim, product, shape_str
from .types import (BOOL, DTYPES, FLOAT, FLOAT_DTYPES, INT, NEVER, PRIMS, STR, UNIT, UNKNOWN, ApiT, DTypeT,
                    LayerT, ListT, ModelT, OptimT, Prim, ResultT, ShapeT, TensorT, TupleT, Ty, wild, compatible, merge, subst_ty,
                    ty_syms)


@dataclass
class Var:
    ty: Ty
    mutable: bool
    dim: Dim | None = None  # an immutable Int is usable as a dimension (its value never changes)
    annot: Ty | None = None  # a `var`'s declared type: its `?` dims may change on assignment (a growing history)


@dataclass
class FnSig:
    name: str
    params: list            # [(name, Ty)]
    ret: Ty
    effects: set            # labels: io, fs, train, net:<host>
    dim_syms: set
    derivable: dict         # dim symbol -> (param name, axis)
    node: A.FnDef
    uses_try: bool = False
    infer: bool = False     # no `-> T`: the return type is the body's type (checked on first use)
    state: str = ""         # "" / "busy" / "done"
    untyped: frozenset = frozenset()   # parameters written without a type: the body is checked per call
    infer_effects: bool = False        # no `uses {...}`: the effects are what the body uses
    instances: dict = field(default_factory=dict)  # argument types of the untyped params -> return type


@dataclass
class ApiInfo:
    name: str
    base: str
    host: str
    methods: dict           # name -> (params [(name, Ty)], ret Ty, path, node)
    node: A.ApiDef


def fmt_effect(label: str) -> str:
    return f'net("{label[4:]}")' if label.startswith("net:") else label


def fmt_effects(labels) -> str:
    return "{" + ", ".join(fmt_effect(l) for l in sorted(labels)) + "}"


def suggest(name: str, options) -> str | None:
    m = difflib.get_close_matches(name, list(options), n=1, cutoff=0.6)
    return m[0] if m else None


def host_of(url: str) -> str | None:
    from urllib.parse import urlparse
    try:
        return urlparse(url).hostname
    except ValueError:
        return None


def asdim(a) -> Dim:
    """A layer size: an int, or a Dim over a model's parameters (substituted per model value)."""
    return a if isinstance(a, Dim) else Dim.const(a)


ANY_DIM = "?any"     # a `?` (any size, checked at run time) inside an inferred return type


def same_dim(a: Dim, b: Dim) -> bool:
    """Equal, or one side known only at run time (`?`, or a size computed from one: `? - 1`)."""
    return a == b or any(wild(s) for s in a.symbols() | b.symbols())


def extern_ok(t: Ty) -> bool:
    """A type that can cross the boundary to Python: scalars, tensors (as numpy arrays) and tuples of these."""
    if t is UNKNOWN or t in (INT, FLOAT, BOOL, STR) or isinstance(t, TensorT):
        return True
    return isinstance(t, TupleT) and all(extern_ok(i) for i in t.items)


def unwrap_fix(t: Ty, e) -> str | None:
    if isinstance(t, ResultT):
        if isinstance(e, A.Name):
            return f"`{e.name}` holds a Result: unwrap it where it is created (`let {e.name} = ...?`) or match ok/err"
        return f"unwrap the Result first: `{src_of(e)}?` inside a fn returning Result, or `match {src_of(e)} {{ ok(v) => ... err(e) => ... }}`"
    return None


def conv_fix(expected: Ty, got: Ty, e) -> str | None:
    if expected == FLOAT and got == INT:
        return f"{e.value}.0" if isinstance(e, A.Num) else f"float({src_of(e)})"
    if expected == INT and got == FLOAT:
        return f"int({src_of(e)})"
    return None


def per_row(dims) -> int:
    """Product of the dims known statically (a symbolic dim counts as 1): work per example."""
    n = 1
    for d in dims:
        if d.is_const():
            n *= max(d.value(), 1)
    return n


class Checker:
    def __init__(self, prog: A.Program):
        self.prog = prog
        self.diags: list[Diag] = []
        self.model_defs: dict[str, A.ModelDef] = {}
        self.model_fields: dict[str, dict] = {}
        self.fn_defs: dict[str, A.FnDef] = {}
        self.fns: dict[str, FnSig] = {}
        self.apis: dict[str, ApiInfo] = {}
        self.select_dims: dict = {}     # (fn, mask source, row dim) -> the row dim of select(x, mask)
        # per-function state
        self.cur: FnSig | None = None
        self.scopes: list[dict] = []
        self.consts: dict = {}          # name -> (Ty, value, ConstDef)
        self.work: dict = {}            # id(call) -> (kind, multiply-adds per row): for choosing a backend
        self.used: dict = {}
        self.fresh_n = 0
        self.loop_depth = 0
        self.bindings: list = []        # (fn, line, name, type) of every local: `aileron check --types`
        self.inst: tuple | None = None  # (fn, call line) while checking a fn with untyped params for one call
        self.try_err = None             # error type propagated by `?` in a fn without a return type
        self.pyfiles: dict = {}         # extern Python file -> parsed module (None if unreadable)
        self.model_args: dict = {}      # model -> its Int parameters (`model Bag(vocab: Int)`)
        self.cur_model_params: set = set()   # while resolving a model: names usable as sizes

    # ---------------------------------------------------------------- utils
    def fresh(self) -> Dim:
        """A dimension known only at run time (e.g. the row count of a CSV file)."""
        self.fresh_n += 1
        return Dim.sym(f"?{self.fresh_n}")

    def instantiate(self, t: Ty, named: dict | None = None) -> Ty:
        """Replace each `?` dim of a declared type by its own fresh unknown dim, and every `?R` by one
        fresh dim shared across the whole type."""
        named = {} if named is None else named
        if isinstance(t, TensorT):
            def one(d):
                s = d.as_symbol()
                if s == "?":
                    return self.fresh()
                if s == ANY_DIM:       # an inferred return keeps read_csv's run-time `?` (matched when it runs)
                    return Dim.sym("?")
                if wild(s):
                    return named.setdefault(s, self.fresh())
                return d
            return TensorT(t.dtype, tuple(one(d) for d in t.dims))
        if isinstance(t, ResultT):
            return ResultT(self.instantiate(t.ok, named), self.instantiate(t.err, named))
        if isinstance(t, TupleT):
            return TupleT(tuple(self.instantiate(i, named) for i in t.items))
        return t

    def fill_wild(self, annot: Ty, got: Ty) -> Ty:
        """`annot` is compatible with `got`: keep the actual dims where `annot` says `?`."""
        if isinstance(annot, TensorT) and isinstance(got, TensorT) and len(annot.dims) == len(got.dims):
            return TensorT(annot.dtype, tuple(g if wild(a.as_symbol()) else a for a, g in zip(annot.dims, got.dims)))
        if isinstance(annot, ResultT) and isinstance(got, ResultT):
            return ResultT(self.fill_wild(annot.ok, got.ok), self.fill_wild(annot.err, got.err))
        if isinstance(annot, TupleT) and isinstance(got, TupleT) and len(annot.items) == len(got.items):
            return TupleT(tuple(self.fill_wild(a, g) for a, g in zip(annot.items, got.items)))
        return self.instantiate(annot)

    def error(self, code, msg, node, expected=None, got=None, fix=None):
        if self.inst is not None:     # inside a per-call check: report each spot once, saying which call
            if any(d.code == code and d.line == node.line and d.col == node.col for d in self.diags):
                return
            name, line = self.inst
            msg = f"{msg} (in `{name}` called at line {line % 1_000_000})"
        if any(d.code == code and d.line == node.line and d.col == node.col and d.msg == msg for d in self.diags):
            return
        self.diags.append(Diag(code, msg, node.line, node.col, expected, got, fix))

    def global_kind(self, name: str) -> str | None:
        if name in self.consts:
            return "constant"
        if name in self.fn_defs:
            return "function"
        if name in self.model_defs:
            return "model"
        if name in self.apis:
            return "api"
        if name in BUILTINS:
            return "builtin"
        if name in DTYPES:
            return "dtype"
        return None

    # ---------------------------------------------------------------- entry
    def check(self) -> list[Diag]:
        for item in self.prog.items:
            if isinstance(item, A.ConstDef):
                self.define_const(item)
        for item in self.prog.items:
            if isinstance(item, A.ModelDef):
                if item.name in self.model_defs or item.name in LAYERS or item.name in PRIMS or item.name in self.consts:
                    self.error("E0102", f"model `{item.name}` is already defined", item)
                else:
                    self.model_defs[item.name] = item
        for item in self.prog.items:
            if isinstance(item, A.FnDef):
                kind = self.global_kind(item.name)
                if kind:
                    self.error("E0102", f"`{item.name}` is already a {kind}; pick another function name", item)
                else:
                    self.fn_defs[item.name] = item
        for item in self.prog.items:
            if isinstance(item, A.ApiDef):
                self.resolve_api(item)
        for name, md in self.model_defs.items():
            self.model_args[name] = self.model_param_names(md)
        for name, md in self.model_defs.items():
            self.model_fields[name] = self.resolve_model(md)
        self.check_model_cycles()
        for name, fn in self.fn_defs.items():
            self.fns[name] = self.resolve_sig(fn)
            if getattr(fn, "extern", None) is not None:
                self.extern_sig(fn, self.fns[name])
        if "main" in self.fns and self.fns["main"].params:
            self.error("E0202", "fn `main` must take no parameters", self.fn_defs["main"])
        for name in self.fn_defs:
            if self.fns[name].state != "done" and not self.fns[name].untyped:
                self.check_fn(self.fns[name])
        for name in self.fn_defs:      # a fn with untyped parameters that is never called: check what we can
            if self.fns[name].untyped and not self.fns[name].instances:
                self.check_fn(self.fns[name], {})
        self.diags.sort(key=lambda d: (d.line, d.col))
        return self.diags

    def check_unused(self) -> list:
        """Run after the data-flow checks, and only on a program without errors (then it is noise)."""
        n = len(self.diags)
        for fn in self.fn_defs.values():
            if fn.body is not None:
                self.unused_bindings(fn)
        return self.diags[n:]

    def unused_bindings(self, fn: A.FnDef) -> None:
        """W0108 (as rustc's unused_variables): a `let` whose value is never read. In ML code this is often the
        bug itself: test labels read but the score computed against the training labels, normalized data
        computed but the raw data trained on. Loop variables and `_names` are exempt."""
        nodes = []
        def walk(n):
            if isinstance(n, (list, tuple)):          # tuples: keyword arguments (name, expr)
                for x in n:
                    walk(x)
            elif isinstance(n, A.Node):
                nodes.append(n)
                for v in vars(n).values():
                    if isinstance(v, (list, tuple, A.Node)):
                        walk(v)
        walk(fn.body)
        reads = {n.name for n in nodes if isinstance(n, A.Name)}
        def is_step(v):
            return isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.name == "step"
        # the loss `step` returns is optional to use: `let loss = step(...)` is not a bug
        reads |= {n.name for n in nodes if isinstance(n, (A.Let, A.Assign)) and is_step(n.value)}
        for n in nodes:
            names = [n.name] if isinstance(n, A.Let) else n.names if isinstance(n, A.LetTuple) else []
            for name in names:
                if name not in reads and not name.startswith("_"):
                    self.error("W0108", f"`{name}` is never used", n,
                               fix=f"a value computed and never used is often a bug: use it where it was meant to go "
                                   f"(e.g. the test labels in the test score), or rename it `_{name}`")

    # ---------------------------------------------------------------- declarations
    def define_const(self, c: A.ConstDef) -> None:
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", c.name):
            good = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", c.name).upper()
            self.error("E0102", f"constant `{c.name}` must be UPPER_CASE", c,
                       fix=f"const {good} = ...")
            return
        kind = self.global_kind(c.name)
        if kind:
            self.error("E0102", f"`{c.name}` is already a {kind}", c)
            return
        v = self.const_value(c.value)
        if v is not None:
            self.consts[c.name] = (v[0], v[1], c)

    def const_value(self, e):
        """(Ty, value) of a constant expression, or None after reporting an error."""
        if isinstance(e, A.Num):
            return INT, e.value
        if isinstance(e, A.FloatLit):
            return FLOAT, e.value
        if isinstance(e, A.StrLit):
            return STR, e.value
        if isinstance(e, A.BoolLit):
            return BOOL, e.value
        if isinstance(e, A.Name):
            if e.name in self.consts:
                return self.consts[e.name][:2]
            s = suggest(e.name, list(self.consts))
            self.error("E0101", f"`{e.name}` is not a constant defined before this one", e,
                       fix=f"did you mean `{s}`?" if s else "a constant may use literals and constants defined above it")
            return None
        if isinstance(e, A.Unary) and e.op == "-":
            v = self.const_value(e.operand)
            if v is None:
                return None
            if v[0] not in (INT, FLOAT):
                self.error("E0201", f"cannot negate a {v[0]}", e)
                return None
            return v[0], -v[1]
        if isinstance(e, A.Binary) and e.op in ("+", "-", "*", "/", "%"):
            l, r = self.const_value(e.left), self.const_value(e.right)
            if l is None or r is None:
                return None
            if l[0] != r[0] or l[0] not in (INT, FLOAT, STR) or (l[0] == STR and e.op != "+"):
                self.error("E0201", f"`{e.op}` on {l[0]} and {r[0]} in a constant", e,
                           fix="no implicit conversions: write 2.0 for a Float" if {l[0], r[0]} == {INT, FLOAT} else None)
                return None
            if e.op in ("/", "%") and r[1] == 0:
                self.error("E0201", "division by zero in a constant", e)
                return None
            if l[0] == INT and e.op in ("/", "%"):
                return INT, (l[1] // r[1] if e.op == "/" else l[1] % r[1])
            return l[0], {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
                          "/": lambda a, b: a / b, "%": lambda a, b: a % b}[e.op](l[1], r[1])
        self.error("E0201", "a constant must be a literal, or + - * / of literals and constants defined above", e,
                   fix="const SIDE = 12   const N_PIX = SIDE * SIDE   const LR = 0.005")
        return None

    def const_dim(self, d, what: str, params_ok: bool = False):
        """An int; with params_ok, also a Dim over the model's Int parameters (`Embedding(vocab -> 32)`)."""
        v = self.eval_dim(d)
        if v is None:
            return None
        if not v.is_const():
            if params_ok and v.symbols() <= self.cur_model_params:
                return v
            fix = None
            if self.cur_model_params or not v.symbols() & set(self.consts):
                fix = (f"a size known only when the program runs: make it a model parameter, "
                       f"model M({', '.join(sorted(v.symbols()))}: Int) {{ ... }}, created with M({sorted(v.symbols())[0]}=n, seed=0)"
                       if params_ok else "use a literal or a constant")
            self.error("E0304", f"{what} must be an integer constant, got `{v}`", d, fix=fix)
            return None
        return v.value()

    def eval_dim(self, d) -> Dim | None:
        if isinstance(d, A.FloatLit):
            self.error("E0201", f"a dimension must be an integer, got {d.text}", d)
            return None
        if isinstance(d, A.DNum):
            return Dim.const(d.value)
        if isinstance(d, A.DSym):
            if d.name in self.cur_model_params:
                return Dim.sym(d.name)
            if d.name in self.consts:
                ty, v, _ = self.consts[d.name]
                if ty != INT:
                    self.error("E0201", f"constant `{d.name}` is a {ty}, not a dimension", d)
                    return None
                return Dim.const(v)
            if len(d.name) > 1 and not wild(d.name):
                s = suggest(d.name, [k for k, c in self.consts.items() if c[0] == INT])
                if s:
                    self.error("W0107", f"`{d.name}` is not a constant, so it is a new size variable; did you mean the constant `{s}`?", d,
                              fix=f"write `{s}`")
            return Dim.sym(d.name)
        l, r = self.eval_dim(d.left), self.eval_dim(d.right)
        if l is None or r is None:
            return None
        if d.op == "/":
            if not (l.is_const() and r.is_const()):
                self.error("E0304", f"`/` in a dimension needs integer sizes or constants, got `{l} / {r}`", d)
                return None
            if r.value() == 0 or l.value() % r.value():
                self.error("E0305", f"dimension `{l.value()} / {r.value()}` does not divide exactly", d)
                return None
            return Dim.const(l.value() // r.value())
        return {"+": l + r, "-": l - r, "*": l * r}[d.op]

    def resolve_model(self, md: A.ModelDef) -> dict:
        fields: dict = {}
        self.cur_model_params = set(self.model_args.get(md.name, []))
        try:
            return self._resolve_model(md, fields)
        finally:
            self.cur_model_params = set()

    def model_param_names(self, md: A.ModelDef) -> list:
        names = []
        for p in md.params or []:
            t = self.resolve_type(p.type) if p.type is not None else UNKNOWN
            if t != INT:
                self.error("E0201", f"model parameter `{p.name}` must be Int (a size)", p, got=str(t),
                           fix=f"model {md.name}({p.name}: Int) {{ ... }}")
            if p.name in names or p.name == "seed":
                self.error("E0102", f"model parameter `{p.name}` is " + ("reserved" if p.name == "seed" else "defined twice"), p)
                continue
            names.append(p.name)
        return names

    def _resolve_model(self, md: A.ModelDef, fields: dict) -> dict:
        for f in md.fields:
            if f.name in fields:
                self.error("E0102", f"field `{f.name}` is defined twice in model `{md.name}`", f)
                continue
            if f.kind in LAYERS:
                nsizes, arrow, opts, doc = LAYERS[f.kind]
                if len(f.args) != nsizes or arrow != f.arrow:
                    self.error("E0202", f"bad arguments for {f.kind}", f, expected=doc, fix=doc)
                    fields[f.name] = UNKNOWN
                    continue
                if f.kind == "Dropout":
                    p = f.args[0]
                    if not isinstance(p, A.FloatLit) or not 0.0 <= p.value < 1.0:
                        self.error("E0201", "Dropout takes a probability 0 <= p < 1", f, fix="Dropout(0.1)")
                        fields[f.name] = UNKNOWN
                    else:
                        fields[f.name] = LayerT("Dropout", (p.value,), ())
                    continue
                sizes = [self.const_dim(a, f"{f.kind} size", params_ok=f.kind != "MaxPool2d") for a in f.args]
                kw = {}
                for k, v in f.kwargs.items():
                    if k not in opts:
                        s = suggest(k, opts)
                        self.error("E0202", f"{f.kind} has no option `{k}`", f,
                                   fix=f"use `{s}=`" if s else doc)
                        continue
                    kw[k] = self.const_dim(v, f"{f.kind} option `{k}`")
                for k, default in opts.items():
                    if k not in kw:
                        if default is None:
                            self.error("E0202", f"{f.kind} needs option `{k}=`", f, fix=doc)
                            kw[k] = None
                        else:
                            kw[k] = default
                if None in sizes or None in kw.values():
                    fields[f.name] = UNKNOWN
                    continue
                fields[f.name] = LayerT(f.kind, tuple(sizes), tuple(sorted(kw.items())))
            elif f.kind in self.model_defs:
                if f.has_parens:
                    self.error("E0202", f"a model field is written without arguments: `{f.name}: {f.kind}`", f)
                if self.model_args.get(f.kind):
                    self.error("E0202", f"model `{f.kind}` has parameters, so it cannot be a field yet: "
                               f"write its layers in `{md.name}`", f)
                    fields[f.name] = UNKNOWN
                    continue
                fields[f.name] = ModelT(f.kind)
            else:
                s = suggest(f.kind, list(LAYERS) + list(self.model_defs))
                self.error("E0101", f"unknown layer or model `{f.kind}`", f,
                           fix=f"did you mean `{s}`?" if s else "layers: " + ", ".join(LAYERS))
                fields[f.name] = UNKNOWN
        return fields

    def check_model_cycles(self) -> None:
        def visit(name, stack):
            if name in stack:
                return True
            return any(isinstance(t, ModelT) and visit(t.name, stack + (name,))
                       for t in self.model_fields.get(name, {}).values())

        for name, md in self.model_defs.items():
            if visit(name, ()):
                self.error("E0102", f"model `{name}` contains itself", md)
                self.model_fields[name] = {k: (UNKNOWN if isinstance(t, ModelT) else t)
                                           for k, t in self.model_fields[name].items()}

    def model_params(self, name: str) -> int | None:
        """The number of weights; None when it depends on the model's parameters."""
        total = 0
        for t in self.model_fields.get(name, {}).values():
            if isinstance(t, LayerT):
                if not all(isinstance(a, (int, float)) for a in t.args):
                    return None
                total += layer_params(t.kind, t.args, dict(t.kw))
            elif isinstance(t, ModelT):
                total += self.model_params(t.name)
        return total

    def resolve_type(self, t) -> Ty:
        if t is None:
            return UNIT
        if isinstance(t, A.TupleType):
            items = tuple(self.resolve_type(i) for i in t.items)
            return UNKNOWN if UNKNOWN in items else TupleT(items)
        if isinstance(t, A.TensorType):
            if t.dtype not in DTYPES:
                s = suggest(t.dtype, DTYPES)
                self.error("E0101", f"unknown dtype `{t.dtype}`", t,
                           fix=f"did you mean `{s}`?" if s else "dtypes: " + ", ".join(DTYPES))
                return UNKNOWN
            dims = [self.eval_dim(d) for d in t.dims]
            if any(d is None for d in dims):
                return UNKNOWN
            return TensorT(t.dtype, tuple(dims))
        name, args = t.name, t.args
        if name in PRIMS:
            if args:
                self.error("E0201", f"`{name}` takes no type arguments", t)
            return PRIMS[name]
        if name == "Result":
            if len(args) != 2:
                self.error("E0201", "Result takes two type arguments", t, fix="Result[T, E]")
                return UNKNOWN
            return ResultT(self.resolve_type(args[0]), self.resolve_type(args[1]))
        if name == "List":
            if len(args) != 1:
                self.error("E0201", "List takes one type argument", t, fix="List[Float]")
                return UNKNOWN
            return ListT(self.resolve_type(args[0]))
        if name == "Optim":
            if len(args) != 1 or not isinstance(args[0], A.TypeName) or args[0].name not in self.model_defs:
                self.error("E0201", "Optim takes one model type", t, fix="Optim[MyModel]")
                return UNKNOWN
            return OptimT(args[0].name)
        if name in self.model_defs:
            return ModelT(name)
        s = suggest(name, list(PRIMS) + ["Tensor", "Result", "Optim"] + list(self.model_defs))
        self.error("E0101", f"unknown type `{name}`", t, fix=f"did you mean `{s}`?" if s else None)
        return UNKNOWN

    def resolve_effects(self, decls) -> set:
        labels = set()
        for e in decls:
            if e.name not in EFFECTS:
                s = suggest(e.name, EFFECTS)
                self.error("E0101", f"unknown effect `{e.name}`", e,
                           fix=f"did you mean `{s}`?" if s else 'effects: io, fs, train, net("host")')
                continue
            if e.name == "net":
                if not e.arg:
                    self.error("E0402", "net needs a host", e, fix='net("api.example.com")')
                    continue
                label = "net:" + e.arg
            else:
                if e.arg is not None:
                    self.error("E0202", f"effect `{e.name}` takes no argument", e, fix=e.name)
                label = e.name
            if label in labels:
                self.error("E0102", f"effect `{fmt_effect(label)}` is declared twice", e)
            labels.add(label)
        return labels

    def resolve_sig(self, fn: A.FnDef) -> FnSig:
        params, names, dim_syms, derivable, untyped = [], set(), set(), {}, set()
        for p in fn.params:
            if p.name in names:
                self.error("E0102", f"parameter `{p.name}` is defined twice", p)
            kind = self.global_kind(p.name)
            if kind:
                self.error("E0102", f"parameter `{p.name}` reuses the name of a {kind}", p)
            names.add(p.name)
            if p.type is None:
                untyped.add(p.name)
                params.append((p.name, UNKNOWN))
                continue
            t = self.resolve_type(p.type)
            params.append((p.name, t))
            named = sorted(x for x in ty_syms(t) if wild(x) and x != "?")
            if named:
                self.error("E0304", f"`{named[0]}` in parameter `{p.name}`: named run-time sizes belong in return types",
                           p, fix=f"write a dim symbol: {named[0][1:]}")
            dim_syms |= {x for x in ty_syms(t) if not wild(x)}
            if isinstance(t, TensorT):
                for axis, d in enumerate(t.dims):
                    s = d.as_symbol()
                    if s and not wild(s) and s not in derivable:
                        derivable[s] = (p.name, axis)
        for s in sorted(dim_syms & names):
            self.error("E0102", f"`{s}` is used both as a parameter and as a dim symbol", fn)
        effects = self.resolve_effects(fn.effects or [])
        if fn.ret is None:
            return FnSig(fn.name, params, UNKNOWN, effects, dim_syms, derivable, fn,
                         infer=True, untyped=frozenset(untyped), infer_effects=fn.effects is None)
        ret = self.resolve_type(fn.ret)
        int_params = {n for n, t in params if t == INT}     # an Int parameter is a dim: Tensor[f32, k, 8]
        for s in sorted(x for x in ty_syms(ret) - dim_syms - int_params if not wild(x)):
            self.error("E0304", f"dim `{s}` in the return type of `{fn.name}` does not appear in any parameter",
                       fn.ret, fix="use a concrete size, a dim from a parameter, `?` for a size known only at run time, or `?R` for one shared by several tensors")
        return FnSig(fn.name, params, ret, effects, dim_syms, derivable, fn,
                     untyped=frozenset(untyped), infer_effects=fn.effects is None)

    # ---- extern "lib.py" { fn ... }: Python functions with Aileron signatures
    def extern_sig(self, fn: A.FnDef, sig: FnSig) -> None:
        """An extern fn has no body: its written signature is the whole contract. The run time checks every
        returned value against it, so the static checks of the caller stay sound."""
        sig.state, sig.infer, sig.infer_effects = "done", False, False
        if fn.ret is None:
            sig.ret = UNIT
        if fn.effects is None:
            self.error("E0404", f"extern fn `{fn.name}` must declare its effects: Aileron cannot see inside Python", fn,
                       fix=f"add `uses {{}}` if it only computes, `uses {{fs}}` if it reads or writes files "
                       f"(also io, net(\"host\"))")
        for (n, t), p in zip(sig.params, fn.params):
            if not extern_ok(t):
                self.error("E0201", f"extern parameter `{n}` must be Int, Float, Bool, Str, a Tensor or a tuple of these",
                           p, got=str(t))
        ret = sig.ret.ok if isinstance(sig.ret, ResultT) else sig.ret
        if isinstance(sig.ret, ResultT) and sig.ret.err not in (STR, UNKNOWN):
            self.error("E0201", f"extern fn `{fn.name}`: the error type must be Str (a Python exception's message)",
                       fn.ret, got=str(sig.ret.err), fix=f"Result[{sig.ret.ok}, Str]")
        if ret != UNIT and not extern_ok(ret):
            self.error("E0201", f"extern fn `{fn.name}` must return Int, Float, Bool, Str, Unit, a Tensor, a tuple of "
                       "these, or a Result of one", fn.ret, got=str(sig.ret))
        self.check_pyfile(fn, len(sig.params))

    def check_pyfile(self, fn: A.FnDef, nargs: int) -> None:
        """Read the Python file without running it: the function must exist and accept `nargs` arguments."""
        import ast as pyast
        path = getattr(fn, "pyfile", fn.extern)
        if path not in self.pyfiles:
            try:
                with open(path, encoding="utf-8") as f:
                    self.pyfiles[path] = pyast.parse(f.read(), path)
            except OSError as ex:
                self.pyfiles[path] = None
                self.error("E0103", f"cannot read extern file \"{fn.extern}\" ({ex.strerror or ex})", fn,
                           fix=f"a path relative to this .ail file; looked for {path}")
            except SyntaxError as ex:
                self.pyfiles[path] = None
                self.error("E0103", f"extern file \"{fn.extern}\" is not valid Python: line {ex.lineno}: {ex.msg}", fn)
        tree = self.pyfiles[path]
        if tree is None:
            return
        defs, other = {}, set()
        for n in tree.body:
            if isinstance(n, (pyast.FunctionDef, pyast.AsyncFunctionDef)):
                defs[n.name] = n
            elif isinstance(n, (pyast.Import, pyast.ImportFrom)):
                other |= {a.asname or a.name.split(".")[0] for a in n.names}
            elif isinstance(n, (pyast.Assign, pyast.AnnAssign)):
                for t in (n.targets if isinstance(n, pyast.Assign) else [n.target]):
                    other |= {x.id for x in pyast.walk(t) if isinstance(x, pyast.Name)}
        if fn.name not in defs:
            if fn.name not in other:
                s = suggest(fn.name, defs)
                self.error("E0101", f"\"{fn.extern}\" has no top-level function `{fn.name}`", fn,
                           fix=f"did you mean `{s}`?" if s else f"define `def {fn.name}(...)` in {fn.extern}")
            return
        a = defs[fn.name].args
        pos_ = a.posonlyargs + a.args
        need = len(pos_) - len(a.defaults)
        kwonly = [k.arg for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
        if nargs < need or (nargs > len(pos_) and a.vararg is None) or kwonly:
            takes = f"{need}" if need == len(pos_) else f"{need} to {len(pos_)}"
            why = f"has required keyword-only argument(s) {', '.join(kwonly)}" if kwonly else f"takes {takes} argument(s)"
            self.error("E0202", f"`{fn.name}` in {fn.extern} (line {defs[fn.name].lineno}) {why}, but the extern "
                       f"declares {nargs}", fn, fix="make the parameter lists match; Aileron passes arguments by position")

    def resolve_api(self, api: A.ApiDef) -> None:
        kind = self.global_kind(api.name)
        if kind:
            self.error("E0102", f"`{api.name}` is already a {kind}", api)
            return
        host = host_of(api.base)
        if not host or not api.base.startswith(("http://", "https://")):
            self.error("E0201", f"api base must be an http(s) URL, got \"{api.base}\"", api)
            return
        methods = {}
        for m in api.methods:
            if m.name in methods:
                self.error("E0102", f"api method `{m.name}` is defined twice", m)
                continue
            ps = []
            for p in m.params:
                t = self.resolve_type(p.type)
                if t not in (INT, FLOAT, BOOL, STR) and t is not UNKNOWN:
                    self.error("E0201", f"api parameter `{p.name}` must be Int, Float, Bool or Str", p, got=str(t))
                ps.append((p.name, t))
            ret = self.resolve_type(m.ret)
            if not compatible(ResultT(STR, STR), ret):
                self.error("E0201", "api methods return Result[Str, Str]", m.ret,
                           expected="Result[Str, Str]", got=str(ret))
            methods[m.name] = (ps, ResultT(STR, STR), m.path, m)
        self.apis[api.name] = ApiInfo(api.name, api.base, host, methods, api)

    # ---------------------------------------------------------------- functions
    def check_fn(self, sig: FnSig, args: dict | None = None) -> Ty:
        """Check the body; `args` gives the types of the untyped parameters for one call (UNKNOWN without).
        Returns the return type."""
        fn = sig.node
        sig.state = "busy"
        self.cur = sig
        self.used = {}
        self.loop_depth = 0
        ptys = [(n, (args or {}).get(n, UNKNOWN) if n in sig.untyped else self.instantiate(t)) for n, t in sig.params]
        self.scopes = [{n: Var(t, False, Dim.sym(n) if t == INT else None) for n, t in ptys}]
        ret = sig.ret
        self.try_err = None
        if sig.infer:
            keep = {x for _, t in ptys for x in ty_syms(t)} | {n for n, t in ptys if t == INT}     # Int args: dims
            body_t = self.check_block(fn.body, None)
            if self.try_err is not None:
                body_t = self.try_result(fn, body_t)
            ret = self.generalize(sig, body_t, keep)
            if not sig.untyped:
                sig.ret = ret
        else:
            body_t = self.check_block(fn.body, sig.ret)
        if not sig.infer and sig.ret != UNIT and not compatible(sig.ret, body_t):
            last = fn.body.stmts[-1] if fn.body.stmts else fn.body
            self.error("E0201", f"fn `{fn.name}` must return {sig.ret}, but its body ends with {body_t}",
                       last, expected=str(sig.ret), got=str(body_t), fix=conv_fix(sig.ret, body_t, getattr(last, "expr", last)))
        if fn.name == "main" and sig.infer and not (ret in (UNIT, UNKNOWN) or compatible(ResultT(UNIT, STR), ret)):
            last = fn.body.stmts[-1] if fn.body.stmts else fn.body
            self.error("E0201", f"fn `main` must end with Unit or a Result[Unit, Str], but its body ends with {ret}", last,
                       expected="Unit or Result[Unit, Str]", got=str(ret), fix="end main with ok(()) or a statement")
        self.check_effects(sig)
        self.cur = None
        sig.state = "done"
        return ret

    def try_result(self, fn: A.FnDef, body_t: Ty) -> Ty:
        """A fn without a return type that uses `?` returns Result[<ok of its body>, <error of the `?`s>]."""
        if body_t is UNKNOWN or body_t is NEVER:
            return ResultT(UNKNOWN, self.try_err) if body_t is UNKNOWN else body_t
        last = fn.body.stmts[-1] if fn.body.stmts else fn.body
        if fn.name == "main" and body_t == UNIT:      # main may simply end; running off the end is ok(())
            return ResultT(UNIT, self.try_err)
        if not isinstance(body_t, ResultT):
            self.error("E0201", f"fn `{fn.name}` uses `?`, so its body must end with ok(...), not {body_t}", last,
                       got=str(body_t), fix="end the body with ok(value) (ok(()) when there is no value)")
            return ResultT(body_t, self.try_err)
        if not compatible(self.try_err, body_t.err):
            self.error("E0201", f"fn `{fn.name}` propagates {self.try_err} with `?`, but its body returns errors of type {body_t.err}",
                       last, expected=str(self.try_err), got=str(body_t.err))
        return ResultT(body_t.ok, self.try_err if body_t.err is UNKNOWN else body_t.err)

    def generalize(self, sig: FnSig, t: Ty, keep: set = frozenset()) -> Ty:
        """An inferred return type: dims of the parameters stay; a dim of a local or a run-time size becomes a
        fresh run-time size per call."""
        if t is NEVER:
            return UNIT
        keep = set(keep) | sig.dim_syms | {n for n, pt in sig.params if pt == INT}
        local = sorted(x for x in ty_syms(t) if x not in keep and not wild(x))
        sub = {x: Dim.sym(f"?_r{i}") for i, x in enumerate(local)}
        if "?" in ty_syms(t):
            sub["?"] = Dim.sym(ANY_DIM)
        return subst_ty(t, sub) if sub else t

    def infer_ret(self, sig: FnSig, call) -> bool:
        """Check a fn without a return type before its first use; False if it is recursive."""
        if sig.state == "done":
            return True
        if sig.state == "busy":
            if not sig.infer:
                return True
            self.error("E0201", f"fn `{sig.name}` is recursive, so it needs a return type", call,
                       fix=f"fn {sig.name}(...) -> <type>")
            return False
        saved = (self.cur, self.used, self.loop_depth, self.scopes, self.try_err)
        self.check_fn(sig)
        self.cur, self.used, self.loop_depth, self.scopes, self.try_err = saved
        return True

    def check_instance(self, sig: FnSig, args: dict, call) -> Ty | None:
        """A fn with untyped parameters is checked once per distinct set of argument types (like a template).
        The caller's dim names are kept; one that clashes with a name inside the fn is primed (`N'`)."""
        inside = sig.dim_syms | {n for n, _ in sig.params} | body_names(sig.node.body)
        clash = sorted({x for t in args.values() for x in ty_syms(t) if x in inside})
        there = {x: Dim.sym(x + "'") for x in clash}
        back = {x + "'": Dim.sym(x) for x in clash}
        args = {n: subst_ty(t, there) for n, t in args.items()} if clash else args
        key = tuple(str(args[n]) for n in sorted(args))
        if key not in sig.instances:
            if sig.state == "busy":
                self.error("E0201", f"fn `{sig.name}` is recursive, so its parameters need types", call,
                           fix=f"fn {sig.name}(" + ", ".join(f"{n}: <type>" for n in sorted(sig.untyped)) + ") -> <type>")
                return None
            saved = (self.cur, self.used, self.loop_depth, self.scopes, self.inst, self.try_err)
            self.inst = (sig.name, call.line)
            sig.instances[key] = self.check_fn(sig, args)
            self.cur, self.used, self.loop_depth, self.scopes, self.inst, self.try_err = saved
            sig.state = "done"
        ret = sig.instances[key]
        return subst_ty(ret, back) if clash else ret

    def check_effects(self, sig: FnSig) -> None:
        if sig.infer_effects:      # no uses clause: the fn has the effects its body uses
            sig.effects |= set(self.used) - {"net:?"}
            if "net:?" in self.used and not any(d.startswith("net:") for d in sig.effects):
                node, reason = self.used["net:?"]
                self.error("E0402", f"{reason} with a computed URL needs its host declared", node,
                           fix=f'fn {sig.name}(...) uses {{net("<host>")}}  (an api block declares its host itself)')
            return
        declared = sig.effects
        needed = (declared | set(self.used)) - {"net:?"}
        for label, (node, reason) in self.used.items():
            if label == "net:?":
                if not any(d.startswith("net:") for d in declared):
                    self.error("E0402", f"{reason} needs network access, but fn `{sig.name}` declares no net(...) host",
                               node, fix=f'add net("<host>") to the uses clause of fn `{sig.name}`')
                continue
            if label not in declared:
                code = "E0402" if label.startswith("net:") else "E0401"
                self.error(code, f"{reason} has effect `{fmt_effect(label)}`, but fn `{sig.name}` does not declare it",
                           node, expected=fmt_effects(declared) if declared else "pure (no uses clause)",
                           fix=f"fn {sig.name}(...) uses {fmt_effects(needed)}")
        for d in sorted(declared):
            if d not in self.used and not (d.startswith("net:") and "net:?" in self.used):
                self.error("W0403", f"fn `{sig.name}` declares `{fmt_effect(d)}` but never uses it", sig.node,
                           fix=f"remove `{fmt_effect(d)}` from its uses clause")

    def use_effect(self, label: str, node, reason: str) -> None:
        if label not in self.used:
            self.used[label] = (node, reason)

    # ---------------------------------------------------------------- scopes
    def lookup(self, name: str) -> Var | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def declare(self, name: str, ty: Ty, mutable: bool, node, dim: Dim | None = None) -> None:
        kind = self.global_kind(name)
        if kind:
            self.error("E0102", f"`{name}` is already a {kind}; pick another variable name", node)
        elif name in self.cur.dim_syms:
            self.error("E0102", f"`{name}` is a dim symbol of fn `{self.cur.name}`; pick another variable name", node)
        elif self.lookup(name) is not None and name != "_":
            self.error("E0102", f"`{name}` is already defined in this function (no shadowing)", node,
                       fix=f"use a new name, or declare it with `var` and assign: {name} = ...")
        if dim is None and ty == INT and not mutable:
            dim = Dim.sym(name)
        if name != "_" and self.cur is not None:
            self.bindings.append((self.cur.name, node.line, name, ty))
        self.scopes[-1][name] = Var(ty, mutable, dim if ty == INT and not mutable else None)

    # ---------------------------------------------------------------- statements
    def check_block(self, block: A.Block, expected: Ty | None) -> Ty:
        """`expected` is the type wanted for the block's value; UNIT means the value is discarded."""
        self.scopes.append({})
        ty: Ty = UNIT
        for i, s in enumerate(block.stmts):
            last = i == len(block.stmts) - 1
            if isinstance(s, A.ExprStmt):
                t = self.check_expr(s.expr, expected if last else UNIT)
                ty = t if last else UNIT
                if isinstance(t, ResultT) and (not last or expected == UNIT):
                    src = src_of(s.expr)
                    self.error("W0503", f"the Result of `{src}` is discarded: if it fails, nothing notices", s.expr,
                               fix=f"`{src}?` to pass the error on, or `match {src} {{ ok(_) => () err(e) => print(e) }}`")
            else:
                self.check_stmt(s)
                ty = NEVER if (last and isinstance(s, (A.Return, A.Break))) else UNIT
        self.scopes.pop()
        return ty

    def check_stmt(self, s) -> None:
        if isinstance(s, A.Let):
            annot = self.resolve_type(s.type) if s.type is not None else None
            if annot is None and isinstance(s.value, A.ListLit) and not s.value.items:
                annot = ListT(UNKNOWN)          # var h = []: what it holds comes from the first push
            t = self.check_expr(s.value, annot)
            if annot is not None:
                if not compatible(annot, t):
                    self.error("E0201", f"`{s.name}` is declared as {annot} but the value is {t}", s.value,
                               expected=str(annot), got=str(t), fix=conv_fix(annot, t, s.value))
                    t = self.instantiate(annot)
                elif s.mutable:     # `var h: Tensor[f32, ?] = zeros([0])`: `?` stays open (h may grow)
                    t = self.instantiate(annot)
                else:
                    t = self.fill_wild(annot, t)
            dim = self.dim_of_expr(s.value) if t == INT and not s.mutable else None
            self.declare(s.name, t, s.mutable, s, dim)
            if s.mutable and annot is not None and s.name in self.scopes[-1]:
                self.scopes[-1][s.name].annot = annot
        elif isinstance(s, A.LetTuple):
            t = self.check_expr(s.value)
            if t is UNKNOWN:
                items = [UNKNOWN] * len(s.names)
            elif not isinstance(t, TupleT) or len(t.items) != len(s.names):
                n = len(t.items) if isinstance(t, TupleT) else 1
                self.error("E0201", f"`let ({', '.join(s.names)})` needs a tuple of {len(s.names)} items, got {t}",
                           s.value, expected=f"{len(s.names)} items", got=f"{n} item(s): {t}",
                           fix=unwrap_fix(t, s.value))
                items = [UNKNOWN] * len(s.names)
            else:
                items = list(t.items)
            for name, it in zip(s.names, items):
                if name != "_":
                    self.declare(name, it, False, s)
        elif isinstance(s, A.Assign):
            v = self.lookup(s.name)
            if v is None:
                self.error("E0101", f"unknown variable `{s.name}`", s, fix=f"declare it first: var {s.name} = ...")
                self.check_expr(s.value)
                return
            if not v.mutable:
                self.error("E0502", f"`{s.name}` is immutable", s, fix=f"declare it with `var {s.name} = ...`")
            t = self.check_expr(s.value, v.ty)
            if not compatible(v.ty, t) and not (v.annot is not None and compatible(v.annot, t)):
                self.error("E0201", f"cannot assign {t} to `{s.name}` of type {v.ty}", s.value,
                           expected=str(v.ty), got=str(t), fix=conv_fix(v.ty, t, s.value))
            elif isinstance(v.ty, ListT) and isinstance(t, ListT):
                v.ty = merge(v.ty, t) if v.ty.elem is not UNKNOWN else t     # h = push(h, acc): now a List[Float]
        elif isinstance(s, A.For) and s.end is None and not isinstance(s.start, A.ListLit):
            lt = self.list_of(s.start, "`for x in xs`")      # for acc in history { ... }
            self.scopes.append({})
            self.declare(s.var, lt.elem if lt is not None else UNKNOWN, False, s)
            self.loop_depth += 1
            self.check_block(s.body, UNIT)
            self.loop_depth -= 1
            self.scopes.pop()
        elif isinstance(s, A.For) and s.end is None:
            ty = None
            for item in s.start.items:
                t = self.check_expr(item, ty)
                if ty is None:
                    ty = t
                elif not compatible(ty, t):
                    self.error("E0201", "the values of a `for` list must have one type", item,
                               expected=str(ty), got=str(t), fix=conv_fix(ty, t, item))
            if ty is None:
                self.error("E0201", "empty `for` list", s.start)
                ty = UNKNOWN
            self.scopes.append({})
            self.declare(s.var, ty, False, s)
            self.loop_depth += 1
            self.check_block(s.body, UNIT)
            self.loop_depth -= 1
            self.scopes.pop()
        elif isinstance(s, A.For):
            for bound in (s.start, s.end):
                t = self.check_expr(bound, INT)
                if not compatible(INT, t):
                    self.error("E0201", "range bounds must be Int", bound, expected="Int", got=str(t),
                               fix=conv_fix(INT, t, bound))
            self.scopes.append({})
            self.declare(s.var, INT, False, s)
            self.loop_depth += 1
            self.check_block(s.body, UNIT)
            self.loop_depth -= 1
            self.scopes.pop()
        elif isinstance(s, A.ForBatch):
            items = self.check_batches(s)
            self.scopes.append({})
            for name, t in zip(s.names, items):
                if name != "_":
                    self.declare(name, t, False, s)
            self.loop_depth += 1
            self.check_block(s.body, UNIT)
            self.loop_depth -= 1
            self.scopes.pop()
        elif isinstance(s, A.Break):
            if self.loop_depth == 0:
                self.error("E0201", "`break` outside a loop", s)
        elif isinstance(s, A.Return):
            if self.cur.infer:
                t = self.check_expr(s.value) if s.value is not None else UNIT
                if self.cur.name == "main":
                    want = "Result[Unit, Str]" if isinstance(t, ResultT) or t is UNKNOWN else "Unit"
                    head = "fn main()"
                else:
                    want = str(t) if t is not UNKNOWN and "?" not in str(t) else "<type>"
                    head = f"fn {self.cur.name}(...)"
                self.error("E0201", f"fn `{self.cur.name}` uses `return`, so it needs a return type", s,
                           fix=f"{head} -> {want}, or end the body with the value instead of `return`")
                return
            ret = self.cur.ret
            if s.value is None:
                if ret != UNIT:
                    self.error("E0201", f"`return` needs a value of type {ret}", s, expected=str(ret))
                return
            t = self.check_expr(s.value, ret)
            if not compatible(ret, t):
                self.error("E0201", f"fn `{self.cur.name}` returns {ret}, not {t}", s.value,
                           expected=str(ret), got=str(t), fix=conv_fix(ret, t, s.value))

    # ---------------------------------------------------------------- expressions
    def check_expr(self, e, expected: Ty | None = None) -> Ty:
        t = self._expr(e, expected)
        e.ty = t
        return t

    def _expr(self, e, expected):
        if isinstance(e, A.Num):
            return INT
        if isinstance(e, A.FloatLit):
            return FLOAT
        if isinstance(e, A.StrLit):
            return STR
        if isinstance(e, A.BoolLit):
            return BOOL
        if isinstance(e, A.UnitLit):
            return UNIT
        if isinstance(e, A.Name):
            return self.check_name(e)
        if isinstance(e, A.ListLit):
            if isinstance(expected, ListT) or any(isinstance(i, (A.FloatLit, A.StrLit, A.BoolLit, A.TupleLit))
                                                  for i in e.items):
                return self.check_list_lit(e, expected.elem if isinstance(expected, ListT) else UNKNOWN)
            return self.check_shape_lit(e)
        if isinstance(e, A.TupleLit):
            want = expected.items if isinstance(expected, TupleT) and len(expected.items) == len(e.items) else None
            items = tuple(self.check_expr(x, want[i] if want else None) for i, x in enumerate(e.items))
            return UNKNOWN if UNKNOWN in items else TupleT(items)
        if isinstance(e, A.Field):
            return self.check_field(e)
        if isinstance(e, A.Call):
            return self.check_call(e, expected)
        if isinstance(e, A.Binary):
            return self.check_binary(e)
        if isinstance(e, A.Unary):
            return self.check_unary(e)
        if isinstance(e, A.If):
            return self.check_if(e, expected)
        if isinstance(e, A.Match):
            return self.check_match(e, expected)
        if isinstance(e, A.Try):
            return self.check_try(e)
        if isinstance(e, A.Slice):
            return self.check_slice(e)
        if isinstance(e, A.Index):
            return self.check_index(e)
        raise AssertionError(f"unhandled expression {type(e).__name__}")

    def check_name(self, e: A.Name) -> Ty:
        n = e.name
        v = self.lookup(n)
        if v is not None:
            return v.ty
        if n in self.cur.dim_syms:
            if n not in self.cur.derivable:
                self.error("E0304", f"dim `{n}` cannot be used as a value: it is not a plain dimension of any parameter", e)
                return UNKNOWN
            e.is_dim = True
            return INT
        if n in self.consts:
            return self.consts[n][0]
        if n in DTYPES:
            e.is_dtype = True
            return DTypeT(n)
        if n in self.apis:
            return ApiT(n)
        if n in self.model_defs:
            self.error("E0201", f"model `{n}` is a type; create one with {n}(seed=0)", e)
            return UNKNOWN
        if n in self.fn_defs or n in BUILTINS:
            self.error("E0201", f"`{n}` is a function; call it: {n}(...)", e)
            return UNKNOWN
        visible = [k for s in self.scopes for k in s] + sorted(self.cur.derivable)
        s = suggest(n, visible)
        self.error("E0101", f"unknown name `{n}`", e, fix=f"did you mean `{s}`?" if s else None)
        return UNKNOWN

    def dim_of_expr(self, e) -> Dim | None:
        """The value of an Int expression as a dimension, if it is static: literals, dim symbols,
        immutable Int variables (`let n = ...`, loop variables), rows(x), and + - * of those."""
        if isinstance(e, A.Num):
            return Dim.const(e.value)
        if isinstance(e, A.Name):
            if getattr(e, "is_dim", False):
                return Dim.sym(e.name)
            if e.name in self.consts:
                ty, v, _ = self.consts[e.name]
                return Dim.const(v) if ty == INT else None
            v = self.lookup(e.name)
            return v.dim if v is not None else None
        if isinstance(e, A.Unary) and e.op == "-":
            d = self.dim_of_expr(e.operand)
            return -d if d is not None else None
        if isinstance(e, A.Binary) and e.op in ("+", "-", "*", "/", "%"):
            l, r = self.dim_of_expr(e.left), self.dim_of_expr(e.right)
            if l is None or r is None:
                return None
            if e.op in ("/", "%"):
                if l.is_const() and r.is_const() and r.value() != 0:
                    return Dim.const(l.value() // r.value() if e.op == "/" else l.value() % r.value())
                return None
            return {"+": l + r, "-": l - r, "*": l * r}[e.op]
        if isinstance(e, A.Call):
            return getattr(e, "dimval", None)
        return None

    def check_list_lit(self, e: A.ListLit, elem: Ty) -> Ty:
        """[a, b, c] as a value: List[T] (every item of type T)."""
        e.is_list = True
        for item in e.items:
            t = self.check_expr(item, elem if elem is not UNKNOWN else None)
            if elem is UNKNOWN:
                elem = t
            elif not compatible(elem, t):
                self.error("E0201", f"the items of a list must have one type: {elem}, then {t}", item,
                           expected=str(elem), got=str(t), fix=conv_fix(elem, t, item))
            else:
                elem = merge(elem, t)
        return ListT(elem)

    def list_of(self, e, what: str) -> ListT | None:
        t = self.check_expr(e)
        if isinstance(t, ListT) or t is UNKNOWN:
            return t if isinstance(t, ListT) else None
        self.error("E0201", f"{what} needs a List, got {t}", e, expected="List[T]", got=str(t))
        return None

    def check_shape_lit(self, e: A.ListLit) -> Ty:
        dims = []
        for item in e.items:
            t = self.check_expr(item, INT)
            if t is UNKNOWN:
                return UNKNOWN
            d = self.dim_of_expr(item)
            if d is None:
                self.error("E0304", "shape entries must be integer literals, dim symbols, or immutable Int variables", item,
                           fix="e.g. [32, 784], [B, 10], or `let n = rows(x)` then [n, 10]")
                return UNKNOWN
            dims.append(d)
        return ShapeT(tuple(dims))

    def check_field(self, e: A.Field) -> Ty:
        if isinstance(e.obj, A.Name) and e.obj.name in self.apis and self.lookup(e.obj.name) is None:
            self.error("E0201", f"api methods must be called: {src_of(e)}(...)", e)
            return UNKNOWN
        ot = self.check_expr(e.obj)
        if ot is UNKNOWN:
            return UNKNOWN
        if isinstance(ot, ModelT):
            fields = self.model_fields.get(ot.name, {})
            if e.name not in fields:
                meths = [n.split(".", 1)[1] for n in self.fns if n.startswith(ot.name + ".")]
                if e.name in meths:
                    self.error("E0201", f"`{e.name}` is a fn of {ot.name}: call it", e,
                               fix=f"{src_of(e)}(...)")
                    return UNKNOWN
                s = suggest(e.name, list(fields) + meths)
                self.error("E0101", f"model `{ot.name}` has no field or fn `{e.name}`", e,
                           fix=f"did you mean `{s}`?" if s else "fields: " + ", ".join(list(fields) + [m + "()" for m in meths]))
                return UNKNOWN
            t = fields[e.name]
            if isinstance(t, LayerT) and any(isinstance(a, Dim) for a in t.args):
                m = dict(ot.args) if ot.args else {p: Dim.sym("?") for p in self.model_args.get(ot.name, [])}
                t = LayerT(t.kind, tuple(a.subst(m) if isinstance(a, Dim) else a for a in t.args), t.kw)
            return t
        self.error("E0201", f"{ot} has no fields", e, fix=unwrap_fix(ot, e.obj))
        return UNKNOWN

    # ---- calls
    def check_args_loose(self, call: A.Call) -> None:
        for a in call.args:
            self.check_expr(a)
        for _, a in call.kwargs:
            self.check_expr(a)

    def check_call(self, call: A.Call, expected) -> Ty:
        f = call.func
        if isinstance(f, A.Name):
            n = f.name
            v = self.lookup(n)
            if v is not None:
                if isinstance(v.ty, LayerT):
                    return self.call_layer(v.ty, call, n)
                if isinstance(v.ty, ModelT):
                    return self.call_model_value(v.ty, f, call, expected)
                if v.ty is not UNKNOWN:
                    self.error("E0201", f"`{n}` is a {v.ty}, not a function", f)
                self.check_args_loose(call)
                return UNKNOWN
            if n in self.fns:
                return self.call_user(self.fns[n], call)
            if n in self.model_defs:
                return self.call_model(n, call)
            if n in BUILTINS:
                return self.call_builtin(n, call, expected)
            s = suggest(n, list(self.fns) + list(BUILTINS) + list(self.model_defs))
            self.error("E0101", f"unknown function `{n}`", f, fix=f"did you mean `{s}`?" if s else "see `aileron builtins`")
            self.check_args_loose(call)
            return UNKNOWN
        if isinstance(f, A.Field):
            if isinstance(f.obj, A.Name) and f.obj.name in self.apis and self.lookup(f.obj.name) is None:
                return self.call_api(self.apis[f.obj.name], f.name, call)
            ot = self.check_expr(f.obj)
            if isinstance(ot, ModelT) and f"{ot.name}.{f.name}" in self.fns:
                # a method: `m.attn(x)` is `Block.attn(m, x)`
                call.func = A.Name(f"{ot.name}.{f.name}", line=f.line, col=f.col)
                call.args = [f.obj] + list(call.args)
                return self.call_user(self.fns[call.func.name], call)
            if f.name in self.fns or f.name in BUILTINS:
                if not (isinstance(ot, ModelT) and f.name in self.model_fields.get(ot.name, {})):
                    # `x.mean(dim=0)` is `mean(x, dim=0)` (PyTorch spelling)
                    call.func = A.Name(f.name, line=f.line, col=f.col)
                    call.args = [f.obj] + list(call.args)
                    return self.check_call(call, expected)
            ft = self.check_expr(f)
            if isinstance(ft, LayerT):
                return self.call_layer(ft, call, src_of(f))
            if isinstance(ft, ModelT):
                return self.call_model_value(ft, f, call, expected)
            if ft is not UNKNOWN:
                self.error("E0201", f"`{src_of(f)}` is a {ft}, not a function", f)
            self.check_args_loose(call)
            return UNKNOWN
        self.error("E0201", "this expression is not callable", f)
        self.check_args_loose(call)
        return UNKNOWN

    def call_model_value(self, mt: ModelT, f, call: A.Call, expected) -> Ty:
        """`m.b1(h)` / `h |> m.b1` runs the model's `fn forward(self, ...)`."""
        fwd = f"{mt.name}.forward"
        if fwd in self.fns:
            call.func = A.Name(fwd, line=f.line, col=f.col)
            call.args = [f] + list(call.args)
            return self.call_user(self.fns[fwd], call)
        self.error("E0201", f"`{src_of(f)}` is a {mt.name}, which has no `forward`", f,
                   fix=f"add `fn forward(self, x) {{ ... }}` inside `model {mt.name} {{ }}`")
        self.check_args_loose(call)
        return UNKNOWN

    def bind_params(self, names: list, call: A.Call, fname: str, doc: str):
        """Map call arguments to parameter names. Returns {name: expr} or None."""
        bound, ok = {}, True
        if len(call.args) > len(names):
            self.error("E0202", f"`{fname}` takes {len(names)} argument(s), got {len(call.args)}", call, fix=doc)
            return None
        for n, a in zip(names, call.args):
            bound[n] = a
        for k, a in call.kwargs:
            if k not in names:
                s = suggest(k, names)
                self.error("E0202", f"`{fname}` has no parameter `{k}`", a, fix=f"use `{s}=`" if s else doc)
                ok = False
            elif k in bound:
                self.error("E0202", f"argument `{k}` of `{fname}` is given twice", a)
                ok = False
            else:
                bound[k] = a
        return bound if ok else None

    def param_site(self, sig: FnSig, pname: str, arg) -> str | None:
        """For a mismatch across files: where each side was declared, since the fix may belong in another file."""
        here = split_line(arg.line)[0]
        prm = next((q for q in sig.node.params if q.name == pname), None)
        src = (self.fns.get(arg.func.name) if isinstance(arg, A.Call) and isinstance(arg.func, A.Name) else None)
        p_far = prm is not None and split_line(prm.line)[0] != here
        a_far = src is not None and split_line(src.node.line)[0] != here
        if not (p_far or a_far):
            return None
        prm_at = f"parameter `{pname}` of `{sig.name}` is declared at {show_line(prm.line)}" if prm else None
        if not a_far:
            return f"{prm_at}; if this argument is right, change the parameter's type there"
        arg_at = f"the argument comes from `{src.name}` ({show_line(src.node.line)})"
        return f"{prm_at}; {arg_at}; change whichever side is out of date" if prm_at else arg_at

    def call_user(self, sig: FnSig, call: A.Call) -> Ty:
        call.kind, call.target = "user", sig.name
        if (sig.infer or sig.infer_effects) and not sig.untyped and not self.infer_ret(sig, call):
            self.check_args_loose(call)
            return UNKNOWN
        names = [n for n, _ in sig.params]
        doc = f"{sig.name}(" + ", ".join(f"{n}: {t}" for n, t in sig.params) + ")"
        bound = self.bind_params(names, call, sig.name, doc)
        if bound is None or len(bound) != len(names):
            if bound is not None:
                missing = [n for n in names if n not in bound]
                self.error("E0202", f"missing argument(s) to `{sig.name}`: {', '.join(missing)}", call, fix=doc)
            self.check_args_loose(call)
            return UNKNOWN
        call.ordered = [bound[n] for n in names]
        bindings, deferred, untyped = {}, [], {}
        for (pname, pty), arg in zip(sig.params, call.ordered):
            if pname in sig.untyped:
                untyped[pname] = self.check_expr(arg, None)
                continue
            at = self.check_expr(arg, None if ty_syms(pty) else pty)
            self.unify(pty, at, arg, pname, sig.name, bindings, deferred)
        reported = set()
        for pdim, adim, arg, pname, pty, at in deferred:
            if id(arg) in reported:
                continue
            unbound = pdim.symbols() - bindings.keys()
            if unbound:
                self.error("E0304", f"cannot infer dim `{', '.join(sorted(unbound))}` of `{sig.name}` from its arguments", arg)
                reported.add(id(arg))
            elif pdim.subst(bindings) != adim:
                self.error("E0301", f"argument `{pname}` of `{sig.name}` has the wrong shape", arg,
                           expected=subst_ty(pty, bindings).shape, got=at.shape, fix=self.param_site(sig, pname, arg))
                reported.add(id(arg))
        ret = sig.ret
        if sig.untyped:
            ret = self.check_instance(sig, untyped, call)
            if ret is None:
                return UNKNOWN
        for (pname, pty), arg in zip(sig.params, call.ordered):
            if INT in (pty, untyped.get(pname)) and pname in ty_syms(ret):     # Int parameter used as a return dim
                bindings[pname] = self.dim_of_expr(arg) or self.fresh()
        for label in sig.effects:
            self.use_effect(label, call, f"call to `{sig.name}`")
        return self.instantiate(subst_ty(ret, bindings))

    def unify(self, pty, at, arg, pname, fname, bindings, deferred) -> None:
        if at is UNKNOWN or pty is UNKNOWN:
            return
        if isinstance(pty, TensorT):
            if not isinstance(at, TensorT):
                self.error("E0201", f"argument `{pname}` of `{fname}` expects {pty}, got {at}", arg,
                           expected=str(pty), got=str(at), fix=unwrap_fix(at, arg))
            elif pty.dtype != at.dtype:
                self.error("E0303", f"argument `{pname}` of `{fname}` expects dtype {pty.dtype}, got {at.dtype}", arg,
                           expected=pty.dtype, got=at.dtype, fix=f"cast({src_of(arg)}, {pty.dtype})")
            elif len(pty.dims) != len(at.dims):
                self.error("E0302", f"argument `{pname}` of `{fname}` expects rank {len(pty.dims)}, got rank {len(at.dims)}",
                           arg, expected=pty.shape, got=at.shape)
            else:
                for pd, ad in zip(pty.dims, at.dims):
                    s = pd.as_symbol()
                    if wild(s):
                        continue
                    if s is not None and s not in bindings:
                        bindings[s] = ad
                    else:
                        deferred.append((pd, ad, arg, pname, pty, at))
            return
        if isinstance(pty, ResultT) and isinstance(at, ResultT):
            self.unify(pty.ok, at.ok, arg, pname, fname, bindings, deferred)
            self.unify(pty.err, at.err, arg, pname, fname, bindings, deferred)
            return
        if isinstance(pty, TupleT) and isinstance(at, TupleT) and len(pty.items) == len(at.items):
            for p_, a_ in zip(pty.items, at.items):
                self.unify(p_, a_, arg, pname, fname, bindings, deferred)
            return
        if not compatible(pty, at):
            self.error("E0201", f"argument `{pname}` of `{fname}` expects {pty}, got {at}", arg,
                       expected=str(pty), got=str(at), fix=conv_fix(pty, at, arg) or unwrap_fix(at, arg))

    def call_model(self, name: str, call: A.Call) -> Ty:
        call.kind, call.target = "model", name
        params = self.model_args.get(name, [])
        form = f"{name}(" + "".join(f"{p}=..., " for p in params) + "seed=0)"
        kws = dict(call.kwargs)
        if call.args or sorted(kws) != sorted(params + ["seed"]) or len(kws) != len(call.kwargs):
            missing = [p for p in params + ["seed"] if p not in kws]
            why = f"missing {', '.join(f'{m}=' for m in missing)}" if missing else "unexpected arguments"
            self.error("E0202", f"create a model as {form} ({why})", call, fix=form)
            self.check_args_loose(call)
            return ModelT(name)
        args = []
        for p in params:
            v = kws[p]
            t = self.check_expr(v, INT)
            if not compatible(INT, t):
                self.error("E0201", f"`{p}` of model `{name}` must be Int (a size)", v, expected="Int", got=str(t))
            d = self.dim_of_expr(v) if t == INT else None
            args.append((p, d if d is not None else self.fresh()))
        call.margs = [(p, kws[p]) for p in params]
        seed = kws["seed"]
        t = self.check_expr(seed, INT)
        if not compatible(INT, t):
            self.error("E0201", "seed must be Int", seed, expected="Int", got=str(t))
        call.seed = seed
        return ModelT(name, tuple(args))

    def call_api(self, api: ApiInfo, mname: str, call: A.Call) -> Ty:
        if mname not in api.methods:
            s = suggest(mname, api.methods)
            self.error("E0101", f"api `{api.name}` has no method `{mname}`", call.func,
                       fix=f"did you mean `{s}`?" if s else "methods: " + ", ".join(api.methods))
            self.check_args_loose(call)
            return UNKNOWN
        params, ret, path, _ = api.methods[mname]
        names = [n for n, _ in params]
        doc = f"{api.name}.{mname}(" + ", ".join(f"{n}={t}" for n, t in params) + ")"
        bound = self.bind_params(names, call, f"{api.name}.{mname}", doc)
        if bound is None or len(bound) != len(names):
            if bound is not None:
                missing = [n for n in names if n not in bound]
                self.error("E0202", f"missing argument(s) to `{api.name}.{mname}`: {', '.join(missing)}", call, fix=doc)
            self.check_args_loose(call)
            return ret
        for n, pt in params:
            at = self.check_expr(bound[n], pt)
            if not compatible(pt, at):
                self.error("E0201", f"argument `{n}` of `{api.name}.{mname}` expects {pt}, got {at}", bound[n],
                           expected=str(pt), got=str(at), fix=conv_fix(pt, at, bound[n]))
        call.kind = "api"
        call.api = (api.base, path, [(n, bound[n]) for n in names])
        self.use_effect("net:" + api.host, call, f"call to `{api.name}.{mname}`")
        return ret

    # ---- layers
    def call_layer(self, layer: LayerT, call: A.Call, fsrc: str) -> Ty:
        call.kind = "layer"
        if len(call.args) != 1 or call.kwargs:
            self.error("E0202", f"layer `{fsrc}` takes exactly one tensor argument", call)
            self.check_args_loose(call)
            return UNKNOWN
        x = call.args[0]
        xt = self.check_expr(x)
        if xt is UNKNOWN:
            return UNKNOWN
        if not isinstance(xt, TensorT):
            self.error("E0201", f"layer `{fsrc}` expects a tensor, got {xt}", x)
            return UNKNOWN
        k, (a0, *rest), dims = layer.kind, layer.args, xt.dims
        D = asdim
        if k == "Embedding":
            if xt.dtype not in ("i64", "i32"):
                self.error("E0303", f"`{fsrc}` is {layer}: input must be integer ids", x,
                           expected="i64", got=xt.dtype, fix=f"cast({src_of(x)}, i64)")
            return TensorT("f32", dims + (D(rest[0]),))
        if xt.dtype not in FLOAT_DTYPES:
            self.error("E0303", f"`{fsrc}` is {layer}: input must be a float tensor", x,
                       expected="f32", got=xt.dtype, fix=f"cast({src_of(x)}, f32)")
            return UNKNOWN
        if k == "Dropout":
            return xt
        if k in ("Linear", "LayerNorm"):
            out = rest[0] if k == "Linear" else a0
            if not dims:
                self.error("E0302", f"`{fsrc}` is {layer}: input must have rank >= 1", x,
                           expected=f"[..., {a0}]", got=xt.shape)
                return UNKNOWN
            if not same_dim(dims[-1], D(a0)):
                fix = None
                if len(dims) >= 3 and product(dims[1:]) == D(a0):
                    fix = f"insert `flatten` before `{fsrc}`:  ... |> flatten |> {fsrc}"
                elif dims[-1].is_const():
                    fix = (f"change the layer to Linear({dims[-1]} -> {out})" if k == "Linear"
                           else f"change the layer to LayerNorm({dims[-1]})")
                self.error("E0301", f"`{fsrc}` is {layer}: last dim must be {a0}", x,
                           expected=f"[..., {a0}]", got=xt.shape, fix=fix)
                return UNKNOWN
            if k == "Linear" and isinstance(a0, int) and isinstance(out, int):
                self.work[id(call)] = ("linear", a0 * out * per_row(dims[1:-1]))
            return TensorT(xt.dtype, dims[:-1] + (D(out),))
        # 2-D spatial layers
        if len(dims) != 4:
            fix = f"add a batch dim: reshape({src_of(x)}, [1, ...])" if len(dims) == 3 else None
            self.error("E0302", f"`{fsrc}` is {layer}: input must be [N, C, H, W]", x,
                       expected="[N, C, H, W]", got=xt.shape, fix=fix)
            return UNKNOWN
        n, c, h, w = dims
        if k == "MaxPool2d":
            hw = [d.div_exact(a0) for d in (h, w)]
            if None in hw:
                self.error("E0305", f"`{fsrc}` is {layer}: H and W must be divisible by {a0}", x,
                           got=xt.shape, fix=f"resize/pad the input so H and W are multiples of {a0}")
                return UNKNOWN
            return TensorT(xt.dtype, (n, c, hw[0], hw[1]))
        # Conv2d
        kk, s, p = layer.opt("k"), layer.opt("stride"), layer.opt("pad")
        if not same_dim(c, D(a0)):
            self.error("E0301", f"`{fsrc}` is {layer}: channel dim must be {a0}", x,
                       expected=f"[N, {a0}, H, W]", got=xt.shape,
                       fix=f"change the layer to Conv2d({c} -> {rest[0]}, k={kk})" if c.is_const() else None)
        out_hw = []
        for d in (h, w):
            num = d + Dim.const(2 * p - kk)
            if s == 1:
                q = num
            elif num.is_const():
                q = Dim.const(num.value() // s)  # concrete sizes floor, like PyTorch
            else:
                q = num.div_exact(s)
            if q is None:
                self.error("E0305", f"`{fsrc}` is {layer}: ({num})/{s} is not provably an integer", x,
                           got=xt.shape, fix="choose stride/pad so the division is exact")
                return UNKNOWN
            r = q + ONE
            if r.is_const() and r.value() <= 0:
                self.error("E0301", f"`{fsrc}` is {layer}: output size {r} is not positive", x, got=xt.shape)
                return UNKNOWN
            out_hw.append(r)
        if isinstance(a0, int) and isinstance(rest[0], int):
            self.work[id(call)] = ("conv", kk * kk * a0 * rest[0] * per_row(out_hw))
        return TensorT(xt.dtype, (n, D(rest[0]), out_hw[0], out_hw[1]))

    # ---- builtins
    def call_builtin(self, name: str, call: A.Call, expected) -> Ty:
        params, doc, effect = BUILTINS[name]
        call.kind, call.target = "builtin", name
        if params is None:  # print
            if call.kwargs:
                self.error("E0202", "print takes no keyword arguments", call, fix=doc)
            self.check_args_loose(call)
            self.use_effect("io", call, "`print`")
            return UNIT
        names = [n for n, _ in params]
        if name == "load_model":       # load_model(Bag, path, vocab=v): the model's own parameters
            names += [k for k, _ in call.kwargs if k not in names]
        bound = self.bind_params(names, call, name, doc)
        if bound is None:
            self.check_args_loose(call)
            return UNKNOWN
        missing = [pn for pn, kind in params if kind in ("pos", "kw") and pn not in bound]
        if missing:
            self.error("E0202", f"`{name}` is missing argument(s): {', '.join(missing)}", call, fix=doc)
            self.check_args_loose(call)
            return UNKNOWN
        kw_as_pos = [pn for (pn, kind), _ in zip(params, call.args) if kind in ("kw", "kwopt")]
        if kw_as_pos:
            self.error("E0202", f"`{kw_as_pos[0]}` of `{name}` must be passed by keyword: {kw_as_pos[0]}=...", call, fix=doc)
            self.check_args_loose(call)
            return UNKNOWN
        call.bound = bound
        if name == "batches":
            self.error("E0201", "`batches(...)` is only a loop header", call,
                       fix="for (xb, yb) in batches((x, y), size=32, seed=e) { ... }")
            self.check_args_loose(call)
            return UNKNOWN
        if name in ("ok", "err"):
            return self.bi_result(name, bound, expected)
        if name == "concat":
            return self.bi_concat(call, bound, doc)
        if name == "load_model":
            return self.bi_load_model(call, bound)
        args = {k: (e, self.check_expr(e)) for k, e in bound.items()}
        if effect == "net":  # record effects even if an argument has an error (no cascading W0403)
            url = bound["url"]
            if isinstance(url, A.StrLit) and host_of(url.value):
                self.use_effect("net:" + host_of(url.value), call, "`http_get`")
            else:
                self.use_effect("net:?", call, "`http_get`")
        elif effect:
            self.use_effect(effect, call, f"`{name}`")
        if any(t is UNKNOWN for _, t in args.values()):
            return UNKNOWN
        if name in ("max", "min", "sum", "mean") and isinstance(args["x"][1], ListT):
            return self.bi_list_reduce(name, call, args)
        handler = getattr(self, "bi_" + name, None) or getattr(self, "bi_" + BI_GROUPS[name])
        return handler(name, call, args)

    # lists
    def bi_push(self, name, call, args) -> Ty:
        (xe, xs), (ve, v) = args["xs"], args["x"]
        if not isinstance(xs, ListT):
            self.error("E0201", f"`xs` of `push` must be a List, got {xs}", xe, expected="List[T]", got=str(xs),
                       fix="declare it as a list first: var h = []")
            return UNKNOWN
        if xs.elem is UNKNOWN:
            return ListT(v)
        if not compatible(xs.elem, v):
            self.error("E0201", f"cannot push {v} to a {xs}", ve, expected=str(xs.elem), got=str(v),
                       fix=conv_fix(xs.elem, v, ve))
            return xs
        return ListT(merge(xs.elem, v))

    def bi_len(self, name, call, args) -> Ty:
        e, t = args["xs"]
        if not isinstance(t, ListT):
            self.error("E0201", f"`len` takes a List, got {t}", e, expected="List[T]", got=str(t),
                       fix="rows(x) for the rows of a tensor" if isinstance(t, TensorT) else None)
        return INT

    def bi_list_reduce(self, name, call, args) -> Ty:
        e, t = args["x"]
        if "dim" in args:
            self.error("E0202", f"`{name}` of a List takes no dim", args["dim"][0])
        if t.elem not in (INT, FLOAT):
            if t.elem is not UNKNOWN:
                self.error("E0201", f"`{name}` of a List needs numbers, got {t}", e, expected="List[Float] or List[Int]",
                           got=str(t))
            return UNKNOWN
        return FLOAT if name == "mean" else t.elem

    # helpers for builtin handlers
    def tensor(self, args, key, fname, float_only=False) -> TensorT | None:
        e, t = args[key]
        if not isinstance(t, TensorT):
            self.error("E0201", f"`{key}` of `{fname}` must be a tensor, got {t}", e, expected="Tensor", got=str(t),
                       fix=unwrap_fix(t, e))
            return None
        if float_only and t.dtype not in FLOAT_DTYPES:
            self.error("E0303", f"`{fname}` needs a float tensor, got {t.dtype}", e,
                       expected="f32", got=t.dtype, fix=f"cast({src_of(e)}, f32)")
            return None
        return t

    def prim(self, args, key, fname, want: Prim) -> bool:
        e, t = args[key]
        if t != want:
            self.error("E0201", f"`{key}` of `{fname}` must be {want}, got {t}", e,
                       expected=str(want), got=str(t), fix=conv_fix(want, t, e))
            return False
        return True

    def int_lit(self, args, key, fname) -> int | None:
        e, _ = args[key]
        if isinstance(e, A.Num):
            return e.value
        if isinstance(e, A.Unary) and e.op == "-" and isinstance(e.operand, A.Num):
            return -e.operand.value
        if self.check_expr(e, INT) == INT:                  # constants and + - * / of them: N_PIX + N_FEAT
            d = self.dim_of_expr(e)
            if d is not None and d.is_const():
                return d.value()
        self.error("E0201", f"`{key}` of `{fname}` must be an integer known statically (a literal, a constant, or + - * / of them)",
                   e, fix=f"{key}=1, or a constant: const N_FEAT = 4")
        return None

    def axis(self, args, key, fname, t: TensorT, default=None, call=None) -> int | None:
        if key not in args:
            return default
        e = args[key][0]
        if isinstance(e, A.Name):    # dim=T: the axis whose size is the dim symbol T
            d = self.dim_of_expr(e)
            if d is not None and not d.is_const():
                hits = [i for i, x in enumerate(t.dims) if x == d]
                if len(hits) != 1:
                    what = "no axis" if not hits else f"{len(hits)} axes"
                    self.error("E0302", f"{key}={e.name}: {t.shape} has {what} of size {e.name}", e, got=t.shape,
                               fix="use an axis number" if hits else f"name one of the axes of {t.shape}")
                    return None
                if call is not None:
                    call.axes = {**getattr(call, "axes", {}), key: hits[0]}
                return hits[0]
        v = self.int_lit(args, key, fname)
        if v is None:
            return None
        r = len(t.dims)
        a = v + r if v < 0 else v
        if not 0 <= a < r:
            self.error("E0302", f"{key}={v} is out of range for a rank-{r} tensor", args[key][0], got=t.shape)
            return None
        return a

    def shape_arg(self, args, key, fname) -> tuple | None:
        e, t = args[key]
        if not isinstance(t, ShapeT):
            self.error("E0201", f"`{key}` of `{fname}` must be a shape literal like [32, 784]", e, got=str(t))
            return None
        return t.dims

    def dtype_arg(self, args, key, fname, default="f32") -> str | None:
        if key not in args:
            return default
        e, t = args[key]
        if not isinstance(t, DTypeT):
            self.error("E0201", f"`{key}` of `{fname}` must be a dtype ({', '.join(DTYPES)})", e, got=str(t))
            return None
        return t.name

    def same_shape(self, a: TensorT, b: TensorT, node, fname) -> bool:
        if a.dtype != b.dtype:
            self.error("E0303", f"`{fname}` needs matching dtypes", node, expected=a.dtype, got=b.dtype,
                       fix=f"cast(..., {a.dtype})")
            return False
        if len(a.dims) != len(b.dims) or not all(same_dim(x, y) for x, y in zip(a.dims, b.dims)):
            self.error("E0301", f"`{fname}` needs matching shapes", node, expected=a.shape, got=b.shape)
            return False
        return True

    def bi_result(self, name, bound, expected) -> Ty:
        e = bound["value" if name == "ok" else "error"]
        want = None
        if isinstance(expected, ResultT):
            want = expected.ok if name == "ok" else expected.err
        t = self.check_expr(e, want)
        if want is not None and not compatible(want, t):
            self.error("E0201", f"{name}(...) needs {want}, got {t}", e, expected=str(want), got=str(t),
                       fix=conv_fix(want, t, e))
        if name == "ok":
            return ResultT(t, expected.err if isinstance(expected, ResultT) else UNKNOWN)
        return ResultT(expected.ok if isinstance(expected, ResultT) else UNKNOWN, t)

    def bi_elementwise(self, name, call, a):
        if name in ("sqrt", "exp", "log", "round") and a["x"][1] in (INT, FLOAT):
            return FLOAT          # sqrt(float(d)): a number in, a Float out
        if name == "abs" and a["x"][1] in (INT, FLOAT):
            return a["x"][1]      # abs(acc - best): a number of the same kind
        t = self.tensor(a, "x", name, float_only=name not in ("abs", "round"))
        if t is None:
            return UNKNOWN
        if "dim" in a and self.axis(a, "dim", name, t, call=call) is None:
            return UNKNOWN
        return t

    def bi_reduce(self, name, call, a):
        t = self.tensor(a, "x", name, float_only=(name in ("mean", "std")))
        if t is None:
            return UNKNOWN
        if "sample" in a and not self.prim(a, "sample", name, BOOL):
            return UNKNOWN
        call.axis = None
        if "dim" not in a:
            return TensorT(t.dtype, ())
        ax = self.axis(a, "dim", name, t, call=call)
        if ax is None:
            return UNKNOWN
        call.axis = ax
        dtype = "i64" if name == "argmax" else t.dtype
        return TensorT(dtype, t.dims[:ax] + t.dims[ax + 1:])

    def bi_flatten(self, name, call, a):
        t = self.tensor(a, "x", name)
        if t is None:
            return UNKNOWN
        if len(t.dims) < 2:
            self.error("E0302", "flatten needs rank >= 2 (it keeps the batch dim)", a["x"][0], got=t.shape)
            return UNKNOWN
        return TensorT(t.dtype, (t.dims[0], product(t.dims[1:])))

    def bi_reshape(self, name, call, a):
        t, dims = self.tensor(a, "x", name), self.shape_arg(a, "shape", name)
        if t is None or dims is None:
            return UNKNOWN
        holes = [i for i, d in enumerate(dims) if d.is_const() and d.value() == -1]
        if len(holes) > 1:
            self.error("E0304", "reshape can infer only one dim (-1)", call, got=shape_str(dims))
            return UNKNOWN
        if holes:
            rest = product(d for i, d in enumerate(dims) if i != holes[0])
            inferred = product(t.dims).div_by(rest)
            if inferred is None:
                self.error("E0301", "reshape: the -1 dim does not divide evenly", call,
                           expected=f"{shape_str(dims)}", got=t.shape,
                           fix="write every size (`rows(x)` names the row count)")
                return UNKNOWN
            dims = tuple(inferred if i == holes[0] else d for i, d in enumerate(dims))
        open_1d = len(t.dims) == 1 and str(t.dims[0]).startswith("?")    # a grown history: checked when it runs
        if product(t.dims) != product(dims) and not open_1d:
            self.error("E0301", "reshape must keep the element count", call,
                       expected=f"{shape_str(dims)} = {product(dims)} elements",
                       got=f"{t.shape} = {product(t.dims)} elements")
            return UNKNOWN
        return TensorT(t.dtype, tuple(dims))

    def bi_transpose(self, name, call, a):
        t = self.tensor(a, "x", name)
        if t is None:
            return UNKNOWN
        i, j = self.axis(a, "a", name, t, call=call), self.axis(a, "b", name, t, call=call)
        if i is None or j is None:
            return UNKNOWN
        dims = list(t.dims)
        dims[i], dims[j] = dims[j], dims[i]
        return TensorT(t.dtype, tuple(dims))

    def bi_unsqueeze(self, name, call, a):
        t = self.tensor(a, "x", name)
        v = self.int_lit(a, "dim", name)
        if t is None or v is None:
            return UNKNOWN
        r = len(t.dims) + 1
        k = v + r if v < 0 else v
        if not 0 <= k < r:
            self.error("E0302", f"dim={v} is out of range for unsqueeze of a rank-{r - 1} tensor", a["dim"][0], got=t.shape)
            return UNKNOWN
        call.axes = {**getattr(call, "axes", {}), "dim": k}
        dims = list(t.dims)
        dims.insert(k, ONE)
        return TensorT(t.dtype, tuple(dims))

    def bi_cast(self, name, call, a):
        t, dt = self.tensor(a, "x", name), self.dtype_arg(a, "dtype", name)
        if t is None or dt is None:
            return UNKNOWN
        return TensorT(dt, t.dims)

    def bi_item(self, name, call, a):
        t = self.tensor(a, "x", name)
        if t is None:
            return UNKNOWN
        if t.dims:
            self.error("E0302", "item needs a rank-0 tensor", a["x"][0], expected="[]", got=t.shape,
                       fix=f"reduce first: item(mean({src_of(a['x'][0])}))")
            return UNKNOWN
        return FLOAT if t.dtype in FLOAT_DTYPES else (BOOL if t.dtype == "bool" else INT)

    def bi_shape(self, name, call, a):
        return STR if self.tensor(a, "x", name) else UNKNOWN

    def bi_creation(self, name, call, a):
        dims = self.shape_arg(a, "shape", name)
        if dims is None:
            return UNKNOWN
        if name in ("randn", "randint") and not self.prim(a, "seed", name, INT):
            return UNKNOWN
        if name == "randint":
            if not (self.prim(a, "low", name, INT) and self.prim(a, "high", name, INT)):
                return UNKNOWN
            return TensorT("i64", dims)
        if name == "randn":
            return TensorT("f32", dims)
        dt = self.dtype_arg(a, "dtype", name)
        return TensorT(dt, dims) if dt else UNKNOWN

    def bi_classify(self, name, call, a):
        lg = self.tensor(a, "logits", name, float_only=True)
        tg = self.tensor(a, "target", name)
        if lg is None or tg is None:
            return UNKNOWN
        if len(lg.dims) != 2:
            self.error("E0302", f"`{name}` needs logits of shape [N, C]", a["logits"][0], expected="[N, C]", got=lg.shape)
            return UNKNOWN
        if tg.dtype != "i64":
            self.error("E0303", f"`{name}` needs integer class ids", a["target"][0], expected="i64", got=tg.dtype,
                       fix=f"cast({src_of(a['target'][0])}, i64)")
            return UNKNOWN
        if len(tg.dims) != 1 or tg.dims[0] != lg.dims[0]:
            self.error("E0301", f"`{name}`: target must be [N] where logits are [N, C]", a["target"][0],
                       expected=f"[{lg.dims[0]}]", got=tg.shape)
            return UNKNOWN
        return FLOAT if name == "accuracy" else TensorT(lg.dtype, ())

    def bi_mse(self, name, call, a):
        x, y = self.tensor(a, "a", name, True), self.tensor(a, "b", name, True)
        if x is None or y is None or not self.same_shape(x, y, call, name):
            return UNKNOWN
        return TensorT(x.dtype, ())

    def bi_optim(self, name, call, a):
        e, t = a["model"]
        if not isinstance(t, ModelT):
            self.error("E0201", f"`{name}` needs a model, got {t}", e)
            return UNKNOWN
        if not self.prim(a, "lr", name, FLOAT):
            return UNKNOWN
        return OptimT(t.name)

    def check_batches(self, s: A.ForBatch) -> list:
        """`for (xb, yb) in batches((x, y), size=K, seed=e)`: one batch tensor per name, K rows each."""
        call, n = s.call, len(s.names)
        params, doc, _ = BUILTINS["batches"]
        call.kind, call.target = "builtin", "batches"
        fail = [UNKNOWN] * n
        bound = self.bind_params([p for p, _ in params], call, "batches", doc)
        if bound is not None:
            if call.args[1:]:
                self.error("E0202", "`size` and `seed` of `batches` must be passed by keyword", call, fix=doc)
            elif "data" not in bound or "size" not in bound:
                self.error("E0202", "`batches` needs the tensors and size=", call, fix=doc)
        if bound is None or call.args[1:] or "data" not in bound or "size" not in bound:
            self.check_args_loose(call)
            return fail
        call.bound = bound
        size = bound["size"]
        st = self.check_expr(size, INT)
        if not compatible(INT, st):
            self.error("E0201", "`size` of `batches` must be Int", size, expected="Int", got=str(st),
                       fix=conv_fix(INT, st, size))
        if "seed" in bound:
            seed = bound["seed"]
            t = self.check_expr(seed, INT)
            if not compatible(INT, t):
                self.error("E0201", "`seed` of `batches` must be Int", seed, expected="Int", got=str(t),
                           fix=conv_fix(INT, t, seed))
        data = bound["data"]
        t = self.check_expr(data)
        if t is UNKNOWN:
            return fail
        ts = list(t.items) if isinstance(t, TupleT) else [t]
        if any(i is UNKNOWN for i in ts):
            return fail
        if len(ts) != n:
            names = ", ".join(s.names)
            self.error("E0201", f"`for ({names})` names {n} batch(es) but `batches` gets {len(ts)} tensor(s)", s,
                       expected=f"{len(ts)} names", got=f"{n}",
                       fix=f"one name per tensor, in order: for ({', '.join(f'b{i}' for i in range(len(ts)))}) in batches(...)")
            return fail
        for x, ti in zip(data.items if isinstance(data, A.TupleLit) else [data] * len(ts), ts):
            if not isinstance(ti, TensorT) or not ti.dims:
                self.error("E0201", f"`batches` splits tensors of rank >= 1 by rows, got {ti}", x, fix=doc)
                return fail
        rows = ts[0].dims[0]
        for x, ti in zip(data.items if isinstance(data, A.TupleLit) else [data] * len(ts), ts):
            if ti.dims[0] != rows:
                self.error("E0301", "`batches`: every tensor needs the same number of rows", x,
                           expected=f"{rows} rows", got=f"{ti.dims[0]} rows ({ti})",
                           fix="batch tensors whose rows belong together (inputs and their targets); "
                               "for run-time sizes declare them with one `?R`")
                return fail
        d = self.dim_of_expr(size)
        if d is not None and d.is_const() and d.value() <= 0:
            self.error("E0201", f"`size` of `batches` must be positive, got {d.value()}", size)
            return fail
        d = d if d is not None else self.fresh()
        return [TensorT(ti.dtype, (d,) + ti.dims[1:]) for ti in ts]

    def bi_shuffle(self, name, call, a):
        e, t = a["data"]
        if not self.prim(a, "seed", name, INT):
            return UNKNOWN
        items = list(t.items) if isinstance(t, TupleT) else [t]
        exprs = e.items if isinstance(e, A.TupleLit) else [e] * len(items)
        for x, ti in zip(exprs, items):
            if not isinstance(ti, TensorT) or not ti.dims:
                self.error("E0201", f"`shuffle` reorders the rows of tensors of rank >= 1, got {ti}", x,
                           fix="shuffle((x, y), seed=0)")
                return UNKNOWN
            if ti.dims[0] != items[0].dims[0]:
                self.error("E0301", "`shuffle`: every tensor needs the same number of rows", x,
                           expected=f"{items[0].dims[0]} rows", got=f"{ti.dims[0]} rows ({ti})",
                           fix="shuffle tensors whose rows belong together (inputs and their targets)")
                return UNKNOWN
        return t

    def bi_concat(self, call, bound, doc):
        xs = bound["xs"]
        if not isinstance(xs, A.ListLit) or len(xs.items) < 2:
            self.error("E0201", "`concat` takes a list literal of two or more tensors", xs, fix=doc)
            for x in (xs.items if isinstance(xs, A.ListLit) else [xs]):
                self.check_expr(x)
            return UNKNOWN
        ts = [(x, self.check_expr(x)) for x in xs.items]
        if any(t is UNKNOWN for _, t in ts):
            return UNKNOWN
        for x, t in ts:
            if not isinstance(t, TensorT) or not t.dims:
                self.error("E0201", f"`concat` joins tensors of rank >= 1, got {t}", x)
                return UNKNOWN
        (x0, t0), rest = ts[0], ts[1:]
        for x, t in rest:
            if t.dtype != t0.dtype:
                self.error("E0303", "`concat`: all tensors need the same dtype", x, expected=t0.dtype, got=t.dtype,
                           fix=f"cast({src_of(x)}, {t0.dtype})")
                return UNKNOWN
            if len(t.dims) != len(t0.dims):
                self.error("E0302", "`concat`: all tensors need the same rank", x, expected=t0.shape, got=t.shape)
                return UNKNOWN
        de = bound["dim"]
        self.check_expr(de, INT)
        k = self.axis({"dim": (de, INT)}, "dim", "concat", t0, call=call)
        if k is None:
            return UNKNOWN
        call.axes = {**getattr(call, "axes", {}), "dim": k}
        total = t0.dims[k]
        for x, t in rest:
            bad = [i for i in range(len(t.dims)) if i != k and t.dims[i] != t0.dims[i]]
            if bad:
                self.error("E0301", f"`concat` along dim {k}: dim {bad[0]} differs", x, expected=t0.shape, got=t.shape,
                           fix=f"only dim {k} may differ; every other dim must match")
                return UNKNOWN
            total = total + t.dims[k]
        return TensorT(t0.dtype, t0.dims[:k] + (total,) + t0.dims[k + 1:])

    def bi_copy(self, name, call, a):
        e, t = a["model"]
        if not isinstance(t, ModelT):
            self.error("E0201", f"`copy` needs a model, got {t}", e, fix="var best = copy(m)")
            return UNKNOWN
        return t

    def bi_save_model(self, name, call, a):
        e, t = a["model"]
        if not isinstance(t, ModelT):
            self.error("E0201", f"`save_model` needs a model, got {t}", e, fix='save_model(m, "model.npz")?')
            return UNKNOWN
        return ResultT(UNIT, STR) if self.prim(a, "path", name, STR) else UNKNOWN

    def bi_load_model(self, call, bound) -> Ty:  # noqa: C901
        """load_model(MLP, path): the first argument names a model type, not a value."""
        self.use_effect("fs", call, "`load_model`")
        m, path = bound["model"], bound["path"]
        pt = self.check_expr(path)
        if not isinstance(m, A.Name) or m.name not in self.model_defs:
            s = suggest(m.name, self.model_defs) if isinstance(m, A.Name) else None
            self.error("E0201", "the first argument of `load_model` is a model's name", m,
                       fix=f'load_model({s or "MLP"}, "model.npz")?')
            return UNKNOWN
        m.is_model_type = True
        m.ty = ModelT(m.name)
        params = self.model_args.get(m.name, [])
        extra = {k: v for k, v in bound.items() if k not in ("model", "path")}
        if sorted(extra) != sorted(params):
            form = f'load_model({m.name}, "model.npz"' + "".join(f", {p}=..." for p in params) + ")?"
            self.error("E0202", f"`load_model` needs the parameters of model `{m.name}` as keywords", call, fix=form)
            return UNKNOWN
        args = []
        for p in params:
            t = self.check_expr(extra[p], INT)
            d = self.dim_of_expr(extra[p]) if t == INT else None
            args.append((p, d if d is not None else self.fresh()))
        if pt is UNKNOWN or not compatible(STR, pt):
            if pt is not UNKNOWN:
                self.error("E0201", f"`path` of `load_model` must be Str, got {pt}", path, expected="Str", got=str(pt))
            return UNKNOWN
        return ResultT(ModelT(m.name, tuple(args)), STR)

    def bi_step(self, name, call, a):
        e, t = a["opt"]
        if not isinstance(t, OptimT):
            self.error("E0201", f"`step` needs an optimizer, got {t}", e, fix="let opt = adam(m, lr=0.001)")
            return UNKNOWN
        loss = self.tensor(a, "loss", name, float_only=True)
        if loss is None:
            return UNKNOWN
        if loss.dims:
            self.error("E0302", "the loss passed to `step` must be a scalar tensor", a["loss"][0],
                       expected="[]", got=loss.shape, fix=f"mean({src_of(a['loss'][0])})")
            return UNKNOWN
        return FLOAT

    def bi_convert(self, name, call, a):
        e, t = a["x"]
        if name == "str":
            return STR
        if t not in (INT, FLOAT):
            self.error("E0201", f"`{name}` converts Int/Float, got {t}", e, fix="use item(x) for tensors")
            return UNKNOWN
        return INT if name == "int" else FLOAT

    def bi_io(self, name, call, a):
        for k in a:
            if not self.prim(a, k, name, STR):
                return UNKNOWN
        return ResultT(UNIT, STR) if name == "write_file" else ResultT(STR, STR)

    def bi_rows(self, name, call, a):
        t = self.tensor(a, "x", name)
        if t is None:
            return UNKNOWN
        if not t.dims:
            self.error("E0302", "`rows` needs rank >= 1", a["x"][0], got=t.shape)
            return UNKNOWN
        call.dimval = t.dims[0]
        return INT

    def matrix(self, a, name) -> TensorT | None:
        t = self.tensor(a, "x", name)
        if t is not None and len(t.dims) != 2:
            self.error("E0302", f"`{name}` needs a rank-2 tensor [rows, cols]", a["x"][0], expected="[R, C]", got=t.shape)
            return None
        return t

    def int_dim(self, args, key, fname) -> Dim | None:
        """An Int argument as a dimension: a literal, constant, Int parameter or `let` Int (and + - * of them)."""
        e, t = args[key]
        if t == INT:
            d = self.dim_of_expr(e)
            if d is not None:
                return d
        self.error("E0201", f"`{key}` of `{fname}` must be an Int known before running: a literal, a constant, "
                   "an Int parameter or `let` Int, or + - * of them", e, fix=f"{key}=1, or a constant: const N_FEAT = 4")
        return None

    def bi_size(self, name, call, a):
        t = self.tensor(a, "x", name)
        k = self.int_dim(a, "dim", name)
        if t is None or k is None:
            return UNKNOWN
        if not k.is_const() or not -len(t.dims) <= k.value() < len(t.dims):
            self.error("E0302", f"`size` needs a dim number known before running, 0..{len(t.dims) - 1} (or negative)",
                       a["dim"][0], got=t.shape)
            return UNKNOWN
        call.dimval = t.dims[k.value()]
        return INT

    def bi_col(self, name, call, a):
        t, k = self.matrix(a, name), self.int_dim(a, "k", name)
        if t is None or k is None:
            return UNKNOWN
        c = t.dims[1]
        if k.is_const() and (k.value() < 0 or (c.is_const() and k.value() >= c.value())):
            self.error("E0302", f"column {k} is out of range for {t.shape}", a["k"][0], got=t.shape)
            return UNKNOWN
        return TensorT(t.dtype, (t.dims[0],))

    def bi_cols(self, name, call, a):
        t = self.matrix(a, name)
        s, e = self.int_dim(a, "start", name), self.int_dim(a, "end", name)
        if t is None or s is None or e is None:
            return UNKNOWN
        c, w = t.dims[1], e - s
        bad = (w.is_const() and w.value() <= 0) or (s.is_const() and s.value() < 0)             or (e.is_const() and c.is_const() and e.value() > c.value())
        if bad:
            self.error("E0302", f"columns {s}..{e} are out of range for {t.shape}", call, got=t.shape,
                       fix="0 <= start < end <= number of columns")
            return UNKNOWN
        return TensorT(t.dtype, (t.dims[0], w))

    def bi_take(self, name, call, a):
        t, idx = self.tensor(a, "x", name), self.tensor(a, "idx", name)
        if t is None or idx is None:
            return UNKNOWN
        if not t.dims:
            self.error("E0302", "`take` needs rank >= 1", a["x"][0], got=t.shape)
            return UNKNOWN
        if idx.dtype != "i64" or len(idx.dims) != 1:
            self.error("E0303", "`take` needs row indices Tensor[i64, M]", a["idx"][0], expected="Tensor[i64, M]",
                       got=str(idx))
            return UNKNOWN
        return TensorT(t.dtype, (idx.dims[0],) + t.dims[1:])

    def bi_select(self, name, call, a):
        t, m = self.tensor(a, "x", name), self.tensor(a, "mask", name)
        if t is None or m is None:
            return UNKNOWN
        if not t.dims:
            self.error("E0302", "`select` needs rank >= 1", a["x"][0], got=t.shape)
            return UNKNOWN
        if m.dtype != "bool" or len(m.dims) != 1:
            self.error("E0303", "`select` needs a row mask Tensor[bool, R] (a comparison like `folds != k`)",
                       a["mask"][0], expected="Tensor[bool, R]", got=str(m))
            return UNKNOWN
        if not compatible(TensorT("bool", (t.dims[0],)), m) and not (
                str(t.dims[0]).startswith("?") or str(m.dims[0]).startswith("?")):
            self.error("E0301", f"the mask has {m.dims[0]} rows but x has {t.dims[0]}", a["mask"][0],
                       expected=f"Tensor[bool, {t.dims[0]}]", got=str(m))
            return UNKNOWN
        key = (self.cur.name if self.cur is not None else None, expr_key(a["mask"][0]), str(t.dims[0]))
        if key not in self.select_dims:
            self.select_dims[key] = self.fresh()
        return TensorT(t.dtype, (self.select_dims[key],) + t.dims[1:])

    def bi_arange(self, name, call, a):
        if not self.prim(a, "n", name, INT):
            return UNKNOWN
        d = self.dim_of_expr(a["n"][0])
        return TensorT("i64", (d if d is not None else self.fresh(),))

    def bi_randperm(self, name, call, a):
        if not (self.prim(a, "n", name, INT) and self.prim(a, "seed", name, INT)):
            return UNKNOWN
        d = self.dim_of_expr(a["n"][0])
        return TensorT("i64", (d if d is not None else self.fresh(),))

    def bi_read_csv(self, name, call, a):
        if not self.prim(a, "path", name, STR):
            return UNKNOWN
        if "cols" not in a:          # the column count comes from the file: a size known only at run time
            if "header" in a and not self.prim(a, "header", name, BOOL):
                return UNKNOWN
            return ResultT(TensorT("f32", (self.fresh(), Dim.sym("?"))), STR)
        ce, ct = a["cols"]
        k = self.dim_of_expr(ce) if ct == INT else None     # a literal, or an Int parameter / let (a dim)
        if k is None:
            self.error("E0201", "`cols` of `read_csv` must be an Int known statically: a literal, an Int parameter "
                       "or an immutable Int", ce, fix="cols=9")
            return UNKNOWN
        if k.is_const() and k.value() < 1:
            self.error("E0201", "`cols` must be >= 1", ce)
            return UNKNOWN
        if "header" in a and not self.prim(a, "header", name, BOOL):
            return UNKNOWN
        return ResultT(TensorT("f32", (self.fresh(), k)), STR)

    def check_slice(self, e: A.Slice) -> Ty:
        t = self.check_expr(e.obj)
        bounds = []
        for b in (e.start, e.end):
            bt = self.check_expr(b, INT)
            if bt is not UNKNOWN and bt != INT:
                self.error("E0201", "slice bounds must be Int", b, expected="Int", got=str(bt), fix=conv_fix(INT, bt, b))
                return UNKNOWN
            bounds.append(self.dim_of_expr(b))
        if t is UNKNOWN:
            return UNKNOWN
        if isinstance(t, ListT):           # history[1..len(history)]
            return t
        if not isinstance(t, TensorT) or not t.dims:
            self.error("E0201", f"only tensors of rank >= 1 can be sliced, got {t}", e.obj)
            return UNKNOWN
        s, en = bounds
        n = en - s if s is not None and en is not None else self.fresh()
        if n.is_const() and n.value() <= 0:
            self.error("E0301", f"empty slice: {src_of(e.start)}..{src_of(e.end)} has length {n}", e)
            return UNKNOWN
        d0 = t.dims[0]
        if en is not None and en.is_const() and d0.is_const() and en.value() > d0.value():
            self.error("E0301", f"slice end {en} is past dim 0 of size {d0}", e.end, expected=f"<= {d0}", got=str(en))
            return UNKNOWN
        return TensorT(t.dtype, (n,) + t.dims[1:])

    def check_index(self, e: A.Index) -> Ty:
        t = self.check_expr(e.obj)
        if isinstance(t, ListT):
            if len(e.parts) == 1 and e.parts[0][0] == "from":       # history[1:]
                self.check_expr(e.parts[0][1], INT)
                return t
            if len(e.parts) != 1 or e.parts[0][0] != "at":
                self.error("E0302", "a List takes one index: xs[i] (or a slice xs[a..b])", e)
                return UNKNOWN
            it = self.check_expr(e.parts[0][1], INT)
            if it is not UNKNOWN and it != INT:
                self.error("E0201", "a List index must be an Int", e.parts[0][1], expected="Int", got=str(it),
                           fix=conv_fix(INT, it, e.parts[0][1]))
            return t.elem
        if len(e.parts) == 1 and e.parts[0][0] == "at":
            it = self.check_expr(e.parts[0][1])
            if isinstance(it, TensorT):          # x[idx] with an index tensor: rows by index (PyTorch spelling of take)
                e.take = True
                if t is UNKNOWN:
                    return UNKNOWN
                if not isinstance(t, TensorT) or not t.dims:
                    self.error("E0302", f"rows by index need a tensor of rank >= 1, got {t}", e)
                    return UNKNOWN
                if it.dtype != "i64" or len(it.dims) != 1:
                    self.error("E0303", "x[idx] needs row indices Tensor[i64, M]", e.parts[0][1],
                               expected="Tensor[i64, M]", got=str(it))
                    return UNKNOWN
                return TensorT(t.dtype, (it.dims[0],) + t.dims[1:])
        vals = []
        for part in e.parts:
            ds = []
            for b in part[1:]:
                bt = self.check_expr(b, INT)
                if bt is not UNKNOWN and bt != INT:
                    self.error("E0201", "indices and slice bounds must be Int", b, expected="Int", got=str(bt),
                               fix=conv_fix(INT, bt, b))
                    return UNKNOWN
                ds.append(self.dim_of_expr(b))
            vals.append(ds)
        if t is UNKNOWN:
            return UNKNOWN
        if not isinstance(t, TensorT) or len(e.parts) > len(t.dims):
            self.error("E0302", f"{len(e.parts)} indices for {t}", e, got=getattr(t, "shape", str(t)),
                       fix="one part per leading dim: `..` (all), `a..b` (a slice) or `i` (one index, drops the dim)")
            return UNKNOWN
        dims = []
        for k, (part, ds, d) in enumerate(zip(e.parts, vals, t.dims)):
            if part[0] == "all":
                dims.append(d)
            elif part[0] == "range":
                s, en = ds
                n = en - s if s is not None and en is not None else self.fresh()
                if n.is_const() and n.value() <= 0:
                    self.error("E0301", f"empty slice on dim {k}: length {n}", e)
                    return UNKNOWN
                if en is not None and en.is_const() and d.is_const() and en.value() > d.value():
                    self.error("E0301", f"slice end {en} is past dim {k} of size {d}", part[2], expected=f"<= {d}", got=str(en))
                    return UNKNOWN
                dims.append(n)
            elif part[0] == "from":
                (s,) = ds
                n = d - s if s is not None else self.fresh()
                if n.is_const() and n.value() <= 0:
                    self.error("E0301", f"empty slice on dim {k}: {s}: of a dim of size {d}", e)
                    return UNKNOWN
                dims.append(n)
            else:
                (i,) = ds
                if i is not None and i.is_const() and (i.value() < 0 or (d.is_const() and i.value() >= d.value())):
                    self.error("E0301", f"index {i} is out of range for dim {k} of size {d}", part[1],
                               expected=f"0 <= i < {d}", got=str(i))
                    return UNKNOWN
        return TensorT(t.dtype, tuple(dims) + t.dims[len(e.parts):])

    # ---- operators
    def check_binary(self, e: A.Binary) -> Ty:
        op = e.op
        lt, rt = self.check_expr(e.left), self.check_expr(e.right)
        if lt is UNKNOWN or rt is UNKNOWN:
            return UNKNOWN
        if op in ("and", "or"):
            for side, t in ((e.left, lt), (e.right, rt)):
                if t != BOOL:
                    self.error("E0201", f"`{op}` needs Bool, got {t}", side, expected="Bool", got=str(t))
            return BOOL
        if isinstance(lt, TensorT) or isinstance(rt, TensorT):
            return self.tensor_binop(e, lt, rt)
        if op == "@":
            self.error("E0201", "`@` needs two tensors", e, got=f"{lt} @ {rt}")
            return UNKNOWN
        if op in ("==", "!="):
            if lt != rt or lt not in (INT, FLOAT, BOOL, STR):
                self.error("E0201", f"cannot compare {lt} with {rt}", e, fix=conv_fix(lt, rt, e.right))
            return BOOL
        if op in ("<", "<=", ">", ">="):
            if lt != rt or lt not in (INT, FLOAT, STR):
                self.error("E0201", f"cannot order {lt} and {rt}", e, fix=conv_fix(lt, rt, e.right))
            return BOOL
        if op == "+" and lt == STR and rt == STR:
            return STR
        if lt == rt and lt in (INT, FLOAT):
            return lt
        if (lt, rt) in ((INT, FLOAT), (FLOAT, INT)):
            side = e.left if lt == INT else e.right
            self.error("E0201", f"`{op}` between Int and Float: no implicit conversion", side,
                       expected="Float", got="Int", fix=conv_fix(FLOAT, INT, side))
            return FLOAT
        self.error("E0201", f"`{op}` is not defined for {lt} and {rt}", e,
                   fix="use str(x) to build strings" if STR in (lt, rt) else None)
        return UNKNOWN

    def tensor_binop(self, e, lt, rt) -> Ty:
        op = e.op
        if op == "@":
            if not (isinstance(lt, TensorT) and isinstance(rt, TensorT)):
                self.error("E0201", "`@` needs two tensors", e, got=f"{lt} @ {rt}")
                return UNKNOWN
            return self.matmul(e, lt, rt)
        if isinstance(lt, TensorT) and isinstance(rt, TensorT):
            if lt.dtype != rt.dtype:
                self.error("E0303", f"dtype mismatch: {lt.dtype} {op} {rt.dtype}", e,
                           expected=lt.dtype, got=rt.dtype, fix=f"cast({src_of(e.right)}, {lt.dtype})")
                return UNKNOWN
            dims = self.broadcast(e, lt, rt)
            if dims is None:
                return UNKNOWN
            dtype = lt.dtype
        else:
            t, s, snode = (lt, rt, e.right) if isinstance(lt, TensorT) else (rt, lt, e.left)
            if s == FLOAT and t.dtype not in FLOAT_DTYPES:
                self.error("E0303", f"Float scalar with a {t.dtype} tensor", snode, expected=t.dtype, got="Float",
                           fix="cast the tensor to f32 first")
                return UNKNOWN
            if s not in (INT, FLOAT):
                self.error("E0201", f"`{op}` is not defined for {lt} and {rt}", e)
                return UNKNOWN
            dims, dtype = t.dims, t.dtype
        if op in ("and", "or"):
            return UNKNOWN
        if op in ("==", "!=", "<", "<=", ">", ">="):
            return TensorT("bool", dims)
        return TensorT(dtype, dims)

    def broadcast(self, e, lt: TensorT, rt: TensorT):
        a, b, out = lt.dims, rt.dims, []
        # dims each side gets stretched to: from a size-1 axis, or from an axis it does not have (rank lift)
        stretched = {"l": [], "r": []}
        lifted = {"l": [], "r": []}
        for i in range(1, max(len(a), len(b)) + 1):
            da = a[-i] if i <= len(a) else None
            db = b[-i] if i <= len(b) else None
            if da is None or db is None:
                out.append(db if da is None else da)
                lifted["l" if da is None else "r"].append(db if da is None else da)
            elif da == db or db == ONE:
                out.append(da)
                if db == ONE and da != ONE:
                    stretched["r"].append(da)
            elif da == ONE:
                out.append(db)
                stretched["l"].append(db)
            elif any(wild(x) for x in da.symbols() | db.symbols()):     # `?` (or `? - 1`): known only at run time
                out.append(db if any(wild(x) for x in da.symbols()) else da)
            else:
                self.error("E0301", f"cannot broadcast {lt.shape} {e.op} {rt.shape} (dim {da} vs {db})", e,
                           expected=lt.shape, got=rt.shape)
                return None
        # [N, 1] op [N] -> [N, N]: the lower-rank side is lifted along N while the other side is stretched
        # along N. Almost always a shape bug (a target or label vector against a column of predictions).
        for low, other in (("l", "r"), ("r", "l")):
            same = [d for d in lifted[low] if d in stretched[other] and d != ONE]
            if same:
                low_t, other_t = (lt, rt) if low == "l" else (rt, lt)
                low_src = src_of(e.left if low == "l" else e.right)
                res = "[" + ", ".join(str(d) for d in reversed(out)) + "]"
                pair = "[" + ", ".join(["1"] * (len(other_t.dims) - len(low_t.dims)) + [str(d) for d in low_t.dims]) + "]"
                self.error("E0306", f"`{e.op}` broadcasts {lt.shape} and {rt.shape} to {res}: "
                           f"{low_t.shape} is lifted to rank {len(other_t.dims)} along {same[0]}", e,
                           expected=other_t.shape, got=low_t.shape,
                           fix=f"elementwise: reshape({low_src}, {other_t.shape}); intended pairwise {res}: "
                               f"reshape({low_src}, {pair})")
                return None
        return tuple(reversed(out))

    def matmul(self, e, lt: TensorT, rt: TensorT) -> Ty:
        if lt.dtype != rt.dtype:
            self.error("E0303", f"dtype mismatch: {lt.dtype} @ {rt.dtype}", e, expected=lt.dtype, got=rt.dtype,
                       fix=f"cast({src_of(e.right)}, {lt.dtype})")
            return UNKNOWN
        if len(lt.dims) < 2 or len(rt.dims) < 2:
            self.error("E0302", "`@` needs rank >= 2 on both sides", e, got=f"{lt.shape} @ {rt.shape}")
            return UNKNOWN
        if lt.dims[-1] != rt.dims[-2]:
            fix = None
            if lt.dims[-1] == rt.dims[-1]:
                fix = f"transpose the right side: transpose({src_of(e.right)}, -1, -2)"
            self.error("E0301", f"matmul inner dims differ ({lt.dims[-1]} vs {rt.dims[-2]})", e,
                       expected=f"{lt.shape} @ [{lt.dims[-1]}, ...]", got=f"{lt.shape} @ {rt.shape}", fix=fix)
            return UNKNOWN
        batch = lt.dims[:-2]
        if len(rt.dims) > 2 and rt.dims[:-2] != batch:
            self.error("E0301", "matmul batch dims differ", e, expected=shape_str(batch), got=shape_str(rt.dims[:-2]))
            return UNKNOWN
        out = TensorT(lt.dtype, batch + (lt.dims[-2], rt.dims[-1]))
        self.work[id(e)] = ("matmul", per_row(out.dims[1:]) * per_row(lt.dims[-1:]))
        return out

    def check_unary(self, e: A.Unary) -> Ty:
        t = self.check_expr(e.operand)
        if t is UNKNOWN:
            return UNKNOWN
        if e.op == "not":
            if t != BOOL:
                self.error("E0201", f"`not` needs Bool, got {t}", e.operand)
            return BOOL
        if t in (INT, FLOAT) or (isinstance(t, TensorT) and t.dtype != "bool"):
            return t
        self.error("E0201", f"cannot negate {t}", e.operand)
        return UNKNOWN

    # ---- control flow
    def join(self, node, what: str, types: list, expected) -> Ty:
        if expected == UNIT:
            return UNIT
        live = [t for t in types if t is not NEVER]
        if not live:
            return NEVER
        out = live[0]
        for t in live[1:]:
            if not compatible(out, t):
                self.error("E0201", f"{what} have different types: {out} and {t}", node,
                           expected=str(out), got=str(t))
                return UNKNOWN
            out = merge(out, t)
        return out

    def check_if(self, e: A.If, expected) -> Ty:
        c = self.check_expr(e.cond, BOOL)
        if not compatible(BOOL, c):
            self.error("E0201", f"`if` condition must be Bool, got {c}", e.cond, expected="Bool", got=str(c))
        then_t = self.check_block(e.then, expected)
        if e.els is None:
            return UNIT
        els_t = self.check_expr(e.els, expected) if isinstance(e.els, A.If) else self.check_block(e.els, expected)
        return self.join(e, "if/else branches", [then_t, els_t], expected)

    def check_match(self, e: A.Match, expected) -> Ty:
        st = self.check_expr(e.subject)
        if st is not UNKNOWN and not isinstance(st, ResultT):
            self.error("E0201", f"`match` works on Result, got {st}", e.subject)
            st = UNKNOWN
        seen, types = set(), []
        for arm in e.arms:
            if arm.kind in seen or "_" in seen:
                self.error("E0102", f"unreachable arm `{arm.kind}`", arm)
            seen.add(arm.kind)
            self.scopes.append({})
            if arm.bind is not None:
                bt = UNKNOWN if st is UNKNOWN else (st.ok if arm.kind == "ok" else st.err)
                self.declare(arm.bind, bt, False, arm)
            if isinstance(arm.body, A.Block):
                types.append(self.check_block(arm.body, expected))
            else:
                types.append(self.check_expr(arm.body, expected))
            self.scopes.pop()
        if "_" not in seen and not {"ok", "err"} <= seen:
            missing = "err(e)" if "ok" in seen else "ok(v)"
            self.error("E0501", f"match is not exhaustive: missing `{missing}`", e,
                       fix=f"add an arm: {missing} => ...")
        return self.join(e, "match arms", types, expected)

    def check_try(self, e: A.Try) -> Ty:
        t = self.check_expr(e.expr)
        if t is UNKNOWN:
            return UNKNOWN
        if not isinstance(t, ResultT):
            self.error("E0201", f"`?` needs a Result, got {t}", e)
            return UNKNOWN
        ret = self.cur.ret
        if self.cur.infer:
            if self.try_err is None or self.try_err is UNKNOWN:
                self.try_err = t.err
            elif not compatible(self.try_err, t.err):
                self.error("E0201", f"`?` propagates {t.err}, but an earlier `?` in fn `{self.cur.name}` propagates {self.try_err}", e,
                           expected=str(self.try_err), got=str(t.err))
            self.cur.uses_try = True
            return t.ok
        if not isinstance(ret, ResultT):
            self.error("E0201", f"`?` returns the error early, so fn `{self.cur.name}` must return Result[_, {t.err}]", e,
                       got=str(ret), fix="handle it with match instead: match x { ok(v) => ..., err(e) => ... }")
            return t.ok
        if not compatible(ret.err, t.err):
            self.error("E0201", f"`?` propagates {t.err}, but fn `{self.cur.name}` returns errors of type {ret.err}", e,
                       expected=str(ret.err), got=str(t.err))
        self.cur.uses_try = True
        return t.ok


BI_GROUPS = {
    "relu": "elementwise", "gelu": "elementwise", "sigmoid": "elementwise", "tanh": "elementwise",
    "exp": "elementwise", "log": "elementwise", "sqrt": "elementwise", "abs": "elementwise", "round": "elementwise", "softmax": "elementwise", "log_softmax": "elementwise",
    "sum": "reduce", "mean": "reduce", "std": "reduce", "argmax": "reduce", "max": "reduce", "min": "reduce",
    "randn": "creation", "randint": "creation", "zeros": "creation", "ones": "creation",
    "cross_entropy": "classify", "accuracy": "classify",
    "sgd": "optim", "adam": "optim",
    "str": "convert", "int": "convert", "float": "convert",
    "http_get": "io", "read_file": "io", "write_file": "io",
}


def check(prog: A.Program) -> tuple[Checker, list[Diag]]:
    c = Checker(prog)
    return c, c.check()


def body_names(node) -> set:
    """Every name written in a function body (variables, loop names): a caller's dim must not clash with them."""
    out, todo = set(), [node]
    while todo:
        n = todo.pop()
        if isinstance(n, list):
            todo.extend(n)
        elif isinstance(n, A.Node):
            for k, v in vars(n).items():
                if k in ("name", "names", "target") and isinstance(v, str):
                    out.add(v)
                elif isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v):
                    out.update(v)
                elif isinstance(v, (A.Node, list)):
                    todo.append(v)
    return out
