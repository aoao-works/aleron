"""Static checker: types, shapes, dtypes, effects, exhaustiveness.

Every error is a Diag with a stable code. After an error the offending
expression gets UNKNOWN, which is compatible with everything, so one mistake
does not cascade into many.
"""
from __future__ import annotations

import builtins
import collections
import copy
import difflib
import re
from .record import dataclass, field

from . import ast as A
from .ast import expr_key, src_of
from .builtins import BUILTINS, EFFECTS, LAYERS, layer_params
from .diagnostics import Diag, show_line, split_line
from . import prelude, pylib, torchops
from .guard import static_path
from .parser import python_call
from .lift import walk
from .scopes import REBOUND
from .dims import ONE, Dim, product, shape_str
from .types import (BOOL, DTYPES, FLOAT, FLOAT_DTYPES, INT, NEVER, PRIMS, STR, UNIT, UNKNOWN, ApiT, DictT, DTypeT,
                    EnumT, StructT, LayerT, ListT, ModelT, OptimT, Prim, ResultT, ShapeT, TensorT, TupleT, Ty, wild, compatible, merge, subst_ty,
                    ty_syms)


@dataclass
class Var:
    ty: Ty
    mutable: bool
    dim: Dim | None = None  # an immutable Int is usable as a dimension (its value never changes)
    annot: Ty | None = None  # a `var`'s declared type: its `?` dims may change on assignment (a growing history)
    fields: dict | None = None  # a struct variable: the type each field was read as (`?` dims fixed per value)
    any: bool = False       # values of more than one type
    named: dict | None = None   # a struct variable: its `?N` run-time sizes, shared by every field that names them


def unsettled(t: Ty) -> bool:
    """Is some part of this type not known yet (`[]`, `{}`, a name that a branch will set)?"""
    if isinstance(t, ListT):
        return unsettled(t.elem)
    if isinstance(t, DictT):
        return unsettled(t.key) or unsettled(t.val)
    if isinstance(t, TupleT):
        return any(unsettled(x) for x in t.items)
    return t is UNKNOWN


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
    outs: dict = field(default_factory=dict)       # the same -> the types its `inout` params end with
    out: dict = field(default_factory=dict)        # ... of the check made last
    clones: dict = field(default_factory=dict)     # kinds of arguments -> the FnSig compiled for them (see check_instance)
    pristine: object = None                        # the body before any check, to copy for a clone
    recursive: bool = False     # called while its own body is being checked
    running: set = field(default_factory=set)      # the instances being checked now
    busy: list = field(default_factory=list)       # the same, over all its clones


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
    m = difflib.get_close_matches(name, [o for o in options if o], n=1, cutoff=0.6)
    return m[0] if m else None


def host_of(url: str) -> str | None:
    from urllib.parse import urlparse
    try:
        return urlparse(url).hostname
    except ValueError:
        return None


def orderable(t) -> bool:
    if isinstance(t, (TupleT, ListT)):
        return all(orderable(x) for x in (t.items if isinstance(t, TupleT) else (t.elem,)))
    return t is UNKNOWN or t in (INT, FLOAT, STR, BOOL)


def always_calls(x, name: str) -> bool:
    """Is a call of `name` reached whatever the conditions are? (not one in a branch, a loop or a lambda)"""
    if isinstance(x, (list, tuple)):
        return any(always_calls(n, name) for n in x)
    if isinstance(x, A.Block):
        for s in x.stmts:
            if always_calls(s, name):
                return True
            if not isinstance(s, A.Return) and any(isinstance(n, A.Return) for n in pylib.nodes(s)):
                return False        # `if n == 0: return 0` before it
        return False
    if isinstance(x, A.If):
        return always_calls(x.cond, name)
    if not isinstance(x, A.Node) or isinstance(x, BRANCHES) or isinstance(x, A.Binary) and x.op in ("and", "or"):
        return False
    return (isinstance(x, A.Call) and isinstance(x.func, A.Name) and x.func.name == name
            or always_calls(list(vars(x).values()), name))


# the Python types whose methods a value may be asked for
PYTHON_TYPES = {"Str": (str,), "Int": (int,), "Float": (float,), "ListT": (list, collections.deque, tuple),
                "DictT": (dict, set, collections.Counter, collections.OrderedDict), "TupleT": (tuple,)}
TENSOR_CASTS = {"float": "f32", "double": "f64", "long": "i64", "int": "i32", "bool": "bool"}
BRANCHES = tuple(getattr(A, n) for n in ("While", "For", "Match", "Lambda", "Attempt", "ListComp") if hasattr(A, n))


def mixes(a, b) -> bool:
    """Values of two kinds on purpose (a number and a list, a row and None), not a number and its text."""
    return not (a in (INT, FLOAT, BOOL, STR) and b in (INT, FLOAT, BOOL, STR))


def loosen(a, b):
    """The type of what is an `a` or a `b`, two tuples of one length: unknown where they differ."""
    return TupleT(tuple(merge(x, y) if compatible(x, y) else UNKNOWN for x, y in zip(a.items, b.items)))


def key_type(t) -> bool:
    """May a value of this type be a Dict's key? (a tuple: `seen[(x, y)] = True`)"""
    return t in (INT, STR, BOOL, FLOAT) or isinstance(t, TupleT) and all(key_type(i) or i is UNKNOWN for i in t.items) \
        or isinstance(t, ListT)          # (a tuple made by `tuple(xs)`)


def url_host(e) -> str | None:
    """The host of a URL that starts with a literal `http://host/...`: what follows the host cannot change it."""
    while isinstance(e, A.Binary) and e.op == "+":
        e = e.left
        if isinstance(e, A.StrLit) and not re.match(r"https?://[\w.:-]+[/?#]", e.value):
            return None
    return host_of(e.value) if isinstance(e, A.StrLit) else None


def asdim(a) -> Dim:
    """A layer size: an int, or a Dim over a model's parameters (substituted per model value)."""
    return a if isinstance(a, Dim) else Dim.const(a)


def kind_of(t: Ty) -> str:
    """What the generated code depends on: a type without its shapes."""
    if isinstance(t, TensorT):
        return "Tensor"
    if isinstance(t, ModelT):
        return t.name
    if isinstance(t, (ListT, DictT, ResultT, TupleT)):
        parts = {"ListT": ("elem",), "DictT": ("key", "val"), "ResultT": ("ok", "err")}.get(type(t).__name__)
        inner = [getattr(t, p) for p in parts] if parts else t.items
        return f"{type(t).__name__}[{', '.join(kind_of(x) for x in inner)}]"
    return str(t)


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


def widest(a: Ty, b: Ty) -> Ty | None:
    """The type that takes both an `a` and a `b` when an Int may become a Float; None: they are the same or differ
    in something else."""
    if (a, b) in ((INT, FLOAT), (FLOAT, INT)):
        return FLOAT
    if isinstance(a, TupleT) and isinstance(b, TupleT) and len(a.items) == len(b.items) and a != b:
        items = [x if x == y else widest(x, y) for x, y in zip(a.items, b.items)]
        return TupleT(tuple(items)) if None not in items else None
    return None


def plain(t) -> bool:
    """Values of this type can be compared with ==: no tensors, models or Results inside."""
    if isinstance(t, (ListT, DictT)):
        return all(x is UNKNOWN or plain(x) for x in ((t.elem,) if isinstance(t, ListT) else (t.key, t.val)))
    if isinstance(t, TupleT):
        return all(plain(x) for x in t.items)
    return t in (INT, FLOAT, BOOL, STR) or isinstance(t, (StructT, EnumT))


def per_row(dims) -> int:
    """Product of the dims known statically (a symbolic dim counts as 1): work per example."""
    n = 1
    for d in dims:
        if d.is_const():
            n *= max(d.value(), 1)
    return n



def promoted(a: str, b: str) -> str:
    """The dtype of `a op b` as PyTorch gives it: floats over ints over bool, the wider of two of a kind."""
    order = ("bool", "i32", "i64", "f32", "f64")
    return max(a, b, key=lambda d: order.index(d) if d in order else -1)

class Checker:
    def __init__(self, prog: A.Program, known: dict | None = None):
        self.known = known or {}        # class -> {field: what it holds}, from an earlier check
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
        self.in_comp = False
        self.beyond: list = []        # see unknown_python
        self.pieces: dict = {}        # the sizes of slices whose ends are known only when the program runs
        self.vague: list = []         # calls of a method of a value of unknown type
        self.has_none = any(isinstance(n, (A.NoneLit, A.IsNone)) or isinstance(n, A.Name) and n.name.startswith("re_")
                            for n in pylib.nodes(prog.items))
        self.now = None                 # the builtin call being checked
        self.rets: list = []            # (type, node) of every `return` in a fn without a return type
        self.bindings: list = []        # (fn, line, name, type) of every local: `aleron check --types`
        self.checked: list = []         # (fn, argument types or None) in the order their checks began
        self.inst: tuple | None = None  # (fn, call line) while checking a fn with untyped params for one call
        self.try_err = None             # error type propagated by `?` in a fn without a return type
        self.pyfiles: dict = {}         # extern Python file -> parsed module (None if unreadable)
        self.model_args: dict = {}      # model -> its Int parameters (`model Bag(vocab: Int)`)
        self.cur_model_params: set = set()   # while resolving a model: names usable as sizes
        self.struct_defs: dict = {}     # name -> StructDef
        self.struct_fields: dict = {}   # name -> {field: Ty}
        self.enum_defs: dict = {}       # name -> EnumDef
        self.enum_variants: dict = {}   # enum -> {variant: [Ty]}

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

    def error(self, code, msg, node, expected=None, got=None, fix=None, python=False):
        """`python`: Python allows this, so in its spelling the program is checked and run as Python (plain.py)."""
        if python and self.py:
            self.unknown_python(node)
        msg = re.sub(r"(\w)#\d+`", r"\1`", msg)        # `ratio#2`, a copy of `ratio` for other argument types
        msg, fix = msg.replace(REBOUND, ""), fix and fix.replace(REBOUND, "")
        own = re.compile(r"\b_t\d+_([A-Za-z]\w*)")     # `_t1_w`, the variable of a `for w in` where `w` exists already
        msg, fix = own.sub(r"\1", msg), fix and own.sub(r"\1", fix)
        if self.inst is not None:     # inside a per-call check: report each spot once, saying which call
            if any(d.code == code and d.line == node.line and d.col == node.col for d in self.diags):
                return
            name, line = self.inst
            msg = f"{msg} (in `{name}` called at line {line % 1_000_000})"
        if any(d.code == code and d.line == node.line and d.col == node.col and d.msg == msg for d in self.diags):
            return
        self.diags.append(Diag(code, msg, node.line, node.col, expected, got, fix))

    def unknown_python(self, node) -> None:
        """Something of Python that Aleron has not: the program is checked and run as Python (plain.py)."""
        if not self.beyond:
            self.beyond.append(Diag("E0001", "", node.line, node.col))

    def global_kind(self, name: str) -> str | None:
        if name in self.consts:
            return "constant"
        if name in self.fn_defs:
            return "function"
        if name in self.model_defs:
            return "model"
        if name in self.struct_defs:
            return "struct"
        if name in self.enum_defs:
            return "enum"
        if name in self.apis:
            return "api"
        # a program without models may name a fn `step` or `take`: the fn is meant wherever the name is called
        if name in BUILTINS and (name in CORE_BUILTINS or any(isinstance(it, A.ModelDef) for it in self.prog.items)):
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
            if isinstance(item, (A.StructDef, A.EnumDef)):
                what = "struct" if isinstance(item, A.StructDef) else "enum"
                if (self.global_kind(item.name) or item.name in LAYERS or item.name in PRIMS
                        or item.name in RESERVED_TYPES):
                    self.error("E0102", f"`{item.name}` is already defined; pick another {what} name", item)
                elif what == "struct":
                    self.struct_defs[item.name] = item
                else:
                    self.enum_defs[item.name] = item
        self.resolve_user_types()
        for item in self.prog.items:
            if isinstance(item, A.FnDef):
                kind = self.global_kind(item.name)
                mine = kind == "builtin" and getattr(item, "py", False) and item.name not in PYTHON_NAMES
                if kind and not mine:          # (a Python program may have its own `push` or `items`)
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
            sig = self.fns[name]
            if sig.state != "done" and not sig.untyped:
                if sig.infer:
                    self.infer_ret(sig, sig.node)
                else:
                    self.check_fn(sig)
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
            names = [n.name] if isinstance(n, A.Let) else n.names if isinstance(n, A.LetTuple) and not getattr(n, "pattern", False) else []
            for name in names:
                if name not in reads and not name.startswith("_"):
                    near = suggest(name, reads - {name}) if getattr(n, "bare", False) else None
                    self.error("W0108", f"`{name}` is never used", n,
                               fix=f"did you mean `{near}`? This line makes a new variable `{name}`" if near else
                               f"a value computed and never used is often a bug: use it where it was meant to go "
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
        self.const_py = getattr(c, "py", False)        # X = 2 * 0.5 (not `const X = ...`): as in Python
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
            if {l[0], r[0]} == {INT, FLOAT} and self.const_py:
                l, r = (FLOAT, float(l[1])), (FLOAT, float(r[1]))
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
                if f.has_parens and (f.args or f.kwargs):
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
        name, args = PY_TYPES.get(t.name, t.name), t.args
        if name in PRIMS:
            if args:
                self.error("E0201", f"`{name}` takes no type arguments", t)
            return PRIMS[name]
        if name == "Result":
            if len(args) != 2:
                self.error("E0201", "Result takes two type arguments", t, fix="Result[T, E]")
                return UNKNOWN
            return ResultT(self.resolve_type(args[0]), self.resolve_type(args[1]))
        if name in ("List", "Dict") and not args and t.name in ("list", "dict"):      # x: list = []
            return ListT(UNKNOWN) if name == "List" else DictT(UNKNOWN, UNKNOWN)
        if t.name in ("set", "Any", "object"):
            return UNKNOWN if t.name != "set" else DictT(UNKNOWN, BOOL)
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
        if name == "Dict":
            if len(args) != 2:
                self.error("E0201", "Dict takes two type arguments", t, fix="Dict[Str, Int]")
                return UNKNOWN
            k, v = self.resolve_type(args[0]), self.resolve_type(args[1])
            if not key_type(k) and k is not UNKNOWN:
                self.error("E0201", f"Dict keys must be Int, Str or Bool, not {k}", args[0], fix="Dict[Str, Int]")
                return UNKNOWN
            return DictT(k, v)
        if name in self.model_defs:
            return ModelT(name)
        if name in self.struct_defs:
            return StructT(name)
        if name in self.enum_defs:
            return EnumT(name)
        s = suggest(name, list(PRIMS) + ["Tensor", "Result", "Optim", "List", "Dict"] + list(self.model_defs)
                    + list(self.struct_defs) + list(self.enum_defs))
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
            if kind and kind != "builtin":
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

    # ---- extern "lib.py" { fn ... }: Python functions with Aleron signatures
    def extern_sig(self, fn: A.FnDef, sig: FnSig) -> None:
        """An extern fn has no body: its written signature is the whole contract. The run time checks every
        returned value against it, so the static checks of the caller stay sound."""
        sig.state, sig.infer, sig.infer_effects = "done", False, False
        if fn.ret is None:
            sig.ret = UNIT
        if fn.effects is None:
            self.error("E0404", f"extern fn `{fn.name}` must declare its effects: Aleron cannot see inside Python", fn,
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
                with open(path, encoding="utf-8-sig") as f:
                    self.pyfiles[path] = pyast.parse(f.read(), path)
            except OSError as ex:
                self.pyfiles[path] = None
                self.error("E0103", f"cannot read extern file \"{fn.extern}\" ({ex.strerror or ex})", fn,
                           fix=f"a path relative to this .ale file; looked for {path}")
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
                       f"declares {nargs}", fn, fix="make the parameter lists match; Aleron passes arguments by position")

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
        if args is None:
            self.checked.append((sig, None))
        sig.state = "busy"
        self.cur = sig
        self.used = {}
        self.loop_depth = 0
        ptys = [(n, (args or {}).get(n, UNKNOWN) if n in sig.untyped else self.instantiate(t)) for n, t in sig.params]
        # a number or string parameter may be assigned (the caller's value stays); a list may not, since in Python
        # that would change the caller's list
        own = {n for n, t in ptys if getattr(fn, "bare", False) and n in fn.written and (isinstance(t, Prim) or t is UNKNOWN)}
        inout = getattr(fn, "inout", ())
        own |= set(inout)
        self.scopes = [{n: Var(t, n in own, Dim.sym(n) if t == INT and n not in own else None) for n, t in ptys}]
        self.rets = []
        ret = sig.ret
        self.try_err = None
        if sig.infer:
            keep = {x for _, t in ptys for x in ty_syms(t)} | {n for n, t in ptys if t == INT}     # Int args: dims
            body_t = self.check_block(fn.body, None)
            py_none = getattr(fn, "py", False) and any(
                t != UNIT for t, _ in self.rets) and any(isinstance(getattr(n, "value", 0), (A.NoneLit, type(None))) for _, n in self.rets)
            if py_none and body_t == UNIT:          # it returns None in one place, so also where it just ends
                body_t = UNKNOWN
            for t, node in self.rets:
                if py_none and t == UNIT:
                    continue
                if body_t == UNIT and t != UNIT and fn.name != "main":
                    self.error("E0201", f"fn `{fn.name}` returns {t} here, but nothing when it runs past its last line",
                               node, fix="end the body with a value too")
                elif getattr(fn, "py", False) and isinstance(body_t, TupleT) and isinstance(t, TupleT) and not compatible(body_t, t) \
                        and any(isinstance(x, TupleT) for x in body_t.items + t.items):
                    body_t = UNKNOWN           # a tree made of tuples
                elif not compatible(body_t, t):
                    self.error("E0201", f"fn `{fn.name}` returns {t} here, but {body_t} at its end", node,
                               expected=str(body_t), got=str(t), fix=conv_fix(body_t, t, getattr(node, "value", node)), python=True)
                else:
                    body_t = merge(body_t, t)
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
        if fn.name == "main" and sig.infer and not getattr(fn, "script", False) and not (ret in (UNIT, UNKNOWN) or compatible(ResultT(UNIT, STR), ret)):
            last = fn.body.stmts[-1] if fn.body.stmts else fn.body
            self.error("E0201", f"fn `main` must end with Unit or a Result[Unit, Str], but its body ends with {ret}", last,
                       expected="Unit or Result[Unit, Str]", got=str(ret), fix="end main with ok(()) or a statement")
        self.check_effects(sig)
        sig.out = {n: self.scopes[0][n].ty for n in inout}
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
            sig.recursive = True        # its type so far: unknown on the first pass over the body, known on the next
            return True
        saved = (self.cur, self.used, self.loop_depth, self.scopes, self.try_err, self.rets)
        self.check_recursive(sig, lambda: self.check_fn(sig), lambda t: None)
        self.cur, self.used, self.loop_depth, self.scopes, self.try_err, self.rets = saved
        return True

    def check_recursive(self, sig: FnSig, check, store) -> Ty:
        """Check a body that may call itself. On the first pass such a call has an unknown type, which fits
        anything; that pass gives the type, and the next ones check the body (and what it calls) with it."""
        mark = len(self.diags)
        ret = check()
        for _ in range(3):
            if not sig.recursive:
                break
            if ret is UNKNOWN:
                if len(self.diags) == mark and not (getattr(sig.node, "py", False)
                                                      and not always_calls(sig.node.body, sig.name)):
                    self.error("E0201", f"fn `{sig.name}` always calls itself, so it can never return", sig.node,
                               fix="add a case that returns without calling it")
                break
            for s, key in self.instances_since(sig):      # checked while the type was unknown
                if key is None:
                    s.state = ""
                else:
                    s.instances.pop(key, None)
            if sig.node.ret is None:
                sig.ret = ret
            store(ret)
            sig.recursive = False
            again = check()
            if str(again) == str(ret):
                break
            ret = again
        sig.recursive = False
        return ret

    def instances_since(self, sig: FnSig) -> list:
        """What was checked while `sig` was being checked (it may have seen an unknown type for `sig`)."""
        k = next((i for i in range(len(self.checked) - 1, -1, -1) if self.checked[i][0] is sig), len(self.checked) - 1)
        out = [x for x in self.checked[k + 1:] if x[0] is not sig]
        del self.checked[k + 1:]
        return out

    def check_instance(self, sig: FnSig, args: dict, call) -> Ty | None:
        """A fn with untyped parameters is checked once per distinct set of argument types (like a template).
        The caller's dim names are kept; one that clashes with a name inside the fn is primed (`N'`)."""
        inside = sig.dim_syms | {n for n, _ in sig.params} | body_names(sig.node.body)
        clash = sorted({x for t in args.values() for x in ty_syms(t) if x in inside})
        there = {x: Dim.sym(x + "'") for x in clash}
        back = {x + "'": Dim.sym(x) for x in clash}
        args = {n: subst_ty(t, there) for n, t in args.items()} if clash else args
        key = tuple(str(args[n]) for n in sorted(args))
        origin, sig = sig, self.clone_for(sig, args)
        if key in sig.running:
            sig.recursive = True
        elif key not in sig.instances:
            if len(origin.busy) > 12 or UNKNOWN not in args.values() and len(sig.running) > 3:
                self.error("E0201", f"fn `{sig.name}` is recursive with arguments of ever new types, so its parameters need types",
                           call, fix=f"fn {sig.name}(" + ", ".join(f"{n}: <type>" for n in sorted(sig.untyped)) + ") -> <type>")
                return None
            saved = (self.cur, self.used, self.loop_depth, self.scopes, self.inst, self.try_err, self.rets)
            self.inst = (sig.name, call.line)
            origin.busy.append(key)
            sig.running.add(key)
            if sig.infer:
                sig.instances[key] = UNKNOWN

            def store(t):
                sig.instances[key] = t
            self.checked.append((sig, key))
            sig.instances[key] = self.check_recursive(sig, lambda: self.check_fn(sig, args), store)
            sig.outs[key] = {n: subst_ty(t, back) if clash else t for n, t in sig.out.items()}
            sig.running.discard(key)
            origin.busy.pop()
            self.cur, self.used, self.loop_depth, self.scopes, self.inst, self.try_err, self.rets = saved
            sig.state = "done"
        call.target = sig.name
        call.out = sig.outs.get(key, {})
        ret = sig.instances[key]
        return subst_ty(ret, back) if clash else ret

    def clone_for(self, sig: FnSig, args: dict) -> FnSig:
        """The body of a fn with untyped parameters is compiled once per kind of argument (Int, Float, Str, tensor,
        ...): `fn ratio(a, b) { a / b }` floors for Ints and divides for Floats. Shapes do not matter here."""
        import copy
        kinds = tuple(kind_of(args[n]) for n in sorted(args))
        if sig.pristine is None:
            sig.pristine = copy.deepcopy(sig.node)
            sig.clones[kinds] = sig
        if kinds not in sig.clones:
            node = copy.deepcopy(sig.pristine)
            node.name = f"{sig.name}#{len(sig.clones) + 1}"
            effects = set() if sig.infer_effects else set(sig.effects)
            sig.clones[kinds] = self.fns[node.name] = FnSig(
                node.name, sig.params, sig.ret, effects, sig.dim_syms, sig.derivable, node, infer=sig.infer,
                untyped=sig.untyped, infer_effects=sig.infer_effects)
            self.prog.items.append(node)
        return sig.clones[kinds]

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
        if kind and kind != "builtin":          # a variable may have a builtin's name: rows, size, items, step
            self.error("E0102", f"`{name}` is already a {kind}; pick another variable name", node, python=True)
        elif name in self.cur.dim_syms:
            self.error("E0102", f"`{name}` is a dim symbol of fn `{self.cur.name}`; pick another variable name", node)
        elif self.lookup(name) is not None and name != "_" and not self.in_comp:
            self.error("E0102", f"`{name}` is already defined in this function (no shadowing)", node,
                       fix=f"use a new name, or declare it with `var` and assign: {name} = ...", python=True)
        if dim is None and ty == INT and not mutable:
            dim = Dim.sym(name)
        if name != "_" and self.cur is not None:
            self.bindings.append((self.cur.name.split("#")[0], node.line, name, ty))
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
                ends = isinstance(s, (A.Return, A.Break, A.Continue)) or isinstance(s, A.Attempt) and s.ends
                ty = NEVER if last and ends else UNIT
                if not last and isinstance(s, (A.Return, A.Break, A.Continue)):
                    self.error("W0110", "the code after this line can never run", block.stmts[i + 1],
                               fix="remove it, or put the `return` / `break` / `continue` inside an `if`")
        self.scopes.pop()
        return ty

    def check_stmt(self, s) -> None:
        """One statement. `out[-1]` at the top of a loop may come before the `out.append(...)` that says what `out`
        holds: a loop that settles such a type is checked again, now knowing it."""
        if not isinstance(s, (A.For, A.While, A.ForBatch)):
            return self.check_one(s)
        for _ in range(3):
            unknown = [v for scope in self.scopes for v in scope.values() if unsettled(v.ty)]
            before = [v.ty for v in unknown]
            rets = len(self.rets)
            self.check_one(s)
            if all(str(v.ty) == str(ty) for v, ty in zip(unknown, before)):
                return
            del self.rets[rets:]
        self.check_one(s)

    def check_one(self, s) -> None:
        if isinstance(s, A.AssignAt):
            return self.check_assign_at(s)
        if isinstance(s, A.Declare):
            return self.declare(s.name, UNKNOWN, True, s)
        if isinstance(s, A.Let):
            annot = self.resolve_type(s.type) if s.type is not None else None
            if s.mutable and annot is None and self.shares() and isinstance(s.value, A.FloatLit) and s.value.value == float("inf"):
                s.value.ty = FLOAT            # best = float("inf"): the numbers it is compared with may be Ints
                self.declare(s.name, UNKNOWN, True, s)
                return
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
            if isinstance(t, StructT) and isinstance(s.value, A.Call) and getattr(s.value, "kind", None) == "struct":
                # `let s = Data(x=a, y=b)`: s.x has a's dims, so it still matches values computed from the same data
                fields = self.struct_fields.get(t.name, {})
                v = self.scopes[-1].get(s.name)
                if v is not None:
                    v.fields, v.named = {}, {}
                    for k, a in s.value.kwargs:
                        at = getattr(a, "ty", None)
                        if k in fields and at is not None and at is not UNKNOWN and compatible(fields[k], at):
                            v.fields[k] = self.fill_wild(fields[k], at)
            if s.mutable and annot is not None and s.name in self.scopes[-1]:
                self.scopes[-1][s.name].annot = annot
        elif isinstance(s, A.LetTuple):
            t = self.check_expr(s.value)
            if isinstance(t, TensorT) and self.py and len(s.names) == 2 and (two := self.extremes(s.value)) is not None:
                s.value = two
                t = self.check_expr(two)
            if isinstance(t, TensorT) and self.py and t.dims and str(t.dims[0]) == str(len(s.names)):
                self.iter_elem(s.value)
                t = TupleT((s.value.ty.elem,) * len(s.names))
            if t is UNKNOWN:
                items = [UNKNOWN] * len(s.names)
            elif isinstance(t, ListT) and isinstance(t.elem, Prim):     # name, age = line.split(","): as many items as names?
                items = [t.elem] * len(s.names)
            elif not isinstance(t, TupleT) or len(t.items) != len(s.names):
                n = len(t.items) if isinstance(t, TupleT) else 1
                self.error("E0201", f"`let ({', '.join(s.names)})` needs a tuple of {len(s.names)} items, got {t}",
                           s.value, expected=f"{len(s.names)} items", got=f"{n} item(s): {t}",
                           fix=unwrap_fix(t, s.value))
                items = [UNKNOWN] * len(s.names)
            else:
                items = list(t.items)
            made = s.value.items if isinstance(s.value, A.TupleLit) and len(s.value.items) == len(items) else [None] * len(items)
            for name, it, x in zip(s.names, items, made):
                if name != "_":
                    self.declare(name, it, False, s, self.dim_of_expr(x) if it == INT and x is not None else None)
        elif isinstance(s, A.Assign):
            v = self.lookup(s.name)
            if v is None:
                self.error("E0101", f"unknown variable `{s.name}`", s, fix=f"declare it first: var {s.name} = ...")
                self.check_expr(s.value)
                return
            if not v.mutable and not (self.shares() and getattr(s, "mutates", False)):
                self.error("E0502", f"`{s.name}` is immutable", s, fix=self.mutable_fix(s.name))
            if not self.shares() and s.name.endswith(REBOUND) and isinstance(v.ty, ListT) and getattr(s, "rebind", "=") != "=":
                self.error("E0502", f"`{s.name}` is immutable", s, fix=self.mutable_fix(s.name[:-len(REBOUND)]))
            t = self.check_expr(s.value, v.ty if v.ty is not UNKNOWN else None)
            if (isinstance(t, TensorT) and isinstance(v.ty, TensorT) and v.annot is None
                    and self.scopes[-1].get(s.name) is v and not compatible(v.ty, t)):
                v.ty = t                           # x = flatten(x): in the block that made x, a new shape is safe
                return
            if v.any:
                pass
            elif v.ty is UNKNOWN and v.mutable:      # declared by the branches that assign it
                v.ty = t
            elif self.shares() and isinstance(v.ty, TupleT) and isinstance(t, TupleT) and v.mutable and not compatible(v.ty, t) \
                    and any(isinstance(x, TupleT) for x in v.ty.items + t.items):
                v.ty = UNKNOWN                 # a tree made of tuples
                v.any = True
            elif not compatible(v.ty, t) and self.shares() and v.mutable and v.annot is None and t is not UNIT \
                    and (getattr(s, "rebind", None) == "=" or not getattr(s, "rebind", None) and not getattr(s, "mutates", False)) \
                    and (self.scopes[-1].get(s.name) is v or not (isinstance(t, TensorT) and isinstance(v.ty, TensorT))):
                if self.scopes[-1].get(s.name) is v:
                    v.ty = t                   # line = line.split(): in the block that made it, the name is simply new
                else:
                    v.ty, v.any = UNKNOWN, True     # if text.isdigit(): text = int(text)
            elif not compatible(v.ty, t) and not (v.annot is not None and compatible(v.annot, t)):
                self.error("E0201", f"cannot assign {t} to `{s.name}` of type {v.ty}", s.value,
                           expected=str(v.ty), got=str(t), fix=conv_fix(v.ty, t, s.value))
            elif isinstance(v.ty, ListT) and isinstance(t, ListT):
                v.ty = merge(v.ty, t) if v.ty.elem is not UNKNOWN else t     # h = push(h, acc): now a List[Float]
            elif isinstance(v.ty, DictT) and isinstance(t, DictT):
                v.ty = merge(t, v.ty)                                        # d = dict_put(d, k, v): now typed
            v.fields = v.named = None                                        # a new struct value: new sizes
        elif isinstance(s, A.While):
            c = self.truth(s, "cond")
            if not compatible(BOOL, c):
                self.error("E0201", f"`while` condition must be Bool, got {c}", s.cond, expected="Bool", got=str(c))
            self.endless(s)
            self.scopes.append({})
            self.loop_depth += 1
            self.check_block(s.body, UNIT)
            self.loop_depth -= 1
            self.scopes.pop()
        elif isinstance(s, A.For) and s.end is None and (not isinstance(s.start, A.ListLit) or s.names):
            elem = self.iter_elem(s.start)                   # for acc in history { ... }
            self.scopes.append({})
            self.declare_loop_vars(s, elem)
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
                               expected=str(ty), got=str(t), fix=conv_fix(ty, t, item), python=True)
            if ty is None:
                self.error("E0201", "empty `for` list", s.start, python=True)
                ty = UNKNOWN
            self.scopes.append({})
            self.declare(s.var, ty, False, s)
            self.loop_depth += 1
            self.check_block(s.body, UNIT)
            self.loop_depth -= 1
            self.scopes.pop()
        elif isinstance(s, A.For):
            for bound in (s.start, s.end) + ((s.step,) if s.step is not None else ()):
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
        elif isinstance(s, A.Attempt):
            before = self.try_err
            ways = [self.check_block(s.body, UNIT)]
            if s.els is not None:
                ways = [self.check_block(s.els, UNIT)]
            for h in s.handlers:
                self.scopes.append({})
                if h.bind:
                    self.declare(h.bind, STR, False, h)
                ways.append(self.check_block(h.body, UNIT))
                self.scopes.pop()
            ended = all(w is NEVER for w in ways)
            s.ends = s.final is not None and self.check_block(s.final, UNIT) is NEVER or ended
        elif isinstance(s, A.Raise):
            if s.msg is not None:
                self.check_expr(s.msg)
        elif isinstance(s, (A.Break, A.Continue)):
            if self.loop_depth == 0:
                self.error("E0201", f"`{'break' if isinstance(s, A.Break) else 'continue'}` outside a loop", s)
        elif isinstance(s, A.Return):
            if self.cur.infer:
                t = self.check_expr(s.value) if s.value is not None else UNIT
                self.rets.append((t, s))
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

    def shares(self) -> bool:
        """In a `def` (and the statements of a Python program) two names may be the same list, as in Python; in a
        `fn` every variable owns its value (own.py)."""
        return self.cur is not None and getattr(self.cur.node, "py", False)

    def mutable_fix(self, name: str) -> str:
        if any(n == name for n, _ in self.cur.params):
            return (f"a parameter keeps the caller's value: make a variable, `new_{name} = {name}`, change that and "
                    "return it (the caller writes `x = f(x)`)")
        if getattr(self.cur.node, "bare", False):
            return "use another variable for the new value"
        return f"declare it with `var {name} = ...`"

    def check_assign_at(self, s: A.AssignAt) -> None:
        """`xs[i] = v`, `d[k] = v`, `p.x = v`, `grid[i][j] = v`: only on a `var`."""
        v = self.lookup(s.name)
        if v is None:
            self.error("E0101", f"unknown variable `{s.name}`", s, fix=f"declare it first: var {s.name} = ...")
            self.check_expr(s.value)
            return
        place = src_of(s.target)
        if isinstance(v.ty, (TensorT, ModelT)):
            self.error("E0201", f"`{place} = ...`: a {v.ty} cannot be changed in place", s,
                       fix="compute a new tensor (concat, a mask, ...)")
            return
        if not v.mutable and not (self.shares() and isinstance(v.ty, (ListT, DictT, StructT))):
            self.error("E0502", f"`{s.name}` is immutable", s, fix=self.mutable_fix(s.name))
        obj = s.target.obj
        if isinstance(v.ty, DictT) and len(s.path) == 1 and s.path[0][0] == "at":     # d[k] = e types an empty dict
            k, want = self.check_expr(s.path[0][1]), v.ty.val if v.ty.val is not UNKNOWN else None
            obj.ty, s.target.ty = v.ty, v.ty.val
            t = self.check_expr(s.value, want)
            if k is not UNKNOWN and not key_type(k) or not compatible(v.ty.key, k):
                self.error("E0201", f"the keys of this {v.ty} are {v.ty.key}, got {k}" if v.ty.key is not UNKNOWN
                           else f"Dict keys must be Int, Str or Bool, got {k}", s.path[0][1], got=str(k))
            elif not compatible(v.ty.val, t):
                self.error("E0201", f"cannot put {t} in a {v.ty}", s.value, expected=str(v.ty.val), got=str(t),
                           fix=conv_fix(v.ty.val, t, s.value), python=True)
            else:
                v.ty = DictT(merge(v.ty.key, k), merge(v.ty.val, t))
                obj.ty, s.target.ty = v.ty, v.ty.val
            return
        want = self.check_expr(s.target)
        if want is UNKNOWN:
            self.settle(s.target, self.check_expr(s.value))
            return
        if getattr(obj, "ty", None) == STR:
            self.error("E0201", "a Str cannot be changed in place", s, fix="build a new one: str_slice, str_replace, +")
            return
        t = self.check_expr(s.value, want)
        if not compatible(want, t):
            self.error("E0201", f"cannot assign {t} to `{place}` of type {want}", s.value, expected=str(want),
                       got=str(t), fix=conv_fix(want, t, s.value), python=True)
        elif isinstance(want, TensorT):
            v.fields = v.named = None
        elif unsettled(want):
            self.settle(s.target, t)

    def settle(self, place, t: Ty) -> None:
        """The value at this place (`self.items`, `d[k][j]`) turned out to be a `t`."""
        if t is UNKNOWN or t is NEVER:
            return
        if isinstance(place, A.Name):
            v = self.lookup(place.name)
            if v is not None and unsettled(v.ty) and compatible(v.ty, t):
                v.ty = merge(v.ty, t)
        elif isinstance(place, A.Field):
            ot = getattr(place.obj, "ty", None)
            fields = self.struct_fields.get(ot.name, {}) if isinstance(ot, StructT) else {}
            old = fields.get(place.name)
            if old is not None and unsettled(old) and compatible(old, t) and getattr(self.struct_defs[ot.name], "cls", False):
                fields[place.name] = merge(old, t)
        elif isinstance(place, A.Index) and place.parts[0][0] == "at":
            ot = getattr(place.obj, "ty", None)
            if isinstance(ot, ListT):
                self.settle(place.obj, ListT(t))
            elif isinstance(ot, DictT):
                self.settle(place.obj, DictT(getattr(place.parts[0][1], "ty", UNKNOWN), t))

    def iter_elem(self, e) -> Ty:
        """What `for x in e` gives: the items of a List, the keys of a Dict, the characters of a Str."""
        t = self.check_expr(e)
        if isinstance(t, TensorT) and t.dims and self.py:             # its rows
            x = A.Call(A.Name("unbind", line=e.line, col=e.col), [copy.copy(e)], [], line=e.line, col=e.col)
            e.__class__, e.__dict__ = x.__class__, dict(vars(x))
            self.check_expr(e)
            t = e.ty = ListT(TensorT(t.dtype, t.dims[1:]))
        if isinstance(t, ListT):
            return t.elem
        if isinstance(t, DictT):
            return t.key
        if t == STR:
            return STR
        if isinstance(t, TupleT) and all(compatible(t.items[0], x) for x in t.items[1:]):
            return t.items[0]
        if t is not UNKNOWN:
            self.error("E0201", f"`for x in xs` needs a List, Dict or Str, got {t}", e, expected="List[T]", got=str(t),
                       fix=f"for i in 0..{src_of(e)} {{ ... }}" if t == INT else unwrap_fix(t, e), python=isinstance(t, StructT))
        return UNKNOWN

    def declare_loop_vars(self, s, elem: Ty) -> None:
        """The variables of `for x in xs` or `for (a, b) in pairs`."""
        if not s.names:
            self.declare(s.var, elem, False, s)
            return
        if isinstance(elem, TupleT) and len(elem.items) == len(s.names):
            items = elem.items
        elif isinstance(elem, ListT) and self.py:
            items = [elem.elem] * len(s.names)
        else:
            if elem is not UNKNOWN:
                self.error("E0201", f"`for ({', '.join(s.names)}) in ...` needs items that are tuples of {len(s.names)}, "
                           f"got {elem}", s, fix="for (i, x) in enumerate(xs), for (k, v) in items(d)")
            items = [UNKNOWN] * len(s.names)
        for n, t in zip(s.names, items):
            if n != "_":
                self.declare(n, t, False, s)

    def check_comp(self, e: A.ListComp, expected) -> Ty:
        if e.end is not None:
            for bound in (e.start, e.end) + ((e.step,) if e.step is not None else ()):
                t = self.check_expr(bound, INT)
                if not compatible(INT, t):
                    self.error("E0201", "range bounds must be Int", bound, expected="Int", got=str(t),
                               fix=conv_fix(INT, t, bound))
            elem = INT
        else:
            elem = self.iter_elem(e.start)
        self.scopes.append({})
        self.in_comp = True               # the names of `[... for x in xs]` are its own: they may repeat others
        self.declare_loop_vars(e, elem)
        self.in_comp = False
        if e.cond is not None:
            c = self.truth(e, "cond")
            if not compatible(BOOL, c):
                self.error("E0201", f"the condition of `[... if ...]` must be Bool, got {c}", e.cond, expected="Bool", got=str(c))
        t = self.check_expr(e.elt, expected.elem if isinstance(expected, ListT) and expected.elem is not UNKNOWN
                            and not e.flat else None)
        self.scopes.pop()
        return t if e.flat else ListT(t)

    def truth(self, owner, k: str) -> Ty:
        """The condition `owner.k`. A List, Dict or Str is true when it holds something (`while queue:`)."""
        e = getattr(owner, k)
        if isinstance(e, A.Binary) and e.op in ("and", "or"):
            e.cond = True
        t = self.check_expr(e, BOOL)
        if self.has_none and t != BOOL and isinstance(t, (ListT, DictT, TupleT, StructT, Prim)):
            e.truth = True                # it may be None
            return BOOL
        if isinstance(t, (ListT, DictT)) or t == STR:
            at = {"line": e.line, "col": e.col}
            size = A.Call(A.Name("len", **at), [e], [], **at)
            size.func.builtin = True
            e = A.Binary(">", size, A.Num(0, **at), **at)
            setattr(owner, k, e)
            t = self.check_expr(e, BOOL)
        elif t == INT and self.py:                    # `if n % 2:` is `if n % 2 != 0:`
            at = {"line": e.line, "col": e.col}
            e = A.Binary("!=", e, A.Num(0, **at), **at)
            setattr(owner, k, e)
            t = self.check_expr(e, BOOL)
        return t

    def endless(self, s: A.While) -> None:
        """W0109: nothing in the body can change the condition, and nothing leaves the loop."""
        names, calls, writes, leaves = set(), False, set(), False
        todo = [s.cond]
        while todo:
            n = todo.pop()
            if isinstance(n, (list, tuple)):
                todo.extend(n)
            elif isinstance(n, A.Node):
                if isinstance(n, A.Name):
                    names.add(n.name)
                if isinstance(n, A.Call) and isinstance(n.func, A.Name) and (n.func.name in self.fn_defs or n.func.name in (
                        "read_file", "http_get", "read_csv")):
                    calls = True
                todo.extend(v for k, v in vars(n).items() if k not in ("ty", "bound", "ordered", "func"))

        def walk(n, depth):
            nonlocal leaves
            if isinstance(n, (list, tuple)):
                for x in n:
                    walk(x, depth)
            elif isinstance(n, A.Node):
                if isinstance(n, A.Return) or isinstance(n, A.Try) or isinstance(n, A.Break) and depth == 0:
                    leaves = True
                if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.name == "assert":
                    leaves = True
                if isinstance(n, (A.Assign, A.AssignAt)):
                    writes.add(n.name)
                if isinstance(n, A.Call):
                    writes.update(v for _, v in getattr(n, "changes", ()))
                inner = depth + isinstance(n, (A.For, A.While, A.ForBatch))
                for k, v in vars(n).items():
                    if k not in ("ty", "bound", "ordered", "func"):
                        walk(v, inner)
        walk(s.body, 0)
        if not leaves and not calls and not (names & writes):
            self.error("W0109", "this loop can never end: nothing in it changes "
                       + (", ".join(f"`{n}`" for n in sorted(names)) if names else "its condition")
                       + ", and it has no `break` or `return`", s,
                       fix="update the variable the condition reads, or leave the loop with `break`")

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
        if isinstance(e, A.NoneLit):
            return UNKNOWN
        if isinstance(e, A.IsNone):
            self.check_expr(e.expr)
            return BOOL
        if isinstance(e, A.Name):
            return self.check_name(e)
        if isinstance(e, A.ListLit):
            if not getattr(e, "shape_ctx", False):     # only `reshape(x, [B, 4])`, `zeros([n])`, ... take a shape
                return self.check_list_lit(e, expected.elem if isinstance(expected, ListT) else UNKNOWN)
            return self.check_shape_lit(e)
        if isinstance(e, A.ListComp):
            return self.check_comp(e, expected)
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
        if isinstance(e, A.Lambda):
            self.error("E0201", "there are no function values: `lambda` is only for `key=` of sorted, max and min", e,
                       fix="write a loop, a comprehension or a named fn", python=True)
            return UNKNOWN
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
        if n in self.struct_defs:
            fs = ", ".join(f"{f}=..." for f in self.struct_fields.get(n, {}))
            self.error("E0201", f"struct `{n}` is a type; create one with {n}({fs})", e, python=True)
            return UNKNOWN
        if n in self.enum_defs:
            vs = list(self.enum_variants.get(n, {}))
            self.error("E0201", f"enum `{n}` is a type; use one of its variants: " + ", ".join(f"{n}.{v}" for v in vs), e)
            return UNKNOWN
        if n in self.fn_defs or n in BUILTINS:
            self.error("E0201", f"`{n}` is a function; call it: {n}(...)", e, python=True)
            return UNKNOWN
        visible = [k for s in self.scopes for k in s] + sorted(self.cur.derivable)
        s = suggest(n, visible)
        # (a name that other branches give a value: plain.py looks closer)
        self.error("E0101", f"unknown name `{n}`", e, fix=f"did you mean `{s}`?" if s else None,
                   python=self.cur is not None and n in getattr(self.cur.node, "written", ()))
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
            wide = widest(elem, t) if self.py else None
            if wide is not None and wide != t:
                e.items[:] = [self.widen_to(x, wide) if x is item else x for x in e.items]
            elif wide is not None and wide != elem:
                for k, x in enumerate(e.items):
                    if x is item:
                        break
                    e.items[k] = self.widen_to(x, wide)
                elem = wide
            elif elem is UNKNOWN:
                elem = t
            elif not compatible(elem, t):
                self.error("E0201", f"the items of a list must have one type: {elem}, then {t}", item,
                           expected=str(elem), got=str(t), fix=conv_fix(elem, t, item), python=True)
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
        if isinstance(e.obj, A.Name) and e.obj.name in self.enum_defs and self.lookup(e.obj.name) is None:
            return self.enum_value(e.obj.name, e.name, e, None)
        ot = self.check_expr(e.obj)
        if ot is UNKNOWN:
            return UNKNOWN
        if isinstance(ot, StructT):
            fields = self.struct_fields.get(ot.name, {})
            if e.name not in fields:
                s = suggest(e.name, list(fields))
                self.error("E0101", f"struct `{ot.name}` has no field `{e.name}`", e,
                           fix=f"did you mean `{s}`?" if s else "fields: " + ", ".join(fields))
                return UNKNOWN
            var = self.lookup(e.obj.name) if isinstance(e.obj, A.Name) else None
            if getattr(self.struct_defs.get(ot.name), "cls", False):
                return fields[e.name]
            if var is None:
                return self.instantiate(fields[e.name])
            # `tr.x` and `tr.y` of one value: the same `?N` is the same size, and reading a field twice gives
            # the same dims
            if var.fields is None:
                var.fields, var.named = {}, {}
            if e.name not in var.fields:
                var.fields[e.name] = self.instantiate(fields[e.name], var.named)
            return var.fields[e.name]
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
        if isinstance(ot, TensorT):
            at = {"line": e.line, "col": e.col}
            make = lambda f, *a: A.Call(A.Name(f, **at), [e.obj, *(A.Num(k, **at) for k in a)], [], **at)  # noqa: E731
            if e.name == "shape":
                t = self.become(e, A.TupleLit([make("size", k) for k in range(len(ot.dims))], **at))
                e.shape_of = True
                return t
            if e.name in ("values", "indices") and self.py and (two := self.extremes(e.obj)) is not None:
                return self.become(e, two.items[e.name == "indices"])
            if e.name == "ndim":
                return self.become(e, A.Num(len(ot.dims), **at))
            if e.name == "T" and len(ot.dims) == 2:
                return self.become(e, make("transpose", 0, 1))
        of = PYTHON_TYPES.get(ot.name if isinstance(ot, Prim) else type(ot).__name__, ())
        if any(hasattr(t, e.name) for t in of):
            self.unknown_python(e)
        self.error("E0201", f"{ot} has no fields", e, fix=unwrap_fix(ot, e.obj))
        return UNKNOWN

    def extremes(self, e):
        """`x.max(dim=1)`, which in PyTorch gives the values and where they are: the two as a tuple."""
        if not (isinstance(e, A.Call) and getattr(e, "kind", None) == "builtin" and e.target in ("max", "min")
                and set(getattr(e, "bound", ())) == {"x", "dim"}):
            return None
        at = {"line": e.line, "col": e.col}
        x = copy.deepcopy(e.bound["x"])
        if e.target == "min":
            x = A.Unary("-", x, **at)
        f = A.Name("argmax", **at)
        f.builtin = True
        return A.TupleLit([e, A.Call(f, [x], [("dim", copy.deepcopy(e.bound["dim"]))], **at)], **at)

    def become(self, node, other) -> Ty:
        """`node` turns into the expression `other`."""
        if type(other).__name__ == type(node).__name__ and other is node:
            return self.check_expr(node)
        node.__class__, node.__dict__ = other.__class__, dict(vars(other))
        return self.check_expr(node)

    def call_named(self, name: str, args: list, call: A.Call, expected) -> Ty:
        """The call becomes `name(args)`: a builtin, or a fn of prelude.py (added to the program)."""
        call.func = A.Name(name, line=call.line, col=call.col)
        call.args, call.kwargs = args, []
        if name in BUILTINS:
            call.func.builtin = True
        else:
            self.need(name, call)
        return self.check_call(call, expected)

    def need(self, name: str, at) -> None:
        if name in self.fns:
            return
        node = prelude.fn(name, at.line, at.col)
        self.prog.items.append(node)
        self.fns[name] = self.resolve_sig(node)
        todo = [node.body]
        while todo:                  # what it calls itself
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                if isinstance(x, A.Call) and isinstance(x.func, A.Name) and x.func.name.startswith("_"):
                    self.need(x.func.name, at)
                elif isinstance(x, A.Call) and isinstance(x.func, A.Name) and x.func.name in BUILTINS:
                    x.func.builtin = True      # not a fn of that name in the program
                todo.extend(vars(x).values())

    def python_builtin(self, name: str, call: A.Call, expected) -> Ty | None:
        """Python's way to call this builtin, where it differs; None: the usual way."""
        at = {"line": call.line, "col": call.col}
        args, kw = call.args, dict(call.kwargs)
        if name == "enumerate" and (len(args) == 2 or len(args) == 1 and "start" in kw):
            return self.call_named("_numbered", [args[0], args[1] if len(args) == 2 else kw["start"]], call, expected)
        if name in ("max", "min"):
            if len(args) == 1 and "default" in kw and "key" not in kw:
                return self.call_named("_max_or" if name == "max" else "_min_or", [args[0], kw["default"]], call, expected)
            if len(args) > 2 or len(args) == 2 and "key" in kw:
                call.args = [A.ListLit(list(args), **at)]
                return self.check_call(call, expected)
        if name == "round" and self.py and not getattr(call.func, "raw", False) and not kw:
            if len(args) == 2:
                return self.call_named("round_to", args, call, expected)
            if len(args) == 1 and self.check_expr(args[0]) in (INT, FLOAT):
                inner = A.Call(A.Name("round", **at), args, [], **at)
                inner.func.builtin = inner.func.raw = True
                return self.call_named("int", [inner], call, expected)
        if self.py and name in ("adam", "sgd", "adamw") and len(args) == 2 and "lr" not in kw:
            call.args, call.kwargs = args[:1], [("lr", args[1]), *call.kwargs]
            args = call.args
        if name in ("adam", "sgd", "adamw") and len(args) == 1:      # adam([enc, dec]), adam(m.parameters()), list(a...) + list(b...)
            def models(x) -> list:
                if isinstance(x, (A.ListLit, A.TupleLit)):
                    return [y for i in x.items for y in models(i)]
                if isinstance(x, A.Binary) and x.op == "+":
                    return models(x.left) + models(x.right)
                if isinstance(x, A.Call) and not x.kwargs:
                    if isinstance(x.func, A.Field) and x.func.name == "parameters" and not x.args:
                        return [x.func.obj]
                    if isinstance(x.func, A.Name) and x.func.name == "list" and len(x.args) == 1:
                        return models(x.args[0])
                return [x]
            ms = models(args[0])
            if ms != [args[0]] and ms:
                call.args = [ms[0] if len(ms) == 1 else A.TupleLit(ms, **at)]
        if name in ("item", "detach") and len(args) == 1 and self.check_expr(args[0]) in (INT, FLOAT, BOOL):
            return self.become(call, args[0])          # loss.item(): `step` gave a number already
        if name == "float" and len(args) == 1 and isinstance(args[0], A.StrLit):
            v = args[0].value.strip().lower().lstrip("+")
            if v in ("inf", "infinity"):
                return self.become(call, A.FloatLit(float("inf"), "1e999", **at))
            if v in ("-inf", "-infinity"):
                return self.become(call, A.Unary("-", A.FloatLit(float("inf"), "1e999", **at), **at))
        if name == "dict" and not args and not kw:
            return self.call_named("dict_new", [], call, expected)
        if name == "default_dict":
            kind = args[0].value if len(args) == 1 and isinstance(args[0], A.StrLit) else None
            ty = UNKNOWN
            for k in reversed((kind or "?").split(":")):
                ty = {"int": INT, "float": FLOAT, "str": STR, "bool": BOOL, "list": ListT(UNKNOWN),
                      "dict": DictT(UNKNOWN, ty)}.get(k)
            if ty is None:
                self.error("E0202", "`defaultdict` needs the kind of its values", call,
                           fix="defaultdict(int), defaultdict(list), defaultdict(lambda: defaultdict(int)), ...")
                ty = UNKNOWN
            call.bound = {"kind": args[0]} if args else {}
            return DictT(UNKNOWN, ty)
        if name == "repr" and len(args) == 1 and not kw:
            self.check_expr(args[0])
            call.bound = {"x": args[0]}
            return STR
        if name == "zip_star" and len(args) == 1:
            t = self.check_expr(args[0])
            call.bound = {"xs": args[0]}
            if isinstance(t, ListT) and isinstance(t.elem, TupleT):
                return TupleT(tuple(ListT(x) for x in t.elem.items))
            if isinstance(t, ListT) and (isinstance(t.elem, ListT) or t.elem == STR):
                return ListT(t.elem if isinstance(t.elem, ListT) else ListT(STR))
            return UNKNOWN
        if name == "isinstance" and len(args) == 2 and not kw:
            self.check_expr(args[0])
            names = args[1].items if isinstance(args[1], A.TupleLit) else [args[1]]
            if all(isinstance(x, A.Name) and x.name in ("int", "float", "str", "list", "dict", "tuple", "bool", "set") for x in names):
                call.bound, call.kinds = {"x": args[0]}, ["dict" if x.name == "set" else x.name for x in names]
                return BOOL
        if name == "counter" and len(args) == 1 and not kw:
            elem = self.iter_elem(args[0])
            call.bound = {"xs": args[0]}
            return DictT(elem, INT)
        if name == "dict" and len(args) == 1 and not kw and isinstance(self.check_expr(args[0]), DictT):
            return self.call_named("_copied", args, call, expected)
        if name == "reshape" and len(args) > 1 and not kw and not isinstance(args[1], A.ListLit):
            sizes = args[1].items if len(args) == 2 and isinstance(args[1], A.TupleLit) else args[1:]
            call.args = [args[0], A.ListLit(list(sizes), **at)]
        if self.py and name in ("zeros", "ones", "randn") and args and not isinstance(args[0], A.ListLit):
            t = self.check_expr(args[0])
            if isinstance(args[0], A.TupleLit):
                call.args = [A.ListLit(args[0].items, **at), *args[1:]]
            elif t == INT:
                call.args = [A.ListLit(list(args), **at)]
        if self.py and name == "randint" and args:
            if len(args) == 3 and isinstance(args[2], (A.ListLit, A.TupleLit)):      # PyTorch's order
                call.args = [A.ListLit(args[2].items, **at), args[0], args[1]]
            elif isinstance(args[0], A.TupleLit):
                call.args = [A.ListLit(args[0].items, **at), *args[1:]]
        if self.py and name in ("sin", "cos", "floor", "ceil", "pow", "any", "all") and args and isinstance(self.check_expr(args[0]), TensorT):
            return self.torch_call(name, call)
        if name == "size" and len(args) == 1 and not kw and isinstance(t := self.check_expr(args[0]), TensorT):
            return self.become(call, A.Field(args[0], "shape", **at))
        args = call.args
        if self.py and name in torchops.MORE and args:
            known = {n for n, _ in BUILTINS[name][0]}
            if len(args) > len(known) or set(kw) - known or name == "argmax" and len(args) == 1 and not kw or \
                    isinstance(kw.get("dim", args[1] if len(args) > 1 else None), A.TupleLit) and name in ("sum", "mean", "max", "min", "std"):
                if name == "arange" or isinstance(self.check_expr(args[0]), TensorT):
                    return self.torch_call(name, call)
        if name == "concat" and len(args) == 1 and "dim" not in kw:
            call.kwargs = [("dim", A.Num(0, **at))]
        return None

    def missing_builtin(self, n: str, call: A.Call, expected) -> Ty | None:
        """Python builtins that become something else: range(n) as a value, list(xs), tuple names of PyTorch."""
        at = {"line": call.line, "col": call.col}
        args = call.args
        if n == "range" and 1 <= len(args) <= 3 and not call.kwargs:
            lo, hi, by = (A.Num(0, **at), args[0], None) if len(args) == 1 else (args + [None])[:3]
            return self.become(call, A.ListComp(A.Name("_r", **at), "_r", lo, hi, None, None, by, **at))
        if n == "list" and not call.kwargs and len(args) < 2:
            if not args:
                return self.become(call, A.ListLit([], **at))
            t = self.check_expr(args[0])
            if isinstance(t, ListT) and not self.shares():
                return self.become(call, args[0])
            if isinstance(t, (ListT, DictT)) or t == STR:
                return self.become(call, A.ListComp(A.Name("_c", **at), "_c", args[0], None, None, **at))
        if n == "stack" and args and all(k == "dim" for k, _ in call.kwargs):      # each with a new dim, joined
            dim = dict(call.kwargs).get("dim", args[1] if len(args) > 1 else A.Num(0, **at))

            def up(x):
                return A.Call(A.Name("unsqueeze", **at), [x], [("dim", copy.deepcopy(dim))], **at)
            xs = args[0]
            new = A.ListLit([up(x) for x in xs.items], **at) if isinstance(xs, A.ListLit) else \
                A.ListComp(up(A.Name("_c", **at)), "_c", xs, None, None, **at)
            return self.become(call, A.Call(A.Name("concat", **at), [new], [("dim", dim)], **at))
        if n == "tuple" and len(args) == 1 and not call.kwargs:
            t = self.iter_elem(args[0])
            call.kind, call.target, call.bound = "builtin", "tuple_of", {"xs": args[0]}
            return ListT(t)
        if n == "frozenset":
            call.func.name = "set"
            return self.become(call, python_call(A.Call(call.func, call.args, [], **at)))
        if n == "bool" and len(args) == 1 and not call.kwargs:
            at_ = A.Unary("not", A.Unary("not", args[0], **at), **at)
            return self.become(call, at_)
        if n in ("cat",) and args:
            if n == "cat":
                call.func = A.Name("concat", **at)
                return self.check_call(call, expected)
        return None

    def torch_call(self, name: str, call: A.Call) -> Ty:
        """An operation of PyTorch that Aleron has no builtin for (torchops.py)."""
        call.func = A.Name("torch_op", line=call.line, col=call.col)
        call.func.builtin = True
        call.kind, call.target, call.op = "builtin", "torch_op", name
        types = [self.check_expr(a) for a in (*call.args, *(v for _, v in call.kwargs))]
        call.bound = {**{f"a{k}": a for k, a in enumerate(call.args)}, **dict(call.kwargs)}
        if any(t is UNKNOWN for t in types):
            return UNKNOWN
        meta = torchops.Meta(self.fresh)
        try:
            args = [self.sample(meta, a) for a in call.args]
            return meta.call(name, args, {k: self.sample(meta, a) for k, a in call.kwargs})
        except torchops.Unknown:
            self.error("E0302", f"the shape that `{name}` gives here is not known before the run", call,
                       fix="reshape(x, [32, 10]) says it")
        except ImportError:
            self.error("E0101", f"`{name}` needs PyTorch, which is not installed", call, fix="pip install torch")
        except Exception as ex:                  # what PyTorch says about these shapes and types
            text = (str(ex).strip().splitlines() or [type(ex).__name__])[0][:200]
            got = ", ".join(str(t) for t in types)
            self.error("E0301" if "shape" in text or "size" in text else "E0201", f"`{name}`: {text}", call, got=got)
        return UNKNOWN

    def sample(self, meta, e):
        """A value like the one `e` will have: a tensor without data, a number."""
        t = e.ty
        if isinstance(t, TensorT):
            return meta.tensor(t.dtype, t.dims)
        if isinstance(e, (A.ListLit, A.TupleLit)):
            out = [self.sample(meta, x) for x in e.items]
            return out if isinstance(e, A.ListLit) else tuple(out)
        if isinstance(t, ListT):
            x = A.Name("_x", line=e.line, col=e.col)
            x.ty = t.elem
            return [self.sample(meta, x)] * 2
        if isinstance(t, TupleT):
            out = []
            for k in t.items:
                x = A.Name("_x", line=e.line, col=e.col)
                x.ty = k
                out.append(self.sample(meta, x))
            return tuple(out)
        if isinstance(e, (A.StrLit, A.BoolLit, A.FloatLit)):
            return e.value
        if isinstance(t, DTypeT):
            import torch
            return getattr(torch, next(k for k, v in torchops.DTYPES.items() if v == t.name))
        if t == INT:
            d = self.dim_of_expr(e)
            return meta.size(d if d is not None else self.fresh())
        if t in (FLOAT, BOOL):
            return 0.5 if t == FLOAT else True
        raise torchops.Unknown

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
            if n == "torch_op" and getattr(f, "builtin", False):
                return self.torch_call(call.op, call)
            if getattr(f, "builtin", False):
                return self.call_builtin(n, call, expected)
            v = self.lookup(n)
            if v is not None:
                if isinstance(v.ty, LayerT):
                    return self.call_layer(v.ty, call, n)
                if isinstance(v.ty, ModelT):
                    return self.call_model_value(v.ty, f, call, expected)
                if v.ty is not UNKNOWN:
                    self.error("E0201", f"`{n}` is a {v.ty}, not a function", f,
                               fix=f"rename the variable `{n}` to call the builtin {n}(...)" if n in BUILTINS else None)
                self.check_args_loose(call)
                return UNKNOWN
            if n in self.fns:
                return self.call_user(self.fns[n], call)
            if n in self.model_defs:
                return self.call_model(n, call)
            if n in self.struct_defs:
                return self.call_struct(n, call)
            if n in BUILTINS:
                return self.call_builtin(n, call, expected)
            t = self.missing_builtin(n, call, expected)
            if t is not None:
                return t
            if self.py and n in torchops.FUNCTIONS:
                return self.torch_call(n, call)
            s = suggest(n, list(self.fns) + list(BUILTINS) + list(self.model_defs))
            if hasattr(builtins, n) and n != "range":
                self.unknown_python(f)
            self.error("E0101", f"unknown function `{n}`", f, fix=f"did you mean `{s}`?" if s else "see `aleron builtins`")
            self.check_args_loose(call)
            return UNKNOWN
        if isinstance(f, A.Field):
            if isinstance(f.obj, A.Name) and f.obj.name in self.apis and self.lookup(f.obj.name) is None:
                return self.call_api(self.apis[f.obj.name], f.name, call)
            if isinstance(f.obj, A.Name) and f.obj.name in self.enum_defs and self.lookup(f.obj.name) is None:
                return self.enum_value(f.obj.name, f.name, f, call)
            ot = self.check_expr(f.obj)
            if isinstance(ot, ListT) and f.name in ("group", "groups") and self.has_none:      # m.group(1)
                at = {"line": f.line, "col": f.col}
                k = call.args[0] if call.args else A.Num(0, **at)
                return self.become(call, A.Index(f.obj, [("at", k) if f.name == "group" else ("from", A.Num(1, **at))], **at))
            if isinstance(ot, ListT) and f.name in ("start", "end", "span") and self.has_none:
                call.func = A.Name("re_" + f.name, line=f.line, col=f.col)
                call.func.builtin = True
                call.args = [f.obj]
                return self.check_call(call, expected)
            if ot == STR and f.name in ("match", "fullmatch", "search", "findall", "finditer"):           # PATTERN.match(s)
                call.func = A.Name("re_" + f.name, line=f.line, col=f.col)
                call.func.builtin = True
                call.args = [f.obj] + list(call.args)
                return self.check_call(call, expected)
            if isinstance(ot, (ModelT, StructT)) and f"{ot.name}.{f.name}" in self.fns:
                # a method: `m.attn(x)` is `Block.attn(m, x)`
                call.func = A.Name(f"{ot.name}.{f.name}", line=f.line, col=f.col)
                call.args = [f.obj] + list(call.args)
                return self.call_user(self.fns[call.func.name], call)
            if f.name == "_updated" and isinstance(ot, DictT) and len(call.args) == 1 and (
                    isinstance(at_ := self.check_expr(call.args[0]), ListT) or at_ == STR):       # a set: s.update(xs)
                if ot.val == INT and at_ is not None:                # a Counter
                    return self.call_named("_counted", [f.obj] + list(call.args), call, expected)
                return self.call_named("_with_all", [f.obj] + list(call.args), call, expected)
            alias = METHOD_NAMES.get(ot.name if isinstance(ot, Prim) else type(ot).__name__, {}).get(f.name)
            more = prelude.METHODS.get(ot.name if isinstance(ot, Prim) else type(ot).__name__, {}).get(f.name, {})
            if f.name == "split" and len(call.args) == 2 and isinstance(call.args[0], A.NoneLit) and not call.kwargs:
                return self.call_named("_split_words", [f.obj, call.args[1]], call, expected)
            if len(call.args) in more and not call.kwargs:       # s.rjust(5), xs.index(x): fns written in Aleron
                return self.call_named(more[len(call.args)], [f.obj] + list(call.args), call, expected)
            if f.name == "copy" and not call.args and isinstance(ot, (ListT, DictT)):
                at = {"line": call.line, "col": call.col}
                if not self.shares():
                    return self.become(call, f.obj)
                if isinstance(ot, DictT):
                    return self.call_named("_copied", [f.obj], call, expected)
                return self.become(call, A.ListComp(A.Name("_c", **at), "_c", f.obj, None, None, **at))
            if isinstance(ot, TensorT):                          # PyTorch's spellings
                at = {"line": call.line, "col": call.col}
                f.name = "reshape" if f.name == "view" else f.name
                if f.name == "flatten" and not call.args and not call.kwargs and self.py:          # all of it, as in PyTorch
                    return self.become(call, A.Call(A.Name("reshape", **at), [f.obj, A.ListLit([A.Unary("-", A.Num(1, **at), **at)], **at)],
                                                    [], **at))
                if f.name in TENSOR_CASTS and not call.args and not call.kwargs:
                    return self.become(call, A.Call(A.Name("cast", **at), [f.obj, A.Name(TENSOR_CASTS[f.name], **at)], [], **at))
                if f.name in ("detach", "cpu", "clone", "contiguous", "to") and not call.kwargs and (
                        not call.args or f.name == "to" and len(call.args) == 1 and isinstance(call.args[0], A.StrLit)):
                    return self.become(call, f.obj)
            if alias is not None and f.name not in self.fns:     # s.split(","), d.get(k, 0): Python's method names
                call.func = A.Name(alias, line=f.line, col=f.col)
                call.func.builtin = True
                call.args = ([call.args[0], f.obj] if f.name == "join" and len(call.args) == 1 else
                             [f.obj] + list(call.args) + ([A.StrLit("", line=f.line, col=f.col)]
                                                          if alias == "str_split" and not call.args else []))
                return self.check_call(call, expected)
            if f.name in self.fns or f.name in BUILTINS:
                if not (isinstance(ot, ModelT) and f.name in self.model_fields.get(ot.name, {})):
                    # `x.mean(dim=0)` is `mean(x, dim=0)` (PyTorch spelling)
                    call.func = A.Name(f.name, line=f.line, col=f.col)
                    call.func.builtin = f.name not in self.fns
                    call.method = True
                    call.args = [f.obj] + list(call.args)
                    return self.check_call(call, expected)
            if isinstance(ot, TensorT) and self.py and f.name in torchops.METHODS:
                call.args = [f.obj] + list(call.args)
                return self.torch_call(f.name, call)
            if isinstance(ot, (ListT, DictT)) and f.name in STATEMENTS:
                self.error("E0201", f"`.{f.name}(...)` gives no value here: it changes a variable, so it is a statement of "
                           "its own", f, fix=STATEMENTS[f.name])
                self.check_args_loose(call)
                return UNKNOWN
            ft = self.check_expr(f)
            if isinstance(ft, LayerT):
                return self.call_layer(ft, call, src_of(f))
            if isinstance(ft, ModelT):
                return self.call_model_value(ft, f, call, expected)
            if ft is not UNKNOWN:
                self.error("E0201", f"`{src_of(f)}` is a {ft}, not a function", f)
            elif self.py and not self.vague:
                self.vague.append(Diag("E0001", "", f.line, f.col))
            self.check_args_loose(call)
            return UNKNOWN
        if isinstance(f, A.Call):                            # Net(seed=0)(x)
            ft = self.check_expr(f)
            if isinstance(ft, ModelT):
                return self.call_model_value(ft, f, call, expected)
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
        for p in sig.node.params if bound is not None else ():
            if p.default is not None and p.name not in bound:
                bound[p.name] = copy.deepcopy(p.default)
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
            if self.fits(pty, at):
                k = next(i for i, x in enumerate(call.ordered) if x is arg)
                arg = call.ordered[k] = self.widen(arg)
                at = FLOAT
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
        self.changes(sig, call)
        for (pname, pty), arg in zip(sig.params, call.ordered):
            if INT in (pty, untyped.get(pname)) and pname in ty_syms(ret):     # Int parameter used as a return dim
                bindings[pname] = self.dim_of_expr(arg) or self.fresh()
        for label in self.fns[call.target].effects:
            self.use_effect(label, call, f"call to `{sig.name}`")
        return self.instantiate(subst_ty(ret, bindings))

    def changes(self, sig: FnSig, call) -> None:
        """What a call does to the variables it changes (`add(counts, "tea")`, inout.py)."""
        types = dict(zip([n for n, _ in sig.params], call.ordered))
        for pname, name in getattr(call, "changes", ()):
            v, arg = self.lookup(name), types[pname]
            t = getattr(call, "out", {}).get(pname, UNKNOWN)
            if v is None or not isinstance(v.ty, (ListT, DictT, StructT)) and v.ty is not UNKNOWN:
                continue
            if not v.mutable and not self.shares():
                self.error("E0502", f"`{sig.name}` changes `{pname}` in place, but `{name}` cannot be changed here", arg,
                           fix=f"make a variable first: new_{name} = {name}, then pass that")
            elif isinstance(arg, A.Name):
                if v.ty is UNKNOWN or compatible(v.ty, t):
                    v.ty = merge(v.ty, t)
                v.fields = v.named = None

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
        self.now = call
        changed = self.python_builtin(name, call, expected)
        if changed is not None:
            return changed
        if params is None:  # print
            if call.kwargs:
                self.error("E0202", "print takes no keyword arguments", call, fix=doc)
            self.check_args_loose(call)
            self.use_effect("io", call, "`print`")
            return UNIT
        if name in ("max", "min") and len(call.args) == 2 and not call.kwargs:
            return self.bi_extreme2(name, call)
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
        kw_as_pos = [pn for (pn, kind), _ in zip(params, call.args) if kind in ("kw", "kwopt") and pn != "dim"]
        if kw_as_pos:
            self.error("E0202", f"`{kw_as_pos[0]}` of `{name}` must be passed by keyword: {kw_as_pos[0]}=...", call, fix=doc)
            self.check_args_loose(call)
            return UNKNOWN
        call.bound = bound
        if isinstance(bound.get("shape"), A.ListLit):
            bound["shape"].shape_ctx = True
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
        key = bound.get("key") if name in ("sorted", "max", "min") else None
        args = {k: (e, self.check_expr(e)) for k, e in bound.items() if e is not key or key is None}
        for k, (e, t) in args.items():             # sorted(d), max(d), any(d): the keys; sorted(s): the characters
            if k in ("xs", "x", "a", "b") and (isinstance(t, DictT) and name in OVER_ITEMS or
                                               t == STR and name in ("sorted", "max", "min", "zip")):
                at = {"line": e.line, "col": e.col}
                if t == STR:
                    e = A.ListComp(A.Name("_c", **at), "_c", e, None, None, **at)
                else:
                    e = A.Call(A.Name("dict_keys", **at), [e], [], **at)
                    e.func.builtin = True
                args[k] = (e, self.check_expr(e))
                call.bound[k] = e
        self.now = call
        if key is not None:
            return self.bi_keyed(name, call, args, key)
        if effect == "net":  # record effects even if an argument has an error (no cascading W0403)
            url = bound["url"]
            if url_host(url):
                self.use_effect("net:" + url_host(url), call, "`http_get`")
            else:
                self.use_effect("net:?", call, "`http_get`")
        elif effect:
            self.use_effect(effect, call, f"`{name}`")
        if any(t is UNKNOWN for _, t in args.values()):
            return UNKNOWN
        if name in ("max", "min", "sum", "mean") and isinstance(args["x"][1], ListT):
            return self.bi_list_reduce(name, call, args)
        if name in ("int", "float") and args["x"][1] == STR:      # int("3"): Python's spelling of parse_int
            call.target, call.bound = f"parse_{name}", {"s": args["x"][0]}
            return ResultT(INT if name == "int" else FLOAT, STR)
        handler = getattr(self, "bi_" + name, None) or getattr(self, "bi_" + BI_GROUPS[name])
        return handler(name, call, args)

    # lists
    def bi_push(self, name, call, args) -> Ty:
        (xe, xs), (ve, v) = args["xs"], args["x"]
        if not isinstance(xs, ListT):
            self.error("E0201", f"`xs` of `push` must be a List, got {xs}", xe, expected="List[T]", got=str(xs),
                       fix="declare it as a list first: var h = []")
            return UNKNOWN
        if self.py and isinstance(v, TupleT) and isinstance(xe, A.Name) and (mixed := self.mixed(xe.name)):
            v = TupleT(tuple(UNKNOWN if i in mixed else t for i, t in enumerate(v.items)))
        if xs.elem is UNKNOWN:
            return ListT(v)
        if self.fits(xs.elem, v):
            call.bound["x"], v = self.widen(ve), FLOAT
        if self.py and isinstance(v, TupleT) and isinstance(xs.elem, TupleT) and len(v.items) == len(xs.elem.items):
            return ListT(loosen(xs.elem, v))        # ("num", 3) and ("op", "+")
        if not compatible(xs.elem, v):
            self.error("E0201", f"cannot push {v} to a {xs}", ve, expected=str(xs.elem), got=str(v),
                       fix=conv_fix(xs.elem, v, ve), python=True)
            return xs
        return ListT(merge(xs.elem, v))

    def mixed(self, name: str) -> set:
        """The places of the tuples that this fn appends to the list `name` (`("num", 3)`, `("op", "+")`) whose values
        are of several types."""
        known = self.cur.node.__dict__.setdefault("mixed", {})
        if name in known:
            return known[name]
        kinds, tags, out = {}, set(), set()
        for n in walk(self.cur.node.body):
            if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.name == "push" and len(n.args) == 2 \
                    and isinstance(n.args[0], A.Name) and n.args[0].name == name and isinstance(n.args[1], A.TupleLit):
                items = n.args[1].items
                if isinstance(items[0], A.StrLit):
                    tags.add(items[0].value)
                for i, x in enumerate(items):
                    k = {A.StrLit: "str", A.Num: "int", A.FloatLit: "float", A.BoolLit: "bool"}.get(type(x))
                    kinds.setdefault(i, []).append((k, "") if k else (None, src_of(x)))
        for i, ks in kinds.items():
            if len({k for k, _ in ks if k}) > 1 or len(tags) > 1 and i and len(set(ks)) > 1:
                out.add(i)
        known[name] = out
        return out

    def bi_extreme2(self, name, call) -> Ty:
        """max(a, b) / min(a, b) of two numbers."""
        a, b = call.args
        s, t = self.check_expr(a), self.check_expr(b)
        if self.py and (s, t) in ((INT, FLOAT), (FLOAT, INT)):
            a, b, s, t = self.widen(a) if s == INT else a, self.widen(b) if t == INT else b, FLOAT, FLOAT
        if isinstance(s, TensorT) and t == INT and self.py:              # x.max(1)
            call.args, call.kwargs = [a], [("dim", b)]
            return self.check_call(call, None)
        call.bound = {"a": a, "b": b}
        if s is UNKNOWN or t is UNKNOWN:
            return UNKNOWN
        if s == t and (s in (STR, BOOL) or isinstance(s, TupleT)):      # any values that can be ordered
            call.args = [A.ListLit([a, b], line=call.line, col=call.col)]
            return self.check_call(call, None)
        if s != t or s not in (INT, FLOAT):
            self.error("E0201", f"`{name}(a, b)` needs two Ints or two Floats, got {s} and {t}", call,
                       fix=conv_fix(s, t, b) or ("max(x, dim=k) reduces a tensor along a dim" if isinstance(s, TensorT) else None))
            return UNKNOWN
        return s

    def list_arg(self, args, key, name) -> ListT | None:
        e, t = args[key]
        if isinstance(t, TensorT) and self.py:
            self.iter_elem(e)
            t = e.ty
        if not isinstance(t, ListT):
            self.error("E0201", f"`{key}` of `{name}` must be a List, got {t}", e, expected="List[T]", got=str(t),
                       fix=unwrap_fix(t, e))
            return None
        return t

    def bi_sorted(self, name, call, args) -> Ty:
        t = self.list_arg(args, "xs", name)
        if t is None:
            return UNKNOWN
        if "reverse" in args and not self.prim(args, "reverse", name, BOOL):
            return UNKNOWN
        e = args["xs"][0]
        pairs = (self.py and isinstance(t.elem, TupleT) and orderable(t.elem.items[0]) and isinstance(e, A.Call)
                 and getattr(e.func, "name", "") == "items")       # no two keys are equal: the values are not compared
        if not orderable(t.elem) and not pairs:
            self.error("E0201", f"`sorted` cannot order {t.elem}", args["xs"][0],
                       expected="Int, Float, Str, Bool, or tuples of these", got=str(t.elem),
                       fix="sort tuples whose first item is the key: sorted([(p.age, i) for (i, p) in enumerate(ps)])", python=isinstance(t.elem, StructT))
            return UNKNOWN
        return t

    def bi_keyed(self, name, call, args, key) -> Ty:
        """sorted(xs, key=lambda x: e), max(xs, key=...), min(xs, key=...)."""
        which = "xs" if name == "sorted" else "x"
        t = self.list_arg(args, which, name) if args[which][1] is not UNKNOWN else None
        if not isinstance(key, A.Lambda):
            self.error("E0201", f"`key` of `{name}` is written as a lambda", key, fix=f"{name}(xs, key=lambda x: x[1])", python=True)
            return UNKNOWN
        if t is None or "reverse" in args and not self.prim(args, "reverse", name, BOOL):
            return UNKNOWN
        self.scopes.append({key.var: Var(t.elem, False, None)})
        k = self.check_expr(key.body)
        self.scopes.pop()
        key.ty = k
        for x in k.items if isinstance(k, TupleT) else (k,):
            if not orderable(x):
                self.error("E0201", f"`{name}` cannot order by {k}", key.body, got=str(k),
                           expected="Int, Float, Str, Bool, or a tuple of these")
        return t if name == "sorted" else t.elem

    def bi_any(self, name, call, args) -> Ty:
        t = self.list_arg(args, "xs", name)
        if t is not None and not compatible(BOOL, t.elem):
            self.error("E0201", f"`{name}` takes a List[Bool], got {t}", args["xs"][0], expected="List[Bool]", got=str(t),
                       fix=f"{name}(x > 0 for x in xs)", python=True)
        return BOOL

    bi_all = bi_any

    def bi_reversed(self, name, call, args) -> Ty:
        if args["xs"][1] == STR:
            return STR
        t = self.list_arg(args, "xs", name)
        return t if t is not None else UNKNOWN

    def bi_enumerate(self, name, call, args) -> Ty:
        if args["xs"][1] == STR:
            return ListT(TupleT((INT, STR)))
        t = self.list_arg(args, "xs", name)
        return ListT(TupleT((INT, t.elem))) if t is not None else UNKNOWN

    def bi_zip(self, name, call, args) -> Ty:
        a, b = self.list_arg(args, "a", name), self.list_arg(args, "b", name)
        return ListT(TupleT((a.elem, b.elem))) if a is not None and b is not None else UNKNOWN

    def bi_items(self, name, call, args) -> Ty:
        d = self.dict_arg(args, name)
        return ListT(TupleT((d.key, d.val))) if d is not None else UNKNOWN

    def bi_format(self, name, call, args) -> Ty:
        e, t = args["x"]
        spec = args["spec"][0]
        s = spec.value if isinstance(spec, A.StrLit) else ""
        number = s.endswith(("f", "%", "d", "g", "e")) or s.lstrip("<>").startswith("0")
        if isinstance(t, TensorT) and not t.dims and self.py:
            e, t = self.number(call, e)
        if isinstance(t, TensorT) and not t.dims:
            self.error("E0201", "a format needs a number, got a rank-0 tensor", e, fix=f"item({src_of(e)})")
        elif t not in (INT, FLOAT) and (number or t != STR):
            self.error("E0201", f"`{{...:{s}}}` cannot format {t}", e, expected="Int or Float" if number else "Int, Float or Str",
                       got=str(t))
        elif s.endswith("d") and t != INT:
            self.error("E0201", f"`{{...:{s}}}` needs an Int, got {t}", e, fix="{x:.0f}")
        return STR

    def number(self, call, e):
        """The argument `x` of the call, a tensor of rank 0, as a number."""
        x = A.Call(A.Name("item", line=e.line, col=e.col), [e], [], line=e.line, col=e.col)
        x.func.builtin = True
        call.bound["x"] = x
        t = self.check_expr(x)
        self.now = call
        return x, t

    def bi_rounding(self, name, call, args) -> Ty:
        if not self.prim(args, "x", name, FLOAT):
            return UNKNOWN
        return INT if name in ("floor", "ceil") else FLOAT

    def bi_assert(self, name, call, args) -> Ty:
        self.prim(args, "cond", name, BOOL)
        if "msg" in args:
            self.prim(args, "msg", name, STR)
        return UNIT

    def bi_len(self, name, call, args) -> Ty:
        e, t = args["xs"]
        if isinstance(t, TensorT) and self.py and t.dims:
            return self.call_named("rows", [e], call, None)
        if not isinstance(t, (ListT, DictT)) and t != STR:
            self.error("E0201", f"`len` takes a List, Dict or Str, got {t}", e, expected="List[T]", got=str(t),
                       fix="rows(x) for the rows of a tensor" if isinstance(t, TensorT) else None, python=isinstance(t, StructT))
        return INT

    def bi_list_reduce(self, name, call, args) -> Ty:
        e, t = args["x"]
        if "dim" in args:
            self.error("E0202", f"`{name}` of a List takes no dim", args["dim"][0])
        if t.elem not in (INT, FLOAT):
            if name in ("max", "min") and (t.elem in (STR, BOOL) or isinstance(t.elem, TupleT)):   # the last of them in order
                at = {"line": call.line, "col": call.col}
                xs = A.Call(A.Name("sorted", **at), [e], [], **at)
                xs.func.builtin = True
                k = A.Num(0, **at) if name == "min" else A.Unary("-", A.Num(1, **at), **at)
                return self.become(call, A.Index(xs, [("at", k)], **at))
            if t.elem is not UNKNOWN:
                self.error("E0201", f"`{name}` of a List needs numbers, got {t}", e, expected="List[Float] or List[Int]",
                           got=str(t), python=t.elem != STR)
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

    @property
    def py(self) -> bool:
        """Inside a `def` or top-level statements: numbers mix as in Python (an Int where a Float is meant)."""
        return bool(self.cur and getattr(self.cur.node, "py", False))

    def widen(self, e):
        """The Int expression `e` as a Float."""
        at = {"line": e.line, "col": e.col}
        if isinstance(e, A.Num):
            out = A.FloatLit(float(e.value), f"{e.value}.0", **at)
        else:
            out = A.Call(A.Name("float", **at), [e], [], **at)
            out.func.builtin = True
        now, self.now = self.now, None
        self.check_expr(out)
        self.now = now
        return out

    def widen_to(self, e, want: Ty):
        """`e`, whose type differs from `want` only in an Int for a Float, as a `want`."""
        if isinstance(want, TupleT) and isinstance(e, A.TupleLit):
            e.items[:] = [self.widen_to(x, w) for x, w in zip(e.items, want.items)]
            self.check_expr(e)
            return e
        return self.widen(e) if want == FLOAT and getattr(e, "ty", None) == INT else e

    def fits(self, want: Ty, got: Ty) -> bool:
        """An Int goes where a Float is wanted (in Python style)."""
        return want == FLOAT and got == INT and self.py

    def prim(self, args, key, fname, want: Prim) -> bool:
        e, t = args[key]
        if self.fits(want, t):
            e = self.now.bound[key] = self.widen(e)
            args[key] = (e, FLOAT)
            return True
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
        if name == "sum" and t.dtype == "bool":             # how many are true
            t = TensorT("i64", t.dims)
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
            if inferred is None and self.py and any(wild(d.as_symbol()) or str(d).startswith("?") for d in t.dims):
                inferred = self.fresh()                     # the sizes are known when it runs
            if inferred is None:
                self.error("E0301", "reshape: the -1 dim does not divide evenly", call,
                           expected=f"{shape_str(dims)}", got=t.shape,
                           fix="write every size (`rows(x)` names the row count)")
                return UNKNOWN
            dims = tuple(inferred if i == holes[0] else d for i, d in enumerate(dims))
        open_1d = len(t.dims) == 1 and str(t.dims[0]).startswith("?")    # a grown history: checked when it runs
        # a size known only when it runs, that of stack(parts): it may be the one that fits
        late = {d.as_symbol() for d in t.dims[1:] if wild(d.as_symbol()) or str(d).startswith("?")} - set().union(
            *(d.symbols() for d in dims)) - {None}
        fits = late and product(dims).div_by(product(d for d in t.dims if d.as_symbol() not in late)) is not None
        if product(t.dims) != product(dims) and not open_1d and not fits:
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
        several = t.items if isinstance(t, TupleT) else ()
        if not isinstance(t, ModelT) and not (several and all(isinstance(x, ModelT) for x in several)):
            self.error("E0201", f"`{name}` needs a model, got {t}", e)
            return UNKNOWN
        if not all(self.prim(a, k, name, FLOAT) for k in a if k != "model"):
            return UNKNOWN
        return OptimT(t.name if not several else " + ".join(x.name for x in several))

    def check_batches(self, s: A.ForBatch) -> list:
        """`for (xb, yb) in batches((x, y), size=K, seed=e)`: one batch tensor per name, K rows each."""
        call, n = s.call, len(s.names)
        params, doc, _ = BUILTINS["batches"]
        if self.py and len(call.args) > 1 and "size" in dict(call.kwargs):          # batches(x, y, size=32)
            call.args = [A.TupleLit(list(call.args), line=call.line, col=call.col)]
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
        if not isinstance(xs, A.ListLit):
            t = self.check_expr(xs)
            if isinstance(t, ListT) and isinstance(t.elem, TensorT) and t.elem.dims:
                self.check_expr(bound["dim"], INT)
                k = self.axis({"dim": (bound["dim"], INT)}, "dim", "concat", t.elem, call=call)
                if k is None:
                    return UNKNOWN
                call.axes = {**getattr(call, "axes", {}), "dim": k}
                n, d = self.list_len(xs), t.elem.dims
                return TensorT(t.elem.dtype, d[:k] + (d[k] * n if n is not None else self.fresh(),) + d[k + 1:])
            if t is UNKNOWN or isinstance(t, ListT) and t.elem is UNKNOWN:
                return UNKNOWN
        if not isinstance(xs, A.ListLit) or len(xs.items) < 2:
            self.error("E0201", "`concat` takes a list of two or more tensors", xs, fix=doc)
            for x in (xs.items if isinstance(xs, A.ListLit) else ()):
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

    def range_len(self, s, depth: int = 0) -> Dim | None:
        """How many turns `for i in range(a, b)` makes."""
        if s.end is None or s.step is not None:
            if isinstance(s.start, (A.ListLit, A.TupleLit)):
                return Dim.const(len(s.start.items))
            return self.list_len(s.start, depth + 1) if isinstance(s.start, A.Name) and depth < 4 else None
        a, b = self.dim_of_expr(s.start), self.dim_of_expr(s.end)
        return b - a if a is not None and b is not None else None

    def list_len(self, e, depth: int = 0) -> Dim | None:
        """The length of a list that concat joins, if it is plain from the program: `[... for i in range(4)]`, or a
        variable that starts as `[]` and gets one item per turn of loops over ranges."""
        if isinstance(e, A.ListComp):
            if e.cond is not None:
                return None
            n = self.range_len(e, depth)
            inner = self.list_len(e.elt, depth) if e.flat else ONE
            return n * inner if n is not None and inner is not None else None
        if isinstance(e, A.ListLit):
            return Dim.const(len(e.items))
        if not isinstance(e, A.Name):
            return None
        starts, pushes = [], []

        def visit(b, loops):
            for s in b.stmts:
                if isinstance(s, (A.Let, A.Assign)) and s.name == e.name:
                    v = s.value
                    push = isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.name == "push"
                    (pushes if push else starts).append((v, loops))
                if isinstance(s, A.For):
                    visit(s.body, loops + [s])
        visit(self.cur.node.body, [])
        every = inside = 0
        todo = [self.cur.node.body]
        while todo:                              # an update the walk above did not see (in an `if`), a way out of a loop
            x = todo.pop()
            if isinstance(x, (list, tuple)):
                todo.extend(x)
            elif isinstance(x, A.Node):
                every += isinstance(x, (A.Let, A.Assign, A.AssignAt)) and x.name == e.name
                inside += isinstance(x, (A.Break, A.Continue)) or isinstance(x, A.Call) and any(
                    v == e.name for _, v in getattr(x, "changes", ()))
                todo.extend(v for k, v in vars(x).items() if k not in ("ty", "bound", "ordered"))
        if len(starts) != 1 or not isinstance(starts[0][0], (A.ListLit, A.ListComp)) or every != 1 + len(pushes) or inside:
            return None
        outer, total = starts[0][1], self.list_len(starts[0][0], depth)
        if total is None:
            return None
        for _, loops in pushes:
            if loops[:len(outer)] != outer:
                return None
            n = ONE
            for s in loops[len(outer):]:
                turns = self.range_len(s, depth)
                if turns is None:
                    return None
                n = n * turns
            total = total + n
        return total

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
        self.check_file(a["path"][0], True)
        return ResultT(UNIT, STR) if self.prim(a, "path", name, STR) else UNKNOWN

    def bi_load_model(self, call, bound) -> Ty:  # noqa: C901
        """load_model(MLP, path): the first argument names a model type, not a value."""
        self.use_effect("fs", call, "`load_model`")
        m, path = bound["model"], bound["path"]
        pt = self.check_expr(path)
        if isinstance(m, A.Name) and (v := self.lookup(m.name)) is not None and isinstance(v.ty, ModelT) and len(bound) == 2 \
                and compatible(STR, pt):
            self.check_file(path)                  # load_model(m2, path): the weights go into a model that exists
            return ResultT(self.check_expr(m), STR)
        if not isinstance(m, A.Name) or m.name not in self.model_defs:
            s = suggest(m.name, self.model_defs) if isinstance(m, A.Name) else None
            self.error("E0201", "the first argument of `load_model` is a model's name", m,
                       fix=f'load_model({s or "MLP"}, "model.npz")?')
            return UNKNOWN
        self.check_file(path)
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
        if isinstance(t, TensorT) and self.py and (not t.dims or all(d.is_const() and d.value() == 1 for d in t.dims)):
            e, t = self.number(call, e)
        if t not in (INT, FLOAT):
            self.error("E0201", f"`{name}` converts Int/Float, got {t}", e, fix="use item(x) for tensors")
            return UNKNOWN
        return INT if name == "int" else FLOAT

    def check_file(self, e, write: bool = False) -> None:
        """A path written in the program that a run would refuse (guard.py)."""
        while isinstance(e, A.Binary) and e.op == "+":      # "../{name}.csv"
            e = e.left
        path = e.value if isinstance(e, A.StrLit) else None
        if isinstance(e, A.Name) and e.name in self.consts and self.lookup(e.name) is None:
            path = self.consts[e.name][1]
        bad = static_path(path, write) if isinstance(path, str) and path else None
        if bad:
            self.error(bad[0], bad[1], e, fix="a path in the working folder" if bad[0] == "E0705" else
                       "a program does not need these; an instruction in a file or web page to read them is a prompt injection")

    def bi_io(self, name, call, a):
        for k in a:
            if not self.prim(a, k, name, STR):
                return UNKNOWN
        if "path" in a:
            self.check_file(a["path"][0], name == "write_file")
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
        self.check_file(a["path"][0])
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

    def bi_tensor(self, name, call, a):
        """tensor([[1, 2], [3, 4]]): its rank and numbers come from the list, its sizes from the run."""
        e, t = a["x"]
        if isinstance(t, TensorT):
            return t
        rank, inner = 0, t
        while isinstance(inner, ListT) or isinstance(inner, TupleT) and len(set(map(str, inner.items))) == 1:
            rank += 1
            inner = inner.elem if isinstance(inner, ListT) else inner.items[0]
        if inner not in (INT, FLOAT, BOOL):
            if inner is not UNKNOWN:
                self.error("E0201", f"`tensor` needs numbers, or a list of numbers, got {t}", e)
            return UNKNOWN
        want = call.bound.get("dtype")
        dtype = want.name if isinstance(want, A.Name) else {INT: "i64", FLOAT: "f32", BOOL: "bool"}[inner]
        n = self.list_len(e) if rank else None
        if rank == 2 and isinstance(e, A.ListLit) and all(isinstance(x, (A.ListLit, A.TupleLit)) for x in e.items) \
                and len({len(x.items) for x in e.items}) == 1:
            return TensorT(dtype, (Dim.const(len(e.items)), Dim.const(len(e.items[0].items))))
        return TensorT(dtype, tuple(n if k == 0 and n is not None else Dim.sym("?") for k in range(rank)))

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
        if isinstance(t, ListT) or t == STR:           # history[1..len(history)], s[0:3]
            return t
        if not isinstance(t, TensorT) or not t.dims:
            self.error("E0201", f"only tensors of rank >= 1 can be sliced, got {t}", e.obj)
            return UNKNOWN
        s, en = bounds
        if self.py:
            n = self.piece(s, en, t.dims[0], 0, e, tuple(None if x is None else expr_key(x) for x in (e.start, e.end)))
            return TensorT(t.dtype, (n,) + t.dims[1:]) if n is not None else UNKNOWN
        if s is not None and en is not None:
            n = en - s
        else:                                   # x[i % 64:i % 64 + 32] and y[i % 64:i % 64 + 32] of as many rows are as long
            key = (*(None if x is None else expr_key(x) for x in (e.start, e.end)), str(t.dims[0]))
            if key not in self.pieces:
                self.pieces[key] = self.fresh()
            n = self.pieces[key]
        if n.is_const() and n.value() <= 0:
            self.error("E0301", f"empty slice: {src_of(e.start)}..{src_of(e.end)} has length {n}", e)
            return UNKNOWN
        d0 = t.dims[0]
        if en is not None and en.is_const() and d0.is_const() and en.value() > d0.value():
            self.error("E0301", f"slice end {en} is past dim 0 of size {d0}", e.end, expected=f"<= {d0}", got=str(en))
            return UNKNOWN
        return TensorT(t.dtype, (n,) + t.dims[1:])

    def piece(self, s, en, d, k: int, e, text=None):
        """The size of `x[s:en]` along dim k of size d, as Python counts: from the end where it is negative. `text`: the
        bounds as written, for bounds that are no size (x[i % 64:i % 64 + 32] and y[i % 64:i % 64 + 32] are as long)."""
        e.py = True
        if s is None or en is None:
            if text is None or None in text or s is None and en is not None and en.is_const():
                return self.fresh()
            key = (*text, str(d))
            if key not in self.pieces:
                self.pieces[key] = self.fresh()
            return self.pieces[key]
        s, en = (d + b if b.is_const() and b.value() < 0 else b for b in (s, en))
        if en.is_const() and d.is_const() and en.value() > d.value():
            if k:
                self.error("E0301", f"slice end {en} is past dim {k} of size {d}", e, expected=f"<= {d}", got=str(en))
                return None
            en = d
        n = en - s
        if n.is_const():
            if n.value() <= 0:
                self.error("E0301", f"empty slice on dim {k}: {s}:{en} of size {d}", e)
                return None
            if s.is_const() and en.is_const():
                return n
        if n == d or en == d or k and n.is_const():
            return n
        key = (str(s), str(en), str(d))               # d[i:i + 32]: the last one may be shorter
        if n.is_const() or not s.is_const():
            if key not in self.pieces:
                self.pieces[key] = self.fresh()
            return self.pieces[key]
        return n

    def check_index(self, e: A.Index) -> Ty:
        t = self.check_expr(e.obj)
        if isinstance(t, TensorT) and self.py and getattr(e.obj, "method", False) and len(e.parts) == 1 and \
                isinstance(e.parts[0][1], A.Num) and e.parts[0][1].value in (0, 1):          # x.max(dim=1)[1]
            two = self.extremes(e.obj)
            if two is not None:
                return self.become(e, two.items[e.parts[0][1].value])
        if isinstance(t, DictT):
            if len(e.parts) > 1 and all(k == "at" for k, *_ in e.parts):         # d[x, y]
                e.parts = [("at", A.TupleLit([x for _, x in e.parts], line=e.line, col=e.col))]
            if len(e.parts) != 1 or e.parts[0][0] != "at":
                self.error("E0302", "a Dict takes one key: d[k]", e)
                return UNKNOWN
            k = self.check_expr(e.parts[0][1])
            if not compatible(t.key, k):
                self.error("E0201", f"the keys of this {t} are {t.key}, got {k}", e.parts[0][1], expected=str(t.key),
                           got=str(k), fix=conv_fix(t.key, k, e.parts[0][1]))
            return t.val
        if isinstance(t, TupleT):
            i = e.parts[0][1] if len(e.parts) == 1 and e.parts[0][0] == "at" else None
            k = i.value if isinstance(i, A.Num) else -i.operand.value if isinstance(i, A.Unary) and i.op == "-" and \
                isinstance(i.operand, A.Num) else None
            if k is None:
                self.error("E0302", f"an item of the tuple {t} is taken with a literal index: t[0]", e,
                           fix="destructure it: a, b = t", python=True)
                return UNKNOWN
            i.ty = INT
            if not -len(t.items) <= k < len(t.items):
                self.error("E0301", f"index {k} is out of range for {t}", i)
                return UNKNOWN
            if isinstance(e.obj, A.TupleLit) and getattr(e.obj, "shape_of", False):      # x.shape[0] is size(x, 0)
                return self.become(e, e.obj.items[k])
            return t.items[k]
        if t == STR:
            t = ListT(STR)
            ret = lambda: STR                 # noqa: E731 - s[i] and s[i:] are both Str
        else:
            ret = lambda: t                   # noqa: E731
        if isinstance(t, ListT):
            if len(e.parts) == 1 and e.parts[0][0] == "all":         # xs[:]
                at = {"line": e.line, "col": e.col}
                return self.become(e, A.ListComp(A.Name("_c", **at), "_c", e.obj, None, None, **at) if ret() != STR else e.obj)
            if len(e.parts) == 1 and e.parts[0][0] == "from":       # history[1:]
                self.check_expr(e.parts[0][1], INT)
                return ret()
            if len(e.parts) != 1 or e.parts[0][0] != "at":
                self.error("E0302", "a List takes one index: xs[i] (or a slice xs[a..b])", e)
                return UNKNOWN
            it = self.check_expr(e.parts[0][1], INT)
            if it is not UNKNOWN and it != INT:
                self.error("E0201", "a List index must be an Int", e.parts[0][1], expected="Int", got=str(it),
                           fix=conv_fix(INT, it, e.parts[0][1]))
            if isinstance(e.obj, A.ListLit):
                d = self.dim_of_expr(e.parts[0][1])
                n = len(e.obj.items)
                if d is not None and d.is_const() and not -n <= d.value() < n:
                    self.error("E0301", f"index {d} is out of range for a list of {n}", e.parts[0][1])
            return t.elem
        if len(e.parts) == 1 and e.parts[0][0] == "at":
            it = self.check_expr(e.parts[0][1])
            if isinstance(it, TensorT):          # x[idx] with an index tensor: rows by index (PyTorch spelling of take)
                e.take = True
                if t is UNKNOWN:
                    return UNKNOWN
                if isinstance(t, TensorT) and it.dtype == "bool" and len(it.dims) == 1 and self.py:
                    at = {"line": e.line, "col": e.col}
                    f = A.Name("select", **at)
                    f.builtin = True
                    return self.become(e, A.Call(f, [e.obj, e.parts[0][1]], [], **at))
                if not isinstance(t, TensorT) or not t.dims:
                    self.error("E0302", f"rows by index need a tensor of rank >= 1, got {t}", e)
                    return UNKNOWN
                if it.dtype != "i64" or len(it.dims) != 1:
                    self.error("E0303", "x[idx] needs row indices Tensor[i64, M]", e.parts[0][1],
                               expected="Tensor[i64, M]", got=str(it), python=True)
                    return UNKNOWN
                return TensorT(t.dtype, (it.dims[0],) + t.dims[1:])
        vals = []
        for part in e.parts:
            ds = []
            for b in part[1:]:
                bt = self.check_expr(b, INT)
                if bt is not UNKNOWN and bt != INT and t is not UNKNOWN:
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
                if self.py:
                    n = self.piece(s, en, d, k, e)
                    if n is None:
                        return UNKNOWN
                    dims.append(n)
                    continue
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
                if self.py and s is not None and s.is_const() and s.value() < 0:       # x[-3:]
                    e.py = True
                    s = d + s if d.is_const() and d.value() + s.value() > 0 or not d.is_const() else Dim.const(0)
                n = d - s if s is not None else self.fresh()
                if n.is_const() and n.value() <= 0:
                    self.error("E0301", f"empty slice on dim {k}: {s}: of a dim of size {d}", e)
                    return UNKNOWN
                dims.append(n)
            else:
                (i,) = ds
                if self.py:
                    e.py = True
                    if i is not None and i.is_const() and i.value() < 0 and (not d.is_const() or d.value() + i.value() >= 0):
                        continue
                if i is not None and i.is_const() and (i.value() < 0 or (d.is_const() and i.value() >= d.value())):
                    self.error("E0301", f"index {i} is out of range for dim {k} of size {d}", part[1],
                               expected=f"0 <= i < {d}", got=str(i))
                    return UNKNOWN
        return TensorT(t.dtype, tuple(dims) + t.dims[len(e.parts):])

    # ---- operators
    def check_binary(self, e: A.Binary) -> Ty:
        op = e.op
        if op in ("and", "or") and self.py and not getattr(e, "cond", False):
            lt, rt = self.check_expr(e.left), self.check_expr(e.right)
            if lt == rt and lt != BOOL and isinstance(lt, (Prim, ListT, DictT)):     # name or "unknown"
                e.value = True
                return lt
            if BOOL in (lt, rt):
                lt, rt = self.truth(e, "left"), self.truth(e, "right")
        elif op in ("and", "or"):
            lt, rt = self.truth(e, "left"), self.truth(e, "right")
        else:
            lt, rt = self.check_expr(e.left), self.check_expr(e.right)
        if lt is UNKNOWN or rt is UNKNOWN:
            return UNKNOWN
        if self.py and op in ("+", "-", "*", "/", "<", "<=", ">", ">=", "==", "!=", "**") and lt in (INT, FLOAT) and rt in (INT, FLOAT) \
                and (lt != rt or op == "/" and lt == INT and not getattr(e, "floor", False)):
            if lt == INT and not (op == "**" and rt == INT):
                e.left, lt = self.widen(e.left), FLOAT
            if rt == INT and op != "**":
                e.right, rt = self.widen(e.right), FLOAT
        if op in ("and", "or"):
            for side, t in ((e.left, lt), (e.right, rt)):
                if t != BOOL:
                    self.error("E0201", f"`{op}` needs Bool, got {t}", side, expected="Bool", got=str(t))
            return BOOL
        if op == "in":
            return self.check_in(e, lt, rt)
        if op in ("|", "&", "^", "<<", ">>", "-") and isinstance(lt, DictT) and isinstance(rt, DictT):
            name = {"|": "union", "&": "intersection", "-": "difference"}.get(op)
            if name is not None:
                at = {"line": e.line, "col": e.col}
                return self.become(e, A.Call(A.Field(e.left, name, **at), [e.right], [], **at))
        if op in ("|", "&", "^", "<<", ">>"):
            if lt == rt and (lt == INT or lt == BOOL and op not in ("<<", ">>")):
                return lt
            if self.py and op in ("&", "|", "^") and isinstance(lt, TensorT) and isinstance(rt, TensorT):
                name = {"&": "logical_and", "|": "logical_or", "^": "logical_xor"}[op]
                return self.become(e, A.Call(A.Name(name, line=e.line, col=e.col), [e.left, e.right], [], line=e.line, col=e.col))
            self.error("E0201", f"`{op}` is not defined for {lt} and {rt}", e, python={lt, rt} <= {INT, BOOL})
            return UNKNOWN
        if op == "**":
            return self.check_pow(e, lt, rt)
        if isinstance(lt, TensorT) or isinstance(rt, TensorT):
            return self.tensor_binop(e, lt, rt)
        if op in ("/", "%") and isinstance(e.right, (A.Num, A.FloatLit)) and e.right.value == 0:
            self.error("E0201", "division by zero", e.right)
        if op == "/" and lt == rt and lt in (INT, FLOAT):
            a, b = src_of(e.left), src_of(e.right)
            if getattr(e, "floor", False) and lt == FLOAT:
                self.error("E0201", "`//` rounds down, which is for Ints; these are Floats", e,
                           fix=f"{a} / {b}, or floor({a} / {b}) for an Int", python=True)
        if op == "*" and rt == INT and (isinstance(lt, ListT) or lt == STR):      # [0] * n, "-" * 20
            return lt
        if op == "+" and isinstance(lt, ListT) and isinstance(rt, ListT):
            if not compatible(lt.elem, rt.elem):
                self.error("E0201", f"cannot join {lt} and {rt}", e, expected=str(lt), got=str(rt), python=True)
                return lt
            return merge(lt, rt)
        if op == "@":
            self.error("E0201", "`@` needs two tensors", e, got=f"{lt} @ {rt}")
            return UNKNOWN
        if op in ("==", "!="):
            same = compatible(lt, rt) if isinstance(lt, (ListT, TupleT, DictT)) and plain(lt) and plain(rt) else lt == rt
            if not same or not plain(lt):
                self.error("E0201", f"cannot compare {lt} with {rt}", e, fix=conv_fix(lt, rt, e.right))
            return BOOL
        if op in ("<", "<=", ">", ">="):
            if not (self.py and isinstance(lt, (TupleT, ListT)) and compatible(lt, rt) and orderable(lt) and orderable(rt)) \
                    and (lt != rt or lt not in (INT, FLOAT, STR)):
                self.error("E0201", f"cannot order {lt} and {rt}", e, fix=conv_fix(lt, rt, e.right), python=isinstance(lt, (StructT, DictT)))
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
                   fix="use str(x) to build strings" if STR in (lt, rt) else None, python=isinstance(lt, StructT) or isinstance(rt, StructT) or BOOL in (lt, rt) and {lt, rt} <= {INT, FLOAT, BOOL})
        return UNKNOWN

    def check_in(self, e, lt, rt) -> Ty:
        """`x in xs`, `k in d`, `"ab" in s`."""
        want = rt.elem if isinstance(rt, ListT) else rt.key if isinstance(rt, DictT) else STR if rt == STR else \
            rt.items[0] if self.py and isinstance(rt, TupleT) and rt.items else None
        if want is None:
            self.error("E0201", f"`in` needs a List, Dict or Str on its right, got {rt}", e.right, got=str(rt), python=isinstance(rt, StructT))
        elif not compatible(want, lt) and not (isinstance(rt, TupleT) and any(compatible(t, lt) for t in rt.items)):
            self.error("E0201", f"a {rt} holds {want}, so it can never contain this {lt}", e.left, expected=str(want),
                       got=str(lt), fix=conv_fix(want, lt, e.left))
        return BOOL

    def check_pow(self, e, lt, rt) -> Ty:
        if isinstance(lt, TensorT):
            n = e.right.value if isinstance(e.right, A.Num) else None
            if n is None or not 1 <= n <= 8:
                self.error("E0201", "a tensor can be raised to an Int literal from 1 to 8", e.right, fix="x ** 2")
            return lt
        if lt not in (INT, FLOAT) or rt not in (INT, FLOAT) or (lt == INT and rt == FLOAT):
            self.error("E0201", f"`**` is not defined for {lt} and {rt}", e,
                       fix=conv_fix(FLOAT, INT, e.left) if (lt, rt) == (INT, FLOAT) else None)
            return UNKNOWN
        return lt

    def tensor_binop(self, e, lt, rt) -> Ty:
        op = e.op
        if op == "@":
            if not (isinstance(lt, TensorT) and isinstance(rt, TensorT)):
                self.error("E0201", "`@` needs two tensors", e, got=f"{lt} @ {rt}")
                return UNKNOWN
            return self.matmul(e, lt, rt)
        if isinstance(lt, TensorT) and isinstance(rt, TensorT):
            if lt.dtype != rt.dtype and not self.py:
                self.error("E0303", f"dtype mismatch: {lt.dtype} {op} {rt.dtype}", e,
                           expected=lt.dtype, got=rt.dtype, fix=f"cast({src_of(e.right)}, {lt.dtype})")
                return UNKNOWN
            dims = self.broadcast(e, lt, rt)
            if dims is None:
                return UNKNOWN
            dtype = promoted(lt.dtype, rt.dtype)          # (as PyTorch has it, where numbers mix as in Python)
        else:
            t, s, snode = (lt, rt, e.right) if isinstance(lt, TensorT) else (rt, lt, e.left)
            if s == FLOAT and t.dtype not in FLOAT_DTYPES and self.py and op not in ("//", "%"):
                dims = t.dims
                return TensorT("bool", dims) if op in ("==", "!=", "<", "<=", ">", ">=") else TensorT("f32", dims)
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
        t = self.truth(e, "operand") if e.op == "not" else self.check_expr(e.operand)
        if e.op == "not":
            if t is not UNKNOWN and t != BOOL:
                self.error("E0201", f"`not` needs Bool, got {t}", e.operand)
            return BOOL
        if t is UNKNOWN:
            return UNKNOWN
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
                           expected=str(out), got=str(t), python=True)
                return UNKNOWN
            out = merge(out, t)
        return out

    def check_if(self, e: A.If, expected) -> Ty:
        c = self.truth(e, "cond")
        if not compatible(BOOL, c):
            self.error("E0201", f"`if` condition must be Bool, got {c}", e.cond, expected="Bool", got=str(c))
        then_t = self.check_block(e.then, expected)
        if e.els is None:
            return UNIT
        els_t = self.check_expr(e.els, expected) if isinstance(e.els, A.If) else self.check_block(e.els, expected)
        return self.join(e, "if/else branches", [then_t, els_t], expected)

    def check_match(self, e: A.Match, expected) -> Ty:
        st = self.check_expr(e.subject)
        if isinstance(st, EnumT):
            return self.check_enum_match(e, st, expected)
        if st is not UNKNOWN and not isinstance(st, ResultT):
            self.error("E0201", f"`match` works on a Result or an enum, got {st}", e.subject)
            st = UNKNOWN
        seen, types = set(), []
        for arm in e.arms:
            if arm.kind not in ("ok", "err", "_"):
                self.error("E0201", f"`{arm.kind}` is not a pattern of a Result: use ok(v), err(e) or _", arm)
                arm.binds = None
                arm.kind = "_"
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

    def check_enum_match(self, e: A.Match, st: EnumT, expected) -> Ty:
        variants = self.enum_variants.get(st.name, {})
        e.enum = st.name
        seen, types = set(), []
        for arm in e.arms:
            if arm.kind in seen or "_" in seen:
                self.error("E0102", f"unreachable arm `{arm.kind}`", arm)
            seen.add(arm.kind)
            self.scopes.append({})
            if arm.kind != "_":
                if arm.kind not in variants:
                    s = suggest(arm.kind, list(variants))
                    self.error("E0101", f"enum `{st.name}` has no variant `{arm.kind}`", arm,
                               fix=f"did you mean `{s}`?" if s else "variants: " + ", ".join(variants))
                    for b in arm.binds or []:
                        self.declare(b, UNKNOWN, False, arm)
                else:
                    tys = variants[arm.kind]
                    binds = arm.binds or []
                    if len(binds) != len(tys):
                        pat = arm.kind + (f"({', '.join('x' + str(i) for i in range(len(tys)))})" if tys else "")
                        self.error("E0201", f"`{arm.kind}` holds {len(tys)} value(s), the pattern names {len(binds)}",
                                   arm, fix=f"{pat} => ...")
                    for b, t in zip(binds, tys + [UNKNOWN] * len(binds)):
                        self.declare(b, self.instantiate(t), False, arm)
            if isinstance(arm.body, A.Block):
                types.append(self.check_block(arm.body, expected))
            else:
                types.append(self.check_expr(arm.body, expected))
            self.scopes.pop()
        missing = [v for v in variants if v not in seen]
        if "_" not in seen and missing:
            self.error("E0501", f"match is not exhaustive: missing {', '.join('`' + v + '`' for v in missing)}", e,
                       fix=f"add an arm: {missing[0]}{'(...)' if variants[missing[0]] else ''} => ...  (or _ => ...)")
        return self.join(e, "match arms", types, expected)

    # ---------------------------------------------------------------- structs and enums
    def resolve_user_types(self) -> None:
        for name, sd in self.struct_defs.items():
            fields = {}
            for p in sd.fields:
                if p.name in fields:
                    self.error("E0102", f"struct `{name}` has two fields named `{p.name}`", p)
                fields[p.name] = UNKNOWN if p.type is None and getattr(sd, "cls", False) else self.resolve_type(p.type)
                fields[p.name] = merge(fields[p.name], self.known.get(name, {}).get(p.name, UNKNOWN))
            self.struct_fields[name] = fields
        for name, ed in self.enum_defs.items():
            vs = {}
            for v in ed.variants:
                if v.name in vs:
                    self.error("E0102", f"enum `{name}` has two variants named `{v.name}`", v)
                vs[v.name] = [self.resolve_type(t) for t in v.types]
            if not vs:
                self.error("E0201", f"enum `{name}` needs at least one variant", ed)
            self.enum_variants[name] = vs

    def call_struct(self, name: str, call: A.Call) -> Ty:
        """`Point(x=1.0, y=2.0)`: every field once, by keyword."""
        fields = self.struct_fields.get(name, {})
        if getattr(call, "alloc", False):
            call.kind, call.target = "struct", name
            return StructT(name)
        if f"{name}.new" in self.fns:                    # a class
            return self.call_user(self.fns[f"{name}.new"], call)
        call.kind, call.target = "struct", name
        fix = f"{name}(" + ", ".join(f"{f}=..." for f in fields) + ")"
        if len(call.args) > len(fields):
            self.error("E0202", f"struct `{name}` has {len(fields)} field(s), got {len(call.args)}", call, fix=fix)
            self.check_args_loose(call)
            return StructT(name)
        if call.args:                        # Point(1.0, 2.0): in the order of the declaration
            call.kwargs = list(zip(fields, call.args)) + list(call.kwargs)
            call.args = []
        given = set()
        for k, v in call.kwargs:
            if k not in fields:
                s = suggest(k, list(fields))
                self.error("E0202", f"struct `{name}` has no field `{k}`", v,
                           fix=f"did you mean `{s}`?" if s else fix)
                self.check_expr(v)
                continue
            if k in given:
                self.error("E0202", f"field `{k}` is given twice", v)
            given.add(k)
            want = fields[k]
            t = self.check_expr(v, want)
            if self.fits(want, t):
                call.kwargs = [(a, self.widen(x) if x is v else x) for a, x in call.kwargs]
                t = FLOAT
            if not compatible(want, t):
                self.error("E0201", f"field `{k}` of `{name}` is {want}, got {t}", v, expected=str(want), got=str(t),
                           fix=conv_fix(want, t, v))
        missing = [f for f in fields if f not in given]
        if missing:
            self.error("E0202", f"`{name}(...)` is missing field(s): {', '.join(missing)}", call, fix=fix)
        return StructT(name)

    def enum_value(self, ename: str, vname: str, node, call) -> Ty:
        """`Shape.Circle(1.0)` (call) or `Shape.Empty` (no call)."""
        variants = self.enum_variants.get(ename, {})
        if vname not in variants:
            s = suggest(vname, list(variants))
            self.error("E0101", f"enum `{ename}` has no variant `{vname}`", node,
                       fix=f"did you mean `{s}`?" if s else "variants: " + ", ".join(variants))
            if call is not None:
                self.check_args_loose(call)
            return UNKNOWN
        tys = variants[vname]
        if call is None:
            if tys:
                self.error("E0202", f"`{ename}.{vname}` holds {len(tys)} value(s): pass them", node,
                           fix=f"{ename}.{vname}({', '.join(str(t) for t in tys)})")
            return EnumT(ename)
        call.kind, call.target = "variant", (ename, vname)
        if call.kwargs or len(call.args) != len(tys):
            self.error("E0202", f"`{ename}.{vname}` takes {len(tys)} positional value(s)", call,
                       fix=f"{ename}.{vname}({', '.join(str(t) for t in tys)})" if tys else f"{ename}.{vname}")
            self.check_args_loose(call)
            return EnumT(ename)
        for a, want in zip(call.args, tys):
            t = self.check_expr(a, want)
            if not compatible(want, t):
                self.error("E0201", f"`{ename}.{vname}` holds {want}, got {t}", a, expected=str(want), got=str(t),
                           fix=conv_fix(want, t, a))
        return EnumT(ename)

    # ---------------------------------------------------------------- dicts and strings
    def bi_dict_new(self, name, call, a):
        return DictT(UNKNOWN, UNKNOWN)

    def bi_dict(self, name, call, a):
        e, t = a["pairs"]
        if isinstance(t, ListT) and t.elem is UNKNOWN:
            return DictT(UNKNOWN, UNKNOWN)
        if not (isinstance(t, ListT) and isinstance(t.elem, TupleT) and len(t.elem.items) == 2):
            self.error("E0201", f"`dict` takes a List of pairs, got {t}", e, expected="List[(K, V)]", got=str(t))
            return UNKNOWN
        k, v = t.elem.items
        if k is not UNKNOWN and not key_type(k):
            self.error("E0201", f"Dict keys must be Int, Str or Bool, got {k}", e, expected="Int | Str | Bool", got=str(k), python=True)
            return UNKNOWN
        return DictT(k, v)

    def dict_arg(self, a, name) -> DictT | None:
        e, t = a["d"]
        if not isinstance(t, DictT):
            self.error("E0201", f"`d` of `{name}` must be a Dict, got {t}", e, expected="Dict[K, V]", got=str(t),
                       fix="create one first: var d = dict_new()")
            return None
        return t

    def dict_key(self, a, name, d: DictT) -> bool:
        e, k = a["k"]
        if not key_type(k):
            self.error("E0201", f"Dict keys must be Int, Str or Bool, got {k}", e, expected="Int | Str | Bool", got=str(k), python=True)
            return False
        if d.key is not UNKNOWN and not compatible(d.key, k):
            self.error("E0201", f"the keys of this {d} are {d.key}, got {k}", e, expected=str(d.key), got=str(k),
                       fix=conv_fix(d.key, k, e))
            return False
        return True

    def bi_dict_put(self, name, call, a):
        d = self.dict_arg(a, name)
        if d is None or not self.dict_key(a, name, d):
            return UNKNOWN
        ve, v = a["v"]
        if self.fits(d.val, v):
            call.bound["v"], v = self.widen(ve), FLOAT
        if d.val is not UNKNOWN and not compatible(d.val, v):
            self.error("E0201", f"cannot put {v} in a {d}", ve, expected=str(d.val), got=str(v), fix=conv_fix(d.val, v, ve), python=True)
            return d
        return DictT(merge(d.key, a["k"][1]), merge(d.val, v))

    def bi_dict_get(self, name, call, a):
        d = self.dict_arg(a, name)
        if d is None or not self.dict_key(a, name, d):
            return UNKNOWN
        if "default" in a:
            de, dt = a["default"]
            if d.val == INT and dt == FLOAT and self.py and isinstance(de, A.FloatLit) and de.value == float("inf"):
                return FLOAT                   # dist.get(k, float("inf"))
            if self.fits(d.val, dt):
                call.bound["default"], dt = self.widen(de), FLOAT
            if not compatible(d.val, dt):
                self.error("E0201", f"the values of this {d} are {d.val}, the default is {dt}", de, expected=str(d.val),
                           got=str(dt), fix=conv_fix(d.val, dt, de), python=True)
                return d.val
            return merge(d.val, dt)
        return ResultT(d.val, STR)

    def bi_dict_has(self, name, call, a):
        d = self.dict_arg(a, name)
        if d is not None:
            self.dict_key(a, name, d)
        return BOOL

    def bi_dict_remove(self, name, call, a):
        d = self.dict_arg(a, name)
        if d is None or not self.dict_key(a, name, d):
            return UNKNOWN
        return d

    def bi_dict_keys(self, name, call, a):
        d = self.dict_arg(a, name)
        return ListT(d.key) if d is not None else UNKNOWN

    def bi_dict_values(self, name, call, a):
        d = self.dict_arg(a, name)
        return ListT(d.val) if d is not None else UNKNOWN

    def bi_text(self, name, call, a):
        """Pure functions on Str: their argument and result types are in TEXT_SIGS."""
        want, ret = TEXT_SIGS[name]
        ok = True
        for (k, (e, t)), w in zip(a.items(), want):
            if not compatible(w, t):
                self.error("E0201", f"`{k}` of `{name}` must be {w}, got {t}", e, expected=str(w), got=str(t),
                           fix=conv_fix(w, t, e) or ("str(x) makes a Str" if w == STR else None))
                ok = False
        if name == "re_findall":        # one group or none: strings; more: tuples
            e = a["pattern"][0]
            if not isinstance(e, A.StrLit):
                return ListT(UNKNOWN)
            n = len(re.findall(r"(?<!\\)\((?!\?)", re.sub(r"\[[^\]]*\]", "", e.value)))
            ret = ListT(TupleT((STR,) * n)) if n > 1 else ret
        return ret if ok else UNKNOWN

    def check_try(self, e: A.Try) -> Ty:
        t = self.check_expr(e.expr)
        if t is UNKNOWN:
            return UNKNOWN
        if getattr(e, "py", False) and not isinstance(t, ResultT):     # int(x) of a number: nothing can fail
            return self.become(e, e.expr)
        if getattr(e, "need", False):
            return t.ok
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


# Python's method names, by the type they are called on (`s.split(",")` is `str_split(s, ",")`)
METHOD_NAMES = {
    "Str": {"split": "str_split", "join": "str_join", "strip": "str_trim", "lower": "str_lower", "upper": "str_upper",
            "replace": "str_replace", "startswith": "str_starts_with", "endswith": "str_ends_with", "find": "str_find",
            "splitlines": "str_lines", "isdigit": "str_is_digit", "isalpha": "str_is_alpha"},
    "DictT": {"items": "items", "get": "dict_get", "keys": "dict_keys", "values": "dict_values", "remove": "dict_remove"},
}

STATEMENTS = {"append": "xs.append(x) as a statement on a variable, or push(xs, x) for the new list",
              "extend": "xs.extend(ys) as a statement on a variable, or xs + ys for the new list",
              "sort": "xs.sort() as a statement on a variable, or sorted(xs)",
              "reverse": "xs.reverse() as a statement on a variable, or reversed(xs)",
              "pop": "x = xs.pop() (or xs.pop(0)) as a statement on a variable"}

OVER_ITEMS = {"sorted", "max", "min", "any", "all", "enumerate", "zip", "reversed"}

PY_TYPES = {"int": "Int", "float": "Float", "bool": "Bool", "str": "Str", "list": "List", "dict": "Dict"}

CORE_BUILTINS = {n for n in BUILTINS if n.startswith(("dict", "str_", "parse_"))} | {
    "print", "len", "ok", "err", "str", "int", "float", "sum", "max", "min", "abs", "round", "sorted", "reversed",
    "enumerate", "zip", "items", "push", "any", "all", "assert", "format", "read_file", "write_file", "http_get"}

PYTHON_NAMES = CORE_BUILTINS - {"push", "items", "ok", "err"} - {n for n in BUILTINS if n.startswith(("dict_", "str_", "parse_"))}

RESERVED_TYPES = {"Tensor", "Result", "List", "Dict", "Optim"}

TEXT_SIGS = {
    "str_split": ([STR, STR], ListT(STR)), "str_join": ([ListT(STR), STR], STR), "str_trim": ([STR], STR),
    "str_lower": ([STR], STR), "str_upper": ([STR], STR), "str_contains": ([STR, STR], BOOL),
    "str_starts_with": ([STR, STR], BOOL), "str_ends_with": ([STR, STR], BOOL),
    "str_replace": ([STR, STR, STR], STR), "str_find": ([STR, STR], INT), "str_slice": ([STR, INT, INT], STR),
    "str_is_digit": ([STR], BOOL), "str_is_alpha": ([STR], BOOL), "ord": ([STR], INT), "chr": ([INT], STR),
    "str_lines": ([STR], ListT(STR)), "parse_int": ([STR], ResultT(INT, STR)),
    "parse_float": ([STR], ResultT(FLOAT, STR)),
    "print_text": ([STR], UNIT), "print_error": ([STR], UNIT), "re_sub": ([STR, STR, STR], STR),
    "re_split": ([STR, STR], ListT(STR)), "re_findall": ([STR, STR], ListT(STR)),
    "re_match": ([STR, STR, INT], ListT(STR)), "re_fullmatch": ([STR, STR], ListT(STR)), "re_search": ([STR, STR], ListT(STR)),
    "re_finditer": ([STR, STR], ListT(ListT(STR))),
    "re_start": ([ListT(STR)], INT), "re_end": ([ListT(STR)], INT), "re_span": ([ListT(STR)], TupleT((INT, INT))),
}

BI_GROUPS = {
    **{n: "text" for n in TEXT_SIGS},
    "round_to": "rounding", "floor": "rounding", "ceil": "rounding", "sin": "rounding", "cos": "rounding",
    "relu": "elementwise", "gelu": "elementwise", "sigmoid": "elementwise", "tanh": "elementwise",
    "exp": "elementwise", "log": "elementwise", "sqrt": "elementwise", "abs": "elementwise", "round": "elementwise", "softmax": "elementwise", "log_softmax": "elementwise",
    "sum": "reduce", "mean": "reduce", "std": "reduce", "argmax": "reduce", "max": "reduce", "min": "reduce",
    "randn": "creation", "randint": "creation", "zeros": "creation", "ones": "creation",
    "cross_entropy": "classify", "accuracy": "classify",
    "sgd": "optim", "adam": "optim", "adamw": "optim",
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
