"""AST. Every node carries line/col; expressions get `.ty` from the checker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(kw_only=True, eq=False)
class Node:
    line: int = 0
    col: int = 0


# ---- dimension expressions (inside types) ----
@dataclass(eq=False)
class DNum(Node):
    value: int


@dataclass(eq=False)
class DSym(Node):
    name: str


@dataclass(eq=False)
class DBin(Node):
    op: str
    left: Any
    right: Any


# ---- type expressions ----
@dataclass(eq=False)
class TensorType(Node):
    dtype: str
    dims: list


@dataclass(eq=False)
class TupleType(Node):
    items: list


@dataclass(eq=False)
class TypeName(Node):
    name: str
    args: list


# ---- items ----
@dataclass(eq=False)
class Param(Node):
    name: str
    type: Any
    default: Any = None     # a literal: the value when a call leaves the argument out


@dataclass(eq=False)
class EffectDecl(Node):
    name: str
    arg: str | None


@dataclass(eq=False)
class ModelField(Node):
    name: str
    kind: str
    args: list          # dimension expressions
    kwargs: dict        # name -> dimension expression
    arrow: bool         # written as `a -> b`
    has_parens: bool


@dataclass(eq=False)
class ModelDef(Node):
    name: str
    fields: list
    params: Any = None  # `model Bag(vocab: Int) { ... }`: Int sizes given when the model is created
    methods: list = None  # `fn forward(self, x) { ... }` inside the model: FnDefs named `Model.forward`


@dataclass(eq=False)
class StructDef(Node):
    name: str
    fields: list        # [Param]: `struct Point { x: Float, y: Float }`


@dataclass(eq=False)
class Variant(Node):
    name: str
    types: list         # payload types; [] for a variant without data


@dataclass(eq=False)
class EnumDef(Node):
    name: str
    variants: list      # [Variant]: `enum Shape { Circle(Float), Rect(Float, Float), Empty }`


@dataclass(eq=False)
class FnDef(Node):
    name: str
    params: list
    ret: Any            # type expression or None (= Unit)
    effects: list
    body: Any


@dataclass(eq=False)
class ApiMethod(Node):
    name: str
    params: list
    ret: Any
    path: str


@dataclass(eq=False)
class ApiDef(Node):
    name: str
    base: str
    methods: list


@dataclass(eq=False)
class ConstDef(Node):
    name: str
    value: Any          # `const SIDE = 12`: a literal, or + - * / of literals and other consts


@dataclass(eq=False)
class Use(Node):
    path: str           # `use "lib.ale"`: the top-level items of another file (relative to this one)


@dataclass(eq=False)
class Program(Node):
    items: list


# ---- statements ----
@dataclass(eq=False)
class Block(Node):
    stmts: list


@dataclass(eq=False)
class Declare(Node):
    """A variable whose first assignments are in the branches of the `if` / `match` below (see scopes.py)."""
    name: str


@dataclass(eq=False)
class Let(Node):
    name: str
    mutable: bool
    type: Any
    value: Any


@dataclass(eq=False)
class LetTuple(Node):
    names: list         # `let (a, b) = e`; `_` ignores an item
    value: Any


@dataclass(eq=False)
class Assign(Node):
    name: str
    value: Any


@dataclass(eq=False)
class AssignAt(Node):
    """`xs[i] = e`, `d[k] = e`, `p.x = e`, `grid[i][j] = e`: the variable `name` gets a new value that differs at
    one place. path: [("at", index expr) | ("field", field name)]."""
    name: str
    path: list
    value: Any
    target: Any = None  # the same place as an expression (`xs[i]`): its type is the type `value` must have


@dataclass(eq=False)
class For(Node):
    var: str
    start: Any
    end: Any
    body: Any
    names: list = None  # `for (a, b) in pairs`: the items of each tuple
    step: Any = None    # `for i in range(a, b, step)`


@dataclass(eq=False)
class While(Node):
    cond: Any
    body: Any


@dataclass(eq=False)
class ForBatch(Node):
    names: list         # `for (xb, yb) in batches((x, y), size=32, seed=e) { ... }`; one name for one tensor
    call: Any           # the `batches(...)` Call
    body: Any


@dataclass(eq=False)
class Return(Node):
    value: Any


@dataclass(eq=False)
class Raise(Return):
    """`raise ValueError("...")`; `raise` alone (kind None) raises the caught one again. `value` is always None."""
    kind: str = None
    msg: Any = None


@dataclass(eq=False)
class Handler(Node):
    kinds: list         # exception names; [] catches every one
    bind: str | None    # `as e`: the message
    body: Any


@dataclass(eq=False)
class Attempt(Node):
    """`try: ... except E as e: ... else: ... finally: ...`"""
    body: Any
    handlers: list
    els: Any = None
    final: Any = None


@dataclass(eq=False)
class Nonlocal(Node):
    """`nonlocal n` / `global n` (lift.py)."""
    names: list


@dataclass(eq=False)
class ExcDef(Node):
    """`class NotFound(Exception): pass`"""
    name: str
    base: str


@dataclass(eq=False)
class Break(Node):
    pass


@dataclass(eq=False)
class Continue(Node):
    pass


@dataclass(eq=False)
class NoneLit(Node):
    """`None`. Its type fits any other."""


@dataclass(eq=False)
class IsNone(Node):
    """`x is None` / `x is not None`."""
    expr: Any
    negated: bool


@dataclass(eq=False)
class UnitLit(Node):
    """`()`, the only value of type Unit."""


@dataclass(eq=False)
class ExprStmt(Node):
    expr: Any


# ---- expressions ----
@dataclass(eq=False)
class Num(Node):
    value: int


@dataclass(eq=False)
class FloatLit(Node):
    value: float
    text: str


@dataclass(eq=False)
class StrLit(Node):
    value: str


@dataclass(eq=False)
class BoolLit(Node):
    value: bool


@dataclass(eq=False)
class Name(Node):
    name: str


@dataclass(eq=False)
class TupleLit(Node):
    items: list


@dataclass(eq=False)
class ListLit(Node):
    items: list


@dataclass(eq=False)
class ListComp(Node):
    """`[e for x in xs if c]`, `[e for i in a..b]`."""
    elt: Any
    var: str
    start: Any
    end: Any
    cond: Any
    names: list = None
    step: Any = None
    flat: bool = False  # `[e for r in g for x in r]`: elt is the inner list, whose items are this list's


@dataclass(eq=False)
class Lambda(Node):
    """`key=lambda x: e` of sorted / max / min (there are no function values elsewhere)."""
    var: str
    body: Any


@dataclass(eq=False)
class Field(Node):
    obj: Any
    name: str


@dataclass(eq=False)
class Call(Node):
    func: Any
    args: list
    kwargs: list        # [(name, expr)]


@dataclass(eq=False)
class Binary(Node):
    op: str
    left: Any
    right: Any


@dataclass(eq=False)
class Unary(Node):
    op: str
    operand: Any


@dataclass(eq=False)
class If(Node):
    cond: Any
    then: Any
    els: Any            # Block | If | None


@dataclass(eq=False)
class Arm(Node):
    kind: str           # ok | err | _ | an enum variant's name
    bind: str | None
    body: Any           # expression or Block
    binds: list = None  # an enum variant's payload names: `Rect(w, h) => ...`


@dataclass(eq=False)
class Match(Node):
    subject: Any
    arms: list


@dataclass(eq=False)
class Try(Node):
    expr: Any


@dataclass(eq=False)
class Slice(Node):
    """x[start..end]: rows start (inclusive) to end (exclusive) along dim 0."""
    obj: Any
    start: Any
    end: Any


@dataclass(eq=False)
class Index(Node):
    """x[.., 1, 0..4]: one part per leading dim: ("all",), ("range", start, end) or ("at", i) (drops the dim)."""
    obj: Any
    parts: list


def pos(tok) -> dict:
    return {"line": tok.line, "col": tok.col}


def expr_key(e):
    """A structural key of an expression: equal for the same names, literals and operators."""
    if isinstance(e, Name):
        return e.name
    if isinstance(e, (Num, FloatLit)):
        return e.value
    if isinstance(e, StrLit):
        return ("str", e.value)
    if isinstance(e, Field):
        return ("field", expr_key(e.obj), e.name)
    if isinstance(e, Binary):
        return (e.op, expr_key(e.left), expr_key(e.right))
    if isinstance(e, Unary):
        return (e.op, expr_key(e.operand))
    return ("at", e.line, e.col)


def src_of(e) -> str:
    """Short source-like rendering of an expression, for messages."""
    if isinstance(e, Name):
        return e.name
    if isinstance(e, Field):
        return f"{src_of(e.obj)}.{e.name}"
    if isinstance(e, Call):
        return f"{src_of(e.func)}(...)"
    if isinstance(e, (Slice, Index)):
        return f"{src_of(e.obj)}[..]"
    if isinstance(e, Num):
        return str(e.value)
    if isinstance(e, FloatLit):
        return e.text
    if isinstance(e, StrLit):
        return f'"{e.value}"'
    return "<expr>"
