"""Types."""
from __future__ import annotations

from dataclasses import dataclass

from .dims import Dim, shape_str

DTYPES = ("f32", "f64", "i64", "i32", "bool")
FLOAT_DTYPES = ("f32", "f64")


class Ty:
    pass


@dataclass(frozen=True)
class Prim(Ty):
    name: str

    def __str__(self):
        return self.name


INT, FLOAT, BOOL, STR, UNIT = (Prim(n) for n in ("Int", "Float", "Bool", "Str", "Unit"))
PRIMS = {p.name: p for p in (INT, FLOAT, BOOL, STR, UNIT)}


class _Unknown(Ty):
    """Result of an expression that already produced an error. Compatible with anything."""

    def __str__(self):
        return "?"


class _Never(Ty):
    """Type of a block that always returns."""

    def __str__(self):
        return "Never"


UNKNOWN = _Unknown()
NEVER = _Never()


@dataclass(frozen=True)
class TensorT(Ty):
    dtype: str
    dims: tuple

    def __str__(self):
        if not self.dims:
            return f"Tensor[{self.dtype}]"
        return f"Tensor[{self.dtype}, " + ", ".join(str(d) for d in self.dims) + "]"

    @property
    def shape(self) -> str:
        return shape_str(self.dims)


@dataclass(frozen=True)
class ResultT(Ty):
    ok: Ty
    err: Ty

    def __str__(self):
        return f"Result[{self.ok}, {self.err}]"


@dataclass(frozen=True)
class TupleT(Ty):
    items: tuple

    def __str__(self):
        return "(" + ", ".join(str(t) for t in self.items) + ")"


@dataclass(frozen=True)
class ListT(Ty):
    """A list of values of one type (`var h = []`, `h = push(h, acc)`): per-epoch metrics, results of a sweep.
    elem is UNKNOWN until the first push says what the list holds."""
    elem: Ty

    def __str__(self):
        return f"List[{self.elem}]" if self.elem is not UNKNOWN else "List[_]"


@dataclass(frozen=True)
class DictT(Ty):
    """A map from Int/Str/Bool keys to values of one type (`var d = dict_new()`, `d = dict_put(d, k, v)`).
    key and val are UNKNOWN until the first dict_put says what the dict holds."""
    key: Ty
    val: Ty

    def __str__(self):
        k = "_" if self.key is UNKNOWN else str(self.key)
        v = "_" if self.val is UNKNOWN else str(self.val)
        return f"Dict[{k}, {v}]"


@dataclass(frozen=True)
class StructT(Ty):
    """A record declared with `struct Name { field: Type, ... }`."""
    name: str

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class EnumT(Ty):
    """A sum type declared with `enum Name { Variant(Type, ...), Other }`."""
    name: str

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class ModelT(Ty):
    name: str
    args: tuple = ()     # ((param, Dim), ...) for `model Bag(vocab: Int)`; () when the sizes are not known

    def __str__(self):
        return self.name + (f"({', '.join(f'{k}={v}' for k, v in self.args)})" if self.args else "")


@dataclass(frozen=True)
class OptimT(Ty):
    model: str

    def __str__(self):
        return f"Optim[{self.model}]"


@dataclass(frozen=True)
class LayerT(Ty):
    kind: str
    args: tuple
    kw: tuple  # ((name, int), ...)

    def opt(self, name: str) -> int:
        return dict(self.kw)[name]

    def __str__(self):
        if self.kind in ("Linear", "Embedding"):
            return f"{self.kind}({self.args[0]} -> {self.args[1]})"
        if self.kind == "Conv2d":
            k, s, p = self.opt("k"), self.opt("stride"), self.opt("pad")
            return f"Conv2d({self.args[0]} -> {self.args[1]}, k={k}, stride={s}, pad={p})"
        return f"{self.kind}({self.args[0]})"


@dataclass(frozen=True)
class ApiT(Ty):
    name: str

    def __str__(self):
        return f"api {self.name}"


@dataclass(frozen=True)
class DTypeT(Ty):
    name: str

    def __str__(self):
        return "DType"


@dataclass(frozen=True)
class ShapeT(Ty):
    dims: tuple

    def __str__(self):
        return "Shape" + shape_str(self.dims)


def wild(sym) -> bool:
    """`?` or `?R` written in a type (a size known only at run time); not a fresh unknown like `?3`."""
    return sym is not None and sym.startswith("?") and not sym[1:].isdigit()


def compatible(expected: Ty, got: Ty) -> bool:
    if expected is UNKNOWN or got is UNKNOWN or expected is NEVER or got is NEVER:
        return True
    if isinstance(expected, ResultT):
        return isinstance(got, ResultT) and compatible(expected.ok, got.ok) and compatible(expected.err, got.err)
    if isinstance(expected, ListT):
        return isinstance(got, ListT) and compatible(expected.elem, got.elem)
    if isinstance(expected, DictT):
        return isinstance(got, DictT) and compatible(expected.key, got.key) and compatible(expected.val, got.val)
    if isinstance(expected, TupleT):
        return (isinstance(got, TupleT) and len(expected.items) == len(got.items)
                and all(compatible(a, b) for a, b in zip(expected.items, got.items)))
    if isinstance(expected, ModelT):
        return (isinstance(got, ModelT) and expected.name == got.name
                and (not expected.args or not got.args
                     or all(a == b or wild(a.as_symbol()) or wild(b.as_symbol())
                            for (_, a), (_, b) in zip(expected.args, got.args))))
    if isinstance(expected, TensorT):
        return (isinstance(got, TensorT) and expected.dtype == got.dtype
                and len(expected.dims) == len(got.dims)
                and all(a == b or wild(a.as_symbol()) or wild(b.as_symbol()) for a, b in zip(expected.dims, got.dims)))
    return expected == got


def ty_syms(t: Ty) -> set:
    if isinstance(t, TensorT):
        return set().union(*(d.symbols() for d in t.dims)) if t.dims else set()
    if isinstance(t, ResultT):
        return ty_syms(t.ok) | ty_syms(t.err)
    if isinstance(t, TupleT):
        return set().union(*(ty_syms(i) for i in t.items))
    if isinstance(t, ListT):
        return ty_syms(t.elem)
    if isinstance(t, DictT):
        return ty_syms(t.key) | ty_syms(t.val)
    if isinstance(t, ModelT):
        return set().union(*(d.symbols() for _, d in t.args)) if t.args else set()
    return set()


def subst_ty(t: Ty, m: dict) -> Ty:
    if isinstance(t, TensorT):
        return TensorT(t.dtype, tuple(d.subst(m) for d in t.dims))
    if isinstance(t, ResultT):
        return ResultT(subst_ty(t.ok, m), subst_ty(t.err, m))
    if isinstance(t, TupleT):
        return TupleT(tuple(subst_ty(i, m) for i in t.items))
    if isinstance(t, ListT):
        return ListT(subst_ty(t.elem, m))
    if isinstance(t, DictT):
        return DictT(subst_ty(t.key, m), subst_ty(t.val, m))
    if isinstance(t, ModelT) and t.args:
        return ModelT(t.name, tuple((k, d.subst(m)) for k, d in t.args))
    return t


def merge(a: Ty, b: Ty) -> Ty:
    """Prefer the more informative of two compatible types."""
    if a is UNKNOWN or a is NEVER:
        return b
    if isinstance(a, ResultT) and isinstance(b, ResultT):
        return ResultT(merge(a.ok, b.ok), merge(a.err, b.err))
    if isinstance(a, TupleT) and isinstance(b, TupleT):
        return TupleT(tuple(merge(x, y) for x, y in zip(a.items, b.items)))
    if isinstance(a, ListT) and isinstance(b, ListT):
        return ListT(merge(a.elem, b.elem))
    if isinstance(a, DictT) and isinstance(b, DictT):
        return DictT(merge(a.key, b.key), merge(a.val, b.val))
    return a
