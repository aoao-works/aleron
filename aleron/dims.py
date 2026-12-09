"""Symbolic dimensions as polynomials in normal form, so `B*T` == `T*B`."""
from __future__ import annotations


class Dim:
    __slots__ = ("terms",)

    def __init__(self, terms: dict | None = None):
        # monomial (sorted tuple of symbol names) -> integer coefficient
        self.terms = {k: v for k, v in (terms or {}).items() if v != 0}

    @staticmethod
    def const(n: int) -> "Dim":
        return Dim({(): n})

    @staticmethod
    def sym(name: str) -> "Dim":
        return Dim({(name,): 1})

    def __add__(self, o: "Dim") -> "Dim":
        t = dict(self.terms)
        for k, v in o.terms.items():
            t[k] = t.get(k, 0) + v
        return Dim(t)

    def __neg__(self) -> "Dim":
        return Dim({k: -v for k, v in self.terms.items()})

    def __sub__(self, o: "Dim") -> "Dim":
        return self + (-o)

    def __mul__(self, o: "Dim") -> "Dim":
        t: dict = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in o.terms.items():
                k = tuple(sorted(k1 + k2))
                t[k] = t.get(k, 0) + v1 * v2
        return Dim(t)

    def is_const(self) -> bool:
        return all(k == () for k in self.terms)

    def value(self) -> int:
        return self.terms.get((), 0)

    def as_symbol(self) -> str | None:
        if len(self.terms) == 1:
            (k, v), = self.terms.items()
            if v == 1 and len(k) == 1:
                return k[0]
        return None

    def symbols(self) -> set:
        return {s for k in self.terms for s in k}

    def subst(self, m: dict) -> "Dim":
        out = Dim.const(0)
        for k, v in self.terms.items():
            term = Dim.const(v)
            for s in k:
                term = term * (m[s] if s in m else Dim.sym(s))
            out = out + term
        return out

    def div_exact(self, n: int) -> "Dim | None":
        if all(v % n == 0 for v in self.terms.values()):
            return Dim({k: v // n for k, v in self.terms.items()})
        return None

    def div_by(self, o: "Dim") -> "Dim | None":
        """self / o when o is one monomial (c * syms) dividing every term exactly; else None."""
        if len(o.terms) != 1:
            return None
        (mono, c), = o.terms.items()
        if c == 0:
            return None
        out = {}
        for k, v in self.terms.items():
            rest = list(k)
            for s in mono:
                if s not in rest:
                    return None
                rest.remove(s)
            if v % c:
                return None
            out[tuple(sorted(rest))] = v // c
        return Dim(out)

    def __eq__(self, o) -> bool:
        return isinstance(o, Dim) and self.terms == o.terms

    def __hash__(self) -> int:
        return hash(frozenset(self.terms.items()))

    def __str__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for k in sorted(self.terms, key=lambda k: (-len(k), k)):
            v = self.terms[k]
            if not k:
                parts.append(str(v))
            elif v == 1:
                parts.append("*".join(k))
            elif v == -1:
                parts.append("-" + "*".join(k))
            else:
                parts.append(f"{v}*" + "*".join(k))
        return "+".join(parts).replace("+-", "-")

    __repr__ = __str__


ONE = Dim.const(1)


def product(dims) -> Dim:
    out = ONE
    for d in dims:
        out = out * d
    return out


def shape_str(dims) -> str:
    return "[" + ", ".join(str(d) for d in dims) + "]"
