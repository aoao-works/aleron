"""Classes that hold values: what `dataclasses` does, without loading it (it loads `inspect`), and with no work done
for a class before its first value is made. A program starts with this."""
from __future__ import annotations

NONE = object()


class field:
    """The value of a field that starts as something new: field(default_factory=list)"""

    def __init__(self, default_factory):
        self.make = default_factory


def dataclass(cls=None, *, eq: bool = True, frozen: bool = False, kw_only: bool = False):
    if cls is None:
        return lambda c: dataclass(c, eq=eq, frozen=frozen, kw_only=kw_only)
    fields: dict = {}                        # name -> (its first value, only by name?)
    for b in reversed(cls.__mro__[1:]):
        fields.update(b.__dict__.get("__fields__", ()))
    for name in cls.__annotations__:
        first = cls.__dict__.get(name, NONE)
        if isinstance(first, field):
            delattr(cls, name)
        fields[name] = (first, kw_only)
    cls.__fields__ = fields

    def __init__(self, *a, **k):
        finish(cls, eq, frozen)
        cls.__init__(self, *a, **k)

    cls.__init__ = __init__
    return cls


def finish(cls, eq: bool, frozen: bool) -> None:
    space = {"NONE": NONE}
    by_place, by_name, body = [], [], []
    for name, (first, only) in cls.__fields__.items():
        value = name
        if first is NONE:
            p = name
        else:
            space["_" + name] = first.make if isinstance(first, field) else first
            p = f"{name}=NONE" if isinstance(first, field) else f"{name}=_{name}"
            if isinstance(first, field):
                value = f"_{name}() if {name} is NONE else {name}"
        (by_name if only else by_place).append(p)
        body.append(f"    self.{name} = {value}\n")
    args = ", ".join(["self", *by_place, *(["*", *by_name] if by_name else [])])
    code = f"def __init__({args}):\n{''.join(body) or '    pass'}\n"

    def all_of(x):
        return "(" + "".join(f"{x}.{n}, " for n in cls.__fields__) + ")"

    code += f"def __repr__(self):\n    return f'{cls.__qualname__}({', '.join(f'{n}={{self.{n}!r}}' for n in cls.__fields__)})'\n"
    if eq:
        code += "def __eq__(self, o):\n    return " + all_of("self") + " == " + all_of("o") + \
                " if o.__class__ is self.__class__ else NotImplemented\n"
        if frozen:
            code += f"def __hash__(self):\n    return hash({all_of('self')})\n"
    exec(code, space)
    cls.__init__ = space["__init__"]
    for n in ("__repr__", "__eq__", "__hash__"):
        if n in space and cls.__dict__.get(n) is None:
            setattr(cls, n, space[n])
    if eq and not frozen and "__hash__" not in cls.__dict__:
        cls.__hash__ = None


def replace(x, **new):
    return type(x)(**{n: getattr(x, n) for n in type(x).__fields__} | new)


def is_dataclass(x) -> bool:
    return hasattr(x, "__fields__")


def fields(x):
    return tuple(type(x).__fields__)
