"""The part of Python's standard library that programs use most, for programs in Python's spelling.

An import needs nothing of its own: the parser reads `math.gcd(a, b)`, or `gcd(a, b)` after `from math import gcd`,
as a call of the fn `_gcd` below (or of a builtin). Only the fns that a program uses are added to it; from there on
they are fns of the program, checked and compiled with the rest.
"""
from __future__ import annotations

import copy
import re

from . import ast as A
from .builtins import BUILTINS

EXCEPTIONS = {"Exception", "BaseException", "ValueError", "KeyError", "IndexError", "TypeError", "ZeroDivisionError",
              "ArithmeticError", "OverflowError", "LookupError", "RuntimeError", "RecursionError", "OSError", "IOError",
              "FileNotFoundError", "PermissionError", "UnicodeDecodeError", "SyntaxError", "AssertionError", "EOFError",
              "NotImplementedError", "SystemExit", "StopIteration", "AttributeError", "NameError"}

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
# module -> {name: the fn below, a builtin, or a value}
MODULES = {
    "math": {"sqrt": "sqrt", "exp": "exp", "log": "log", "floor": "floor", "ceil": "ceil", "sin": "sin", "cos": "cos",
             "fabs": "_fabs", "pi": 3.141592653589793, "e": 2.718281828459045, "inf": float("inf"), "gcd": "_gcd",
             "lcm": "_lcm", "isqrt": "_isqrt", "prod": "_prod", "hypot": "_hypot", "log2": "_log2", "log10": "_log10",
             "factorial": "_factorial", "comb": "_comb", "pow": "_float_pow", "tau": 6.283185307179586},
    "sys": {"exit": "_exit", "setrecursionlimit": "_nothing", "maxsize": 2 ** 63 - 1, "stderr": "_stderr", "stdout": "_stdout"},
    "collections": {"deque": "_deque", "defaultdict": "default_dict", "Counter": "counter", "OrderedDict": "dict"},
    "heapq": {"heappush": "_heappush", "heappop": "_heappop", "heapify": "_heapify", "heappushpop": "_heappushpop"},
    "bisect": {"bisect_left": "_bisect_left", "bisect_right": "_bisect_right", "bisect": "_bisect_right",
               "insort": "_insort"},
    "itertools": {"accumulate": "_accumulate", "combinations": "_combinations", "permutations": "_permutations",
                  "product": "_product", "chain": "_chain"},
    "csv": {"reader": "_csv", "DictReader": "_csv_dicts"},
    "string": {"ascii_lowercase": _LETTERS, "ascii_uppercase": _LETTERS.upper(),
               "ascii_letters": _LETTERS + _LETTERS.upper(), "digits": "0123456789"},
    "re": {"findall": "re_findall", "sub": "re_sub", "split": "re_split", "compile": "_regex",
           "match": "re_match", "fullmatch": "re_fullmatch", "search": "re_search", "finditer": "re_finditer"},
    "typing": {}, "__future__": {}, "dataclasses": {}, "abc": {}, "fractions": {}, "decimal": {}, "functools": {},
}
IGNORED = {"typing", "__future__", "abc", "dataclasses"}

SOURCE = '''
def _fabs(x): abs(x) * 1.0

def _gcd(a, b):
    a, b = abs(a), abs(b)
    while b > 0:
        a, b = b, a % b
    return a

def _lcm(a, b):
    if a == 0 or b == 0: return 0
    return abs(a * b) // _gcd(a, b)

def _isqrt(n):
    if n < 2: return n
    x = n
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + n // x) // 2
    return x

def _prod(xs):
    out = 1
    for x in xs: out *= x
    return out

def _hypot(a, b): sqrt(float(a * a + b * b))
def _log2(x): log(x) / log(2.0)
def _log10(x): log(x) / log(10.0)
def _float_pow(a, b): float(a) ** float(b)

def _factorial(n):
    out = 1
    for i in range(2, n + 1): out *= i
    return out

def _comb(n, k):
    if k < 0 or k > n: return 0
    out = 1
    for i in range(min(k, n - k)): out = out * (n - i) // (i + 1)
    return out

def _nothing(x): return
def _divmod(a, b):
    q = a // b
    return q, a % b
def _regex(x): x

def _heappush(h, x):
    h.append(x)
    i = len(h) - 1
    while i > 0:
        p = (i - 1) // 2
        if not h[i] < h[p]: break
        h[i], h[p] = h[p], h[i]
        i = p

def _sift_down(h, start):
    i = start
    n = len(h)
    while 2 * i + 1 < n:
        c = 2 * i + 1
        if c + 1 < n and h[c + 1] < h[c]: c += 1
        if not h[c] < h[i]: break
        h[i], h[c] = h[c], h[i]
        i = c

def _heappop(h):
    top = h[0]
    last = h.pop()
    if len(h) > 0:
        h[0] = last
        _sift_down(h, 0)
    return top

def _heappushpop(h, x):
    _heappush(h, x)
    return _heappop(h)

def _heapify(h):
    for i in range(len(h) // 2 - 1, -1, -1): _sift_down(h, i)

def _bisect_left(xs, x):
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < x: lo = mid + 1
        else: hi = mid
    return lo

def _bisect_right(xs, x):
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if x < xs[mid]: hi = mid
        else: lo = mid + 1
    return lo

def _insort(xs, x):
    xs.insert(_bisect_right(xs, x), x)

def _accumulate(xs):
    out = []
    for x in xs: out.append(x if len(out) == 0 else out[-1] + x)
    return out

def _chain(xs, ys): [x for x in xs] + [y for y in ys]

def _lines(text):
    out = []
    for line in text.split("\\n"): out.append(line + "\\n")
    if out[-1] == "\\n": out.pop()
    else: out[-1] = out[-1][:-1]
    return out

def _csv(lines):
    out = []
    row = []
    field = ""
    quoted = False
    for line in lines:
        i = 0
        while i < len(line):
            c = line[i]
            if quoted:
                if c == '"' and line[i + 1:i + 2] == '"':
                    field += '"'
                    i += 1
                elif c == '"': quoted = False
                else: field += c
            elif c == '"': quoted = True
            elif c == ",":
                row.append(field)
                field = ""
            elif c != "\\n" and c != "\\r": field += c
            i += 1
        if not quoted:
            row.append(field)
            out.append([] if len(row) == 1 and row[0] == "" else row)
            row = []
            field = ""
    return out

def _csv_dicts(lines):
    rows = [r for r in _csv(lines) if len(r) > 0]
    return [dict(zip(rows[0], r)) for r in rows[1:]]
'''

# kinds of `defaultdict(...)`
DEFAULTS = {"int": "int", "float": "float", "str": "str", "list": "list", "dict": "dict", "set": "dict", "bool": "bool"}

_fns: dict = {}


def item(x, at: dict):
    """What `math.x` stands for."""
    if isinstance(x, float):
        return A.FloatLit(x, "1e999" if x == float("inf") else repr(x), **at)
    if isinstance(x, int):
        return A.Num(x, **at)
    if " " in x or len(x) > 20 or x.isdigit():
        return A.StrLit(x, **at)
    n = A.Name(x, **at)
    if x in BUILTINS:
        n.builtin = True
    return n


def need(call) -> A.Try:
    """`call` gives a Result; its error ends the program, or the `try` around it."""
    t = A.Try(call, line=call.line, col=call.col)
    t.need = True
    return t


def factory(e) -> str | None:
    """The kind of value that `defaultdict(e)` makes: "int", "list", "dict:int", ..."""
    if isinstance(e, A.Name):
        return DEFAULTS.get(e.name)
    if isinstance(e, A.Lambda) and e.var is None:
        b = e.body
        if isinstance(b, A.Num) and b.value == 0:
            return "int"
        if isinstance(b, A.FloatLit) and b.value == 0:
            return "float"
        if isinstance(b, A.ListLit) and not b.items:
            return "list"
        if isinstance(b, A.BoolLit) and not b.value:
            return "bool"
        if isinstance(b, A.StrLit) and not b.value:
            return "str"
        if isinstance(b, A.Call) and isinstance(b.func, A.Name):
            if b.func.name in ("dict_new", "dict") and not b.args:
                return "dict"
            if b.func.name == "default_dict" and len(b.args) == 1 and isinstance(b.args[0], A.StrLit):
                return "dict:" + b.args[0].value
            if b.func.name == "counter" and not b.args:
                return "dict:int"
    return None


def call(e: A.Call):
    """A call that Python spells with something this language does not have."""
    if not isinstance(e, A.Call):
        return e
    if isinstance(e.func, A.Field) and isinstance(e.func.obj, A.Name) and e.func.obj.name in ("_stdout", "_stderr"):
        at = {"line": e.line, "col": e.col}
        if e.func.name != "write":                   # flush(), reconfigure(encoding="utf-8")
            return A.Call(A.Name("_nothing", **at), [A.Num(0, **at)], [], **at)
        f = A.Name("print_text" if e.func.obj.name == "_stdout" else "print_error", **at)
        f.builtin = True
        return A.Call(f, e.args, [], **at)
    if not isinstance(e.func, A.Name):
        return e
    n, args, at = e.func.name, e.args, {"line": e.line, "col": e.col}
    if n == "default_dict" and len(args) == 1:
        kind = factory(args[0])
        if kind is not None:
            e.args = [A.StrLit(kind, **at)]
    elif n == "counter" and not args:
        e.func.name, e.args = "default_dict", [A.StrLit("int", **at)]
    elif n == "divmod" and len(args) == 2:
        e.func.name = "_divmod"
    elif n == "repr" and len(args) == 1:
        e.func.builtin = True
    elif n == "_regex" and len(args) == 1:
        return args[0]
    elif n == "_deque" and len(args) < 2 and not e.kwargs:
        if not args:
            return A.ListLit([], **at)
        e.func.name = "list"
    elif n == "next" and len(args) == 1 and isinstance(args[0], A.Name):
        return A.Call(A.Field(args[0], "pop", **at), [A.Num(0, **at)], [], **at)
    elif n == "iter" and len(args) == 1:
        return args[0]
    elif n in ("exit", "quit") and len(args) < 2:
        e.func.name = "_exit"
    elif n == "map" and len(args) == 2:
        f, xs = args
        if isinstance(f, A.Lambda):
            return A.ListComp(f.body, f.var, xs, None, None, **at)
        x = A.Name("_x", **at)
        if isinstance(f, A.Field) and isinstance(f.obj, A.Name) and f.obj.name == "str":
            return A.ListComp(A.Call(A.Field(x, f.name, **at), [], [], **at), "_x", xs, None, None, **at)
        return A.ListComp(A.Call(f, [x], [], **at), "_x", xs, None, None, **at)
    elif n == "filter" and len(args) == 2:
        f, xs = args
        if isinstance(f, A.Lambda):
            return A.ListComp(A.Name(f.var, **at), f.var, xs, None, f.body, **at)
        x = A.Name("_x", **at)
        cond = A.Name("_x", **at) if isinstance(f, A.NoneLit) else A.Call(f, [A.Name("_x", **at)], [], **at)
        return A.ListComp(x, "_x", xs, None, cond, **at)
    return e


def percent(text: A.StrLit, values):
    """`"%d of %s" % (n, name)`: the f-string that says the same; None if it is none."""
    values = list(values.items) if isinstance(values, A.TupleLit) else [values]
    at, out = {"line": text.line, "col": text.col}, []

    def call(f, *args):
        n = A.Name(f, **at)
        n.builtin = True
        return A.Call(n, list(args), [], **at)
    for lit, left, zero, width, dot, kind in re.findall(r"((?:[^%]|%%)+)|%(-?)(0?)(\d*)(\.\d+)?([sdifgex])", text.value):
        if lit:
            out.append(A.StrLit(lit.replace("%%", "%"), **at))
            continue
        if not values:
            return None
        x = values.pop(0)
        x = call("int", x) if kind in "dix" else x
        x = call("str", x) if kind == "s" or kind in "di" and not width else x
        if kind in "fge" and not dot:
            dot = ".6"
        spec = (("<" if left else ">") if width and not zero else "") + zero + width + dot + (
            kind if kind in "fgex" else "")
        out.append(call("format", x, A.StrLit(spec, **at)) if spec else x)
    if values or not out:
        return None
    e = out[0]
    for x in out[1:]:
        e = A.Binary("+", e, x, **at)
    return e


def nodes(x):
    todo = [x]
    while todo:
        n = todo.pop()
        if isinstance(n, (list, tuple)):
            todo.extend(n)
        elif isinstance(n, A.Node):
            yield n
            todo.extend(vars(n).values())


def reading(n, name: str) -> bool:
    return (isinstance(n, A.Call) and isinstance(n.func, A.Field) and n.func.name == "read" and not n.args
            and isinstance(n.func.obj, A.Name) and n.func.obj.name == name)


def whole(body, name: str) -> bool:
    """Is the file only read as one text (`f.read()`)? Then `name` is that text, and every `f.read()` just the name."""
    reads = [n for n in nodes(body) if reading(n, name)]
    if len(reads) != sum(isinstance(n, A.Name) and n.name == name for n in nodes(body)):
        return False
    for n in reads:
        become(n, A.Name(name, line=n.line, col=n.col))
    return True


def writes(body, name: str) -> None:
    """`f.write(x)` adds x to what will be written."""
    def change(stmts: list) -> None:
        for i, s in enumerate(stmts):
            c = getattr(s, "expr", None)
            if (isinstance(s, A.ExprStmt) and isinstance(c, A.Call) and isinstance(c.func, A.Field) and len(c.args) == 1
                    and isinstance(c.func.obj, A.Name) and c.func.obj.name == name and c.func.name in ("write", "writelines")):
                at = {"line": s.line, "col": s.col}
                fn = A.Name("push", **at)
                fn.builtin = True
                me = A.Name(name, **at)
                value = (A.Call(fn, [me, c.args[0]], [], **at) if c.func.name == "write" else
                         A.Binary("+", me, c.args[0], **at))
                stmts[i] = A.Assign(name, value, **at)
                stmts[i].mutates = True
    change(body)
    for n in nodes(body):
        if isinstance(n, A.Block):
            change(n.stmts)


def become(node, other) -> None:
    node.__class__, node.__dict__ = other.__class__, dict(vars(other))


def add(items: list) -> None:
    """Add the fns of this file that the program calls; `open(path)` without `with`."""
    if not _fns:
        load()
    have = {it.name for it in items if hasattr(it, "name")}
    todo = list(items)
    while todo:
        x = todo.pop()
        for n in nodes(x):
            if isinstance(n, A.Call) and isinstance(n.func, A.Field) and n.func.name == "read" and is_open(n.func.obj):
                become(n, need(reader(n.func.obj)))
            elif is_open(n):
                at = {"line": n.line, "col": n.col}
                become(n, A.Call(A.Name("_lines", **at), [need(reader(n))], [], **at))
            if isinstance(n, A.Name) and n.name in _fns and n.name not in have:
                have.add(n.name)
                f = copy.deepcopy(_fns[n.name])
                for m in nodes(f):
                    m.line, m.col = n.line, n.col
                f.lib = True
                items.append(f)
                todo.append(f)


def is_open(n) -> bool:
    return isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.name == "open" and bool(n.args)


def reader(n: A.Call) -> A.Call:
    at = {"line": n.line, "col": n.col}
    f = A.Name("read_file", **at)
    f.builtin = True
    return A.Call(f, [n.args[0]], [], **at)


def load() -> None:
    from .lexer import lex
    from .parser import parse
    _fns["_loading"] = None
    prog = parse(lex(SOURCE, False))
    _fns.clear()
    _fns.update({f.name: f for f in prog.items if isinstance(f, A.FnDef)})
