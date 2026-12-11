"""Python's string and list methods that are written in Aleron itself.

`s.rjust(5)` becomes a call of the fn `_rjust` below, which is then checked and compiled (to Python or JavaScript)
like the rest of the program. Only the fns a program uses are added to it.
"""
from __future__ import annotations

import copy

SOURCE = '''
def _index(xs, x):
    for i, v in enumerate(xs):
        if v == x: return i
    assert False, "the value is not in the list"
    return -1

def _count(xs, x): len([1 for v in xs if v == x])
def _str_count(s, t): len(s.split(t)) - 1
def _ljust(s, n): s + " " * max(0, n - len(s))
def _rjust(s, n): " " * max(0, n - len(s)) + s
def _ljust_with(s, n, c): s + c * max(0, n - len(s))
def _rjust_with(s, n, c): c * max(0, n - len(s)) + s

def _center(s, n):
    k = max(0, n - len(s))
    left = k // 2 + k % 2 * (n % 2)
    " " * left + s + " " * (k - left)

def _zfill(s, n):
    if s[:1] == "-" or s[:1] == "+": return s[:1] + "0" * max(0, n - len(s)) + s[1:]
    return "0" * max(0, n - len(s)) + s

def _lstrip(s): (s + "|").strip()[:-1]
def _rstrip(s): ("|" + s).strip()[1:]

def _lstrip_of(s, cs):
    a = 0
    while a < len(s) and s[a] in cs: a += 1
    s[a:]

def _rstrip_of(s, cs):
    b = len(s)
    while b > 0 and s[b - 1] in cs: b -= 1
    s[:b]

def _strip_of(s, cs): _lstrip_of(_rstrip_of(s, cs), cs)

def _split_n(s, sep, n):
    out, rest = [], s
    while (n < 0 or len(out) < n) and sep in rest:
        i = rest.find(sep)
        out.append(rest[:i])
        rest = rest[i + len(sep):]
    out + [rest]

def _split_words(s, n):
    out, rest = [], _lstrip(s)
    while (n < 0 or len(out) < n) and rest != "":
        word = rest.split()[0]
        out.append(word)
        rest = _lstrip(rest[len(word):])
    out if rest == "" else out + [rest]

def _partition(s, sep):
    i = s.find(sep)
    if i < 0: return s, "", ""
    return s[:i], sep, s[i + len(sep):]

def _capitalize(s): s[:1].upper() + s[1:].lower()
def _title(s): " ".join([w[:1].upper() + w[1:].lower() for w in s.split(" ")])
def _isalnum(s): len(s) > 0 and all(c.isdigit() or c.isalpha() for c in s)
def _isspace(s): len(s) > 0 and len(s.strip()) == 0
def _isupper(s): s == s.upper() and s != s.lower()
def _islower(s): s == s.lower() and s != s.upper()
def _removeprefix(s, t): s[len(t):] if t != "" and s.startswith(t) else s
def _removesuffix(s, t): s[:len(s) - len(t)] if t != "" and s.endswith(t) else s

def _rfind(s, t):
    best = -1
    for i in range(len(s) - len(t) + 1):
        if s[i:i + len(t)] == t: best = i
    best

def _numbered(xs, k): [(i + k, x) for i, x in enumerate(xs)]
def _max_or(xs, v): max(xs) if len(xs) > 0 else v
def _min_or(xs, v): min(xs) if len(xs) > 0 else v
def _inserted(xs, i, x): xs[:i] + [x] + xs[i:]

def _without(xs, x):
    i = _index(xs, x)
    xs[:i] + xs[i + 1:]

def _dropped(xs, i):
    k = i if i >= 0 else i + len(xs)
    xs[:k] + xs[k + 1:]

def _copied(d): {k: d[k] for k in d}

def _updated(d, e):
    out = d
    for k, v in e.items(): out[k] = v
    out

def _counted(d, xs):
    out = d
    for x in xs: out[x] = (out[x] if x in out else 0) + 1
    out

def _with_all(d, xs):
    out = d
    for x in xs: out[x] = True
    out

def _read(xs): "".join(xs)
def _most_common(d): sorted(d.items(), key=lambda p: -p[1])
def _most_common_n(d, n): sorted(d.items(), key=lambda p: -p[1])[:n]
def _same(xs): xs
def _extended(xs, ys): xs + [y for y in ys]
def _cleared(xs): xs[:0]
def _emptied(d): {k: d[k] for k in d if False}
def _union(a, b):
    out = a
    for k in b: out[k] = True
    out
def _common(a, b): {k: True for k in a if k in b}
def _minus(a, b): {k: True for k in a if k not in b}
'''

# method name -> {number of arguments: fn above, or the builtin}
METHODS = {
    "ListT": {"index": {1: "_index"}, "count": {1: "_count"}, "_without": {1: "_without"}, "_inserted": {2: "_inserted"},
              "_cleared": {0: "_cleared"}, "_updated": {1: "_updated"}, "_deleted": {1: "_dropped"},
              "read": {0: "_read"}, "readlines": {0: "_same"}},
    "DictT": {"_deleted": {1: "dict_remove"}, "_without": {1: "dict_remove"}, "_updated": {1: "_updated"}, "_cleared": {0: "_emptied"},
              "union": {1: "_union"}, "intersection": {1: "_common"}, "difference": {1: "_minus"},
              "most_common": {0: "_most_common", 1: "_most_common_n"}},
    "Str": {"count": {1: "_str_count"}, "ljust": {1: "_ljust", 2: "_ljust_with"}, "rjust": {1: "_rjust", 2: "_rjust_with"},
            "center": {1: "_center"}, "zfill": {1: "_zfill"}, "lstrip": {0: "_lstrip", 1: "_lstrip_of"},
            "rstrip": {0: "_rstrip", 1: "_rstrip_of"}, "strip": {1: "_strip_of"}, "split": {2: "_split_n"},
            "partition": {1: "_partition"}, "capitalize": {0: "_capitalize"}, "title": {0: "_title"},
            "isalnum": {0: "_isalnum"}, "isspace": {0: "_isspace"}, "isupper": {0: "_isupper"}, "islower": {0: "_islower"},
            "isnumeric": {0: "str_is_digit"}, "isdecimal": {0: "str_is_digit"}, "rfind": {1: "_rfind"},
            "removeprefix": {1: "_removeprefix"}, "removesuffix": {1: "_removesuffix"}, "casefold": {0: "str_lower"}},
}

_fns: dict = {}


def fn(name: str, line: int, col: int):
    """A fresh copy of the fn `name` of this file, as if it stood at line:col of the program."""
    from . import ast as A
    if not _fns:
        from .lexer import lex
        from .parser import parse
        from . import scopes
        prog = parse(lex(SOURCE))
        scopes.declare(prog)
        _fns.update({f.name: f for f in prog.items})
    if name not in _fns:
        return None
    out = copy.deepcopy(_fns[name])
    todo = [out]
    while todo:
        x = todo.pop()
        if isinstance(x, (list, tuple)):
            todo.extend(x)
        elif isinstance(x, A.Node):
            x.line, x.col = line, col
            todo.extend(vars(x).values())
    out.prelude = True
    return out
