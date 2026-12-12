"""A Python program as JavaScript, for speed: what a program runs on when its loops are long (launch.py).

    generate(tree, effects) -> JavaScript for Node.js; NoJs where the program has something this file does not know

The program is walked again and again, and each walk learns more about what kinds of values every variable, field,
argument and item of a list may hold (sets of the atoms below); the JavaScript of the last walk, which learned nothing
new, is the result. Kinds choose the code: ints add with a check for 2**53, floats with a plain `+`, and values of more
than one kind through functions of pyrt.js that look at them. Nothing is guessed: a value whose kind cannot be told
where it matters, and an exception that nobody catches, end the run, and Python runs the program instead.

    "i" int   "f" float   "e" inf or nan   "b" bool   "s" str   "n" None   "rng" random.Random   "t" a type in a hint
    Site     a list, dict, ... written at one place of the program, with the kinds of its items
    Inst(C)  an object of a class of the program;  C a class;  Func a function;  Mod a module;  Ext a function of one
"""
from __future__ import annotations

import ast
import json
import re
import sys

from . import trees
from . import pyjslib, pymatch

PRIMS = frozenset("ifebsn")
NUMS = frozenset("ifeb")
EMPTY = frozenset()
INTS, FLOATS = frozenset("ib"), frozenset("fe")


class NoJs(Exception):
    pass


class Exact(Exception):
    """The order of a set matters: its sets must have CPython's (OSet of pyrt.js)."""


class Kinds(set):
    """The kinds of a dict's values: `dyn` are those of values that were not put under a key that the program names."""
    def __init__(self):
        super().__init__()
        self.dyn: set = set()


class Site:
    """The values made at one place of the program."""
    def __init__(self, kind):
        self.kind = kind             # list tuple dict set deque iter view file
        self.elem, self.key, self.val = set(), set(), Kinds()
        self.fields: dict = {}       # of a dict: the kinds of the values under keys that the program names
        self.items = None            # of a tuple: the kinds of each item
        self.frozen = self.loose = False     # a frozenset; filled in an order that is not Python's

    def __repr__(self):
        return f"<{self.kind}>"


class Cls:
    def __init__(self, name, node=None):
        self.name, self.node, self.bases = name, node, []
        self.methods, self.attrs, self.held = {}, {}, {}
        self.fields = None           # of a dataclass or namedtuple: [(name, default node or None, factory node or None)]
        self.enum = self.exc = self.tup = self.order = self.frozen = self.eq = self.made = False
        self.inst = Inst(self)

    def mro(self):
        out = [self]
        for b in self.bases:
            out += [c for c in b.mro() if c not in out]
        return out

    def method(self, name):
        for c in self.mro():
            if name in c.methods:
                return c.methods[name]
        return None

    def __repr__(self):
        return f"<class {self.name}>"


class Inst:
    def __init__(self, cls):
        self.cls = cls

    def __repr__(self):
        return f"<{self.cls.name}>"


class Func:
    def __init__(self, node, name, kind="fn"):
        self.node, self.name, self.kind = node, name, kind     # fn method static class property lambda
        a = node.args
        if a.kwarg:
            raise NoJs("**kwargs")
        self.names = [x.arg for x in a.posonlyargs + a.args]
        self.kwonly = [x.arg for x in a.kwonlyargs]
        self.rest = a.vararg.arg if a.vararg else None
        if self.rest and self.kwonly:
            raise NoJs("*args and keywords")
        self.ndef = len(a.defaults)
        self.kwdef = [d is not None for d in a.kw_defaults]
        self.types = {n: set() for n in self.names + self.kwonly + ([self.rest] if self.rest else [])}
        self.ret = set()
        self.gen = None              # the Site of what it yields

    def __repr__(self):
        return f"<fn {self.name}>"


class Mod:
    def __init__(self, name):
        self.name = name


class Ext:
    def __init__(self, name):
        self.name = name


class Bound:
    """A method that is not called at once."""
    def __init__(self, func):
        self.func = func


class Arg:
    def __init__(self, code, ty, node=None):
        self.code, self.ty, self.node = code, ty, node


class Scope:
    def __init__(self, kind, parent, node=None):
        self.kind, self.parent, self.node = kind, parent, node     # module fn comp class
        self.vars: dict = {}         # name -> its kinds
        self.outer: set = set()      # names that belong to an enclosing scope
        self.once: set = set()       # names that a def or class gives its only value, at the top of the scope
        self.params: set = set()
        self.decls: list = []
        self.definite: set = set()
        self.func = self.cls = None


def bound_names(body) -> tuple:
    """The names that these statements give a value (not those of functions inside), and the global/nonlocal ones."""
    names, outer, count = set(), set(), {}

    def give(n):
        names.add(n)
        count[n] = count.get(n, 0) + 1

    def walk(n):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            give(n.name)
            return
        if isinstance(n, ast.AsyncFunctionDef):
            raise NoJs("async")
        if isinstance(n, ast.Lambda):
            return
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for x in trees.walk(n):
                if isinstance(x, ast.NamedExpr):
                    give(x.target.id)
            return
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            give(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                give((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            give(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            outer.update(n.names)
        for c in ast.iter_child_nodes(n):
            walk(c)
    for s in body:
        walk(s)
    return names - outer, outer, count


def ends(stmts) -> bool:
    """Does nothing follow these statements?"""
    for s in stmts:
        if isinstance(s, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
            return True
        if isinstance(s, ast.If) and s.orelse and ends(s.body) and ends(s.orelse):
            return True
        if isinstance(s, ast.While) and isinstance(s.test, ast.Constant) and s.test.value and not breaks(s.body):
            return True
        if isinstance(s, ast.Try) and (ends(s.finalbody) or (ends(s.body) or s.orelse and ends(s.orelse)) and all(ends(h.body) for h in s.handlers)):
            return True
        if isinstance(s, ast.With) and ends(s.body):
            return True
    return False


def breaks(stmts) -> bool:
    for s in stmts:
        if isinstance(s, ast.Break):
            return True
        if isinstance(s, (ast.For, ast.While)):
            if breaks(s.orelse):
                return True
            continue
        for k in ("body", "orelse", "finalbody"):
            if breaks(getattr(s, k, None) or []):
                return True
        if any(breaks(h.body) for h in getattr(s, "handlers", ())):
            return True
    return False


QUIET = frozenset("""abs min max int float str len ord chr range tuple list dict set sum any all sorted isinstance round bool repr enumerate zip reversed divmod hash
    get keys values items copy lower upper strip lstrip rstrip split join count index find startswith endswith replace isdigit isalpha""".split())
READING = frozenset("min max tuple list dict set sum any all sorted enumerate zip join next".split())
SIMPLE = re.compile(r"-?[\w$]+(\.[A-Za-z]\w*_)*$")


def simple(code: str) -> bool:
    return bool(SIMPLE.match(code))


def num(ty) -> bool:
    return bool(ty) and ty <= NUMS


def ints(ty) -> bool:
    return bool(ty) and ty <= INTS


def floats(ty) -> bool:
    return bool(ty) and ty <= FLOATS


def sites(ty, *kinds) -> list:
    return [t for t in ty if isinstance(t, Site) and t.kind in kinds]


def only(ty, *kinds) -> bool:
    return bool(ty) and all(isinstance(t, Site) and t.kind in kinds for t in ty)


def hashed(t) -> bool:
    """An int, a bool, or a tuple of them?"""
    return t in ("i", "b") or isinstance(t, Site) and t.kind == "tuple" and all(
        map(hashed, frozenset().union(*t.items) if t.items is not None else t.elem))


def anyhow(t) -> bool:
    """A text, or a tuple with one: CPython's hash of it is another one in every run."""
    return t == "s" or isinstance(t, Site) and t.kind == "tuple" and t.items is not None and any(
        x and all(map(anyhow, x)) for x in t.items)


class Given(ast.Name):
    """A value that a generator is given when it is made."""


class Gen(pyjslib.Library):
    exact = False                    # see Exact
    def __init__(self, tree):
        self.tree = tree
        self.facts: dict = {}        # what is known of each function's text
        self.memo: dict = {}         # (node, what) -> Site, Cls, Func
        self.changed = True
        self.classes: list = []
        self.exts = {n: self.exc_class(n) for n in ()}
        self.excs: dict = {}
        self.n = 0
        self.reads_files = False
        self.texts = pyjslib.constant_texts(tree)
        self.held = held(tree)
        # a program with generators: reading one to its end runs what is in it
        lazy = any(isinstance(n, (ast.Yield, ast.YieldFrom)) or isinstance(n, ast.GeneratorExp) and id(n) in self.held or
                   isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("map", "filter", "iter") for n in trees.walk(tree))
        self.eager = (ast.NamedExpr, ast.Yield, ast.YieldFrom, *((ast.Starred, ast.In, ast.NotIn) if lazy else ()))
        self.calm = QUIET - {n.name for n in trees.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))} - (READING if lazy else frozenset())
        self.noise: dict = {}        # id(node) -> see loud()
        self.top = Scope("module", None)

    # ---- the order things are done in
    def loud(self, e) -> bool:
        """May it do something that another part of the statement sees?"""
        got = self.noise.get(id(e))
        if got is None:
            got = self.noise[id(e)] = any(
                not (n.func.id in self.calm if isinstance(n.func, ast.Name) else isinstance(n.func, ast.Attribute) and (
                    n.func.attr in self.calm or isinstance(n.func.value, ast.Name) and n.func.value.id == "math"))
                if isinstance(n, ast.Call) else isinstance(n, self.eager) for n in trees.walk(e))
        return got

    def first(self, code, *es) -> tuple:
        """(what computes it, what reads it), for a thing to be had before what is written to the left of it in JavaScript"""
        if code[:1] == '"' or re.fullmatch(r"-?[\d.]+", code) or not any(map(self.loud, es)):
            return "", code
        t = self.tmp()
        return f"{t} = {code}, ", t

    # ---- kinds
    def add(self, into: set, ty) -> None:
        if not ty <= into:
            into |= ty
            self.changed = True
        if type(into) is Kinds and not ty <= into.dyn:
            into.dyn |= ty
            self.changed = True

    def add_val(self, st, k, ty) -> None:
        """A dict of this kind gets a value under the key k (JavaScript)."""
        if not re.fullmatch(r'"[^"\\]*"', k):
            return self.add(st.val, ty)
        into = st.fields.setdefault(k, set())
        self.add(into, ty)
        st.val.update(ty)

    def val_of(self, st, k):
        """What a dict of this kind gives for the key k."""
        if not re.fullmatch(r'"[^"\\]*"', k):
            return frozenset(st.val)
        return frozenset(st.fields.get(k, EMPTY) | st.val.dyn)

    def add_vals(self, st, t) -> None:
        """A dict of kind st gets all that one of kind t holds."""
        for k, ty in list(t.fields.items()):
            self.add_val(st, k, ty)
        self.add(st.val, t.val.dyn)

    def site(self, node, kind, what="") -> Site:
        k = (id(node), what or kind)
        if k not in self.memo:
            self.memo[k] = Site(kind)
            self.changed = True
        return self.memo[k]

    def exc_class(self, name) -> Cls:
        if name not in self.excs:
            from builtins import __dict__ as b
            c = self.excs[name] = Cls(name)
            c.exc = True
            c.bases = [self.exc_class(x.__name__) for x in b[name].__bases__ if x is not object]
        return self.excs[name]

    def elems(self, ty) -> frozenset:
        """The kinds of what a loop over it gives."""
        out: set = set()
        for t in ty:
            if t == "s":
                out.add("s")
            elif isinstance(t, Site):
                if t.kind == "dict":
                    out |= t.key
                elif t.kind == "file":
                    out.add("s")
                elif t.items is not None:
                    for x in t.items:
                        out |= x
                else:
                    out |= t.elem
            elif isinstance(t, Inst):
                if t.cls.tup:
                    for n, *_ in t.cls.fields:
                        out |= self.attr_types(t, n)
                else:
                    r = self.touch({t}, "__iter__")
                    out |= self.elems({x for x in r if not isinstance(x, Inst)})
                    out |= self.touch({x for x in r if isinstance(x, Inst)}, "__next__")
            elif isinstance(t, Cls) and t.enum:
                out.add(t.inst)
        return frozenset(out)

    def ordered(self, ty, loose=False) -> None:
        """A loop over it: not in the order of a set, which is another one in Python."""
        if loose:
            return
        for t in ty:
            if isinstance(t, Site) and t.loose or self.unordered(t):
                if not self.exact:
                    raise Exact
                raise NoJs("the order of a set")

    def unordered(self, t) -> bool:
        """Is it a set whose order in Python is not known here? (That of texts is another one in every run of Python.)"""
        return isinstance(t, Site) and t.kind == "set" and not all(map(anyhow, t.elem)) and not (
            self.exact and not t.frozen and all(map(hashed, t.elem)))

    def touch(self, ty, name, *args) -> frozenset:
        """What a method that Python calls by itself gives."""
        out: set = set()
        for t in ty:
            if isinstance(t, Inst) and (f := t.cls.method(name)) is not None:
                for n, a in zip(f.names[1:], args):
                    self.add(f.types[n], a)
                out |= f.ret if f.gen is None else {f.gen}
        return frozenset(out)

    def touch_order(self, ty, seen=None) -> None:
        """Values of these kinds are compared."""
        seen = set() if seen is None else seen
        for t in ty:
            if t in seen:
                continue
            seen.add(t)
            if isinstance(t, Inst):
                for m in ("__lt__", "__gt__", "__le__", "__ge__", "__eq__"):
                    self.touch({t}, m, frozenset(ty))
            elif isinstance(t, Site):
                self.touch_order(self.elems({t}) | t.val, seen)

    def touch_text(self, ty, seen=None) -> None:
        seen = set() if seen is None else seen
        for t in ty:
            if t in seen:
                continue
            seen.add(t)
            if isinstance(t, Inst):
                self.touch({t}, "__str__")
                self.touch({t}, "__repr__")
            elif isinstance(t, Site):
                self.touch_text(self.elems({t}) | t.val, seen)

    def has_method(self, ty, *names) -> bool:
        return any(isinstance(t, Inst) and any(t.cls.method(n) or n in t.cls.made_methods for n in names) for t in ty)

    # ---- how a value is shown
    def desc(self, ty) -> str:
        ty = frozenset(t for t in ty if t not in ("s", "b", "n"))
        for t in ty:
            if isinstance(t, Site) and t.loose or self.unordered(t) and self.exact is False:
                if not self.exact:
                    raise Exact
                raise NoJs("the order of a set")
        if ty not in self.descs:
            self.descs[ty] = f"$D{len(self.descs)}"
            parts = []
            if ty & NUMS:
                parts.append('n: "' + ("i" if ty & NUMS == {"i"} else "f" if not ty & {"i"} else "x" if not ty & {"f"} else "m") + '"')
            if ls := sites(ty, "list"):
                parts.append("L: " + self.desc(frozenset().union(*(t.elem for t in ls))))
            if ts := sites(ty, "tuple"):
                if all(t.items is not None and len(t.items) == len(ts[0].items or ()) for t in ts):
                    parts.append("T: [" + ", ".join(self.desc(frozenset().union(*(t.items[i] for t in ts))) for i in range(len(ts[0].items))) + "]")
                else:
                    parts.append("T: " + self.desc(self.elems(ts)))
            if ds := sites(ty, "dict"):
                parts.append("D: [" + self.desc(frozenset().union(*(t.key for t in ds))) + ", " + self.desc(frozenset().union(*(t.val for t in ds))) + "]")
            if ss := sites(ty, "set"):
                parts.append("S: " + self.desc(frozenset().union(*(t.elem for t in ss))))
            if qs := sites(ty, "deque"):
                parts.append("Q: " + self.desc(frozenset().union(*(t.elem for t in qs))))
            if sites(ty, "view", "iter", "file", "rx", "rm"):
                parts.append("V: 1")
            self.desc_lines.append(f"Object.assign({self.descs[ty]}, {{ {', '.join(parts)} }});")
        return self.descs[ty]

    def text(self, code, ty) -> str:
        """str(x)"""
        if ty == {"s"}:
            return code
        if ty == {"i"}:
            return f"istr({code})"
        if ty == {"f"}:
            return f"floatRepr({code})"
        self.touch_text(ty)
        if any(t.kind in ("view", "iter", "file", "rx", "rm") for t in ty if isinstance(t, Site)):
            return f"str(deopt(), {code})"
        return f"str({code}, {self.desc(ty)})"

    # ---- names
    def tmp(self) -> str:
        self.n += 1
        t = f"$t{self.n}"
        self.scope.decls.append(t)
        return t

    def fresh(self, base="k") -> str:
        self.n += 1
        return f"${base}{self.n}"

    def find(self, name):
        """The scope a name belongs to."""
        s, first = self.scope, True
        while s is not None:
            if name in s.vars and (first or s.kind != "class"):
                if name not in s.outer:
                    return s
            elif name in s.outer and s.kind == "fn" and s.node is not None and any(
                    isinstance(n, ast.Global) and name in n.names for n in trees.walk(s.node)):
                return self.top if name in self.top.vars else None
            if s.kind != "comp":
                first = False
            s = s.parent
        return None

    def put_name(self, name, ty) -> str:
        s = self.scope
        while s.kind == "comp" and name not in s.vars:
            s = s.parent
        if name in s.outer:
            glob = any(isinstance(n, ast.Global) and name in n.names for n in trees.walk(s.node))
            o = self.top if glob else s.parent
            while o is not None and name not in o.vars:
                o = o.parent
            if o is None:
                raise NoJs("a global name")
            self.add(o.vars[name], ty)
            return name + "_"
        if name not in s.vars:
            s.vars[name] = set()
        self.add(s.vars[name], ty)
        s.definite.add(name)
        if s.kind == "class":
            return f"{s.cls.name}_.prototype.{name}_"
        return name + "_"

    # ---- statements
    def emit(self, line: str) -> None:
        self.lines.append(line)

    def block(self, stmts) -> None:
        for s in stmts:
            m = getattr(self, "s_" + type(s).__name__, None)
            if m is None:
                raise NoJs(type(s).__name__)
            m(s)

    def capture(self, stmts) -> list:
        saved, self.lines = self.lines, []
        try:
            self.block(stmts)
            return self.lines
        finally:
            self.lines = saved

    def scoped(self):
        s = self.scope
        while s.kind == "comp":
            s = s.parent
        return s

    def branch(self, stmts) -> set:
        """A block that may not run: the names it surely gives a value are those after it; None if nothing follows."""
        s = self.scoped()
        before = set(s.definite)
        self.block(stmts)
        after, s.definite = s.definite, before
        return None if ends(stmts) else after

    def s_Expr(self, s) -> None:
        if isinstance(s.value, ast.Constant):
            return
        if isinstance(s.value, (ast.Yield, ast.YieldFrom)):
            self.emit(self.expr(s.value)[0] + ";")
            return
        code, _ = self.statement(s.value)
        self.emit(code + ";")

    def statement(self, e):
        self.discard = e
        r = self.expr(e)
        self.discard = None
        return r

    def s_Pass(self, s) -> None:
        pass

    def s_Global(self, s) -> None:
        pass

    s_Nonlocal = s_Global

    def s_Import(self, s) -> None:
        for a in s.names:
            if "." in a.name and a.asname is None or not pyjslib.known(a.name):
                raise NoJs(f"import {a.name}")
            self.put_name(a.asname or a.name, {self.mod(a.name)})

    def mod(self, name):
        return self.memo.setdefault(("mod", name), Mod(name))

    def ext(self, name):
        return self.memo.setdefault(("ext", name), Ext(name))

    def s_ImportFrom(self, s) -> None:
        if s.module == "__future__":
            return
        if s.level or not pyjslib.known(s.module):
            raise NoJs(f"from {s.module}")
        for a in s.names:
            if a.name == "*":
                raise NoJs("import *")
            t = self.member(s.module, a.name)
            n = self.put_name(a.asname or a.name, t[1])
            if not all(isinstance(x, Ext) or x == "t" for x in t[1]):
                self.emit(f"{n} = {t[0]};")

    def s_Assign(self, s) -> None:
        v = s.value
        if len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and isinstance(v, ast.Call) and \
                isinstance(v.func, ast.Name) and self.is_ext(v.func, "collections.namedtuple"):
            self.namedtuple(s.targets[0].id, v)
            return
        if len(s.targets) == 1 and isinstance(s.targets[0], (ast.Tuple, ast.List)) and isinstance(v, (ast.Tuple, ast.List)) and \
                len(v.elts) == len(s.targets[0].elts) and not any(isinstance(x, ast.Starred) for x in v.elts + s.targets[0].elts):
            got = []
            for x in v.elts:
                code, ty = self.expr(x)
                t = self.tmp()
                self.emit(f"{t} = {code};")
                got.append((t, ty))
            for t, (code, ty) in zip(s.targets[0].elts, got):
                self.assign(t, code, ty)
            return
        code, ty = self.expr(v)
        if not isinstance(s.targets[0], ast.Name) and (not simple(code) and self.loud(v) or any(
                map(self.loud, s.targets)) and not isinstance(v, ast.Constant)):
            code = self.hold(code)
        if len(s.targets) > 1 and not (simple(code) and not isinstance(v, ast.Name)):
            t = self.tmp()
            self.emit(f"{t} = {code};")
            code = t
        for t in s.targets:
            self.assign(t, code, ty)

    def s_AnnAssign(self, s) -> None:
        if s.value is not None:
            code, ty = self.expr(s.value)
            self.assign(s.target, code, ty)

    def assign(self, t, code, ty) -> None:
        if isinstance(t, ast.Name):
            if ty and all(isinstance(x, (Mod, Ext)) or x == "t" for x in ty):
                self.put_name(t.id, ty)
                return
            self.emit(f"{self.put_name(t.id, ty)} = {code};")
        elif isinstance(t, ast.Attribute):
            o, oty = self.expr(t.value)
            self.put_attr(oty, t.attr, ty)
            if any(isinstance(x, Cls) for x in oty):
                if any(not isinstance(x, Cls) for x in oty):
                    raise NoJs("an attribute")
                o += ".prototype"
            self.emit(f"{o}.{t.attr}_ = {code};")
        elif isinstance(t, ast.Subscript):
            self.store(t, code, ty)
        elif isinstance(t, (ast.Tuple, ast.List)):
            self.unpack(t.elts, code, ty)
        else:
            raise NoJs("a target")

    def unpack(self, targets, code, ty) -> None:
        n = len(targets)
        star = next((i for i, x in enumerate(targets) if isinstance(x, ast.Starred)), None)
        self.ordered(ty)
        each = self.elems(ty)
        x = self.tmp()
        if star is not None:
            self.emit(f"{x} = unpackStar({code}, {n - 1});")
            rest = n - star - 1
            for i, t in enumerate(targets):
                if i < star:
                    self.assign(t, f"{x}[{i}]", each)
                elif i == star:
                    st = self.site(t, "list")
                    self.add(st.elem, each)
                    self.assign(t.value, f"Array.from({x}.slice({star}, {x}.length - {rest}))", {st})
                else:
                    self.assign(t, f"{x}[{x}.length - {n - i}]", each)
            return
        fixed = bool(ty) and all(isinstance(t, Site) and t.kind == "tuple" and t.items is not None and len(t.items) == n for t in ty)
        if only(ty, "list", "tuple", "view") or ty == {"s"}:
            self.emit(f"{x} = {code};")
            if not fixed:
                self.emit(f"if ({x}.length !== {n}) unpackN({x}, {n});")
        else:
            self.emit(f"{x} = unpackN({code}, {n});")
        for i, t in enumerate(targets):
            self.assign(t, f"{x}[{i}]", self.item(ty, i, n))

    def item(self, ty, i, n=None) -> frozenset:
        """The kinds of item i."""
        out: set = set()
        for t in ty:
            if isinstance(t, Site) and t.items is not None and (n is None or len(t.items) == n) and -len(t.items) <= i < len(t.items):
                out |= t.items[i]
            elif isinstance(t, Site) and t.items is not None:
                continue
            elif isinstance(t, Inst) and t.cls.tup and -len(t.cls.fields) <= i < len(t.cls.fields):
                out |= self.attr_types(t, t.cls.fields[i][0])
            elif isinstance(t, Site) and t.kind == "dict" and n is None:
                out |= t.val
            elif isinstance(t, Inst) and n is None:
                out |= self.touch({t}, "__getitem__", frozenset("i"))
            else:
                out |= self.elems({t})
        return frozenset(out)

    def put_attr(self, oty, name, ty) -> None:
        for t in oty:
            c = t.cls if isinstance(t, Inst) else t if isinstance(t, Cls) else None
            if c is None:
                if t == "n":
                    continue
                raise NoJs("an attribute of it")
            f = c.method(name)
            if f is not None:
                if f.kind == "property" and (st := c.method(name + ".setter")):
                    self.add(st.types[st.names[1]], ty)
                    continue
                raise NoJs("a method that changes")
            into = c.attrs if isinstance(t, Cls) else c.held
            if name not in into:
                into[name] = set()
            self.add(into[name], ty)

    def attr_types(self, t, name) -> frozenset:
        out: set = set()
        for c in t.cls.mro():
            out |= c.held.get(name, set())
            out |= c.attrs.get(name, set())
        return frozenset(out)

    def store(self, t, code, ty) -> None:
        o, oty = self.expr(t.value)
        oty = oty - {"n"}
        if isinstance(t.slice, ast.Slice):
            a, b, c = self.slice_of(t.slice)
            for x in sites(oty, "list"):
                self.add(x.elem, self.elems(ty))
            self.ordered(ty)
            self.emit(f"putSlice({o}, {a}, {b}, {c}, {code});")
            return
        k, kty = self.expr(t.slice)
        self.store_at(o, oty, k, kty, code, ty)

    def store_at(self, o, oty, k, kty, code, ty) -> None:
        for x in oty:
            if isinstance(x, Site) and x.kind in ("list", "deque"):
                self.add(x.elem, ty)
            elif isinstance(x, Site) and x.kind == "dict":
                self.add(x.key, kty)
                self.add_val(x, k, ty)
                self.key_ok(x.key)
            elif isinstance(x, Inst):
                self.touch({x}, "__setitem__", kty, ty)
        if only(oty, "list") and ints(kty):
            if not simple(o):
                o = self.hold(o)
            if re.fullmatch(r"-\d+", k):
                self.emit(f"put({o}, {k}, {code});")
                return
            if not simple(k):
                k = self.hold(k)
            self.emit(f"if ({k} >= 0 && {k} < {o}.length) {o}[{k}] = {code}; else put({o}, {k}, {code});")
        elif only(oty, "dict"):
            self.emit(f"{o}.set({k}, {code});")
        else:
            self.emit(f"put({o}, {k}, {code});")

    def hold(self, code) -> str:
        t = self.tmp()
        self.emit(f"{t} = {code};")
        return t

    def key_ok(self, ty) -> None:
        if "b" in ty and ty & {"i", "f"}:
            raise NoJs("True and 1 as keys")

    def s_AugAssign(self, s) -> None:
        t = s.target
        op = s.op
        if isinstance(t, ast.Name):
            a = self.name(t.id)
            load = lambda: a  # noqa: E731
            save = lambda c, ty: self.emit(f"{self.put_name(t.id, ty)} = {c};")  # noqa: E731
        elif isinstance(t, ast.Attribute):
            o, oty = self.expr(t.value)
            if not simple(o) or self.loud(s.value):
                o = self.hold(o)
            load = lambda: self.attribute(o, oty, t.attr)  # noqa: E731

            def save(c, ty):
                self.put_attr(oty, t.attr, ty)
                p = o + ".prototype" if any(isinstance(x, Cls) for x in oty) else o
                self.emit(f"{p}.{t.attr}_ = {c};")
        else:
            if isinstance(t.slice, ast.Slice):
                raise NoJs("a slice")
            o, oty = self.expr(t.value)
            oty = oty - {"n"}
            if not simple(o) or self.loud(s.value) or self.loud(t.slice):
                o = self.hold(o)
            k, kty = self.expr(t.slice)
            if not (simple(k) and not self.loud(s.value)) and not re.fullmatch(r'"[^"\\]*"|-?\d+', k):
                k = self.hold(k)
            if only(oty, "dict"):
                for x in oty:
                    self.add(x.key, kty)
                    self.key_ok(x.key)
            load = lambda: self.index(o, oty, k, kty)  # noqa: E731
            save = lambda c, ty: self.store_at(o, oty, k, kty, c, ty)  # noqa: E731
        a, aty = load()
        b, bty = self.expr(s.value)
        if isinstance(op, ast.Add) and sites(aty, "list"):
            for x in sites(aty, "list"):
                self.add(x.elem, self.elems(bty))
            self.ordered(bty)
            if only(aty, "list"):
                self.emit(f"lextend({a}, {b});")
                return
            r, rty = f"iadd({a}, {b})", aty | self.binop(op, a, aty, b, bty, s)[1]
        elif sites(aty, "set") and isinstance(op, (ast.BitOr, ast.BitAnd, ast.Sub)):
            if not only(aty, "set") or any(x.frozen for x in aty):
                raise NoJs("a set")
            for x in aty:
                if isinstance(op, ast.BitOr):
                    self.add(x.elem, self.elems(bty))
            self.emit(f"{ {ast.BitOr: 'setAdd', ast.BitAnd: 'setKeep', ast.Sub: 'setCut'}[type(op)]}({a}, {b});")
            return
        elif isinstance(op, ast.BitOr) and sites(aty, "dict") and only(aty, "dict") and (only(bty, "dict") or not bty):
            if any(getattr(x, "factory", False) for x in aty | bty):
                raise NoJs("| of these dicts")
            for x in aty:
                for y in bty:
                    self.add(x.key, y.key)
                    self.add_vals(x, y)
                self.key_ok(x.key)
            self.emit(f"dupdate({a}, {b});")
            return
        elif isinstance(op, ast.Mult) and sites(aty, "list"):
            if not only(aty, "list"):
                raise NoJs("an update")
            self.emit(f"limul({a}, {b if ints(bty) else f'asInt({b})'});")
            return
        elif any(isinstance(x, Site) for x in aty) and not isinstance(op, (ast.Add, ast.Mult)):
            raise NoJs("an update")
        elif self.has_method(aty, "__iadd__", "__isub__", "__imul__"):
            raise NoJs("an update")
        else:
            r, rty = self.binop(op, a, aty, b, bty, s)
        if isinstance(t, ast.Subscript) and self.loud(s.value):
            r = self.hold(r)
        save(r, rty)

    def s_Delete(self, s) -> None:
        for t in s.targets:
            if not isinstance(t, ast.Subscript):
                raise NoJs("del")
            o, oty = self.expr(t.value)
            if isinstance(t.slice, ast.Slice):
                a, b, c = self.slice_of(t.slice)
                self.emit(f"delSlice({o}, {a}, {b}, {c});")
            else:
                k, kty = self.expr(t.slice)
                self.touch(oty, "__delitem__", kty)
                self.emit(f"del({o}, {k});")

    def s_If(self, s) -> None:
        self.emit(f"if ({self.cond(s.test)}) {{")
        sc = self.scoped()
        before = set(sc.definite)
        a = self.branch(s.body)
        if s.orelse:
            self.emit("} else {")
            b = self.branch(s.orelse)
        else:
            b = before
        self.emit("}")
        sc.definite = a & b if a is not None and b is not None else a if b is None and a is not None else b if b is not None else before

    def loop_body(self, body, orelse, close) -> None:
        flag = self.tmp() if orelse else None
        if flag:
            self.lines.insert(self.loop_at, f"{flag} = true;")
        self.loops.append(flag)
        self.branch(body)
        self.loops.pop()
        self.emit(close)
        if orelse:
            self.emit(f"if ({flag}) {{")
            self.branch(orelse)
            self.emit("}")

    def s_While(self, s) -> None:
        self.loop_at = len(self.lines)
        forever = isinstance(s.test, ast.Constant) and s.test.value
        sc = self.scoped()
        self.emit("while (true) {" if forever else f"while ({self.cond(s.test)}) {{")
        self.loop_body(s.body, s.orelse, "}")
        if forever:          # what stands before the first way out of it has run
            for x in s.body:
                if any(isinstance(n, (ast.Break, ast.Return)) for n in trees.walk(x)):
                    break
                if isinstance(x, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    sc.definite |= bound_names([x])[0]

    def s_For(self, s) -> None:
        self.loop_at = len(self.lines)
        loose = self.commutes(s)
        sc = self.scoped()
        before = set(sc.definite)
        close = self.for_open(s.target, s.iter, loose)
        inside = set(sc.definite)
        self.loop_body(s.body, s.orelse, close)
        sc.definite = before
        del inside

    def s_Break(self, s) -> None:
        flag = self.loops[-1]
        self.emit(f"{flag} = false; break;" if flag else "break;")

    def s_Continue(self, s) -> None:
        self.emit("continue;")

    def s_Return(self, s) -> None:
        f = self.scoped().func
        if f is None:
            raise NoJs("return")
        if s.value is None:
            self.add(f.ret, {"n"})
            self.emit("return null;")
            return
        code, ty = self.expr(s.value)
        self.add(f.ret, ty)
        self.emit(f"return {code};")

    def s_Assert(self, s) -> None:
        msg = '""'
        if s.msg is not None:
            code, ty = self.expr(s.msg)
            msg = self.text(code, ty)
        self.emit(f'if (!({self.cond(s.test)})) raise("AssertionError", {msg});')

    def s_Raise(self, s) -> None:
        if s.exc is None:
            if not self.caught:
                raise NoJs("raise")
            self.emit(f"throw {self.caught[-1]};")
            return
        e = s.exc
        if isinstance(e, ast.Name):
            code, ty = self.name(e.id)
            if any(isinstance(t, Cls) for t in ty):
                if any(t.method("__init__") for t in ty if isinstance(t, Cls)):
                    raise NoJs("raise")
                self.emit(f"throw thrown({code});")
                return
        else:
            code, ty = self.expr(e)
        self.emit(f"throw thrown({code});")

    def s_Try(self, s) -> None:
        sc = self.scoped()
        before = set(sc.definite)
        if (s.finalbody or any(h.type is None for h in s.handlers)) and any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(s)):
            raise NoJs("a yield in a try")        # Python runs it when nobody holds the generator any more
        if s.finalbody:
            self.emit("try {")
        ok = self.tmp() if s.orelse else None
        if s.handlers:
            if ok:
                self.emit(f"{ok} = false;")
            self.emit("try {")
        after = self.branch(s.body)
        outs = []
        if s.handlers:
            if ok:
                self.emit(f"{ok} = true;")
            e = self.fresh("e")
            self.emit(f"}} catch ({e}x) {{ const {e} = exc({e}x);")
            first, last = True, False
            for h in s.handlers:
                if h.type is None:
                    test = "true"
                else:
                    kinds = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
                    codes = [self.expr(k) for k in kinds]
                    if not all(any(isinstance(t, Cls) and t.exc for t in ty) for _, ty in codes):
                        raise NoJs("except")
                    if any(c in ("E.RecursionError", "E.MemoryError", "E.KeyboardInterrupt") for c, _ in codes):
                        raise NoJs("except")
                    test = " || ".join(f"{e} instanceof {c}" for c, _ in codes)
                self.emit(("" if first else "} else ") + f"if ({test}) {{")
                first = False
                sc.definite = set(before)
                if h.name:
                    names = {t.inst for _, ty in codes for t in ty if isinstance(t, Cls)}
                    subs = {c.inst for c in self.classes if c.exc and any(i.cls in c.mro() for i in names)}
                    self.emit(f"{self.put_name(h.name, names | subs)} = {e};")
                self.caught.append(e)
                outs.append(self.branch(h.body))
                self.caught.pop()
            del last
            self.emit(f"}} else throw {e};")
            self.emit("}")
        sc.definite = set(after if after is not None else before)
        if s.orelse:
            self.emit(f"if ({ok}) {{")
            after = self.branch(s.orelse)
            self.emit("}")
        rest = [x for x in [after, *outs] if x is not None]
        sc.definite = set.intersection(*rest) if rest else before
        if s.finalbody:
            self.emit("} finally {")
            self.block(s.finalbody)
            self.emit("}")

    def s_With(self, s) -> None:
        for w in s.items:
            e = w.context_expr
            if not (isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "open" and self.find("open") is None):
                raise NoJs("with")
            code, ty = self.expr(e)
            if w.optional_vars is not None:
                self.assign(w.optional_vars, code, ty)
        self.block(s.body)

    # ---- loops
    def is_builtin(self, e, *names) -> bool:
        return isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in names and self.find(e.func.id) is None and \
            not e.keywords and not any(isinstance(a, ast.Starred) for a in e.args)

    def for_open(self, target, e, loose=False) -> str:
        """Opens a loop; gives what closes it."""
        i = self.fresh("i")
        if self.is_builtin(e, "range"):
            a = [self.int_of(x) for x in e.args]
            lo, hi, st = ("0", a[0], "1") if len(a) == 1 else (a[0], a[1], a[2] if len(a) > 2 else "1")
            end = self.fresh("n")
            if re.fullmatch(r"-?\d+", st) and int(st):
                test = f"{i} < {end}" if int(st) > 0 else f"{i} > {end}"
                inc = f"{i}++" if st == "1" else f"{i}--" if st == "-1" else f"{i} += {st}"
                self.emit(f"for (let {i} = {lo}, {end} = {hi}; {test}; {inc}) {{")
            else:
                d = self.fresh("d")
                self.emit(f"for (let {i} = {lo}, {end} = {hi}, {d} = {st} || raise(\"ValueError\", \"range() arg 3 must not be zero\"); {d} > 0 ? {i} < {end} : {i} > {end}; {i} += {d}) {{")
            self.assign(target, i, frozenset("i"))
            return "}"
        if self.is_builtin(e, "enumerate") and e.args and isinstance(target, ast.Tuple) and len(target.elts) == 2:
            xs, ty = self.expr(e.args[0])
            if only(ty, "list", "tuple", "view") or ty == {"s"}:
                start = self.int_of(e.args[1]) if len(e.args) > 1 else "0"
                x = self.fresh("x")
                self.ordered(ty, loose)
                self.emit(f"for (let {i} = 0, {x} = {xs}{f', {i}s = {start}' if start != '0' else ''}; {i} < {x}.length; {i}++) {{")
                self.assign(target.elts[0], i if start == "0" else f"({i} + {i}s)", frozenset("i"))
                self.assign(target.elts[1], f"{x}[{i}]", self.elems(ty))
                return "}"
        if self.is_builtin(e, "zip") and isinstance(target, ast.Tuple) and len(target.elts) == len(e.args) > 0:
            got = [self.expr(a) for a in e.args]
            if all(only(ty, "list", "tuple", "view") or ty == {"s"} for _, ty in got):
                names = [self.fresh("x") for _ in got]
                heads = ", ".join(f"{n} = {c}" for n, (c, _) in zip(names, got))
                self.emit(f"for (let {i} = 0, {heads}; {' && '.join(f'{i} < {n}.length' for n in names)}; {i}++) {{")
                for t, n, (_, ty) in zip(target.elts, names, got):
                    self.ordered(ty, loose)
                    self.assign(t, f"{n}[{i}]", self.elems(ty))
                return "}"
        if self.is_builtin(e, "reversed") and len(e.args) == 1 and not self.is_builtin(e.args[0], "range"):
            xs, ty = self.expr(e.args[0])
            if only(ty, "list", "tuple", "view"):
                x = self.fresh("x")
                self.emit(f"for (let {x} = {xs}, {i} = {x}.length - 1; {i} >= 0 && {i} < {x}.length; {i}--) {{")
                self.assign(target, f"{x}[{i}]", self.elems(ty))
                return "}"
        if self.is_builtin(e, "reversed") and len(e.args) == 1 and self.is_builtin(e.args[0], "range") and len(e.args[0].args) < 3:
            a = [self.int_of(x) for x in e.args[0].args]
            lo, hi = ("0", a[0]) if len(a) == 1 else a
            self.emit(f"for (let {i} = {hi} - 1, {i}n = {lo}; {i} >= {i}n; {i}--) {{")
            self.assign(target, i, frozenset("i"))
            return "}"
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in ("items", "keys", "values") and not e.args:
            d, dty = self.expr(e.func.value)
            if only(dty, "dict"):
                self.ordered(dty, loose)
                x = self.fresh("x")
                self.emit(f"const {x} = {d}, {x}n = {x}.size;")
                over = x if e.func.attr == "items" else f"{x}.{e.func.attr}()"
                self.emit(f"for (const {i} of {over}) {{ if ({x}.size !== {x}n) changed();")
                key, val = (frozenset().union(*(getattr(t, k) for t in dty)) for k in ("key", "val"))
                if e.func.attr == "items":
                    if isinstance(target, ast.Tuple) and len(target.elts) == 2:
                        self.assign(target.elts[0], f"{i}[0]", key)
                        self.assign(target.elts[1], f"{i}[1]", val)
                    else:
                        st = self.site(e, "tuple")
                        self.set_items(st, [key, val])
                        self.assign(target, f"[{i}[0], {i}[1]]", {st})
                else:
                    self.assign(target, i, key if e.func.attr == "keys" else val)
                return "}"
        if isinstance(e, (ast.Tuple, ast.List)) and not any(isinstance(x, ast.Starred) for x in e.elts) and \
                isinstance(target, ast.Tuple) and all(isinstance(x, ast.Tuple) for x in e.elts):
            xs, ty = self.expr(e)
            if all(map(constant, e.elts)):       # a table of constants: made once
                xs = self.constant(xs)
        else:
            xs, ty = self.expr(e)
            if isinstance(e, ast.Set) and xs.startswith("new OSet(new OSet("):     # CPython reads the frozenset itself
                xs = xs[9:-1]
        self.ordered(ty, loose)
        each = self.elems(ty)
        if only(ty, "list", "tuple", "view") or ty == {"s"}:
            x = self.fresh("x")
            self.emit(f"for (let {i} = 0, {x} = {xs}; {i} < {x}.length; {i}++) {{")
            self.assign(target, f"{x}[{i}]", each)
        elif only(ty, "dict"):
            x = self.fresh("x")
            self.emit(f"const {x} = {xs}, {x}n = {x}.size;")
            self.emit(f"for (const {i} of {x}.keys()) {{ if ({x}.size !== {x}n) changed();")
            self.assign(target, i, each)
        elif only(ty, "set"):
            x = self.fresh("x")
            self.emit(f"const {x} = {xs}, {x}n = {x}.size;")
            self.emit(f"for (const {i} of {x}) {{ if ({x}.size !== {x}n) changed();")
            self.assign(target, i, each)
        elif ty and all(isinstance(t, Cls) and t.enum for t in ty):
            self.emit(f"for (const {i} of {xs}.$all) {{")
            self.assign(target, i, each)
        else:
            self.emit(f"for (const {i} of it({xs})) {{")
            self.assign(target, i, each)
        return "}"

    def constant(self, code) -> str:
        c = self.fresh("c")
        self.consts.append(f"const {c} = {code};")
        return c

    def set_items(self, st, tys) -> None:
        if st.items is None:
            st.items = [set() for _ in tys]
        for s, t in zip(st.items, tys):
            self.add(s, t)

    def commutes(self, loop) -> bool:
        """Is what this loop does the same in whatever order it goes?"""
        touched, fresh = set(), set()

        def name_of(e):
            return e.id if isinstance(e, ast.Name) else None

        def targets(t):
            if isinstance(t, ast.Name):
                fresh.add(t.id)
                return True
            return isinstance(t, ast.Tuple) and all(targets(x) for x in t.elts)

        def pure(e, skip=()) -> bool:
            for n in trees.walk(e):
                if isinstance(n, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)):
                    return False
                if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in (
                        "abs", "min", "max", "int", "len", "ord", "range", "tuple", "str", "sum", "any", "all", "sorted", "isinstance")):
                    return False
            return True
        reads: list = []

        def stmt(s) -> bool:
            if isinstance(s, (ast.Pass, ast.Continue)):
                return True
            if isinstance(s, ast.If):
                reads.append(s.test)
                return pure(s.test) and all(map(stmt, s.body + s.orelse))
            if isinstance(s, ast.For):
                reads.append(s.iter)
                return not s.orelse and targets(s.target) and pure(s.iter) and all(map(stmt, s.body))
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and targets(s.targets[0]):
                reads.append(s.value)
                return pure(s.value)
            if isinstance(s, ast.AugAssign) and isinstance(s.op, ast.Add) and pure(s.value) and isinstance(s.target, ast.Subscript) and (n := name_of(s.target.value)):
                touched.add(n)
                reads.extend([s.value, s.target.slice])
                marks.append(s.target.value)
                return pure(s.target.slice)
            if isinstance(s, ast.AugAssign) and isinstance(s.op, ast.Add) and pure(s.value) and (n := name_of(s.target)):
                touched.add(n)
                reads.append(s.value)
                nums.append(s.value)
                return True
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) and \
                    s.value.func.attr in ("add", "discard") and (n := name_of(s.value.func.value)) and len(s.value.args) == 1:
                touched.add(n)
                reads.append(s.value.args[0])
                return pure(s.value.args[0])
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Subscript) and \
                    (n := name_of(s.targets[0].value)) and isinstance(s.value, ast.BinOp) and isinstance(s.value.op, ast.Add) and \
                    isinstance(s.value.left, ast.Call) and isinstance(s.value.left.func, ast.Attribute) and s.value.left.func.attr == "get" and \
                    name_of(s.value.left.func.value) == n and pure(s.value.right) and trees.same(s.value.left.args[0], s.targets[0].slice):
                touched.add(n)
                reads.extend([s.value.right, s.targets[0].slice])
                marks.append(s.targets[0].value)
                return pure(s.targets[0].slice)
            return False
        marks: list = []
        nums: list = []
        if loop.orelse or not targets(loop.target) or not all(map(stmt, loop.body)):
            return False
        for e in reads:              # what it changes is not looked at, but for `x not in seen`
            inside = {id(c) for n in trees.walk(e) if isinstance(n, ast.Compare) and all(isinstance(o, (ast.In, ast.NotIn)) for o in n.ops) for c in n.comparators}
            if any(isinstance(n, ast.Name) and n.id in touched and id(n) not in inside for n in trees.walk(e)):
                return False
        scope = self.scoped().node or self.tree
        here = {id(n) for n in trees.walk(loop)}
        if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in fresh - touched and id(n) not in here and
               n.lineno > loop.lineno for n in trees.walk(scope)):
            return False
        for e in marks + nums:       # only sums of ints are the same in any order
            ty = self.expr(e)[1]
            for t in ty:
                if e in nums and t != "i" or isinstance(t, Site) and t.kind not in ("dict", "list"):
                    return False
        over = self.expr(loop.iter)[1]
        if any(isinstance(t, Site) and t.loose or self.unordered(t) for t in over):
            for e in marks:
                for t in self.expr(e)[1]:
                    if isinstance(t, Site) and t.kind == "dict" and not t.loose:
                        t.loose = True
                        self.changed = True
                    if t.val - {"i"} if isinstance(t, Site) and t.kind == "dict" else False:
                        return False
        return True

    # ---- functions and classes
    def decorators(self, node) -> list:
        out = []
        for d in node.decorator_list:
            f = d.func if isinstance(d, ast.Call) else d
            if isinstance(f, ast.Name) and self.find(f.id) is None and f.id in ("property", "staticmethod", "classmethod"):
                out.append(f.id)
            elif isinstance(f, ast.Attribute) and f.attr == "setter" and isinstance(f.value, ast.Name):
                out.append("setter")
            else:
                ty = self.expr(f)[1]
                n = next((t.name for t in ty if isinstance(t, Ext)), None)
                if n in ("functools.lru_cache", "functools.cache"):
                    out.append("cache")
                elif n in ("abc.abstractmethod", "typing.override", "functools.wraps"):
                    pass
                elif n == "dataclasses.dataclass":
                    out.append("dataclass")
                elif n == "functools.total_ordering":
                    out.append("order")
                else:
                    raise NoJs("a decorator")
        return out

    def func(self, node, name, kind="fn") -> Func:
        k = (id(node), "func")
        if k not in self.memo:
            self.memo[k] = Func(node, name, kind)
        return self.memo[k]

    def s_FunctionDef(self, s) -> None:
        decs = self.decorators(s)
        f = self.func(s, s.name)
        sc = self.scope
        code = self.function(f, f"{s.name}_" if s.name in sc.once and not decs else "")
        if decs == ["cache"]:
            n = len(f.names)
            if f.rest or f.kwonly or f.gen:
                raise NoJs("a cache")
            code = f"{'memo1' if n == 1 and not f.ndef else 'memo2' if n == 2 and not f.ndef else 'memo'}({code})"
        elif decs:
            raise NoJs("a decorator")
        sc.definite.add(s.name)
        self.add(sc.vars.setdefault(s.name, set()), {f})
        if s.name in sc.once and not decs:
            self.emit(code)
        else:
            sc.once.discard(s.name)
            self.emit(f"{s.name}_ = {code};")

    def function(self, f: Func, head: str, method="") -> str:
        """`function head(params) { ... }`; a method of a class where `method` says how it starts."""
        node = f.node
        sc = Scope("fn", self.scope, node)
        sc.func = f
        if id(node) not in self.facts:
            self.facts[id(node)] = (*bound_names(node.body), any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in own_nodes(node)))
        names, outer, count, isgen = self.facts[id(node)]
        sc.outer = outer
        for n in f.types:
            sc.vars[n] = f.types[n]
            sc.params.add(n)
            sc.definite.add(n)
        for n in names - set(f.types):
            sc.vars[n] = self.memo.setdefault((id(node), "var", n), set())
        sc.once = {s.name for s in node.body if isinstance(s, (ast.FunctionDef, ast.ClassDef)) and count[s.name] == 1 and s.name not in f.types}
        a = node.args
        defaults = dict(zip(f.names[len(f.names) - f.ndef:], a.defaults)) | {n: d for n, d in zip(f.kwonly, a.kw_defaults) if d is not None}
        params = []
        for n in f.names + f.kwonly:
            if f.kind in ("method", "class", "property") and n == f.names[0]:
                continue
            p = n + "_"
            if n in defaults:
                code, ty = self.expr(defaults[n])
                self.add(f.types[n], ty)
                if not isinstance(defaults[n], ast.Constant) and not re.fullmatch(r"-?[\d.]+|\"[^\"]*\"", code):
                    t = self.fresh("v")
                    self.emit(f"const {t} = {code};")
                    code = t
                p += f" = {code}"
            params.append(p)
        if f.rest:
            st = self.site(node, "tuple", "rest")
            self.add(f.types[f.rest], {st})
            params.append(f"...{f.rest}_")
        if isgen and f.gen is None:
            f.gen = self.site(node, "iter", "gen")
        saved = self.scope, self.lines, self.loops, self.caught
        self.scope, self.lines, self.loops, self.caught = sc, [], [], []
        if method.startswith("static"):
            pass
        self.block(node.body)
        if not ends(node.body):
            self.add(f.ret, {"n"})
            if not isgen and f.name != "__init__":
                self.emit("return null;")
        body = self.lines
        self.scope, self.lines, self.loops, self.caught = saved
        pre = []
        if f.kind in ("method", "property"):
            pre.append(f"let {f.names[0]}_ = this;")
        elif f.kind == "class":
            pre.append(f"let {f.names[0]}_ = typeof this === \"function\" ? this : this.constructor;")
        decls = [n + "_" for n in sorted(names - set(f.types)) if n not in sc.once] + sc.decls
        if decls:
            pre.append(f"let {', '.join(decls)};")
        star = "*" if isgen else ""
        if f.kind == "fn":
            return f"function{star} {head}({', '.join(params)}) {{\n" + "\n".join(pre + body) + "\n}"
        return f"{method}{star}{head}({', '.join(params)}) {{\n" + "\n".join(pre + body) + "\n}"

    def s_ClassDef(self, s) -> None:
        k = (id(s), "class")
        if k not in self.memo:
            self.memo[k] = Cls(s.name, s)
            self.classes.append(self.memo[k])
        c = self.memo[k]
        if s.keywords:
            raise NoJs("a class")
        if self.scope.kind not in ("module", "fn"):
            raise NoJs("a class in a class")
        decs = [d for d in self.decorators(s)]
        base = "PyObj"
        bases = []
        for b in s.bases:
            code, ty = self.expr(b.value if isinstance(b, ast.Subscript) else b)
            t = next(iter(ty), None)
            if isinstance(t, Cls):
                if t.tup:
                    raise NoJs("a base class")
                bases.append(t)
                base = code
            elif isinstance(t, Ext) and t.name in ("abc.ABC", "typing.Protocol", "typing.Generic"):
                pass
            elif isinstance(t, Ext) and t.name == "enum.Enum":
                c.enum = True
            elif isinstance(t, Ext) and t.name == "typing.NamedTuple":
                c.tup = True
            elif isinstance(b, ast.Name) and b.id == "object":
                pass
            else:
                raise NoJs("a base class")
        if len(bases) > 1:
            raise NoJs("two base classes")
        c.bases = bases
        c.exc = any(b.exc for b in bases)
        if any(b.enum for b in bases):
            raise NoJs("an Enum")
        data = "dataclass" in decs or c.tup
        if any(b.fields is not None for b in bases) and not data:
            c.fields = None
        out, after, fields = [], [], []
        sc = Scope("class", self.scope, s)
        sc.cls = c
        sc.vars = c.attrs
        saved_lines, saved_scope = self.lines, self.scope
        self.lines = after
        self.scope = sc
        n_auto = 0
        members = []
        for x in s.body:
            if isinstance(x, ast.FunctionDef):
                self.scope = saved_scope
                ds = self.decorators(x)
                self.scope = sc
                if [d for d in ds if d not in ("property", "staticmethod", "classmethod", "setter")] or len(ds) > 1:
                    raise NoJs("a decorator")
                kind = {"property": "property", "staticmethod": "static", "classmethod": "class", "setter": "property"}.get(ds[0] if ds else "", "method")
                f = self.func(x, x.name, kind)
                key = x.name + ".setter" if ds == ["setter"] else x.name
                if key not in c.methods:
                    c.methods[key] = f
                    self.changed = True
                if kind in ("method", "property") and not f.names:
                    raise NoJs("a method")
                if kind == "class":
                    self.add(f.types[f.names[0]], {c} | {d for d in self.classes if c in d.mro()})
                self.klass.append(c)
                cls_scope = self.scope
                fs = Scope("class", saved_scope, s)        # a method does not see the names of the class
                fs.cls = c
                self.scope = fs
                out.append(self.function(f, f"{x.name}_", {"property": "get ", "setter": "set "}.get(ds[0] if ds else "", "")))
                self.scope = cls_scope
                self.klass.pop()
            elif isinstance(x, (ast.Pass, ast.Expr)):
                if isinstance(x, ast.Expr) and not isinstance(x.value, ast.Constant):
                    raise NoJs("a class")
            elif isinstance(x, ast.AnnAssign) and isinstance(x.target, ast.Name):
                if data and not (isinstance(x.annotation, ast.Subscript) and isinstance(x.annotation.value, ast.Name) and x.annotation.value.id == "ClassVar"):
                    default = factory = None
                    if isinstance(x.value, ast.Call) and any(isinstance(t, Ext) and t.name == "dataclasses.field" for t in self.expr(x.value.func)[1]):
                        for kw in x.value.keywords:
                            if kw.arg == "default":
                                default = kw.value
                            elif kw.arg == "default_factory":
                                factory = kw.value
                            else:
                                raise NoJs("a field")
                    else:
                        default = x.value
                    fields.append((x.target.id, default, factory))
                elif x.value is not None:
                    code, ty = self.expr(x.value)
                    self.assign(x.target, code, ty)
            elif isinstance(x, ast.Assign) and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name):
                name = x.targets[0].id
                if name in ("__slots__", "__match_args__"):
                    continue
                if c.enum:
                    n_auto += 1
                    if isinstance(x.value, ast.Call) and any(isinstance(t, Ext) and t.name == "enum.auto" for t in self.expr(x.value.func)[1]):
                        code, ty = str(n_auto), frozenset("i")
                    else:
                        code, ty = self.expr(x.value)
                        if isinstance(x.value, ast.Constant) and type(x.value.value) is int:
                            n_auto = x.value.value
                    members.append((name, code))
                    self.add(c.held.setdefault("value", set()), ty)
                    self.add(c.held.setdefault("name", set()), {"s"})
                    self.add(c.attrs.setdefault(name, set()), {c.inst})
                else:
                    code, ty = self.expr(x.value)
                    self.assign(x.targets[0], code, ty)
            else:
                raise NoJs("a class")
        self.lines, self.scope = saved_lines, saved_scope
        if c.enum:
            out.append(f"__str___() {{ return {json.dumps(s.name + '.')} + this.name_; }}" if "__str__" not in c.methods else "")
            for i, (name, code) in enumerate(members):
                after.append(f"enumItem({s.name}_, {json.dumps(name)}, {code});")
        if data:
            for b in c.bases:
                if b.fields:
                    fields = [x for x in b.fields if x[0] not in {y[0] for y in fields}] + fields
            c.fields = fields
            if any(isinstance(t, ast.Call) and t.keywords for t in s.decorator_list):
                for t in s.decorator_list:
                    for kw in getattr(t, "keywords", ()):
                        on = isinstance(kw.value, ast.Constant) and kw.value.value
                        if kw.arg == "order":
                            c.order = on
                        elif kw.arg == "frozen":
                            c.frozen = on
                        elif kw.arg == "eq":
                            c.noeq = not on
                        elif kw.arg not in ("slots", "init", "repr", "kw_only", "unsafe_hash") or kw.arg in ("init", "repr", "kw_only", "unsafe_hash"):
                            if kw.arg != "slots":
                                raise NoJs("a dataclass")
            out += self.dataclass(c)
        if c.exc and not base.startswith("E.") and base == "PyObj":
            base = "E.Exception"
        c.made_methods = {"__eq__"} if data and not getattr(c, "noeq", False) else set()
        if c.order:
            c.made_methods |= {"__lt__", "__gt__"}
        if "order" in decs:
            if "__lt__" not in c.methods or "__eq__" not in c.methods:
                raise NoJs("total_ordering")
            out.append("get $order() { return true; }")
            out.append("__ge___(o) { return !truth(this.__lt___(o)); }\n__le___(o) { return truth(this.__lt___(o)) || truth(this.__eq___(o)); }\n__gt___(o) { return !truth(this.__lt___(o)) && !truth(this.__eq___(o)); }")
        if "__eq__" in c.methods and "__hash__" not in c.methods or "__hash__" in c.methods:
            pass
        self.add(self.scope.vars.setdefault(s.name, set()), {c})
        self.scope.definite.add(s.name)
        text = f"class {s.name}_ extends {base} {{\n" + "\n".join(x for x in out if x) + "\n}"
        if s.name in self.scope.once:
            self.emit(text)
        else:
            self.emit(f"{s.name}_ = {text};")
        for x in after:
            self.emit(x)
        self.emit(self.maker(c))
        if not c.enum:
            self.emit(f"{s.name}_.$new = $new_{s.name};")

    def maker(self, c) -> str:
        """The function that makes an object of the class."""
        n = f"$new_{c.name}"
        if any(trees.text(d).endswith("abstractmethod") for k in c.mro() for m in k.methods for d in getattr(c.method(m).node, "decorator_list", ())):
            return f"function {n}() {{ deopt(\"an abstract class\"); }}"
        if c.exc:
            return f"function {n}(...a) {{ const o = new {c.name}_(); o.args_ = a; o.__init___(...a); return o; }}"
        if c.enum:
            return ""
        f = c.method("__init__")
        ps = [f"p{i}" for i in range(len(c.fields) if c.fields is not None and f is None else len(f.names) - 1 + len(f.kwonly) if f else 0)]
        if f and f.rest:
            return f"function {n}(...a) {{ const o = new {c.name}_(); o.__init___(...a); return o; }}"
        init = f"o.__init___({', '.join(ps)}); " if f or c.fields is not None else ""
        return f"function {n}({', '.join(ps)}) {{ const o = new {c.name}_(); {init}return o; }}"

    def dataclass(self, c) -> list:
        out = []
        names = [n for n, *_ in c.fields]
        if "__init__" not in c.methods:
            ps, pre = [], []
            for n, default, factory in c.fields:
                if factory is not None:
                    code, ty = self.call_of(factory, [])
                    self.add(c.held.setdefault(n, set()), ty)
                    pre.append(f"if ({n}_ === undefined) {n}_ = {code};")
                    ps.append(n + "_")
                elif default is not None:
                    code, ty = self.expr(default)
                    self.add(c.held.setdefault(n, set()), ty)
                    ps.append(f"{n}_ = {code}")
                else:
                    ps.append(n + "_")
            post = "this.__post_init___(); " if c.method("__post_init__") else ""
            out.append(f"__init___({', '.join(ps)}) {{ {' '.join(pre)} {' '.join(f'this.{n}_ = {n}_;' for n in names)} {post}}}")
        if "__repr__" not in c.methods:
            shown = " + \", \" + ".join(f'"{n}=" + repr(this.{n}_, {self.desc(self.attr_types(c.inst, n))})' for n in names) or '""'
            for n in names:
                self.touch_text(self.attr_types(c.inst, n))
            out.append(f"__repr___() {{ return {json.dumps(c.name + '(')} + {shown} + \")\"; }}")
        same = f"o instanceof {c.name}_" + "".join(f" && (this.{n}_ === o.{n}_ || deq(this.{n}_, o.{n}_))" for n in names)
        arr = "[" + ", ".join(f"this.{n}_" for n in names) + "]"
        if "__eq__" not in c.methods and not getattr(c, "noeq", False):
            out.append(f"__eq___(o) {{ return o === this || {same}" + (f" || Array.isArray(o) && deq({arr}, o)" if c.tup else "") + "; }")
        if c.frozen or c.tup:
            out.append(f"$key() {{ return encs({arr}); }}")
        if c.tup:
            out.append(f"$arr() {{ return {arr}; }}")
        if c.order:
            out.append(f"get $order() {{ return true; }}\n$arr2() {{ return {arr}; }}\n__lt___(o) {{ return dcmp(this.$arr2(), o.$arr2()) < 0; }}\n__gt___(o) {{ return dcmp(this.$arr2(), o.$arr2()) > 0; }}\n"
                       "__le___(o) { return dcmp(this.$arr2(), o.$arr2()) <= 0; }\n__ge___(o) { return dcmp(this.$arr2(), o.$arr2()) >= 0; }")
        return out

    def namedtuple(self, name, call) -> None:
        k = (id(call), "class")
        if k not in self.memo:
            self.memo[k] = Cls(name, call)
            self.classes.append(self.memo[k])
        c = self.memo[k]
        a = call.args
        if len(a) != 2 or call.keywords or self.scope.kind != "module":
            raise NoJs("a namedtuple")
        v = a[1]
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            fields = v.value.replace(",", " ").split()
        elif isinstance(v, (ast.List, ast.Tuple)) and all(isinstance(x, ast.Constant) for x in v.elts):
            fields = [x.value for x in v.elts]
        else:
            raise NoJs("a namedtuple")
        c.tup, c.fields, c.made_methods = True, [(n, None, None) for n in fields], {"__eq__"}
        self.put_name(name, {c})
        self.emit(f"{name}_ = class {name}_ extends PyObj {{\n" + "\n".join(self.dataclass(c)) + "\n};")
        self.emit(self.maker(c))
        self.emit(f"{name}_.$new = $new_{name};")

    # ---- expressions: (code, kinds)
    def expr(self, e) -> tuple:
        m = getattr(self, "e_" + type(e).__name__, None)
        if m is None:
            raise NoJs(type(e).__name__)
        code, ty = m(e)
        return code, frozenset(ty)

    def int_of(self, e) -> str:
        code, ty = self.expr(e)
        if ty and not ints(ty):
            return f"Number({code})" if "n" not in ty and not ty - NUMS and not ty & FLOATS else f"asInt({code})"
        return code

    def e_Constant(self, e):
        v = e.value
        if v is None:
            return "null", "n"
        if v is True or v is False:
            return str(v).lower(), "b"
        if isinstance(v, int):
            return (f"{v}n" if abs(v) > 2 ** 53 - 1 else str(v)), "i"
        if isinstance(v, float):
            return ("Infinity", "e") if v == float("inf") else (repr(v), "f")
        if isinstance(v, str):
            if any(ord(ch) > 0xffff or 0xd800 <= ord(ch) < 0xe000 for ch in v):
                raise NoJs("a character past U+FFFF")
            return json.dumps(v), "s"
        raise NoJs("a constant")

    def name(self, n) -> tuple:
        s = self.find(n)
        if s is None:
            if n == "__name__":
                return '"__main__"', frozenset("s")
            if (c := pyjslib.exception(n)) is not None:
                return f"E.{n}", frozenset({self.exc_class(n)})
            if n in pyjslib.TYPES:
                return f"deopt(\"{n}\")", frozenset({self.ext(n)})
            raise NoJs(f"the name {n}")
        ty = frozenset(s.vars[n])
        if s.kind == "class":
            return f"{s.cls.name}_.prototype.{n}_", ty
        if s.kind == "fn" and s is self.scoped() and n not in s.definite and n not in s.once:
            return f"U({n}_)", ty
        if s.kind == "module" and s is self.scoped() and n not in s.definite and n not in s.once:
            return f"U({n}_)", ty
        return n + "_", ty

    def e_Name(self, e):
        return self.name(e.id)

    def e_JoinedStr(self, e):
        parts = []
        for v in e.values:
            if isinstance(v, ast.Constant):
                parts.append(self.e_Constant(v)[0])
                continue
            code, ty = self.expr(v.value)
            if v.conversion == 114:
                self.touch_text(ty)
                code, ty = f"repr({code}, {self.desc(ty)})", frozenset("s")
            elif v.conversion == 115:
                code, ty = self.text(code, ty), frozenset("s")
            elif v.conversion not in (-1,):
                raise NoJs("!a")
            if v.format_spec is None:
                parts.append(self.text(code, ty))
            else:
                parts.append(self.formatted(code, ty, v.format_spec))
        parts = [p for p in parts if p != '""'] or ['""']
        if not parts[0].startswith('"') and len(parts) > 1 or len(parts) == 1 and not parts[0].startswith(('"', "istr(", "floatRepr(", "str(", "repr(", "fmt(", "fixed(")):
            parts.insert(0, '""')
        return "(" + " + ".join(parts) + ")", "s"

    def formatted(self, code, ty, spec) -> str:
        if all(isinstance(x, ast.Constant) for x in spec.values):
            text = "".join(x.value for x in spec.values)
            if (m := re.fullmatch(r"\.(\d)f", text)) and floats(ty):
                return f"fixed({code}, {m[1]})"
            if (m := re.fullmatch(r"0?(\d+)d?", text)) and ty == {"i"} and text[0] in "0123456789":
                return f"istr({code}).padStart({m[1]})" if text[0] != "0" else f"fmt({code}, {json.dumps(text)}, {self.desc(ty)})"
            s = json.dumps(text)
        else:
            s = self.e_JoinedStr(spec)[0]
        self.touch_text(ty)
        if not ty - {"b", "n"} and ty:
            raise NoJs("a format")
        if "b" in ty:
            raise NoJs("a format")
        return f"fmt({code}, {s}, {self.desc(ty)})"

    e_TemplateStr = None

    def e_Tuple(self, e):
        st = self.site(e, "tuple")
        if any(isinstance(x, ast.Starred) for x in e.elts):
            return self.spread(e.elts, st), {st}
        got = [self.expr(x) for x in e.elts]
        self.set_items(st, [t for _, t in got])
        return "[" + ", ".join(c for c, _ in got) + "]", {st}

    def spread(self, elts, st) -> str:
        out = []
        for x in elts:
            if isinstance(x, ast.Starred):
                c, t = self.expr(x.value)
                self.ordered(t)
                self.add(st.elem, self.elems(t))
                out.append(f"...it({c})")
            else:
                c, t = self.expr(x)
                self.add(st.elem, t)
                out.append(c)
        return "[" + ", ".join(out) + "]"

    def e_List(self, e):
        st = self.site(e, "list")
        return self.spread(e.elts, st), {st}

    def e_Set(self, e):
        st = self.site(e, "set")
        code, cls = self.spread(e.elts, st), self.setcls(st)
        if cls == "OSet" and len(e.elts) > 2 and all(map(constant, e.elts)):     # CPython: a frozenset, and a set of what is in it
            code = f"new OSet({code})"
        return f"new {cls}({code})", {st}

    def e_Dict(self, e):
        st = self.site(e, "dict")
        pairs, starred = [], False
        for k, v in zip(e.keys, e.values):
            vc, vt = self.expr(v)
            if k is None:
                if not only(vt, "dict") and vt:
                    raise NoJs("**")
                for t in vt:
                    self.add(st.key, t.key)
                    self.add_vals(st, t)
                self.ordered(vt)
                pairs.append(f"...{vc}")
                starred = True
                continue
            kc, kt = self.expr(k)
            self.add(st.key, kt)
            self.add_val(st, kc, vt)
            pairs.append(f"[{kc}, {vc}]")
        del starred
        self.key_ok(st.key)
        return f"new {self.mapcls(st)}({'[' + ', '.join(pairs) + ']' if pairs else ''})", {st}

    def keyclass(self, ty, plain, tuples) -> str:
        """Which kind of Map holds these keys?"""
        if all(t in PRIMS or isinstance(t, (Cls, Func)) or isinstance(t, Inst) and not t.cls.method("__eq__") and not t.cls.method("__hash__") and t.cls.fields is None
               for t in ty):
            return plain
        for t in ty:
            if isinstance(t, Site) and t.kind not in ("tuple", "set") or isinstance(t, Inst) and (
                    t.cls.method("__hash__") or t.cls.method("__eq__") or t.cls.fields is not None and not (t.cls.frozen or t.cls.tup)):
                if ty & PRIMS - {"n"}:
                    return "P" + plain
                raise NoJs("a key")
        if all(isinstance(t, Site) and t.items is not None and all(x <= {"i"} for x in t.items) for t in ty):
            n = {len(t.items) for t in ty}
            if n == {2} or n == {3}:
                return tuples + str(n.pop())
        return tuples

    def mapcls(self, st) -> str:
        return self.keyclass(st.key, "Map", "TMap")

    def setcls(self, st) -> str:
        return "FSet" if st.frozen else "OSet" if self.exact and all(map(hashed, st.elem)) else self.keyclass(st.elem, "Set", "TSet")

    def e_NamedExpr(self, e):
        code, ty = self.expr(e.value)
        return f"({self.put_name(e.target.id, ty)} = {code})", ty

    def e_Lambda(self, e):
        f = self.func(e, "lambda", "lambda")
        sc = Scope("fn", self.scope, e)
        sc.func = f
        for n in f.types:
            sc.vars[n] = f.types[n]
            sc.definite.add(n)
        a = e.args
        params = []
        defaults = dict(zip(f.names[len(f.names) - f.ndef:], a.defaults))
        for n in f.names + f.kwonly:
            if n in defaults:
                code, ty = self.expr(defaults[n])
                self.add(f.types[n], ty)
                params.append((n + "_", code))
            else:
                params.append((n + "_", None))
        if f.rest:
            self.add(f.types[f.rest], {self.site(e, "tuple", "rest")})
        saved, self.scope = self.scope, sc
        saved_lines, self.lines = self.lines, []
        saved_loops, self.loops = self.loops, []
        code, ty = self.expr(e.body)
        self.scope, self.lines, self.loops = saved, saved_lines, saved_loops
        self.add(f.ret, ty)
        body = f"({code})" if not sc.decls else f"{{ let {', '.join(sc.decls)}; return {code}; }}"
        ps = [f"{n} = ${n}" if d is not None else n for n, d in params] + ([f"...{f.rest}_"] if f.rest else [])
        fn = f"(({', '.join(ps)}) => {body})"
        held = [(n, d) for n, d in params if d is not None]
        if held:          # defaults have the value of now
            fn = f"(({', '.join('$' + n for n, _ in held)}) => {fn})({', '.join(d for _, d in held)})"
        return fn, {f}

    def e_IfExp(self, e):
        c = self.cond(e.test)
        a, at = self.expr(e.body)
        b, bt = self.expr(e.orelse)
        return f"({c} ? {a} : {b})", at | bt

    def e_BoolOp(self, e):
        op = "&&" if isinstance(e.op, ast.And) else "||"
        got = [self.expr(v) for v in e.values]
        ty = frozenset().union(*(t for _, t in got))
        if all(t == {"b"} for _, t in got):
            return "(" + f" {op} ".join(c for c, _ in got) + ")", ty
        code = got[-1][0]
        for c, t in reversed(got[:-1]):
            if self.js_truth(t):
                code = f"({c} {op} {code})"
            else:
                x = self.tmp()
                code = f"(truth({x} = {c}) ? {code} : {x})" if op == "&&" else f"(truth({x} = {c}) ? {x} : {code})"
        return code, ty

    def js_truth(self, ty) -> bool:
        """Is it true in JavaScript just when it is in Python?"""
        return bool(ty) and all(t in PRIMS or isinstance(t, (Func, Cls)) or isinstance(t, Site) and t.kind in ("rx", "rm") or isinstance(t, Inst) and not t.cls.method("__bool__") and not t.cls.method("__len__") and
                                not t.cls.tup for t in ty)

    def cond(self, e) -> str:
        """What stands in an `if`."""
        if isinstance(e, ast.BoolOp):
            op = " && " if isinstance(e.op, ast.And) else " || "
            return "(" + op.join(self.cond(v) for v in e.values) + ")"
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return f"!({self.cond(e.operand)})"
        code, ty = self.expr(e)
        return self.truthy(code, ty)

    def truthy(self, code, ty) -> str:
        self.touch(ty, "__bool__")
        self.touch(ty, "__len__")
        if self.js_truth(ty):
            return code
        if only(ty, "list", "tuple", "view"):
            return f"{code}.length > 0"
        if only(ty, "dict", "set"):
            return f"{code}.size > 0"
        if only(ty, "deque"):
            return f"{code}.n > 0"
        return f"truth({code})"

    def e_UnaryOp(self, e):
        if isinstance(e.op, ast.Not):
            return f"!({self.cond(e.operand)})", "b"
        if isinstance(e.op, ast.USub) and isinstance(e.operand, ast.Constant) and type(e.operand.value) in (int, float):
            c, t = self.expr(e.operand)
            return ("0" if c == "0" else f"-{c}"), t
        code, ty = self.expr(e.operand)
        if isinstance(e.op, ast.USub) and code.startswith("-"):
            code = f"({code})"
        if isinstance(e.op, ast.USub):
            if ints(ty):
                return f"neg({code})", "i"
            if floats(ty):
                return f"(-{code})", ty
            return f"dneg({code})", frozenset("i" if t == "b" else t for t in ty if t in NUMS) | self.touch(ty, "__neg__")
        if isinstance(e.op, ast.Invert):
            if ty and not ints(ty):
                raise NoJs("~")
            return f"inv({code})", "i"
        if ty and not num(ty) or "b" in ty:
            raise NoJs("unary +")
        return code, ty

    def e_BinOp(self, e):
        if isinstance(e.op, (ast.Mod, ast.BitAnd)) and (r := self.mulmod(e)):
            return r
        a, at = self.expr(e.left)
        b, bt = self.expr(e.right)
        return self.binop(e.op, a, at, b, bt, e)

    def mulmod(self, e):
        """(a * b + c) % m and (a * b + c) & (2**k - 1), where a * b may be past 2**53"""
        x, c, ct = e.left, "0", frozenset("i")
        mul = x.left if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Add) else x
        if not (isinstance(mul, ast.BinOp) and isinstance(mul.op, ast.Mult)):
            return None
        a, at = self.expr(mul.left)
        b, bt = self.expr(mul.right)
        if mul is not x:
            c, ct = self.expr(x.right)
        m, mt = self.expr(e.right)
        if not all(t == {"i"} for t in (at, bt, ct, mt)):
            return None
        if isinstance(e.op, ast.BitAnd):
            try:
                v = eval(compile(ast.Expression(e.right), "", "eval"), {"__builtins__": {}}) if all(
                    isinstance(n, (ast.Constant, ast.BinOp, ast.operator, ast.operand if hasattr(ast, "operand") else ast.Constant)) for n in trees.walk(e.right)) else None
            except Exception:
                v = None
            if not isinstance(v, int) or v <= 0 or v & (v + 1) or v > 2 ** 32:
                return None
            m = str(v + 1)
        return f"mulmod({a}, {b}, {c}, {m})", "i"

    OPS = {ast.Add: ("add", "dadd", "__add__", "__radd__"), ast.Sub: ("sub", "dsub", "__sub__", "__rsub__"),
           ast.Mult: ("mul", "dmul", "__mul__", "__rmul__"), ast.FloorDiv: ("fdiv", "dfdiv", "__floordiv__", "__rfloordiv__"),
           ast.Mod: ("mod", "dmod", "__mod__", "__rmod__"), ast.Div: ("idiv", "div", "__truediv__", "__rtruediv__"),
           ast.Pow: ("ipowd", "powm", "__pow__", "__rpow__")}
    BITS = {ast.BitAnd: ("band", "setAnd"), ast.BitOr: ("bor", "setOr"), ast.BitXor: ("bxor", "setXor"), ast.LShift: ("lsh", None), ast.RShift: ("rsh", None)}

    def by_number(self, op: str, n: int) -> str:
        """a % n or a // n for a number written in the program."""
        name = f"${op}{n}"
        if name not in self.small:
            self.small.add(name)
            two = not n & (n - 1)
            if op == "mod":
                short = f"if ((a | 0) === a) return a & {n - 1}; " if two else ""
                body = f"{short}const r = a % {n}; return r < 0 ? r + {n} : r + 0;"
            else:
                body = f"return {f'(a | 0) === a ? a >> {n.bit_length() - 1} : ' if two else ''}Math.floor(a / {n});"
            self.consts.append(f"function {name}(a) {{ if (typeof a === 'number') {{ {body} }} return {op}(a, {n}); }}")
        return name

    def binop(self, op, a, at, b, bt, node):
        code, ty = self.operate(op, a, at, b, bt, node)
        return code, frozenset(ty)

    def operate(self, op, a, at, b, bt, node):
        k = type(op)
        if "n" in at and num(at - {"n"}) and num(bt - {"n"}):
            a, at = f"U({a} ?? undefined)", at - {"n"}
        if "n" in bt and num(bt - {"n"}) and num(at):
            b, bt = f"U({b} ?? undefined)", bt - {"n"}
        if k in self.BITS:
            fn, st = self.BITS[k]
            if st and sites(at, "set") and (only(bt, "set") or not bt) and only(at, "set"):
                return self.set_op(st, a, at, b, bt, node)
            if k is ast.BitOr and sites(at, "dict") and only(at, "dict") and (only(bt, "dict") or not bt):
                return self.dict_or(a, at, b, bt, node)
            if at and not ints(at) or bt and not ints(bt):
                raise NoJs("a bit operation")
            return f"{fn}({a}, {b})", "b" if at == bt == {"b"} and st else "i"
        if k not in self.OPS:
            raise NoJs("an operator")
        fast, slow, dunder, rdunder = self.OPS[k]
        if k is ast.Sub and only(at, "set") and (only(bt, "set") or not bt):
            return self.set_op("setSub", a, at, b, bt, node)
        if num(at) and num(bt):
            if k is ast.Div:
                return f"{'idiv' if ints(at) and ints(bt) else 'div'}({a}, {b})", "f"
            if k is ast.Pow:
                if ints(at) and ints(bt):
                    if b.startswith("-"):
                        return f"powf({a}, {b})", "f"
                    return f"ipowd({a}, {b})", "i"
                if floats(at) or floats(bt):
                    return f"powf({a}, {b})", "f"
                return f"powm({a}, {b})", frozenset("if")
            ty = set()
            for x in at:
                for y in bt:
                    p = {x, y}
                    ty.add("f" if "f" in p else "e" if "e" in p else "i")
            if ty == {"i"}:
                if at == {"b"}:
                    a = f"(+{a})"
                if bt == {"b"}:
                    b = f"(+{b})"
                if k in (ast.Mod, ast.FloorDiv) and b.isdecimal() and 0 < int(b) < 2 ** 30:
                    return f"{self.by_number(fast, int(b))}({a})", ty
                return f"{fast}({a}, {b})", ty
            if floats(at) or floats(bt):
                if k is ast.FloorDiv:
                    return f"ffdiv({a}, {b})", "f"
                if k is ast.Mod:
                    return f"fmodp({a}, {b})", "f"
                return f"({a} { {ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}[k]} {b})", ty
            return f"{slow}({a}, {b})", ty
        if k is ast.Add and at == bt == {"s"}:
            return f"({a} + {b})", "s"
        if k is ast.Mod and at == {"s"}:
            self.touch_text(bt)
            return f"percent({a}, {b}, {self.desc(bt)})", "s"
        ty = set()
        for x in at:
            for y in bt:
                ty |= self.op_kinds(k, x, y, node)
        for t in at:
            if isinstance(t, Inst):
                ty |= self.touch({t}, dunder, bt)
        for t in bt:
            if isinstance(t, Inst):
                ty |= self.touch({t}, rdunder, at)
        if k is ast.Add and only(at, "list", "tuple") and only(bt, "list", "tuple"):
            return f"{a}.concat({b})", ty
        if k is ast.Mult and at == {"s"} and ints(bt):
            return f"strRep({a}, {b})", ty
        if k is ast.Mult and only(at, "list", "tuple") and ints(bt):
            return f"reps({a}, {b})", ty
        if k is ast.Mult and only(bt, "list", "tuple") and ints(at):
            before, a = self.first(a, node) if not isinstance(node, ast.AugAssign) else ("", a)
            return f"({before}reps({b}, {a}))" if before else f"reps({b}, {a})", ty
        if at and all(isinstance(t, Inst) and t.cls.method(dunder) for t in at):
            if any(isinstance(n, ast.Name) and n.id == "NotImplemented" for t in at for n in trees.walk(t.cls.method(dunder).node)):
                raise NoJs("NotImplemented")
            return f"{a}.{dunder}_({b})", ty
        if k is ast.Mod and "s" in at:
            a = f"notStr({a})"
        if not (at | bt) & {"f", "e"} and k is not ast.Div:
            return f"{fast}I({a}, {b})", ty  # numbers here are ints, however large
        return f"{slow}({a}, {b})", ty

    def op_kinds(self, k, x, y, node) -> set:
        if x in NUMS and y in NUMS:
            if k is ast.Div:
                return {"f"}
            p = {x, y}
            return {"f"} if "f" in p else {"e"} if "e" in p else {"i"}
        if k is ast.Add and x == y == "s" or k is ast.Mult and {x, y} <= {"s", "i", "b"} and "s" in (x, y):
            return {"s"}
        if k is ast.Add and isinstance(x, Site) and isinstance(y, Site) and x.kind == y.kind and x.kind in ("list", "tuple"):
            st = self.site(node, x.kind, "+" + x.kind)
            self.add(st.elem, self.elems({x}) | self.elems({y}))
            if x.loose or y.loose:
                st.loose = True
            return {st}
        if k is ast.Mult:
            s = x if isinstance(x, Site) and y in INTS else y if isinstance(y, Site) and x in INTS else None
            if s is not None and s.kind in ("list", "tuple"):
                st = self.site(node, s.kind, "*" + s.kind)
                self.add(st.elem, self.elems({s}))
                return {st}
        return set()

    def set_op(self, fn, a, at, b, bt, node):
        st = self.site(node, "set", fn)
        for t in at | (bt if fn in ("setOr", "setXor") else EMPTY):
            self.add(st.elem, t.elem)
            if t.frozen and not st.frozen:
                st.frozen = self.changed = True
        if len({self.setcls(t) for t in at | bt | {st} if t.elem}) > 1:
            raise NoJs("sets of two kinds")
        return f"{fn}({a}, {b})", {st}

    def dict_or(self, a, at, b, bt, node):
        if any(getattr(t, "factory", False) for t in at | bt):
            raise NoJs("| of these dicts")
        st = self.site(node, "dict", "or")
        for t in at | bt:
            self.add(st.key, t.key)
            self.add_vals(st, t)
        self.key_ok(st.key)
        return f"new {self.mapcls(st)}([...{a}, ...{b}])", {st}

    def e_Compare(self, e):
        out = []
        a, at = self.expr(e.left)
        for i, (op, r) in enumerate(zip(e.ops, e.comparators)):
            b, bt = self.expr(r)
            before = ""
            if isinstance(op, (ast.In, ast.NotIn)):
                before, a = self.first(a, e.comparators[i - 1] if i else e.left, r)
            if before:
                out.append(f"({before}{self.compare(op, a, at, b, bt, r)})")
                if i < len(e.ops) - 1 and self.loud(r):
                    raise NoJs("in, and more")
            elif i < len(e.ops) - 1 and not simple(b) and not b.startswith('"'):
                t = self.tmp()
                out.append(self.compare(op, a, at, f"({t} = {b})", bt, r))
                b = t
            else:
                out.append(self.compare(op, a, at, b, bt, r))
            a, at = b, bt
        return "(" + " && ".join(out) + ")", "b"

    def compare(self, op, a, at, b, bt, node) -> str:
        k = type(op)
        if k in (ast.Is, ast.IsNot):
            if at & {"f"} and bt & {"f"}:
                raise NoJs("is")
            return f"({a} {'===' if k is ast.Is else '!=='} {b})"
        if k in (ast.Eq, ast.NotEq):
            return ("" if k is ast.Eq else "!") + f"({self.equal(a, at, b, bt)})"
        if k in (ast.In, ast.NotIn):
            return ("" if k is ast.In else "!") + self.contains(a, at, b, bt, node)
        if at - {"n"} and bt - {"n"} and "n" in at | bt and at | bt <= NUMS | {"n"}:
            a, b = (f"U({c} ?? undefined)" if "n" in t else c for c, t in ((a, at), (b, bt)))
            at, bt = at - {"n"}, bt - {"n"}
        if num(at) and num(bt) or at == bt == {"s"}:
            return f"({a} { {ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>='}[k]} {b})"
        self.touch_order(at | bt)
        for t in at:
            if isinstance(t, Inst):
                for m in ("__lt__", "__le__", "__gt__", "__ge__", "__eq__"):
                    self.touch({t}, m, bt)
        return f"{ {ast.Lt: 'dlt', ast.LtE: 'dle', ast.Gt: 'dgt', ast.GtE: 'dge'}[k]}({a}, {b})"

    def equal(self, a, at, b, bt) -> str:
        def plain(t):
            return bool(t) and all(x in PRIMS or isinstance(x, (Cls, Func)) or isinstance(x, Inst) and not x.cls.method("__eq__") and "__eq__" not in x.cls.made_methods for x in t)
        confused = "b" in at and bt & {"i", "f"} or "b" in bt and at & {"i", "f"}
        if not confused and (plain(at) and plain(bt) or plain(at) and not self.has_method(bt, "__eq__") and at <= PRIMS or
                             plain(bt) and not self.has_method(at, "__eq__") and bt <= PRIMS):
            if at | bt <= {"i", "f"} and len(at | bt) == 2:     # a BigInt and a float
                return f"{a} == {b}"
            return f"{a} === {b}"
        for x, y in ((at, bt), (bt, at)):
            if sites(x, "list", "view") and sites(y, "tuple"):
                raise NoJs("a list and a tuple")
        self.touch(at, "__eq__", bt)
        self.touch(bt, "__eq__", at)
        self.touch_order(at | bt)
        return f"deq({a}, {b})"

    def contains(self, a, at, b, bt, node) -> str:
        if isinstance(node, ast.Call) and self.is_builtin(node, "range") and at <= {"i"}:
            r = [self.int_of(x) for x in node.args]
            lo, hi, st = ("0", r[0], "1") if len(r) == 1 else (r[0], r[1], r[2] if len(r) > 2 else "1")
            return f"inRange({a}, {lo}, {hi}, {st})"
        if only(bt, "dict", "set"):
            return f"{b}.has({a})"
        if bt == at == {"s"}:
            return f"{b}.includes({a})"
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and node.elts and all(isinstance(x, ast.Constant) for x in node.elts) and simple(a) and at <= PRIMS - {"b"}:
            return "(" + " || ".join(f"{a} === {self.expr(x)[0]}" for x in node.elts) + ")"
        if only(bt, "list", "tuple", "view") and at and at <= PRIMS and "b" not in at and not any("b" in self.elems({t}) or self.has_method(self.elems({t}), "__eq__") for t in bt):
            return f"{b}.includes({a})"
        self.touch(bt, "__contains__", at)
        self.touch_order(at | self.elems(bt))
        self.elems(bt)
        return f"hasIn({b}, {a})"

    def slice_of(self, s) -> tuple:
        out = []
        for x, d in ((s.lower, "null"), (s.upper, "null"), (s.step, "1")):
            if x is None:
                out.append(d)
                continue
            code, ty = self.expr(x)
            if ty - {"i", "b", "n"}:
                raise NoJs("a slice")
            out.append(code)
        return tuple(out)

    def e_Subscript(self, e):
        o, oty = self.expr(e.value)
        if oty == {"t"} or oty and all(isinstance(t, Ext) for t in oty):
            return "null", frozenset("t")
        if isinstance(e.slice, ast.Slice):
            a, b, c = self.slice_of(e.slice)
            out: set = set()
            for t in oty:
                if t == "s":
                    out.add("s")
                elif isinstance(t, Site) and t.kind in ("list", "tuple", "view"):
                    st = self.site(e, "tuple" if t.kind == "tuple" else "list")
                    self.add(st.elem, self.elems({t}))
                    if t.loose:
                        raise NoJs("the order of a set")
                    out.add(st)
            if c == "1" and (oty == {"s"} or only(oty, "list", "tuple", "view")):
                if a == "null" and b == "null":
                    return f"{o}.slice()", out
                return f"{o}.slice({'0' if a == 'null' else a}{'' if b == 'null' else ', ' + b})", out
            return f"slice({o}, {a}, {b}, {c})", out
        if len(oty) == 1 and isinstance(t := next(iter(oty)), Cls):
            if not t.enum:
                raise NoJs("a class")
            return f"enumAt({o}, {self.expr(e.slice)[0]})", {t.inst}
        k, kty = self.expr(e.slice)
        if isinstance(e.slice, ast.Constant) and type(e.slice.value) is int or re.fullmatch(r"-?\d+", k):
            i = int(k)
            if oty and all(isinstance(t, Site) and t.kind == "tuple" and t.items is not None and -len(t.items) <= i < len(t.items) for t in oty):
                n = {len(t.items) for t in oty}
                if i >= 0 or len(n) == 1:
                    return f"{o}[{i if i >= 0 else n.pop() + i}]", self.item(oty, i)
            if oty and all(isinstance(t, Inst) and t.cls.tup and -len(t.cls.fields) <= i < len(t.cls.fields) for t in oty):
                names = {t.cls.fields[i][0] for t in oty}
                if len(names) == 1:
                    return f"{o}.{names.pop()}_", self.item(oty, i)
            if any(isinstance(t, Site) and t.kind == "tuple" for t in oty):
                code, ty = self.index(o, oty, k, kty)
                return code, self.item(oty, i) if not any(isinstance(t, Site) and t.kind == "dict" for t in oty) else ty
        return self.index(o, oty, k, kty)

    def index(self, o, oty, k, kty) -> tuple:
        out: set = set()
        if "n" in oty:
            oty = oty - {"n"}            # null has no items in JavaScript either
        for t in oty:
            if t == "s":
                out.add("s")
            elif isinstance(t, Site):
                if t.kind == "rm":
                    if not only(oty, "rm"):
                        raise NoJs("an index")
                    return self.group(o, [x.rx for x in oty], k)
                if t.kind in ("iter", "set", "rx", "rm"):
                    raise NoJs("an index")
                if t.loose and t.kind != "dict":
                    raise NoJs("the order of a set")
                out |= self.val_of(t, k) if t.kind == "dict" else self.elems({t})
            elif isinstance(t, Inst):
                out |= self.elems({t}) if t.cls.tup else self.touch({t}, "__getitem__", kty)
        if only(oty, "list", "tuple", "view") or oty == {"s"}:
            if not simple(o):
                x = self.tmp()
                o1, o = f"({x} = {o})", x
            else:
                o1 = o
            if re.fullmatch(r"-\d+", k):
                return f"({o1}[{o}.length - {k[1:]}] ?? pat({o}, {k}))", out
            if not simple(k):
                x = self.tmp()
                k1, k = f"{x} = {k}", x
            else:
                k1 = k
            if "n" in out:
                x = self.tmp()
                return f"(({x} = {o1}[{k1}]) !== undefined ? {x} : pat({o}, {k}))", out
            return f"({o1}[{k1}] ?? pat({o}, {k}))", out
        if only(oty, "dict"):
            if any(t.kind == "dict" and getattr(t, "factory", False) for t in oty):
                for t in oty:
                    self.add(t.key, kty)
            if simple(o) and (simple(k) or re.fullmatch(r'"[^"\\]*"', k)):
                return f"({o}.get({k}) ?? dkey({o}, {k}))", out
            return f"dkey({o}, {k})", out
        if oty and all(isinstance(t, Inst) and not t.cls.tup for t in oty):
            return f"{o}.__getitem___({k})", out
        return f"pat({o}, {k})", out

    def e_Attribute(self, e):
        o, oty = self.expr(e.value)
        return self.attribute(o, oty, e.attr)

    def attribute(self, o, oty, name) -> tuple:
        out: set = set()
        cls = False
        bound = mixed = False
        for t in oty:
            if isinstance(t, Mod):
                code, ty = self.member(t.name, name)
                return code, ty
            if isinstance(t, Inst):
                f = t.cls.method(name)
                if f is None:
                    if name == "args" and t.cls.exc:
                        if t.cls.node is None:
                            raise NoJs("args")
                        out |= {self.site(c.node, "tuple", "args") for c in t.cls.mro() if c.node is not None}
                    out |= self.attr_types(t, name)
                elif f.kind == "property":
                    out |= f.ret
                else:
                    bound = True
                    out.add(self.memo.setdefault(("bound", id(f)), Bound(f)))
            elif isinstance(t, Cls):
                cls = True
                if name == "__name__":
                    if len(oty) > 1:
                        raise NoJs("the name of a class")
                    return json.dumps(t.name), frozenset("s")
                f = t.method(name)
                if f is not None:
                    if f.kind == "static":
                        out.add(f)
                    else:
                        raise NoJs("a method of a class")
                else:
                    for c in t.mro():
                        out |= c.attrs.get(name, set())
            elif t in PRIMS and any(isinstance(x, (Inst, Mod)) for x in oty) or isinstance(t, Site) and any(isinstance(x, Inst) for x in oty):
                mixed = True
            elif t == "t" or isinstance(t, Ext):
                return "null", frozenset({self.ext(f"{t.name}.{name}")}) if isinstance(t, Ext) else frozenset("t")
            elif t == "n":
                pass
            elif isinstance(t, Site) and t.kind == "rm" and name in ("lastgroup", "lastindex", "string", "pos"):
                return f"{o}.{name}", {"lastgroup": frozenset("sn"), "lastindex": frozenset("in")}.get(name, frozenset("s" if name == "string" else "i"))
            elif isinstance(t, Site) and t.kind == "rx" and name == "pattern":
                return json.dumps(t.rx.text), frozenset("s")
            else:
                raise NoJs(f"the attribute {name}")
        if mixed:                        # an object, as far as the program can be followed: check it
            if cls:
                raise NoJs("an attribute")
            o = f"isInst({o})"
        if cls:
            if any(not isinstance(t, Cls) for t in oty):
                raise NoJs("an attribute")
            if any(t.enum for t in oty):
                return f"{o}.{name}_", out
            return f"{o}.prototype.{name}_", out
        if bound:
            if not simple(o):
                x = self.tmp()
                return f"({x} = {o}).{name}_.bind({x})", out
            return f"{o}.{name}_.bind({o})", out
        return f"{o}.{name}_", out

    def e_Starred(self, e):
        raise NoJs("*")

    def e_Yield(self, e):
        f = self.scope.func
        if f is None or f.gen is None:
            raise NoJs("yield")
        code, ty = self.expr(e.value) if e.value is not None else ("null", frozenset("n"))
        self.add(f.gen.elem, ty)
        return f"(yield {code})", "n"

    def e_YieldFrom(self, e):
        f = self.scope.func
        if f is None or f.gen is None:
            raise NoJs("yield")
        code, ty = self.expr(e.value)
        self.ordered(ty)
        self.add(f.gen.elem, self.elems(ty))
        return f"(yield* it({code}))", "n"

    # ---- comprehensions
    def comp(self, gens, inner, before="", after="", gen=False, loose=False, given="") -> str:
        """`(() => { before; for ... { inner } after })()`"""
        sc = Scope("comp", self.scope)
        sc.func = None
        names: set = set()
        for g in gens:
            if g.is_async:
                raise NoJs("async")
            for n in trees.walk(g.target):
                if isinstance(n, ast.Name):
                    names.add(n.id)
        for n in names:
            sc.vars[n] = self.memo.setdefault((id(gens[0]), "var", n), set())
            sc.definite.add(n)
        saved, saved_lines = self.scope, self.lines
        self.scope, self.lines = sc, []
        closes = []
        for g in gens:
            at = len(self.lines)
            closes.append(self.for_open(g.target, g.iter, loose))
            del at
            for c in g.ifs:
                self.emit(f"if (!({self.cond(c)})) continue;")
        inner()
        for c in reversed(closes):
            self.emit(c)
        body = "\n".join(self.lines)
        self.scope, self.lines = saved, saved_lines
        decls = [n + "_" for n in sorted(names)] + sc.decls
        return f"({'function*' if gen else ''}({'$it' if given else ''}){'' if gen else ' =>'} {{ let {', '.join(decls)}; {before}\n{body}\n{after} }})" + (
            "()" if not gen else f".call(this, {given})" if given else ".call(this)")

    def e_ListComp(self, e, kind="list", loose=False):
        st = self.site(e, kind)

        def inner():
            code, ty = self.expr(e.elt)
            self.add(st.elem, ty)
            self.emit(f"$r.push({code});")
        return self.comp(e.generators, inner, "const $r = [];", "return $r;", loose=loose), {st}

    def e_SetComp(self, e):
        st = self.site(e, "set")

        def inner():
            code, ty = self.expr(e.elt)
            self.add(st.elem, ty)
            self.emit(f"$r.add({code});")
        body = self.comp(e.generators, inner, "const $r = new $SET();", "return $r;", loose=True)
        return body.replace("new $SET()", f"new {self.setcls(st)}()", 1), {st}

    def e_DictComp(self, e):
        st = self.site(e, "dict")

        def inner():
            k, kt = self.expr(e.key)
            v, vt = self.expr(e.value)
            self.add(st.key, kt)
            self.add(st.val, vt)
            self.key_ok(st.key)
            self.emit(f"$r.set({k}, {v});")
        body = self.comp(e.generators, inner, "const $r = new $MAP();", "return $r;")
        return body.replace("new $MAP()", f"new {self.mapcls(st)}()", 1), {st}

    def e_GeneratorExp(self, e):
        st = self.site(e, "iter")
        if any(isinstance(n, ast.Name) and n.id == "super" for n in trees.walk(e)):
            raise NoJs("super")

        def inner():
            code, ty = self.expr(e.elt)
            self.add(st.elem, ty)
            self.emit(f"yield {code};")
        gens, given = e.generators, ""
        if id(e) in self.held:          # Python looks for the first thing to loop over at once
            it = self.memo.setdefault((id(e), "given"), Given("$it", ast.Load()))
            g = gens[0]
            given, it.kinds = self.expr(g.iter)
            gens = [self.memo.setdefault((id(e), "gen"), ast.comprehension(g.target, it, g.ifs, g.is_async)), *gens[1:]]
        return self.comp(gens, inner, gen=True, given=given), {st}

    def e_Given(self, e):
        return e.id, e.kinds

    # ---- the program
    def walk(self) -> str:
        self.lines, self.loops, self.caught, self.klass = [], [], [], []
        self.descs, self.desc_lines, self.consts, self.small = {}, [], [], set()
        self.n = 0
        self.discard = None
        self.reads_files = False
        sc = self.top
        names, outer, count = bound_names(self.tree.body)
        sc.definite, sc.decls = set(), []
        for n in names:
            sc.vars.setdefault(n, set())
        sc.once = {s.name for s in self.tree.body if isinstance(s, (ast.FunctionDef, ast.ClassDef)) and count[s.name] == 1}
        self.scope = sc
        self.block(self.tree.body)
        decls = [n + "_" for n in sorted(names) if n not in sc.once] + sc.decls
        head = [f"let {', '.join(decls)};"] if decls else []
        return "\n".join(["function $main() {", *head, *self.consts, *self.lines, "}"])

    def generate(self) -> str:
        for _ in range(60):
            self.changed = False
            body = self.walk()
            if not self.changed:
                break
        else:
            raise NoJs("too many kinds")
        descs = [f"const {n} = {{}};" for n in self.descs.values()] + self.desc_lines
        return "\n".join([*descs, body, "pyRun($main);"]) + "\n"


def own_nodes(fn):
    """The nodes of a function, not of the functions in it."""
    todo = list(fn.body)
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo += list(ast.iter_child_nodes(n))


Cls.made_methods = frozenset()


def constant(e) -> bool:
    if isinstance(e, ast.UnaryOp):
        return constant(e.operand)
    return isinstance(e, ast.Constant) or isinstance(e, ast.Tuple) and all(map(constant, e.elts))


def own_targets(tree) -> None:
    """[f(k) for k in g(k)]: the k of g(k) is not the k of the loop, so that one gets a name of its own."""
    for c in trees.walk(tree):
        if not isinstance(c, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        first = c.generators[0].iter
        both = {n.id for g in c.generators for n in trees.walk(g.target) if isinstance(n, ast.Name)} & {
            n.id for n in trees.walk(first) if isinstance(n, ast.Name)}
        if not both:
            continue
        outer = set(map(id, trees.walk(first)))
        for n in trees.walk(c):
            if id(n) in outer:
                continue
            if isinstance(n, ast.Name) and n.id in both:
                n.id += "$"
            elif isinstance(n, (ast.arg, ast.keyword)) and n.arg in both:
                raise NoJs("a name of two scopes")


# What reads an iterable to its end at once; what reads it when it is read itself.
READS = frozenset("""list tuple set frozenset sorted sum min max any all len dict join extend update union intersection difference symmetric_difference
difference_update intersection_update fromkeys Counter deque OrderedDict fsum prod nlargest nsmallest reduce product combinations permutations mean median array
issubset issuperset isdisjoint str repr print bool next writelines""".split())
LAZY = frozenset("enumerate zip map filter reversed chain from_iterable islice accumulate groupby pairwise takewhile dropwhile starmap zip_longest iter cycle".split())


def held(tree) -> set:
    """The nodes (by id) of the calls and generators that are not read where they stand: for them it matters that a view of a dict sees
    what happens to the dict, that an iterator can be read once only, and that a generator looks up its first iterable when it is made."""
    out = set()

    def kept(up) -> bool:
        n = up[-1]
        for p in reversed(up[:-1]):
            if isinstance(p, ast.Call):
                name = p.func.id if isinstance(p.func, ast.Name) else p.func.attr if isinstance(p.func, ast.Attribute) else ""
                if n is p.func or name in READS:
                    return False
                if name not in LAZY:
                    return True
            elif isinstance(p, ast.comprehension):
                if n is not p.iter:
                    return False
                up = up[:up.index(p)]
                if not (isinstance(up[-1], ast.GeneratorExp) and up[-1].generators[0] is p):
                    return False
                return kept(up)
            elif isinstance(p, ast.Assign):
                return not all(isinstance(t, (ast.Tuple, ast.List)) or isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Slice) for t in p.targets)
            elif isinstance(p, (ast.For, ast.Starred, ast.Compare, ast.BinOp, ast.UnaryOp, ast.Attribute, ast.Expr, ast.If, ast.While, ast.Assert,
                                ast.JoinedStr, ast.FormattedValue, ast.AugAssign)):
                return False
            elif not isinstance(p, (ast.BoolOp, ast.IfExp, ast.keyword)):
                return True
            n = p
        return True

    def visit(n, up):
        up = [*up, n]
        if isinstance(n, ast.Call) and (isinstance(n.func, ast.Attribute) and n.func.attr in ("keys", "values", "items", "finditer") or
                                        isinstance(n.func, ast.Name) and n.func.id == "reversed") and kept(up):
            out.add(id(n))
        elif isinstance(n, ast.GeneratorExp) and kept(up):
            out.add(id(n))
        for c in ast.iter_child_nodes(n):
            visit(c, up)

    visit(tree, [])
    return out


def generate(tree) -> tuple:
    """(JavaScript, does it read files?)"""
    pymatch.rewrite(tree, NoJs)
    own_targets(tree)
    g = Gen(tree)
    try:
        try:
            return g.generate(), g.reads_files
        except Exact:
            if sys.version_info[:2] != (3, 15):          # the one whose sets are known
                raise NoJs("the order of a set") from None
            g = Gen(tree)
            g.exact = True
            return g.generate(), g.reads_files
    except RecursionError:
        raise NoJs("too deep") from None
