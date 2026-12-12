"""Calls, for pyjs.py: Python's functions, the methods of its types, and the modules that programs use in loops."""
from __future__ import annotations

import ast
import builtins
import collections
import json
import re
import string
import sys

from . import trees

MODULES = {"math", "random", "sys", "time", "collections", "heapq", "itertools", "functools", "copy", "bisect", "operator", "string", "dataclasses",
           "typing", "abc", "enum", "re", "__future__"}
EXCEPTIONS = set("""BaseException Exception ArithmeticError LookupError ValueError TypeError RuntimeError OSError AssertionError AttributeError NameError
StopIteration EOFError MemoryError SystemExit KeyboardInterrupt ZeroDivisionError OverflowError IndexError KeyError NotImplementedError RecursionError SyntaxError
FileNotFoundError PermissionError TimeoutError ConnectionError UnicodeDecodeError""".split())
TYPES = set("""int str float bool list tuple dict set frozenset len abs sum min max sorted ord chr repr round object any all bytes range enumerate zip map
filter reversed print type divmod pow hex bin oct""".split())
NONE = frozenset("n")
NUMS = frozenset("ifeb")
PRIMS = frozenset("ifebsn")


def exception(n):
    return n if n in EXCEPTIONS else "OSError" if n == "IOError" else None


def known(name) -> bool:
    """A module whose import does nothing that is seen; using one of those that are not in MODULES is what NoJs is for."""
    top = name.split(".")[0]
    return name in MODULES or top in sys.stdlib_module_names and top not in ("antigravity", "this", "idlelib", "turtle", "tkinter", "test")


def constant_texts(tree) -> dict:
    """The names at the top of the program that only ever hold one text, and that text."""
    count: dict = {}
    for n in trees.walk(tree):
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            count[n.id] = count.get(n.id, 0) + 1
        for k in (n.names if isinstance(n, ast.Global) else [n.name] if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else [n.arg] if isinstance(n, ast.arg) else ()):
            count[k] = 9
    return {s.targets[0].id: s.value.value for s in tree.body if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
            and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str) and count[s.targets[0].id] == 1}


class Library:
    # ---- how calls are read
    def nojs(self, why):
        from .pyjs import NoJs
        raise NoJs(why)

    def is_ext(self, f, name) -> bool:
        if not isinstance(f, (ast.Name, ast.Attribute)):
            return False
        if isinstance(f, ast.Name) and self.find(f.id) is None:
            return False
        from .pyjs import Ext, Mod
        if isinstance(f, ast.Attribute) and not (isinstance(f.value, ast.Name) and (s := self.find(f.value.id)) is not None and
                                                 any(isinstance(t, Mod) for t in s.vars[f.value.id])):
            return False
        return any(isinstance(t, Ext) and t.name == name for t in self.expr(f)[1])

    def arg(self, node):
        from .pyjs import Arg, Ext
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ("str", "list", "dict", "set") and self.find(node.value.id) is None:
            a = Arg("null", frozenset(), node)
            a.make = lambda args: self.method(args[0].code, args[0].ty or (frozenset("s") if node.value.id == "str" else frozenset()), node.attr, args[1:], {}, node)
            return a
        if isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name) and node.value.id == "self"):
            o, oty = self.expr(node.value)
            if oty and all(t in ("s", "rng") or type(t).__name__ == "Site" for t in oty):
                a = Arg("null", frozenset(), node)
                a.make = lambda args: self.method(o, oty, node.attr, args, {}, node)
                return a
        if isinstance(node, ast.Call) and self.is_ext(node.func, "operator.itemgetter") and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            k = node.args[0]
            a = Arg("null", frozenset(), node)
            a.make = lambda args: self.at_const(args[0].code, args[0].ty, k.value)
            return a
        if isinstance(node, ast.Call) and self.is_ext(node.func, "operator.attrgetter") and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            k = node.args[0].value
            a = Arg("null", frozenset(), node)
            a.make = lambda args: self.attribute(args[0].code, args[0].ty, k)
            return a
        code, ty = self.expr(node)
        a = Arg(code, ty, node)
        for t in ty:
            if isinstance(t, Ext):
                name = t.name
                a.make = (lambda args: self.builtin(name, args, {}, node)) if "." not in name else (lambda args: self.extcall(name, args, {}, node))
        return a

    def at_const(self, o, oty, k):
        if type(k) is int:
            code, ty = self.index(o, oty, str(k), frozenset("i"))
            return code, self.item(oty, k) or ty
        return self.index(o, oty, json.dumps(k), frozenset("s"))

    def fnval(self, a, *tys):
        """(a function of JavaScript, what it gives) for an argument that is a function, called with these kinds."""
        from .pyjs import Arg, Cls
        if getattr(a, "make", None):
            ps = [f"${c}" for c in "abcd"[:len(tys)]]
            code, ty = a.make([Arg(p, t) for p, t in zip(ps, tys)])
            return f"(({', '.join(ps)}) => {code})", frozenset(ty)
        _, ty = self.user("f", a.ty, [Arg("x", t) for t in tys], {}, None, check=True)
        if a.ty and all(isinstance(t, Cls) for t in a.ty):
            return f"{a.code}.$new", ty
        return a.code, ty

    def call_of(self, node, tys):
        """A call of the function that this expression gives, with no arguments."""
        a = self.arg(node)
        if getattr(a, "make", None):
            return a.make([])
        return self.user(a.code, a.ty, [], {}, None)

    def e_Call(self, e):
        f = e.func
        from .pyjs import Arg, Cls, Ext, Inst, Mod, Site
        if isinstance(f, ast.Name) and f.id == "super":
            self.nojs("super")
        if any(k.arg is None for k in e.keywords):
            self.nojs("**")
        if isinstance(f, ast.Name) and self.find(f.id) is None:
            if f.id in EXCEPTIONS or f.id == "IOError":
                args = [self.expr(x)[0] for x in e.args]
                c = self.exc_class(exception(f.id))
                return f"mkexc({', '.join([f'E.{c.name}', *args])})", {c.inst}
            return self.builtin(f.id, None, None, e)
        if isinstance(f, ast.Attribute):
            v = f.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super" and not v.args:
                return self.super_call(f.attr, e)
            if isinstance(v, ast.Name) and self.find(v.id) is None and v.id in TYPES:
                return self.type_call(v.id, f.attr, e)
            o, oty = self.expr(v)
            if any(isinstance(t, Mod) for t in oty):
                name = f"{next(t.name for t in oty if isinstance(t, Mod))}.{f.attr}"
                if name.startswith("sys.std"):
                    self.nojs(name)
                return self.extcall(name, *self.args(e), e)
            if any(isinstance(t, Ext) for t in oty):
                name = f"{next(t.name for t in oty if isinstance(t, Ext))}.{f.attr}"
                if name == "sys.stdout.write":
                    a = self.arg(e.args[0])
                    return f"pout({a.code})", NONE
                if name == "sys.stdout.flush":
                    return "null", NONE
                return self.extcall(name, *self.args(e), e)
            live = frozenset(t for t in oty if t != "n")
            if any(isinstance(t, Cls) for t in live):
                if not all(isinstance(t, Cls) for t in live):
                    self.nojs("a method")
                return self.class_call(o, live, f.attr, e)
            if live and all(isinstance(t, Inst) for t in live):
                return self.inst_call(o, live, f.attr, *self.args(e), e)
            if any(isinstance(t, Inst) for t in live):
                objects = frozenset(t for t in live if isinstance(t, Inst) and t.cls.method(f.attr))
                kind = {"s": str, "list": list, "tuple": tuple, "dict": dict, "set": set, "i": int, "f": float, "b": bool}
                if not objects or any(not isinstance(t, Inst) and hasattr(kind.get(getattr(t, "kind", t), object), f.attr) for t in live):
                    self.nojs("a method")
                return self.inst_call(f"isInst({o})", objects, f.attr, *self.args(e), e)
            if not live:
                args, kws = self.args(e)
                return f"{o}.{f.attr}_({', '.join(a.code for a in [*args, *kws.values()])})", frozenset()
            del Site
            return self.method(o, live, f.attr, *self.args(e), e)
        code, ty = self.expr(f)
        for t in ty:
            if isinstance(t, Ext):
                if len(ty) > 1:
                    self.nojs("a function")
                return self.extcall(t.name, *self.args(e), e) if "." in t.name else self.builtin(t.name, None, None, e)
        args, kws = self.args(e)
        del Arg
        return self.user(code, ty, args, kws, e)

    def args(self, e):
        out = []
        for x in e.args:
            if isinstance(x, ast.Starred):
                a = self.arg(x.value)
                self.ordered(a.ty)
                a.star = True
            else:
                a = self.arg(x)
            out.append(a)
        return out, {k.arg: self.arg(k.value) for k in e.keywords}

    # ---- functions and classes of the program
    def user(self, code, ty, args, kws, node, check=False):
        from .pyjs import Bound, Cls, Func
        rets, laid = set(), set()
        new = False
        for t in ty:
            if t == "n":
                continue
            if isinstance(t, Func):
                laid.add(tuple(self.layout(t, 0, args, kws)))
                rets |= t.ret if t.gen is None else {t.gen}
            elif isinstance(t, Bound):
                laid.add(tuple(self.layout(t.func, 1, args, kws)))
                rets |= t.func.ret if t.func.gen is None else {t.func.gen}
            elif isinstance(t, Cls):
                new = True
                laid.add(tuple(self.make(t, args, kws)))
                rets.add(t.inst)
            else:
                self.nojs("a call")
        if check:
            return "", frozenset(rets)
        if not laid:
            return f"{code}({', '.join(a.code for a in [*args, *kws.values()])})", frozenset()
        if len(laid) > 1:
            self.nojs("a call")
        codes = ", ".join(laid.pop())
        if new:
            if any(not isinstance(t, Cls) for t in ty):
                self.nojs("a call")
            c = next(iter(ty))
            if len(ty) == 1 and c.enum:
                return f"enumOf({code}, {codes})", {c.inst}
            if len(ty) == 1 and code == c.name + "_":
                return f"$new_{c.name}({codes})", rets
            if any(c.exc and c.node is None for c in ty):
                return f"mkexc({code}{', ' if codes else ''}{codes})", rets
            return f"{code}.$new({codes})", rets
        return f"{code}({codes})", rets

    def make(self, c, args, kws) -> list:
        """An object of class c: what its maker is called with."""
        if not c.made:
            c.made = True
            self.changed = True
        for k in c.mro():
            for f in k.methods.values():
                if f.kind in ("method", "property"):
                    self.add(f.types[f.names[0]], {c.inst})
        if c.enum:
            return [a.code for a in args]
        if c.exc and c.node is not None:
            for a in [*args, *kws.values()]:
                self.add(self.site(c.node, "tuple", "args").elem, a.ty)
        f = c.method("__init__")
        if f is not None:
            return self.layout(f, 1, args, kws)
        if c.fields is not None:
            names = [n for n, *_ in c.fields]
            if any(getattr(a, "star", False) for a in args):
                for a in args:
                    if getattr(a, "star", False):
                        for n in names:
                            self.add(c.held.setdefault(n, set()), self.elems(a.ty))
                if kws:
                    self.nojs("a call")
                return [f"...it({a.code})" if getattr(a, "star", False) else a.code for a in args]
            if len(args) > len(names):
                self.nojs("arguments")
            got = dict(zip(names, args)) | kws
            if set(kws) - set(names):
                self.nojs("arguments")
            if c.method("__post_init__"):
                self.layout(c.method("__post_init__"), 1, [], {})
            for n, a in got.items():
                self.add(c.held.setdefault(n, set()), a.ty)
            for n, d, fac in c.fields:
                if n not in got and d is None and fac is None:
                    self.nojs("arguments")
            return self.trim(self.as_written([got[n].code if n in got else "undefined" for n in names], names, kws))
        if c.exc:
            return [a.code for a in args]
        if args or kws:
            self.nojs("arguments")
        return []

    def trim(self, codes) -> list:
        while codes and codes[-1] == "undefined":
            codes.pop()
        return codes

    def layout(self, f, skip, args, kws) -> list:
        names = f.names[skip:]
        if any(getattr(a, "star", False) for a in args):
            if kws:
                self.nojs("a call")
            out, after = [], False
            for i, a in enumerate(args):
                if getattr(a, "star", False):
                    after = True
                    for j, n in enumerate(names[i:]):
                        self.add(f.types[n], self.item(a.ty, j) if len([1 for x in a.ty if getattr(x, "items", None) is not None]) == len(a.ty) and i == len(args) - 1 else self.elems(a.ty))
                    if f.rest:
                        self.add(next(iter(f.types[f.rest])).elem if f.types[f.rest] else set(), self.elems(a.ty))
                    out.append(f"...it({a.code})")
                else:
                    if after:
                        self.nojs("a call")
                    if i < len(names):
                        self.add(f.types[names[i]], a.ty)
                    elif f.rest and f.types[f.rest]:
                        self.add(next(iter(f.types[f.rest])).elem, a.ty)
                    out.append(a.code)
            if not f.rest and (len(names) > 8 or f.ndef):
                self.nojs("a call")
            return out
        if len(args) > len(names) and not f.rest:
            self.nojs("arguments")
        got = dict(zip(names, args))
        for k, a in kws.items():
            if k in got or k not in names + f.kwonly:
                self.nojs("arguments")
            got[k] = a
        for n, a in got.items():
            self.add(f.types[n], a.ty)
        need = names[:len(names) - f.ndef] if f.ndef else names
        need = need + [n for n, d in zip(f.kwonly, f.kwdef) if not d]
        if any(n not in got for n in need):
            self.nojs("arguments")
        out = [got[n].code if n in got else "undefined" for n in names + f.kwonly]
        rest = args[len(names):]
        for a in rest:
            if f.types[f.rest]:
                self.add(next(iter(f.types[f.rest])).elem, a.ty)
            out.append(a.code)
        if rest and not all(re.fullmatch(r'-?[\w$."]+', a.code) for a in kws.values()):
            self.nojs("the order of arguments")
        return self.trim(self.as_written(out, names + f.kwonly, kws))

    def as_written(self, out, names, kws) -> list:
        """Keyword arguments, computed in the order they are written in, then passed in the one they are declared in."""
        order = [n for n in names if n in kws]
        if order != list(kws) and not all(re.fullmatch(r'-?[\w$."]+', a.code) for a in kws.values()) and sum(
                not re.fullmatch(r'-?[\d.]+|"[^"]*"|true|false|null', a.code) for a in kws.values()) > 1:
            ts = {k: self.tmp() for k in kws}
            for k in kws:
                out[names.index(k)] = ts[k]
            out[names.index(order[0])] = "(" + ", ".join(f"{ts[k]} = {a.code}" for k, a in kws.items()) + f", {ts[order[0]]})"
        return out

    def inst_call(self, o, oty, name, args, kws, node):
        codes, rets, plain = set(), set(), True
        for t in oty:
            f = t.cls.method(name)
            if f is None or f.kind == "property":
                plain = False
                break
            if f.kind == "static":
                codes.add(tuple(self.layout(f, 0, args, kws)))
            else:
                if f.kind == "class":
                    self.add(f.types[f.names[0]], {t.cls})
                codes.add(tuple(self.layout(f, 1, args, kws)))
            rets |= f.ret if f.gen is None else {f.gen}
        if not plain:
            if any(t.cls.exc and t.cls.node is None for t in oty):
                self.nojs("a method of an exception")
            fcode, fty = self.attribute(o, oty, name)
            return self.user(fcode, fty, args, kws, node)
        if len(codes) > 1:
            self.nojs("a call")
        return f"{o}.{name}_({', '.join(codes.pop())})", rets

    def class_call(self, o, oty, name, e):
        from .pyjs import Arg
        rets, codes, kind = set(), set(), None
        args, kws = self.args(e)
        for c in oty:
            f = c.method(name)
            if f is None:
                if c.exc and name == "__init__":
                    return "null", NONE
                fcode, fty = self.attribute(o, oty, name)
                return self.user(fcode, fty, args, kws, e)
            if kind not in (None, f.kind):
                self.nojs("a call")
            kind = f.kind
            if f.kind == "static":
                codes.add(tuple(self.layout(f, 0, args, kws)))
            elif f.kind == "class":
                self.add(f.types[f.names[0]], {c})
                codes.add(tuple(self.layout(f, 1, args, kws)))
            else:
                codes.add(tuple(self.layout(f, 0, args, kws)))
            rets |= f.ret if f.gen is None else {f.gen}
        if len(codes) > 1:
            self.nojs("a call")
        cs = list(codes.pop())
        del Arg
        if kind == "static":
            return f"{o}.prototype.{name}_({', '.join(cs)})", rets
        if kind == "class":
            return f"{o}.prototype.{name}_.call({', '.join([o, *cs])})", rets
        return f"{o}.prototype.{name}_.call({', '.join(cs)})", rets

    def super_call(self, name, e):
        if not self.klass or self.scope.func is None:
            self.nojs("super")
        c = self.klass[-1]
        args, kws = self.args(e)
        base = c.bases[0] if c.bases else None
        f = base.method(name) if base else None
        if self.scope.func.kind not in ("method", "property"):
            self.nojs("super")
        me = self.scope.func
        if f is None:
            if name == "__init__" and base is not None and base.exc:
                for k in base.mro():
                    if k.node is not None and "__init__" in k.methods:
                        self.nojs("super")
                for a in args:
                    self.add(self.site(c.node, "tuple", "args").elem, a.ty)
                return f"(this.args_ = [{', '.join(a.code for a in args)}], null)", NONE
            if name == "__init__":
                if base is not None and base.fields is not None:
                    codes = self.make(base, args, kws)
                    return f"super.__init___({', '.join(codes)})", NONE
                return "null", NONE
            self.nojs("super")
        if f.kind != "method":
            self.nojs("super")
        self.add(f.types[f.names[0]], frozenset(me.types[me.names[0]]))
        codes = self.layout(f, 1, args, kws)
        return f"super.{name}_({', '.join(codes)})", f.ret if f.gen is None else {f.gen}

    def type_call(self, ty, name, e):
        args, kws = self.args(e)
        if ty == "dict" and name == "fromkeys" and not kws:
            st = self.site(e, "dict")
            self.ordered(args[0].ty)
            self.add(st.key, self.elems(args[0].ty))
            self.add(st.val, args[1].ty if len(args) > 1 else NONE)
            v = args[1].code if len(args) > 1 else "null"
            return f"((ks, v) => new {self.mapcls(st)}(Array.from(it(ks), (k) => [k, v])))({args[0].code}, {v})", {st}
        if ty == "str" and name == "maketrans":
            st = self.site(e, "dict")
            self.add(st.key, {"i"})
            return f"maketrans({', '.join(a.code for a in args)})", {st}
        if ty == "str" and args:
            return self.method(args[0].code, args[0].ty, name, args[1:], kws, e)
        self.nojs(f"{ty}.{name}")

    # ---- the functions of Python
    def seq(self, node, loose=False):
        """(an Array or other thing to loop over, its kinds) of an argument that is read at once"""
        if isinstance(node, ast.GeneratorExp):
            return self.e_ListComp(node, "view", loose)
        a = self.arg(node)
        self.ordered(a.ty, loose)
        return a.code, a.ty

    def array(self, node, loose=False):
        code, ty = self.seq(node, loose)
        from .pyjs import only
        return (code if only(ty, "list", "tuple", "view") else f"arr({code})"), ty

    def builtin(self, name, args, kws, node):
        m = getattr(self, "b_" + name, None)
        if m is None:
            self.nojs(f"{name}()")
        if args is None:
            if any(isinstance(x, ast.Starred) for x in node.args) and name not in ("print", "max", "min", "zip"):
                self.nojs("*")
            return m(node.args, {k.arg: k.value for k in node.keywords}, node)
        return m([Held(a) for a in args], {}, node)

    def e_Held(self, e):
        return e.arg.code, e.arg.ty

    def kw(self, kws, *names) -> None:
        if set(kws) - set(names):
            self.nojs("a keyword")

    def b_print(self, args, kws, node):
        self.kw(kws, "sep", "end", "file", "flush")
        if any(k in kws and self.loud(kws[k]) for k in ("sep", "end")):      # (they come last)
            self.nojs("print")
        sep = self.expr(kws["sep"]) if "sep" in kws else ('" "', frozenset("s"))
        end = self.expr(kws["end"]) if "end" in kws else ('"\\n"', frozenset("s"))
        sep = '" "' if sep[1] == {"n"} else sep[0]
        end = '"\\n"' if end[1] == {"n"} else end[0]
        fn = "pout"
        if "file" in kws:
            if not self.is_ext(kws["file"], "sys.stderr"):
                self.nojs("print(file=)")
            fn = "perr"
        if any(isinstance(a, ast.Starred) for a in args):
            parts = []
            for a in args:
                if isinstance(a, ast.Starred):
                    code, ty = self.seq(a.value)
                    parts.append(f"...Array.from(it({code}), (x) => {self.text('x', self.elems(ty))})")
                else:
                    parts.append(self.text(*self.expr(a)))
            return f"{fn}([{', '.join(parts)}].join({sep}) + {end})", NONE
        got = [self.expr(a) for a in args]
        last = max((i for i, a in enumerate(args) if self.loud(a)), default=-1)
        before = []
        if any(not ty <= PRIMS for _, ty in got[:max(last, 0)]):       # a list is shown as it is after all of them
            for i, (code, ty) in enumerate(got[:last + 1]):
                if code[:1] == '"':
                    continue
                t = self.tmp()
                before.append(f"{t} = {code}")
                got[i] = t, ty
        parts = [self.text(*x) for x in got]
        text = f" + {sep} + ".join(parts)
        if before:
            return f"({', '.join(before)}, {fn}(\"\" + {text} + {end}))", NONE
        whole = f"{text} + {end}" if text else end
        if text.startswith('"') or not text or text.startswith("("):
            return f"{fn}({whole})", NONE
        return f"{fn}({whole})" if end.startswith('"') and end != '""' else f'{fn}("" + {whole})', NONE

    def b_len(self, args, kws, node):
        from .pyjs import only
        code, ty = self.expr(args[0])
        if only(ty, "list", "tuple", "view") or ty == {"s"}:
            return f"{code}.length", "i"
        if only(ty, "dict", "set"):
            return f"{code}.size", "i"
        self.touch(ty, "__len__")
        if any(getattr(t, "kind", "") in ("iter", "file") for t in ty):
            self.nojs("len()")
        return f"len({code})", "i"

    def b_range(self, args, kws, node):
        a = [self.int_of(x) for x in args]
        st = self.site(node, "view", "range")
        self.add(st.elem, {"i"})
        lo, hi, s = ("0", a[0], "1") if len(a) == 1 else (a[0], a[1], a[2] if len(a) > 2 else "1")
        return f"rangeList({lo}, {hi}, {s})", {st}

    def new_list(self, node, ty, kind="list", what=""):
        st = self.site(node, kind, what or f"new {kind}")
        self.add(st.elem, ty)
        return st

    def b_list(self, args, kws, node):
        if not args:
            return "[]", {self.site(node, "list")}
        if isinstance(args[0], ast.GeneratorExp):
            return self.e_ListComp(args[0])
        code, ty = self.seq(args[0])
        st = self.new_list(node, self.elems(ty))
        from .pyjs import only
        if only(ty, "view") and isinstance(args[0], ast.Call):
            return code, {st}
        return (f"{code}.slice()" if only(ty, "list", "tuple", "view") else f"{code}.split(\"\")" if ty == {"s"} else f"list({code})"), {st}

    def b_tuple(self, args, kws, node):
        if not args:
            return "[]", {self.new_list(node, frozenset(), "tuple")}
        code, ty = self.seq(args[0])
        st = self.new_list(node, self.elems(ty), "tuple")
        return f"list({code})", {st}

    def b_set(self, args, kws, node, frozen=False):
        st = self.site(node, "set")
        st.frozen = frozen
        if not args:
            return f"new {self.setcls(st)}()", {st}
        code, ty = self.seq(args[0], loose=True)
        self.add(st.elem, self.elems(ty))
        cls = self.setcls(st)  # an OSet takes a dict as it is: CPython has a way of its own with it
        return f"new {cls}({code})" if cls == "OSet" else f"new {cls}(it({code}))", {st}

    def b_frozenset(self, args, kws, node):
        return self.b_set(args, kws, node, True)

    def b_dict(self, args, kws, node):
        st = self.site(node, "dict")
        pairs = []
        if args:
            code, ty = self.seq(args[0])
            self.pairs(st, ty)
            pairs = [code]
        for k, v in kws.items():
            c, t = self.expr(v)
            self.add(st.key, {"s"})
            self.add_val(st, json.dumps(k), t)
            pairs.append(f"new Map([[{json.dumps(k)}, {c}]])")
        self.key_ok(st.key)
        code = f"new {self.mapcls(st)}()"
        for p in pairs:
            code = f"dzips({code}, {p[5:]}" if p.startswith("zips(") else f"dupdate({code}, {p})"
        return code, {st}

    def pairs(self, st, ty) -> None:
        """The dict st gets what these kinds hold: another dict, or pairs."""
        from .pyjs import Site
        for t in ty:
            if isinstance(t, Site) and t.kind == "dict":
                self.add(st.key, t.key)
                self.add_vals(st, t)
                if t.loose and not st.loose:
                    st.loose = self.changed = True
            else:
                each = self.elems({t})
                self.add(st.key, self.item(each, 0))
                self.add(st.val, self.item(each, 1))

    def b_str(self, args, kws, node):
        if not args:
            return '""', "s"
        if len(args) > 1:
            self.nojs("str()")
        return self.text(*self.expr(args[0])), "s"

    def b_repr(self, args, kws, node):
        code, ty = self.expr(args[0])
        self.touch_text(ty)
        return f"repr({code}, {self.desc(ty)})", "s"

    def b_int(self, args, kws, node):
        from .pyjs import floats, ints
        if not args:
            return "0", "i"
        code, ty = self.expr(args[0])
        if len(args) > 1 or "base" in kws:
            return f"intBase({code}, {self.expr(args[1] if len(args) > 1 else kws['base'])[0]})", "i"
        if ty == {"i"}:
            return code, "i"
        self.touch(ty, "__int__")
        if floats(ty):
            if isinstance(args[0], ast.BinOp) and isinstance(args[0].op, ast.Div) and num_int(self, args[0]):
                pass
            return f"toIntp({code})", "i"
        del ints
        return f"intOf({code})", "i"

    def b_float(self, args, kws, node):
        if not args:
            return "0", "f"
        x = args[0]
        if isinstance(x, ast.Constant) and isinstance(x.value, str):
            t = x.value.strip().lower().lstrip("+")
            v = {"inf": "Infinity", "infinity": "Infinity", "-inf": "(-Infinity)", "-infinity": "(-Infinity)", "nan": "NaN"}.get(t)
            if v:
                return v, "e"
        code, ty = self.expr(x)
        return f"floatOf({code})", "f"

    def b_bool(self, args, kws, node):
        if not args:
            return "false", "b"
        return f"Boolean({self.cond(args[0])})", "b"

    def b_abs(self, args, kws, node):
        from .pyjs import floats, ints
        code, ty = self.expr(args[0])
        if floats(ty):
            return f"Math.abs({code})", ty
        if ints(ty):
            return f"iabs2({code})", "i"
        if ty and not ty <= NUMS:
            self.nojs("abs()")
        return f"iabs2({code})", ty

    def b_round(self, args, kws, node):
        from .pyjs import floats, ints
        self.kw(kws, "ndigits")
        code, ty = self.expr(args[0])
        if ty and not ty <= NUMS:
            self.nojs("round()")
        n = args[1] if len(args) > 1 else kws.get("ndigits")
        if n is None or isinstance(n, ast.Constant) and n.value is None:
            return (code if ty == {"i"} else f"roundi({code})"), "i"
        k = self.expr(n)[0]
        if ints(ty):
            return f"roundin({code}, {k})", "i"
        return f"{'roundn' if floats(ty) else 'roundm'}({code}, {k})", ty

    def b_sum(self, args, kws, node):
        from .pyjs import floats, ints
        self.kw(kws, "start")
        start = args[1] if len(args) > 1 else kws.get("start")
        x = args[0]
        s, st = self.expr(start) if start is not None else ("0", frozenset("i"))
        if isinstance(x, ast.GeneratorExp) and start is None:
            got: list = [frozenset()]
            t = self.fresh("s")

            def inner():
                code, ty = self.expr(x.elt)
                got[0] = ty
                self.emit(f"{t} = add({t}, {code});" if ty == {"i"} else f"if ({code}) {t}++;" if ty == {"b"} else f"{t} = add({t}, Number({code}));")
            code = self.comp(x.generators, inner, f"let {t} = 0;", f"return {t};", loose=True)
            if ints(got[0]):
                return code, "i"
        code, ty = self.array(x)
        each = self.elems(ty)
        if ints(each) and st == {"i"}:
            return f"sumi({code}, {s})", "i"
        if floats(each) and (start is None or s == "0" or s == "0.0"):
            return f"sumf({code})", ("f" if start is None or st == {"f"} else "f")
        if each <= NUMS and st <= NUMS and each:
            return f"summ({code}, {s})", (frozenset("if") if "f" in st | each else frozenset("ie")) if "i" in st | each else frozenset("f")
        if not each:
            return f"sumAny({code}, {s})", st
        out = set(st)
        for t in each:
            if getattr(t, "kind", None) in ("list", "tuple"):
                r = self.new_list(node, self.elems(each | st), t.kind, "sum")
                out = {r}
            elif not isinstance(t, str):
                out |= self.touch({t}, "__radd__", frozenset("i")) | self.touch({t}, "__add__", each | st)
                for q in st:
                    if not isinstance(q, str):
                        out |= self.touch({q}, "__add__", each)
        return f"sumAny({code}, {s})", out

    def most(self, args, kws, node, sign):
        from .pyjs import num
        self.kw(kws, "key", "default")
        if "key" in kws and "default" in kws and self.loud(kws["key"]) and self.loud(kws["default"]):
            self.nojs("max")
        if len(args) > 1 and not any(isinstance(a, ast.Starred) for a in args):
            got = [self.expr(a) for a in args]
            ty = frozenset().union(*(t for _, t in got))
            if "key" not in kws:
                fn = ("maxn" if sign > 0 else "minn") if all(num(t) or t == {"s"} for _, t in got) and (num(ty) or ty == {"s"}) else "maxd" if sign > 0 else "mind"
                if fn in ("maxd", "mind"):
                    self.touch_order(ty)
                code = got[0][0]
                for c, _ in got[1:]:
                    code = f"{fn}({code}, {c})"
                return code, ty
            key = self.fnval(self.arg(kws["key"]), ty)[0]
            return f"most([{', '.join(c for c, _ in got)}], {key}, {sign})", ty
        if any(isinstance(a, ast.Starred) for a in args):
            if len(args) > 1:
                self.nojs("*")
            args = [args[0].value]
        key = kws.get("key")
        if isinstance(key, ast.Constant) and key.value is None:
            key = None
        x = args[0]
        if not isinstance(x, ast.GeneratorExp) and key is None:
            a = self.arg(x)
            code, ty = a.code, a.ty
        else:
            code, ty = self.seq(x)
        each = self.elems(ty)
        self.touch_order(each)
        k = "null"
        if key is not None:
            k, kt = self.fnval(self.arg(key), each)
            self.touch_order(kt)
        dflt = ""
        if "default" in kws:
            c, t = self.expr(kws["default"])
            dflt, each = f", {c}", each | t
        return f"most({code}, {k}, {sign}{dflt})", each

    def b_min(self, args, kws, node):
        return self.most(args, kws, node, -1)

    def b_max(self, args, kws, node):
        return self.most(args, kws, node, 1)

    def b_sorted(self, args, kws, node):
        self.kw(kws, "key", "reverse")
        key = kws.get("key")
        if isinstance(key, ast.Constant) and key.value is None:
            key = None
        x = args[0]
        if isinstance(x, ast.GeneratorExp):
            code, ty = self.e_ListComp(x, "view", loose=key is None)
        else:
            a = self.arg(x)
            code, ty = a.code, a.ty
            if key is not None:
                self.ordered(ty)
            code = f"list({code})"
        each = self.elems(ty)
        st = self.new_list(node, each)
        return self.sort_code(code, each, key, kws.get("reverse")), {st}

    def sort_code(self, code, each, key, reverse) -> str:
        from .pyjs import num
        rev = f"Boolean({self.cond(reverse)})" if reverse is not None else "false"
        if key is None:
            self.touch_order(each)
            if num(each) or each == {"s"}:
                return f"sortCmp({code}, ncmp, {rev})"
            return f"sortp({code}, null, {rev})"
        if isinstance(key, ast.Call) and self.is_ext(key.func, "functools.cmp_to_key"):
            f = self.fnval(self.arg(key.args[0]), each, each)[0]
            return f"sortCmp({code}, {f}, {rev})"
        k, kt = self.fnval(self.arg(key), each)
        self.touch_order(kt)
        return f"sortp({code}, {k}, {rev})"

    def b_any(self, args, kws, node, want="true"):
        x = args[0]
        if isinstance(x, ast.GeneratorExp):
            other = "false" if want == "true" else "true"

            def inner():
                c = self.cond(x.elt)
                self.emit(f"if ({c}) return true;" if want == "true" else f"if (!({c})) return false;")
            return self.comp(x.generators, inner, "", f"return {other};", loose=True), "b"
        a = self.arg(x)
        self.touch(self.elems(a.ty), "__bool__")
        return f"{'anyOf' if want == 'true' else 'allOf'}({a.code})", "b"

    def b_all(self, args, kws, node):
        return self.b_any(args, kws, node, "false")

    def b_ord(self, args, kws, node):
        return f"ordp({self.expr(args[0])[0]})", "i"

    def b_chr(self, args, kws, node):
        return f"chrp({self.expr(args[0])[0]})", "s"

    def b_hex(self, args, kws, node, base=16, p="0x"):
        code, ty = self.expr(args[0])
        if ty - {"i"}:
            self.nojs("hex()")
        return f'based({code}, {base}, "{p}")', "s"

    def b_bin(self, args, kws, node):
        return self.b_hex(args, kws, node, 2, "0b")

    def b_oct(self, args, kws, node):
        return self.b_hex(args, kws, node, 8, "0o")

    def b_divmod(self, args, kws, node):
        a, at = self.expr(args[0])
        b, bt = self.expr(args[1])
        a, b = (f"U({c} ?? undefined)" if "n" in t and len(t) > 1 else c for c, t in ((a, at), (b, bt)))
        st = self.site(node, "tuple", "divmod")
        if (at | bt) - {"i", "b", "n"}:
            if (at | bt) - NUMS or not ({"f"} == at or {"f"} == bt):
                self.nojs("divmod()")
            self.set_items(st, [frozenset("f"), frozenset("f")])
            return f"((a, b) => [ffdiv(a, b), fmodp(a, b)])({a}, {b})", {st}
        self.set_items(st, [frozenset("i"), frozenset("i")])
        return f"divmod({a}, {b})", {st}

    def b_pow(self, args, kws, node):
        if len(args) == 3:
            got = [self.expr(a) for a in args]
            if any(t - {"i"} for _, t in got):
                self.nojs("pow()")
            return f"pow3({', '.join(c for c, _ in got)})", "i"
        a, at = self.expr(args[0])
        b, bt = self.expr(args[1])
        return self.binop(ast.Pow(), a, at, b, bt, node)

    def b_enumerate(self, args, kws, node):
        code, ty = self.seq(args[0])
        start = args[1] if len(args) > 1 else kws.get("start")
        tup = self.site(node, "tuple", "item")
        self.set_items(tup, [frozenset("i"), self.elems(ty)])
        return f"enumerate({code}, {self.expr(start)[0] if start is not None else 0})", {self.new_list(node, {tup}, "iter")}

    def b_zip(self, args, kws, node):
        if kws:
            self.nojs("zip()")
        if len(args) == 1 and isinstance(args[0], ast.Starred):
            code, ty = self.seq(args[0].value)
            tup = self.new_list(node, self.elems(self.elems(ty)), "tuple", "item")
            return f"zips(...it({code}))", {self.new_list(node, {tup}, "iter")}
        if any(isinstance(a, ast.Starred) for a in args):
            self.nojs("zip()")
        got = [self.seq(a) for a in args]
        tup = self.site(node, "tuple", "item")
        self.set_items(tup, [self.elems(t) for _, t in got])
        return f"zips({', '.join(c for c, _ in got)})", {self.new_list(node, {tup}, "iter")}

    def b_map(self, args, kws, node):
        got = [self.seq(a) for a in args[1:]]
        f, ty = self.fnval(self.arg(args[0]), *[self.elems(t) for _, t in got])
        return f"mapf({', '.join([f, *(c for c, _ in got)])})", {self.new_list(node, ty, "iter")}

    def b_filter(self, args, kws, node):
        code, ty = self.seq(args[1])
        each = self.elems(ty)
        f = "null" if isinstance(args[0], ast.Constant) and args[0].value is None else self.fnval(self.arg(args[0]), each)[0]
        return f"filterf({f}, {code})", {self.new_list(node, each, "iter")}

    def b_reversed(self, args, kws, node):
        code, ty = self.seq(args[0])
        if id(node) in self.held:
            return f"revIter({code})", {self.new_list(node, self.elems(ty), "iter")}
        return f"reversed({code})", {self.new_list(node, self.elems(ty), "view")}

    def b_iter(self, args, kws, node):
        code, ty = self.seq(args[0])
        if len(args) > 1:
            self.nojs("iter()")
        return f"iter({code})", {self.new_list(node, self.elems(ty), "iter")}

    def b_next(self, args, kws, node):
        code, ty = self.expr(args[0])
        self.ordered(ty)
        each = self.touch(ty, "__next__") | self.elems({t for t in ty if not hasattr(t, "cls")})
        if len(args) > 1:
            c, t = self.expr(args[1])
            return f"next({code}, {c})", each | t
        return f"next({code})", each

    def b_isinstance(self, args, kws, node):
        code, ty = self.expr(args[0])
        from .pyjs import Cls, Site, simple
        x = code
        if not simple(code):
            x = self.tmp()
        kinds = args[1].elts if isinstance(args[1], ast.Tuple) else [args[1]]
        tests = []
        for k in kinds:
            n = k.id if isinstance(k, ast.Name) and self.find(k.id) is None else None
            if n in ("int", "float", "bool", "str", "list", "tuple", "dict", "set"):
                if n == "bool":
                    tests.append(f'typeof {x} === "boolean"')
                elif n == "str":
                    tests.append(f'typeof {x} === "string"')
                elif n in ("int", "float"):
                    if ty & {"f", "e"} and "i" in ty:
                        tests.append(f'(typeof {x} === "number" ? (Number.isInteger({x}) ? deopt("int or float") : {"true" if n == "float" else "false"}) : {"false" if n == "float" else f"typeof {x} === {chr(34)}boolean{chr(34)}"})')
                    elif n == "int":
                        tests.append(f'(typeof {x} === "bigint" || typeof {x} === "boolean" || {"false" if ty & {"f", "e"} else f"typeof {x} === {chr(34)}number{chr(34)}"})')
                    else:
                        tests.append("false" if not ty & {"f", "e"} else f'typeof {x} === "number"')
                elif n == "dict":
                    tests.append(f"{x} instanceof Map")
                elif n == "set":
                    if any(isinstance(t, Site) and t.frozen for t in ty):
                        self.nojs("isinstance()")
                    tests.append(f"{x} instanceof Set")
                else:
                    has = {t.kind for t in ty if isinstance(t, Site)}
                    both = {"list", "tuple"} <= {k.id for k in kinds if isinstance(k, ast.Name)}
                    if "view" in has or {"list", "tuple"} <= has and not both or getattr(node, "sequence", False) and (
                            has & {"deque", "iter"}) or n == "tuple" and any(getattr(getattr(t, "cls", None), "tup", False) for t in ty):
                        self.nojs("isinstance()")
                    tests.append(f"Array.isArray({x})" if n in has else "false")
                continue
            c, t = self.expr(k)
            if not t or not all(isinstance(q, Cls) for q in t):
                if t:
                    self.nojs("isinstance()")
            tests.append(f"{x} instanceof {c}")
        test = " || ".join(tests)
        return (f"({test})" if x == code else f"(({x} = {code}), {test})"), "b"

    def b_open(self, args, kws, node):
        self.kw(kws, "encoding", "mode")
        mode = args[1] if len(args) > 1 else kws.get("mode")
        if mode is not None and not (isinstance(mode, ast.Constant) and mode.value in ("r", "rt")) or len(args) > 2:
            self.nojs("open()")
        enc = kws.get("encoding")
        if enc is not None and not (isinstance(enc, ast.Constant) and str(enc.value).lower() in ("utf-8", "utf8", "ascii")):
            self.nojs("open()")
        code, ty = self.expr(args[0])
        if ty - {"s"}:
            self.nojs("open()")
        self.reads_files = True
        return f"pyOpen({code})", {self.site(node, "file")}

    def b_callable(self, args, kws, node):
        self.nojs("callable()")

    def b_type(self, args, kws, node):
        self.nojs("type()")

    # ---- the methods of Python's types
    def method(self, o, oty, name, args, kws, node):
        from .pyjs import Site
        kinds = {t.kind if isinstance(t, Site) else t for t in oty}
        if not oty:
            return f"{o}.{name}_({', '.join(a.code for a in args)})", frozenset()
        if any(getattr(a, "star", False) for a in args):
            self.nojs("*")
        if len(kinds) > 1 and not (kinds <= {"list", "deque"} and name in ("append", "clear")) and not (kinds <= {"list", "view", "tuple"} and name in ("index", "count")):
            py = {"s": str, "list": list, "tuple": tuple, "dict": dict, "set": set, "deque": collections.deque, "view": tuple, "i": int, "f": float,
                  "b": bool, "e": float}
            left = {k for k in kinds if hasattr(py.get(k, object), name) or k not in py}
            test = {"s": "isStr", "list": "isList", "dict": "isDict", "set": "isSet", "deque": "isDeque"}.get(next(iter(left), ""))
            if len(left) != 1 or not test:
                self.nojs(f"the method {name}")
            o, kinds = f"{test}({o})", left
            oty = frozenset(t for t in oty if (t.kind if isinstance(t, Site) else t) in left)
        k = kinds.pop()
        m = getattr(self, f"m_{ {'s': 'str', 'view': 'list', 'i': 'int', 'f': 'float'}.get(k, k)}", None)
        if m is None:
            self.nojs(f"the method {name}")
        return m(o, oty, name, args, kws, node)

    def none(self, code, node):
        """A call that gives None."""
        return (code if self.discard is node else f"({code}, null)"), NONE

    STR = {"upper": ("{o}.toUpperCase()", "s"), "lower": ("{o}.toLowerCase()", "s"), "casefold": ("ascii({o}).toLowerCase()", "s"), "title": ("title({o})", "s"),
           "capitalize": ("capitalize({o})", "s"), "swapcase": ("swapcase({o})", "s"), "isdigit": ("isdigit({o})", "b"), "isdecimal": ("isdigit({o})", "b"),
           "isnumeric": ("isdigit({o})", "b"), "isalpha": ("isalpha({o})", "b"), "isalnum": ("isalnum({o})", "b"), "isspace": ("isspace({o})", "b"),
           "isupper": ("isupper({o})", "b"), "islower": ("islower({o})", "b"), "isidentifier": ("isident({o})", "b")}

    def m_str(self, o, oty, name, args, kws, node):
        a = [x.code for x in args]
        if name == "format":
            ds = []
            for x in args:
                self.touch_text(x.ty)
                ds.append(self.desc(x.ty))
            kw = ", ".join(f"{json.dumps(k)}: [{x.code}, {self.desc(x.ty)}]" for k, x in kws.items())
            if any("b" in x.ty for x in [*args, *kws.values()]) and ":" in o:
                self.nojs("format()")
            return f"sformat({o}, [{', '.join(a)}], [{', '.join(ds)}], {{{kw}}})", "s"
        if name in ("split", "rsplit"):
            self.kw(kws, "sep", "maxsplit")
            sep = a[0] if a else kws["sep"].code if "sep" in kws else "null"
            n = a[1] if len(a) > 1 else kws["maxsplit"].code if "maxsplit" in kws else None
            st = self.new_list(node, {"s"})
            if sep != "null" and n is None and re.fullmatch(r'"(\\.|[^"\\])+"', sep) and name == "split":
                return f"{o}.split({sep})", {st}
            return f"{name}({o}, {sep}{', ' + n if n else ''})", {st}
        if kws:
            self.nojs("a keyword")
        if name in self.STR and not a:
            code, ty = self.STR[name]
            return code.replace("{o}", o), ty
        if name == "join":
            x = args[0]
            if isinstance(x.node, ast.GeneratorExp):
                code, ty = self.e_ListComp(x.node, "view")
            else:
                code, ty = x.code, x.ty
                self.ordered(ty)
            from .pyjs import only
            each = self.elems(ty)
            if only(ty, "list", "tuple", "view") and each == {"s"}:
                before, o = self.first(o, node.func) if isinstance(node, ast.Call) else ("", o)
                return f"({before}{code}.join({o}))" if before else f"{code}.join({o})", "s"
            return f"join({o}, {code})", "s"
        if name in ("strip", "lstrip", "rstrip"):
            side = {"strip": 0, "lstrip": -1, "rstrip": 1}[name]
            return f"strip({o}, {a[0] if a else 'null'}, {side})", "s"
        if name == "replace" and len(a) >= 2:
            return f"replaces({o}, {', '.join(a)})", "s"
        if name in ("find", "index") and a:
            return f"s{name}({', '.join([o, *a])})", "i"
        if name == "rfind" and len(a) == 1:
            return f"{o}.lastIndexOf({a[0]})", "i"
        if name == "count" and len(a) == 1 and a[0] == '"1"' and isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                isinstance(v := node.func.value, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "bin" and self.find("bin") is None:
            return f"bitCount({self.expr(v.args[0])[0]})", "i"
        if name == "count" and len(a) == 1:
            return f"scount({o}, {a[0]})", "i"
        if name == "startswith" and a:
            return f"starts({o}, {a[0]}, {a[1] if len(a) > 1 else 0})", "b"
        if name == "endswith" and len(a) == 1:
            return f"ends({o}, {a[0]})", "b"
        if name == "zfill":
            return f"zfill({o}, {a[0]})", "s"
        if name in ("ljust", "rjust", "center") and a:
            return f"{name}({o}, {a[0]}, {a[1] if len(a) > 1 else chr(34) + ' ' + chr(34)})", "s"
        if name in ("partition", "rpartition"):
            st = self.site(node, "tuple", "parts")
            self.set_items(st, [frozenset("s")] * 3)
            return f"{name}({o}, {a[0]})", {st}
        if name == "splitlines" and not a:
            return f"strLines({o})", {self.new_list(node, {"s"})}
        if name == "removeprefix":
            return f"cutPre({o}, {a[0]})", "s"
        if name == "removesuffix":
            return f"cutSuf({o}, {a[0]})", "s"
        if name == "translate":
            return f"translate({o}, {a[0]})", "s"
        self.nojs(f"str.{name}")

    def m_list(self, o, oty, name, args, kws, node):
        from .pyjs import simple
        a = [x.code for x in args]
        each = self.elems(oty)

        def into(ty):
            for t in oty:
                self.add(t.elem, ty)
        if name in ("append", "insert", "extend", "pop", "remove", "clear", "sort", "reverse") and any(t.kind in ("tuple", "view") for t in oty):
            self.nojs(f"the method {name}")
        if name == "append" and len(a) == 1:
            into(args[0].ty)
            return self.none(f"{o}.push({a[0]})", node)
        if name == "pop":
            if not a or a[0] == "-1":
                return (f"pop({o})" if "n" in each or not simple(o) else f"({o}.pop() ?? pop({o}))"), each
            return f"lpop({o}, {a[0]})", each
        if name == "extend" and len(a) == 1:
            x = args[0]
            if isinstance(x.node, ast.GeneratorExp):
                code, ty = self.e_ListComp(x.node, "view")
            else:
                code, ty = x.code, x.ty
                self.ordered(ty)
            into(self.elems(ty))
            return self.none(f"lextend({o}, {code})", node)
        if name == "insert" and len(a) == 2:
            into(args[1].ty)
            return self.none(f"linsert({o}, {a[0]}, {a[1]})", node)
        if name in ("remove", "index", "count"):
            self.touch_order(each | args[0].ty)
            return f"l{name}({', '.join([o, *a])})", ("n" if name == "remove" else "i")
        if name == "sort" and not a:
            self.kw(kws, "key", "reverse")
            key = kws.get("key")
            if key is not None and isinstance(key.node, ast.Constant):
                key = None
            return self.none(self.sort_code(o, each, key.node if key else None, kws["reverse"].node if "reverse" in kws else None), node)
        if name == "reverse" and not a:
            return self.none(f"{o}.reverse()", node)
        if name == "copy" and not a:
            return f"{o}.slice()", {self.new_list(node, each)}
        if name == "clear" and not a:
            return self.none(f"({o}.length = 0)", node)
        self.nojs(f"list.{name}")

    m_tuple = m_list

    def m_dict(self, o, oty, name, args, kws, node):
        a = [x.code for x in args]
        key, val = (frozenset().union(*(getattr(t, k) for t in oty)) for k in ("key", "val"))
        special = {getattr(t, "factory", False) for t in oty}
        if name in ("get", "pop", "setdefault") and a:
            val = frozenset().union(*(self.val_of(t, a[0]) for t in oty))

        def new(kind, what=""):
            st = self.site(node, kind, what)
            if any(t.loose for t in oty) and not st.loose:
                st.loose = self.changed = True
            return st
        if name == "get" and a and not kws:
            ty = val | (args[1].ty if len(args) > 1 else NONE)
            if "n" in val or len(args) > 1 and any(isinstance(x, (ast.Call, ast.Subscript)) for x in trees.walk(args[1].node)):
                return f"dget({o}, {a[0]}, {a[1] if len(a) > 1 else 'null'})", ty
            return f"({o}.get({a[0]}) ?? {a[1] if len(a) > 1 else 'null'})", ty
        if name in ("keys", "values", "items") and not a and id(node) in self.held:
            self.nojs("a view of a dict that is kept")
        if name in ("keys", "values") and not a:
            st = new("view")
            self.add(st.elem, key if name == "keys" else val)
            return f"Array.from({o}.{name}())", {st}
        if name == "items" and not a:
            st, tup = new("view"), self.site(node, "tuple", "item")
            self.set_items(tup, [key, val])
            self.add(st.elem, {tup})
            return f"items({o})", {st}
        if name == "setdefault" and a:
            ty = args[1].ty if len(args) > 1 else NONE
            for t in oty:
                self.add(t.key, args[0].ty)
                self.add_val(t, a[0], ty)
                self.key_ok(t.key)
            return f"setdefault({o}, {a[0]}, {a[1] if len(a) > 1 else 'null'})", val | ty
        if name == "pop" and a:
            return f"dpop({', '.join([o, *a])})", val | (args[1].ty if len(args) > 1 else frozenset())
        if name == "update":
            if "Counter" in special:
                if special != {"Counter"} or len(args) != 1:
                    self.nojs("update()")
                for t in oty:
                    self.ordered(args[0].ty)
                    self.add(t.key, self.elems(args[0].ty))
                    self.add(t.val, {"i"})
                return self.none(f"count({o}, {a[0]})", node)
            for t in oty:
                for x in args:
                    self.ordered(x.ty)
                    self.pairs(t, x.ty)
                for k, x in kws.items():
                    self.add(t.key, {"s"})
                    self.add_val(t, json.dumps(k), x.ty)
            code = o
            for x in a:
                code = f"dupdate({code}, {x})"
            for k, x in kws.items():
                code = f"dupdate({code}, new Map([[{json.dumps(k)}, {x.code}]]))"
            return self.none(code, node)
        if name == "clear":
            return self.none(f"{o}.clear()", node)
        if name == "copy":
            st = new("dict")
            st.factory = next((x for x in special if x), False)
            self.add(st.key, key)
            for t in oty:
                self.add_vals(st, t)
            return f"dcopy({o})", {st}
        if name == "popitem":
            self.ordered(oty)
            st = self.site(node, "tuple", "item")
            self.set_items(st, [key, val])
            last = kws["last"].code if "last" in kws else a[0] if a else "true"
            return f"popitem({o}, {last})", {st}
        if name == "move_to_end":
            last = kws["last"].code if "last" in kws else "true"
            return self.none(f"toEnd({o}, {a[0]}, {last})", node)
        if name == "most_common":
            self.ordered(oty)
            tup = self.site(node, "tuple", "item")
            self.set_items(tup, [key, val])
            return f"mostCommon({', '.join([o, *a])})", {self.new_list(node, {tup})}
        if name == "total":
            return f"sumi({o}.values(), 0)", "i"
        self.nojs(f"dict.{name}")

    def m_set(self, o, oty, name, args, kws, node):
        a = [x.code for x in args]
        if name in ("add", "discard", "remove", "update", "clear", "difference_update", "intersection_update") and any(t.frozen for t in oty):
            self.nojs("a frozenset")
        if name == "add":
            for t in oty:
                self.add(t.elem, args[0].ty)
            return self.none(f"{o}.add({a[0]})", node)
        if name == "discard":
            return self.none(f"{o}.delete({a[0]})", node)
        if name == "remove":
            return self.none(f"setDel({o}, {a[0]})", node)
        if name == "update":
            code = o
            for x in args:
                c, ty = self.e_ListComp(x.node, "view", True) if isinstance(x.node, ast.GeneratorExp) else (x.code, x.ty)
                for t in oty:
                    self.add(t.elem, self.elems(ty))
                code = f"setAdd({code}, {c})"
            return self.none(code, node)
        if name in ("difference_update", "intersection_update") and len(a) == 1:
            return self.none(f"{'setCut' if name[0] == 'd' else 'setKeep'}({o}, {a[0]})", node)
        if name == "clear":
            return self.none(f"{o}.clear()", node)
        if name == "copy":
            st = self.site(node, "set")
            for t in oty:
                self.add(st.elem, t.elem)
                st.frozen |= t.frozen
            return f"new {self.setcls(st)}({o})", {st}
        fn = {"union": "setOr", "intersection": "setAnd", "difference": "setSub", "symmetric_difference": "setXor"}.get(name)
        if fn and len(a) == 1:
            st = self.site(node, "set")
            for t in oty:
                self.add(st.elem, t.elem)
                st.frozen |= t.frozen
            if fn in ("setOr", "setXor"):
                self.add(st.elem, self.elems(args[0].ty))
            if len({self.setcls(t) for t in [*oty, st] if t.elem}) > 1:
                self.nojs("sets of two kinds")
            return f"{fn}({o}, {a[0]})", {st}
        from .pyjs import only
        if name in ("issubset", "issuperset", "isdisjoint") and only(args[0].ty, "set"):
            return {"issubset": f"subset({o}, {a[0]})", "issuperset": f"subset({a[0]}, {o})", "isdisjoint": f"(setAnd({o}, {a[0]}).size === 0)"}[name], "b"
        if name == "pop":
            self.ordered(oty)
            return f"setPop({o})", frozenset().union(*(t.elem for t in oty))
        self.nojs(f"set.{name}")

    def m_deque(self, o, oty, name, args, kws, node):
        a = [x.code for x in args]
        each = self.elems(oty)
        fn = {"append": "push", "appendleft": "unshift"}.get(name)
        if fn:
            for t in oty:
                self.add(t.elem, args[0].ty)
            return self.none(f"{o}.{fn}({a[0]})", node)
        if name in ("pop", "popleft") and not a:
            return f"{o}.{'pop' if name == 'pop' else 'shift'}()", each
        if name in ("extend", "extendleft"):
            x = args[0]
            code, ty = self.e_ListComp(x.node, "view") if isinstance(x.node, ast.GeneratorExp) else (x.code, x.ty)
            self.ordered(ty)
            for t in oty:
                self.add(t.elem, self.elems(ty))
            return self.none(f"dqExtend({o}, {code}, {'false' if name == 'extend' else 'true'})", node)
        if name in ("clear", "rotate"):
            return self.none(f"{o}.{name}({', '.join(a or (['1'] if name == 'rotate' else []))})", node)
        if name == "copy":
            return f"copyOf({o})", {self.new_list(node, each, "deque")}
        self.nojs(f"deque.{name}")

    def m_file(self, o, oty, name, args, kws, node):
        if name in ("read", "readline") and not args:
            return f"{o}.{name}()", "s"
        if name == "readlines" and not args:
            return f"{o}.readlines()", {self.new_list(node, {"s"})}
        if name == "close":
            return "null", NONE
        self.nojs(f"file.{name}")

    # ---- regular expressions
    FLAGS = {"I": 2, "IGNORECASE": 2, "M": 8, "MULTILINE": 8, "S": 16, "DOTALL": 16, "X": 64, "VERBOSE": 64, "U": 0, "UNICODE": 0}

    def flags_of(self, node) -> int:
        if node is None or isinstance(node, ast.Constant) and node.value == 0:
            return 0
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitOr, ast.Add)):
            return self.flags_of(node.left) | self.flags_of(node.right)
        name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""
        if name not in self.FLAGS or not self.is_ext(node, f"re.{name}"):
            self.nojs("a flag of re")
        return self.FLAGS[name]

    def text_of(self, node):
        """The text that this expression always is, or None."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and self.find(node.id) is self.top:
            return self.texts.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = self.text_of(node.left), self.text_of(node.right)
            return None if a is None or b is None else a + b
        return None

    def regex(self, fn, args, kws, node):
        from . import pyjsre
        if fn == "escape" or not args or any(getattr(a, "star", False) for a in args):
            self.nojs(f"re.{fn}")
        at = {"compile": 1, "sub": 4, "split": 3}.get(fn, 2)
        flags = kws.pop("flags", None) or (args.pop(at) if len(args) > at else None)
        text = self.text_of(args[0].node)
        p = pyjsre.pattern(text, self.flags_of(flags.node if flags else None)) if text is not None else None
        if p is None:
            if len(args[0].ty) == 1 and getattr(next(iter(args[0].ty)), "kind", "") == "rx" and fn != "compile":
                return self.m_rx(args[0].code, args[0].ty, fn, args[1:], kws, node)
            self.nojs("a regular expression")
        p.text = text
        names = [None] * p.n
        for k, i in p.names.items():
            names[i - 1] = k
        code = self.constant(f"new Rx({json.dumps(p.source)}, {json.dumps(p.flags)}, {p.n}, {json.dumps(names)}, {json.dumps(p.order)}, {json.dumps(p.ascii)}, {json.dumps(p.safe)})")
        if fn == "compile":
            st = self.site(node, "rx")
            st.rx = p
            return code, {st}
        return self.rx_call(code, p, fn, args[1:], kws, node)

    def m_rx(self, o, oty, name, args, kws, node):
        if len(oty) > 1:
            self.nojs("two regular expressions")
        return self.rx_call(o, next(iter(oty)).rx, name, args, kws, node)

    def joined(self, ps):
        """What is known of a match that is of one of these expressions."""
        if len(ps) == 1:
            return ps[0]
        from types import SimpleNamespace
        if len({p.n for p in ps}) > 1:
            self.nojs("a match")
        return SimpleNamespace(n=ps[0].n, some=set().union(*(p.some for p in ps)), names={})

    def rx_call(self, o, p, name, args, kws, node):
        st = self.site(node, "rm")
        st.rx = p
        a = [x.code for x in args]
        at = 1 if name == "sub" else 0
        if len(args) <= at or args[at].ty - {"s"}:
            self.nojs(f"re.{name}")
        if name in ("match", "search", "fullmatch") and not kws and len(a) < 3:
            return f"{o}.{name}({', '.join(a)})", {"n", st}
        if name in ("findall", "finditer") and not kws and len(a) == 1:
            if name == "finditer":
                if id(node) in self.held:
                    return f"{o}.all({a[0]})[Symbol.iterator]()", {self.new_list(node, {st}, "iter")}
                return f"{o}.all({a[0]})", {self.new_list(node, {st}, "view")}
            if p.n < 2:
                return f"{o}.findall({a[0]})", {self.new_list(node, {"s"})}
            tup = self.site(node, "tuple", "groups")
            self.set_items(tup, [frozenset("s")] * p.n)
            return f"{o}.findall({a[0]})", {self.new_list(node, {tup})}
        if name == "split":
            self.kw(kws, "maxsplit")
            n = a[1] if len(a) > 1 else kws["maxsplit"].code if kws else "0"
            return f"{o}.split({a[0]}, {n})", {self.new_list(node, {"s", "n"} if p.some else {"s"})}
        if name == "sub":
            from . import pyjsre
            self.kw(kws, "count")
            n = a[2] if len(a) > 2 else kws["count"].code if kws else "0"
            text = self.text_of(args[0].node)
            if text is not None:
                t = pyjsre.template(text, p)
                if t is None:
                    self.nojs("re.sub")
                return f"{o}.sub((m) => {t}, {a[1]}, {n}, true)", "s"
            if args[0].ty == {"s"}:
                return f"{o}.sub(plainly({a[0]}), {a[1]}, {n}, true)", "s"
            f, ty = self.fnval(args[0], frozenset({st}))
            if ty - {"s"}:
                self.nojs("re.sub")
            return f"{o}.sub({f}, {a[1]}, {n}, false)", "s"
        self.nojs(f"re.{name}")

    def group(self, o, ps, k):
        """Group k (JavaScript) of a match of one of the expressions ps."""
        if len(ps) > 1:
            if k == "0":
                return f"{o}.m[0]", "s"
            if k.isdigit() and not any(int(k) in p.some or int(k) > p.n for p in ps):
                return f"{o}.m[{k}]", "s"
            return f"{o}.group({k})", frozenset("sn")
        p = ps[0]
        if re.fullmatch(r"\d+", k):
            i = int(k)
        elif k.startswith('"') and json.loads(k) in p.names:
            i = p.names[json.loads(k)]
        else:
            return f"{o}.group({k})", frozenset("sn")
        if i > p.n:
            self.nojs("a group")
        return (f"{o}.m[{i}]", "s") if i not in p.some else (f"({o}.m[{i}] ?? null)", frozenset("sn"))

    def m_rm(self, o, oty, name, args, kws, node):
        if kws:
            self.nojs("a match")
        ps = [t.rx for t in oty]
        a = [x.code for x in args]
        if name == "group":
            if len(a) < 2:
                return self.group(o, ps, a[0] if a else "0")
            if not re.fullmatch(r"[\w$]+", o):
                self.nojs("a match")
            got = [self.group(o, ps, k) for k in a]
            tup = self.site(node, "tuple", "groups")
            self.set_items(tup, [frozenset(t) for _, t in got])
            return "[" + ", ".join(c for c, _ in got) + "]", {tup}
        if name == "groups" and len(a) < 2:
            p = self.joined(ps)
            tup = self.site(node, "tuple", "groups")
            other = args[0].ty if a else NONE
            self.set_items(tup, [frozenset("s") | (other if i in p.some else frozenset()) for i in range(1, p.n + 1)])
            return f"{o}.groups({', '.join(a)})", {tup}
        if name == "groupdict" and not a:
            if len(ps) > 1:
                self.nojs("a match")
            p = ps[0]
            st = self.site(node, "dict")
            self.add(st.key, {"s"})
            for k, i in p.names.items():
                self.add_val(st, json.dumps(k), {"s", "n"} if i in p.some else {"s"})
            return f"{o}.groupdict()", {st}
        if name in ("start", "end") and len(a) < 2:
            return f"{o}.{name}({', '.join(a)})", "i"
        if name == "span" and len(a) < 2:
            from .pyjs import simple
            if not simple(o):
                self.nojs("span")
            tup = self.site(node, "tuple", "span")
            self.set_items(tup, [frozenset("i")] * 2)
            return f"[{o}.start({', '.join(a)}), {o}.end({', '.join(a)})]", {tup}
        self.nojs(f"match.{name}")

    def m_int(self, o, oty, name, args, kws, node):
        if name == "bit_length" and not args:
            return f"bitLen({o})", "i"
        if name == "bit_count" and not args:
            return f"bitCount({o})", "i"
        self.nojs(f"int.{name}")

    def m_float(self, o, oty, name, args, kws, node):
        if name == "is_integer" and not args:
            return f"Number.isInteger({o})", "b"
        self.nojs(f"float.{name}")

    def m_rng(self, o, oty, name, args, kws, node):
        a = [x.code for x in args]
        if name == "random":
            return f"{o}.random()", "f"
        if name in ("randint", "randrange") and not kws:
            return f"{o}.{name}({', '.join(a)})", "i"
        if name == "getrandbits":
            return f"{o}.bits({a[0]})", "i"
        if name == "seed":
            if args and args[0].ty - {"i", "n", "b"}:
                self.nojs("a seed")
            return f"{o}.seed({', '.join(a)})", NONE
        if name == "uniform":
            return f"{o}.uniform({', '.join(a)})", "f"
        if name in ("gauss", "normalvariate"):
            if name != "gauss":
                self.nojs("normalvariate()")
            vals = {"mu": "0", "sigma": "1"} | dict(zip(("mu", "sigma"), a)) | {k: v.code for k, v in kws.items()}
            return f"{o}.gauss({vals['mu']}, {vals['sigma']})", "f"
        if name == "choice":
            return f"{o}.choice({a[0]})", self.elems(args[0].ty)
        if name == "shuffle" and len(a) == 1:
            return f"{o}.shuffle({a[0]})", NONE
        if name == "sample":
            k = a[1] if len(a) > 1 else kws["k"].code
            r = node.args[0]
            if isinstance(r, ast.Call) and isinstance(r.func, ast.Name) and r.func.id == "range" and len(r.args) == 1 and k.isdigit():
                return f"{o}.sampleRange({self.expr(r.args[0])[0]}, {k})", {self.new_list(node, frozenset("i"))}
            return f"{o}.sample({a[0]}, {k})", {self.new_list(node, self.elems(args[0].ty))}
        if name == "choices" and len(a) == 1 and set(kws) <= {"k"}:
            return f"{o}.choices({a[0]}, {kws['k'].code if kws else 1})", {self.new_list(node, self.elems(args[0].ty))}
        self.nojs(f"random.{name}")

    # ---- modules
    def member(self, mod, name):
        if mod not in MODULES:
            self.nojs(f"{mod}.{name}")
        if mod == "math" and name in ("pi", "e", "tau", "inf", "nan"):
            return {"pi": ("Math.PI", frozenset("f")), "e": ("Math.E", frozenset("f")), "tau": ("(2 * Math.PI)", frozenset("f")), "inf": ("Infinity", frozenset("e")), "nan": ("NaN", frozenset("e"))}[name]
        if mod == "string" and isinstance(v := getattr(string, name, None), str):
            return json.dumps(v), frozenset("s")
        if mod == "sys" and name == "maxsize":
            return "9223372036854775807n", frozenset("i")
        if mod == "typing" and name not in ("NamedTuple", "Protocol", "Generic", "TypeVar", "cast"):
            return "null", frozenset("t")
        if mod == "sys" and name in ("argv", "stdin", "path", "modules"):
            self.nojs(f"sys.{name}")
        return f"deopt(\"{mod}.{name}\")", frozenset({self.ext(f"{mod}.{name}")})

    MATH = {"sqrt": ("fsqrt", "f"), "floor": ("ifl", "i"), "ceil": ("icl", "i"), "gcd": ("gcd", "i"), "lcm": ("lcm", "i"), "isqrt": ("isqrt", "i"),
            "factorial": ("factorial", "i"), "comb": ("comb", "i"), "perm": ("perm", "i"), "exp": ("fexp", "f"), "log": ("flog", "f"), "log2": ("flog2", "f"),
            "log10": ("flog10", "f"), "hypot": ("hypot", "f"), "atan2": ("Math.atan2", "f"), "isclose": ("isclose", "b"), "isnan": ("Number.isNaN", "b"),
            "isfinite": ("Number.isFinite", "b")}
    TRIG = {"sin", "cos", "tan", "atan", "sinh", "cosh", "tanh"}

    def extcall(self, name, args, kws, node):
        from .pyjs import Arg
        a = [x.code for x in args]
        mod, _, fn = name.partition(".")
        if mod == "math":
            if kws or any(getattr(x, "star", False) for x in args):
                self.nojs(name)
            if fn in ("floor", "ceil", "trunc"):
                return (a[0] if args[0].ty == {"i"} else f"toIntp(Math.{fn}({a[0]}))"), "i"
            if fn in ("gcd", "lcm") and len(a) != 2:
                self.nojs(name)
            if fn in self.MATH:
                return f"{self.MATH[fn][0]}({', '.join(a)})", self.MATH[fn][1]
            if fn in self.TRIG:
                return f"trig(Math.{fn}, Number({a[0]}))", "f"
            if fn == "fabs":
                return f"Math.abs(Number({a[0]}))", "f"
            if fn == "pow":
                return f"powf({a[0]}, {a[1]})", "f"
            if fn == "radians":
                return f"({a[0]} * (Math.PI / 180))", "f"
            if fn == "degrees":
                return f"({a[0]} * (180 / Math.PI))", "f"
            if fn == "prod" and args[0].ty and self.elems(args[0].ty) <= {"i"}:
                return f"prod(it({a[0]}))", "i"
            if fn == "dist" and len(a) == 2:
                return f"hypot(...{a[0]}.map((x, i) => x - {a[1]}[i]))", "f"
            if fn == "isinf":
                return f"(Math.abs({a[0]}) === Infinity)", "b"
            self.nojs(name)
        if mod == "random":
            if fn == "Random":
                if args and args[0].ty - {"i", "n"}:
                    self.nojs("a seed")
                return f"new Random({', '.join(a)})", {"rng"}
            return self.m_rng("rnd()", frozenset({"rng"}), fn, args, kws, node)
        if mod == "time" and fn == "time":
            return "(Date.now() / 1000)", "f"
        if mod == "time" and fn in ("perf_counter", "monotonic", "process_time"):
            return "(performance.now() / 1000)", "f"
        if mod == "sys":
            if fn == "exit":
                return f"mkexit({a[0] if a else 'null'})", NONE
            if fn in ("setrecursionlimit", "set_int_max_str_digits"):
                return "null", NONE
            if fn == "getrecursionlimit":
                return "1000", "i"
            self.nojs(name)
        if mod == "re":
            return self.regex(fn, args, kws, node)
        if mod == "collections":
            return self.collection(fn, args, kws, node)
        if mod == "heapq":
            return self.heap(fn, args, kws, node)
        if mod == "itertools":
            return self.itertool(fn, args, kws, node)
        if mod == "functools":
            if fn == "reduce":
                each = self.elems(args[1].ty)
                self.ordered(args[1].ty)
                acc = args[2].ty if len(args) > 2 else each
                _, r = self.fnval(args[0], acc, each)
                f, r = self.fnval(args[0], acc | r, each)
                return f"reduce({', '.join([f, *a[1:]])})", acc | r
            self.nojs(name)
        if mod == "copy" and fn in ("copy", "deepcopy"):
            return f"{'copyOf' if fn == 'copy' else 'deepcopy'}({a[0]})", args[0].ty
        if mod == "bisect":
            if fn in ("bisect", "bisect_right", "bisect_left") and not kws:
                self.touch_order(self.elems(args[0].ty) | args[1].ty)
                return f"{'bisectl' if fn.endswith('left') else 'bisectr'}({', '.join(a)})", "i"
            if fn in ("insort", "insort_right", "insort_left") and len(a) == 2:
                for t in args[0].ty:
                    self.add(t.elem, args[1].ty)
                self.touch_order(args[1].ty)
                return f"linsort({a[0]}, {a[1]}, {'true' if fn.endswith('left') else 'false'})", NONE
            self.nojs(name)
        if mod == "operator":
            ops = {"add": ast.Add, "sub": ast.Sub, "mul": ast.Mult, "floordiv": ast.FloorDiv, "mod": ast.Mod, "truediv": ast.Div, "xor": ast.BitXor, "and_": ast.BitAnd, "or_": ast.BitOr, "pow": ast.Pow}
            cmps = {"lt": ast.Lt, "le": ast.LtE, "gt": ast.Gt, "ge": ast.GtE, "eq": ast.Eq, "ne": ast.NotEq}
            if fn in ops:
                return self.binop(ops[fn](), a[0], args[0].ty, a[1], args[1].ty, node)
            if fn in cmps:
                return self.compare(cmps[fn](), a[0], args[0].ty, a[1], args[1].ty, node), "b"
            self.nojs(name)
        if name == "typing.TypeVar":
            return "null", "t"
        if name == "typing.cast":
            return a[1], args[1].ty
        del Arg
        self.nojs(name)

    def collection(self, fn, args, kws, node):
        a = [x.code for x in args]
        if fn == "deque":
            self.kw(kws, "maxlen")
            st = self.site(node, "deque")
            if args and a[0] != "null":
                x = args[0]
                code, ty = self.e_ListComp(x.node, "view") if isinstance(x.node, ast.GeneratorExp) else (x.code, x.ty)
                self.ordered(ty)
                self.add(st.elem, self.elems(ty))
            else:
                code = "null"
            m = a[1] if len(a) > 1 else kws["maxlen"].code if kws else None
            return f"new Deque({code}{', ' + m if m else ''})", {st}
        if fn in ("defaultdict", "Counter", "OrderedDict"):
            st = self.site(node, "dict")
            st.factory = fn
            if fn == "defaultdict":
                if kws:
                    self.nojs("defaultdict()")
                if not args or a[0] == "null":
                    self.nojs("defaultdict()")
                else:
                    self.default = (id(node), "default")
                    x = args[0]
                    if getattr(x, "make", None):
                        key = x.node
                        code, ty = self.builtin(key.id, None, None, self.memo.setdefault((id(node), "factory"), ast.Call(key, [], []))) if isinstance(key, ast.Name) and self.find(key.id) is None else x.make([])
                        f = f"() => {code}" if not code.startswith("{") else f"() => ({code})"
                    else:
                        f, ty = self.fnval(x)
                    self.add(st.val, frozenset({ty} if isinstance(ty, str) else ty))
                base = f"new {self.mapcls(st)}()"
                if len(args) > 1:
                    self.pairs(st, args[1].ty)
                    base = f"dupdate({base}, {a[1]})"
                named = f', "{x.node.id}"' if isinstance(x.node, ast.Name) and self.find(x.node.id) is None else ""
                return f"dd({f}, {base}{named})", {st}
            if fn == "Counter":
                self.add(st.val, {"i"})
                if kws:
                    self.nojs("Counter()")
                if not args:
                    return f"counter(new {self.mapcls(st)}())", {st}
                x = args[0]
                code, ty = self.e_ListComp(x.node, "view") if isinstance(x.node, ast.GeneratorExp) else (x.code, x.ty)
                self.ordered(ty)
                self.add(st.key, self.elems(ty))
                self.key_ok(st.key)
                return f"counter(new {self.mapcls(st)}(), {code})", {st}
            code = f"od(new {self.mapcls(st)}())"
            if args:
                self.ordered(args[0].ty)
                self.pairs(st, args[0].ty)
                code = f"dupdate({code}, {a[0]})"
            return code, {st}
        self.nojs(f"collections.{fn}")

    def heap(self, fn, args, kws, node):
        from .pyjs import Site, num
        a = [x.code for x in args]
        if fn in ("nlargest", "nsmallest"):
            each = self.elems(args[1].ty)
            self.ordered(args[1].ty)
            st = self.new_list(node, each)
            key = kws.get("key")
            s = self.sort_code(f"list({a[1]})", each, key.node if key else (args[2].node if len(args) > 2 else None), None)
            if fn == "nlargest":
                s = s[:-len("false)")] + "true)"
            return f"((n, xs) => xs.slice(0, Math.max(0, n)))({a[0]}, {s})", {st}
        if kws:
            self.nojs("heapq")
        if fn in ("heappush", "heappushpop", "heapreplace"):
            for t in args[0].ty:
                self.add(t.elem, args[1].ty)
        each = self.elems(args[0].ty)
        self.touch_order(each)
        lt = "nlt" if num(each) or each == {"s"} else "tlt" if each and all(isinstance(t, Site) and t.kind == "tuple" for t in each) else "dlt"
        if fn == "heappush":
            return f"heappush({a[0]}, {a[1]}, {lt})", NONE
        if fn == "heappop":
            return f"heappop({a[0]}, {lt})", each
        if fn == "heapify":
            return f"heapify({a[0]}, {lt})", NONE
        if fn in ("heappushpop", "heapreplace"):
            return f"{fn}({a[0]}, {a[1]}, {lt})", each
        self.nojs(f"heapq.{fn}")

    def itertool(self, fn, args, kws, node):
        a = [x.code for x in args]
        for x in args:
            self.ordered(x.ty)
        ty = [self.elems(x.ty) for x in args]

        def out(each):
            return {self.new_list(node, each, "iter")}

        def tup(*items):
            st = self.site(node, "tuple", "item")
            self.set_items(st, list(items))
            return {st}
        if fn in ("permutations", "combinations", "combinations_with_replacement"):
            n = args[1].node.value if len(args) > 1 and isinstance(args[1].node, ast.Constant) else kws["r"].node.value if "r" in kws and isinstance(kws["r"].node, ast.Constant) else None
            each = tup(*[ty[0]] * n) if isinstance(n, int) else {self.new_list(node, ty[0], "tuple", "any")}
            r = a[1] if len(a) > 1 else kws["r"].code if "r" in kws else "null"
            return f"{ {'permutations': 'permutations', 'combinations': 'combinations'}.get(fn, 'combinationsR')}({a[0]}, {r})", out(each)
        if fn == "product":
            if "repeat" in kws:
                r = kws["repeat"]
                n = r.node.value if isinstance(r.node, ast.Constant) else None
                each = tup(*(ty * n)) if isinstance(n, int) else {self.new_list(node, frozenset().union(*ty), "tuple", "any")}
                return f"product(...reps([{', '.join(f'arr({x})' for x in a)}], {r.code}))", out(each)
            if any(getattr(x, "star", False) for x in args):
                return f"product(...it({a[0]}))", out({self.new_list(node, self.elems(ty[0]), "tuple", "any")})
            return f"product({', '.join(a)})", out(tup(*ty))
        if fn == "chain":
            if any(getattr(x, "star", False) for x in args):
                return f"chains({a[0]})", out(self.elems(ty[0]))
            return f"chain({', '.join(a)})", out(frozenset().union(*ty))
        if fn == "chain.from_iterable":
            return f"chains({a[0]})", out(self.elems(ty[0]))
        if fn == "count":
            step = a[1] if len(a) > 1 else kws["step"].code if "step" in kws else "1"
            if any(x.ty - {"i"} for x in [*args, *kws.values()]):
                self.nojs("count()")
            return f"countFrom({a[0] if a else 0}, {step})", out({"i"})
        if fn == "cycle":
            return f"cycle({a[0]})", out(ty[0])
        if fn == "repeat":
            return f"repeatn({', '.join(a)})", out(args[0].ty)
        if fn == "islice":
            lo, hi, st = ("0", a[1], "1") if len(a) == 2 else (a[1], a[2], a[3] if len(a) > 3 else "1")
            return f"islice({a[0]}, {lo}, {hi}, {st})", out(ty[0])
        if fn == "accumulate":
            init = kws.get("initial")
            acc = ty[0] | (init.ty if init else frozenset())
            f = "dadd" if acc - {"i"} else "add"
            if len(args) > 1:
                _, r = self.fnval(args[1], acc, ty[0])
                f, r = self.fnval(args[1], acc | r, ty[0])
                acc |= r
            elif not acc <= NUMS | {"s"}:
                self.nojs("accumulate()")
            return f"accumulate({a[0]}, {f}{', ' + init.code if init else ''})", out(acc)
        if fn == "groupby":
            key = args[1] if len(args) > 1 else kws.get("key")
            f, kt = self.fnval(key, ty[0]) if key else ("null", ty[0])
            group = self.new_list(node, ty[0], "view", "group")
            return f"groupby({a[0]}, {f})", out(tup(kt, frozenset({group})))
        if fn == "pairwise":
            return f"pairwise({a[0]})", out(tup(ty[0], ty[0]))
        if fn in ("takewhile", "dropwhile"):
            f, _ = self.fnval(args[0], self.elems(args[1].ty))
            return f"{fn}({f}, {a[1]})", out(ty[1])
        if fn == "zip_longest":
            fill = kws.get("fillvalue")
            ft = fill.ty if fill else NONE
            return f"((...xs) => zipLong(xs.pop(), ...xs))({', '.join([*a, fill.code if fill else 'null'])})", out(tup(*(t | ft for t in ty)))
        self.nojs(f"itertools.{fn}")


def num_int(gen, node) -> bool:
    return False


class Held(ast.AST):
    """An argument that has been read already, where a function of Python is given to another one."""
    _fields = ()

    def __init__(self, arg):
        super().__init__()
        self.arg = arg


assert TYPES <= set(dir(builtins))
