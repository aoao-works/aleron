"""Transpile a checked program without tensors to JavaScript (run by Node.js on rt.js): the fast way to run loops.

The result prints what the Python code generator's program prints. A program that uses a tensor, a model, the
network or a Python function raises NoJs, and runs on Python.

An Int is a JS number while it is a safe integer. `x + y` of two Ints therefore needs a check for overflow, which
is left out where `Bits` shows that the result stays small (loop counters, lengths, `% k`). The check is in a
small function of its own for every place in the program, so that the JIT learns the types of each place apart.
"""
from __future__ import annotations

import json
import os
import re

from . import ast as A
from . import own
from .checker import Checker
from .lift import python_style
from .types import (BOOL, FLOAT, INT, STR, UNIT, DictT, EnumT, ListT, Prim, ResultT, StructT, TupleT, UNKNOWN)


class NoJs(Exception):
    """The program needs something only the Python code generator has."""


_RESERVED = set("""abstract arguments async await boolean break byte case catch char class const constructor continue debugger
default delete do double else enum eval export extends false final finally float for function get goto if implements
import in instanceof int interface let long module native new null of package private protected public return set short
static super switch synchronized this throw throws transient true try typeof undefined var void volatile while with
yield Array ArrayBuffer BigInt Boolean Buffer Date Error Function Infinity JSON Map Math NaN Number Object Promise
RangeError RegExp Set String Symbol TypeError Reflect Proxy console process require exports global globalThis
performance setTimeout name length prototype __proto__ toString valueOf hasOwnProperty""".split())

_HERE = os.path.dirname(os.path.abspath(__file__))
ANY = 99            # an Int that may be a BigInt
VAR_MAX = 51        # a variable's values are numbers below 2**VAR_MAX, or ANY

PURE = re.compile(r"[\w$.]+")


def runtime() -> str:
    with open(os.path.join(_HERE, "rt.js"), encoding="utf-8") as f:
        return f.read()


_RT_NAMES = set(re.findall(r"^(?:const|let|function|class) (\w+)", runtime(), re.M)) | {"START", "LINE_OFFSET", "TRIM", "WORDS"}


def ident(name: str) -> str:
    if name == "_":
        return "$_"
    name = name.replace("#", "$v").replace(".", "$")
    return "$" + name if name in _RESERVED or name in _RT_NAMES or name.startswith("_") else name


def number(v) -> str:
    """An Int as JS source."""
    s = str(v) if abs(v) <= 2 ** 53 - 1 else f"{v}n"
    return f"({s})" if v < 0 else s


def real(v: float) -> str:
    if v != v:
        return "NaN"
    if v in (float("inf"), float("-inf")):
        return "Infinity" if v > 0 else "(-Infinity)"
    s = repr(float(v))
    return f"({s})" if v < 0 else s


def walk(n):
    """Every node of a tree (a Call's arguments once: they are in `bound` / `ordered` too)."""
    todo = [n]
    while todo:
        x = todo.pop()
        if isinstance(x, (list, tuple)):
            todo.extend(x)
        elif isinstance(x, A.Node):
            yield x
            todo.extend(v for k, v in vars(x).items() if k not in ("ty", "ordered", "bound", "target"))


def live_fns(prog, chk) -> dict:
    """Fns whose body was checked with known types (codegen.Gen.live_fns), by name."""
    defs = {it.name: it for it in prog.items if isinstance(it, A.FnDef)}
    todo = [n for n, s in chk.fns.items() if not s.untyped and n in defs]
    live = dict.fromkeys(todo)
    while todo:
        for n in walk(defs[todo.pop()].body):
            if isinstance(n, A.Call) and getattr(n, "kind", None) == "user" and n.target not in live:
                live[n.target] = None
                todo.append(n.target)
    return {n: defs[n] for n in live}


class Bits:
    """How large the Ints of a program can get: variable -> its values are numbers below 2**bits, or ANY."""

    def __init__(self, chk, fns: dict):
        self.chk, self.fns = chk, fns
        self.b: dict = {}           # (fn, variable) / ("ret", fn) -> bits; missing: no value seen yet
        for self.round in range(200):
            before = dict(self.b)
            for name, fn in fns.items():
                self.fn = name
                self.block(fn.body, ("ret", name))
            if self.b == before:
                break

    def add(self, key, bits: int) -> None:
        old = self.b.get(key, -1)
        if bits > old:
            self.b[key] = ANY if bits > VAR_MAX or (self.round > 5 and old >= 0) else bits

    # ---- statements
    def block(self, b, ret=None) -> None:
        for i, s in enumerate(b.stmts):
            last = i == len(b.stmts) - 1
            if isinstance(s, A.Let):
                self.bind(s.name, s.value)
            elif isinstance(s, A.LetTuple):
                items = s.value.items if isinstance(s.value, A.TupleLit) else [None] * len(s.names)
                for n, v in zip(s.names, items):
                    self.bind(n, v)
            elif isinstance(s, A.Assign):
                self.bind(s.name, s.value)
            elif isinstance(s, A.For):
                self.loop(s)
                self.block(s.body)
            elif isinstance(s, A.While):
                self.block(s.body)
            elif isinstance(s, A.Return) and s.value is not None:
                self.add(("ret", self.fn), self.of(s.value))
            elif isinstance(s, A.ExprStmt) and last and ret and not isinstance(s.expr, (A.If, A.Match)):
                if getattr(s.expr, "ty", None) == INT:
                    self.add(ret, self.of(s.expr))
            for e in ([s.cond] if isinstance(s, A.While) else []) + [getattr(s, "value", None), getattr(s, "expr", None),
                                                                    getattr(s, "start", None), getattr(s, "end", None)]:
                self.inside(e, ret if last and isinstance(s, A.ExprStmt) else None)
            if isinstance(s, A.AssignAt):
                for _, at in s.path:
                    self.inside(at, None)

    def inside(self, e, ret) -> None:
        """The calls, loops and blocks inside an expression."""
        if isinstance(e, (list, tuple)):
            for x in e:
                self.inside(x, None)
            return
        if not isinstance(e, A.Node):
            return
        if isinstance(e, A.If):
            self.inside(e.cond, None)
            self.block(e.then, ret)
            if isinstance(e.els, A.Block):
                self.block(e.els, ret)
            else:
                self.inside(e.els, ret)
            return
        if isinstance(e, A.Match):
            self.inside(e.subject, None)
            for a in e.arms:
                for n in ([a.bind] if a.bind else []) + list(a.binds or []):
                    self.add((self.fn, n), ANY)
                if isinstance(a.body, A.Block):
                    self.block(a.body, ret)
                else:
                    if ret and not isinstance(a.body, (A.If, A.Match)) and getattr(a.body, "ty", None) == INT:
                        self.add(ret, self.of(a.body))
                    self.inside(a.body, ret)
            return
        if isinstance(e, A.ListComp):
            self.loop(e)
        if isinstance(e, A.Lambda):
            self.add((self.fn, e.var), ANY)
        if isinstance(e, A.Call) and getattr(e, "kind", None) == "user" and e.target in self.fns:
            for p, a in zip(self.fns[e.target].params, e.ordered):
                self.value((e.target, p.name), a, p.name if e.target == self.fn else None)
        for k, v in vars(e).items():
            if k not in ("ty", "ordered", "bound", "target"):
                self.inside(v, None)

    def bind(self, name, e) -> None:
        if e is None:
            self.add((self.fn, name), ANY)
        else:
            self.value((self.fn, name), e, name)

    def value(self, key, e, me) -> None:
        if getattr(e, "ty", None) != INT:
            if getattr(e, "ty", None) not in (FLOAT, STR, BOOL):
                self.add(key, ANY) if not isinstance(getattr(e, "ty", None), (ListT, DictT, StructT, TupleT)) else None
            return
        # a counter: `i = i + 1` cannot reach 2**50 while anyone waits
        if (isinstance(e, A.Binary) and e.op in "+-" and isinstance(e.left, A.Name) and e.left.name == me
                and 0 <= self.of(e.right) <= 8):
            self.add(key, VAR_MAX - 1)
            return
        self.add(key, self.of(e))

    def loop(self, s) -> None:
        if s.end is not None:
            b = max(self.of(s.start), self.of(s.end))
            self.add((self.fn, s.var), min(b, 46))
            return
        names = s.names or [s.var]
        for n in names:
            self.add((self.fn, n), ANY)
        c = s.start
        if len(names) == 2 and isinstance(c, A.Call) and getattr(c, "kind", None) == "builtin" and c.target == "enumerate":
            self.b[(self.fn, names[0])] = 32 if self.only(names[0], s) else ANY

    def only(self, name, loop) -> bool:
        """Is this loop the one place in the fn that gives `name` a value?"""
        n = 0
        for x in walk(self.fns[self.fn].body):
            if isinstance(x, (A.For, A.ListComp)):
                n += name in (x.names or [x.var])
            elif isinstance(x, (A.Let, A.Assign)):
                n += x.name == name
            elif isinstance(x, A.LetTuple):
                n += name in x.names
            elif isinstance(x, A.Match):
                n += any(name in ([a.bind] + list(a.binds or [])) for a in x.arms)
        return n == 1 and name not in {p.name for p in self.fns[self.fn].params}

    # ---- expressions
    def of(self, e) -> int:
        """-1: no value yet (a recursive call)."""
        if isinstance(e, A.Num):
            return e.value.bit_length() if e.value.bit_length() <= 53 else ANY
        if getattr(e, "ty", None) != INT:
            return ANY
        if isinstance(e, A.Name):
            if (self.fn, e.name) in self.b:
                return self.b[(self.fn, e.name)]
            if e.name in self.chk.consts:
                return min(ANY, abs(self.chk.consts[e.name][1]).bit_length())
            return -1
        if isinstance(e, A.Unary):
            return self.of(e.operand)
        if isinstance(e, A.Binary):
            a, b = self.of(e.left), self.of(e.right)
            if a < 0 or b < 0:
                return -1
            if e.op in ("+", "-"):
                r = max(a, b) + 1
            elif e.op == "*":
                r = a + b
            elif e.op == "/":
                r = a if a <= 53 and b <= 53 else ANY
            elif e.op == "%":
                r = b
            elif e.op == "&":
                r = max(a, b) if max(a, b) <= 31 else ANY
            elif e.op == ">>":
                r = a
            else:
                return ANY
            return r if r <= 53 else ANY
        if isinstance(e, A.If) and e.els is not None:
            tails = [self.tail(e.then), self.tail(e.els)]
            return max(tails)
        if isinstance(e, A.Call):
            k = getattr(e, "kind", None)
            if k == "user":
                return self.b.get(("ret", e.target), -1)
            if k == "builtin":
                if e.target in ("len", "str_find", "ord"):
                    return 32
                if e.target in ("max", "min") and "a" in e.bound:
                    return max(self.of(e.bound["a"]), self.of(e.bound["b"]))
                if e.target in ("abs", "int") and e.bound["x"].ty == INT:
                    return self.of(e.bound["x"])
        return ANY

    def tail(self, b) -> int:
        if isinstance(b, A.Block):
            if not b.stmts:
                return ANY
            s = b.stmts[-1]
            return self.of(s.expr) if isinstance(s, A.ExprStmt) else -1 if isinstance(s, A.Return) else ANY
        return self.of(b)


class JsGen:
    def __init__(self, prog: A.Program, chk: Checker):
        self.prog, self.chk = prog, chk
        if chk.model_defs or chk.apis:
            raise NoJs("models or apis")
        for it in prog.items:
            if isinstance(it, A.FnDef) and it.body is None:
                raise NoJs("extern")
        self.out: list = []
        self.ind = 0
        self.n = 0
        self.line = self.marked = 0
        self.top: list = []          # module-level definitions made on the way (constants, checked operations)
        self.descs: dict = {}
        self.known: dict = {}        # id(expression) -> code that holds its value
        self.rename: dict = {}       # variables of comprehensions
        self.wide = False
        self.locals: dict = {}
        self.structs = {it.name: it for it in prog.items if isinstance(it, A.StructDef)}
        self.enums = {it.name: it for it in prog.items if isinstance(it, A.EnumDef)}
        own.analyze(prog)
        self.python = python_style(prog)
        self.fns = live_fns(prog, chk)
        self.bits = Bits(chk, self.fns)

    # ---- output
    def emit(self, s: str) -> None:
        mark = ""
        if self.line and self.line != self.marked:
            mark, self.marked = f" //@L{self.line}", self.line
        self.out.append("  " * self.ind + s + mark)

    def at(self, node) -> None:
        if getattr(node, "line", 0):
            self.line = node.line

    def tmp(self) -> str:
        self.n += 1
        t = f"$t{self.n}"
        self.locals[t] = None
        return t

    def fresh(self, base: str) -> str:
        self.n += 1
        return f"${base}{self.n}"

    def save(self) -> tuple:
        return len(self.out), self.ind, self.n, self.line, self.marked, dict(self.locals), len(self.top)

    def restore(self, mark: tuple) -> None:
        n, self.ind, self.n, self.line, self.marked, self.locals, t = mark
        del self.out[n:], self.top[t:]

    def local(self, name: str) -> str:
        if name in self.rename:
            return self.rename[name]
        n = ident(name)
        self.locals[n] = None
        return n

    def ref(self, name: str) -> str:
        return self.rename.get(name) or ident(name)

    # ---- program
    def generate(self, files: list) -> str:
        body: list = []
        for name, (_, value, _) in self.chk.consts.items():
            body.append(f"const {ident(name)} = {self.literal(value)};")
        for name, st in self.structs.items():
            js = [ident(p.name) for p in st.fields]
            body.append(f"class {ident(name)} extends Struct {{")
            body.append(f"  constructor({', '.join(js)}) {{ super(); {' '.join(f'this.{f} = {f};' for f in js)} }}")
            body.append(f"  $copy() {{ return new {ident(name)}({', '.join('this.' + f for f in js)}); }}")
            body.append(f"  $deep() {{ return new {ident(name)}({', '.join(f'dcp(this.{f})' for f in js)}); }}")
            body.append("}")
        for name, en in self.enums.items():
            items = ", ".join(f"{ident(v.name)}: new Variant({json.dumps(v.name)}, [])" for v in en.variants if not v.types)
            body.append(f"const {ident(name)} = {{ {items} }};")
        fns: list = []
        for fn in self.fns.values():
            fns += self.gen_fn(fn)
        tables: list = []
        done: set = set()
        while True:          # descriptions of the structs and enums that the program shows
            todo = [n for n in list(self.structs) + list(self.enums) if n in self.shown and n not in done]
            if not todo:
                break
            for n in todo:
                done.add(n)
                if n in self.structs:
                    fields = ", ".join(f"[{json.dumps(ident(p.name))}, {json.dumps(p.name)}, {self.desc(t)}]"
                                       for p, t in zip(self.structs[n].fields, self.field_types(n)))
                    tables.append(f"{ident(n)}.$name = {json.dumps(n)}; {ident(n)}.$fields = [{fields}];")
                else:
                    for v, tys in self.variant_types(n).items():
                        tables.append(f"$E_{n}[1][{json.dumps(v)}] = [{', '.join(self.desc(t) for t in tys)}];")
        main_ret = self.chk.fns["main"].ret
        err = self.desc(main_ret.err) if isinstance(main_ret, ResultT) else '"s"'
        pre = [f"const $E_{n} = [\"E\", {{}}];" for n in self.enums if n in self.shown]
        head = runtime().rstrip("\n").split("\n")
        from .diagnostics import LINE_OFFSET
        head.append(f"const LINE_OFFSET = {LINE_OFFSET}, START = {len(head) + 1};")
        if self.wide:
            head.append("wide = true;")
        if self.python:
            head.append("pyStyle = true;")
        tail = [f"run(main, {json.dumps(files)}, {err});"]
        return "\n".join(head + pre + body + self.top + tables + fns + tail) + "\n"

    @property
    def shown(self) -> set:
        return self._shown

    _shown: set

    def field_types(self, name) -> list:
        return list(self.struct_fields(name).values())

    def struct_fields(self, name) -> dict:
        return dict(self.chk.struct_fields[name])

    def variant_types(self, name) -> dict:
        return dict(self.chk.enum_variants[name])

    def gen_fn(self, fn: A.FnDef) -> list:
        self.fn = fn
        self.bits.fn = fn.name
        self.out, self.ind, self.locals, self.marked = [], 1, {}, 0
        self.at(fn)
        params = [ident(p.name) for p in fn.params]
        self.gen_block(fn.body, "return")
        names = [n for n in self.locals if n not in params]
        head = [f"function {ident(fn.name)}({', '.join(params)}) {{ //@L{fn.line}"]
        if names:
            head.append(f"  let {', '.join(names)};")
        return head + self.out + ["}"]

    # ---- statements
    def gen_block(self, block: A.Block, target) -> None:
        stmts = block.stmts
        for i, s in enumerate(stmts):
            last = i == len(stmts) - 1
            if last and isinstance(s, A.ExprStmt):
                self.gen_value(s.expr, target)
            else:
                self.gen_stmt(s)
                if last and isinstance(target, tuple) and not isinstance(s, (A.Return, A.Break, A.Continue)):
                    self.emit(f"{target[1]} = null;")
        if not stmts and isinstance(target, tuple):
            self.emit(f"{target[1]} = null;")

    def gen_value(self, e, target) -> None:
        self.at(e)
        if isinstance(e, A.If):
            return self.gen_if(e, target)
        if isinstance(e, A.Match):
            return self.gen_match(e, target)
        v = self.expr(e)
        if target == "return":
            self.emit(f"return {v};")
        elif target == "discard":
            if not PURE.fullmatch(v):
                self.emit(f"{v};")
        else:
            self.emit(f"{target[1]} = {v};")

    def gen_stmt(self, s) -> None:
        self.at(s)
        if isinstance(s, A.Let):
            self.gen_value(s.value, ("assign", self.local(s.name)))
        elif isinstance(s, A.LetTuple):
            if isinstance(s.value, A.TupleLit):
                vals = self.exprs(s.value.items)
                used = set(re.findall(r"[\w$]+", " ".join(vals[1:])))
                names = [None if n == "_" else self.local(n) for n in s.names]
                if not used & set(names):
                    for n, v in zip(names, vals):
                        self.emit(f"{n} = {v};" if n else f"{v};")
                    return
                temps = [self.tmp() for _ in vals]
                self.emit(" ".join(f"{t} = {v};" for t, v in zip(temps, vals)))
                self.emit(" ".join(f"{n} = {t};" for n, t in zip(names, temps) if n))
                return
            t = self.tmp()
            v = self.expr(s.value)
            self.emit(f"{t} = " + (f"unpack({v}, {len(s.names)});" if isinstance(s.value.ty, ListT) else f"{v};"))
            self.emit(" ".join(f"{self.local(n)} = {t}[{i}];" for i, n in enumerate(s.names) if n != "_"))
        elif isinstance(s, A.Assign):
            if getattr(s, "inplace", None):
                self.gen_update(self.ref(s.name), s.inplace, s.value.ty)
            else:
                self.gen_value(s.value, ("assign", self.ref(s.name)))
        elif isinstance(s, A.AssignAt):
            self.gen_assign_at(s)
        elif isinstance(s, A.Declare):
            self.local(s.name)
        elif isinstance(s, A.For):
            close = self.loop_open(s)
            self.gen_block(s.body, "discard")
            self.loop_close(close)
        elif isinstance(s, A.While):
            mark = self.save()
            self.emit("while (true) {")
            self.ind += 1
            n = len(self.out)
            cond = self.expr(s.cond)
            if len(self.out) == n:
                self.restore(mark)
                self.at(s)
                self.emit(f"while ({self.expr(s.cond)}) {{")
                self.ind += 1
            else:
                self.emit(f"if (!{cond}) break;")
            self.gen_block(s.body, "discard")
            self.ind -= 1
            self.emit("}")
        elif isinstance(s, A.Raise):
            raise NoJs("raise")
        elif isinstance(s, A.Return):
            self.emit("return null;" if s.value is None else f"return {self.expr(s.value)};")
        elif isinstance(s, A.Break):
            self.emit("break;")
        elif isinstance(s, A.Continue):
            self.emit("continue;")
        elif isinstance(s, A.ExprStmt):
            self.gen_value(s.expr, "discard")
        else:
            raise NoJs(type(s).__name__)

    # ---- loops
    def loop_open(self, s) -> dict:
        """The head of a `for` statement or a comprehension; the variables it declares are block-scoped."""
        comp = isinstance(s, A.ListComp)
        saved = dict(self.rename)
        names = s.names or [s.var]

        def declare() -> list:
            js = []
            for n in names:
                if n == "_":
                    js.append(None)
                    continue
                j = self.fresh(ident(n)) if comp else ident(n)
                if comp:
                    new[n] = j
                js.append(j)
            return js
        new: dict = {}
        if s.end is not None:
            parts = [s.start, s.end] + ([s.step] if s.step is not None else [])
            vals = self.exprs(parts)
            for k, p in enumerate(parts[:2]):
                if self.bits.of(p) > 46:
                    vals[k] = f"range({vals[k]})"
            j = declare()[0] or self.fresh("i")
            e = vals[1] if isinstance(s.end, A.Num) else self.fresh("e")
            init = f"let {j} = {vals[0]}" + (f", {e} = {vals[1]}" if e != vals[1] else "")
            if s.step is None:
                self.emit(f"for ({init}; {j} < {e}; {j}++) {{")
            else:
                k = s.step
                neg = isinstance(k, A.Unary) and k.op == "-" and isinstance(k.operand, A.Num)
                if (isinstance(k, A.Num) and k.value > 0) or (neg and k.operand.value > 0):
                    self.emit(f"for ({init}; {j} {'>' if neg else '<'} {e}; {j} += {vals[2]}) {{")
                else:
                    d = self.fresh("d")
                    self.emit(f"for ({init}, {d} = step({vals[2]}); {d} > 0 ? {j} < {e} : {j} > {e}; {j} += {d}) {{")
            self.rename = {**saved, **new}
            self.ind += 1
            return {"saved": saved}
        it, t = s.start, getattr(s.start, "ty", None)
        if isinstance(it, A.ListLit):
            t = ListT(UNKNOWN)
        copy = getattr(s, "copy_iter", False)
        i = self.fresh("i")
        if isinstance(it, A.Call) and getattr(it, "kind", None) == "builtin" and not copy and len(names) == 2:
            if it.target in ("enumerate", "zip"):
                vals = self.exprs([it.bound["xs"]] if it.target == "enumerate" else [it.bound["a"], it.bound["b"]])
                xs = [self.fresh("x") for _ in vals]
                n = f"{xs[0]}.length" if len(xs) == 1 else self.fresh("n")
                init = "".join(f", {x} = {v}" for x, v in zip(xs, vals))
                if len(xs) == 2:
                    init += f", {n} = Math.min({xs[0]}.length, {xs[1]}.length)"
                js = declare()
                self.emit(f"for (let {i} = 0{init}; {i} < {n}; {i}++) {{")
                self.ind += 1
                vals = [i] + [f"{x}[{i}]" for x in xs] if len(xs) == 1 else [f"{x}[{i}]" for x in xs]
                self.emit("const " + ", ".join(f"{a} = {v}" for a, v in zip(js, vals) if a) + ";" if any(js) else ";")
                self.rename = {**saved, **new}
                return {"saved": saved}
            if it.target == "items":
                d = self.expr(it.bound["d"])
                js = declare()
                self.emit(f"for (const [{', '.join(j or '' for j in js)}] of {d}) {{")
                self.rename = {**saved, **new}
                self.ind += 1
                return {"saved": saved}
        if t == STR or isinstance(t, DictT):
            src = self.expr(it) + (".keys()" if t != STR else "")
            if copy and t != STR:
                src = f"[...{src}]"
            js = declare()
            self.emit(f"for (const {js[0] or self.fresh('i')} of {src}) {{")
            self.rename = {**saved, **new}
            self.ind += 1
            return {"saved": saved}
        if not isinstance(t, ListT):
            raise NoJs(f"a loop over {t}")
        const = self.constant(it) if not copy else None
        src = const or self.expr(it)
        xs = src if const else self.fresh("x")
        js = declare()
        self.emit(f"for (let {i} = 0" + ("" if const else f", {xs} = {src}{'.slice()' if copy else ''}")
                  + f"; {i} < {xs}.length; {i}++) {{")
        self.ind += 1
        if s.names:
            p = self.fresh("p")
            self.emit(f"const {p} = {xs}[{i}]" + "".join(f", {j} = {p}[{k}]" for k, j in enumerate(js) if j) + ";")
        elif js[0]:
            self.emit(f"const {js[0]} = {xs}[{i}];")
        self.rename = {**saved, **new}
        return {"saved": saved}

    def loop_close(self, c: dict) -> None:
        self.rename = c["saved"]
        self.ind -= 1
        self.emit("}")

    def constant(self, e):
        """A list of literal numbers, strings and tuples of them: built once."""
        def flat(x):
            if isinstance(x, A.Unary):
                return x.op == "-" and isinstance(x.operand, (A.Num, A.FloatLit))
            return isinstance(x, (A.Num, A.FloatLit, A.StrLit, A.BoolLit)) or isinstance(x, A.TupleLit) and all(map(flat, x.items))
        if not (isinstance(e, A.ListLit) and e.items and all(map(flat, e.items)) and not getattr(e, "copy", None)):
            return None
        k = self.fresh("k")
        self.top.append(f"const {k} = [{', '.join(self.expr(x) for x in e.items)}];")
        return k

    # ---- updates
    def gen_update(self, place: str, up: tuple, t) -> None:
        kind, args = up[0], [x for x in up[1:] if isinstance(x, A.Node)]
        v = self.exprs(args)
        code = {"push": lambda: f"{place}.push({v[0]})", "put": lambda: f"{place}.set({v[0]}, {v[1]})",
                "del": lambda: f"{place}.delete({v[0]})", "pop_last": lambda: f"{place}.pop()",
                "pop_first": lambda: f"{place}.shift()", "extend": lambda: f"extend({place}, {v[0]})",
                "sort": lambda: f"sort({place}, {v[0] if v else 'false'})", "reverse": lambda: f"{place}.reverse()",
                "replace": lambda: f"replace({place}, {v[0]})"}[kind]()
        self.emit(code + ";")

    def gen_assign_at(self, s: A.AssignAt) -> None:
        target = s.target
        if s.inplace[0] == "push_at":
            self.emit(f"{self.expr(target)}.push({self.expr(s.inplace[1])});")
            return
        if s.inplace[0] == "at":
            self.gen_update(self.simple(self.expr(target)), s.inplace[1], s.value.ty)
            return
        if s.inplace[0] == "default_push":
            box = self.simple(self.expr(target.obj))
            k, d, x = self.exprs([target.parts[0][1], *s.inplace[1:]])
            self.emit(f"getOrSet({box}, {k}, {d}).push({x});")
            return
        ct = target.obj.ty
        n = len(self.out)
        box = self.simple(self.expr(target.obj))
        if isinstance(target, A.Field):
            place = f"{box}.{ident(target.name)}"
            self.known[id(target)] = place
            v = self.expr(s.value)
            self.emit(f"{place} = {v};")
        else:
            at = target.parts[0][1]
            k = self.simple(self.expr(at), arith=isinstance(ct, ListT))
            self.known[id(target)] = self.read(ct, box, k)
            v = self.expr(s.value)
            if isinstance(ct, DictT):
                self.emit(f"{box}.set({k}, {v});")
            elif isinstance(ct, ListT):
                if isinstance(at, A.Num):
                    test = f"{k} < {box}.length"
                elif isinstance(at, A.Name) and self.positive(at.name):
                    test = f"{k} < {box}.length"
                else:
                    test = f"{k} >= 0 && {k} < {box}.length"
                if not PURE.fullmatch(v) and len(v) > 60:
                    t = self.tmp()
                    self.emit(f"{t} = {v};")
                    v = t
                self.emit(f"if ({test}) {box}[{k}] = {v}; else setAt({box}, {k}, {v});")
            else:
                raise NoJs(f"an update of {ct}")
        self.known.pop(id(target), None)
        assert len(self.out) > n

    def positive(self, name: str) -> bool:
        return False

    def gen_if(self, e: A.If, target) -> None:
        self.emit(f"if ({self.expr(e.cond)}) {{")
        self.ind += 1
        self.gen_block(e.then, target)
        self.ind -= 1
        if e.els is None:
            self.emit("}" + (f" else {target[1]} = null;" if isinstance(target, tuple) else ""))
            return
        self.emit("} else {")
        self.ind += 1
        if isinstance(e.els, A.If):
            self.gen_if(e.els, target)
        else:
            self.gen_block(e.els, target)
        self.ind -= 1
        self.emit("}")

    def gen_match(self, e: A.Match, target) -> None:
        s = self.simple(self.expr(e.subject))
        if not s.startswith("$t"):
            t = self.tmp()
            self.emit(f"{t} = {s};")
            s = t
        enum = getattr(e, "enum", None) is not None
        for i, arm in enumerate(e.arms):
            if arm.kind == "_":
                head = "{" if i == 0 else "} else {"
            else:
                test = f"{s}.tag === {json.dumps(arm.kind)}" if enum else \
                    f"{s} instanceof {'Ok' if arm.kind == 'ok' else 'Err'}"
                head = f"if ({test}) {{" if i == 0 else f"}} else if ({test}) {{"
            self.emit(head)
            self.ind += 1
            if arm.binds:
                for k, b in enumerate(arm.binds):
                    if b != "_":
                        self.emit(f"{self.local(b)} = {s}.vals[{k}];")
            elif arm.bind is not None and arm.bind != "_":
                self.emit(f"{self.local(arm.bind)} = {s}.{'value' if arm.kind == 'ok' else 'error'};")
            if isinstance(arm.body, A.Block):
                self.gen_block(arm.body, target)
            else:
                self.gen_value(arm.body, target)
            self.ind -= 1
        self.emit("}")

    # ---- expressions
    def exprs(self, es: list) -> list:
        """Several expressions, evaluated left to right (codegen.Gen.exprs)."""
        out: list = []
        for e in es:
            at = len(self.out)
            code = self.expr(e)
            if len(self.out) > at:
                for k, prev in enumerate(out):
                    if not re.fullmatch(r"\$t\d+(\.\w+)?|[\d.]+|\"[^\"]*\"", prev):
                        t = self.tmp()
                        self.out.insert(at, "  " * self.ind + f"{t} = {prev};")
                        at += 1
                        out[k] = t
            out.append(code)
        return out

    def inline(self, make):
        mark = self.save()
        code = make()
        if len(self.out) == mark[0]:
            return code
        self.restore(mark)
        return None

    def simple(self, code: str, arith: bool = False) -> str:
        """Code that can be written twice: a name or a number (arith: or + - of these), through a temporary if needed."""
        if re.fullmatch(r"[\w$]+|\(-\d+\)" + (r"|\([\w$ +-]+\)" if arith else ""), code):
            return code
        t = self.tmp()
        self.emit(f"{t} = {code};")
        return t

    def named(self, code: str, arith: bool = False) -> tuple:
        """(name, setup): like simple, but inside an expression: `(setup, ... name ...)`."""
        if re.fullmatch(r"[\w$]+|\(-\d+\)" + (r"|\([\w$ +-]+\)" if arith else ""), code):
            return code, ""
        t = self.tmp()
        return t, f"{t} = {code}, "

    def expr(self, e) -> str:
        code = self.known.get(id(e)) or self.plain(e)
        how = getattr(e, "copy", None)
        return f"{'cp' if how == 'shallow' else 'dcp'}({code})" if how else code

    def literal(self, v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return number(v)
        if isinstance(v, float):
            return real(v)
        if isinstance(v, str):
            if any(ord(c) > 0xFFFF for c in v):
                self.wide = True
            return json.dumps(v)
        raise NoJs(f"a constant {v!r}")

    def only(self, b):
        if isinstance(b, A.Block) and len(b.stmts) == 1 and isinstance(b.stmts[0], A.ExprStmt):
            return b.stmts[0].expr
        return b if isinstance(b, A.If) else None

    def ternary(self, e: A.If):
        a, b = self.only(e.then), self.only(e.els)
        if a is None or b is None:
            return None
        return self.inline(lambda: f"({self.expr(e.cond)} ? {self.expr(a)} : {self.expr(b)})")

    def read(self, t, xs: str, k: str, positive: bool = False) -> str:
        """`xs[k]`, where both are simple."""
        if isinstance(t, DictT):
            return f"key({xs}, {k})"
        if t == STR:
            return f"strAt({xs}, {k})"
        if not isinstance(t, ListT):
            raise NoJs(f"an index of {t}")
        m = re.fullmatch(r"\((-\d+)\)", k)
        if m:
            return f"({xs}[{xs}.length - {m.group(1)[1:]}] ?? at({xs}, {k}))"
        return f"({xs}[{k}] ?? at({xs}, {k}))"

    def plain(self, e) -> str:
        if isinstance(e, A.Num):
            return number(e.value)
        if isinstance(e, A.FloatLit):
            return real(float(e.text))
        if isinstance(e, (A.StrLit, A.BoolLit)):
            return self.literal(e.value)
        if isinstance(e, A.UnitLit):
            return "null"
        if isinstance(e, A.Name):
            if getattr(e, "is_dtype", False):
                raise NoJs("dtype")
            return self.ref(e.name)
        if isinstance(e, (A.ListLit, A.TupleLit)):
            return "[" + ", ".join(self.exprs(e.items)) + "]"
        if isinstance(e, A.ListComp):
            return self.comp(e)
        if isinstance(e, A.Field):
            return f"{self.expr(e.obj)}.{ident(e.name)}"
        if isinstance(e, A.Unary):
            v = self.expr(e.operand)
            if e.op == "-" and isinstance(e.operand, (A.Num, A.FloatLit)):
                return f"(-{v})"
            return f"(-{v})" if e.op == "-" else f"(!{v})"
        if isinstance(e, A.Binary):
            return self.binary(e)
        if isinstance(e, A.Try) and getattr(e, "need", False):
            return f"need({self.expr(e.expr)})"
        if isinstance(e, A.Try):
            t = self.tmp()
            self.emit(f"{t} = {self.expr(e.expr)};")
            self.emit(f"if ({t} instanceof Err) return {t};")
            return f"{t}.value"
        if isinstance(e, A.Slice):
            t = e.obj.ty
            xs, a, b = self.exprs([e.obj, e.start, e.end])
            if t == STR:
                return f"strSlice({xs}, {a}, {b})"
            if isinstance(t, ListT):
                return f"{xs}.slice({a}, {b})"
            raise NoJs(f"a slice of {t}")
        if isinstance(e, A.Index):
            p = e.parts[0]
            t = e.obj.ty
            if p[0] == "from":
                xs, a = self.exprs([e.obj, p[1]])
                return f"strSlice({xs}, {a})" if t == STR else f"{xs}.slice({a})"
            if p[0] != "at" or len(e.parts) != 1:
                raise NoJs("an index of a tensor")
            xs, k = self.exprs([e.obj, p[1]])
            if isinstance(t, TupleT):
                i = p[1].value if isinstance(p[1], A.Num) else len(t.items) - p[1].operand.value
                return f"{xs}[{i}]"
            if not isinstance(t, ListT):
                return self.read(t, xs, k)
            xs, s1 = self.named(xs)
            k, s2 = self.named(k, arith=True)
            code = self.read(t, xs, k)
            return f"({s1}{s2}{code})" if s1 or s2 else code
        if isinstance(e, A.If) and (code := self.ternary(e)) is not None:
            return code
        if isinstance(e, (A.If, A.Match)):
            t = self.tmp()
            (self.gen_if if isinstance(e, A.If) else self.gen_match)(e, ("assign", t))
            return t
        if isinstance(e, A.Call):
            return self.call(e)
        raise NoJs(type(e).__name__)

    def comp(self, e: A.ListComp) -> str:
        t = self.tmp()
        acc = self.fresh("a")
        self.locals[acc] = None
        self.emit(f"{acc} = [];")
        close = self.loop_open(e)
        if e.cond is not None:
            self.emit(f"if (!{self.expr(e.cond)}) continue;")
        self.emit(f"extend({acc}, {self.expr(e.elt)});" if e.flat else f"{acc}.push({self.expr(e.elt)});")
        self.loop_close(close)
        self.emit(f"{t} = {acc};")
        return t

    def binary(self, e: A.Binary) -> str:
        op, lt = e.op, e.left.ty
        if getattr(e, "value", False):
            raise NoJs("`or` of values")
        if op in ("and", "or"):
            js = "&&" if op == "and" else "||"
            code = self.inline(lambda: f"({self.expr(e.left)} {js} {self.expr(e.right)})")
            if code is not None:
                return code
            t = self.tmp()
            self.emit(f"{t} = {self.expr(e.left)};")
            self.emit(f"if ({t if op == 'and' else '!' + t}) {{")
            self.ind += 1
            self.emit(f"{t} = {self.expr(e.right)};")
            self.ind -= 1
            self.emit("}")
            return t
        if not isinstance(lt, (Prim, ListT, StructT, EnumT, TupleT)):
            raise NoJs(f"`{op}` on {lt}")
        l, r = self.exprs([e.left, e.right])
        if op in ("|", "&", "^", "<<", ">>"):
            if lt != INT:
                raise NoJs(f"`{op}` on {lt}")
            fn = {"|": "bitOr", "&": "bitAnd", "^": "bitXor", "<<": "shl", ">>": "shr"}[op]
            return f"{fn}({l}, {r})"
        if op == "in":
            t = e.right.ty
            if not PURE.fullmatch(l) and not isinstance(e.left, (A.StrLit, A.Num, A.Unary)):     # computed before the right side
                v, setup = self.named(l)
                if isinstance(t, DictT):
                    return f"({setup}{r}.has({v}))"
                if t == STR or isinstance(t, ListT) and isinstance(t.elem, Prim):
                    return f"({setup}{r}.includes({v}))"
                return f"({setup}has({r}, {v}))"
            if isinstance(t, DictT):
                return f"{r}.has({l})"
            if t == STR or isinstance(t, ListT) and isinstance(t.elem, Prim):
                return f"{r}.includes({l})"
            return f"has({r}, {l})"
        if op in ("==", "!="):
            js = op + "="
            if isinstance(lt, Prim):
                return f"({l} {js} {r})"
            return f"eq({l}, {r})" if op == "==" else f"(!eq({l}, {r}))"
        if op in ("<", "<=", ">", ">=") and not isinstance(lt, Prim):
            return f"(cmp({l}, {r}) {op} 0)"
        if op in ("<", "<=", ">", ">="):
            return f"(strCmp({l}, {r}) {op} 0)" if lt == STR else f"({l} {op} {r})"
        if isinstance(lt, ListT):
            return f"{l}.concat({r})" if op == "+" else f"repeat({l}, {r})"
        if lt == STR:
            return f"({l} + {r})" if op == "+" else f"strRep({l}, {r})"
        if lt == FLOAT:
            if op == "**":
                return f"fpow({l}, {r})"
            if op == "%":
                return f"fmod({l}, {r})"
            if op == "/" and not (isinstance(e.right, A.FloatLit) and e.right.value):
                if re.fullmatch(r"[\w$.]+", r):
                    return f"({l} / ({r} || fdz({r})))"
                d, setup = self.named(r)
                return f"({l} / (({setup.rstrip(', ')}) || fdz({d})))"
            return f"({l} {op} {r})"
        if lt == INT:
            return self.int_op(e, l, r)
        raise NoJs(f"`{op}` on {lt}")

    def int_op(self, e: A.Binary, l: str, r: str) -> str:
        op = e.op
        if op == "**":
            return f"ipow({l}, {r})"
        bl, br = self.bits.of(e.left), self.bits.of(e.right)
        nl, nr = bl <= 53, br <= 53              # certainly JS numbers
        k = e.right.value if isinstance(e.right, A.Num) and nr else None
        if op in "+-*" and nl and nr and (bl + br if op == "*" else max(bl, br) + 1) <= 53:
            return f"({l} {op} {r})"
        tests = [f'typeof {v} === "number"' for v, known in (("a", nl), ("b", nr)) if not known]
        if op in "+-*":
            fn = {"+": "bigAdd", "-": "bigSub", "*": "bigMul"}[op]
            f = self.site({"+": "add", "-": "sub", "*": "mul"}[op])
            body = f"const r = a {op} b; if (r <= 9007199254740991 && r >= -9007199254740991) return r;"
            test = f"if ({' && '.join(tests)}) {{ {body} }}" if tests else body
            self.top.append(f"function {f}(a, b) {{ {test} return {fn}(a, b); }}")
            return f"{f}({l}, {r})"
        f = self.site("div" if op == "/" else "mod")
        pow2 = k is not None and k > 0 and k & (k - 1) == 0 and k < 2 ** 31
        if op == "/":
            if pow2:
                body = f"return (a | 0) === a ? a >> {k.bit_length() - 1} : Math.floor(a / b);"
            elif k is not None and k > 0:
                body = f"return (a | 0) === a && a >= 0 ? (a / {k}) | 0 : Math.floor(a / b);"
            else:
                body = "if (b === 0) zero(); return (a | 0) === a && (b | 0) === b && a >= 0 && b > 0 ? (a / b) | 0 : Math.floor(a / b);"
        elif pow2:
            body = f"if ((a | 0) === a) return a & {k - 1}; const r = a % {k}; return r < 0 ? r + {k} : r;"
        elif k is not None and k > 0:
            body = f"const r = a % {k}; return r < 0 ? r + {k} : r;"
        else:
            body = "if (b === 0) zero(); const r = a % b; return r !== 0 && (r < 0) !== (b < 0) ? r + b : r;"
        if tests:
            body = f"if ({' && '.join(tests)}) {{ {body} }} return {'bigDiv' if op == '/' else 'bigMod'}(a, b);"
        self.top.append(f"function {f}(a, b) {{ {body} }}")
        return f"{f}({l}, {r})"

    def site(self, name: str) -> str:
        return self.fresh(name)

    # ---- values as text
    _shown = frozenset()

    def desc(self, t) -> str:
        """What rt.js's `show` needs to know about a type."""
        if t in (INT, FLOAT, BOOL, STR, UNIT):
            return {"Int": '"i"', "Float": '"f"', "Bool": '"b"', "Str": '"s"', "Unit": '"u"'}[t.name]
        if isinstance(t, ListT):
            return f'["L", {self.desc(t.elem)}]'
        if isinstance(t, TupleT):
            return '["T"' + "".join(", " + self.desc(x) for x in t.items) + "]"
        if isinstance(t, DictT):
            return f'["D", {self.desc(t.key)}, {self.desc(t.val)}]'
        if isinstance(t, ResultT):
            return f'["R", {self.desc(t.ok)}, {self.desc(t.err)}]'
        if isinstance(t, StructT):
            self._shown = self._shown | {t.name}
            return '"S"'
        if isinstance(t, EnumT):
            self._shown = self._shown | {t.name}
            return f"$E_{t.name}"
        if str(t) == "?":
            return '"?"'
        raise NoJs(f"text of {t}")

    def text(self, t, code: str) -> str:
        if t == STR:
            return code
        if t == INT or t == BOOL and not self.python:
            return f"String({code})"
        if t == BOOL:
            return f'({code} ? "True" : "False")'
        if t == FLOAT:
            return f"floatRepr({code})" if self.python else f"g({code})"
        d = self.desc(t)
        if d.startswith("["):
            if d not in self.descs:
                self.descs[d] = f"$d{len(self.descs)}"
                self.descs_code = getattr(self, "descs_code", [])
                self.top.append(f"const {self.descs[d]} = {d};")
            elif not any(x.startswith(f"const {self.descs[d]} =") for x in self.top):     # dropped by a restore
                self.top.append(f"const {self.descs[d]} = {d};")
            d = self.descs[d]
        return f"show({code}, {d})"

    # ---- calls
    def call(self, e: A.Call) -> str:
        k = e.kind
        if k == "user":
            return f"{ident(e.target)}({', '.join(self.exprs(e.ordered))})"
        if k == "struct" and getattr(e, "alloc", False):
            raise NoJs("a class")
        if k == "struct":
            names = [n for n, _ in e.kwargs]
            want = [p.name for p in self.structs[e.target].fields]
            vals = dict(zip(names, self.exprs([v for _, v in e.kwargs])))
            if names != want:
                for n in names:
                    vals[n] = self.simple(vals[n])
            return f"new {ident(e.target)}({', '.join(vals[n] for n in want)})"
        if k == "variant":
            return f"new Variant({json.dumps(e.target[1])}, [{', '.join(self.exprs(e.args))}])"
        if k == "builtin":
            return self.builtin(e, e.target)
        raise NoJs(f"a call of kind {k}")

    # builtin -> (its arguments, the code); {0} {1} ... are the arguments
    SIMPLE = {
        "ok": (("value",), "new Ok({0})"), "err": (("error",), "new Err({0})"), "push": (("xs", "x"), "push({0}, {1})"),
        "zip": (("a", "b"), "zip({0}, {1})"), "items": (("d",), "Array.from({0})"),
        "dict": (("pairs",), "new Map({0})"), "any": (("xs",), "{0}.includes(true)"), "all": (("xs",), "(!{0}.includes(false))"),
        "dict_new": ((), "new Map()"), "dict_put": (("d", "k", "v"), "dictPut({0}, {1}, {2})"),
        "dict_has": (("d", "k"), "{0}.has({1})"), "dict_remove": (("d", "k"), "dictDel({0}, {1})"),
        "dict_keys": (("d",), "Array.from({0}.keys())"), "dict_values": (("d",), "Array.from({0}.values())"),
        "str_split": (("s", "sep"), "strSplit({0}, {1})"), "str_join": (("xs", "sep"), "{0}.join({1})"),
        "str_trim": (("s",), "strTrim({0})"), "str_lower": (("s",), "{0}.toLowerCase()"),
        "str_upper": (("s",), "{0}.toUpperCase()"), "str_contains": (("s", "sub"), "{0}.includes({1})"),
        "str_starts_with": (("s", "prefix"), "{0}.startsWith({1})"), "str_ends_with": (("s", "suffix"), "{0}.endsWith({1})"),
        "str_replace": (("s", "old", "new"), "strReplace({0}, {1}, {2})"), "str_find": (("s", "sub"), "strFind({0}, {1})"),
        "str_slice": (("s", "start", "end"), "strClamp({0}, {1}, {2})"), "str_is_digit": (("s",), "strIsDigit({0})"),
        "str_is_alpha": (("s",), "strIsAlpha({0})"), "ord": (("s",), "ord({0})"), "chr": (("n",), "chr({0})"),
        "str_lines": (("s",), "strLines({0})"), "parse_int": (("s",), "parseInt_({0})"),
        "parse_float": (("s",), "parseFloat_({0})"), "floor": (("x",), "ifloor({0})"), "ceil": (("x",), "iceil({0})"),
        "print_text": (("text",), "outText({0})"),
        "read_file": (("path",), "readFile({0})"), "write_file": (("path", "text"), "writeFile({0}, {1})"),
    }
    MATH = {"sqrt": "sqrt({0})", "exp": "exp({0})", "log": "log({0})", "sin": "trig(Math.sin, {0})", "cos": "trig(Math.cos, {0})",
            "round": "round({0})"}

    def builtin(self, e: A.Call, name: str) -> str:
        b = getattr(e, "bound", None)
        if name == "print":
            parts = [self.text(a.ty, c) for a, c in zip(e.args, self.exprs(e.args))]
            return "out(" + (' + " " + '.join(parts) if parts else '""') + ")"
        if name in self.SIMPLE:
            names, code = self.SIMPLE[name]
            vals = dict(zip(b, self.exprs(list(b.values()))))
            return code.format(*[vals[n] for n in names])
        t = getattr(b.get("x"), "ty", None)
        if name in self.MATH and t in (INT, FLOAT):
            v = self.expr(b["x"])
            return self.MATH[name].format(f"toFloat({v})" if t == INT else v)
        if name == "abs" and t in (INT, FLOAT):
            return f"Math.abs({self.expr(b['x'])})" if t == FLOAT or self.bits.of(b["x"]) <= 53 else f"iabs({self.expr(b['x'])})"
        if name == "str":
            return self.text(t, self.expr(b["x"]))
        if name == "int" and t in (INT, FLOAT):
            return self.expr(b["x"]) if t == INT else f"toInt({self.expr(b['x'])})"
        if name == "float" and t in (INT, FLOAT):
            return self.expr(b["x"]) if t == FLOAT else f"toFloat({self.expr(b['x'])})"
        if name == "format":
            kind = {"Int": "i", "Float": "f", "Str": "s"}[t.name]
            spec = getattr(b["spec"], "value", None)
            if spec is None:
                return f"format({self.expr(b['x'])}, {self.expr(b['spec'])}, \"{kind}\")"
            m = re.fullmatch(r"\.(\d+)f", spec)
            if m and kind != "s":
                return f"fixed({'' if kind == 'f' else 'Number'}({self.expr(b['x'])}), {m.group(1)})"
            return f"format({self.expr(b['x'])}, {json.dumps(spec)}, \"{kind}\")"
        if name == "round_to":
            x, n = self.exprs([b["x"], b["n"]])
            return f"Number(fixed({x}, {n}))"
        if name == "assert":
            msg = self.expr(b["msg"]) if "msg" in b else '"assertion failed"'
            return f"check({self.expr(b['cond'])}, {msg})"
        if name == "len":
            t = b["xs"].ty
            v = self.expr(b["xs"])
            return f"strLen({v})" if t == STR else f"{v}.{'size' if isinstance(t, DictT) else 'length'}"
        if name in ("sorted", "max", "min") and "key" in b:
            lam = b["key"]
            if any(isinstance(n, A.Try) for n in walk(lam.body)):
                raise NoJs("`?` in a lambda")
            xs = self.expr(b["xs" if name == "sorted" else "x"])
            rev = self.expr(b["reverse"]) if "reverse" in b else "false"
            saved, n = dict(self.rename), len(self.out)
            v = self.rename[lam.var] = self.fresh(ident(lam.var))
            body = self.expr(lam.body)
            hoisted = [x.strip() for x in self.out[n:]]
            del self.out[n:]
            self.rename = saved
            f = f"({v}) => {{\n" + "\n".join(hoisted) + f"\nreturn {body}; }}" if hoisted else f"({v}) => {body}"
            if body.startswith("{"):
                f = f"({v}) => ({body})"
            return f"sortBy({xs}, {f}, {rev})" if name == "sorted" else f"bestBy({xs}, {f}, {1 if name == 'max' else -1})"
        if name in ("max", "min") and "a" in b:
            t = b["a"].ty
            x, y = self.exprs([b["a"], b["b"]])
            x, s1 = self.named(x)
            y, s2 = self.named(y)
            test = f"strCmp({y}, {x})" if t == STR else f"{y} {'>' if name == 'max' else '<'} {x}"
            if t == STR:
                test += " > 0" if name == "max" else " < 0"
            elif not isinstance(t, Prim):
                raise NoJs("max of two values that are not numbers")
            return f"({s1}{s2}{test} ? {y} : {x})"
        if name in ("max", "min", "sum", "mean") and isinstance(t, ListT):
            v = self.expr(b["x"])
            if name in ("max", "min"):
                return f"best({v}, {1 if name == 'max' else -1})"
            total = "sumInt" if t.elem == INT else "sumFloat"
            if t.elem not in (INT, FLOAT):
                raise NoJs(f"sum of {t}")
            if name == "sum":
                return f"{total}({v})"
            x, s = self.named(v)
            return f"({s}mean({total}({x}), {x}.length))"
        if name == "sorted":
            xs, *rev = self.exprs([b["xs"]] + ([b["reverse"]] if "reverse" in b else []))
            return f"sort({xs}.slice(), {rev[0] if rev else 'false'})"
        if name == "reversed":
            v = self.expr(b["xs"])
            return f"strRev({v})" if b["xs"].ty == STR else f"{v}.slice().reverse()"
        if name == "enumerate":
            v = self.expr(b["xs"])
            return f"{f'Array.from({v})' if b['xs'].ty == STR else v}.map((x, i) => [i, x])"
        if name == "dict_get":
            t = b["d"].ty
            if "default" in b:
                d, k, v = self.exprs([b["d"], b["k"], b["default"]])
                if isinstance(t.val, Prim) and t.val != UNIT and PURE.fullmatch(v):
                    return f"({d}.get({k}) ?? {v})"
                return f"dictOr({d}, {k}, {v})"
            d, k = self.exprs([b["d"], b["k"]])
            return f"dictGet({d}, {k}, {self.desc(t.key)})"
        raise NoJs(f"builtin {name}")


def tuple_key(t) -> bool:
    if isinstance(t, DictT):
        return isinstance(t.key, TupleT) or t.key == FLOAT or tuple_key(t.val)
    if isinstance(t, ListT):
        return tuple_key(t.elem)
    return isinstance(t, TupleT) and any(tuple_key(x) for x in t.items)


def generate(prog: A.Program, chk: Checker, files: list) -> str:
    """JavaScript for the program, or NoJs. `files` are the .ale files, for messages about crashes."""
    if "main" not in chk.fns:
        raise NoJs("no main")
    for fn in live_fns(prog, chk).values():
        for n in walk(fn.body):
            if tuple_key(getattr(n, "ty", None)):
                raise NoJs("a Dict with tuples or Floats as keys")
    return JsGen(prog, chk).generate(files)
