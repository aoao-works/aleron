"""Recursive-descent parser. The pipe `x |> f(a)` is desugared to `f(x, a)` here."""
from __future__ import annotations

import copy
import re

from . import ast as A
from .ast import pos
from .diagnostics import Diag, AleronError
from . import nnstyle, pylib
from .lexer import Tok, describe, lex

CONST_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
# Python statements that do not exist here, and what to write instead
PY_ONLY = {
    "class": "a class at the top level of the file; layers: `model`",
    "import": "not a module Aleron has (pylib.MODULES); Python code is called through `extern \"lib.py\" { ... }`",
    "from": "not a module Aleron has (pylib.MODULES); Python code is called through `extern \"lib.py\" { ... }`",
    "with": "with open(path) as f: ...",
    "lambda": "there are no function values: write the loop, or a named fn",
    "yield": "return a List: build it with `xs.append(x)`",
}
FORMAT_SPEC = re.compile(r"(.?[<>^])?\+?0?\d*,?(\.\d+)?[fdge%sxb]?")
NO_GRAD = ("no_grad", "inference_mode")
CMP_OPS = ("==", "!=", "<", "<=", ">", ">=")


def math_name(name: str):
    return lambda e: A.Name(name, line=e.line, col=e.col)


MATH = {**{n: math_name(n) for n in ("sqrt", "exp", "log", "floor", "ceil")},
        "pi": lambda e: A.FloatLit(3.141592653589793, "3.141592653589793", line=e.line, col=e.col),
        "e": lambda e: A.FloatLit(2.718281828459045, "2.718281828459045", line=e.line, col=e.col)}


class Parser:
    def __init__(self, toks: list[Tok]):
        self.before: list = []       # statements that come before the one being parsed
        self.brace = False           # inside a `fn` (not a `def`)
        self.t = toks
        self.i = 0
        self.model = any(t.val == "model" and k.kind == "ident" and (not i or toks[i - 1].kind == "nl")
                         for i, (t, k) in enumerate(zip(toks, toks[1:])))
        self.nn = None              # nnstyle.Reader, where the program uses PyTorch's own names
        if any(t.kind == "ident" and t.val in ("nn", "torch", "optim") and k.kind == "op" and k.val == "."
               for t, k in zip(toks, toks[1:])):
            self.model = True
            self.nn = nnstyle.Reader([])
            plain_model(toks)
        self.modules: dict = {"torch": "torch", "F": "torch.nn.functional", "nn": "torch.nn",
                              "optim": "torch.optim"} if self.model else {}     # name -> the module it stands for (`import math as m`)
        self.names: dict = {}       # name -> (module, name): `from math import sqrt as root`
        called = calls(toks)
        own = given(toks)           # what Python's own modules hold needs no import
        self.names.update({n: (m, n) for m in ("collections", "heapq", "bisect", "itertools", "functools")
                           for n in pylib.MODULES.get(m, ()) if n not in own and (n, "(") in called})
        self.modules.update({m: m for m in pylib.MODULES if m not in own and (m, ".") in called})
        self.files = 0              # `with open(...)` so far
        self.raises: set = set()    # the program's own exception classes

    # ---- token helpers ----
    def peek(self, k: int = 0) -> Tok:
        return self.t[min(self.i + k, len(self.t) - 1)]

    def next(self) -> Tok:
        tok = self.peek()
        self.i += 1
        return tok

    def at_op(self, v: str, k: int = 0) -> bool:
        t = self.peek(k)
        return t.kind == "op" and t.val == v

    def at_kw(self, v: str) -> bool:
        t = self.peek()
        return t.kind == "kw" and t.val == v

    def at_nl(self) -> bool:
        return self.peek().kind == "nl"

    def skip_nl(self) -> None:
        while self.at_nl():
            self.i += 1

    def peek_past_nl(self) -> Tok:
        j = self.i
        while self.t[j].kind == "nl":
            j += 1
        return self.t[j]

    def fail(self, msg: str, tok: Tok | None = None, fix: str | None = None):
        tok = tok or self.peek()
        raise AleronError(Diag("E0001", f"{msg}, found {describe(tok)}", tok.line, tok.col, fix=fix))

    def expect_op(self, v: str, fix: str | None = None) -> Tok:
        if not self.at_op(v):
            self.fail(f"expected `{v}`", fix=fix)
        return self.next()

    def expect_kw(self, v: str) -> Tok:
        if not self.at_kw(v):
            self.fail(f"expected `{v}`")
        return self.next()

    def expect_ident(self, what: str = "a name") -> Tok:
        if self.peek().kind != "ident":
            self.fail(f"expected {what}")
        return self.next()

    def expect_str(self, what: str = "a string") -> Tok:
        if self.peek().kind != "str":
            self.fail(f"expected {what}")
        return self.next()

    # ---- program ----
    def parse_program(self) -> A.Program:
        items, main = [], []
        if self.nn:
            self.nn.items = items
            if any(t.kind == "ident" and t.val == "copy" and k.kind == "op" and k.val == "." for t, k in zip(self.t, self.t[1:])):
                self.modules["copy"] = "copy"

        def top(at, *stmts):
            main.extend(stmts)
        self.skip_nl()
        while self.peek().kind != "eof":
            if self.at_kw("model"):
                m = self.parse_model()
                items.append(m)
                items.extend(m.methods)
                items.extend(getattr(m, "extra", []))
            elif self.at_kw("fn"):
                items.append(self.parse_fn())
            elif self.at_kw("struct"):
                items.append(self.parse_struct())
            elif self.at_kw("enum"):
                items.append(self.parse_enum())
            elif self.at_kw("api"):
                items.append(self.parse_api())
            elif self.at_kw("extern"):
                items.extend(self.parse_extern())
            elif self.at_kw("const"):
                kw = self.next()
                name = self.expect_ident("a constant name (UPPER_CASE)")
                self.expect_op("=", fix=f"const {name.val} = 12")
                items.append(A.ConstDef(name.val, self.parse_expr(), line=name.line, col=name.col))
            elif self.at_kw("use"):
                kw = self.next()
                t = self.peek()
                if t.kind != "str":
                    self.fail('expected a file path after `use`: use "lib.ale"')
                self.next()
                items.append(A.Use(t.val, line=kw.line, col=kw.col))
            elif (self.peek().kind == "ident" and CONST_NAME.fullmatch(self.peek().val) and self.at_op("=", 1)
                  and not main):              # LR = 0.01, before the first statement: a constant
                name = self.next()
                self.next()
                value = self.parse_expr()
                if literal(value, {it.name for it in items if isinstance(it, A.ConstDef)}):
                    items.append(A.ConstDef(name.val, value, line=name.line, col=name.col))
                    items[-1].py = True
                else:                         # X = randint(...): a variable of the program
                    s = A.Assign(name.val, value, line=name.line, col=name.col)
                    s.rebind = "="
                    top(name, s)
            elif (e := self.exception_class()) is not None:
                items.append(e)
            elif self.peek().kind == "ident" and self.peek().val == "class" or self.at_op("@"):
                items.extend(self.parse_class())
            elif self.at_op("}"):
                self.fail("expected a statement or `fn`, `model`, `struct`, `enum`, `api`, `extern`, `const`, `use`")
            else:                             # statements at top level are the program: the body of `main`
                at = self.peek()
                s = self.parse_stmt()
                top(at, *(s if isinstance(s, list) else [s]))
                if not self.at_nl() and self.peek().kind != "eof":
                    self.fail("expected a newline after the statement")
            self.skip_nl()
        mine = next((it for it in items if isinstance(it, A.FnDef) and it.name == "main"), None)
        if main and mine is not None:
            if len(main) == 1 and starts_main(main[0]):      # `main()` at the end: it starts by itself
                main = []
            elif not getattr(mine, "py", False):
                at = main[0]
                raise AleronError(Diag("E0102", "the program has `fn main` and statements outside any fn", at.line,
                                       at.col, fix="move the statements into `fn main`, or drop `fn main`"))
            else:                             # `def main` next to statements is a fn like any other
                rename_main(items, main)
        if main:
            at = {"line": main[0].line, "col": main[0].col}
            items.append(A.FnDef("main", [], None, None, A.Block(main, **at), **at))
            items[-1].py = True
            items[-1].script = True
        if self.nn:
            self.nn.convert()
        pylib.add(items)
        return A.Program(items, line=1, col=1)

    # ---- model ----
    def parse_model(self) -> A.ModelDef:
        kw = self.expect_kw("model")
        name = self.expect_ident("a model name").val
        params = self.parse_params() if self.at_op("(") else []
        if self.at_op("="):
            self.next()
            return self.parse_pipeline_model(kw, name, params)
        self.expect_op("{", fix=f"model {name} {{ fc: Linear(8 -> 2) }}  or  model {name} = Linear(8 -> 16) |> relu |> Linear(16 -> 2)")
        fields, methods = [], []
        while True:
            while self.at_nl() or self.at_op(","):
                self.next()
            if self.at_op("}"):
                self.next()
                break
            if self.at_kw("fn"):
                fn = self.parse_fn()
                if not fn.params or fn.params[0].name != "self":
                    raise AleronError(Diag("E0001", f"`{fn.name}` is inside model `{name}`, so it takes `self` first",
                                         fn.line, fn.col, fix=f"fn {fn.name}(self, ...) {{ ... }}"))
                fn.name = f"{name}.{fn.name}"
                methods.append(fn)
                continue
            ftoks = [self.expect_ident("a field name")]
            while self.at_op(","):                   # q, k, v: Linear(32 -> 32)
                self.next()
                ftoks.append(self.expect_ident("a field name"))
            self.expect_op(":")
            ktok = self.expect_ident("a layer (Linear, Conv2d, ...) or model name")
            args, kwargs, arrow, parens = self.parse_layer_args()
            for ftok in ftoks:
                fields.append(A.ModelField(ftok.val, ktok.val, copy.deepcopy(args), copy.deepcopy(kwargs), arrow, parens,
                                           **pos(ftok)))
        return A.ModelDef(name, fields, params, methods, **pos(kw))

    def parse_pipeline_model(self, kw, name: str, params: list) -> A.ModelDef:
        """`model Net = Linear(6 -> 32) |> relu |> Linear(32 -> 4)`: the layers in order are the fields, the pipe is
        `forward`. Lower-case steps are functions; a capitalized step is a layer or another model."""
        fields, steps = [], []
        while True:
            self.skip_nl()
            tok = self.expect_ident("a layer (Linear, Conv2d, ...), a model or a function")
            if tok.val[0].isupper():
                args, kwargs, arrow, parens = self.parse_layer_args()
                fname = f"l{len(fields) + 1}"
                fields.append(A.ModelField(fname, tok.val, args, kwargs, arrow, parens, **pos(tok)))
                steps.append(("field", fname, tok))
            else:
                e = A.Name(tok.val, **pos(tok))
                if self.at_op("("):
                    self.i -= 1
                    e = self.parse_postfix()
                steps.append(("fn", e, tok))
            t = self.peek_past_nl()
            if not (t.kind == "op" and t.val == "|>"):
                break
            self.skip_nl()
            self.next()
        x = A.Name("x", **pos(kw))
        for kind, what, tok in steps:
            if kind == "field":
                f = A.Field(A.Name("self", **pos(tok)), what, **pos(tok))
                x = A.Call(f, [x], [], **pos(tok))
            elif isinstance(what, A.Call):
                x = A.Call(what.func, [x] + what.args, what.kwargs, **pos(tok))
            else:
                x = A.Call(what, [x], [], **pos(tok))
        body = A.Block([A.ExprStmt(x, **pos(kw))], **pos(kw))
        fwd = A.FnDef(f"{name}.forward", [A.Param("self", None, **pos(kw)), A.Param("x", None, **pos(kw))], None, None,
                      body, **pos(kw))
        return A.ModelDef(name, fields, params, [fwd], **pos(kw))

    def parse_layer_args(self):
        args, kwargs, arrow, parens = [], {}, False, False
        if self.at_op("("):
            parens = True
            self.next()
            while not self.at_op(")"):
                if self.peek().kind == "ident" and self.at_op("=", 1):
                    key = self.next().val
                    self.next()
                    kwargs[key] = self.parse_dim()
                else:
                    args.append(self.parse_dim())
                    if self.at_op("->"):
                        self.next()
                        arrow = True
                        args.append(self.parse_dim())
                if not self.at_op(")"):
                    self.expect_op(",")
            self.expect_op(")")
        return args, kwargs, arrow, parens

    # ---- struct / enum ----
    def parse_struct(self) -> A.StructDef:
        kw = self.expect_kw("struct")
        name = self.expect_ident("a struct name").val
        inline = self.at_op(":")                  # `struct P: x: Float, y: Float` on one line
        if inline:
            self.next()
        else:
            self.expect_op("{", fix=f"struct {name} {{ x: Float, y: Float }}")
        fields = []
        while True:
            while self.at_nl() and not inline or self.at_op(","):
                self.next()
            if inline and (self.at_nl() or self.peek().kind == "eof"):
                break
            if self.at_op("}"):
                self.next()
                break
            ftok = self.expect_ident("a field name")
            self.expect_op(":", fix=f"{ftok.val}: Type")
            fields.append(A.Param(ftok.val, self.parse_type(), **pos(ftok)))
        return A.StructDef(name, fields, **pos(kw))

    def parse_enum(self) -> A.EnumDef:
        kw = self.expect_kw("enum")
        name = self.expect_ident("an enum name").val
        self.expect_op("{", fix=f"enum {name} {{ Circle(Float), Empty }}")
        variants = []
        while True:
            while self.at_nl() or self.at_op(","):
                self.next()
            if self.at_op("}"):
                self.next()
                break
            vtok = self.expect_ident("a variant name")
            types = []
            if self.at_op("("):
                self.next()
                while not self.at_op(")"):
                    types.append(self.parse_type())
                    if not self.at_op(")"):
                        self.expect_op(",")
                self.expect_op(")")
            variants.append(A.Variant(vtok.val, types, **pos(vtok)))
        return A.EnumDef(name, variants, **pos(kw))

    # ---- types ----
    def parse_type(self):
        if self.at_op("("):
            lp = self.next()
            items = [self.parse_type()]
            while self.at_op(","):
                self.next()
                items.append(self.parse_type())
            self.expect_op(")")
            if len(items) < 2:
                self.fail("a tuple type needs at least two items: (A, B)", lp)
            return A.TupleType(items, **pos(lp))
        tok = self.next() if self.peek().kind == "str" else self.expect_ident("a type")      # -> "Node"
        t = self.parse_type_rest(tok)
        while self.at_op("|"):                # int | None
            self.next()
            other = self.parse_type()
            t = t if other is not None else None if t is None else t
        return t

    def parse_type_rest(self, tok):
        if tok.val == "None":
            return A.TypeName("Unit", [], **pos(tok))
        if tok.val == "Tensor":
            self.expect_op("[", fix="Tensor[f32, B, 784]")
            dtype = self.expect_ident("a dtype (f32, f64, i64, i32, bool)").val
            dims = []
            while self.at_op(","):
                self.next()
                dims.append(self.parse_dim())
            self.expect_op("]")
            return A.TensorType(dtype, dims, **pos(tok))
        args = []
        if self.at_op("["):
            self.next()
            args.append(self.parse_type())
            while self.at_op(","):
                self.next()
                if self.at_op("..") and self.at_op(".", 1):      # tuple[int, ...]
                    self.next()
                    self.next()
                    tok.val = "list"
                else:
                    args.append(self.parse_type())
            self.expect_op("]")
        if tok.val == "Optional" and args:
            return args[0]
        if tok.val in ("tuple", "Tuple") and len(args) > 1:
            return A.TupleType(args, **pos(tok))
        if tok.val in ("set", "Set", "frozenset") and args:
            return A.TypeName("Dict", [args[0], A.TypeName("Bool", [], **pos(tok))], **pos(tok))
        return A.TypeName(tok.val, args, **pos(tok))

    def parse_dim(self):
        left = self.parse_dim_term()
        while self.at_op("+") or self.at_op("-"):
            op = self.next()
            left = A.DBin(op.val, left, self.parse_dim_term(), **pos(op))
        return left

    def parse_dim_term(self):
        left = self.parse_dim_atom()
        while self.at_op("*") or self.at_op("/") or self.at_op("//"):
            op = self.next()
            left = A.DBin(op.val[0], left, self.parse_dim_atom(), **pos(op))
        return left

    def parse_dim_atom(self):
        tok = self.peek()
        if tok.kind == "float":                  # only valid as Dropout(p); the checker rejects it elsewhere
            self.next()
            return A.FloatLit(float(tok.val), tok.val, **pos(tok))
        if tok.kind == "int":
            self.next()
            return A.DNum(int(tok.val), **pos(tok))
        if tok.kind == "ident":
            self.next()
            return A.DSym(tok.val, **pos(tok))
        if self.at_op("("):
            self.next()
            d = self.parse_dim()
            self.expect_op(")")
            return d
        if self.at_op("?"):
            self.next()
            if self.peek().kind == "ident":      # ?R: a run-time size shared by every ?R of the same type
                return A.DSym("?" + self.next().val, **pos(tok))
            return A.DSym("?", **pos(tok))
        self.fail("expected a dimension (integer, symbol like B, or ? for a size known only at run time)")

    # ---- fn ----
    def parse_params(self, optional_types: bool = False) -> list:
        self.expect_op("(")
        params = []
        while not self.at_op(")"):
            ptok = self.expect_ident("a parameter name")
            if optional_types and (self.at_op(",") or self.at_op(")") or self.at_op("=")):
                params.append(A.Param(ptok.val, None, **pos(ptok)))     # untyped: checked per call
            else:
                self.expect_op(":", fix=f"{ptok.val}: Type")
                params.append(A.Param(ptok.val, self.parse_type(), **pos(ptok)))
            if optional_types and self.at_op("="):
                eq = self.next()
                d = self.parse_unary()
                if not isinstance(d.operand if isinstance(d, A.Unary) else d, (A.Num, A.FloatLit, A.StrLit, A.BoolLit, A.NoneLit)):
                    self.fail("a default value must be a number, a string or a Bool", eq)
                params[-1].default = d
            elif params[-1].type is not None and len(params) > 1 and params[-2].default is not None or \
                    len(params) > 1 and params[-2].default is not None and params[-1].default is None:
                self.fail(f"`{ptok.val}` has no default, but the parameter before it has one", ptok)
            if not self.at_op(")"):
                self.expect_op(",")
        self.expect_op(")")
        return params

    def parse_fn(self) -> A.FnDef:
        kw = self.expect_kw("fn")
        name = self.expect_ident("a function name").val
        params = self.parse_params(optional_types=True)
        ret = None
        if self.at_op("->"):
            self.next()
            ret = self.parse_type()
        effects = self.parse_uses()
        outer, self.brace = self.brace, not kw.py
        body = self.parse_block()
        self.brace = outer
        fn = A.FnDef(name, params, ret, effects, body, **pos(kw))
        fn.py = kw.py                # `def`: Python's reader expects `/` of two Ints to be a Float
        return fn

    def parse_uses(self):
        """`uses {io, net("host")}`, or None when there is no uses clause."""
        effects = None                 # no uses clause: effects are inferred
        if self.at_kw("uses"):
            self.next()
            effects = []
            self.expect_op("{", fix="uses {io, train}")
            while not self.at_op("}"):
                etok = self.expect_ident("an effect (io, fs, train, net)")
                arg = None
                if self.at_op("("):
                    self.next()
                    arg = self.expect_str('a host string, e.g. net("api.example.com")').val
                    self.expect_op(")")
                effects.append(A.EffectDecl(etok.val, arg, **pos(etok)))
                if not self.at_op("}"):
                    self.expect_op(",")
            self.expect_op("}")
        return effects

    # ---- extern ----
    def parse_extern(self) -> list:
        """`extern "lib.py" { fn f(x: T) -> T uses {...} }`: typed signatures of Python functions.
        Each becomes a FnDef with no body and `.extern` set to the Python file's path."""
        kw = self.expect_kw("extern")
        path = self.expect_str('a Python file path: extern "lib.py" { ... }').val
        self.expect_op("{")
        fns = []
        while True:
            self.skip_nl()
            if self.at_op("}"):
                self.next()
                break
            fkw = self.expect_kw("fn")
            name = self.expect_ident("a function name").val
            params = self.parse_params()
            ret = None
            if self.at_op("->"):
                self.next()
                ret = self.parse_type()
            effects = self.parse_uses()
            fn = A.FnDef(name, params, ret, effects, None, **pos(fkw))
            fn.extern = path
            fns.append(fn)
        if not fns:
            self.fail("an extern block declares at least one fn", kw)
        return fns

    # ---- api ----
    def parse_api(self) -> A.ApiDef:
        kw = self.expect_kw("api")
        name = self.expect_ident("an api name").val
        at = self.expect_ident("`at`")
        if at.val != "at":
            self.fail("expected `at`", at, fix='api Name at "https://host" { ... }')
        base = self.expect_str("a base URL").val
        self.expect_op("{")
        methods = []
        while True:
            self.skip_nl()
            if self.at_op("}"):
                self.next()
                break
            verb = self.expect_ident("`get`")
            if verb.val != "get":
                self.fail("only `get` methods are supported", verb)
            mname = self.expect_ident("a method name")
            params = self.parse_params()
            self.expect_op("->")
            ret = self.parse_type()
            self.expect_op("=", fix='get name(p: Float) -> Result[Str, Str] = "/path"')
            path = self.expect_str("a path string").val
            methods.append(A.ApiMethod(mname.val, params, ret, path, **pos(mname)))
        return A.ApiDef(name, base, methods, **pos(kw))

    # ---- statements ----
    def parse_block(self) -> A.Block:
        if self.at_op(":"):                   # `if x > 3: return x`
            colon = self.next()
            s = self.parse_stmt()
            return A.Block(s if isinstance(s, list) else [s], **pos(colon))
        lb = self.expect_op("{", fix="a block is `{ ... }`, or `:` and indented lines")
        stmts = []
        self.skip_nl()
        while not self.at_op("}"):
            s = self.parse_stmt()
            stmts.extend(s if isinstance(s, list) else [s])
            if self.at_op("}"):
                break
            if not self.at_nl():
                self.fail("expected newline or `}` after statement")
            self.skip_nl()
        self.expect_op("}")
        return A.Block(stmts, **pos(lb))

    def parse_import(self):
        """`import math`, `from collections import deque as dq`: what these modules hold is in pylib.py."""
        toks = []
        while self.peek(len(toks)).kind not in ("nl", "eof"):
            toks.append(self.peek(len(toks)))
        line = [t.val for t in toks if t.val not in ("(", ")")]
        if any(not isinstance(x, str) for x in line):
            return False
        text = " ".join(line).replace(" . ", ".")
        if line[0] == "import":
            for part in text[7:].split(" , "):
                mod, _, name = part.partition(" as ")
                self.modules[name or mod] = mod
        else:
            mod, _, rest = text[5:].partition(" import ")
            if mod.startswith(".") or "." in rest or not rest:
                return False
            for part in rest.split(" , "):
                attr, _, name = part.partition(" as ")
                if mod == "torch" and attr in ("nn", "optim") or mod == "torch.nn" and attr == "functional":
                    self.modules[name or attr] = f"{mod}.{attr}"
                    continue
                if mod not in pylib.IGNORED:          # (a name it does not have is an error where it is used)
                    self.names[name or attr] = (mod, attr)
        self.i += len(toks)
        return True

    def exception_class(self):
        """`class NotFound(Exception): pass`"""
        tok = self.peek()
        if not (tok.kind == "ident" and tok.val == "class" and self.peek(1).kind == "ident" and self.at_op("(", 2)
                and self.peek(3).val in self.raises | pylib.EXCEPTIONS and self.at_op(")", 4)):
            return None
        self.next()
        e = A.ExcDef(self.next().val, self.peek(1).val, **pos(tok))
        for _ in range(3):
            self.next()
        body = self.parse_block()
        if any(isinstance(s, A.FnDef) for s in body.stmts):
            self.fail("an exception class has no methods here: class NotFound(Exception): pass", tok)
        self.raises.add(e.name)
        return e

    def parse_class(self) -> list:
        """`class Counter: def __init__(self, n): self.n = n ...`: a struct, a fn that makes one, and its methods."""
        data = False
        while self.at_op("@"):
            at = self.next()
            name = self.parse_postfix()
            if self.nn and isinstance(name, A.Call) and isinstance(name.func, A.Name) and name.func.name in NO_GRAD:
                self.skip_nl()
                if self.at_kw("fn"):
                    return [self.parse_fn()]
                continue
            kw_of = name.kwargs if isinstance(name, A.Call) else []
            name = name.func if isinstance(name, A.Call) else name
            if not (isinstance(name, A.Name) and name.name == "dataclass"):
                self.fail("only `@dataclass` is known here", at)
            if any(k == "order" for k, _ in kw_of):
                self.fail("a dataclass has no order here", at)
            data = True
            self.skip_nl()
        kw = self.next()
        name = self.expect_ident("a class name")
        if self.at_op("("):
            self.next()
            base = self.parse_postfix() if self.nn and not self.at_op(")") else None
            if base is not None and isinstance(base, A.Name) and base.name in ("nn.Module", "Module"):
                self.expect_op(")")
                return self.nn.module(name.val, self.parse_block(), kw)
            if not self.at_op(")") and not (self.peek().val == "object" and self.next()):
                self.fail("classes have no base class here", fix="put the fields of the base into the class")
            self.expect_op(")")
        body, fields, methods, first = self.parse_block(), {}, [], []
        for s in body.stmts:
            at = {"line": s.line, "col": s.col}
            if isinstance(s, A.FnDef):
                methods.append(s)
            elif isinstance(s, A.Let) and getattr(s, "bare", False) and s.type is not None:      # x: int = 0
                v = None if isinstance(s.value, A.NoneLit) and s.value.line < 0 else s.value
                if isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.name == "field":
                    v = dict(v.kwargs).get("default_factory", dict(v.kwargs).get("default"))
                    v = A.ListLit([], **at) if isinstance(v, A.Name) and v.name == "list" else \
                        python_call(A.Call(v if v.name == "set" else builtin("dict_new", s), [], [], **at)) if isinstance(v, A.Name) else v
                fields[s.name] = A.Param(s.name, s.type, v, **at)
            elif isinstance(s, A.Assign):                # x = 0
                fields[s.name] = A.Param(s.name, None, s.value, **at)
            elif not (isinstance(s, A.ExprStmt) and isinstance(s.expr, (A.StrLit, A.UnitLit))):
                self.fail("a class holds fields and methods", kw)
        out = []
        init = next((f for f in methods if f.name == "__init__"), None)
        at = {"line": kw.line, "col": kw.col}
        if init is None:
            params = list(fields.values()) if data else []
            sets = [(p.name, A.Name(p.name, **at)) for p in params] if data else [(p.name, p.default) for p in fields.values()]
            init = A.FnDef("__init__", [A.Param("self", None, **at)] + [A.Param(p.name, p.type, p.default, **at) for p in params],
                           None, None, A.Block([self.set_field("self", k, v, at) for k, v in sets], **at), **at)
            init.py = True
        else:
            methods.remove(init)
            init.body.stmts[:0] = [self.set_field("self", p.name, p.default, at) for p in fields.values()
                                   if p.default is not None]
        for f in methods:
            if f.name.startswith("__"):
                self.fail(f"`{f.name}` is not known here: use a method with a name of its own", kw)
        if not init.params:
            self.fail("`__init__` needs `self`", kw)
        for f in [init] + methods:
            me = f.params[0].name if f.params else None
            if me is None:
                self.fail(f"the method `{f.name}` needs `self`", kw)
            for n in pylib.nodes(f.body):
                if isinstance(n, A.AssignAt) and n.name == me and n.path[0][0] == "field" and n.path[0][1] not in fields:
                    fields[n.path[0][1]] = A.Param(n.path[0][1], None, line=n.line, col=n.col)
            if f is not init:
                f.params[0].type = A.TypeName(name.val, [], **at)
                f.name = f"{name.val}.{f.name}"
                f.method = True
                out.append(f)
        struct = A.StructDef(name.val, [A.Param(p.name, p.type, line=p.line, col=p.col) for p in fields.values()], **at)
        struct.cls = True
        me = init.params[0].name
        start = A.Assign(me, A.Call(A.Name(name.val, **at), [], [], **at), **at)
        start.rebind, start.value.alloc = "=", True
        init.name, init.params = f"{name.val}.new", init.params[1:]
        init.body.stmts.insert(0, start)
        init.body.stmts.append(A.ExprStmt(A.Name(me, **at), **at))
        init.method = True
        return [struct, init] + out

    def set_field(self, me: str, k: str, v, at: dict):
        x = A.Name(me, **at)
        return A.AssignAt(me, [("field", k)], copy.deepcopy(v), A.Field(x, k, **at), **at)

    def parse_try(self):
        tok = self.next()
        body, handlers, els, final = self.parse_block(), [], None, None
        while True:
            t = self.peek_past_nl()
            if t.kind == "ident" and t.val == "except":
                self.skip_nl()
                self.next()
                kinds, bind = [], None
                if not self.at_op("{") and not self.at_op(":"):
                    e = self.parse_postfix()
                    kinds = [self.exception(x) for x in (e.items if isinstance(e, A.TupleLit) else [e])]
                if self.peek().kind == "ident" and self.peek().val == "as":
                    self.next()
                    bind = self.expect_ident().val
                at = len(handlers)
                handlers.append(A.Handler([] if "Exception" in kinds or "BaseException" in kinds else kinds, bind,
                                          self.parse_block(), **pos(t)))
                for n in pylib.nodes(handlers[at].body):        # e.strerror: the message
                    if isinstance(n, A.Field) and isinstance(n.obj, A.Name) and n.obj.name == bind \
                            and n.name in ("strerror", "message", "msg"):
                        pylib.become(n, n.obj)
            elif t.kind == "ident" and t.val == "finally":
                self.skip_nl()
                self.next()
                final = self.parse_block()
            elif t.kind == "kw" and t.val == "else" and handlers and els is None:
                self.skip_nl()
                self.next()
                els = self.parse_block()
            else:
                break
        if not handlers and final is None:
            self.fail("`try` needs an `except` or a `finally`", tok)
        return A.Attempt(body, handlers, els, final, **pos(tok))

    def exception(self, e) -> str:
        name = e.name if isinstance(e, (A.Name, A.Field)) else None
        if name not in self.raises and name not in pylib.EXCEPTIONS:
            raise AleronError(Diag("E0001", f"`{name or 'this'}` is not an exception", e.line, e.col,
                                   fix="Python's, or your own: class NotFound(Exception): pass"))
        return name

    def parse_raise(self):
        tok = self.next()
        if self.at_nl() or self.at_op("}"):
            return A.Raise(None, **pos(tok))
        e = self.parse_expr()
        if self.peek().kind == "ident" and self.peek().val == "from":
            self.next()
            self.parse_expr()
        call = isinstance(e, A.Call)
        return A.Raise(None, self.exception(e.func if call else e), e.args[0] if call and e.args else None, **pos(tok))

    def parse_with(self):
        """`with open(path) as f: ...`: f is the list of the file's lines (or, when written, of what is written)."""
        tok = self.next()
        opened = []
        while True:
            e = self.parse_postfix()
            if self.nn and isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name in NO_GRAD:
                return self.parse_block().stmts
            if not (isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name == "open" and e.args):
                raise AleronError(Diag("E0001", "`with` is for files here", tok.line, tok.col, fix="with open(path) as f: ..."))
            if not (self.peek().kind == "ident" and self.peek().val == "as"):
                self.fail("expected `as`", fix="with open(path) as f: ...")
            self.next()
            opened.append((e, self.expect_ident().val))
            if not self.at_op(","):
                break
            self.next()
        outer, self.before = self.before, []
        body, after = self.parse_block().stmts, []
        out, self.before = self.before, outer
        for e, name in opened:
            mode = next((v for k, v in e.kwargs if k == "mode"), e.args[1] if len(e.args) > 1 else None)
            mode = mode.value if isinstance(mode, A.StrLit) else "r"
            self.files += 1
            new = f"_file{self.files}_{name}"
            rename_file(body, name, new)
            if "b" in mode or "a" in mode or "+" in mode:
                raise AleronError(Diag("E0001", f"a file opened as \"{mode}\"", tok.line, tok.col,
                                       fix='"r" reads a text file, "w" writes it'))
            at = {"line": e.line, "col": e.col}
            if "w" in mode:
                pylib.writes(body, new)
                out.append(A.Assign(new, A.ListLit([], **at), **at))
                text = A.Call(builtin("str_join", e), [A.Name(new, **at), A.StrLit("", **at)], [], **at)
                after.append(A.ExprStmt(A.Call(builtin("write_file", e), [e.args[0], text], [], **at), **at))
            else:
                text = A.Call(builtin("read_file", e), [e.args[0]], [], **at)
                lines = not pylib.whole(body, new)
                out.append(A.Assign(new, A.Call(A.Name("_lines", **at), [pylib.need(text)], [], **at) if lines else
                                    pylib.need(text), **at))
            out[-1].rebind = "="
        return out + body + after

    def parse_stmt(self):
        """A statement, or a list of the statements it stands for."""
        outer, self.before = self.before, []
        s = self.parse_one()
        before, self.before = self.before, outer
        return before + (s if isinstance(s, list) else [s]) if before else s

    def alias(self, e):
        """`d[k].pop()`: a variable for the list `d[k]`, made before the statement (a second name for the same list)."""
        if self.brace or not isinstance(e, (A.Index, A.Field)):
            return None
        temp = f"_m{e.line}_{e.col}"
        s = A.Let(temp, False, None, e, line=e.line, col=e.col)
        s.bare = True
        self.before.append(s)
        return A.Name(temp, line=e.line, col=e.col)

    def parse_one(self):
        tok = self.peek()
        if self.at_kw("fn") and tok.py:                       # a def inside a def (scopes.py moves it out)
            return self.parse_fn()
        if tok.kind == "ident" and tok.val == "try" and (self.at_op("{", 1) or self.at_op(":", 1)):
            return self.parse_try()
        if tok.kind == "ident" and tok.val == "with" and self.peek(1).kind == "ident" and (
                self.at_op("(", 2) or self.nn and self.at_op(".", 2)):
            return self.parse_with()
        if tok.kind == "ident" and tok.val == "raise" and self.peek(1).kind in ("ident", "nl", "eof", "op") \
                and not (self.peek(1).kind == "op" and not self.at_op("}", 1)):
            return self.parse_raise()
        if tok.kind == "ident" and tok.val in ("import", "from") and self.parse_import():
            return []
        if tok.kind == "ident" and tok.val in PY_ONLY and self.peek(1).kind in ("ident", "str", "nl", "op"):
            if not (self.peek(1).kind == "op" and self.peek(1).val not in ("{", "(", "@")):
                raise AleronError(Diag("E0001", f"Aleron has no `{tok.val}`", tok.line, tok.col, fix=PY_ONLY[tok.val]))
        if tok.kind == "ident" and tok.val == "assert" and not (self.at_op("(", 1) or self.at_op("=", 1)):
            self.next()
            args = [self.parse_expr()]
            if self.at_op(","):
                self.next()
                args.append(self.parse_expr())
            return A.ExprStmt(A.Call(builtin("assert", tok), args, [], **pos(tok)), **pos(tok))
        if tok.kind == "ident" and tok.val == "del" and self.peek(1).kind == "ident" and self.at_op("[", 2):
            self.next()
            e = self.parse_postfix()
            if not (isinstance(e, A.Index) and len(e.parts) == 1 and e.parts[0][0] == "at"):
                self.fail("`del` removes one item: del d[k]", tok)
            obj = e.obj if isinstance(e.obj, A.Name) else self.alias(e.obj)
            if obj is None:
                self.fail("`del` removes one item of a variable: del d[k]", tok)
            return changing(A.Assign(obj.name, A.Call(A.Field(obj, "_deleted", **pos(tok)), [e.parts[0][1]], [], **pos(tok)),
                                     **pos(tok)))
        if tok.kind == "ident" and tok.val in ("nonlocal", "global") and self.peek(1).kind == "ident":
            self.next()
            names = [self.next().val]
            while self.at_op(","):
                self.next()
                names.append(self.expect_ident().val)
            return A.Nonlocal(names, **pos(tok))
        if tok.kind == "ident" and tok.val == "pass" and self.peek(1).kind != "op":
            self.next()
            return A.ExprStmt(A.UnitLit(**pos(tok)), **pos(tok))
        if tok.kind == "ident" and self.at_op(":", 1) and self.peek(2).kind == "ident":      # x: Int = 3
            self.next()
            self.next()
            ty = self.parse_type()
            s = A.Let(tok.val, True, ty, self.parse_expr() if self.at_op("=") and self.next() else
                      A.NoneLit(line=-1, col=0), **pos(tok))
            s.bare = True
            return s
        if self.at_kw("let") and self.at_op("(", 1):
            self.next()
            self.next()
            names = [self.expect_ident("a variable name").val]
            while self.at_op(","):
                self.next()
                names.append(self.expect_ident("a variable name").val)
            self.expect_op(")")
            self.expect_op("=", fix="let (a, b) = f(x)")
            return A.LetTuple(names, self.parse_expr(), **pos(tok))
        if self.at_kw("let") or self.at_kw("var"):
            self.next()
            name = self.expect_ident("a variable name").val
            ty = None
            if self.at_op(":"):
                self.next()
                ty = self.parse_type()
            self.expect_op("=")
            value = self.parse_expr()
            popped = self.pop_call(value)
            if popped is not None:        # let x = xs.pop() / xs.pop(0): take the item, then drop it
                return [A.Let(name, tok.val == "var", ty, popped[0], **pos(tok)), popped[1]]
            return A.Let(name, tok.val == "var", ty, value, **pos(tok))
        if self.at_kw("for"):
            self.next()
            names, first = self.loop_names()
            var = names[0]
            self.expect_kw("in")
            nxt = self.peek()
            if nxt.kind == "ident" and nxt.val == "batches" and self.at_op("(", 1):
                call = self.parse_add()
                return A.ForBatch(names, call, self.parse_block(), **pos(tok))
            start = self.parse_add()
            if (r := self.range_call(start)) is not None and len(names) == 1:     # for i in range(n)
                return self.loop_else(A.For(var, r[0], r[1], self.parse_block(), step=r[2], **pos(tok)))
            if not self.at_op(".."):          # for acc in history { ... }: the items of a List
                if isinstance(start, A.TupleLit):
                    start = A.ListLit(start.items, line=start.line, col=start.col)
                loop = A.For(var, start, None, self.parse_block(), names if len(names) > 1 else None, **pos(tok))
                loop.body.stmts[:0] = first
                return self.loop_else(loop)
            if len(names) > 1:
                self.fail("a range loop has one variable; several only over a list of tuples, `enumerate`, `zip`, "
                          "`items` or `batches`", fix="for (i, x) in enumerate(xs) { ... }  or  for (xb, yb) in batches((x, y), size=32, seed=e) { ... }")
            self.expect_op("..", fix="for i in 0..n { ... }  or  for lr in [0.1, 0.01] { ... }")
            end = self.parse_add()
            return A.For(var, start, end, self.parse_block(), **pos(tok))
        if self.at_kw("while"):
            self.next()
            cond = self.parse_expr()
            return self.loop_else(A.While(cond, self.parse_block(), **pos(tok)))
        if self.at_kw("break"):
            self.next()
            return A.Break(**pos(tok))
        if self.at_kw("continue"):
            self.next()
            return A.Continue(**pos(tok))
        if self.at_kw("return"):
            self.next()
            if self.at_nl() or self.at_op("}"):
                return A.Return(None, **pos(tok))
            return A.Return(self.parse_tuple(), **pos(tok))
        if tok.kind == "ident" and self.at_op("=", 1):
            self.next()
            self.next()
            value = self.parse_expr()
            popped = self.pop_call(value)
            if popped is not None:
                s = A.Assign(tok.val, popped[0], **pos(tok))
                s.rebind = "="
                return [s, popped[1]]
            if self.at_op("=") and isinstance(value, (A.Name, A.Index, A.Field)):         # a = b = 0
                return self.parse_chain([tok, value], tok)
            s = A.Assign(tok.val, value, **pos(tok))
            s.rebind = "="
            return s
        e = self.parse_expr()
        if self.at_op(",") or isinstance(e, A.TupleLit) and self.at_op("="):
            return self.parse_tuple_assign(e, tok)
        if self.at_op("=") or any(self.at_op(o) for o in ("+=", "-=", "*=", "/=", "//=", "|=", "&=", "^=", "<<=", ">>=")):
            return self.parse_assign_to(e, tok)
        if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name == "_exit":      # sys.exit(...)
            return A.Raise(None, "SystemExit", e.args[0] if e.args else None, **pos(tok))
        if isinstance(e, A.Call) and isinstance(e.func, A.Field) and e.func.name == "close" and not e.args:
            return A.ExprStmt(A.UnitLit(**pos(tok)), **pos(tok))      # f.close()
        return self.mutator(e) or A.ExprStmt(e, **pos(tok))

    def parse_chain(self, names, tok):
        while self.at_op("="):
            self.next()
            names.append(self.parse_expr())
        value = names.pop()
        literal = value.operand if isinstance(value, A.Unary) else value
        out = []
        if not isinstance(literal, (A.Num, A.FloatLit, A.StrLit, A.BoolLit, A.NoneLit, A.Name)):
            temp = f"_c{tok.line}_{tok.col}"
            out.append(A.Let(temp, False, None, value, **pos(tok)))
            out[0].bare = True
            value = A.Name(temp, **pos(tok))
        for x in names:
            if isinstance(x, (Tok, A.Name)):
                out.append(A.Assign(x.val if isinstance(x, Tok) else x.name, copy.deepcopy(value), **pos(tok)))
                out[-1].rebind = "="
            else:
                name, path = self.target_path(x)
                out.append(A.AssignAt(name, path, copy.deepcopy(value), x, **pos(tok)))
        return out

    def target_path(self, e):
        """(the variable, the path inside it) of `xs[i]`, `p.x`, `grid[i][j]`."""
        path, base = [], e
        while isinstance(base, (A.Index, A.Field, A.Slice)):
            if isinstance(base, A.Field):
                path.insert(0, ("field", base.name))
            elif isinstance(base, A.Index) and len(base.parts) == 1 and base.parts[0][0] == "at":
                path.insert(0, ("at", base.parts[0][1]))
            else:
                self.fail("only one item can be assigned: xs[i] = v")
            base = base.obj
        if not isinstance(base, A.Name):
            self.fail("cannot assign to this expression")
        return base.name, path

    def range_call(self, e):
        """(start, end, step) of `range(n)`, `range(a, b)`, `range(a, b, step)`."""
        if not (isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name == "range" and not e.kwargs
                and 1 <= len(e.args) <= 3):
            return None
        a = e.args
        return ((A.Num(0, line=e.line, col=e.col), a[0], None) if len(a) == 1 else
                (a[0], a[1], a[2] if len(a) == 3 else None))

    def names_of(self, e, close: bool = False) -> tuple:
        """The names of `a, (b, c)`, and the statements that take `b, c` from the second item."""
        items = [e]
        while self.at_op(","):
            self.next()
            if self.at_op("=") or self.at_kw("in"):
                break
            items.append(self.parse_add())
        names, after = [], []
        for x in items:
            if isinstance(x, A.TupleLit):
                temp = f"_n{x.line}_{x.col}"
                inner = [y.name if isinstance(y, A.Name) else self.fail("expected a name") for y in x.items]
                s = A.LetTuple(inner, A.Name(temp, line=x.line, col=x.col), line=x.line, col=x.col)
                s.bare = s.pattern = True
                after.append(s)
                names.append(temp)
            else:
                names.append(x.name if isinstance(x, A.Name) else self.fail("expected a name"))
        return names, after

    def loop_names(self) -> tuple:
        """The variables of a `for`: `x`, `(a, b)`, `i, (a, b)`."""
        e = self.parse_add()
        if isinstance(e, A.TupleLit) and not self.at_op(","):
            self.unparsed, e = e.items[1:], e.items[0]
            items = [e] + self.unparsed
            names, after = [], []
            for x in items:
                n, more = self.names_of(x)
                names += n
                after += more
            return names, after
        return self.names_of(e)

    def loop_else(self, loop):
        """`for ... else`: what runs when the loop was not left by `break`."""
        t = self.peek_past_nl()
        if not (t.kind == "kw" and t.val == "else" and not self.brace):
            return loop
        self.skip_nl()
        self.next()
        els = self.parse_block()
        at = {"line": loop.line, "col": loop.col}
        flag = f"_else{loop.line}_{loop.col}"

        def assign(v):
            s = A.Assign(flag, A.BoolLit(v, **at), **at)
            s.rebind = "="
            return s

        def mark(n):
            if isinstance(n, A.Block):
                for k in range(len(n.stmts) - 1, -1, -1):
                    if isinstance(n.stmts[k], A.Break):
                        n.stmts.insert(k, assign(False))
                    else:
                        mark(n.stmts[k])
            elif isinstance(n, (list, tuple)):
                for x in n:
                    mark(x)
            elif isinstance(n, A.Node) and not isinstance(n, (A.For, A.ForBatch, A.While, A.FnDef)):
                for v in vars(n).values():
                    mark(v)
        mark(loop.body)
        return [assign(True), loop, A.ExprStmt(A.If(A.Name(flag, **at), els, None, **at), **at)]

    def parse_tuple_assign(self, e, tok):
        """`a, b = f(x)`: new names, or variables that get new values (scopes.py decides)."""
        names = e.items if isinstance(e, A.TupleLit) and not self.at_op(",") else [e]
        while self.at_op(","):
            self.next()
            names.append(self.parse_expr())
        if any(isinstance(x, A.TupleLit) for x in names):        # d, (r, c) = ...
            after = []
            for k, x in enumerate(names):
                (names[k],), more = self.names_of(x)
                after += more
            self.expect_op("=")
            value = self.parse_tuple()
            popped = self.pop_call(value)
            s = A.LetTuple(names, popped[0] if popped is not None else value, **pos(tok))
            s.bare = True
            return [s] + ([popped[1]] if popped is not None else []) + after
        self.expect_op("=")
        value = self.parse_tuple()
        if not all(isinstance(x, A.Name) for x in names):        # xs[i], xs[j] = xs[j], xs[i]
            temps = [f"_s{tok.line}_{tok.col}_{k}" for k in range(len(names))]
            out = [A.LetTuple(temps, value, **pos(tok))]
            out[0].bare = True
            for x, t in zip(names, temps):
                name, path = self.target_path(x)
                v = A.Name(t, **pos(tok))
                out.append(A.AssignAt(name, path, v, x, **pos(tok)) if path else A.Assign(name, v, **pos(tok)))
            return out
        popped = self.pop_call(value)
        s = A.LetTuple([x.name for x in names], popped[0] if popped is not None else value, **pos(tok))
        s.bare = True
        return [s, popped[1]] if popped is not None else s

    def parse_tuple(self):
        """An expression, or several separated by commas (a tuple without parentheses)."""
        e = self.parse_expr()
        if not self.at_op(","):
            return e
        items = [e]
        while self.at_op(","):
            self.next()
            items.append(self.parse_expr())
        return A.TupleLit(items, line=e.line, col=e.col)

    def parse_assign_to(self, e, tok):
        """`xs[i] = v`, `p.x = v`, `n += 1`, `d[k] += 1`."""
        name, path = self.target_path(e)
        op = self.next()
        value = self.parse_expr()
        if op.val == "=" and self.at_op("=") and isinstance(value, (A.Name, A.Index, A.Field)):      # xs[0] = xs[1] = 0
            return self.parse_chain([e, value], tok)
        before = []
        if op.val != "=":
            for k, (kind, at) in enumerate(path):      # d[f(x)] += 1 computes f(x) once
                if kind == "at" and not isinstance(at, (A.Name, A.Num, A.StrLit, A.Binary, A.Unary)):
                    temp = f"_i{at.line}_{at.col}"
                    before.append(A.Let(temp, False, None, at, **pos(tok)))
                    before[-1].bare = True
                    path[k] = ("at", A.Name(temp, line=at.line, col=at.col))
                    replace_index(e, at, path[k][1])
            value = A.Binary(op.val[:-1] if op.val[0] in "<>" else op.val[0], e, value, **pos(op))
            value.floor = op.val == "//="
        if not path:
            s = A.Assign(name, value, **pos(tok))
            s.rebind = op.val
            return s
        return before + [A.AssignAt(name, path, value, e, **pos(tok))]

    def pop_call(self, e):
        """(the item, the statement that drops it) for `xs.pop()` / `xs.pop(0)`."""
        if isinstance(e, A.Call) and isinstance(e.func, A.Field) and e.func.name == "popleft" and not e.args:
            e.func.name, e.args = "pop", [A.Num(0, line=e.line, col=e.col)]
        if not (isinstance(e, A.Call) and isinstance(e.func, A.Field) and e.func.name == "pop"
                and isinstance(e.func.obj, (A.Name, A.Index, A.Field)) and not e.kwargs and len(e.args) <= 2):
            return None
        if e.args and not repeatable(e.args[0]):
            return None
        at = {"line": e.line, "col": e.col}
        obj = e.func.obj if isinstance(e.func.obj, A.Name) else self.alias(e.func.obj)
        if obj is None:
            return None
        xs = obj.name
        name = lambda: A.Name(xs, **at)                                      # noqa: E731
        if len(e.args) == 2 or e.args and not (isinstance(e.args[0], A.Num) and e.args[0].value == 0):
            k = e.args[0]                                                    # d.pop(k), d.pop(k, 0), xs.pop(i)
            item = (A.Index(name(), [("at", k)], **at) if len(e.args) == 1 else
                    A.Call(builtin("dict_get", e), [name(), *e.args], [], **at))
            return item, changing(A.Assign(xs, A.Call(A.Field(name(), "_deleted", **at), [copy.deepcopy(k)], [], **at), **at))
        first = bool(e.args)
        item = A.Index(name(), [("at", A.Num(0, **at) if first else A.Unary("-", A.Num(1, **at), **at))], **at)
        rest = (A.Index(name(), [("from", A.Num(1, **at))], **at) if first else
                A.Slice(name(), A.Num(0, **at), A.Unary("-", A.Num(1, **at), **at), **at))
        return item, changing(A.Assign(xs, rest, **at))

    def mutator(self, e):
        """Python's mutating methods as statements: `xs.append(v)` is `xs = push(xs, v)`, done in place."""
        s = self.mutation(e)
        if s is not None:
            changing(s[-1] if isinstance(s, list) else s)
        return s

    def mutation(self, e):
        if not (isinstance(e, A.Call) and isinstance(e.func, A.Field)):
            return None
        at = {"line": e.line, "col": e.col}
        if not isinstance(e.func.obj, A.Name):
            return self.mutator_inside(e, at)
        xs, f, args = e.func.obj.name, e.func.name, e.args
        me = A.Name(xs, **at)

        def call(fn, *a, kw=()):
            return A.Assign(xs, A.Call(builtin(fn, e), list(a), list(kw), **at), **at)
        if f == "append" and len(args) == 1 and not e.kwargs:
            return call("push", me, args[0])
        if f == "extend" and len(args) == 1 and not e.kwargs:
            return A.Assign(xs, A.Binary("+", me, args[0], **at), **at)
        if f == "sort" and not args:
            return call("sorted", me, kw=e.kwargs)
        if f == "reverse" and not args and not e.kwargs:
            return call("reversed", me)
        if e.kwargs:
            return None
        if f == "add" and len(args) == 1:                                  # a set
            return A.AssignAt(xs, [("at", args[0])], A.BoolLit(True, **at), A.Index(me, [("at", args[0])], **at), **at)
        if (f, len(args)) in CHANGES:                       # xs.remove(v): the checker knows what xs is
            return A.Assign(xs, A.Call(A.Field(me, CHANGES[f, len(args)], **at), args, [], **at), **at)
        if f == "setdefault" and len(args) == 2:
            return A.AssignAt(xs, [("at", args[0])], A.Call(builtin("dict_get", e), [me, *args], [], **at),
                              A.Index(copy.deepcopy(me), [("at", args[0])], **at), **at)
        if f in ("pop", "popleft") and (popped := self.pop_call(e)) is not None:
            return popped[1]
        return None

    def mutator_inside(self, e, at):
        """`d[k].append(v)`, `p.items.append(v)`, `d.setdefault(k, []).append(v)`."""
        f, obj, value = e.func.name, e.func.obj, None
        if f in ("pop", "popleft", "insert", "remove", "discard", "clear", "update", "reverse"):
            if (isinstance(obj, A.Call) and isinstance(obj.func, A.Field) and obj.func.name == "setdefault"
                    and len(obj.args) == 2 and repeatable(obj.args[0]) and isinstance(obj.func.obj, A.Name)):
                first = self.mutation(obj)        # d.setdefault(k, set()).update(xs)
                self.before.extend(first if isinstance(first, list) else [changing(first)])
                obj = A.Index(copy.deepcopy(obj.func.obj), [("at", copy.deepcopy(obj.args[0]))], **at)
            me = self.alias(obj)
            return self.mutation(A.Call(A.Field(me, f, **at), e.args, e.kwargs, **at)) if me is not None else None
        if f not in ("append", "extend", "add", "sort") or e.kwargs and f != "sort" or len(e.args) != (f != "sort"):
            return None
        if (isinstance(obj, A.Call) and isinstance(obj.func, A.Field) and obj.func.name == "setdefault"
                and len(obj.args) == 2 and isinstance(obj.func.obj, A.Name)):
            d, (k, default) = obj.func.obj, obj.args
            place = A.Index(d, [("at", k)], **at)
            obj = A.Call(builtin("dict_get", e), [copy.deepcopy(d), copy.deepcopy(k), default], [], **at)
        elif isinstance(obj, (A.Index, A.Field)):
            place = obj
        else:
            return None
        before = []
        name, path = self.target_path(place)
        for k, (kind, i) in enumerate(path):           # d[f(x)].append(v) computes f(x) once
            if kind == "at" and not repeatable(i):
                temp = f"_i{i.line}_{i.col}"
                before.append(A.Let(temp, False, None, i, **at))
                before[-1].bare = True
                new = A.Name(temp, **at)
                path[k] = ("at", new)
                replace_index(place, i, new)
                if isinstance(obj, A.Call):
                    obj.args[1] = new
        if f == "add":
            if isinstance(obj, A.Call):                 # d.setdefault(k, set()).add(x)
                first = copy.deepcopy(place)
                before.append(A.AssignAt(name, self.target_path(first)[1], obj, first, **at))
            path, value = path + [("at", e.args[0])], A.BoolLit(True, **at)
            place = A.Index(place, [("at", e.args[0])], **at)
        elif f == "append":
            value = A.Call(builtin("push", e), [obj, e.args[0]], [], **at)
        elif f == "sort":
            value = A.Call(builtin("sorted", e), [obj], e.kwargs, **at)
        else:
            value = A.Binary("+", obj, e.args[0], **at)
        return before + [A.AssignAt(name, path, value, place, **at)]

    # ---- expressions ----
    def parse_expr(self):
        left = self.parse_or()
        while True:
            t = self.peek_past_nl()
            if not (t.kind == "op" and t.val == "|>"):
                return self.parse_ternary(left)
            self.skip_nl()
            op = self.next()
            self.skip_nl()
            rhs = self.parse_postfix()
            if isinstance(rhs, A.Call):
                left = A.Call(rhs.func, [left] + rhs.args, rhs.kwargs, **pos(op))
            elif isinstance(rhs, (A.Name, A.Field)):
                left = A.Call(rhs, [left], [], **pos(op))
            else:
                self.fail("right side of `|>` must be a function or layer", op)

    def parse_ternary(self, then):
        """`a if c else b` is `if c { a } else { b }`."""
        if not self.at_kw("if"):
            return then
        kw = self.next()
        cond = self.parse_or()
        self.expect_kw("else")
        other = self.parse_expr()
        block = lambda e: A.Block([A.ExprStmt(e, line=e.line, col=e.col)], line=e.line, col=e.col)   # noqa: E731
        return A.If(cond, block(then), block(other), **pos(kw))

    def parse_or(self):
        left = self.parse_and()
        while self.at_kw("or"):
            op = self.next()
            left = A.Binary("or", left, self.parse_and(), **pos(op))
        return left

    def parse_and(self):
        left = self.parse_not()
        while self.at_kw("and"):
            op = self.next()
            left = A.Binary("and", left, self.parse_not(), **pos(op))
        return left

    def parse_not(self):
        if self.at_kw("not"):
            op = self.next()
            return A.Unary("not", self.parse_not(), **pos(op))
        return self.parse_cmp()

    def parse_cmp(self):
        left = self.parse_bits()
        t = self.peek()
        negated = t.kind == "kw" and t.val == "not" and self.peek(1).kind == "kw" and self.peek(1).val == "in"
        if negated or t.kind == "kw" and t.val == "in":
            self.next()
            if negated:
                self.next()
            right = self.parse_bits()
            if isinstance(right, A.TupleLit):
                right = A.ListLit(right.items, line=right.line, col=right.col)
            e = A.Binary("in", left, right, **pos(t))
            return A.Unary("not", e, **pos(t)) if negated else e
        if t.kind == "ident" and t.val == "is":
            self.next()
            neg = self.at_kw("not")
            if neg:
                self.next()
            right = self.parse_add()
            if isinstance(right, A.NoneLit):
                return A.IsNone(left, neg, **pos(t))
            return A.Binary("!=" if neg else "==", left, right, **pos(t))
        if t.kind == "op" and t.val in ("==", "!=") and self.peek(1).kind == "ident" and self.peek(1).val == "None":
            self.next()
            self.next()
            return A.IsNone(left, t.val == "!=", **pos(t))
        if t.kind == "op" and t.val in CMP_OPS:
            self.next()
            mid = self.parse_bits()
            left = A.Binary(t.val, left, mid, **pos(t))
            while self.peek().kind == "op" and self.peek().val in CMP_OPS:      # 0 <= i < n
                t2 = self.next()
                if not repeatable(mid):
                    self.fail("the middle of a chained comparison must be a variable or a number: name it first", t2)
                right = self.parse_bits()
                left = A.Binary("and", left, A.Binary(t2.val, copy.deepcopy(mid), right, **pos(t2)), **pos(t2))
                mid = right
        return left

    BITS = (("|",), ("^",), ("&",), ("<<", ">>"))

    def parse_bits(self, level: int = 0):
        """`a | b`, `^`, `&`, `<<`: the operators between comparisons and sums."""
        if level == len(self.BITS):
            return self.parse_add()
        left = self.parse_bits(level + 1)
        while any(self.at_op(o) for o in self.BITS[level]):
            op = self.next()
            left = A.Binary(op.val, left, self.parse_bits(level + 1), **pos(op))
        return left

    def parse_add(self):
        left = self.parse_mul()
        while self.at_op("+") or self.at_op("-"):
            op = self.next()
            left = A.Binary(op.val, left, self.parse_mul(), **pos(op))
        return left

    def parse_mul(self):
        left = self.parse_unary()
        while any(self.at_op(o) for o in ("*", "/", "//", "%", "@")):
            op = self.next()
            floor = op.val == "//"
            right = self.parse_unary()
            if op.val == "%" and isinstance(left, A.StrLit) and (text := pylib.percent(left, right)) is not None:
                left = text                        # "%d of %s" % (n, name)
                continue
            left = A.Binary("/" if floor else op.val, left, right, **pos(op))
            left.floor = floor
        return left

    def parse_unary(self):
        if self.at_op("-"):
            op = self.next()
            return A.Unary("-", self.parse_unary(), **pos(op))
        e = self.parse_postfix()
        if self.at_op("**"):                       # binds tighter than a sign on its left: -x ** 2 is -(x ** 2)
            op = self.next()
            return A.Binary("**", e, self.parse_unary(), **pos(op))
        return e

    def parse_postfix(self):
        e = self.parse_primary()
        while True:
            if self.at_op("("):
                lp = self.next()
                args, kwargs = [], []
                while not self.at_op(")"):
                    if self.peek().kind == "ident" and self.at_op("=", 1):
                        key = self.next().val
                        self.next()
                        v = self.parse_expr()
                        kwargs.append((key, as_lambda(v) if key == "key" else v))
                    elif self.at_op("*") and isinstance(e, A.Name) and e.name in ("print", "zip", "max", "min"):
                        star = self.next()
                        args.append(A.Unary("*", self.parse_expr(), **pos(star)))
                    else:
                        if kwargs:
                            self.fail("positional argument after keyword argument")
                        args.append(self.parse_expr())
                        if self.at_kw("for") and len(args) == 1:       # sum(x * x for x in xs)
                            args[0] = self.parse_comp(args[0], lp, ")")
                            self.i -= 1
                    if not self.at_op(")"):
                        self.expect_op(",")
                self.expect_op(")")
                e = pylib.call(python_call(A.Call(e, args, kwargs, line=e.line, col=e.col)))
            elif self.at_op("."):
                self.next()
                if self.peek().kind in ("int", "float"):
                    self.fail("expected a field name", fix="tuples have no `.0`: destructure with `let (a, b) = t`")
                name = self.next() if self.peek().kind == "kw" else self.expect_ident("a field name")
                if isinstance(e, A.Name) and e.name in self.modules:      # math.sqrt(x), math.pi
                    mod = self.modules[e.name]
                    e = self.module_item(mod, name.val, name)
                    continue
                e = A.Field(e, name.val, line=e.line, col=e.col)
            elif self.at_op("?"):
                q = self.next()
                e = A.Try(e, **pos(q))
            elif self.at_op("["):
                lb = self.next()
                parts = []
                while True:
                    if self.at_op(".."):
                        self.next()
                        parts.append(("all",))
                    elif self.at_op(":"):            # Python spelling: `:` or `:b`
                        c = self.next()
                        if self.at_op(":") and self.at_op("-", 1) and self.peek(2).val == "1":     # xs[::-1]
                            for _ in range(3):
                                self.next()
                            parts.append(("reverse",))
                            break
                        if self.at_op(",") or self.at_op("]"):
                            parts.append(("all",))
                        else:
                            parts.append(("range", A.Num(0, **pos(c)), self.parse_add()))
                    else:
                        start = self.parse_cmp()                      # x[y == 1]: the rows where that is true
                        if self.at_op(".."):
                            self.next()
                            parts.append(("range", start, self.parse_add()))
                        elif self.at_op(":"):          # Python spelling: `a:b` or `a:`
                            self.next()
                            if self.at_op(",") or self.at_op("]"):
                                parts.append(("from", start))
                            else:
                                parts.append(("range", start, self.parse_add()))
                        else:
                            parts.append(("at", start))
                    if not self.at_op(","):
                        break
                    self.next()
                self.expect_op("]", fix="x[a..b] (rows a..b-1), x[.., i] (index i of dim 1), x[.., a..b]")
                if parts == [("reverse",)]:
                    e = A.Call(builtin("reversed", lb), [e], [], **pos(lb))
                elif len(parts) == 1 and parts[0][0] == "range":
                    e = A.Slice(e, parts[0][1], parts[0][2], **pos(lb))
                else:
                    e = A.Index(e, parts, **pos(lb))
            else:
                return e

    def module_item(self, mod: str, attr: str, tok):
        at = {"line": tok.line, "col": tok.col}
        if mod == "copy" and self.nn and attr in ("deepcopy", "copy"):
            return A.Name("deepcopy", **at)
        if self.nn and mod == "torch" and attr in ("nn", "optim") and attr in self.modules:
            return A.Name(attr, **at)
        if self.nn and mod == "torch.nn":
            if attr == "functional":
                return A.Name("F", **at)
            if attr not in nnstyle.NN:
                nnstyle.odd(A.Name(attr, **at), f"`nn.{attr}`")
            return A.Name("nn." + attr, **at)
        if self.nn and mod == "torch.optim":
            if attr not in nnstyle.OPTIMS:
                nnstyle.odd(A.Name(attr, **at), f"`optim.{attr}`")
            return A.Name(nnstyle.OPTIMS[attr], **at)
        if mod.split(".")[0] == "torch" and self.model:             # torch.cat(...), F.relu(...) beside an Aleron model
            name = {"cat": "concat", "mse_loss": "mse", "float32": "f32", "int64": "i64", "long": "i64", "float": "f32", "manual_seed": "_nothing"}.get(attr, attr)
            return A.Name(name, line=tok.line, col=tok.col)
        known = pylib.MODULES.get(mod)
        item = known.get(attr) if known is not None else None
        if item is None:
            raise AleronError(Diag("E0001", f"Aleron has no `{mod}.{attr}`", tok.line, tok.col, fix=(
                f"it has {mod}." + ", ".join(known) if known else "write it out; Python code is called through "
                'extern "lib.py" { ... }, only if the task needs that module')))
        return pylib.item(item, {"line": tok.line, "col": tok.col})

    def parse_interpolation(self, tok: Tok):
        """`"a{x}b"` is `"a" + str(x) + "b"`."""
        node = None
        for part in tok.val:
            if part[0] == "text":
                if not part[1]:
                    continue
                e = A.StrLit(part[1], **pos(tok))
            else:
                src, off = part[1], part[2]
                at = Tok("op", "{", tok.line, tok.col + off - 1)
                if not src.strip():
                    self.fail("empty `{}` in a string: put an expression inside, or write `{{}}` for literal braces", at)
                spec, fmt = top_level_colon(src), None
                if spec is not None:
                    src, fmt = src[:spec], src[spec + 1:].strip()
                    if not FORMAT_SPEC.fullmatch(re.sub(r"\{[^{}]+\}", "9", fmt)):
                        self.fail(f"unknown format `{fmt}` in `{{...}}`", at,
                                  fix="{x:.3f}, {p:.1%}, {n:>8}, {n:<8}, {n:05} (Floats print with 6 significant "
                                      "digits by default)")
                quoted = src.rstrip().endswith("!r")
                if quoted or src.rstrip().endswith("!s"):
                    src = src.rstrip()[:-2]
                sub = lex(src, True)
                for t in sub:
                    t.line, t.col = tok.line, tok.col + off + t.col - 1
                p = Parser(sub)
                p.model, p.nn, p.modules, p.names = self.model, self.nn, self.modules, self.names
                if self.nn:
                    plain_model(sub)
                x = p.parse_expr()
                p.skip_nl()
                if p.peek().kind != "eof":
                    p.fail("one expression per `{...}` in a string")
                if quoted:
                    x = A.Call(builtin("repr", at), [x], [], **pos(at))
                if fmt is not None and "{" in fmt:
                    width = lex(f'"{fmt}"', True)[0]
                    width.line, width.col = at.line, at.col
                    width = self.parse_interpolation(width)
                else:
                    width = A.StrLit(fmt, **pos(at))
                e = (A.Call(builtin("str", at), [x], [], **pos(at)) if fmt is None else
                     A.Call(builtin("format", at), [x, width], [], **pos(at)))
            node = e if node is None else A.Binary("+", node, e, **pos(tok))
        return node if node is not None else A.StrLit("", **pos(tok))

    def parse_primary(self):
        tok = self.peek()
        if tok.kind == "int":
            self.next()
            return A.Num(int(tok.val), **pos(tok))
        if tok.kind == "float":
            self.next()
            return A.FloatLit(float(tok.val), tok.val, **pos(tok))
        if tok.kind in ("str", "fstr"):
            self.next()
            e = A.StrLit(tok.val, **pos(tok)) if tok.kind == "str" else self.parse_interpolation(tok)
            while self.peek().kind in ("str", "fstr"):       # "a" "b" is "ab"
                t = self.next()
                more = A.StrLit(t.val, **pos(t)) if t.kind == "str" else self.parse_interpolation(t)
                e = A.Binary("+", e, more, **pos(t))
            return e
        if self.at_kw("true") or self.at_kw("false"):
            self.next()
            return A.BoolLit(tok.val == "true", **pos(tok))
        if tok.kind == "ident" and tok.val == "lambda" and self.peek(1).kind == "ident" and self.at_op(":", 2):
            self.next()
            var = self.next().val
            self.next()
            return A.Lambda(var, self.parse_expr(), **pos(tok))
        if tok.kind == "ident" and tok.val == "lambda" and self.at_op(":", 1):      # defaultdict(lambda: 0)
            self.next()
            self.next()
            return A.Lambda(None, self.parse_expr(), **pos(tok))
        if tok.kind == "ident" and tok.val == "None":
            self.next()
            return A.NoneLit(**pos(tok))
        if tok.kind == "ident":
            self.next()
            if tok.val in self.names:
                return self.module_item(*self.names[tok.val], tok)
            return A.Name(tok.val, **pos(tok))
        if self.at_op("{"):
            return self.parse_dict()
        if self.at_op("("):
            self.next()
            if self.at_op(")"):
                self.next()
                return A.UnitLit(**pos(tok))
            e = self.parse_expr()
            if self.at_kw("for"):                # a generator is the list of what it gives
                return self.parse_comp(e, tok, ")")
            if self.at_op(","):
                items = [e]
                while self.at_op(","):
                    self.next()
                    if self.at_op(")"):
                        break
                    items.append(self.parse_expr())
                self.expect_op(")")
                return A.TupleLit(items, **pos(tok))
            self.expect_op(")")
            return e
        if self.at_op("["):
            self.next()
            items = []
            while not self.at_op("]"):
                items.append(self.parse_expr())
                if self.at_kw("for") and len(items) == 1:
                    return self.parse_comp(items[0], tok)
                if not self.at_op("]"):
                    self.expect_op(",")
            self.expect_op("]")
            return A.ListLit(items, **pos(tok))
        if self.at_kw("if"):
            return self.parse_if()
        if self.at_kw("match"):
            return self.parse_match()
        self.fail("expected an expression")

    def parse_dict(self):
        """`{}`, `{k: v, ...}`, `{k: v for x in xs}`."""
        tok = self.next()
        self.skip_nl()
        pairs, is_set = [], False       # a set is a Dict whose values are true
        while not self.at_op("}"):
            k = self.parse_expr()
            if not pairs and (self.at_op(",") or self.at_op("}") or self.at_kw("for")):
                is_set = True
            if is_set:
                pairs.append(A.TupleLit([k, A.BoolLit(True, line=k.line, col=k.col)], line=k.line, col=k.col))
            else:
                self.expect_op(":", fix='{"a": 1, "b": 2}')
                self.skip_nl()
                pairs.append(A.TupleLit([k, self.parse_expr()], line=k.line, col=k.col))
            if self.at_kw("for") and len(pairs) == 1:
                return A.Call(builtin("dict", tok), [self.parse_comp(pairs[0], tok, "}")], [], **pos(tok))
            self.skip_nl()
            if not self.at_op("}"):
                self.expect_op(",")
                self.skip_nl()
        self.next()
        if not pairs:
            return A.Call(builtin("dict_new", tok), [], [], **pos(tok))
        return A.Call(builtin("dict", tok), [A.ListLit(pairs, **pos(tok))], [], **pos(tok))

    def parse_comp(self, elt, tok, close="]"):
        self.next()
        names, after = self.loop_names()
        self.expect_kw("in")
        start, end, cond = self.parse_add(), None, None
        step = None
        if isinstance(start, A.TupleLit):
            start = A.ListLit(start.items, line=start.line, col=start.col)
        if (r := self.range_call(start)) is not None:
            start, end, step = r
        elif self.at_op(".."):
            self.next()
            end = self.parse_add()
        while self.at_kw("if"):
            op = self.next()
            c = self.parse_or()
            cond = c if cond is None else A.Binary("and", cond, c, **pos(op))
        flat = self.at_kw("for")
        if flat:                             # [x for row in grid for x in row]
            elt = self.parse_comp(elt, self.peek(), close)
        else:
            self.expect_op(close)
        for s in after:                      # [a for i, (a, b) in xs]: a is the first item of the second name
            for k, n in enumerate(s.names):
                for x in pylib.nodes([elt, cond]):
                    if isinstance(x, A.Name) and x.name == n:
                        at = {"line": x.line, "col": x.col}
                        pylib.become(x, A.Index(A.Name(s.value.name, **at), [("at", A.Num(k, **at))], **at))
        return A.ListComp(elt, names[0], start, end, cond, names if len(names) > 1 else None, step, flat, **pos(tok))

    def parse_if(self):
        kw = self.next() if self.peek().kind == "ident" and self.peek().val == "elif" else self.expect_kw("if")
        cond = self.parse_expr()
        then = self.parse_block()
        els = None
        t = self.peek_past_nl()
        if t.kind == "ident" and t.val == "elif":      # Python's spelling of `else if`
            self.skip_nl()
            els = self.parse_if()
        elif t.kind == "kw" and t.val == "else":
            self.skip_nl()
            self.next()
            els = self.parse_if() if self.at_kw("if") else self.parse_block()
        return A.If(cond, then, els, **pos(kw))

    def parse_match(self):
        kw = self.expect_kw("match")
        subject = self.parse_expr()
        self.expect_op("{")
        arms = []
        while True:
            while self.at_nl() or self.at_op(","):
                self.next()
            if self.at_op("}"):
                self.next()
                break
            if self.peek().kind == "ident" and self.peek().val == "case" and self.peek(1).kind in ("ident", "str", "int"):
                self.next()                       # Python's `case ok(v):`
            if self.peek().kind in ("str", "int"):
                arms.append((self.parse_primary(), self.parse_arm_body(ptok=self.peek())))
                continue
            ptok = self.expect_ident("a pattern: ok(x), err(e), an enum variant, a literal or _")
            bind, binds, unpack = None, None, None
            if ptok.val in ("ok", "err"):
                self.expect_op("(", fix=f"{ptok.val}(name) => ...")
                if self.at_op("("):               # ok((a, b)): the items of a tuple
                    self.next()
                    unpack = [self.expect_ident("a binding name").val]
                    while self.at_op(","):
                        self.next()
                        unpack.append(self.expect_ident("a binding name").val)
                    self.expect_op(")")
                    bind = f"_m{ptok.line}_{ptok.col}"
                else:
                    bind = self.expect_ident("a binding name").val
                self.expect_op(")")
            elif ptok.val != "_":                 # an enum variant: `Circle(r)`, `Rect(w, h)`, `Empty`
                binds = []
                if self.at_op("("):
                    self.next()
                    while not self.at_op(")"):
                        binds.append(self.expect_ident("a binding name (or _)").val)
                        if not self.at_op(")"):
                            self.expect_op(",")
                    self.expect_op(")")
            body = self.parse_arm_body(ptok)
            if unpack:
                first = A.LetTuple(unpack, A.Name(bind, **pos(ptok)), **pos(ptok))
                first.bare = first.pattern = True
                if not isinstance(body, A.Block):
                    body = A.Block([A.ExprStmt(body, line=body.line, col=body.col)], **pos(ptok))
                body.stmts.insert(0, first)
            arms.append(A.Arm(ptok.val, bind, body, binds, **pos(ptok)))
        if any(isinstance(a, tuple) for a in arms):
            return self.match_literals(subject, arms, kw)
        return A.Match(subject, arms, **pos(kw))

    def parse_arm_body(self, ptok):
        if not self.at_op("{") and not self.at_op(":"):      # `ok(v):` and an indented block, or `ok(v) => ...`
            self.expect_op("=>")
        if self.at_op("{"):
            return self.parse_block()
        if self.at_op(":"):                  # an expression, or one statement: `err(e) => errors.append(e)`
            self.next()
        s = self.parse_stmt()
        return s.expr if isinstance(s, A.ExprStmt) else A.Block(s if isinstance(s, list) else [s], **pos(ptok))

    def match_literals(self, subject, arms, kw):
        """`match x: "a": ...  "b": ...  _: ...` is an if / elif / else."""
        if not repeatable(subject):
            self.fail("`match` on literals needs a variable: name the value first", kw)
        out = None
        for a in reversed(arms):
            body = a[1] if isinstance(a, tuple) else a.body
            if not isinstance(body, A.Block):
                body = A.Block([A.ExprStmt(body, line=body.line, col=body.col)], line=body.line, col=body.col)
            if isinstance(a, tuple):
                at = {"line": a[0].line, "col": a[0].col}
                out = A.If(A.Binary("==", copy.deepcopy(subject), a[0], **at), body, out, **at)
            elif a.kind == "_":
                out = body
            else:
                self.fail("patterns of one `match` are all literals, or none", kw)
        return out


# a method that changes its variable -> the method that gives the changed value (checker.METHODS)
CHANGES = {("discard", 1): "_without", ("remove", 1): "_without", ("insert", 2): "_inserted", ("update", 1): "_updated",
           ("clear", 0): "_cleared"}


def changing(s):
    """The statement changes the value its variable has, not which value the variable has."""
    s.mutates = True
    return s


def rename_file(body, name: str, new: str) -> None:
    todo = [body]
    while todo:
        x = todo.pop()
        if isinstance(x, (list, tuple)):
            todo.extend(x)
        elif isinstance(x, A.Node):
            if isinstance(x, (A.Name, A.Assign)) and x.name == name:
                x.name = new
            todo.extend(vars(x).values())


def literal(e, consts: set) -> bool:
    """A constant expression: literals, constants above, and arithmetic on them."""
    if isinstance(e, A.Unary):
        return e.op == "-" and literal(e.operand, consts)
    if isinstance(e, A.Binary):
        return (e.op in ("+", "-", "*", "%") or getattr(e, "floor", False)) and literal(e.left, consts) and literal(e.right, consts)
    return isinstance(e, (A.Num, A.FloatLit, A.StrLit, A.BoolLit)) or isinstance(e, A.Name) and e.name in consts


def starts_main(s) -> bool:
    """`main()`, or `if __name__ == "__main__": main()`."""
    e = getattr(s, "expr", None)
    if isinstance(e, A.If) and isinstance(e.cond, A.Binary) and isinstance(e.cond.left, A.Name) \
            and e.cond.left.name == "__name__" and e.els is None and len(e.then.stmts) == 1:
        e = getattr(e.then.stmts[0], "expr", None)
    return isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name == "main" and not e.args


def rename_main(items: list, main: list) -> None:
    for it in items:
        if isinstance(it, A.FnDef) and it.name == "main":
            it.name = "main_"
    todo = [items, main]
    while todo:
        x = todo.pop()
        if isinstance(x, (list, tuple)):
            todo.extend(x)
        elif isinstance(x, A.Node):
            if isinstance(x, A.Call) and isinstance(x.func, A.Name) and x.func.name == "main":
                x.func.name = "main_"
            todo.extend(vars(x).values())
    for k, s in enumerate(main):          # if __name__ == "__main__": ...  always runs
        e = getattr(s, "expr", None)
        if isinstance(e, A.If) and isinstance(e.cond, A.Binary) and isinstance(e.cond.left, A.Name) \
                and e.cond.left.name == "__name__":
            main[k:k + 1] = e.then.stmts


def as_lambda(e):
    """`key=d.get`, `key=len`, `key=str.lower` as a lambda."""
    at = {"line": e.line, "col": e.col}
    x = A.Name("_k", **at)
    if isinstance(e, A.Field) and e.name == "get":
        return A.Lambda("_k", A.Index(e.obj, [("at", x)], **at), **at)
    if isinstance(e, A.Field) and isinstance(e.obj, A.Name) and e.obj.name == "str":
        return A.Lambda("_k", A.Call(A.Field(x, e.name, **at), [], [], **at), **at)
    if isinstance(e, A.Name):
        return A.Lambda("_k", A.Call(e, [x], [], **at), **at)
    return e


def python_call(e: A.Call) -> A.Call:
    """Calls that Python spells with something this language does not have."""
    if not isinstance(e.func, A.Name):
        return e
    at = {"line": e.line, "col": e.col}
    n, kw = e.func.name, dict(e.kwargs)
    if n in ("zip", "max", "min") and len(e.args) == 1 and isinstance(e.args[0], A.Unary) and e.args[0].op == "*":
        return A.Call(builtin("zip_star", e) if n == "zip" else e.func, [e.args[0].operand], e.kwargs, **at)
    if n == "print" and ("end" in kw or "file" in kw or "flush" in kw):
        kw.pop("flush", None)
        end, file = kw.pop("end", A.StrLit("\n", **at)), kw.pop("file", None)
        if isinstance(end, A.StrLit) and end.value == "\n" and file is None:
            return python_call(A.Call(e.func, e.args, list(kw.items()), **at))
        text = python_call(A.Call(e.func, e.args, [("sep", A.StrLit(" ", **at)), *[x for x in kw.items() if x[0] != "sep"],
                                                   *[x for x in kw.items() if x[0] == "sep"]], **at))
        text = A.Binary("+", text.args[0], end, **at) if text.args else end
        if file is not None and not (isinstance(file, A.Name) and file.name == "_stderr"):      # print(x, file=f)
            return A.Call(A.Field(file, "write", **at), [text], [], **at)
        return A.Call(builtin("print_text" if file is None else "print_error", e), [text], [], **at)
    if n == "print" and ("sep" in kw or any(isinstance(a, A.Unary) and a.op == "*" for a in e.args)):
        sep, out = kw.pop("sep", A.StrLit(" ", **at)), None
        for a in e.args:
            if isinstance(a, A.Unary) and a.op == "*":          # print(*xs) is print(" ".join(str(x) for x in xs))
                x = A.Call(builtin("str", e), [A.Name("_a", **at)], [], **at)
                a = A.Call(builtin("str_join", e), [A.ListComp(x, "_a", a.operand, None, None, **at), sep], [], **at)
            else:
                a = A.Call(builtin("str", e), [a], [], **at)
            out = a if out is None else A.Binary("+", A.Binary("+", out, sep, **at), a, **at)
        return A.Call(e.func, [out] if out is not None else [], list(kw.items()), **at)
    if n == "set" and len(e.args) < 2 and not kw:               # a set is a Dict whose values are true
        if not e.args:
            return A.Call(builtin("dict_new", e), [], [], **at)
        x = e.args[0]
        pair = lambda k: A.TupleLit([k, A.BoolLit(True, **at)], **at)             # noqa: E731
        if isinstance(x, A.ListComp) and not x.flat:
            x.elt = pair(x.elt)
        else:
            x = A.ListComp(pair(A.Name("_x", **at)), "_x", x, None, None, **at)
        return A.Call(builtin("dict", e), [x], [], **at)
    return e


def builtin(name: str, at) -> A.Name:
    """The name of a builtin function, also where the program has a variable of that name."""
    n = A.Name(name, line=at.line, col=at.col)
    n.builtin = True
    return n


def repeatable(e) -> bool:
    """Can the expression be computed twice with the same result, cheaply?"""
    if isinstance(e, A.Binary):
        return repeatable(e.left) and repeatable(e.right)
    if isinstance(e, A.Unary):
        return repeatable(e.operand)
    if isinstance(e, A.Field):
        return repeatable(e.obj)
    if isinstance(e, A.Index):
        return repeatable(e.obj) and all(p[0] == "at" and repeatable(p[1]) for p in e.parts)
    if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.name in ("len", "abs", "int", "float", "parse_int"):
        return all(repeatable(a) for a in e.args)
    return isinstance(e, (A.Name, A.Num, A.FloatLit, A.StrLit))


def replace_index(e, old, new) -> None:
    """In the place `e` (`d[f(x)]`), use `new` for the index `old`."""
    while isinstance(e, (A.Index, A.Field)):
        if isinstance(e, A.Index) and e.parts[0][1] is old:
            e.parts = [("at", new)]
        e = e.obj


def plain_model(toks: list[Tok]) -> None:
    """`model = nn.Sequential(...)`: a name like any other."""
    for t, k in zip(toks, toks[1:]):
        if t.kind == "kw" and t.val == "model" and k.kind != "ident":
            t.kind = "ident"


def given(toks: list[Tok]) -> set:
    """The names that the program itself gives a meaning."""
    return {t.val for p, t, k in zip([None, *toks], toks, toks[1:]) if t.kind == "ident" and (
        k.kind == "op" and k.val in ("=", ",", ":") or p is not None and p.kind == "kw" and p.val in ("fn", "for", "struct", "model", "let", "var"))}


def calls(toks: list[Tok]) -> set:
    """What comes right before a `(` or a `.`."""
    return {(t.val, k.val) for t, k in zip(toks, toks[1:]) if t.kind == "ident" and k.kind == "op"}


def parse(toks: list[Tok]) -> A.Program:
    return Parser(toks).parse_program()


def top_level_colon(src: str) -> int | None:
    """Position of a `:` outside brackets (a format spec like `{x:.3f}`); `x[:, 1]` is a slice."""
    depth, quoted = 0, ""
    for i, ch in enumerate(src):
        if ch in "\"'" and quoted in ("", ch):
            quoted = "" if quoted else ch
        if quoted:
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == ":" and depth == 0:
            return i
    return None
