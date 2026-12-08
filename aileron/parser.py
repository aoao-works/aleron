"""Recursive-descent parser. The pipe `x |> f(a)` is desugared to `f(x, a)` here."""
from __future__ import annotations

from . import ast as A
from .ast import pos
from .diagnostics import Diag, AileronError
from .lexer import Tok, describe, lex

CMP_OPS = ("==", "!=", "<", "<=", ">", ">=")


class Parser:
    def __init__(self, toks: list[Tok]):
        self.t = toks
        self.i = 0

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
        raise AileronError(Diag("E0001", f"{msg}, found {describe(tok)}", tok.line, tok.col, fix=fix))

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
        items = []
        self.skip_nl()
        while self.peek().kind != "eof":
            if self.at_kw("model"):
                m = self.parse_model()
                items.append(m)
                items.extend(m.methods)
            elif self.at_kw("fn"):
                items.append(self.parse_fn())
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
                    self.fail('expected a file path after `use`: use "lib.ail"')
                self.next()
                items.append(A.Use(t.val, line=kw.line, col=kw.col))
            else:
                self.fail("expected `fn`, `model`, `api`, `extern`, `const` or `use` at top level")
            self.skip_nl()
        return A.Program(items, line=1, col=1)

    # ---- model ----
    def parse_model(self) -> A.ModelDef:
        kw = self.expect_kw("model")
        name = self.expect_ident("a model name").val
        params = self.parse_params() if self.at_op("(") else []
        self.expect_op("{")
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
                    raise AileronError(Diag("E0001", f"`{fn.name}` is inside model `{name}`, so it takes `self` first",
                                         fn.line, fn.col, fix=f"fn {fn.name}(self, ...) {{ ... }}"))
                fn.name = f"{name}.{fn.name}"
                methods.append(fn)
                continue
            ftok = self.expect_ident("a field name")
            self.expect_op(":")
            ktok = self.expect_ident("a layer (Linear, Conv2d, ...) or model name")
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
            fields.append(A.ModelField(ftok.val, ktok.val, args, kwargs, arrow, parens, **pos(ftok)))
        return A.ModelDef(name, fields, params, methods, **pos(kw))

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
        tok = self.expect_ident("a type")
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
                args.append(self.parse_type())
            self.expect_op("]")
        return A.TypeName(tok.val, args, **pos(tok))

    def parse_dim(self):
        left = self.parse_dim_term()
        while self.at_op("+") or self.at_op("-"):
            op = self.next()
            left = A.DBin(op.val, left, self.parse_dim_term(), **pos(op))
        return left

    def parse_dim_term(self):
        left = self.parse_dim_atom()
        while self.at_op("*") or self.at_op("/"):
            op = self.next()
            left = A.DBin(op.val, left, self.parse_dim_atom(), **pos(op))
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
            if optional_types and (self.at_op(",") or self.at_op(")")):
                params.append(A.Param(ptok.val, None, **pos(ptok)))     # untyped: checked per call
            else:
                self.expect_op(":", fix=f"{ptok.val}: Type")
                params.append(A.Param(ptok.val, self.parse_type(), **pos(ptok)))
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
        body = self.parse_block()
        return A.FnDef(name, params, ret, effects, body, **pos(kw))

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
        lb = self.expect_op("{")
        stmts = []
        self.skip_nl()
        while not self.at_op("}"):
            stmts.append(self.parse_stmt())
            if self.at_op("}"):
                break
            if not self.at_nl():
                self.fail("expected newline or `}` after statement")
            self.skip_nl()
        self.expect_op("}")
        return A.Block(stmts, **pos(lb))

    def parse_stmt(self):
        tok = self.peek()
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
            return A.Let(name, tok.val == "var", ty, self.parse_expr(), **pos(tok))
        if self.at_kw("for"):
            self.next()
            if self.at_op("("):
                self.next()
                names = [self.expect_ident("a variable name").val]
                while self.at_op(","):
                    self.next()
                    names.append(self.expect_ident("a variable name").val)
                self.expect_op(")")
            else:
                names = [self.expect_ident("a loop variable").val]
            var = names[0]
            self.expect_kw("in")
            nxt = self.peek()
            if nxt.kind == "ident" and nxt.val == "batches" and self.at_op("(", 1):
                call = self.parse_add()
                return A.ForBatch(names, call, self.parse_block(), **pos(tok))
            if len(names) > 1:
                self.fail("a range loop has one variable; several only with `batches`",
                          fix="for (xb, yb) in batches((x, y), size=32, seed=e) { ... }")
            if self.at_op("["):
                return A.For(var, self.parse_add(), None, self.parse_block(), **pos(tok))
            start = self.parse_add()
            if not self.at_op(".."):          # for acc in history { ... }: the items of a List
                return A.For(var, start, None, self.parse_block(), **pos(tok))
            self.expect_op("..", fix="for i in 0..n { ... }  or  for lr in [0.1, 0.01] { ... }")
            end = self.parse_add()
            return A.For(var, start, end, self.parse_block(), **pos(tok))
        if self.at_kw("break"):
            self.next()
            return A.Break(**pos(tok))
        if self.at_kw("return"):
            self.next()
            if self.at_nl() or self.at_op("}"):
                return A.Return(None, **pos(tok))
            return A.Return(self.parse_expr(), **pos(tok))
        if tok.kind == "ident" and self.at_op("=", 1):
            self.next()
            self.next()
            return A.Assign(tok.val, self.parse_expr(), **pos(tok))
        return A.ExprStmt(self.parse_expr(), **pos(tok))

    # ---- expressions ----
    def parse_expr(self):
        left = self.parse_or()
        while True:
            t = self.peek_past_nl()
            if not (t.kind == "op" and t.val == "|>"):
                return left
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
        left = self.parse_add()
        t = self.peek()
        if t.kind == "op" and t.val in CMP_OPS:
            self.next()
            left = A.Binary(t.val, left, self.parse_add(), **pos(t))
            t2 = self.peek()
            if t2.kind == "op" and t2.val in CMP_OPS:
                self.fail("comparisons cannot be chained; use `and`", t2)
        return left

    def parse_add(self):
        left = self.parse_mul()
        while self.at_op("+") or self.at_op("-"):
            op = self.next()
            left = A.Binary(op.val, left, self.parse_mul(), **pos(op))
        return left

    def parse_mul(self):
        left = self.parse_unary()
        while any(self.at_op(o) for o in ("*", "/", "%", "@")):
            op = self.next()
            left = A.Binary(op.val, left, self.parse_unary(), **pos(op))
        return left

    def parse_unary(self):
        if self.at_op("-"):
            op = self.next()
            return A.Unary("-", self.parse_unary(), **pos(op))
        return self.parse_postfix()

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
                        kwargs.append((key, self.parse_expr()))
                    else:
                        if kwargs:
                            self.fail("positional argument after keyword argument")
                        args.append(self.parse_expr())
                    if not self.at_op(")"):
                        self.expect_op(",")
                self.expect_op(")")
                e = A.Call(e, args, kwargs, line=e.line, col=e.col)
            elif self.at_op("."):
                self.next()
                if self.peek().kind in ("int", "float"):
                    self.fail("expected a field name", fix="tuples have no `.0`: destructure with `let (a, b) = t`")
                name = self.expect_ident("a field name")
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
                        if self.at_op(",") or self.at_op("]"):
                            parts.append(("all",))
                        else:
                            parts.append(("range", A.Num(0, **pos(c)), self.parse_add()))
                    else:
                        start = self.parse_add()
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
                if len(parts) == 1 and parts[0][0] == "range":
                    e = A.Slice(e, parts[0][1], parts[0][2], **pos(lb))
                else:
                    e = A.Index(e, parts, **pos(lb))
            else:
                return e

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
                spec = top_level_colon(src)
                if spec is not None:
                    self.fail("format specs are not supported in `{...}`: Floats print with 6 significant digits", at,
                              fix="{" + src[:spec] + "}")
                sub = lex(src)
                for t in sub:
                    t.line, t.col = tok.line, tok.col + off + t.col - 1
                p = Parser(sub)
                x = p.parse_expr()
                p.skip_nl()
                if p.peek().kind != "eof":
                    p.fail("one expression per `{...}` in a string")
                e = A.Call(A.Name("str", **pos(at)), [x], [], **pos(at))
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
        if tok.kind == "str":
            self.next()
            return A.StrLit(tok.val, **pos(tok))
        if tok.kind == "fstr":
            self.next()
            return self.parse_interpolation(tok)
        if self.at_kw("true") or self.at_kw("false"):
            self.next()
            return A.BoolLit(tok.val == "true", **pos(tok))
        if tok.kind == "ident":
            self.next()
            return A.Name(tok.val, **pos(tok))
        if self.at_op("("):
            self.next()
            if self.at_op(")"):
                self.next()
                return A.UnitLit(**pos(tok))
            e = self.parse_expr()
            if self.at_op(","):
                items = [e]
                while self.at_op(","):
                    self.next()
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
                if not self.at_op("]"):
                    self.expect_op(",")
            self.expect_op("]")
            return A.ListLit(items, **pos(tok))
        if self.at_kw("if"):
            return self.parse_if()
        if self.at_kw("match"):
            return self.parse_match()
        self.fail("expected an expression")

    def parse_if(self):
        kw = self.expect_kw("if")
        cond = self.parse_expr()
        then = self.parse_block()
        els = None
        t = self.peek_past_nl()
        if t.kind == "kw" and t.val == "else":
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
            ptok = self.expect_ident("a pattern: ok(x), err(e) or _")
            bind = None
            if ptok.val in ("ok", "err"):
                self.expect_op("(", fix=f"{ptok.val}(name) => ...")
                bind = self.expect_ident("a binding name").val
                self.expect_op(")")
            elif ptok.val != "_":
                self.fail("expected a pattern: ok(x), err(e) or _", ptok)
            self.expect_op("=>")
            body = self.parse_block() if self.at_op("{") else self.parse_expr()
            arms.append(A.Arm(ptok.val, bind, body, **pos(ptok)))
        return A.Match(subject, arms, **pos(kw))


def parse(toks: list[Tok]) -> A.Program:
    return Parser(toks).parse_program()


def top_level_colon(src: str) -> int | None:
    """Position of a `:` outside brackets (a format spec like `{x:.3f}`); `x[:, 1]` is a slice."""
    depth = 0
    for i, ch in enumerate(src):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == ":" and depth == 0:
            return i
    return None
