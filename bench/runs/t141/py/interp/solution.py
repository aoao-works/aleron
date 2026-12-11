import re
import sys

sys.setrecursionlimit(20000)


class Fail(Exception):
    """A runtime failure inside a statement; the statement's line is added later."""

    def __init__(self, msg):
        super().__init__(msg)
        self.msg = msg


class Err(Exception):
    def __init__(self, line, msg):
        super().__init__(msg)
        self.line = line
        self.msg = msg


class Ret(Exception):
    def __init__(self, value):
        super().__init__("return")
        self.value = value


TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|(<=|>=|==|!=|[-+*/%()<>,]))")
KEYWORD = re.compile(r"(print|if|while|def|return|else|end)\b\s*(.*)$")
ASSIGN = re.compile(r"([A-Za-z_]\w*)\s*=(?!=)(.*)$")
DEF = re.compile(r"def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*$")
CMP_OPS = ("<", "<=", ">", ">=", "==", "!=")

FUNCS = {}


def tokenize(s):
    s = s.rstrip()
    toks = []
    pos = 0
    while pos < len(s):
        m = TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise ValueError("bad token in: " + s)
        if m.group(1) is not None:
            toks.append(("num", int(m.group(1))))
        elif m.group(2) is not None:
            w = m.group(2)
            if w in ("and", "or"):
                toks.append((w, w))
            else:
                toks.append(("name", w))
        else:
            toks.append(("op", m.group(3)))
        pos = m.end()
    return toks


class ExprParser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else (None, None)

    def take(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def is_op(self, *values):
        kind, val = self.peek()
        return kind == "op" and val in values

    def expect_op(self, value):
        if not self.is_op(value):
            raise ValueError("expected " + value)
        self.pos += 1

    def parse_or(self):
        left = self.parse_and()
        while self.peek()[0] == "or":
            self.take()
            right = self.parse_and()
            left = ("or", left, right)
        return left

    def parse_and(self):
        left = self.parse_cmp()
        while self.peek()[0] == "and":
            self.take()
            right = self.parse_cmp()
            left = ("and", left, right)
        return left

    def parse_cmp(self):
        left = self.parse_add()
        if self.is_op(*CMP_OPS):
            op = self.take()[1]
            right = self.parse_add()
            left = ("bin", op, left, right)
        return left

    def parse_add(self):
        left = self.parse_mul()
        while self.is_op("+", "-"):
            op = self.take()[1]
            right = self.parse_mul()
            left = ("bin", op, left, right)
        return left

    def parse_mul(self):
        left = self.parse_unary()
        while self.is_op("*", "/", "%"):
            op = self.take()[1]
            right = self.parse_unary()
            left = ("bin", op, left, right)
        return left

    def parse_unary(self):
        if self.is_op("-"):
            self.take()
            return ("neg", self.parse_unary())
        return self.parse_primary()

    def parse_primary(self):
        kind, val = self.peek()
        if kind == "num":
            self.take()
            return ("num", val)
        if kind == "name":
            self.take()
            if self.is_op("("):
                self.take()
                args = []
                if not self.is_op(")"):
                    args.append(self.parse_or())
                    while self.is_op(","):
                        self.take()
                        args.append(self.parse_or())
                self.expect_op(")")
                return ("call", val, args)
            return ("var", val)
        if self.is_op("("):
            self.take()
            e = self.parse_or()
            self.expect_op(")")
            return e
        raise ValueError("unexpected token")


def parse_expr(text):
    p = ExprParser(tokenize(text))
    e = p.parse_or()
    if p.pos != len(p.toks):
        raise ValueError("trailing tokens in: " + text)
    return e


def parse_expr_list(text):
    p = ExprParser(tokenize(text))
    items = [p.parse_or()]
    while p.is_op(","):
        p.take()
        items.append(p.parse_or())
    if p.pos != len(p.toks):
        raise ValueError("trailing tokens in: " + text)
    return items


class Parser:
    def __init__(self, lines):
        self.lines = lines  # list of (lineno, text)
        self.pos = 0

    def block(self, stops):
        stmts = []
        while self.pos < len(self.lines):
            ln, text = self.lines[self.pos]
            if text in stops:
                self.pos += 1
                return stmts, text
            self.pos += 1
            m = KEYWORD.match(text)
            kw = m.group(1) if m else None
            rest = m.group(2) if m else ""
            if kw == "print":
                stmts.append(("print", ln, parse_expr_list(rest)))
            elif kw == "if":
                cond = parse_expr(rest)
                then, term = self.block({"else", "end"})
                els = None
                if term == "else":
                    els, _ = self.block({"end"})
                stmts.append(("if", ln, cond, then, els))
            elif kw == "while":
                cond = parse_expr(rest)
                body, _ = self.block({"end"})
                stmts.append(("while", ln, cond, body))
            elif kw == "def":
                dm = DEF.match(text)
                name = dm.group(1)
                params = [p.strip() for p in dm.group(2).split(",") if p.strip()]
                body, _ = self.block({"end"})
                FUNCS[name] = (ln, params, body)
            elif kw == "return":
                expr = parse_expr(rest) if rest.strip() else None
                stmts.append(("return", ln, expr))
            else:
                am = ASSIGN.match(text)
                if am:
                    stmts.append(("assign", ln, am.group(1), parse_expr(am.group(2))))
                else:
                    stmts.append(("expr", ln, parse_expr(text)))
        return stmts, None


def ev(node, env):
    t = node[0]
    if t == "num":
        return node[1]
    if t == "var":
        if node[1] in env:
            return env[node[1]]
        raise Fail(f"no variable {node[1]}")
    if t == "neg":
        return -ev(node[1], env)
    if t == "and":
        if not ev(node[1], env):
            return 0
        return 1 if ev(node[2], env) else 0
    if t == "or":
        if ev(node[1], env):
            return 1
        return 1 if ev(node[2], env) else 0
    if t == "bin":
        op = node[1]
        x = ev(node[2], env)
        y = ev(node[3], env)
        if op == "+":
            return x + y
        if op == "-":
            return x - y
        if op == "*":
            return x * y
        if op in ("/", "%"):
            if y == 0:
                raise Fail("division by zero")
            return x // y if op == "/" else x % y
        if op == "<":
            return 1 if x < y else 0
        if op == "<=":
            return 1 if x <= y else 0
        if op == ">":
            return 1 if x > y else 0
        if op == ">=":
            return 1 if x >= y else 0
        if op == "==":
            return 1 if x == y else 0
        if op == "!=":
            return 1 if x != y else 0
    if t == "call":
        name, arg_nodes = node[1], node[2]
        if name not in FUNCS:
            raise Fail(f"no function {name}")
        _, params, body = FUNCS[name]
        if len(arg_nodes) != len(params):
            raise Fail(f"{name} takes {len(params)} arguments")
        values = [ev(a, env) for a in arg_nodes]
        local = dict(zip(params, values))
        try:
            exec_block(body, local)
        except Ret as r:
            return r.value
        return 0
    raise Fail("bad expression")


OUT = []


def exec_block(stmts, env):
    for st in stmts:
        exec_stmt(st, env)


def exec_stmt(st, env):
    kind, line = st[0], st[1]
    try:
        if kind == "assign":
            env[st[2]] = ev(st[3], env)
        elif kind == "print":
            vals = [ev(e, env) for e in st[2]]
            OUT.append(" ".join(str(v) for v in vals))
        elif kind == "if":
            if ev(st[2], env):
                exec_block(st[3], env)
            elif st[4] is not None:
                exec_block(st[4], env)
        elif kind == "while":
            while ev(st[2], env):
                exec_block(st[3], env)
        elif kind == "return":
            value = ev(st[2], env) if st[2] is not None else 0
            raise Ret(value)
        elif kind == "expr":
            ev(st[2], env)
    except Fail as f:
        raise Err(line, f.msg)


def main():
    with open("program.txt", encoding="utf-8") as f:
        raw_lines = f.read().split("\n")
    lines = []
    for lineno, raw in enumerate(raw_lines, 1):
        text = raw.strip()
        if text == "" or text.startswith("#"):
            continue
        lines.append((lineno, text))

    parser = Parser(lines)
    stmts, _ = parser.block(set())

    try:
        exec_block(stmts, {})
    except Err as e:
        OUT.append(f"line {e.line}: {e.msg}")
    except Ret:
        pass

    print("\n".join(OUT))


main()
