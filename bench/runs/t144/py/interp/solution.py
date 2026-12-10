import re


class Fail(Exception):
    def __init__(self, msg):
        super().__init__(msg)
        self.msg = msg
        self.line = None


class Ret(Exception):
    def __init__(self, value):
        super().__init__()
        self.value = value


TOKEN = re.compile(r"\s*(\d+|[A-Za-z_]\w*|<=|>=|==|!=|[-+*/%()<>,])")
CMP_OPS = ("<", "<=", ">", ">=", "==", "!=")
FUNCS = {}


def tokenize(text):
    toks = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if m is None:
            raise Fail("syntax error")
        toks.append(m.group(1))
        pos = m.end()
    return toks


class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def take(self):
        tok = self.toks[self.pos]
        self.pos += 1
        return tok

    def expr(self):
        left = self.and_expr()
        while self.peek() == "or":
            self.take()
            left = ("or", left, self.and_expr())
        return left

    def and_expr(self):
        left = self.cmp()
        while self.peek() == "and":
            self.take()
            left = ("and", left, self.cmp())
        return left

    def cmp(self):
        left = self.add()
        if self.peek() in CMP_OPS:
            op = self.take()
            return ("cmp", op, left, self.add())
        return left

    def add(self):
        left = self.mul()
        while self.peek() in ("+", "-"):
            op = self.take()
            left = ("bin", op, left, self.mul())
        return left

    def mul(self):
        left = self.unary()
        while self.peek() in ("*", "/", "%"):
            op = self.take()
            left = ("bin", op, left, self.unary())
        return left

    def unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        tok = self.take()
        if tok == "(":
            inner = self.expr()
            self.take()
            return inner
        if tok.isdigit():
            return ("num", int(tok))
        if tok[0].isalpha() or tok[0] == "_":
            if self.peek() == "(":
                self.take()
                args = []
                if self.peek() != ")":
                    args.append(self.expr())
                    while self.peek() == ",":
                        self.take()
                        args.append(self.expr())
                self.take()
                return ("call", tok, args)
            return ("var", tok)
        raise Fail("syntax error")


def parse_one(text):
    p = Parser(tokenize(text))
    return p.expr()


def parse_list(text):
    p = Parser(tokenize(text))
    exprs = [p.expr()]
    while p.peek() == ",":
        p.take()
        exprs.append(p.expr())
    return exprs


def parse_program(entries):
    def block(pos):
        stmts = []
        while pos < len(entries):
            lineno, text = entries[pos]
            m = re.match(r"[A-Za-z_]\w*", text)
            word = m.group(0) if m else ""
            rest = text[len(word):].strip()
            if word in ("end", "else"):
                return stmts, pos
            if word == "print":
                stmts.append(("print", lineno, parse_list(rest)))
                pos += 1
            elif word == "if":
                cond = parse_one(rest)
                then_body, pos = block(pos + 1)
                else_body = []
                if entries[pos][1].split()[0] == "else":
                    else_body, pos = block(pos + 1)
                stmts.append(("if", lineno, cond, then_body, else_body))
                pos += 1
            elif word == "while":
                cond = parse_one(rest)
                body, pos = block(pos + 1)
                stmts.append(("while", lineno, cond, body))
                pos += 1
            elif word == "def":
                dm = re.match(r"def\s+(\w+)\s*\((.*)\)\s*$", text)
                name = dm.group(1)
                params = [p.strip() for p in dm.group(2).split(",") if p.strip()]
                body, pos = block(pos + 1)
                FUNCS[name] = (params, body)
                pos += 1
            elif word == "return":
                stmts.append(("return", lineno, parse_one(rest)))
                pos += 1
            else:
                am = re.match(r"([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", text)
                if am:
                    stmts.append(("assign", lineno, am.group(1), parse_one(am.group(2))))
                else:
                    stmts.append(("expr", lineno, parse_one(text)))
                pos += 1
        return stmts, pos

    stmts, _ = block(0)
    return stmts


def ev(node, frame):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        if node[1] not in frame:
            raise Fail(f"no variable {node[1]}")
        return frame[node[1]]
    if kind == "neg":
        return -ev(node[1], frame)
    if kind == "bin":
        op = node[1]
        a = ev(node[2], frame)
        b = ev(node[3], frame)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if b == 0:
            raise Fail("division by zero")
        if op == "/":
            return a // b
        return a % b
    if kind == "cmp":
        op = node[1]
        a = ev(node[2], frame)
        b = ev(node[3], frame)
        if op == "<":
            return int(a < b)
        if op == "<=":
            return int(a <= b)
        if op == ">":
            return int(a > b)
        if op == ">=":
            return int(a >= b)
        if op == "==":
            return int(a == b)
        return int(a != b)
    if kind == "and":
        if ev(node[1], frame) == 0:
            return 0
        return 1 if ev(node[2], frame) != 0 else 0
    if kind == "or":
        if ev(node[1], frame) != 0:
            return 1
        return 1 if ev(node[2], frame) != 0 else 0
    if kind == "call":
        name = node[1]
        if name not in FUNCS:
            raise Fail(f"no function {name}")
        params, body = FUNCS[name]
        args = [ev(a, frame) for a in node[2]]
        if len(args) != len(params):
            raise Fail(f"{name} takes {len(params)} arguments")
        local = dict(zip(params, args))
        try:
            exec_block(body, local)
        except Ret as r:
            return r.value
        return 0
    raise Fail("bad expression")


def exec_block(stmts, frame):
    for st in stmts:
        exec_stmt(st, frame)


def exec_stmt(st, frame):
    kind = st[0]
    try:
        if kind == "assign":
            frame[st[2]] = ev(st[3], frame)
        elif kind == "print":
            values = [str(ev(e, frame)) for e in st[2]]
            print(" ".join(values))
        elif kind == "if":
            if ev(st[2], frame) != 0:
                exec_block(st[3], frame)
            else:
                exec_block(st[4], frame)
        elif kind == "while":
            while ev(st[2], frame) != 0:
                exec_block(st[3], frame)
        elif kind == "expr":
            ev(st[2], frame)
        elif kind == "return":
            raise Ret(ev(st[2], frame))
    except Fail as e:
        if e.line is None:
            e.line = st[1]
        raise


entries = []
with open("program.txt", encoding="utf-8") as f:
    for lineno, raw in enumerate(f, 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        entries.append((lineno, text))

program = parse_program(entries)
try:
    exec_block(program, {})
except Fail as e:
    print(f"line {e.line}: {e.msg}")
except Ret:
    pass
