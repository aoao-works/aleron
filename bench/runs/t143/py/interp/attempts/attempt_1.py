import re


class Fault(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message
        self.line = state["line"]


class Return(Exception):
    def __init__(self, value):
        super().__init__("return")
        self.value = value


state = {"line": 0}
functions = {}  # name -> (params, body)

TOKEN = re.compile(r"\d+|[A-Za-z_]\w*|<=|>=|==|!=|\S")


class Parser:
    def __init__(self, text):
        self.toks = TOKEN.findall(text)
        self.pos = 0

    def peek(self):
        if self.pos < len(self.toks):
            return self.toks[self.pos]
        return None

    def take(self):
        tok = self.toks[self.pos]
        self.pos += 1
        return tok

    def or_expr(self):
        left = self.and_expr()
        while self.peek() == "or":
            self.take()
            left = ("or", left, self.and_expr())
        return left

    def and_expr(self):
        left = self.cmp_expr()
        while self.peek() == "and":
            self.take()
            left = ("and", left, self.cmp_expr())
        return left

    def cmp_expr(self):
        left = self.add_expr()
        if self.peek() in ("<", "<=", ">", ">=", "==", "!="):
            op = self.take()
            right = self.add_expr()
            return ("cmp", op, left, right)
        return left

    def add_expr(self):
        left = self.mul_expr()
        while self.peek() in ("+", "-"):
            op = self.take()
            left = ("bin", op, left, self.mul_expr())
        return left

    def mul_expr(self):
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
        if tok.isdigit():
            return ("num", int(tok))
        if tok == "(":
            inner = self.or_expr()
            self.take()  # the closing bracket
            return inner
        if re.match(r"[A-Za-z_]", tok):
            if self.peek() == "(":
                self.take()
                args = []
                if self.peek() != ")":
                    args.append(self.or_expr())
                    while self.peek() == ",":
                        self.take()
                        args.append(self.or_expr())
                self.take()  # the closing bracket
                return ("call", tok, args)
            return ("var", tok)
        raise ValueError("bad token " + tok)


def parse_expr(text):
    return Parser(text).or_expr()


def parse_expr_list(text):
    p = Parser(text)
    items = [p.or_expr()]
    while p.peek() == ",":
        p.take()
        items.append(p.or_expr())
    return items


# ---- reading the program -------------------------------------------------

with open("program.txt", encoding="utf-8") as f:
    raw_lines = f.read().splitlines()

items = []  # (line number, text)
for number, raw in enumerate(raw_lines, start=1):
    text = raw.strip()
    if text == "" or text.startswith("#"):
        continue
    items.append((number, text))


def parse_block(i):
    """Parse statements from items[i] up to an 'end' or 'else' line.

    Returns (statements, index of the terminator, terminator text or None).
    """
    stmts = []
    while i < len(items):
        lineno, text = items[i]
        if text == "end" or text == "else":
            return stmts, i, text

        m = re.match(r"def\s+(\w+)\s*\(([^)]*)\)\s*$", text)
        if m:
            name = m.group(1)
            params = [p.strip() for p in m.group(2).split(",") if p.strip()]
            body, j, _ = parse_block(i + 1)
            stmts.append(("def", lineno, name, params, body))
            i = j + 1
            continue

        m = re.match(r"if\s+(.*)$", text)
        if m:
            cond = parse_expr(m.group(1))
            body, j, term = parse_block(i + 1)
            orelse = []
            if term == "else":
                orelse, j, term = parse_block(j + 1)
            stmts.append(("if", lineno, cond, body, orelse))
            i = j + 1
            continue

        m = re.match(r"while\s+(.*)$", text)
        if m:
            cond = parse_expr(m.group(1))
            body, j, _ = parse_block(i + 1)
            stmts.append(("while", lineno, cond, body))
            i = j + 1
            continue

        m = re.match(r"return(?:\s+(.*))?$", text)
        if m:
            expr = parse_expr(m.group(1)) if m.group(1) else ("num", 0)
            stmts.append(("return", lineno, expr))
            i += 1
            continue

        m = re.match(r"print(?:\s+(.*))?$", text)
        if m:
            exprs = parse_expr_list(m.group(1)) if m.group(1) else []
            stmts.append(("print", lineno, exprs))
            i += 1
            continue

        m = re.match(r"([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", text)
        if m:
            stmts.append(("assign", lineno, m.group(1), parse_expr(m.group(2))))
            i += 1
            continue

        stmts.append(("expr", lineno, parse_expr(text)))
        i += 1
    return stmts, i, None


# ---- running ---------------------------------------------------------------

def call_function(name, args):
    params, body = functions[name]
    if len(args) != len(params):
        raise Fault(f"{name} takes {len(params)} arguments")
    frame = dict(zip(params, args))
    saved = state["line"]
    try:
        run_block(body, frame)
        result = 0
    except Return as r:
        result = r.value
    state["line"] = saved
    return result


def evaluate(e, frame):
    kind = e[0]
    if kind == "num":
        return e[1]
    if kind == "var":
        if e[1] not in frame:
            raise Fault(f"no variable {e[1]}")
        return frame[e[1]]
    if kind == "neg":
        return -evaluate(e[1], frame)
    if kind == "and":
        if evaluate(e[1], frame) == 0:
            return 0
        return 1 if evaluate(e[2], frame) != 0 else 0
    if kind == "or":
        if evaluate(e[1], frame) != 0:
            return 1
        return 1 if evaluate(e[2], frame) != 0 else 0
    if kind == "bin":
        op = e[1]
        a = evaluate(e[2], frame)
        b = evaluate(e[3], frame)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if b == 0:
            raise Fault("division by zero")
        if op == "/":
            return a // b
        return a % b
    if kind == "cmp":
        op = e[1]
        a = evaluate(e[2], frame)
        b = evaluate(e[3], frame)
        result = {
            "<": a < b,
            "<=": a <= b,
            ">": a > b,
            ">=": a >= b,
            "==": a == b,
            "!=": a != b,
        }[op]
        return 1 if result else 0
    if kind == "call":
        name = e[1]
        if name not in functions:
            raise Fault(f"no function {name}")
        args = [evaluate(x, frame) for x in e[2]]
        return call_function(name, args)
    raise ValueError("unknown expression")


def run_block(stmts, frame):
    for st in stmts:
        kind = st[0]
        state["line"] = st[1]
        if kind == "def":
            continue
        if kind == "assign":
            frame[st[2]] = evaluate(st[3], frame)
        elif kind == "print":
            values = [evaluate(x, frame) for x in st[2]]
            print(" ".join(str(v) for v in values))
        elif kind == "if":
            if evaluate(st[2], frame) != 0:
                run_block(st[3], frame)
            else:
                run_block(st[4], frame)
        elif kind == "while":
            while True:
                state["line"] = st[1]
                if evaluate(st[2], frame) == 0:
                    break
                run_block(st[3], frame)
        elif kind == "return":
            raise Return(evaluate(st[2], frame))
        elif kind == "expr":
            evaluate(st[2], frame)


def hoist(stmts):
    for st in stmts:
        if st[0] == "def":
            functions[st[2]] = (st[3], st[4])


top, _, _ = parse_block(0)
hoist(top)

try:
    run_block(top, {})
except Fault as fault:
    print(f"line {fault.line}: {fault.message}")
