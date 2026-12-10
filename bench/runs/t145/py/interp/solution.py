import re


class RunError(Exception):
    def __init__(self, msg):
        super().__init__(msg)
        self.msg = msg
        self.line = None


class ReturnSignal(Exception):
    def __init__(self, value):
        super().__init__()
        self.value = value


TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|(<=|>=|==|!=|[-+*/%()<>,]))")


def tokenize(text):
    tokens = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if m is None:
            raise ValueError(f"bad text: {text[pos:]!r}")
        pos = m.end()
        if m.group(1) is not None:
            tokens.append(("num", int(m.group(1))))
        elif m.group(2) is not None:
            word = m.group(2)
            if word in ("and", "or"):
                tokens.append(("op", word))
            else:
                tokens.append(("id", word))
        else:
            tokens.append(("op", m.group(3)))
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return (None, None)

    def take(self):
        tok = self.peek()
        self.pos += 1
        return tok

    def is_op(self, *ops):
        kind, value = self.peek()
        return kind == "op" and value in ops

    def expr_list(self):
        items = [self.expr()]
        while self.is_op(","):
            self.take()
            items.append(self.expr())
        return items

    def expr(self):
        left = self.and_expr()
        while self.is_op("or"):
            self.take()
            left = ("or", left, self.and_expr())
        return left

    def and_expr(self):
        left = self.cmp()
        while self.is_op("and"):
            self.take()
            left = ("and", left, self.cmp())
        return left

    def cmp(self):
        left = self.add()
        if self.is_op("<", "<=", ">", ">=", "==", "!="):
            op = self.take()[1]
            left = ("cmp", op, left, self.add())
        return left

    def add(self):
        left = self.mul()
        while self.is_op("+", "-"):
            op = self.take()[1]
            left = ("bin", op, left, self.mul())
        return left

    def mul(self):
        left = self.unary()
        while self.is_op("*", "/", "%"):
            op = self.take()[1]
            left = ("bin", op, left, self.unary())
        return left

    def unary(self):
        if self.is_op("-"):
            self.take()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        kind, value = self.take()
        if kind == "num":
            return ("num", value)
        if kind == "id":
            if self.is_op("("):
                self.take()
                args = []
                if not self.is_op(")"):
                    args = self.expr_list()
                self.take()  # ')'
                return ("call", value, args)
            return ("var", value)
        if kind == "op" and value == "(":
            inner = self.expr()
            self.take()  # ')'
            return inner
        raise ValueError("bad expression")


def parse_expr(text):
    parser = Parser(tokenize(text))
    return parser.expr()


def parse_expr_list(text):
    parser = Parser(tokenize(text))
    return parser.expr_list()


# Program ------------------------------------------------------------------

with open("program.txt", encoding="utf-8") as f:
    source_lines = f.read().splitlines()

prog = []  # (line number, stripped text)
for number, raw in enumerate(source_lines, 1):
    text = raw.strip()
    if text == "" or text.startswith("#"):
        continue
    prog.append((number, text))

functions = {}  # name -> (params, body)


def parse_block(pos, stops):
    """Parse statements from prog[pos] until a line whose keyword is in stops.

    Returns (statements, pos of the stop line or len(prog))."""
    stmts = []
    while pos < len(prog):
        number, text = prog[pos]
        word = text.split(None, 1)[0]
        rest = text[len(word):].strip()
        if word in stops:
            return stmts, pos
        if word == "if":
            body, pos = parse_block(pos + 1, ("else", "end"))
            else_body = []
            if prog[pos][1] == "else":
                else_body, pos = parse_block(pos + 1, ("end",))
            stmts.append(("if", number, parse_expr(rest), body, else_body))
            pos += 1
            continue
        if word == "while":
            body, pos = parse_block(pos + 1, ("end",))
            stmts.append(("while", number, parse_expr(rest), body))
            pos += 1
            continue
        if word == "def":
            m = re.match(r"([A-Za-z_]\w*)\s*\((.*)\)\s*$", rest)
            fname = m.group(1)
            params = [p.strip() for p in m.group(2).split(",") if p.strip()]
            body, pos = parse_block(pos + 1, ("end",))
            functions[fname] = (params, body)
            pos += 1
            continue
        if word == "return":
            value = parse_expr(rest) if rest else ("num", 0)
            stmts.append(("return", number, value))
        elif word == "print":
            stmts.append(("print", number, parse_expr_list(rest)))
        else:
            m = re.match(r"([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", text)
            if m:
                stmts.append(("assign", number, m.group(1), parse_expr(m.group(2))))
            else:
                stmts.append(("expr", number, parse_expr(text)))
        pos += 1
    return stmts, pos


# Evaluation ---------------------------------------------------------------

def evaluate(node, frame):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        if node[1] not in frame:
            raise RunError(f"no variable {node[1]}")
        return frame[node[1]]
    if kind == "neg":
        return -evaluate(node[1], frame)
    if kind == "bin":
        op = node[1]
        a = evaluate(node[2], frame)
        b = evaluate(node[3], frame)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if b == 0:
            raise RunError("division by zero")
        if op == "/":
            return a // b
        return a % b
    if kind == "cmp":
        op = node[1]
        a = evaluate(node[2], frame)
        b = evaluate(node[3], frame)
        result = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b,
                  "==": a == b, "!=": a != b}[op]
        return 1 if result else 0
    if kind == "and":
        if evaluate(node[1], frame) == 0:
            return 0
        return 1 if evaluate(node[2], frame) != 0 else 0
    if kind == "or":
        if evaluate(node[1], frame) != 0:
            return 1
        return 1 if evaluate(node[2], frame) != 0 else 0
    if kind == "call":
        name = node[1]
        if name not in functions:
            raise RunError(f"no function {name}")
        args = [evaluate(a, frame) for a in node[2]]
        params, body = functions[name]
        if len(args) != len(params):
            raise RunError(f"{name} takes {len(params)} arguments")
        local = dict(zip(params, args))
        try:
            execute(body, local)
        except ReturnSignal as signal:
            return signal.value
        return 0
    raise RunError("bad node")


def execute(stmts, frame):
    for stmt in stmts:
        try:
            run_statement(stmt, frame)
        except RunError as err:
            if err.line is None:
                err.line = stmt[1]
            raise


def run_statement(stmt, frame):
    kind = stmt[0]
    if kind == "assign":
        frame[stmt[2]] = evaluate(stmt[3], frame)
    elif kind == "print":
        values = [evaluate(e, frame) for e in stmt[2]]
        print(" ".join(str(v) for v in values))
    elif kind == "if":
        if evaluate(stmt[2], frame) != 0:
            execute(stmt[3], frame)
        else:
            execute(stmt[4], frame)
    elif kind == "while":
        while evaluate(stmt[2], frame) != 0:
            execute(stmt[3], frame)
    elif kind == "return":
        raise ReturnSignal(evaluate(stmt[2], frame))
    elif kind == "expr":
        evaluate(stmt[2], frame)


main_body, _ = parse_block(0, ())
try:
    execute(main_body, {})
except RunError as err:
    print(f"line {err.line}: {err.msg}")
