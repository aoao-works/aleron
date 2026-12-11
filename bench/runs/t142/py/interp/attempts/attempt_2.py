import re
import sys
import threading


class ProgErr(Exception):
    def __init__(self, msg):
        super().__init__(msg)
        self.msg = msg
        self.line = None


class Return(Exception):
    def __init__(self, value):
        super().__init__(value)
        self.value = value


TOKEN = re.compile(r"\d+|[A-Za-z_]\w*|<=|>=|==|!=|[-+*/%<>(),]")
CMP = ("<", "<=", ">", ">=", "==", "!=")

ITEMS = []   # (line number, stripped text)
FUNCS = {}   # name -> (params, body)
OUT = []


class Parser:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def parse_or(self):
        left = self.parse_and()
        while self.peek() == "or":
            self.next()
            right = self.parse_and()
            left = ("or", left, right)
        return left

    def parse_and(self):
        left = self.parse_cmp()
        while self.peek() == "and":
            self.next()
            right = self.parse_cmp()
            left = ("and", left, right)
        return left

    def parse_cmp(self):
        left = self.parse_add()
        if self.peek() in CMP:
            op = self.next()
            right = self.parse_add()
            return ("bin", op, left, right)
        return left

    def parse_add(self):
        left = self.parse_mul()
        while self.peek() in ("+", "-"):
            op = self.next()
            right = self.parse_mul()
            left = ("bin", op, left, right)
        return left

    def parse_mul(self):
        left = self.parse_unary()
        while self.peek() in ("*", "/", "%"):
            op = self.next()
            right = self.parse_unary()
            left = ("bin", op, left, right)
        return left

    def parse_unary(self):
        if self.peek() == "-":
            self.next()
            return ("neg", self.parse_unary())
        return self.parse_primary()

    def parse_primary(self):
        tok = self.next()
        if tok == "(":
            e = self.parse_or()
            self.next()  # ')'
            return e
        if tok.isdigit():
            return ("num", int(tok))
        if self.peek() == "(":
            self.next()
            args = []
            if self.peek() != ")":
                args.append(self.parse_or())
                while self.peek() == ",":
                    self.next()
                    args.append(self.parse_or())
            self.next()  # ')'
            return ("call", tok, args)
        return ("var", tok)


def parse_expr(text):
    return Parser(TOKEN.findall(text)).parse_or()


def parse_list(text):
    toks = TOKEN.findall(text)
    if not toks:
        return []
    p = Parser(toks)
    nodes = [p.parse_or()]
    while p.peek() == ",":
        p.next()
        nodes.append(p.parse_or())
    return nodes


def parse_block(pos):
    body = []
    while pos < len(ITEMS):
        ln, text = ITEMS[pos]
        if text in ("end", "else"):
            return body, pos
        m = re.match(r"(if|while|def|return|print)\b\s*(.*)$", text)
        if m:
            kw, rest = m.group(1), m.group(2)
            if kw == "if" or kw == "while":
                cond = parse_expr(rest)
                block, pos = parse_block(pos + 1)
                else_body = []
                if kw == "if" and pos < len(ITEMS) and ITEMS[pos][1] == "else":
                    else_body, pos = parse_block(pos + 1)
                pos += 1  # the 'end'
                if kw == "if":
                    body.append(("if", ln, cond, block, else_body))
                else:
                    body.append(("while", ln, cond, block))
                continue
            if kw == "def":
                dm = re.match(r"([A-Za-z_]\w*)\s*\(([^)]*)\)\s*$", rest)
                name = dm.group(1)
                params = [p.strip() for p in dm.group(2).split(",") if p.strip()]
                fbody, pos = parse_block(pos + 1)
                FUNCS[name] = (params, fbody)
                pos += 1  # the 'end'
                continue
            if kw == "return":
                node = parse_expr(rest) if rest.strip() else None
                body.append(("return", ln, node))
                pos += 1
                continue
            if kw == "print":
                body.append(("print", ln, parse_list(rest)))
                pos += 1
                continue
        am = re.match(r"([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", text)
        if am:
            body.append(("assign", ln, am.group(1), parse_expr(am.group(2))))
        else:
            body.append(("expr", ln, parse_expr(text)))
        pos += 1
    return body, pos


def evaluate(node, frame):
    k = node[0]
    if k == "num":
        return node[1]
    if k == "var":
        name = node[1]
        if name not in frame:
            raise ProgErr(f"no variable {name}")
        return frame[name]
    if k == "neg":
        return -evaluate(node[1], frame)
    if k == "and":
        if evaluate(node[1], frame) == 0:
            return 0
        return 1 if evaluate(node[2], frame) != 0 else 0
    if k == "or":
        if evaluate(node[1], frame) != 0:
            return 1
        return 1 if evaluate(node[2], frame) != 0 else 0
    if k == "bin":
        op = node[1]
        a = evaluate(node[2], frame)
        b = evaluate(node[3], frame)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op in ("/", "%"):
            if b == 0:
                raise ProgErr("division by zero")
            return a // b if op == "/" else a % b
        if op == "<":
            return 1 if a < b else 0
        if op == "<=":
            return 1 if a <= b else 0
        if op == ">":
            return 1 if a > b else 0
        if op == ">=":
            return 1 if a >= b else 0
        if op == "==":
            return 1 if a == b else 0
        if op == "!=":
            return 1 if a != b else 0
    if k == "call":
        name = node[1]
        if name not in FUNCS:
            raise ProgErr(f"no function {name}")
        params, body = FUNCS[name]
        args = [evaluate(a, frame) for a in node[2]]
        if len(args) != len(params):
            raise ProgErr(f"{name} takes {len(params)} arguments")
        local = dict(zip(params, args))
        try:
            exec_block(body, local)
        except Return as r:
            return r.value
        return 0
    raise ProgErr("bad expression")


def run(st, frame):
    k = st[0]
    if k == "assign":
        frame[st[2]] = evaluate(st[3], frame)
    elif k == "print":
        vals = [evaluate(n, frame) for n in st[2]]
        OUT.append(" ".join(str(v) for v in vals))
    elif k == "expr":
        evaluate(st[2], frame)
    elif k == "if":
        if evaluate(st[2], frame) != 0:
            exec_block(st[3], frame)
        else:
            exec_block(st[4], frame)
    elif k == "while":
        while evaluate(st[2], frame) != 0:
            exec_block(st[3], frame)
    elif k == "return":
        raise Return(evaluate(st[2], frame) if st[2] is not None else 0)


def exec_block(stmts, frame):
    for st in stmts:
        try:
            run(st, frame)
        except ProgErr as e:
            if e.line is None:
                e.line = st[1]
            raise


def main():
    with open("program.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for n, raw in enumerate(lines, 1):
        t = raw.strip()
        if t == "" or t.startswith("#"):
            continue
        ITEMS.append((n, t))

    program = []
    pos = 0
    while pos < len(ITEMS):
        stmts, pos = parse_block(pos)
        program.extend(stmts)
        pos += 1  # a stray end or else

    try:
        exec_block(program, {})
    except Return:
        pass
    except ProgErr as e:
        OUT.append(f"line {e.line}: {e.msg}")
    if OUT:
        sys.stdout.write("\n".join(OUT) + "\n")


sys.setrecursionlimit(100000)
try:
    threading.stack_size(64 * 1024 * 1024)
except (ValueError, RuntimeError):
    pass
worker = threading.Thread(target=main)
worker.start()
worker.join()
