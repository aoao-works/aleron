import re
import sys

sys.setrecursionlimit(20000)


class ProgError(Exception):
    def __init__(self, line, message):
        super().__init__(message)
        self.line = line
        self.message = message


class ReturnSignal(Exception):
    def __init__(self, value):
        super().__init__("return")
        self.value = value


TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|(<=|>=|==|!=|<|>|[-+*/%(),]))")
CMP_OPS = ("<", "<=", ">", ">=", "==", "!=")


def tokenize(text):
    tokens = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = TOKEN.match(text, pos)
        if match is None:
            break
        pos = match.end()
        if match.group(1) is not None:
            tokens.append(("num", int(match.group(1))))
        elif match.group(2) is not None:
            tokens.append(("name", match.group(2)))
        else:
            tokens.append(("op", match.group(3)))
    return tokens


class Parser:
    def __init__(self, text):
        self.toks = tokenize(text)
        self.pos = 0

    def peek(self):
        if self.pos < len(self.toks):
            return self.toks[self.pos]
        return None

    def take(self):
        tok = self.toks[self.pos]
        self.pos += 1
        return tok

    def is_op(self, value):
        tok = self.peek()
        return tok is not None and tok[0] == "op" and tok[1] == value

    def is_name(self, value):
        tok = self.peek()
        return tok is not None and tok[0] == "name" and tok[1] == value

    def expect_op(self, value):
        if not self.is_op(value):
            raise ValueError("expected " + value)
        self.pos += 1

    def parse_or(self):
        left = self.parse_and()
        while self.is_name("or"):
            self.take()
            right = self.parse_and()
            left = ("or", left, right)
        return left

    def parse_and(self):
        left = self.parse_cmp()
        while self.is_name("and"):
            self.take()
            right = self.parse_cmp()
            left = ("and", left, right)
        return left

    def parse_cmp(self):
        left = self.parse_sum()
        tok = self.peek()
        if tok is not None and tok[0] == "op" and tok[1] in CMP_OPS:
            self.take()
            right = self.parse_sum()
            return ("cmp", tok[1], left, right)
        return left

    def parse_sum(self):
        left = self.parse_term()
        while self.is_op("+") or self.is_op("-"):
            op = self.take()[1]
            right = self.parse_term()
            left = ("bin", op, left, right)
        return left

    def parse_term(self):
        left = self.parse_unary()
        while self.is_op("*") or self.is_op("/") or self.is_op("%"):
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
        tok = self.take()
        if tok[0] == "num":
            return ("num", tok[1])
        if tok[0] == "name":
            if self.is_op("("):
                self.take()
                args = []
                if not self.is_op(")"):
                    args.append(self.parse_or())
                    while self.is_op(","):
                        self.take()
                        args.append(self.parse_or())
                self.expect_op(")")
                return ("call", tok[1], args)
            return ("var", tok[1])
        if tok == ("op", "("):
            inner = self.parse_or()
            self.expect_op(")")
            return inner
        raise ValueError("bad expression")

    def parse_list(self):
        exprs = []
        if self.peek() is None:
            return exprs
        exprs.append(self.parse_or())
        while self.is_op(","):
            self.take()
            exprs.append(self.parse_or())
        return exprs


functions = {}  # name -> (params, body)


def parse_expr(text):
    return Parser(text).parse_or()


def parse_block(lines, i, stops):
    stmts = []
    while i < len(lines):
        lineno, text = lines[i]
        assign = re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", text)
        if assign:
            stmts.append(("assign", lineno, assign.group(1), parse_expr(assign.group(2))))
            i += 1
            continue
        word_match = re.match(r"^([A-Za-z_]\w*)(.*)$", text)
        word = word_match.group(1) if word_match else ""
        rest = word_match.group(2).strip() if word_match else text
        if word in stops:
            return stmts, i, word
        if word == "print":
            stmts.append(("print", lineno, Parser(rest).parse_list()))
            i += 1
        elif word == "if":
            cond = parse_expr(rest)
            body, i, term = parse_block(lines, i + 1, ("else", "end"))
            orelse = []
            if term == "else":
                orelse, i, term = parse_block(lines, i + 1, ("end",))
            stmts.append(("if", lineno, cond, body, orelse))
            i += 1
        elif word == "while":
            cond = parse_expr(rest)
            body, i, term = parse_block(lines, i + 1, ("end",))
            stmts.append(("while", lineno, cond, body))
            i += 1
        elif word == "def":
            header = re.match(r"^def\s+([A-Za-z_]\w*)\s*\((.*)\)\s*$", text)
            name = header.group(1)
            params = [p.strip() for p in header.group(2).split(",") if p.strip()]
            body, i, term = parse_block(lines, i + 1, ("end",))
            functions[name] = (params, body)
            i += 1
        elif word == "return":
            stmts.append(("return", lineno, parse_expr(rest)))
            i += 1
        else:
            stmts.append(("expr", lineno, parse_expr(text)))
            i += 1
    return stmts, i, None


def evaluate(node, env, line):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        if node[1] not in env:
            raise ProgError(line, f"no variable {node[1]}")
        return env[node[1]]
    if kind == "neg":
        return -evaluate(node[1], env, line)
    if kind == "bin":
        op = node[1]
        left = evaluate(node[2], env, line)
        right = evaluate(node[3], env, line)
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if right == 0:
            raise ProgError(line, "division by zero")
        if op == "/":
            return left // right
        return left % right
    if kind == "cmp":
        op = node[1]
        left = evaluate(node[2], env, line)
        right = evaluate(node[3], env, line)
        result = {
            "<": left < right,
            "<=": left <= right,
            ">": left > right,
            ">=": left >= right,
            "==": left == right,
            "!=": left != right,
        }[op]
        return 1 if result else 0
    if kind == "and":
        if evaluate(node[1], env, line) == 0:
            return 0
        return 1 if evaluate(node[2], env, line) != 0 else 0
    if kind == "or":
        if evaluate(node[1], env, line) != 0:
            return 1
        return 1 if evaluate(node[2], env, line) != 0 else 0
    if kind == "call":
        name = node[1]
        if name not in functions:
            raise ProgError(line, f"no function {name}")
        params, body = functions[name]
        args = [evaluate(arg, env, line) for arg in node[2]]
        if len(args) != len(params):
            raise ProgError(line, f"{name} takes {len(params)} arguments")
        local = dict(zip(params, args))
        try:
            run(body, local)
        except ReturnSignal as signal:
            return signal.value
        return 0
    raise ValueError("unknown node")


def run(stmts, env):
    for stmt in stmts:
        kind = stmt[0]
        line = stmt[1]
        if kind == "assign":
            env[stmt[2]] = evaluate(stmt[3], env, line)
        elif kind == "print":
            values = [evaluate(e, env, line) for e in stmt[2]]
            print(" ".join(str(v) for v in values))
        elif kind == "if":
            if evaluate(stmt[2], env, line) != 0:
                run(stmt[3], env)
            else:
                run(stmt[4], env)
        elif kind == "while":
            while evaluate(stmt[2], env, line) != 0:
                run(stmt[3], env)
        elif kind == "return":
            raise ReturnSignal(evaluate(stmt[2], env, line))
        else:
            evaluate(stmt[2], env, line)


with open("program.txt", encoding="utf-8") as f:
    source = f.read().splitlines()

numbered = []
for number, raw in enumerate(source, 1):
    text = raw.strip()
    if text == "" or text.startswith("#"):
        continue
    numbered.append((number, text))

program, _, _ = parse_block(numbered, 0, ())

try:
    run(program, {})
except ProgError as error:
    print(f"line {error.line}: {error.message}")
