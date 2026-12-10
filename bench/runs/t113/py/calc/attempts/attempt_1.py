import sys

DIGITS = "0123456789"


class Syntax(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(line):
    tokens = []
    i = 0
    n = len(line)
    while i < n:
        c = line[i]
        if c == " ":
            i += 1
        elif c in DIGITS:
            j = i
            while j < n and line[j] in DIGITS:
                j += 1
            tokens.append(("num", int(line[i:j])))
            i = j
        elif c in "+-*/()":
            tokens.append((c, None))
            i += 1
        else:
            raise Syntax()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i][0] if self.i < len(self.t) else None

    def take(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()[0]
            node = ("bin", op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()[0]
            node = ("bin", op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        k = self.peek()
        if k == "num":
            return ("num", self.take()[1])
        if k == "(":
            self.take()
            node = self.expr()
            if self.peek() != ")":
                raise Syntax()
            self.take()
            return node
        raise Syntax()


def parse(line):
    tokens = tokenize(line)
    if not tokens:
        raise Syntax()
    p = Parser(tokens)
    node = p.expr()
    if p.i != len(tokens):
        raise Syntax()
    return node


def ev(node):
    if node[0] == "num":
        return node[1]
    if node[0] == "neg":
        return -ev(node[1])
    _, op, a, b = node
    x = ev(a)
    y = ev(b)
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if y == 0:
        raise DivZero()
    return x // y


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        text = f.read()
    text = text.replace("\r\n", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    lines = text.split("\n")
    out = []
    total = 0
    for idx, line in enumerate(lines, 1):
        try:
            node = parse(line)
        except Syntax:
            out.append(f"{idx}: syntax error")
            continue
        try:
            v = ev(node)
        except DivZero:
            out.append(f"{idx}: division by zero")
            continue
        out.append(f"{idx}: {v}")
        total += v
    out.append(f"sum {total}")
    sys.stdout.write("\n".join(out) + "\n")


main()
