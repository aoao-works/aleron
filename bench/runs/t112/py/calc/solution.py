import re
import sys

sys.setrecursionlimit(100000)

TOKEN_RE = re.compile(r"\s*(?:(\d+)|(.))")


class SyntaxErr(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(line):
    tokens = []
    pos = 0
    n = len(line)
    while pos < n:
        if line[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(line, pos)
        if m is None or m.group(2) is None and m.group(1) is None:
            raise SyntaxErr()
        if m.group(1) is not None:
            tokens.append(("num", int(m.group(1))))
        else:
            ch = m.group(2)
            if ch in "+-*/()":
                tokens.append((ch, ch))
            else:
                raise SyntaxErr()
        pos = m.end()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos][0]
        return None

    def advance(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.pos != len(self.tokens):
            raise SyntaxErr()
        return node

    # expr := term (('+' | '-') term)*
    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.advance()[0]
            right = self.term()
            node = (op, node, right)
        return node

    # term := unary (('*' | '/') unary)*
    def term(self):
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.advance()[0]
            right = self.unary()
            node = (op, node, right)
        return node

    # unary := '-' unary | primary
    def unary(self):
        if self.peek() == "-":
            self.advance()
            return ("neg", self.unary())
        return self.primary()

    # primary := NUMBER | '(' expr ')'
    def primary(self):
        kind = self.peek()
        if kind == "num":
            return ("num", self.advance()[1])
        if kind == "(":
            self.advance()
            node = self.expr()
            if self.peek() != ")":
                raise SyntaxErr()
            self.advance()
            return node
        raise SyntaxErr()


def evaluate(node):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "neg":
        return -evaluate(node[1])
    left = evaluate(node[1])
    right = evaluate(node[2])
    if kind == "+":
        return left + right
    if kind == "-":
        return left - right
    if kind == "*":
        return left * right
    if kind == "/":
        if right == 0:
            raise DivZero()
        return left // right
    raise SyntaxErr()


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        content = f.read()
    lines = content.split("\n")
    if content.endswith("\n"):
        lines = lines[:-1]

    out = []
    total = 0
    for idx, raw in enumerate(lines, start=1):
        line = raw.rstrip("\r")
        try:
            tokens = tokenize(line)
            if not tokens:
                raise SyntaxErr()
            tree = Parser(tokens).parse()
        except SyntaxErr:
            out.append(f"{idx}: syntax error")
            continue
        try:
            value = evaluate(tree)
        except DivZero:
            out.append(f"{idx}: division by zero")
            continue
        out.append(f"{idx}: {value}")
        total += value

    out.append(f"sum {total}")
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
