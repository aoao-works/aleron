class SyntaxErr(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(s):
    toks = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            i += 1
        elif ch in "0123456789":
            j = i
            while j < len(s) and s[j] in "0123456789":
                j += 1
            toks.append(("n", int(s[i:j])))
            i = j
        elif ch in "+-*/()":
            toks.append((ch, None))
            i += 1
        else:
            raise SyntaxErr()
    return toks


class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def peek(self):
        if self.pos < len(self.toks):
            return self.toks[self.pos][0]
        return None

    def advance(self):
        tok = self.toks[self.pos]
        self.pos += 1
        return tok

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.advance()[0]
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.advance()[0]
            node = (op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == "-":
            self.advance()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        p = self.peek()
        if p == "n":
            return ("num", self.advance()[1])
        if p == "(":
            self.advance()
            node = self.expr()
            if self.peek() != ")":
                raise SyntaxErr()
            self.advance()
            return node
        raise SyntaxErr()


def parse(line):
    toks = tokenize(line)
    if not toks:
        raise SyntaxErr()
    p = Parser(toks)
    node = p.expr()
    if p.pos != len(toks):
        raise SyntaxErr()
    return node


def ev(node):
    t = node[0]
    if t == "num":
        return node[1]
    if t == "neg":
        return -ev(node[1])
    a = ev(node[1])
    b = ev(node[2])
    if t == "+":
        return a + b
    if t == "-":
        return a - b
    if t == "*":
        return a * b
    if b == 0:
        raise DivZero()
    return a // b


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    out = []
    total = 0
    for no, line in enumerate(lines, 1):
        try:
            node = parse(line)
        except SyntaxErr:
            out.append(f"{no}: syntax error")
            continue
        try:
            v = ev(node)
        except DivZero:
            out.append(f"{no}: division by zero")
            continue
        total += v
        out.append(f"{no}: {v}")
    out.append(f"sum {total}")
    print("\n".join(out))


main()
