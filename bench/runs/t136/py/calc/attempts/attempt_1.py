class Syn(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(s):
    toks = []
    i = 0
    while i < len(s):
        c = s[i]
        if c in " \t\r":
            i += 1
        elif "0" <= c <= "9":
            j = i
            while j < len(s) and "0" <= s[j] <= "9":
                j += 1
            toks.append(("num", int(s[i:j])))
            i = j
        elif c in "+-*/()":
            toks.append((c, None))
            i += 1
        else:
            raise Syn()
    return toks


class Parser:
    def __init__(self, toks):
        self.t = toks
        self.p = 0

    def peek(self):
        if self.p < len(self.t):
            return self.t[self.p][0]
        return None

    def parse(self):
        node = self.expr()
        if self.p != len(self.t):
            raise Syn()
        return node

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.peek()
            self.p += 1
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.peek()
            self.p += 1
            node = (op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == "-":
            self.p += 1
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        k = self.peek()
        if k == "num":
            v = self.t[self.p][1]
            self.p += 1
            return ("num", v)
        if k == "(":
            self.p += 1
            node = self.expr()
            if self.peek() != ")":
                raise Syn()
            self.p += 1
            return node
        raise Syn()


def ev(n):
    k = n[0]
    if k == "num":
        return n[1]
    if k == "neg":
        return -ev(n[1])
    a = ev(n[1])
    b = ev(n[2])
    if k == "+":
        return a + b
    if k == "-":
        return a - b
    if k == "*":
        return a * b
    if b == 0:
        raise DivZero()
    return a // b


with open("exprs.txt") as f:
    lines = f.read().splitlines()

out = []
total = 0
for idx, line in enumerate(lines, 1):
    try:
        tree = Parser(tokenize(line)).parse()
    except Syn:
        out.append(f"{idx}: syntax error")
        continue
    try:
        v = ev(tree)
    except DivZero:
        out.append(f"{idx}: division by zero")
        continue
    out.append(f"{idx}: {v}")
    total += v
out.append(f"sum {total}")
print("\n".join(out))
