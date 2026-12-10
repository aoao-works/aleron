class Syntax(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(s):
    toks = []
    i = 0
    while i < len(s):
        c = s[i]
        if c in ' \t':
            i += 1
        elif '0' <= c <= '9':
            j = i
            while j < len(s) and '0' <= s[j] <= '9':
                j += 1
            toks.append(int(s[i:j]))
            i = j
        elif c in '+-*/()':
            toks.append(c)
            i += 1
        else:
            raise Syntax()
    return toks


class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def peek(self):
        if self.pos < len(self.toks):
            return self.toks[self.pos]
        return None

    def expr(self):
        node = self.term()
        while self.peek() in ('+', '-'):
            op = self.peek()
            self.pos += 1
            right = self.term()
            node = ('bin', op, node, right)
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ('*', '/'):
            op = self.peek()
            self.pos += 1
            right = self.unary()
            node = ('bin', op, node, right)
        return node

    def unary(self):
        if self.peek() == '-':
            self.pos += 1
            return ('neg', self.unary())
        return self.primary()

    def primary(self):
        t = self.peek()
        if isinstance(t, int):
            self.pos += 1
            return ('num', t)
        if t == '(':
            self.pos += 1
            e = self.expr()
            if self.peek() != ')':
                raise Syntax()
            self.pos += 1
            return e
        raise Syntax()


def ev(n):
    if n[0] == 'num':
        return n[1]
    if n[0] == 'neg':
        return -ev(n[1])
    _, op, a, b = n
    x = ev(a)
    y = ev(b)
    if op == '+':
        return x + y
    if op == '-':
        return x - y
    if op == '*':
        return x * y
    if y == 0:
        raise DivZero()
    return x // y


out = []
total = 0
with open('exprs.txt') as f:
    lines = f.read().splitlines()

for idx, line in enumerate(lines, 1):
    try:
        toks = tokenize(line)
        p = Parser(toks)
        tree = p.expr()
        if p.pos != len(toks):
            raise Syntax()
    except Syntax:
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
