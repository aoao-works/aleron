def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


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
        elif "0" <= ch <= "9":
            j = i
            while j < len(s) and "0" <= s[j] <= "9":
                j += 1
            toks.append(("num", int(s[i:j])))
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

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.toks[self.pos][0]
            self.pos += 1
            node = ("bin", op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ("*", "/"):
            op = self.toks[self.pos][0]
            self.pos += 1
            node = ("bin", op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == "-":
            self.pos += 1
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        kind = self.peek()
        if kind == "num":
            value = self.toks[self.pos][1]
            self.pos += 1
            return ("num", value)
        if kind == "(":
            self.pos += 1
            node = self.expr()
            if self.peek() != ")":
                raise SyntaxErr()
            self.pos += 1
            return node
        raise SyntaxErr()


def parse(s):
    toks = tokenize(s)
    parser = Parser(toks)
    node = parser.expr()
    if parser.pos != len(toks):
        raise SyntaxErr()
    return node


def ev(node):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "neg":
        return -ev(node[1])
    op = node[1]
    a = ev(node[2])
    b = ev(node[3])
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if b == 0:
        raise DivZero()
    return a // b


def main():
    total = 0
    for i, line in enumerate(read_lines("exprs.txt"), 1):
        try:
            node = parse(line)
            value = ev(node)
        except SyntaxErr:
            print(f"{i}: syntax error")
            continue
        except DivZero:
            print(f"{i}: division by zero")
            continue
        print(f"{i}: {value}")
        total += value
    print(f"sum {total}")


main()
