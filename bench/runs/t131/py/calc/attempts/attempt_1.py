class SyntaxProblem(Exception):
    pass


class DivisionProblem(Exception):
    pass


DIGITS = "0123456789"


def tokenize(text):
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in DIGITS:
            j = i
            while j < len(text) and text[j] in DIGITS:
                j += 1
            tokens.append(("num", int(text[i:j])))
            i = j
        elif ch in "+-*/()":
            tokens.append(("op", ch))
            i += 1
        else:
            raise SyntaxProblem()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek_op(self):
        if self.pos < len(self.tokens) and self.tokens[self.pos][0] == "op":
            return self.tokens[self.pos][1]
        return None

    def expr(self):
        node = self.term()
        while self.peek_op() in ("+", "-"):
            op = self.peek_op()
            self.pos += 1
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek_op() in ("*", "/"):
            op = self.peek_op()
            self.pos += 1
            node = (op, node, self.unary())
        return node

    def unary(self):
        if self.peek_op() == "-":
            self.pos += 1
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        if self.pos >= len(self.tokens):
            raise SyntaxProblem()
        kind, value = self.tokens[self.pos]
        if kind == "num":
            self.pos += 1
            return ("num", value)
        if value == "(":
            self.pos += 1
            node = self.expr()
            if self.peek_op() != ")":
                raise SyntaxProblem()
            self.pos += 1
            return node
        raise SyntaxProblem()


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
    if right == 0:
        raise DivisionProblem()
    return left // right


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    total = 0
    for number, line in enumerate(lines, start=1):
        try:
            tokens = tokenize(line)
            parser = Parser(tokens)
            tree = parser.expr()
            if parser.pos != len(tokens):
                raise SyntaxProblem()
        except SyntaxProblem:
            print(f"{number}: syntax error")
            continue
        try:
            value = evaluate(tree)
        except DivisionProblem:
            print(f"{number}: division by zero")
            continue
        total += value
        print(f"{number}: {value}")

    print(f"sum {total}")


main()
