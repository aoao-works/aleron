DIGITS = "0123456789"


class SyntaxErr(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(text):
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == " ":
            i += 1
        elif ch in DIGITS:
            j = i
            while j < len(text) and text[j] in DIGITS:
                j += 1
            tokens.append(("num", int(text[i:j])))
            i = j
        elif ch in "+-*/()":
            tokens.append((ch, None))
            i += 1
        else:
            raise SyntaxErr()
    return tokens


# Grammar:
#   expr    := term (('+' | '-') term)*
#   term    := unary (('*' | '/') unary)*
#   unary   := '-' unary | primary
#   primary := NUMBER | '(' expr ')'
# The tree is built first, so any syntax error is found before evaluation.

class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos][0]
        return None

    def take(self):
        kind, value = self.tokens[self.pos]
        self.pos += 1
        return kind, value

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op, _ = self.take()
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ("*", "/"):
            op, _ = self.take()
            node = (op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        kind = self.peek()
        if kind == "num":
            _, value = self.take()
            return ("num", value)
        if kind == "(":
            self.take()
            node = self.expr()
            if self.peek() != ")":
                raise SyntaxErr()
            self.take()
            return node
        raise SyntaxErr()


def build(line):
    tokens = tokenize(line)
    if not tokens:
        raise SyntaxErr()
    parser = Parser(tokens)
    tree = parser.expr()
    if parser.pos != len(tokens):
        raise SyntaxErr()
    return tree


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
    # division rounded down
    if right == 0:
        raise DivZero()
    return left // right


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()

    total = 0
    for n, line in enumerate(lines, 1):
        try:
            tree = build(line)
        except SyntaxErr:
            print("%d: syntax error" % n)
            continue
        try:
            value = evaluate(tree)
        except DivZero:
            print("%d: division by zero" % n)
            continue
        print("%d: %d" % (n, value))
        total += value
    print("sum %d" % total)


main()
