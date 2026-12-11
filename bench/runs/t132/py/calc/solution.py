class SyntaxErr(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(text):
    tokens = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == " " or ch == "\t":
            i += 1
        elif "0" <= ch <= "9":
            j = i
            while j < n and "0" <= text[j] <= "9":
                j += 1
            tokens.append(("num", int(text[i:j])))
            i = j
        elif ch in "+-*/()":
            tokens.append((ch, None))
            i += 1
        else:
            raise SyntaxErr()
    return tokens


class Parser:
    # expr   := term (('+' | '-') term)*
    # term   := unary (('*' | '/') unary)*
    # unary  := '-' unary | primary
    # primary := number | '(' expr ')'

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos][0]
        return None

    def take(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_expr(self):
        node = self.parse_term()
        while self.peek() in ("+", "-"):
            op = self.take()[0]
            node = ("bin", op, node, self.parse_term())
        return node

    def parse_term(self):
        node = self.parse_unary()
        while self.peek() in ("*", "/"):
            op = self.take()[0]
            node = ("bin", op, node, self.parse_unary())
        return node

    def parse_unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.parse_unary())
        return self.parse_primary()

    def parse_primary(self):
        kind = self.peek()
        if kind == "num":
            return ("num", self.take()[1])
        if kind == "(":
            self.take()
            node = self.parse_expr()
            if self.peek() != ")":
                raise SyntaxErr()
            self.take()
            return node
        raise SyntaxErr()


def parse(text):
    tokens = tokenize(text)
    parser = Parser(tokens)
    tree = parser.parse_expr()
    if parser.pos != len(tokens):
        raise SyntaxErr()
    return tree


def evaluate(node):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "neg":
        return -evaluate(node[1])
    op, left, right = node[1], evaluate(node[2]), evaluate(node[3])
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if right == 0:
        raise DivZero()
    return left // right


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    total = 0
    for number, line in enumerate(lines, 1):
        try:
            tree = parse(line)
        except SyntaxErr:
            print(f"{number}: syntax error")
            continue
        try:
            value = evaluate(tree)
        except DivZero:
            print(f"{number}: division by zero")
            continue
        print(f"{number}: {value}")
        total += value

    print(f"sum {total}")


main()
