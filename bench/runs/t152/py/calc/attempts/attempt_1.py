import re


class SyntaxProblem(Exception):
    pass


TOKEN = re.compile(r'\s*(?:([0-9]+)|(.))')


def tokenize(line):
    tokens = []
    pos = 0
    line = line.rstrip('\r')
    while pos < len(line):
        if line[pos].isspace():
            pos += 1
            continue
        m = TOKEN.match(line, pos)
        if m.group(1) is not None:
            tokens.append(('num', int(m.group(1))))
            pos = m.end()
        else:
            ch = m.group(2)
            if ch not in '+-*/()':
                raise SyntaxProblem()
            tokens.append((ch, None))
            pos = m.end()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def expr(self):
        node = self.term()
        while self.peek() in ('+', '-'):
            op = self.take()[0]
            node = ('bin', op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.peek() in ('*', '/'):
            op = self.take()[0]
            node = ('bin', op, node, self.unary())
        return node

    def unary(self):
        if self.peek() == '-':
            self.take()
            return ('neg', self.unary())
        return self.primary()

    def primary(self):
        kind = self.peek()
        if kind == 'num':
            return ('num', self.take()[1])
        if kind == '(':
            self.take()
            node = self.expr()
            if self.peek() != ')':
                raise SyntaxProblem()
            self.take()
            return node
        raise SyntaxProblem()


def parse(line):
    tokens = tokenize(line)
    if not tokens:
        raise SyntaxProblem()
    parser = Parser(tokens)
    tree = parser.expr()
    if parser.pos != len(tokens):
        raise SyntaxProblem()
    return tree


def evaluate(node):
    kind = node[0]
    if kind == 'num':
        return node[1]
    if kind == 'neg':
        return -evaluate(node[1])
    _, op, left, right = node
    a = evaluate(left)
    b = evaluate(right)
    if op == '+':
        return a + b
    if op == '-':
        return a - b
    if op == '*':
        return a * b
    if b == 0:
        raise ZeroDivisionError
    return a // b


def main():
    with open('exprs.txt', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()

    total = 0
    for number, line in enumerate(lines, start=1):
        try:
            tree = parse(line)
        except SyntaxProblem:
            print(f'{number}: syntax error')
            continue
        try:
            value = evaluate(tree)
        except ZeroDivisionError:
            print(f'{number}: division by zero')
            continue
        print(f'{number}: {value}')
        total += value

    print(f'sum {total}')


main()
