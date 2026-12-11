class Bad(Exception):
    pass


def tokenize(text):
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif '0' <= ch <= '9':
            j = i
            while j < len(text) and '0' <= text[j] <= '9':
                j += 1
            tokens.append(text[i:j])
            i = j
        elif ch in '+-*/()':
            tokens.append(ch)
            i += 1
        else:
            raise Bad()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0
        self.division_by_zero = False

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def next(self):
        token = self.peek()
        if token is None:
            raise Bad()
        self.pos += 1
        return token

    def expr(self):
        value = self.term()
        while self.peek() in ('+', '-'):
            op = self.next()
            right = self.term()
            if op == '+':
                value = value + right
            else:
                value = value - right
        return value

    def term(self):
        value = self.unary()
        while self.peek() in ('*', '/'):
            op = self.next()
            right = self.unary()
            if op == '*':
                value = value * right
            elif right == 0:
                self.division_by_zero = True
                value = 0
            else:
                value = value // right
        return value

    def unary(self):
        if self.peek() == '-':
            self.next()
            return -self.unary()
        return self.primary()

    def primary(self):
        token = self.next()
        if token == '(':
            value = self.expr()
            if self.next() != ')':
                raise Bad()
            return value
        if token.isdigit():
            return int(token)
        raise Bad()


class DivisionByZero(Exception):
    pass


def evaluate(text):
    tokens = tokenize(text)
    parser = Parser(tokens)
    value = parser.expr()
    if parser.pos != len(tokens):
        raise Bad()
    if parser.division_by_zero:
        raise DivisionByZero()
    return value


def main():
    with open('exprs.txt', encoding='utf-8') as f:
        lines = f.read().splitlines()

    total = 0
    for number, line in enumerate(lines, start=1):
        try:
            value = evaluate(line)
        except Bad:
            print(f'{number}: syntax error')
            continue
        except DivisionByZero:
            print(f'{number}: division by zero')
            continue
        print(f'{number}: {value}')
        total += value
    print(f'sum {total}')


main()
