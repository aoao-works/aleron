import re


def parse(s):
    toks, i = re.findall(r"\d+|\S", s), 0

    def peek():
        return toks[i] if i < len(toks) else None

    def unary():
        nonlocal i
        t = peek()
        i += 1
        if t == "-":
            return ("neg", unary())
        if t == "(":
            v = add()
            if peek() != ")":
                raise SyntaxError
            i += 1
            return v
        if t is None or not t.isdigit():
            raise SyntaxError
        return int(t)

    def mul():
        nonlocal i
        v = unary()
        while peek() in ("*", "/"):
            op = peek()
            i += 1
            v = (op, v, unary())
        return v

    def add():
        nonlocal i
        v = mul()
        while peek() in ("+", "-"):
            op = peek()
            i += 1
            v = (op, v, mul())
        return v
    v = add()
    if i < len(toks):
        raise SyntaxError
    return v


def value(v):
    if isinstance(v, int):
        return v
    if v[0] == "neg":
        return -value(v[1])
    a, b = value(v[1]), value(v[2])
    return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a // b}[v[0]]()


total = 0
for n, line in enumerate(open("exprs.txt").read().splitlines(), 1):
    try:
        v = value(parse(line))
        total += v
        print(f"{n}: {v}")
    except SyntaxError:
        print(f"{n}: syntax error")
    except ZeroDivisionError:
        print(f"{n}: division by zero")
print("sum", total)
