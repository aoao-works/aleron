class Bad(Exception):
    pass


class DivZero(Exception):
    pass


def tokenize(s):
    toks = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == " ":
            i += 1
            continue
        if "0" <= c <= "9":
            j = i
            while j < n and "0" <= s[j] <= "9":
                j += 1
            toks.append(("num", int(s[i:j])))
            i = j
            continue
        if c in "+-*/()":
            toks.append((c, None))
            i += 1
            continue
        raise Bad()
    return toks


def parse(toks):
    pos = [0]

    def peek():
        if pos[0] < len(toks):
            return toks[pos[0]][0]
        return None

    def expr():
        node = term()
        while peek() in ("+", "-"):
            op = peek()
            pos[0] += 1
            node = (op, node, term())
        return node

    def term():
        node = unary()
        while peek() in ("*", "/"):
            op = peek()
            pos[0] += 1
            node = (op, node, unary())
        return node

    def unary():
        if peek() == "-":
            pos[0] += 1
            return ("neg", unary())
        return primary()

    def primary():
        t = peek()
        if t == "num":
            val = toks[pos[0]][1]
            pos[0] += 1
            return ("num", val)
        if t == "(":
            pos[0] += 1
            node = expr()
            if peek() != ")":
                raise Bad()
            pos[0] += 1
            return node
        raise Bad()

    node = expr()
    if pos[0] != len(toks):
        raise Bad()
    return node


def evaluate(node):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "neg":
        return -evaluate(node[1])
    a = evaluate(node[1])
    b = evaluate(node[2])
    if kind == "+":
        return a + b
    if kind == "-":
        return a - b
    if kind == "*":
        return a * b
    # division, rounded down
    if b == 0:
        raise DivZero()
    return a // b


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    total = 0
    out = []
    for idx, line in enumerate(lines, 1):
        try:
            node = parse(tokenize(line))
        except (Bad, IndexError):
            out.append(f"{idx}: syntax error")
            continue
        try:
            value = evaluate(node)
        except DivZero:
            out.append(f"{idx}: division by zero")
            continue
        total += value
        out.append(f"{idx}: {value}")
    out.append(f"sum {total}")
    print("\n".join(out))


main()
