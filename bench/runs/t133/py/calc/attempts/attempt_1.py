class Syntax(Exception):
    pass


def tokenize(s):
    toks = []
    i = 0
    while i < len(s):
        c = s[i]
        if c in " \t":
            i += 1
        elif "0" <= c <= "9":
            j = i
            while j < len(s) and "0" <= s[j] <= "9":
                j += 1
            toks.append(("n", int(s[i:j])))
            i = j
        elif c in "+-*/()":
            toks.append((c, None))
            i += 1
        else:
            raise Syntax()
    return toks


def parse(toks):
    pos = [0]
    dz = [False]

    def peek():
        return toks[pos[0]][0] if pos[0] < len(toks) else None

    def eat(kind):
        if peek() != kind:
            raise Syntax()
        value = toks[pos[0]][1]
        pos[0] += 1
        return value

    def expr():
        v = term()
        while peek() in ("+", "-"):
            op = peek()
            eat(op)
            r = term()
            v = v + r if op == "+" else v - r
        return v

    def term():
        v = unary()
        while peek() in ("*", "/"):
            op = peek()
            eat(op)
            r = unary()
            if op == "*":
                v = v * r
            elif r == 0:
                dz[0] = True
                v = 0
            else:
                v = v // r
        return v

    def unary():
        if peek() == "-":
            eat("-")
            return -unary()
        return primary()

    def primary():
        t = peek()
        if t == "n":
            return eat("n")
        if t == "(":
            eat("(")
            v = expr()
            eat(")")
            return v
        raise Syntax()

    v = expr()
    if pos[0] != len(toks):
        raise Syntax()
    return v, dz[0]


def main():
    with open("exprs.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    out = []
    total = 0
    for i, line in enumerate(lines, 1):
        try:
            toks = tokenize(line)
            value, div_zero = parse(toks)
        except Syntax:
            out.append(f"{i}: syntax error")
            continue
        if div_zero:
            out.append(f"{i}: division by zero")
            continue
        out.append(f"{i}: {value}")
        total += value
    out.append(f"sum {total}")
    print("\n".join(out))


main()
