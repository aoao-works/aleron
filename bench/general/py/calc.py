class ParseError(Exception):
    pass


def tokenize(s):
    toks, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c.isdigit():
            j = i
            while j < len(s) and (s[j].isdigit() or s[j] == "."):
                j += 1
            toks.append(s[i:j])
            i = j
        elif c in "+-*/()":
            toks.append(c)
            i += 1
        else:
            raise ParseError(f"unexpected {c}")
    return toks


def expr(toks, i):
    left, i = term(toks, i)
    while i < len(toks) and toks[i] in "+-":
        right, j = term(toks, i + 1)
        left = left + right if toks[i] == "+" else left - right
        i = j
    return left, i


def term(toks, i):
    left, i = atom(toks, i)
    while i < len(toks) and toks[i] in "*/":
        right, j = atom(toks, i + 1)
        if toks[i] == "/" and right == 0:
            raise ParseError("division by zero")
        left = left * right if toks[i] == "*" else left / right
        i = j
    return left, i


def atom(toks, i):
    if i >= len(toks):
        raise ParseError("unexpected end")
    if toks[i] == "(":
        v, i = expr(toks, i + 1)
        if i >= len(toks) or toks[i] != ")":
            raise ParseError("expected )")
        return v, i + 1
    if toks[i][0].isdigit():
        return float(toks[i]), i + 1
    raise ParseError(f"unexpected {toks[i]}")


def evaluate(s):
    toks = tokenize(s)
    v, i = expr(toks, 0)
    if i < len(toks):
        raise ParseError(f"unexpected {toks[i]}")
    return v


for s in ["1 + 2 * 3", "(1 + 2) * 3", "10 / 4 - 1", "2 * (3 + 4) * 5", "1 / 0", "1 + $", "(1 + 2", "7 7"]:
    try:
        print(f"{s} = {evaluate(s):g}")
    except ParseError as e:
        print(f"{s} : error: {e}")
