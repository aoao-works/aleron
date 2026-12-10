import sys

sys.setrecursionlimit(100000)

ERR = None


def main():
    formulas = {}
    order = []
    with open("cells.txt", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or "=" not in line:
                continue
            name, _, rhs = line.partition("=")
            name = name.strip()
            if name not in formulas:
                order.append(name)
            formulas[name] = rhs.split()

    value = {}
    state = {}

    def get(name):
        if name not in formulas:
            return 0
        if name in value:
            return value[name]
        if state.get(name) == 1:
            return ERR
        state[name] = 1
        v = compute(formulas[name])
        state[name] = 2
        value[name] = v
        return v

    def operand(tok):
        if tok.isdigit():
            return int(tok)
        return get(tok)

    def compute(tokens):
        terms = []
        sign = 1
        cur = [tokens[0]]
        i = 1
        while i + 1 < len(tokens):
            op = tokens[i]
            nxt = tokens[i + 1]
            if op == "*":
                cur.append(nxt)
            else:
                terms.append((sign, cur))
                sign = 1 if op == "+" else -1
                cur = [nxt]
            i += 2
        terms.append((sign, cur))
        total = 0
        error = False
        for sg, ops in terms:
            prod = 1
            for tok in ops:
                v = operand(tok)
                if v is ERR:
                    error = True
                else:
                    prod *= v
            if not error:
                total += sg * prod
        return ERR if error else total

    def key(name):
        return (name[0], int(name[1:]))

    names = sorted(order, key=key)
    used = set()
    for toks in formulas.values():
        for tok in toks[0::2]:
            if not tok.isdigit():
                used.add(tok)

    out = []
    total = 0
    errors = 0
    for name in names:
        v = get(name)
        if v is ERR:
            errors += 1
            out.append(f"{name} error")
        else:
            total += v
            out.append(f"{name} {v}")
    out.append(f"sum {total}")
    out.append(f"errors {errors}")
    unused = [n for n in names if n not in used]
    out.append(("unused " + " ".join(unused)).rstrip())
    print("\n".join(out))


main()
