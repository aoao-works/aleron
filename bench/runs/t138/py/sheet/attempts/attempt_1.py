def main():
    cells = {}
    with open("cells.txt", encoding="utf-8") as f:
        for line in f:
            if "=" not in line:
                continue
            left, right = line.split("=", 1)
            cells[left.strip()] = right.split()

    memo = {}
    active = set()

    def value(name):
        if name not in cells:
            return 0
        if name in memo:
            return memo[name]
        if name in active:
            return None
        active.add(name)
        res = evaluate(cells[name])
        active.discard(name)
        memo[name] = res
        return res

    def operand(tok):
        if tok.isdigit():
            return int(tok)
        return value(tok)

    def evaluate(tokens):
        vals = [operand(tok) for tok in tokens[0::2]]
        ops = tokens[1::2]
        if any(v is None for v in vals):
            return None
        total = 0
        sign = 1
        term = vals[0]
        for op, v in zip(ops, vals[1:]):
            if op == "*":
                term *= v
            else:
                total += sign * term
                sign = 1 if op == "+" else -1
                term = v
        total += sign * term
        return total

    names = list(cells.keys())
    ordered = sorted(names, key=lambda n: (n[0], int(n[1:])))
    values = {}
    for n in ordered:
        values[n] = value(n)

    out = []
    total = 0
    errors = 0
    for n in ordered:
        v = values[n]
        if v is None:
            errors += 1
            out.append(f"{n} error")
        else:
            total += v
            out.append(f"{n} {v}")

    used = set()
    for tokens in cells.values():
        for tok in tokens[0::2]:
            if not tok.isdigit():
                used.add(tok)
    unused = [n for n in ordered if n not in used]

    out.append(f"sum {total}")
    out.append(f"errors {errors}")
    out.append(("unused " + " ".join(unused)).rstrip())
    print("\n".join(out))


main()
