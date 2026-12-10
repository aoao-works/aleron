ERR = None


def main():
    formulas = {}
    order = []
    with open("cells.txt", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            name, _, rhs = line.partition("=")
            name = name.strip()
            formulas[name] = rhs.split()
            order.append(name)

    def key(name):
        return (name[0], int(name[1:]))

    cells = sorted(order, key=key)
    memo = {}
    visiting = set()

    def value(c):
        if c not in formulas:
            return 0
        if c in memo:
            return memo[c]
        if c in visiting:
            return ERR
        visiting.add(c)
        toks = formulas[c]
        vals = []
        for i, t in enumerate(toks):
            if i % 2 == 0:
                vals.append(int(t) if t.isdigit() else value(t))
        visiting.discard(c)
        if any(v is ERR for v in vals):
            res = ERR
        else:
            parts = []
            for i, t in enumerate(toks):
                if i % 2 == 0:
                    parts.append(str(vals[i // 2]))
                else:
                    parts.append(t)
            res = eval(" ".join(parts))
        memo[c] = res
        return res

    results = {c: value(c) for c in cells}

    used = set()
    for toks in formulas.values():
        for i, t in enumerate(toks):
            if i % 2 == 0 and not t.isdigit():
                used.add(t)

    out = []
    total = 0
    errors = 0
    for c in cells:
        v = results[c]
        if v is ERR:
            out.append(f"{c} error")
            errors += 1
        else:
            out.append(f"{c} {v}")
            total += v
    out.append(f"sum {total}")
    out.append(f"errors {errors}")
    unused = [c for c in cells if c not in used]
    out.append(("unused " + " ".join(unused)).rstrip())
    print("\n".join(out))


if __name__ == "__main__":
    main()
