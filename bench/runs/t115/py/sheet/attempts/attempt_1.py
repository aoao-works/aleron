import sys

sys.setrecursionlimit(10000)


def main():
    formulas = {}
    for line in open('cells.txt', encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        name, formula = line.split('=', 1)
        formulas[name.strip()] = formula.split()

    def key(name):
        return (name[0], int(name[1:]))

    cells = sorted(formulas, key=key)
    state = {}
    vals = {}

    def value(name):
        if name not in formulas:
            return 0
        st = state.get(name, 0)
        if st == 2:
            return vals[name]
        if st == 1:
            return None
        state[name] = 1
        items = []
        bad = False
        for tok in formulas[name]:
            if tok in ('+', '-', '*'):
                items.append(tok)
            elif tok[0].isdigit():
                items.append(int(tok))
            else:
                v = value(tok)
                if v is None:
                    bad = True
                else:
                    items.append(v)
        if bad:
            vals[name] = None
        else:
            total = 0
            sign = 1
            term = items[0]
            i = 1
            while i < len(items):
                op = items[i]
                x = items[i + 1]
                if op == '*':
                    term *= x
                else:
                    total += sign * term
                    sign = 1 if op == '+' else -1
                    term = x
                i += 2
            total += sign * term
            vals[name] = total
        state[name] = 2
        return vals[name]

    for n in cells:
        value(n)

    referenced = set()
    for f in formulas.values():
        for tok in f:
            if tok[0].isalpha():
                referenced.add(tok)

    out = []
    total = 0
    errors = 0
    for n in cells:
        v = vals[n]
        if v is None:
            out.append(f"{n} error")
            errors += 1
        else:
            out.append(f"{n} {v}")
            total += v
    out.append(f"sum {total}")
    out.append(f"errors {errors}")
    unused = [n for n in cells if n not in referenced]
    out.append(("unused " + " ".join(unused)).rstrip())
    print("\n".join(out))


main()
