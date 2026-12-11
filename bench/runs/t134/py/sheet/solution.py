import sys

sys.setrecursionlimit(10000)

cells = {}
with open('cells.txt') as f:
    for line in f:
        if '=' not in line:
            continue
        left, right = line.split('=', 1)
        cells[left.strip()] = right.split()

memo = {}
visiting = set()


def value(c):
    if c not in cells:
        return 0
    if c in memo:
        return memo[c]
    if c in visiting:
        return None
    visiting.add(c)
    r = compute(cells[c])
    visiting.discard(c)
    memo[c] = r
    return r


def compute(toks):
    terms = []
    sign = 1
    prod = 1
    for idx, t in enumerate(toks):
        if idx % 2 == 0:
            if t[0].isalpha():
                v = value(t)
            else:
                v = int(t)
            if v is None:
                return None
            prod *= v
        else:
            if t == '*':
                continue
            terms.append(sign * prod)
            sign = 1 if t == '+' else -1
            prod = 1
    terms.append(sign * prod)
    return sum(terms)


names = sorted(cells, key=lambda n: (n[0], int(n[1:])))
vals = {n: value(n) for n in names}

lines = []
total = 0
errs = 0
for n in names:
    v = vals[n]
    if v is None:
        lines.append(f"{n} error")
        errs += 1
    else:
        lines.append(f"{n} {v}")
        total += v

used = set()
for toks in cells.values():
    for t in toks:
        if t[0].isalpha():
            used.add(t)
unused = [n for n in names if n not in used]

lines.append(f"sum {total}")
lines.append(f"errors {errs}")
lines.append(f"unused {' '.join(unused)}".rstrip())
print("\n".join(lines))
