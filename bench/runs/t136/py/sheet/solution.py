order = []
cells = {}
with open("cells.txt") as f:
    for line in f.read().splitlines():
        if not line.strip():
            continue
        left, right = line.split("=", 1)
        name = left.strip()
        if name not in cells:
            order.append(name)
        cells[name] = right.split()

memo = {}
visiting = set()


def operand(tok):
    if tok[0].isalpha():
        return value(tok)
    return int(tok)


def evaluate(tokens):
    # None means error
    total = 0
    sign = 1
    prod = 1
    for idx, tok in enumerate(tokens):
        if idx % 2 == 0:
            v = operand(tok)
            prod = None if (prod is None or v is None) else prod * v
        elif tok == "*":
            continue
        else:
            total = None if (total is None or prod is None) else total + sign * prod
            sign = 1 if tok == "+" else -1
            prod = 1
    return None if (total is None or prod is None) else total + sign * prod


def value(name):
    if name not in cells:
        return 0
    if name in memo:
        return memo[name]
    if name in visiting:
        return None
    visiting.add(name)
    v = evaluate(cells[name])
    visiting.discard(name)
    memo[name] = v
    return v


def sort_key(name):
    return (name[0], int(name[1:]))


used = set()
for name in cells:
    for idx, tok in enumerate(cells[name]):
        if idx % 2 == 0 and tok[0].isalpha():
            used.add(tok)

names = sorted(cells, key=sort_key)
out = []
total = 0
errors = 0
for name in names:
    v = value(name)
    if v is None:
        errors += 1
        out.append(f"{name} error")
    else:
        total += v
        out.append(f"{name} {v}")

unused = [name for name in names if name not in used]
out.append(f"sum {total}")
out.append(f"errors {errors}")
out.append("unused" + "".join(" " + x for x in unused))
print("\n".join(out))
