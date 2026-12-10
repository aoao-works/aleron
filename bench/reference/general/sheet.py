cells = {}
for line in open("cells.txt"):
    name, _, formula = line.strip().partition(" = ")
    if name:
        cells[name] = formula.split()
values, busy = {}, set()
def atom(t):
    return int(t) if t.isdigit() else value(t)
def value(c):
    if c not in cells: return 0
    if c in values: return values[c]
    if c in busy: return None
    busy.add(c)
    total, sign, term = 0, 1, None
    bad = False
    toks = cells[c]
    op = "+"
    parts = []
    for k, t in enumerate(toks):
        if k % 2: op = t; continue
        v = atom(t)
        if v is None: bad = True; v = 0
        if op == "*": parts[-1] *= v
        else: parts.append(-v if op == "-" else v)
    busy.discard(c)
    return None if bad else sum(parts)
# an error: reaches itself, or reaches a cell that does
def uses(c): return {t for t in cells.get(c, []) if t[0].isalpha()}
reach = {}
for c in cells:
    seen, todo = set(), list(uses(c))
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x); todo += uses(x)
    reach[c] = seen
cyc = {c for c in cells if c in reach[c]}
err = {c for c in cells if c in cyc or reach[c] & cyc}
order = sorted(cells, key=lambda c: (c[0], int(c[1:])))
total = 0
used = set().union(*(uses(c) for c in cells))
for c in order:
    if c in err: print(c, "error")
    else:
        v = value(c); values[c] = v; total += v
        print(c, v)
print("sum", total)
print("errors", len(err))
print("unused", " ".join(c for c in order if c not in used))
