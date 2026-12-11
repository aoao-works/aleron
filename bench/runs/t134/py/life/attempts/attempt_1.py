with open('grid.txt') as f:
    lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]

R = len(lines)
C = len(lines[0])
g = [[ch == '#' for ch in ln] for ln in lines]


def step(g):
    new = []
    for r in range(R):
        row = []
        for c in range(C):
            n = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    if g[(r + dr) % R][(c + dc) % C]:
                        n += 1
            alive = g[r][c]
            row.append(n == 3 or (alive and n == 2))
        new.append(row)
    return new


def key(g):
    return tuple(tuple(row) for row in g)


def live(g):
    return sum(sum(1 for x in row if x) for row in g)


states = {key(g): 0}
counts = [live(g)]
cur = g
repeat = None
for s in range(1, 301):
    cur = step(cur)
    counts.append(live(cur))
    k = key(cur)
    if k in states:
        repeat = (s, states[k])
        break
    states[k] = s

out = []
for row in cur:
    out.append(''.join('#' if x else '.' for x in row))
out.append(f"live {live(cur)}")
if repeat:
    out.append(f"step {repeat[0]} repeats step {repeat[1]}")
else:
    out.append("no repeat")
m = max(counts)
out.append(f"most {m} at step {counts.index(m)}")
print("\n".join(out))
