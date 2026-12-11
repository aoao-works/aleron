with open("grid.txt") as f:
    rows = [line.strip() for line in f.read().splitlines() if line.strip()]
H = len(rows)
W = len(rows[0])


def nxt(g):
    new = []
    for r in range(H):
        line = []
        for c in range(W):
            n = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and g[(r + dr) % H][(c + dc) % W] == "#":
                        n += 1
            alive = g[r][c] == "#"
            line.append("#" if (n == 3 or (alive and n == 2)) else ".")
        new.append("".join(line))
    return tuple(new)


hist = [tuple(rows)]
seen = {hist[0]: 0}
repeat = None
for s in range(1, 301):
    g = nxt(hist[-1])
    if g in seen:
        repeat = (s, seen[g])
        hist.append(g)
        break
    seen[g] = s
    hist.append(g)

counts = [sum(r.count("#") for r in g) for g in hist]
most = max(counts)
most_step = counts.index(most)

out = list(hist[-1])
out.append(f"live {counts[-1]}")
if repeat is None:
    out.append("no repeat")
else:
    out.append(f"step {repeat[0]} repeats step {repeat[1]}")
out.append(f"most {most} at step {most_step}")
print("\n".join(out))
