def main():
    with open("grid.txt", encoding="utf-8") as f:
        rows = [line.strip() for line in f.read().splitlines() if line.strip()]
    g0 = tuple(rows)
    R = len(g0)
    C = len(g0[0])
    offsets = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]

    def step(g):
        out = []
        for r in range(R):
            row = []
            for c in range(C):
                n = 0
                for dr, dc in offsets:
                    if g[(r + dr) % R][(c + dc) % C] == "#":
                        n += 1
                alive = g[r][c] == "#"
                row.append("#" if n == 3 or (alive and n == 2) else ".")
            out.append("".join(row))
        return tuple(out)

    def live(g):
        return sum(row.count("#") for row in g)

    seen = {g0: 0}
    g = g0
    best = live(g0)
    best_step = 0
    repeat = None
    for s in range(1, 301):
        g = step(g)
        if g in seen:
            repeat = (s, seen[g])
            break
        seen[g] = s
        n = live(g)
        if n > best:
            best = n
            best_step = s

    out = list(g)
    out.append(f"live {live(g)}")
    if repeat:
        out.append(f"step {repeat[0]} repeats step {repeat[1]}")
    else:
        out.append("no repeat")
    out.append(f"most {best} at step {best_step}")
    print("\n".join(out))


main()
