def step(g):
    R = len(g)
    C = len(g[0])
    new = [[False] * C for _ in range(R)]
    for r in range(R):
        for c in range(C):
            n = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    if g[(r + dr) % R][(c + dc) % C]:
                        n += 1
            new[r][c] = n == 3 or (g[r][c] and n == 2)
    return new


def key(g):
    return tuple("".join("#" if x else "." for x in row) for row in g)


def live(g):
    return sum(1 for row in g for x in row if x)


def main():
    with open("grid.txt", encoding="utf-8") as f:
        rows = [line.strip() for line in f if line.strip()]
    grid = [[ch == "#" for ch in row] for row in rows]
    seen = {key(grid): 0}
    counts = [live(grid)]
    repeat = None
    step_no = 0
    while step_no < 300:
        grid = step(grid)
        step_no += 1
        k = key(grid)
        if k in seen:
            repeat = (step_no, seen[k])
            break
        seen[k] = step_no
        counts.append(live(grid))

    out = [("".join("#" if x else "." for x in row)) for row in grid]
    out.append(f"live {live(grid)}")
    if repeat is None:
        out.append("no repeat")
    else:
        out.append(f"step {repeat[0]} repeats step {repeat[1]}")
    most = max(counts)
    at = counts.index(most)
    out.append(f"most {most} at step {at}")
    print("\n".join(out))


main()
