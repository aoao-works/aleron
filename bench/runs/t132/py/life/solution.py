def main():
    with open("grid.txt", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    rows = len(lines)
    cols = len(lines[0]) if rows else 0
    grid = [[ch == "#" for ch in line] for line in lines]

    def step(g):
        new = []
        for r in range(rows):
            out = []
            for c in range(cols):
                n = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        if g[(r + dr) % rows][(c + dc) % cols]:
                            n += 1
                alive = g[r][c]
                out.append(n == 3 or (alive and n == 2))
            new.append(out)
        return new

    def key(g):
        return tuple(tuple(row) for row in g)

    def live(g):
        return sum(sum(row) for row in g)

    current = grid
    seen = {key(grid): 0}
    counts = [live(grid)]
    last = grid
    repeat = None

    for s in range(1, 301):
        nxt = step(current)
        k = key(nxt)
        counts.append(live(nxt))
        last = nxt
        if k in seen:
            repeat = (s, seen[k])
            break
        seen[k] = s
        current = nxt

    for row in last:
        print("".join("#" if v else "." for v in row))
    print(f"live {live(last)}")
    if repeat is None:
        print("no repeat")
    else:
        print(f"step {repeat[0]} repeats step {repeat[1]}")

    most = max(counts)
    print(f"most {most} at step {counts.index(most)}")


main()
