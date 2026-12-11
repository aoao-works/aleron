def step(grid):
    rows = len(grid)
    cols = len(grid[0])
    nxt = []
    for r in range(rows):
        out = []
        for c in range(cols):
            n = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    if grid[(r + dr) % rows][(c + dc) % cols] == "#":
                        n += 1
            alive = grid[r][c] == "#"
            if alive and n in (2, 3):
                out.append("#")
            elif not alive and n == 3:
                out.append("#")
            else:
                out.append(".")
        nxt.append(tuple(out))
    return tuple(nxt)


def live_count(grid):
    return sum(row.count("#") for row in grid)


def main():
    with open("grid.txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    lines = [line for line in lines if line != ""]

    current = tuple(tuple(line) for line in lines)
    seen = {current: 0}
    counts = [live_count(current)]
    repeat = None

    for s in range(1, 301):
        nxt = step(current)
        counts.append(live_count(nxt))
        if nxt in seen:
            repeat = (s, seen[nxt])
            current = nxt
            break
        seen[nxt] = s
        current = nxt

    for row in current:
        print("".join(row))
    print("live %d" % live_count(current))
    if repeat is None:
        print("no repeat")
    else:
        print("step %d repeats step %d" % repeat)

    best = max(counts)
    best_step = counts.index(best)
    print("most %d at step %d" % (best, best_step))


main()
