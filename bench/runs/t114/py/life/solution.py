def step(grid):
    rows = len(grid)
    cols = len(grid[0])
    new_rows = []
    for r in range(rows):
        chars = []
        for c in range(cols):
            count = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    if grid[(r + dr) % rows][(c + dc) % cols] == "#":
                        count += 1
            alive = grid[r][c] == "#"
            if alive and count in (2, 3):
                chars.append("#")
            elif not alive and count == 3:
                chars.append("#")
            else:
                chars.append(".")
        new_rows.append("".join(chars))
    return tuple(new_rows)


def live_count(grid):
    return sum(row.count("#") for row in grid)


def main():
    with open("grid.txt", encoding="utf-8") as f:
        grid = tuple(line.strip() for line in f.read().splitlines() if line.strip())

    seen = {grid: 0}
    history = [grid]
    counts = [live_count(grid)]
    repeat = None
    current = grid
    for s in range(1, 301):
        current = step(current)
        if current in seen:
            repeat = (s, seen[current])
            break
        seen[current] = s
        history.append(current)
        counts.append(live_count(current))

    out = list(current)
    out.append(f"live {live_count(current)}")
    if repeat is None:
        out.append("no repeat")
    else:
        out.append(f"step {repeat[0]} repeats step {repeat[1]}")
    best = max(counts)
    best_step = counts.index(best)
    out.append(f"most {best} at step {best_step}")
    print("\n".join(out))


main()
