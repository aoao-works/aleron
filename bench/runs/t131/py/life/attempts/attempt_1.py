def step(grid):
    rows = len(grid)
    cols = len(grid[0])
    out = []
    for r in range(rows):
        row = []
        for c in range(cols):
            neighbours = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    if grid[(r + dr) % rows][(c + dc) % cols] == "#":
                        neighbours += 1
            alive = grid[r][c] == "#"
            if neighbours == 3 or (alive and neighbours == 2):
                row.append("#")
            else:
                row.append(".")
        out.append("".join(row))
    return tuple(out)


def live_count(grid):
    return sum(row.count("#") for row in grid)


def main():
    with open("grid.txt", encoding="utf-8") as f:
        initial = tuple(f.read().splitlines())

    grids = [initial]
    index = {initial: 0}
    repeat = None
    last = initial
    for s in range(1, 301):
        nxt = step(grids[-1])
        if nxt in index:
            repeat = (s, index[nxt])
            last = nxt
            break
        index[nxt] = s
        grids.append(nxt)
        last = nxt

    for row in last:
        print(row)
    print(f"live {live_count(last)}")
    if repeat is None:
        print("no repeat")
    else:
        print(f"step {repeat[0]} repeats step {repeat[1]}")

    most = -1
    most_step = 0
    for s, grid in enumerate(grids):
        count = live_count(grid)
        if count > most:
            most = count
            most_step = s
    print(f"most {most} at step {most_step}")


main()
