import heapq
from collections import deque


def main():
    with open("maze.txt", encoding="utf-8") as f:
        grid = f.read().splitlines()
    grid = [row for row in grid if row != ""]

    rows = len(grid)
    cols = max(len(row) for row in grid) if grid else 0
    print("size: %dx%d" % (rows, cols))

    start = end = None
    for r in range(rows):
        for c in range(len(grid[r])):
            if grid[r][c] == "S":
                start = (r, c)
            elif grid[r][c] == "E":
                end = (r, c)

    def is_wall(r, c):
        return grid[r][c] == "#"

    def neighbours(r, c):
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < len(grid[nr]):
                yield nr, nc

    def step_cost(r, c):
        ch = grid[r][c]
        if ch == "E":
            return 0
        return int(ch)

    # cheapest path: cost of entering each cell
    best = {start: 0}
    heap = [(0, start)]
    answer = None
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if d != best.get((r, c)):
            continue
        if (r, c) == end:
            answer = d
            break
        for nr, nc in neighbours(r, c):
            if is_wall(nr, nc) or grid[nr][nc] == "S":
                continue
            nd = d + step_cost(nr, nc)
            if nd < best.get((nr, nc), float("inf")):
                best[(nr, nc)] = nd
                heapq.heappush(heap, (nd, (nr, nc)))

    if answer is None:
        print("cost: none")
    else:
        print("cost: %d" % answer)

    # reachable cells from S (S and E included)
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nr, nc in neighbours(r, c):
            if is_wall(nr, nc) or (nr, nc) in seen:
                continue
            seen.add((nr, nc))
            queue.append((nr, nc))
    print("reachable: %d" % len(seen))

    best_row = 0
    best_walls = -1
    for r in range(rows):
        w = grid[r].count("#")
        if w > best_walls:
            best_walls = w
            best_row = r
    print("walls: %d in row %d" % (best_walls, best_row))


main()
