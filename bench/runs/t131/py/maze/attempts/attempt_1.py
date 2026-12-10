import heapq
from collections import deque


def main():
    with open("maze.txt", encoding="utf-8") as f:
        grid = f.read().splitlines()

    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    print(f"size: {rows}x{cols}")

    start = end = None
    for r in range(rows):
        for c in range(len(grid[r])):
            if grid[r][c] == "S":
                start = (r, c)
            elif grid[r][c] == "E":
                end = (r, c)

    def open_cell(r, c):
        return 0 <= r < rows and 0 <= c < len(grid[r]) and grid[r][c] != "#"

    def neighbours(r, c):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if open_cell(nr, nc):
                yield nr, nc

    # Cheapest path (Dijkstra). Entering a cell costs its digit; E costs 0.
    best = {start: 0}
    heap = [(0, start)]
    while heap:
        cost, (r, c) = heapq.heappop(heap)
        if cost > best.get((r, c), cost):
            continue
        for nr, nc in neighbours(r, c):
            ch = grid[nr][nc]
            step = int(ch) if ch.isdigit() else 0
            if ch == "E":
                step = 0
            new_cost = cost + step
            if new_cost < best.get((nr, nc), new_cost + 1):
                best[(nr, nc)] = new_cost
                heapq.heappush(heap, (new_cost, (nr, nc)))

    if end is not None and end in best:
        print(f"cost: {best[end]}")
    else:
        print("cost: none")

    # Cells reachable from S, ignoring costs.
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nr, nc in neighbours(r, c):
            if (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))
    print(f"reachable: {len(seen)}")

    most_walls = -1
    most_row = 0
    for index, row in enumerate(grid):
        walls = row.count("#")
        if walls > most_walls:
            most_walls = walls
            most_row = index
    print(f"walls: {most_walls} in row {most_row}")


main()
