import heapq
from collections import deque


def load_grid(path):
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.read().splitlines()]
    return [ln for ln in lines if ln != ""]


def main():
    grid = load_grid("maze.txt")
    rows = len(grid)
    cols = len(grid[0]) if rows else 0

    def cell_at(r, c):
        if 0 <= r < rows and 0 <= c < len(grid[r]):
            return grid[r][c]
        return "#"

    start = None
    end = None
    for r in range(rows):
        for c in range(len(grid[r])):
            ch = grid[r][c]
            if ch == "S":
                start = (r, c)
            elif ch == "E":
                end = (r, c)

    # Cheapest path (Dijkstra). Entering a digit cell costs that digit;
    # entering S or E costs 0; walls are impassable.
    best = None
    if start is not None and end is not None:
        dist = {start: 0}
        heap = [(0, start)]
        while heap:
            d, (r, c) = heapq.heappop(heap)
            if d != dist[(r, c)]:
                continue
            if (r, c) == end:
                best = d
                break
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                ch = cell_at(nr, nc)
                if ch == "#":
                    continue
                cost = int(ch) if ch.isdigit() else 0
                nd = d + cost
                if nd < dist.get((nr, nc), float("inf")):
                    dist[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, (nr, nc)))

    # Plain flood fill over non-wall cells from S (S and E included).
    reachable = 0
    if start is not None:
        seen = {start}
        q = deque([start])
        while q:
            r, c = q.popleft()
            reachable += 1
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if cell_at(nr, nc) == "#" or (nr, nc) in seen:
                    continue
                seen.add((nr, nc))
                q.append((nr, nc))

    # Row with the most walls; first row wins ties.
    max_walls = -1
    max_row = 0
    for r in range(rows):
        count = grid[r].count("#")
        if count > max_walls:
            max_walls = count
            max_row = r

    print(f"size: {rows}x{cols}")
    print(f"cost: {best}" if best is not None else "cost: none")
    print(f"reachable: {reachable}")
    print(f"walls: {max(max_walls, 0)} in row {max_row}")


if __name__ == "__main__":
    main()
