import heapq


def main():
    with open("maze.txt", encoding="utf-8") as f:
        grid = f.read().split("\n")
    if grid and grid[-1] == "":
        grid.pop()

    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    print(f"size: {rows}x{cols}")

    start = end = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "S":
                start = (r, c)
            elif ch == "E":
                end = (r, c)

    def cell_cost(ch):
        if ch == "#":
            return None
        if ch.isdigit():
            return int(ch)
        return 0  # S, E and anything else cost nothing to step onto

    dist = {}
    if start is not None:
        dist[start] = 0
        heap = [(0, start)]
        while heap:
            d, (r, c) = heapq.heappop(heap)
            if d > dist[(r, c)]:
                continue
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < len(grid[nr])):
                    continue
                w = cell_cost(grid[nr][nc])
                if w is None:
                    continue
                nd = d + w
                if nd < dist.get((nr, nc), float("inf")):
                    dist[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, (nr, nc)))

    if end is not None and end in dist:
        print(f"cost: {dist[end]}")
    else:
        print("cost: none")

    print(f"reachable: {len(dist)}")

    wall_counts = [row.count("#") for row in grid]
    best_row = max(range(rows), key=lambda r: wall_counts[r])
    print(f"walls: {wall_counts[best_row]} in row {best_row}")


main()
