import heapq
from collections import deque


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def cost_of(ch):
    if ch == "#":
        return None
    if ch.isdigit():
        return int(ch)
    return 0


def main():
    grid = read_lines("maze.txt")
    rows = len(grid)
    cols = len(grid[0]) if rows else 0

    start = end = None
    for r in range(rows):
        for c in range(len(grid[r])):
            if grid[r][c] == "S":
                start = (r, c)
            elif grid[r][c] == "E":
                end = (r, c)

    def neighbours(r, c):
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < len(grid[nr]):
                yield nr, nc

    # Cheapest path (Dijkstra); entering a cell costs its digit, E costs 0.
    best = {start: 0}
    heap = [(0, start)]
    answer = None
    while heap:
        d, cell = heapq.heappop(heap)
        if d > best.get(cell, float("inf")):
            continue
        if cell == end:
            answer = d
            break
        r, c = cell
        for nr, nc in neighbours(r, c):
            step = cost_of(grid[nr][nc])
            if step is None:
                continue
            nd = d + step
            if nd < best.get((nr, nc), float("inf")):
                best[(nr, nc)] = nd
                heapq.heappush(heap, (nd, (nr, nc)))

    # Reachable cells (flood fill over non-wall cells).
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nr, nc in neighbours(r, c):
            if grid[nr][nc] != "#" and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))

    walls_best = -1
    walls_row = 0
    for r in range(rows):
        count = grid[r].count("#")
        if count > walls_best:
            walls_best = count
            walls_row = r

    print(f"size: {rows}x{cols}")
    if answer is None:
        print("cost: none")
    else:
        print(f"cost: {answer}")
    print(f"reachable: {len(seen)}")
    print(f"walls: {walls_best} in row {walls_row}")


main()
