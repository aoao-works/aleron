import heapq
from collections import deque


def main():
    with open('maze.txt', encoding='utf-8') as f:
        text = f.read()
    grid = text.split('\n')
    if grid and grid[-1] == '':
        grid.pop()

    rows = len(grid)
    columns = max((len(r) for r in grid), default=0)
    print(f'size: {rows}x{columns}')

    def cell(r, c):
        line = grid[r]
        return line[c] if c < len(line) else '#'

    start = end = None
    for r in range(rows):
        for c in range(len(grid[r])):
            if grid[r][c] == 'S':
                start = (r, c)
            elif grid[r][c] == 'E':
                end = (r, c)

    def neighbours(r, c):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < columns and cell(nr, nc) != '#':
                yield nr, nc

    def step_cost(r, c):
        ch = cell(r, c)
        if ch == 'E' or ch == 'S':
            return 0
        return int(ch)

    # Cheapest path with Dijkstra.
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
            for nr, nc in neighbours(r, c):
                nd = d + step_cost(nr, nc)
                if nd < dist.get((nr, nc), nd + 1):
                    dist[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, (nr, nc)))

    if best is None:
        print('cost: none')
    else:
        print(f'cost: {best}')

    # Cells reachable from S by flood fill over non-wall cells.
    reachable = 0
    if start is not None:
        seen = {start}
        queue = deque([start])
        while queue:
            r, c = queue.popleft()
            for nb in neighbours(r, c):
                if nb not in seen:
                    seen.add(nb)
                    queue.append(nb)
        reachable = len(seen)
    print(f'reachable: {reachable}')

    wall_counts = [r.count('#') for r in grid]
    most = max(wall_counts, default=0)
    row_index = wall_counts.index(most) if wall_counts else 0
    print(f'walls: {most} in row {row_index}')


main()
