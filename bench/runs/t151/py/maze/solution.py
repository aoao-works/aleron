import heapq


def cell_cost(ch):
    if '1' <= ch <= '9':
        return int(ch)
    return 0


def main():
    with open('maze.txt', encoding='utf-8') as f:
        grid = f.read().splitlines()

    rows = len(grid)
    start = None
    end = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == 'S':
                start = (r, c)
            elif ch == 'E':
                end = (r, c)

    best = {start: 0}
    heap = [(0, start)]
    while heap:
        dist, (r, c) = heapq.heappop(heap)
        if dist > best[(r, c)]:
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < len(grid[nr])):
                continue
            ch = grid[nr][nc]
            if ch == '#':
                continue
            new_dist = dist + cell_cost(ch)
            if (nr, nc) not in best or new_dist < best[(nr, nc)]:
                best[(nr, nc)] = new_dist
                heapq.heappush(heap, (new_dist, (nr, nc)))

    print(f'size: {rows}x{len(grid[0])}')
    if end in best:
        print(f'cost: {best[end]}')
    else:
        print('cost: none')
    print(f'reachable: {len(best)}')

    walls_per_row = [row.count('#') for row in grid]
    most_row = 0
    for r in range(rows):
        if walls_per_row[r] > walls_per_row[most_row]:
            most_row = r
    print(f'walls: {walls_per_row[most_row]} in row {most_row}')


main()
