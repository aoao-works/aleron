def step(grid):
    h, w = len(grid), len(grid[0])
    new = [[0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            n = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy != 0 or dx != 0:
                        n += grid[(y + dy) % h][(x + dx) % w]
            if n == 3 or (n == 2 and grid[y][x] == 1):
                new[y][x] = 1
    return new


grid = [[1 if (x * 7 + y * 13) % 5 == 0 else 0 for x in range(64)] for y in range(64)]
for _ in range(40):
    grid = step(grid)
print(f"alive={sum(sum(row) for row in grid)}")
