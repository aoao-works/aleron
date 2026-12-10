def step(grid):
    rows = len(grid)
    cols = len(grid[0])
    new = []
    for r in range(rows):
        out = []
        for c in range(cols):
            count = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    if grid[(r + dr) % rows][(c + dc) % cols] == '#':
                        count += 1
            alive = grid[r][c] == '#'
            if alive and count in (2, 3):
                out.append('#')
            elif not alive and count == 3:
                out.append('#')
            else:
                out.append('.')
        new.append(''.join(out))
    return tuple(new)


def live_count(grid):
    return sum(row.count('#') for row in grid)


def main():
    with open('grid.txt', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    while lines and lines[-1] == '':
        lines.pop()
    grid = tuple(lines)

    seen = {grid: 0}
    history_counts = [live_count(grid)]
    repeat = None

    for s in range(1, 301):
        grid = step(grid)
        history_counts.append(live_count(grid))
        if grid in seen:
            repeat = (s, seen[grid])
            break
        seen[grid] = s

    for row in grid:
        print(row)
    print(f'live {live_count(grid)}')
    if repeat is None:
        print('no repeat')
    else:
        print(f'step {repeat[0]} repeats step {repeat[1]}')

    most = max(history_counts)
    most_step = history_counts.index(most)
    print(f'most {most} at step {most_step}')


main()
