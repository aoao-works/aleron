def main():
    with open('grid.txt', encoding='utf-8') as f:
        text_rows = f.read().splitlines()

    rows = len(text_rows)
    cols = len(text_rows[0])
    live = frozenset(
        (r, c)
        for r, line in enumerate(text_rows)
        for c, ch in enumerate(line)
        if ch == '#'
    )

    seen = {live: 0}
    counts_by_step = [len(live)]
    current = live
    repeat_of = None
    last_step = 0

    for step in range(1, 301):
        neighbours = {}
        for r, c in current:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    cell = ((r + dr) % rows, (c + dc) % cols)
                    neighbours[cell] = neighbours.get(cell, 0) + 1

        following = frozenset(
            cell
            for cell, n in neighbours.items()
            if n == 3 or (n == 2 and cell in current)
        )
        last_step = step
        counts_by_step.append(len(following))
        current = following
        if following in seen:
            repeat_of = seen[following]
            break
        seen[following] = step

    for r in range(rows):
        print(''.join('#' if (r, c) in current else '.' for c in range(cols)))
    print(f'live {len(current)}')
    if repeat_of is None:
        print('no repeat')
    else:
        print(f'step {last_step} repeats step {repeat_of}')

    most = max(counts_by_step)
    most_step = counts_by_step.index(most)
    print(f'most {most} at step {most_step}')


main()
