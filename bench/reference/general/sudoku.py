def solve(rows, cols, boxes, empty, grid, found):
    if not empty:
        found.append([r[:] for r in grid])
        return len(found) > 1
    best, where = None, 0
    for i, (r, c) in enumerate(empty):
        can = 511 & ~(rows[r] | cols[c] | boxes[r // 3 * 3 + c // 3])
        if best is None or can.bit_count() < best.bit_count():
            best, where = can, i
            if can.bit_count() < 2:
                break
    r, c = empty.pop(where)
    b = r // 3 * 3 + c // 3
    for d in range(1, 10):
        bit = 1 << d - 1
        if best & bit:
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            grid[r][c] = d
            stop = solve(rows, cols, boxes, empty, grid, found)
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            if stop:
                return True
    empty.insert(where, (r, c))
    return False


n = m = 0
for k, block in enumerate(open("puzzles.txt", encoding="utf-8").read().strip().split("\n\n"), 1):
    m += 1
    lines = block.split("\n")
    given = sum(ch in "123456789" for ch in block)
    head = f"puzzle {k}: {given} given, "
    if len(lines) != 9 or any(len(x) != 9 or set(x) - set("123456789.") for x in lines):
        print(head + "wrong lines")
        continue
    grid = [[0 if ch == "." else int(ch) for ch in x] for x in lines]
    rows, cols, boxes, empty, clash = [0] * 9, [0] * 9, [0] * 9, [], False
    for r in range(9):
        for c in range(9):
            d = grid[r][c]
            if not d:
                empty.append((r, c))
                continue
            bit, b = 1 << d - 1, r // 3 * 3 + c // 3
            clash |= bool((rows[r] | cols[c] | boxes[b]) & bit)
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
    if clash:
        print(head + "wrong clash")
        continue
    found = []
    solve(rows, cols, boxes, empty, grid, found)
    if not found:
        print(head + "no solution")
    elif len(found) > 1:
        print(head + "several solutions")
    else:
        g = found[0]
        n += 1
        print(head + "solved " + "".join(map(str, g[0])), sum(g[i][i] + g[i][8 - i] for i in range(9)) - g[4][4])
print(f"{n} of {m} solved")
