DIGITS = "123456789"


def read_blocks(path):
    blocks = []
    current = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.strip() == "":
                if current:
                    blocks.append(current)
                    current = []
            else:
                current.append(line)
    if current:
        blocks.append(current)
    return blocks


def search_all(grid, rows, cols, boxes):
    found = []

    def search():
        best = -1
        best_cands = None
        for idx in range(81):
            if grid[idx] == 0:
                r, c = divmod(idx, 9)
                used = rows[r] | cols[c] | boxes[(r // 3) * 3 + c // 3]
                cands = [d for d in range(1, 10) if not used & (1 << d)]
                if best_cands is None or len(cands) < len(best_cands):
                    best = idx
                    best_cands = cands
                    if not cands:
                        return
        if best_cands is None:
            found.append(list(grid))
            return
        r, c = divmod(best, 9)
        b = (r // 3) * 3 + c // 3
        for d in best_cands:
            bit = 1 << d
            grid[best] = d
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            search()
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            grid[best] = 0
            if len(found) >= 2:
                return

    search()
    return found


blocks = read_blocks("puzzles.txt")
out = []
solved = 0

for k, block in enumerate(blocks, 1):
    given = sum(1 for line in block for ch in line if ch in DIGITS)
    head = f"puzzle {k}: {given} given, "

    bad_shape = len(block) != 9 or any(
        len(line) != 9 or any(ch not in DIGITS + "." for ch in line) for line in block
    )
    if bad_shape:
        out.append(head + "wrong lines")
        continue

    grid = [0] * 81
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    clash = False
    for r in range(9):
        for c in range(9):
            ch = block[r][c]
            if ch == ".":
                continue
            d = int(ch)
            bit = 1 << d
            b = (r // 3) * 3 + c // 3
            if (rows[r] | cols[c] | boxes[b]) & bit:
                clash = True
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            grid[r * 9 + c] = d
    if clash:
        out.append(head + "wrong clash")
        continue

    found = search_all(grid, rows, cols, boxes)
    if not found:
        out.append(head + "no solution")
    elif len(found) > 1:
        out.append(head + "several solutions")
    else:
        sol = found[0]
        first_row = "".join(str(v) for v in sol[0:9])
        diag = sum(sol[r * 9 + r] for r in range(9)) + sum(sol[r * 9 + (8 - r)] for r in range(9))
        diag -= sol[4 * 9 + 4]
        out.append(head + f"solved {first_row} {diag}")
        solved += 1

out.append(f"{solved} of {len(blocks)} solved")
print("\n".join(out))
