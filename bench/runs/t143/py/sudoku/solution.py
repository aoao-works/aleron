def groups_of(lines):
    """Split the file into puzzles: runs of non-empty lines."""
    puzzles = []
    current = []
    for line in lines:
        if line.strip() == "":
            if current:
                puzzles.append(current)
                current = []
        else:
            current.append(line)
    if current:
        puzzles.append(current)
    return puzzles


def valid_shape(rows):
    if len(rows) != 9:
        return False
    for row in rows:
        if len(row) != 9:
            return False
        for ch in row:
            if ch not in "123456789.":
                return False
    return True


def has_clash(grid):
    """grid: 81 ints, 0 for empty."""
    groups = []
    for r in range(9):
        groups.append([grid[r * 9 + c] for c in range(9)])
    for c in range(9):
        groups.append([grid[r * 9 + c] for r in range(9)])
    for br in range(3):
        for bc in range(3):
            groups.append([grid[(br * 3 + i) * 9 + bc * 3 + j] for i in range(3) for j in range(3)])
    for g in groups:
        digits = [d for d in g if d]
        if len(digits) != len(set(digits)):
            return True
    return False


def search(grid, rows, cols, boxes, empties, found, limit):
    if not empties:
        found.append(list(grid))
        return
    best = None
    best_cands = None
    for idx in empties:
        r, c = divmod(idx, 9)
        used = rows[r] | cols[c] | boxes[(r // 3) * 3 + c // 3]
        cands = [d for d in range(1, 10) if not (used >> d) & 1]
        if best_cands is None or len(cands) < len(best_cands):
            best = idx
            best_cands = cands
            if len(cands) <= 1:
                break
    if not best_cands:
        return
    r, c = divmod(best, 9)
    b = (r // 3) * 3 + c // 3
    rest = [i for i in empties if i != best]
    for d in best_cands:
        bit = 1 << d
        grid[best] = d
        rows[r] |= bit
        cols[c] |= bit
        boxes[b] |= bit
        search(grid, rows, cols, boxes, rest, found, limit)
        rows[r] ^= bit
        cols[c] ^= bit
        boxes[b] ^= bit
        grid[best] = 0
        if len(found) >= limit:
            return


def solve(grid):
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    empties = []
    for idx, v in enumerate(grid):
        r, c = divmod(idx, 9)
        if v:
            bit = 1 << v
            rows[r] |= bit
            cols[c] |= bit
            boxes[(r // 3) * 3 + c // 3] |= bit
        else:
            empties.append(idx)
    found = []
    search(list(grid), rows, cols, boxes, empties, found, 2)
    return found


with open("puzzles.txt", encoding="utf-8") as f:
    lines = f.read().splitlines()

puzzles = groups_of(lines)
solved_count = 0

for k, rows_text in enumerate(puzzles, start=1):
    given_chars = "".join(rows_text)
    given = sum(1 for ch in given_chars if ch in "123456789")
    prefix = f"puzzle {k}: {given} given, "

    if not valid_shape(rows_text):
        print(prefix + "wrong lines")
        continue

    grid = [0 if ch == "." else int(ch) for row in rows_text for ch in row]
    if has_clash(grid):
        print(prefix + "wrong clash")
        continue

    found = solve(grid)
    if not found:
        print(prefix + "no solution")
        continue
    if len(found) > 1:
        print(prefix + "several solutions")
        continue

    solution = found[0]
    first = "".join(str(d) for d in solution[0:9])
    diag = sum(solution[i * 9 + i] for i in range(9))
    anti = sum(solution[i * 9 + (8 - i)] for i in range(9))
    total = diag + anti - solution[4 * 9 + 4]
    solved_count += 1
    print(prefix + f"solved {first} {total}")

print(f"{solved_count} of {len(puzzles)} solved")
