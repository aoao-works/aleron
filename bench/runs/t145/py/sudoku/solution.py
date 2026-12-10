DIGITS = "123456789"


def read_puzzles(text):
    blocks = []
    current = []
    for line in text.splitlines():
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line.rstrip())
    if current:
        blocks.append(current)
    return blocks


def is_valid_shape(block):
    if len(block) != 9:
        return False
    return all(len(row) == 9 and all(ch in DIGITS or ch == "." for ch in row)
               for row in block)


def has_clash(grid):
    units = []
    for r in range(9):
        units.append([(r, c) for c in range(9)])
    for c in range(9):
        units.append([(r, c) for r in range(9)])
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            units.append([(br + dr, bc + dc) for dr in range(3) for dc in range(3)])
    for unit in units:
        seen = set()
        for r, c in unit:
            v = grid[r][c]
            if v == ".":
                continue
            if v in seen:
                return True
            seen.add(v)
    return False


def candidates(grid, r, c):
    used = set(grid[r])
    used.update(grid[k][c] for k in range(9))
    br, bc = 3 * (r // 3), 3 * (c // 3)
    used.update(grid[br + dr][bc + dc] for dr in range(3) for dc in range(3))
    return [d for d in DIGITS if d not in used]


def count_solutions(grid, limit=2):
    """Return the number of solutions (stops at limit) and the first one found."""
    found = []
    total = [0]

    def search():
        if total[0] >= limit:
            return
        best = None
        best_opts = None
        for r in range(9):
            for c in range(9):
                if grid[r][c] == ".":
                    opts = candidates(grid, r, c)
                    if best_opts is None or len(opts) < len(best_opts):
                        best, best_opts = (r, c), opts
                        if len(opts) <= 1:
                            break
            else:
                continue
            break
        if best is None:
            total[0] += 1
            if not found:
                found.append(["".join(row) for row in grid])
            return
        r, c = best
        for d in best_opts:
            grid[r][c] = d
            search()
            grid[r][c] = "."
            if total[0] >= limit:
                return

    search()
    return total[0], (found[0] if found else None)


with open("puzzles.txt", encoding="utf-8") as f:
    blocks = read_puzzles(f.read())

solved = 0
for k, block in enumerate(blocks, 1):
    if not is_valid_shape(block):
        given = sum(ch in DIGITS for row in block for ch in row)
        print(f"puzzle {k}: {given} given, wrong lines")
        continue

    grid = [list(row) for row in block]
    given = sum(ch in DIGITS for row in block for ch in row)
    prefix = f"puzzle {k}: {given} given, "
    if has_clash(grid):
        print(prefix + "wrong clash")
        continue

    count, first = count_solutions(grid)
    if count == 0:
        print(prefix + "no solution")
    elif count > 1:
        print(prefix + "several solutions")
    else:
        g = first
        diag = sum(int(g[i][i]) for i in range(9))
        diag += sum(int(g[i][8 - i]) for i in range(9))
        diag -= int(g[4][4])
        solved += 1
        print(prefix + f"solved {first[0]} {diag}")

print(f"{solved} of {len(blocks)} solved")
