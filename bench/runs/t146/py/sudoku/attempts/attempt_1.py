DIGITS = "123456789"


def solve(grid):
    """Return (count of solutions up to 2, first solution as a grid)."""
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    for r in range(9):
        for c in range(9):
            v = grid[r][c]
            if v:
                bit = 1 << v
                rows[r] |= bit
                cols[c] |= bit
                boxes[(r // 3) * 3 + c // 3] |= bit

    found = [0]
    first = [None]

    def search():
        if found[0] > 1:
            return
        best_cell = None
        best_opts = None
        for r in range(9):
            for c in range(9):
                if grid[r][c] == 0:
                    used = rows[r] | cols[c] | boxes[(r // 3) * 3 + c // 3]
                    opts = [d for d in range(1, 10) if not ((used >> d) & 1)]
                    if best_opts is None or len(opts) < len(best_opts):
                        best_cell = (r, c)
                        best_opts = opts
        if best_cell is None:
            found[0] += 1
            if first[0] is None:
                first[0] = [row[:] for row in grid]
            return
        r, c = best_cell
        b = (r // 3) * 3 + c // 3
        for d in best_opts:
            bit = 1 << d
            grid[r][c] = d
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            search()
            rows[r] &= ~bit
            cols[c] &= ~bit
            boxes[b] &= ~bit
            grid[r][c] = 0
            if found[0] > 1:
                return

    search()
    return found[0], first[0]


def clashes(grid):
    groups = []
    for r in range(9):
        groups.append([grid[r][c] for c in range(9)])
    for c in range(9):
        groups.append([grid[r][c] for r in range(9)])
    for br in range(3):
        for bc in range(3):
            groups.append([grid[br * 3 + i][bc * 3 + j] for i in range(3) for j in range(3)])
    for group in groups:
        values = [v for v in group if v]
        if len(values) != len(set(values)):
            return True
    return False


# split the file into puzzles: groups of non-empty lines
with open("puzzles.txt", encoding="utf-8") as f:
    raw = f.read().splitlines()

puzzles = []
current = []
for line in raw:
    if line.strip() == "":
        if current:
            puzzles.append(current)
            current = []
    else:
        current.append(line.rstrip())
if current:
    puzzles.append(current)

solved_count = 0
for k, block in enumerate(puzzles, 1):
    given = sum(1 for line in block for ch in line if ch in DIGITS)
    head = f"puzzle {k}: {given} given, "

    valid = len(block) == 9 and all(
        len(line) == 9 and all(ch in DIGITS or ch == "." for ch in line) for line in block
    )
    if not valid:
        print(head + "wrong lines")
        continue

    grid = [[0 if ch == "." else int(ch) for ch in line] for line in block]
    if clashes(grid):
        print(head + "wrong clash")
        continue

    count, solution = solve(grid)
    if count == 0:
        print(head + "no solution")
    elif count > 1:
        print(head + "several solutions")
    else:
        solved_count += 1
        first_line = "".join(str(v) for v in solution[0])
        diagonal = sum(solution[i][i] for i in range(9)) + sum(solution[i][8 - i] for i in range(9)) - solution[4][4]
        print(head + f"solved {first_line} {diagonal}")

print(f"{solved_count} of {len(puzzles)} solved")
