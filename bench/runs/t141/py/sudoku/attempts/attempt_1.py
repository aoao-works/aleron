DIGITS = "123456789"


def split_blocks(path):
    blocks = []
    cur = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.strip() == "":
                if cur:
                    blocks.append(cur)
                    cur = []
            else:
                cur.append(line)
    if cur:
        blocks.append(cur)
    return blocks


def box_of(r, c):
    return (r // 3) * 3 + c // 3


def has_clash(grid):
    # grid: list of 81 ints, 0 = empty
    seen_rows = [set() for _ in range(9)]
    seen_cols = [set() for _ in range(9)]
    seen_boxes = [set() for _ in range(9)]
    for i, v in enumerate(grid):
        if not v:
            continue
        r, c = divmod(i, 9)
        b = box_of(r, c)
        if v in seen_rows[r] or v in seen_cols[c] or v in seen_boxes[b]:
            return True
        seen_rows[r].add(v)
        seen_cols[c].add(v)
        seen_boxes[b].add(v)
    return False


def solve(grid, limit=2):
    """Return up to `limit` solutions (each a list of 81 ints)."""
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    todo = set()
    for i, v in enumerate(grid):
        r, c = divmod(i, 9)
        if v:
            bit = 1 << v
            rows[r] |= bit
            cols[c] |= bit
            boxes[box_of(r, c)] |= bit
        else:
            todo.add(i)

    work = list(grid)
    found = []

    def rec():
        if len(found) >= limit:
            return
        if not todo:
            found.append(list(work))
            return
        best = None
        best_mask = 0
        best_n = 10
        for i in todo:
            r, c = divmod(i, 9)
            m = 0x3FE & ~(rows[r] | cols[c] | boxes[box_of(r, c)])
            n = bin(m).count("1")
            if n < best_n:
                best, best_mask, best_n = i, m, n
                if n <= 1:
                    break
        if best_n == 0:
            return
        i = best
        r, c = divmod(i, 9)
        b = box_of(r, c)
        todo.discard(i)
        for d in range(1, 10):
            if best_mask >> d & 1:
                bit = 1 << d
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit
                work[i] = d
                rec()
                rows[r] ^= bit
                cols[c] ^= bit
                boxes[b] ^= bit
                work[i] = 0
                if len(found) >= limit:
                    break
        todo.add(i)

    rec()
    return found


def main():
    blocks = split_blocks("puzzles.txt")
    total = len(blocks)
    solved_count = 0
    out = []
    for k, block in enumerate(blocks, 1):
        given = sum(1 for line in block for ch in line if ch in DIGITS)
        head = f"puzzle {k}: {given} given, "

        valid_shape = len(block) == 9 and all(
            len(line) == 9 and all(ch in DIGITS or ch == "." for ch in line)
            for line in block
        )
        if not valid_shape:
            out.append(head + "wrong lines")
            continue

        grid = [0 if ch == "." else int(ch) for line in block for ch in line]
        if has_clash(grid):
            out.append(head + "wrong clash")
            continue

        sols = solve(grid, 2)
        if not sols:
            out.append(head + "no solution")
        elif len(sols) > 1:
            out.append(head + "several solutions")
        else:
            sol = sols[0]
            first = "".join(str(v) for v in sol[0:9])
            diag = sum(sol[i * 9 + i] for i in range(9)) + sum(sol[i * 9 + (8 - i)] for i in range(9)) - sol[40]
            out.append(head + f"solved {first} {diag}")
            solved_count += 1

    out.append(f"{solved_count} of {total} solved")
    print("\n".join(out))


main()
