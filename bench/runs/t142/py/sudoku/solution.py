DIGITS = "123456789"


def units():
    result = []
    for r in range(9):
        result.append([r * 9 + c for c in range(9)])
    for c in range(9):
        result.append([r * 9 + c for r in range(9)])
    for br in range(3):
        for bc in range(3):
            result.append([(br * 3 + i) * 9 + (bc * 3 + j) for i in range(3) for j in range(3)])
    return result


UNITS = units()


def has_clash(g):
    for unit in UNITS:
        vals = [g[i] for i in unit if g[i]]
        if len(vals) != len(set(vals)):
            return True
    return False


def search(g, rows, cols, boxes, todo, sols):
    if len(sols) >= 2:
        return
    if not todo:
        sols.append(list(g))
        return
    best = None
    best_cands = None
    for idx in todo:
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + c // 3
        used = rows[r] | cols[c] | boxes[b]
        cands = [d for d in range(1, 10) if not (used >> d) & 1]
        if best is None or len(cands) < len(best_cands):
            best = idx
            best_cands = cands
            if not cands:
                return
    rest = [i for i in todo if i != best]
    r, c = divmod(best, 9)
    b = (r // 3) * 3 + c // 3
    for d in best_cands:
        bit = 1 << d
        g[best] = d
        rows[r] |= bit
        cols[c] |= bit
        boxes[b] |= bit
        search(g, rows, cols, boxes, rest, sols)
        rows[r] ^= bit
        cols[c] ^= bit
        boxes[b] ^= bit
        g[best] = 0
        if len(sols) >= 2:
            return


def solve(values):
    g = list(values)
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    todo = []
    for i, v in enumerate(g):
        if v:
            r, c = divmod(i, 9)
            bit = 1 << v
            rows[r] |= bit
            cols[c] |= bit
            boxes[(r // 3) * 3 + c // 3] |= bit
        else:
            todo.append(i)
    sols = []
    search(g, rows, cols, boxes, todo, sols)
    return sols


def read_blocks(path):
    blocks = []
    cur = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            ln = raw.strip()
            if ln == "":
                if cur:
                    blocks.append(cur)
                    cur = []
            else:
                cur.append(ln)
    if cur:
        blocks.append(cur)
    return blocks


def main():
    blocks = read_blocks("puzzles.txt")
    out = []
    solved = 0
    for k, block in enumerate(blocks, 1):
        given = sum(1 for ln in block for ch in ln if ch in DIGITS)
        head = f"puzzle {k}: {given} given, "
        well_formed = len(block) == 9 and all(
            len(ln) == 9 and all(ch in DIGITS or ch == "." for ch in ln) for ln in block
        )
        if not well_formed:
            out.append(head + "wrong lines")
            continue
        values = [0] * 81
        for r, ln in enumerate(block):
            for c, ch in enumerate(ln):
                values[r * 9 + c] = int(ch) if ch in DIGITS else 0
        if has_clash(values):
            out.append(head + "wrong clash")
            continue
        sols = solve(values)
        if not sols:
            out.append(head + "no solution")
        elif len(sols) > 1:
            out.append(head + "several solutions")
        else:
            sol = sols[0]
            first = "".join(str(sol[i]) for i in range(9))
            d1 = sum(sol[i * 9 + i] for i in range(9))
            d2 = sum(sol[i * 9 + (8 - i)] for i in range(9))
            total = d1 + d2 - sol[40]
            out.append(head + f"solved {first} {total}")
            solved += 1
    out.append(f"{solved} of {len(blocks)} solved")
    print("\n".join(out))


main()
