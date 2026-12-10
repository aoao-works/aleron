def read_lines(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "":
        return []
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def main():
    rows = read_lines("grid.txt")
    R = len(rows)
    C = len(rows[0])
    live0 = frozenset(
        (r, c) for r in range(R) for c in range(C) if rows[r][c] == "#"
    )

    def next_gen(live):
        counts = {}
        for r, c in live:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr or dc:
                        key = ((r + dr) % R, (c + dc) % C)
                        counts[key] = counts.get(key, 0) + 1
        new = set()
        for cell, n in counts.items():
            if n == 3 or (n == 2 and cell in live):
                new.add(cell)
        return frozenset(new)

    seen = {live0: 0}
    counts_per_step = [len(live0)]
    last = live0
    repeat = None
    prev = live0
    for s in range(1, 301):
        nxt = next_gen(prev)
        if nxt in seen:
            repeat = (s, seen[nxt])
            last = nxt
            break
        seen[nxt] = s
        counts_per_step.append(len(nxt))
        prev = nxt
        last = nxt

    for r in range(R):
        print("".join("#" if (r, c) in last else "." for c in range(C)))
    print(f"live {len(last)}")
    if repeat is None:
        print("no repeat")
    else:
        print(f"step {repeat[0]} repeats step {repeat[1]}")
    most = max(counts_per_step)
    print(f"most {most} at step {counts_per_step.index(most)}")


main()
