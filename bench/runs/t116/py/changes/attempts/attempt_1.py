def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\r\n") for line in f]


def main():
    old = read_lines("old.txt")
    new = read_lines("new.txt")
    n, m = len(old), len(new)

    # L[i][j] = length of the longest common subsequence of old[i:] and new[j:]
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if old[i] == new[j]:
                L[i][j] = L[i + 1][j + 1] + 1
            else:
                L[i][j] = max(L[i + 1][j], L[i][j + 1])

    ops = []  # (kind, line) with kind in " ", "-", "+"
    i = j = 0
    while i < n and j < m:
        if old[i] == new[j]:
            ops.append((" ", old[i]))
            i += 1
            j += 1
        elif L[i + 1][j] >= L[i][j + 1]:
            ops.append(("-", old[i]))
            i += 1
        else:
            ops.append(("+", new[j]))
            j += 1
    while i < n:
        ops.append(("-", old[i]))
        i += 1
    while j < m:
        ops.append(("+", new[j]))
        j += 1

    out = []
    k = 0
    while k < len(ops):
        kind, line = ops[k]
        if kind != " ":
            out.append(f"{kind} {line}")
            k += 1
            continue
        end = k
        while end < len(ops) and ops[end][0] == " ":
            end += 1
        run = ops[k:end]
        if len(run) > 4:
            for _, line in run[:2]:
                out.append(f"  {line}")
            out.append(f"  ... {len(run) - 4} lines")
            for _, line in run[-2:]:
                out.append(f"  {line}")
        else:
            for _, line in run:
                out.append(f"  {line}")
        k = end

    added = sum(1 for kind, _ in ops if kind == "+")
    removed = sum(1 for kind, _ in ops if kind == "-")
    kept = sum(1 for kind, _ in ops if kind == " ")
    out.append("")
    out.append(f"{added} added, {removed} removed, {kept} kept")
    print("\n".join(out))


if __name__ == "__main__":
    main()
