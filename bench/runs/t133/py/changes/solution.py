def main():
    with open("old.txt", encoding="utf-8") as f:
        old = f.read().splitlines()
    with open("new.txt", encoding="utf-8") as f:
        new = f.read().splitlines()
    n, m = len(old), len(new)

    # L[i][j] = longest common subsequence of old[i:] and new[j:]
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if old[i] == new[j]:
                L[i][j] = L[i + 1][j + 1] + 1
            else:
                L[i][j] = max(L[i + 1][j], L[i][j + 1])

    ops = []
    i = j = 0
    while i < n or j < m:
        if i < n and j < m and old[i] == new[j]:
            ops.append((" ", old[i]))
            i += 1
            j += 1
        elif i < n and j < m:
            if L[i + 1][j] >= L[i][j + 1]:
                ops.append(("-", old[i]))
                i += 1
            else:
                ops.append(("+", new[j]))
                j += 1
        elif i < n:
            ops.append(("-", old[i]))
            i += 1
        else:
            ops.append(("+", new[j]))
            j += 1

    out = []
    added = removed = kept = 0
    idx = 0
    while idx < len(ops):
        tag, line = ops[idx]
        if tag == " ":
            end = idx
            while end < len(ops) and ops[end][0] == " ":
                end += 1
            run = ops[idx:end]
            if len(run) > 4:
                out.append("  " + run[0][1])
                out.append("  " + run[1][1])
                out.append(f"  ... {len(run) - 4} lines")
                out.append("  " + run[-2][1])
                out.append("  " + run[-1][1])
            else:
                for _, text in run:
                    out.append("  " + text)
            kept += len(run)
            idx = end
        else:
            out.append(f"{tag} {line}")
            if tag == "+":
                added += 1
            else:
                removed += 1
            idx += 1
    out.append("")
    out.append(f"{added} added, {removed} removed, {kept} kept")
    print("\n".join(out))


main()
