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
            ops.append(("k", old[i]))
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
    idx = 0
    while idx < len(ops):
        if ops[idx][0] == "k":
            end = idx
            while end < len(ops) and ops[end][0] == "k":
                end += 1
            run = ops[idx:end]
            if len(run) > 4:
                for _, t in run[:2]:
                    out.append("  " + t)
                out.append(f"  ... {len(run) - 4} lines")
                for _, t in run[-2:]:
                    out.append("  " + t)
            else:
                for _, t in run:
                    out.append("  " + t)
            idx = end
        else:
            sym, t = ops[idx]
            out.append(f"{sym} {t}")
            idx += 1

    a = sum(1 for s, _ in ops if s == "+")
    r = sum(1 for s, _ in ops if s == "-")
    k = sum(1 for s, _ in ops if s == "k")
    out.append("")
    out.append(f"{a} added, {r} removed, {k} kept")
    print("\n".join(out))


main()
