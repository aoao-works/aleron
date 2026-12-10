def main():
    A = open('old.txt', encoding='utf-8').read().splitlines()
    B = open('new.txt', encoding='utf-8').read().splitlines()
    n, m = len(A), len(B)
    # L[i][j] = longest common subsequence of A[i:] and B[j:]
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if A[i] == B[j]:
                L[i][j] = L[i + 1][j + 1] + 1
            else:
                L[i][j] = max(L[i + 1][j], L[i][j + 1])

    ops = []
    i = j = 0
    while i < n and j < m:
        if A[i] == B[j]:
            ops.append((' ', A[i]))
            i += 1
            j += 1
        elif L[i + 1][j] >= L[i][j + 1]:
            ops.append(('-', A[i]))
            i += 1
        else:
            ops.append(('+', B[j]))
            j += 1
    while i < n:
        ops.append(('-', A[i]))
        i += 1
    while j < m:
        ops.append(('+', B[j]))
        j += 1

    out = []
    added = removed = kept = 0
    for kind, _ in ops:
        if kind == '+':
            added += 1
        elif kind == '-':
            removed += 1
        else:
            kept += 1

    idx = 0
    while idx < len(ops):
        kind, line = ops[idx]
        if kind != ' ':
            out.append(f"{kind} {line}")
            idx += 1
            continue
        end = idx
        while end < len(ops) and ops[end][0] == ' ':
            end += 1
        run = ops[idx:end]
        if len(run) > 4:
            for _, l in run[:2]:
                out.append(f"  {l}")
            out.append(f"  ... {len(run) - 4} lines")
            for _, l in run[-2:]:
                out.append(f"  {l}")
        else:
            for _, l in run:
                out.append(f"  {l}")
        idx = end

    out.append("")
    out.append(f"{added} added, {removed} removed, {kept} kept")
    print("\n".join(out))


main()
