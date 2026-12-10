with open('old.txt') as f:
    old = f.read().splitlines()
with open('new.txt') as f:
    new = f.read().splitlines()

n = len(old)
m = len(new)

# L[i][j] = length of the longest common subsequence of old[i:] and new[j:]
L = [[0] * (m + 1) for _ in range(n + 1)]
for i in range(n - 1, -1, -1):
    for j in range(m - 1, -1, -1):
        if old[i] == new[j]:
            L[i][j] = 1 + L[i + 1][j + 1]
        else:
            L[i][j] = max(L[i + 1][j], L[i][j + 1])

ops = []
i = 0
j = 0
while i < n or j < m:
    if i < n and j < m and old[i] == new[j]:
        ops.append(('k', old[i]))
        i += 1
        j += 1
    elif i == n:
        ops.append(('+', new[j]))
        j += 1
    elif j == m:
        ops.append(('-', old[i]))
        i += 1
    else:
        if L[i + 1][j] >= L[i][j + 1]:
            ops.append(('-', old[i]))
            i += 1
        else:
            ops.append(('+', new[j]))
            j += 1

out = []
a = r = k = 0
p = 0
while p < len(ops):
    op, line = ops[p]
    if op == 'k':
        q = p
        while q < len(ops) and ops[q][0] == 'k':
            q += 1
        run = ops[p:q]
        k += len(run)
        if len(run) > 4:
            for _, ln in run[:2]:
                out.append("  " + ln)
            out.append(f"  ... {len(run) - 4} lines")
            for _, ln in run[-2:]:
                out.append("  " + ln)
        else:
            for _, ln in run:
                out.append("  " + ln)
        p = q
        continue
    if op == '+':
        a += 1
        out.append("+ " + line)
    else:
        r += 1
        out.append("- " + line)
    p += 1

out.append("")
out.append(f"{a} added, {r} removed, {k} kept")
print("\n".join(out))
