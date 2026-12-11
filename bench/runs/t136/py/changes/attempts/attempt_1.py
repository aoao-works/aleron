with open("old.txt") as f:
    old = f.read().splitlines()
with open("new.txt") as f:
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
p = 0
while p < len(ops):
    if ops[p][0] != "k":
        out.append(f"{ops[p][0]} {ops[p][1]}")
        p += 1
        continue
    q = p
    while q < len(ops) and ops[q][0] == "k":
        q += 1
    run = ops[p:q]
    if len(run) > 4:
        for _, text in run[:2]:
            out.append(f"  {text}")
        out.append(f"  ... {len(run) - 4} lines")
        for _, text in run[-2:]:
            out.append(f"  {text}")
    else:
        for _, text in run:
            out.append(f"  {text}")
    p = q

added = sum(1 for o, _ in ops if o == "+")
removed = sum(1 for o, _ in ops if o == "-")
kept = sum(1 for o, _ in ops if o == "k")
out.append("")
out.append(f"{added} added, {removed} removed, {kept} kept")
print("\n".join(out))
