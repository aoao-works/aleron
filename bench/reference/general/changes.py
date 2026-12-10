a, b = open("old.txt").read().splitlines(), open("new.txt").read().splitlines()
L = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
for i in range(len(a) - 1, -1, -1):
    for j in range(len(b) - 1, -1, -1):
        L[i][j] = L[i+1][j+1] + 1 if a[i] == b[j] else max(L[i+1][j], L[i][j+1])
i = j = 0
out, run = [], []
def flush():
    if len(run) > 4:
        out.extend([*run[:2], f"  ... {len(run) - 4} lines", *run[-2:]])
    else: out.extend(run)
    run.clear()
na = nr = nk = 0
while i < len(a) or j < len(b):
    if i < len(a) and j < len(b) and a[i] == b[j]:
        run.append("  " + a[i]); i += 1; j += 1; nk += 1
        continue
    flush()
    if j == len(b) or i < len(a) and L[i+1][j] >= L[i][j+1]:
        out.append("- " + a[i]); i += 1; nr += 1
    else:
        out.append("+ " + b[j]); j += 1; na += 1
flush()
print("\n".join(out))
print()
print(f"{na} added, {nr} removed, {nk} kept")
