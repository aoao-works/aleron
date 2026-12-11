jobs = []
with open("jobs.txt") as f:
    for line in f:
        parts = line.split()
        if len(parts) != 3:
            continue
        jobs.append((int(parts[0]), int(parts[1]), parts[2]))
jobs.sort(key=lambda j: (j[0], j[2]))

free = [0, 0, 0]
busy = [0, 0, 0]
count = [0, 0, 0]
waits = []
longest = None
out = []
for arr, dur, name in jobs:
    w = min(range(3), key=lambda i: (free[i], i))
    start = max(arr, free[w])
    wait = start - arr
    if wait > 10:
        out.append(f"{name} dropped after {wait}")
        continue
    end = start + dur
    free[w] = end
    busy[w] += dur
    count[w] += 1
    waits.append(wait)
    out.append(f"{name} worker {w + 1} {start}-{end}")
    if longest is None or wait > longest[0]:
        longest = (wait, name)

for w in range(3):
    out.append(f"worker {w + 1}: {count[w]} jobs, busy {busy[w]}")
avg = sum(waits) / len(waits) if waits else 0
out.append(f"average wait {avg:.2f}")
if longest is None:
    out.append("longest wait 0 (none)")
else:
    out.append(f"longest wait {longest[0]} ({longest[1]})")
print("\n".join(out))
