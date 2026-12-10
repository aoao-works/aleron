jobs = []
for line in open("jobs.txt").read().splitlines():
    a, d, n = line.split()
    jobs.append((int(a), n, int(d)))
free, done, busy, waits = [0] * 3, [0] * 3, [0] * 3, []
for a, n, d in sorted(jobs):
    w = min(range(3), key=lambda w: (free[w], w))
    start = max(a, free[w])
    if start - a > 10:
        print(f"{n} dropped after {start - a}")
        continue
    free[w] = start + d
    done[w] += 1
    busy[w] += d
    waits.append((start - a, n))
    print(f"{n} worker {w + 1} {start}-{start + d}")
for w in range(3):
    print(f"worker {w + 1}: {done[w]} jobs, busy {busy[w]}")
print(f"average wait {sum(x for x, _ in waits) / len(waits):.2f}")
x, n = max(waits, key=lambda p: p[0])
print(f"longest wait {x} ({n})")
