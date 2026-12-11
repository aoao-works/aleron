def main():
    jobs = []
    with open("jobs.txt", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            jobs.append((int(p[0]), int(p[1]), p[2]))
    jobs.sort(key=lambda j: (j[0], j[2]))
    free = [0, 0, 0]
    busy = [0, 0, 0]
    done = [0, 0, 0]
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
        done[w] += 1
        waits.append(wait)
        out.append(f"{name} worker {w + 1} {start}-{end}")
        if longest is None or wait > longest[0]:
            longest = (wait, name)
    for w in range(3):
        out.append(f"worker {w + 1}: {done[w]} jobs, busy {busy[w]}")
    avg = sum(waits) / len(waits) if waits else 0.0
    out.append(f"average wait {avg:.2f}")
    if longest is not None:
        out.append(f"longest wait {longest[0]} ({longest[1]})")
    print("\n".join(out))


main()
