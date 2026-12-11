def main():
    jobs = []
    with open("jobs.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            jobs.append((int(parts[0]), int(parts[1]), parts[2]))
    jobs.sort(key=lambda j: (j[0], j[2]))

    workers = [1, 2, 3]
    free = {w: 0 for w in workers}
    busy = {w: 0 for w in workers}
    done = {w: 0 for w in workers}
    waits = []
    out = []
    for arrival, duration, name in jobs:
        w = min(workers, key=lambda k: (free[k], k))
        start = max(arrival, free[w])
        wait = start - arrival
        if wait > 10:
            out.append(f"{name} dropped after {wait}")
            continue
        end = start + duration
        free[w] = end
        busy[w] += duration
        done[w] += 1
        waits.append((wait, name))
        out.append(f"{name} worker {w} {start}-{end}")

    for w in workers:
        out.append(f"worker {w}: {done[w]} jobs, busy {busy[w]}")
    total_jobs = len(waits)
    avg = sum(x for x, _ in waits) / total_jobs if total_jobs else 0
    out.append(f"average wait {avg:.2f}")
    longest_wait, longest_name = 0, ""
    first = True
    for wait, name in waits:
        if first or wait > longest_wait:
            longest_wait, longest_name = wait, name
            first = False
    out.append(f"longest wait {longest_wait} ({longest_name})")
    print("\n".join(out))


main()
