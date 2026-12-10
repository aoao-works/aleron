def main():
    jobs = []
    with open("jobs.txt", encoding="utf-8") as f:
        for line in f.read().splitlines():
            parts = line.split()
            if len(parts) != 3:
                continue
            arrival, duration, name = int(parts[0]), int(parts[1]), parts[2]
            jobs.append((arrival, duration, name))
    jobs.sort(key=lambda j: (j[0], j[2]))

    free = [0, 0, 0]
    busy = [0, 0, 0]
    done_count = [0, 0, 0]
    waits = []  # (wait, name) for jobs that were done
    out = []

    for arrival, duration, name in jobs:
        # worker who is free earliest; ties go to the lowest number
        w = 0
        for k in (1, 2):
            if free[k] < free[w]:
                w = k
        start = max(arrival, free[w])
        wait = start - arrival
        if wait > 10:
            out.append(f"{name} dropped after {wait}")
            continue
        end = start + duration
        free[w] = end
        busy[w] += duration
        done_count[w] += 1
        waits.append((wait, name))
        out.append(f"{name} worker {w + 1} {start}-{end}")

    for w in range(3):
        out.append(f"worker {w + 1}: {done_count[w]} jobs, busy {busy[w]}")

    total_wait = sum(wt for wt, _ in waits)
    avg = total_wait / len(waits) if waits else 0.0
    out.append(f"average wait {avg:.2f}")

    longest_wait, longest_name = -1, ""
    for wt, nm in waits:
        if wt > longest_wait:
            longest_wait, longest_name = wt, nm
    out.append(f"longest wait {longest_wait} ({longest_name})")

    print("\n".join(out))


main()
