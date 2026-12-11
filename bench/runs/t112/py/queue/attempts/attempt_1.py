import sys


def main():
    jobs = []
    with open("jobs.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            arrival = int(parts[0])
            duration = int(parts[1])
            name = parts[2]
            jobs.append((arrival, name, duration))

    jobs.sort(key=lambda j: (j[0], j[1]))

    free = [0, 0, 0]          # time each worker becomes free (workers 1..3)
    busy = [0, 0, 0]
    done_count = [0, 0, 0]
    out = []
    waits = []                # (wait, name) for jobs done
    done_total_wait = 0

    for arrival, name, duration in jobs:
        # worker free earliest, ties: lowest number
        w = 0
        for i in range(1, 3):
            if free[i] < free[w]:
                w = i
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
        done_total_wait += wait
        out.append(f"{name} worker {w + 1} {start}-{end}")

    for i in range(3):
        out.append(f"worker {i + 1}: {done_count[i]} jobs, busy {busy[i]}")

    if waits:
        avg = done_total_wait / len(waits)
    else:
        avg = 0.0
    out.append(f"average wait {avg:.2f}")

    longest = None
    for wt, nm in waits:
        if longest is None or wt > longest[0]:
            longest = (wt, nm)
    if longest is None:
        longest = (0, "-")
    out.append(f"longest wait {longest[0]} ({longest[1]})")

    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
