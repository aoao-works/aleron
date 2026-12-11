import sys


def main():
    jobs = []
    with open("jobs.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            jobs.append((int(parts[0]), int(parts[1]), parts[2]))
    jobs.sort(key=lambda j: (j[0], j[2]))

    free = [0, 0, 0]
    done = [0, 0, 0]
    busy = [0, 0, 0]
    waits = []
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
        done[w] += 1
        busy[w] += dur
        waits.append((wait, name))
        out.append(f"{name} worker {w + 1} {start}-{end}")

    for w in range(3):
        out.append(f"worker {w + 1}: {done[w]} jobs, busy {busy[w]}")

    avg = sum(wt for wt, _ in waits) / len(waits)
    out.append(f"average wait {avg:.2f}")

    best = None
    for wt, name in waits:
        if best is None or wt > best[0]:
            best = (wt, name)
    out.append(f"longest wait {best[0]} ({best[1]})")
    sys.stdout.write("\n".join(out) + "\n")


main()
