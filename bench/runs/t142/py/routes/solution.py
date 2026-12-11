import math


def main():
    names = []
    xs = []
    ys = []
    with open("cities.txt", encoding="utf-8") as f:
        for raw in f:
            parts = raw.split()
            if not parts:
                continue
            names.append(parts[0])
            xs.append(int(parts[1]))
            ys.append(int(parts[2]))
    n = len(names)

    d = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dist = math.hypot(xs[i] - xs[j], ys[i] - ys[j])
            d[i][j] = int(math.floor(dist + 0.5))

    # g[mask][j]: the shortest way from city j, visiting every city not in mask,
    # and back to city 0. mask always holds city 0 and j.
    full = (1 << n) - 1
    INF = float("inf")
    g = [[INF] * n for _ in range(1 << n)]
    for mask in range(full, 0, -1):
        if not (mask & 1):
            continue
        for j in range(n):
            if not (mask >> j) & 1:
                continue
            if mask == full:
                g[mask][j] = d[j][0]
            else:
                best = INF
                for k in range(n):
                    if (mask >> k) & 1:
                        continue
                    val = d[j][k] + g[mask | (1 << k)][k]
                    if val < best:
                        best = val
                g[mask][j] = best
    best_len = g[1][0]

    # the lexicographically first best trip: at each step the smallest name that keeps it optimal
    order = sorted(range(n), key=lambda i: names[i])
    trip = [0]
    mask = 1
    cur = 0
    while mask != full:
        for k in order:
            if (mask >> k) & 1:
                continue
            if d[cur][k] + g[mask | (1 << k)][k] == g[mask][cur]:
                trip.append(k)
                mask |= 1 << k
                cur = k
                break

    # the nearest-neighbour trip
    near = [0]
    visited = {0}
    cur = 0
    while len(near) < n:
        cand = [k for k in range(n) if k not in visited]
        k = min(cand, key=lambda k: (d[cur][k], names[k]))
        near.append(k)
        visited.add(k)
        cur = k
    near_len = 0
    for a, b in zip(near, near[1:] + [near[0]]):
        near_len += d[a][b]

    legs = []
    for a, b in zip(trip, trip[1:] + [trip[0]]):
        legs.append((d[a][b], a, b))
    longest = legs[0]
    for leg in legs[1:]:
        if leg[0] > longest[0]:
            longest = leg

    pct = (near_len - best_len) * 100.0 / near_len

    out = []
    out.append(f"best {best_len}: " + " ".join(names[i] for i in trip))
    out.append(f"nearest {near_len}: " + " ".join(names[i] for i in near))
    out.append(
        f"saved {pct:.1f}%, longest leg {names[longest[1]]}-{names[longest[2]]} {longest[0]}"
    )
    print("\n".join(out))


main()
