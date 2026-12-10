import math


def main():
    cities = []
    with open("cities.txt", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 3:
                cities.append((p[0], int(p[1]), int(p[2])))
    n = len(cities)
    names = [c[0] for c in cities]

    d = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dx = cities[i][1] - cities[j][1]
            dy = cities[i][2] - cities[j][2]
            d[i][j] = int(math.floor(math.hypot(dx, dy) + 0.5))

    # Held-Karp over cities 1..n-1; bit (k-1) stands for city k.
    m = n - 1
    FULL = (1 << m) - 1
    INF = float("inf")
    # f[S][j]: shortest way from j, through every city not in S, back to city 0.
    f = [[INF] * n for _ in range(1 << m)]
    for j in range(n):
        f[FULL][j] = d[j][0]
    for S in range(FULL - 1, -1, -1):
        for j in range(n):
            if j and not (S >> (j - 1)) & 1:
                continue
            best = INF
            for k in range(1, n):
                b = 1 << (k - 1)
                if S & b:
                    continue
                v = d[j][k] + f[S | b][k]
                if v < best:
                    best = v
            f[S][j] = best

    best_len = f[0][0]
    order = sorted(range(1, n), key=lambda k: names[k])
    S = 0
    cur = 0
    trip = [0]
    while S != FULL:
        target = f[S][cur]
        for k in order:
            b = 1 << (k - 1)
            if S & b:
                continue
            if d[cur][k] + f[S | b][k] == target:
                trip.append(k)
                S |= b
                cur = k
                break

    # nearest-neighbour trip
    visited = [False] * n
    visited[0] = True
    ntrip = [0]
    cur = 0
    nlen = 0
    for _ in range(n - 1):
        cand = [k for k in range(n) if not visited[k]]
        k = min(cand, key=lambda k: (d[cur][k], names[k]))
        nlen += d[cur][k]
        visited[k] = True
        ntrip.append(k)
        cur = k
    nlen += d[cur][0]

    # legs of the best trip, in order, including the way back
    legs = []
    for i in range(n):
        a = trip[i]
        b = trip[(i + 1) % n]
        legs.append((d[a][b], a, b))
    best_leg = legs[0]
    for leg in legs[1:]:
        if leg[0] > best_leg[0]:
            best_leg = leg
    L, a, b = best_leg

    pct = (nlen - best_len) * 100 / nlen

    print(f"best {best_len}: {' '.join(names[k] for k in trip)}")
    print(f"nearest {nlen}: {' '.join(names[k] for k in ntrip)}")
    print(f"saved {pct:.1f}%, longest leg {names[a]}-{names[b]} {L}")


main()
