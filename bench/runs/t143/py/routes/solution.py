import math


def read_cities(path):
    cities = []
    with open(path, encoding="utf-8") as f:
        for line in f.read().splitlines():
            parts = line.split()
            if not parts:
                continue
            name = " ".join(parts[:-2])
            x, y = int(parts[-2]), int(parts[-1])
            cities.append((name, x, y))
    return cities


cities = read_cities("cities.txt")
names = [c[0] for c in cities]
n = len(cities)


def distance(a, b):
    ax, ay = cities[a][1], cities[a][2]
    bx, by = cities[b][1], cities[b][2]
    return int(math.floor(math.hypot(ax - bx, ay - by) + 0.5))


dist = [[distance(a, b) for b in range(n)] for a in range(n)]

full = (1 << n) - 1
INF = float("inf")

# g[mask][j]: the shortest way from city j, with the cities in mask already
# visited (mask contains the start 0 and j), back to the start.
g = [None] * (1 << n)
for mask in range(full, 0, -1):
    if not mask & 1:
        continue
    row = [INF] * n
    for j in range(n):
        if not (mask >> j) & 1:
            continue
        if mask == full:
            row[j] = dist[j][0]
            continue
        best = INF
        for k in range(n):
            if (mask >> k) & 1:
                continue
            value = dist[j][k] + g[mask | (1 << k)][k]
            if value < best:
                best = value
        row[j] = best
    g[mask] = row

best_length = g[1][0]

# the alphabetically first of the shortest trips: at each step take the
# smallest name that still allows a shortest completion
order_by_name = sorted(range(1, n), key=lambda k: names[k])
tour = [0]
mask = 1
cur = 0
while mask != full:
    for k in order_by_name:
        if (mask >> k) & 1:
            continue
        if dist[cur][k] + g[mask | (1 << k)][k] == g[mask][cur]:
            tour.append(k)
            mask |= 1 << k
            cur = k
            break

tour_closed = tour + [0]
best_text = " ".join(names[t] for t in tour)

# nearest neighbour trip
visited = [False] * n
visited[0] = True
near = [0]
cur = 0
for _ in range(n - 1):
    choice = None
    for k in order_by_name:
        if visited[k]:
            continue
        if choice is None or dist[cur][k] < dist[cur][choice]:
            choice = k
    visited[choice] = True
    near.append(choice)
    cur = choice
near_length = sum(dist[near[i]][near[i + 1]] for i in range(n - 1)) + dist[near[-1]][0]
near_text = " ".join(names[t] for t in near)

saved = (near_length - best_length) * 100 / near_length

longest = -1
leg = None
for i in range(len(tour_closed) - 1):
    a, b = tour_closed[i], tour_closed[i + 1]
    if dist[a][b] > longest:
        longest = dist[a][b]
        leg = (a, b)

print(f"best {best_length}: {best_text}")
print(f"nearest {near_length}: {near_text}")
print(f"saved {saved:.1f}%, longest leg {names[leg[0]]}-{names[leg[1]]} {longest}")
