import math

cities = []
with open("cities.txt", encoding="utf-8") as f:
    for line in f.read().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            cities.append((parts[0], int(parts[1]), int(parts[2])))

n = len(cities)
names = [c[0] for c in cities]
D = [[0] * n for _ in range(n)]
for a in range(n):
    for b in range(n):
        dx = cities[a][1] - cities[b][1]
        dy = cities[a][2] - cities[b][2]
        D[a][b] = round(math.sqrt(dx * dx + dy * dy))

m = n - 1  # the other cities; city j + 1 is bit j
FULL = (1 << m) - 1
INF = float("inf")

# g[mask][j]: the least length from city j+1 (visited set mask, containing j) back to the start
g = [[INF] * m for _ in range(1 << m)]
for mask in range(FULL, 0, -1):
    for j in range(m):
        if not (mask >> j) & 1:
            continue
        if mask == FULL:
            g[mask][j] = D[j + 1][0]
            continue
        best = INF
        for k in range(m):
            if not (mask >> k) & 1:
                value = D[j + 1][k + 1] + g[mask | (1 << k)][k]
                if value < best:
                    best = value
        g[mask][j] = best

best_len = min(D[0][k + 1] + g[1 << k][k] for k in range(m))

# the best trip: from the start, always the alphabetically first city that keeps the best length
trip = [0]
mask = 0
cur = 0
target = best_len
while mask != FULL:
    choice = None
    for k in range(m):
        if (mask >> k) & 1:
            continue
        nxt = mask | (1 << k)
        step = D[cur][k + 1]
        if step + g[nxt][k] == target:
            if choice is None or names[k + 1] < names[choice + 1]:
                choice = k
    k = choice
    target = g[mask | (1 << k)][k]
    mask |= 1 << k
    cur = k + 1
    trip.append(cur)

best_names = [names[i] for i in trip]

# the nearest-neighbour trip
visited = [False] * n
visited[0] = True
nearest_order = [0]
nearest_len = 0
here = 0
for _ in range(n - 1):
    options = [j for j in range(n) if not visited[j]]
    nxt = min(options, key=lambda j: (D[here][j], names[j]))
    nearest_len += D[here][nxt]
    visited[nxt] = True
    nearest_order.append(nxt)
    here = nxt
nearest_len += D[here][0]
nearest_names = [names[i] for i in nearest_order]

# legs of the best trip, in order, with the way back to the start
legs = []
for i in range(len(trip)):
    a = trip[i]
    b = trip[(i + 1) % len(trip)]
    legs.append((D[a][b], names[a], names[b]))
longest = max(legs, key=lambda leg: leg[0])
# max returns the first of equal values, as the trip requires
for leg in legs:
    if leg[0] == longest[0]:
        longest = leg
        break

saved = (nearest_len - best_len) / nearest_len * 100

print(f"best {best_len}: {' '.join(best_names)}")
print(f"nearest {nearest_len}: {' '.join(nearest_names)}")
print(f"saved {saved:.1f}%, longest leg {longest[1]}-{longest[2]} {longest[0]}")
