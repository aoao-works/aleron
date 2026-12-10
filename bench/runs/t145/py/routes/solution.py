import math

cities = []
with open("cities.txt", encoding="utf-8") as f:
    for line in f.read().splitlines():
        parts = line.split()
        if len(parts) == 3:
            cities.append((parts[0], int(parts[1]), int(parts[2])))

names = [c[0] for c in cities]
n = len(cities)
D = [[0] * n for _ in range(n)]
for a in range(n):
    for b in range(n):
        dx = cities[a][1] - cities[b][1]
        dy = cities[a][2] - cities[b][2]
        D[a][b] = int(math.hypot(dx, dy) + 0.5)

# Held-Karp, start at city 0. Cities 1..n-1 are bits 0..n-2 of a mask.
N = n - 1
FULL = (1 << N) - 1
INF = float("inf")

# H[mask][j]: shortest cost from city j (j in mask) through the cities not in mask
# and back to city 0.
H = [[INF] * n for _ in range(1 << N)]
for mask in range(FULL, 0, -1):
    for j in range(1, n):
        if not (mask >> (j - 1)) & 1:
            continue
        if mask == FULL:
            H[mask][j] = D[j][0]
            continue
        best = INF
        for k in range(1, n):
            bit = 1 << (k - 1)
            if mask & bit:
                continue
            value = D[j][k] + H[mask | bit][k]
            if value < best:
                best = value
        H[mask][j] = best

best_len = min(D[0][k] + H[1 << (k - 1)][k] for k in range(1, n))

# Walk the best trips, always taking the alphabetically first city that keeps the length optimal.
trip = [0]
mask = 0
cur = 0
needed = best_len
while len(trip) < n:
    chosen = None
    for k in sorted(range(1, n), key=lambda x: names[x]):
        bit = 1 << (k - 1)
        if mask & bit:
            continue
        if D[cur][k] + H[mask | bit][k] == needed:
            chosen = k
            break
    bit = 1 << (chosen - 1)
    needed = H[mask | bit][chosen]
    mask |= bit
    cur = chosen
    trip.append(chosen)

# Nearest-neighbour trip.
unvisited = set(range(1, n))
nn = [0]
nn_len = 0
cur = 0
while unvisited:
    nxt = min(unvisited, key=lambda k: (D[cur][k], names[k]))
    nn_len += D[cur][nxt]
    nn.append(nxt)
    unvisited.remove(nxt)
    cur = nxt
nn_len += D[cur][0]

print(f"best {best_len}: " + " ".join(names[i] for i in trip))
print(f"nearest {nn_len}: " + " ".join(names[i] for i in nn))

legs = []
for i in range(n):
    a = trip[i]
    b = trip[(i + 1) % n]
    legs.append((D[a][b], names[a], names[b]))
longest = max(legs, key=lambda leg: leg[0])
# max() keeps the first of equal maxima, as required.
pct = (nn_len - best_len) / nn_len * 100
print(f"saved {pct:.1f}%, longest leg {longest[1]}-{longest[2]} {longest[0]}")
