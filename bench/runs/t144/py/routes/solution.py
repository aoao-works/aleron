import math
from functools import lru_cache

names = []
xs = []
ys = []
with open("cities.txt", encoding="utf-8") as f:
    for line in f:
        parts = line.split()
        if len(parts) < 3:
            continue
        names.append(parts[0])
        xs.append(int(parts[1]))
        ys.append(int(parts[2]))

n = len(names)
dist = [
    [round(math.hypot(xs[i] - xs[j], ys[i] - ys[j])) for j in range(n)]
    for i in range(n)
]
FULL = (1 << n) - 1


@lru_cache(maxsize=None)
def rest(mask, c):
    # cheapest way from city c, with the cities in mask already visited,
    # to visit the others and go back to city 0
    if mask == FULL:
        return dist[c][0]
    return min(
        dist[c][x] + rest(mask | (1 << x), x)
        for x in range(n)
        if not (mask >> x) & 1
    )


best_len = rest(1, 0)
tour = [0]
mask = 1
cur = 0
while mask != FULL:
    here = rest(mask, cur)
    cands = [
        x
        for x in range(n)
        if not (mask >> x) & 1 and dist[cur][x] + rest(mask | (1 << x), x) == here
    ]
    nxt = min(cands, key=lambda k: names[k])
    tour.append(nxt)
    mask |= 1 << nxt
    cur = nxt

best_names = [names[i] for i in tour]

# nearest neighbour trip
visited = [False] * n
visited[0] = True
near = [0]
length_near = 0
cur = 0
for _ in range(n - 1):
    nxt = min(
        (x for x in range(n) if not visited[x]),
        key=lambda x: (dist[cur][x], names[x]),
    )
    length_near += dist[cur][nxt]
    visited[nxt] = True
    near.append(nxt)
    cur = nxt
length_near += dist[cur][0]
near_names = [names[i] for i in near]

saved = (length_near - best_len) / length_near * 100

legs = []
for k in range(n):
    a = tour[k]
    b = tour[(k + 1) % n]
    legs.append((dist[a][b], names[a], names[b]))
longest = legs[0]
for leg in legs[1:]:
    if leg[0] > longest[0]:
        longest = leg

print(f"best {best_len}: {' '.join(best_names)}")
print(f"nearest {length_near}: {' '.join(near_names)}")
print(f"saved {saved:.1f}%, longest leg {longest[1]}-{longest[2]} {longest[0]}")
