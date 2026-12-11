from math import hypot

cities = []
for line in open("cities.txt", encoding="utf-8"):
    if line.strip():
        name, x, y = line.split()
        cities.append((name, int(x), int(y)))
start, rest = cities[0], sorted(cities[1:])
cs = [start, *rest]                                  # the others in alphabetical order
n = len(cs)
dist = [[int(hypot(a[1] - b[1], a[2] - b[2]) + 0.5) for b in cs] for a in cs]
full = (1 << n) - 2
# best[mask][i]: the shortest way from i through the cities of mask, back to the start
best = [[None] * n for _ in range(1 << n)]
for i in range(n):
    best[0][i] = dist[i][0]
for mask in range(2, 1 << n, 2):
    for i in range(n):
        if not mask >> i & 1:
            best[mask][i] = min(dist[i][j] + best[mask ^ 1 << j][j] for j in range(1, n) if mask >> j & 1)
mask, i, trip = full, 0, [0]
while mask:
    for j in range(1, n):
        if mask >> j & 1 and dist[i][j] + best[mask ^ 1 << j][j] == best[mask][i]:
            mask ^= 1 << j
            i = j
            trip.append(j)
            break
near, left = [0], set(range(1, n))
while left:
    j = min(left, key=lambda j: (dist[near[-1]][j], cs[j][0]))
    near.append(j)
    left.remove(j)


def legs(t):
    return [(a, b, dist[a][b]) for a, b in zip(t, t[1:] + t[:1])]


def length(t):
    return sum(d for _, _, d in legs(t))


assert length(trip) == best[full][0]
print(f"best {length(trip)}: {' '.join(cs[i][0] for i in trip)}")
print(f"nearest {length(near)}: {' '.join(cs[i][0] for i in near)}")
a, b, d = max(legs(trip), key=lambda x: x[2])
print(f"saved {100 * (length(near) - length(trip)) / length(near):.1f}%, longest leg {cs[a][0]}-{cs[b][0]} {d}")
