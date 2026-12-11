import heapq

g = open("maze.txt", encoding="utf-8").read().splitlines()
h, w = len(g), len(g[0])
find = lambda c: next((y, x) for y in range(h) for x in range(w) if g[y][x] == c)
s, e = find("S"), find("E")
dist, q = {s: 0}, [(0, s)]
while q:
    d, (y, x) = heapq.heappop(q)
    if d > dist[y, x]:
        continue
    for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
        if 0 <= ny < h and 0 <= nx < w and g[ny][nx] != "#":
            nd = d + (int(g[ny][nx]) if g[ny][nx].isdigit() else 0)
            if nd < dist.get((ny, nx), 1 << 30):
                dist[ny, nx] = nd
                heapq.heappush(q, (nd, (ny, nx)))
print(f"size: {h}x{w}")
print(f"cost: {dist.get(e, 'none')}")
print(f"reachable: {len(dist)}")
walls = [r.count("#") for r in g]
print(f"walls: {max(walls)} in row {walls.index(max(walls))}")
