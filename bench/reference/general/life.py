g = tuple(open("grid.txt").read().splitlines())
h, w = len(g), len(g[0])
seen, most, at, end = {g: 0}, sum(r.count("#") for r in g), 0, "no repeat"
for s in range(1, 301):
    def cell(r, c):
        n = sum(g[(r + a) % h][(c + b) % w] == "#" for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
        return "#" if n == 3 or n == 2 and g[r][c] == "#" else "."
    g = tuple("".join(cell(r, c) for c in range(w)) for r in range(h))
    live = sum(r.count("#") for r in g)
    if live > most:
        most, at = live, s
    if g in seen:
        end = f"step {s} repeats step {seen[g]}"
        break
    seen[g] = s
print("\n".join(g))
print("live", sum(r.count("#") for r in g))
print(end)
print(f"most {most} at step {at}")
