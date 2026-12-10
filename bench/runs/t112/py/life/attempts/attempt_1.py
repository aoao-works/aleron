def key(g):
    return tuple(bytes(r) for r in g)


def step(g, H, W):
    new = []
    for y in range(H):
        up = g[(y - 1) % H]
        mid = g[y]
        dn = g[(y + 1) % H]
        out = [0] * W
        for x in range(W):
            l = (x - 1) % W
            r = (x + 1) % W
            n = (up[l] + up[x] + up[r]
                 + mid[l] + mid[r]
                 + dn[l] + dn[x] + dn[r])
            if n == 3 or (n == 2 and mid[x]):
                out[x] = 1
        new.append(out)
    return new


def main():
    with open("grid.txt", encoding="utf-8") as f:
        rows = [line.strip() for line in f]
    rows = [r for r in rows if r]
    H = len(rows)
    W = len(rows[0])
    g = [[1 if c == "#" else 0 for c in r] for r in rows]

    seen = {key(g): 0}
    best = sum(map(sum, g))
    best_step = 0
    repeat = None
    for s in range(1, 301):
        g = step(g, H, W)
        count = sum(map(sum, g))
        if count > best:
            best = count
            best_step = s
        k = key(g)
        if k in seen:
            repeat = (s, seen[k])
            break
        seen[k] = s

    for r in g:
        print("".join("#" if c else "." for c in r))
    live = sum(map(sum, g))
    print(f"live {live}")
    if repeat is not None:
        print(f"step {repeat[0]} repeats step {repeat[1]}")
    else:
        print("no repeat")
    print(f"most {best} at step {best_step}")


main()
