import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    return tuple(row for row in text.split("\n") if row)


def step(g):
    h = len(g)
    w = len(g[0])
    new = []
    for y in range(h):
        row = []
        for x in range(w):
            n = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    if g[(y + dy) % h][(x + dx) % w] == "#":
                        n += 1
            alive = g[y][x] == "#"
            row.append("#" if (n == 3 or (alive and n == 2)) else ".")
        new.append("".join(row))
    return tuple(new)


def count(g):
    return sum(row.count("#") for row in g)


def main():
    g = load("grid.txt")
    history = {g: 0}
    live_counts = [count(g)]
    cur = g
    repeat = None
    for s in range(1, 301):
        cur = step(cur)
        if cur in history:
            repeat = (s, history[cur])
            break
        history[cur] = s
        live_counts.append(count(cur))

    out = list(cur)
    out.append(f"live {count(cur)}")
    if repeat is None:
        out.append("no repeat")
    else:
        out.append(f"step {repeat[0]} repeats step {repeat[1]}")
    m = max(live_counts)
    first = live_counts.index(m)
    out.append(f"most {m} at step {first}")
    sys.stdout.write("\n".join(out) + "\n")


main()
