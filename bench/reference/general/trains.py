from collections import Counter
def m(t): h, x = t.split(":"); return int(h) * 60 + int(x)
trains = sorted(((m(d), m(a), f, t) for f, t, d, a in (l.split() for l in open("trains.txt"))))
mins = []
for line in open("trips.txt"):
    src, dst, t = line.split()
    t0 = m(t)
    if src == dst: best = (t0, 0)
    else:
        # at[station] = all (arrival, trains) pairs; trains all take more than 0 minutes and are sorted by departure
        at, best = {}, None
        for d, a, f, g in trains:
            n = []
            if f == src and d >= t0: n.append(1)
            n += [k + 1 for x, k in at.get(f, []) if x + 4 <= d]
            if n: at.setdefault(g, []).append((a, min(n)))
        best = min(at[dst]) if dst in at else None
    if best is None: print(f"{src} -> {dst}: no way"); continue
    a, n = best
    mins.append(a - t0)
    print(f"{src} -> {dst}: {a // 60:02d}:{a % 60:02d} ({n} train{'' if n == 1 else 's'}, {a - t0} min)")
print(f"mean {sum(mins) / len(mins):.1f}")
c = Counter(t[2] for t in trains)
s = min(c, key=lambda x: (-c[x], x))
print(f"busiest {s} ({c[s]})")
