from collections import Counter


def tm(s):
    h, m = s.split(':')
    return int(h) * 60 + int(m)


def fmt(x):
    return f"{x // 60:02d}:{x % 60:02d}"


trains = []
with open('trains.txt') as f:
    for line in f:
        p = line.split()
        if len(p) < 4:
            continue
        trains.append((p[0], p[1], tm(p[2]), tm(p[3])))
trains.sort(key=lambda t: (t[2], t[3]))

trips = []
with open('trips.txt') as f:
    for line in f:
        p = line.split()
        if len(p) < 3:
            continue
        trips.append((p[0], p[1], tm(p[2])))


def earliest(a, b, t):
    if a == b:
        return (t, 0)
    # labels[station] = set of (time at station, trains taken).
    # The start label is t - 4 so that a train may leave at t itself.
    labels = {a: {(t - 4, 0)}}
    for (A, B, d, r) in trains:
        for (T, c) in list(labels.get(A, ())):
            if T + 4 <= d:
                labels.setdefault(B, set()).add((r, c + 1))
    cand = labels.get(b)
    if not cand:
        return None
    return min(cand)


out = []
mins = []
for a, b, t in trips:
    res = earliest(a, b, t)
    if res is None:
        out.append(f"{a} -> {b}: no way")
        continue
    arr, n = res
    m = arr - t
    mins.append(m)
    word = "train" if n == 1 else "trains"
    out.append(f"{a} -> {b}: {fmt(arr)} ({n} {word}, {m} min)")

mean = sum(mins) / len(mins) if mins else 0
out.append(f"mean {mean:.1f}")

cnt = Counter(t[0] for t in trains)
bs, bc = sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[0]
out.append(f"busiest {bs} ({bc})")
print("\n".join(out))
