from collections import Counter

INF = float('inf')
CHANGE = 4


def tm(s):
    h, m = s.split(':')
    return int(h) * 60 + int(m)


def fmt(t):
    return f"{t // 60:02d}:{t % 60:02d}"


def main():
    legs = []
    for line in open('trains.txt', encoding='utf-8'):
        p = line.split()
        if len(p) < 4:
            continue
        legs.append((p[0], p[1], tm(p[2]), tm(p[3])))

    trips = []
    for line in open('trips.txt', encoding='utf-8'):
        p = line.split()
        if len(p) < 3:
            continue
        trips.append((p[0], p[1], tm(p[2])))

    results = []  # (from, to, arrival or None, n, minutes)
    for S, D, T in trips:
        if S == D:
            results.append((S, D, T, 0, 0))
            continue
        # m[k] = fewest trains of any valid journey from S that ends by boarding leg k
        m = [INF] * len(legs)
        changed = True
        while changed:
            changed = False
            for k, (a, b, dep, arr) in enumerate(legs):
                best = INF
                if a == S and dep >= T:
                    best = 1
                for p, (pa, pb, pdep, parr) in enumerate(legs):
                    if pb == a and m[p] < INF and parr + CHANGE <= dep:
                        best = min(best, m[p] + 1)
                if best < m[k]:
                    m[k] = best
                    changed = True
        best_leg = None
        for k, (a, b, dep, arr) in enumerate(legs):
            if b == D and m[k] < INF:
                key = (arr, m[k])
                if best_leg is None or key < best_leg[0]:
                    best_leg = (key, arr, m[k])
        if best_leg is None:
            results.append((S, D, None, 0, 0))
        else:
            _, arr, n = best_leg[0], best_leg[1], best_leg[2]
            results.append((S, D, arr, n, arr - T))

    out = []
    ways = []
    for S, D, arr, n, mins in results:
        if arr is None:
            out.append(f"{S} -> {D}: no way")
            continue
        word = "train" if n == 1 else "trains"
        out.append(f"{S} -> {D}: {fmt(arr)} ({n} {word}, {mins} min)")
        ways.append(mins)

    if ways:
        out.append(f"mean {sum(ways) / len(ways):.1f}")
    else:
        out.append("mean 0.0")

    dep_count = Counter(a for a, _, _, _ in legs)
    station, cnt = min(dep_count.items(), key=lambda kv: (-kv[1], kv[0]))
    out.append(f"busiest {station} ({cnt})")
    print("\n".join(out))


main()
