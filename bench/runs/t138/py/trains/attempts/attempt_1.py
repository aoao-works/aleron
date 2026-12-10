from collections import Counter

INF = 10 ** 9


def to_min(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def fmt(t):
    return f"{t // 60:02d}:{t % 60:02d}"


def main():
    trains = []
    with open("trains.txt", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            trains.append((p[0], p[1], to_min(p[2]), to_min(p[3])))
    trains.sort(key=lambda t: t[2])

    trips = []
    with open("trips.txt", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            trips.append((p[0], p[1], to_min(p[2])))

    out = []
    minutes_list = []
    for a, b, T in trips:
        if a == b:
            out.append(f"{a} -> {b}: {fmt(T)} (0 trains, 0 min)")
            minutes_list.append(0)
            continue
        cnt = [INF] * len(trains)
        for i, (f_, to_, dep, arr) in enumerate(trains):
            c = INF
            if f_ == a and dep >= T:
                c = 1
            for j in range(i):
                fj, tj, depj, arrj = trains[j]
                if cnt[j] < INF and tj == f_ and arrj + 4 <= dep:
                    c = min(c, cnt[j] + 1)
            cnt[i] = c
        best = None
        for i, (f_, to_, dep, arr) in enumerate(trains):
            if to_ == b and cnt[i] < INF:
                key = (arr, cnt[i])
                if best is None or key < best:
                    best = key
        if best is None:
            out.append(f"{a} -> {b}: no way")
        else:
            arr, n = best
            mins = arr - T
            minutes_list.append(mins)
            word = "train" if n == 1 else "trains"
            out.append(f"{a} -> {b}: {fmt(arr)} ({n} {word}, {mins} min)")

    if minutes_list:
        mean = sum(minutes_list) / len(minutes_list)
        out.append(f"mean {mean:.1f}")
    departures = Counter(t[0] for t in trains)
    busiest = None
    for station in sorted(departures):
        if busiest is None or departures[station] > departures[busiest]:
            busiest = station
    if busiest is not None:
        out.append(f"busiest {busiest} ({departures[busiest]})")
    print("\n".join(out))


main()
