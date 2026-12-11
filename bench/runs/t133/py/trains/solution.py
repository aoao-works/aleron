from collections import Counter

INF = float("inf")


def tm(text):
    h, mi = text.split(":")
    return int(h) * 60 + int(mi)


def hm(x):
    return f"{x // 60:02d}:{x % 60:02d}"


def main():
    trains = []
    with open("trains.txt", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) != 4:
                continue
            trains.append((p[0], p[1], tm(p[2]), tm(p[3])))
    trips = []
    with open("trips.txt", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) != 3:
                continue
            trips.append((p[0], p[1], tm(p[2])))

    def earliest(start, dest, t0):
        if start == dest:
            return t0, 0
        # R: earliest time one may be ready to board at a station, with at most j trains
        # A: earliest arrival at a station with at most j trains
        R = {start: t0}
        A = {}
        arrivals = []
        for _ in range(len(trains)):
            newR = dict(R)
            newA = dict(A)
            for s, t, d, a in trains:
                if s in R and d >= R[s]:
                    if t not in newA or a < newA[t]:
                        newA[t] = a
                    if t not in newR or a + 4 < newR[t]:
                        newR[t] = a + 4
            R, A = newR, newA
            arrivals.append(A.get(dest, INF))
        final = arrivals[-1] if arrivals else INF
        if final == INF:
            return None
        for j, a in enumerate(arrivals, 1):
            if a == final:
                return final, j
        return None

    out = []
    minutes_list = []
    for start, dest, t0 in trips:
        res = earliest(start, dest, t0)
        if res is None:
            out.append(f"{start} -> {dest}: no way")
            continue
        arr, n = res
        mins = arr - t0
        minutes_list.append(mins)
        word = "train" if n == 1 else "trains"
        out.append(f"{start} -> {dest}: {hm(arr)} ({n} {word}, {mins} min)")

    mean = sum(minutes_list) / len(minutes_list) if minutes_list else 0
    out.append(f"mean {mean:.1f}")
    departures = Counter(s for s, _, _, _ in trains)
    if departures:
        top = sorted(departures.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        out.append(f"busiest {top[0]} ({top[1]})")
    print("\n".join(out))


main()
