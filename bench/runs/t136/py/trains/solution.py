def tm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def hm(t):
    return f"{t // 60:02d}:{t % 60:02d}"


trains = []
with open("trains.txt") as f:
    for line in f:
        p = line.split()
        if len(p) == 4:
            trains.append((p[0], p[1], tm(p[2]), tm(p[3])))
trains.sort(key=lambda e: e[2])

trips = []
with open("trips.txt") as f:
    for line in f:
        p = line.split()
        if len(p) == 3:
            trips.append((p[0], p[1], tm(p[2])))

departures = {}
for a, b, dep, arr in trains:
    departures[a] = departures.get(a, 0) + 1

INF = float("inf")
out = []
mins = []
for frm, to, t in trips:
    if frm == to:
        out.append(f"{frm} -> {to}: {hm(t)} (0 trains, 0 min)")
        mins.append(0)
        continue
    # f[i] = fewest trains of any valid journey whose last train is trains[i]
    f = []
    for i, (a, b, dep, arr) in enumerate(trains):
        best = INF
        if a == frm and dep >= t:
            best = 1
        for j in range(i):
            pa, pb, pdep, parr = trains[j]
            if f[j] < INF and pb == a and parr + 4 <= dep:
                best = min(best, f[j] + 1)
        f.append(best)
    arrival = None
    n = None
    for i, (a, b, dep, arr) in enumerate(trains):
        if b == to and f[i] < INF:
            if arrival is None or (arr, f[i]) < (arrival, n):
                arrival, n = arr, f[i]
    if arrival is None:
        out.append(f"{frm} -> {to}: no way")
    else:
        m = arrival - t
        mins.append(m)
        word = "train" if n == 1 else "trains"
        out.append(f"{frm} -> {to}: {hm(arrival)} ({n} {word}, {m} min)")

mean = sum(mins) / len(mins) if mins else 0.0
out.append(f"mean {mean:.1f}")
busiest = min(departures, key=lambda s: (-departures[s], s))
out.append(f"busiest {busiest} ({departures[busiest]})")
print("\n".join(out))
