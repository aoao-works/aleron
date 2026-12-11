from collections import Counter

INF = float("inf")
CHANGE = 4


def to_min(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def fmt(a):
    return f"{a // 60:02d}:{a % 60:02d}"


def main():
    trains = []
    with open("trains.txt", encoding="utf-8") as f:
        for raw in f:
            p = raw.split()
            if len(p) == 4:
                trains.append((p[0], p[1], to_min(p[2]), to_min(p[3])))

    trips = []
    with open("trips.txt", encoding="utf-8") as f:
        for raw in f:
            p = raw.split()
            if len(p) == 3:
                trips.append((p[0], p[1], to_min(p[2])))

    out = []
    minutes_list = []
    for src, dst, t in trips:
        if src == dst:
            out.append(f"{src} -> {dst}: {fmt(t)} (0 trains, 0 min)")
            minutes_list.append(0)
            continue

        # layers[j][station] = earliest arrival there using exactly j trains
        layers = [None]
        best = None  # (arrival, trains)
        j = 0
        while j < len(trains):
            ready_at = {}
            if j == 0:
                ready_at[src] = t
            else:
                for st, arr in layers[j].items():
                    ready_at[st] = arr + CHANGE
            nxt = {}
            for u, v, dep, arr in trains:
                if u in ready_at and dep >= ready_at[u]:
                    if arr < nxt.get(v, INF):
                        nxt[v] = arr
            if not nxt:
                break
            layers.append(nxt)
            j += 1
            if dst in nxt:
                cand = (nxt[dst], j)
                if best is None or cand < best:
                    best = cand

        if best is None:
            out.append(f"{src} -> {dst}: no way")
            continue
        arr, n = best
        mins = arr - t
        minutes_list.append(mins)
        word = "train" if n == 1 else "trains"
        out.append(f"{src} -> {dst}: {fmt(arr)} ({n} {word}, {mins} min)")

    mean = sum(minutes_list) / len(minutes_list) if minutes_list else 0.0
    out.append(f"mean {mean:.1f}")

    counts = Counter(u for u, _, _, _ in trains)
    station, cnt = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    out.append(f"busiest {station} ({cnt})")
    print("\n".join(out))


if __name__ == "__main__":
    main()
