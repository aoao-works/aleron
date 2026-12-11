from statistics import median

rows = [l.split(",") for l in open("grades.csv", encoding="utf-8").read().splitlines()[1:]]
by = {}
for n, s in rows:
    by.setdefault(n, [])
    if s != "absent":
        by[n].append(float(s))
avgs = sorted(((sum(v) / len(v), n) for n, v in by.items() if v), key=lambda t: (-t[0], t[1]))
table = [["rank", "name", "avg", "best", "n"]]
for a, n in avgs:
    rank = 1 + sum(b > a for b, _ in avgs)
    table.append([str(rank), n, f"{a:.2f}", f"{max(by[n]):.1f}", str(len(by[n]))])
w = [max(len(r[i]) for r in table) for i in range(5)]
for r in table:
    print("  ".join(c.ljust(w[i]) if i == 1 else c.rjust(w[i]) for i, c in enumerate(r)))
print(f"median={median(x for v in by.values() for x in v):.2f}")
print("absent only:", ", ".join(sorted(n for n, v in by.items() if not v)))
