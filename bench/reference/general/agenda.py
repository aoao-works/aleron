from datetime import date, datetime, timedelta

FROM, TO = datetime(2024, 2, 26), datetime(2024, 3, 11)
events = []
for line in open("events.txt", encoding="utf-8"):
    if not line.strip() or line.startswith("#"):
        continue
    day, at, mins, rep, title = line.strip().split(None, 4)
    first = datetime.strptime(f"{day} {at}", "%Y-%m-%d %H:%M")
    kind, _, n = rep.partition(":")
    n = int(n) if n else 1
    t, k = first, 0
    while k < n:
        if not (kind == "workdays" and t.weekday() > 4):
            k += 1
            if FROM <= t < TO:
                events.append((t, t + timedelta(minutes=int(mins)), title))
        if kind == "monthly":
            y, m = t.year, t.month
            while True:
                y, m = (y, m + 1) if m < 12 else (y + 1, 1)
                try:
                    t = datetime.combine(date(y, m, first.day), first.time())
                    break
                except ValueError:
                    pass
        else:
            t += timedelta(days=7 if kind == "weekly" else 1)
events.sort(key=lambda e: (e[0], e[2]))
day = None
for a, b, title in events:
    if a.date() != day:
        day = a.date()
        print(day, a.strftime("%a"))
    print(f"  {a:%H:%M}-{b:%H:%M} {title}")
print("conflicts:")
pairs = []
for i, x in enumerate(events):
    for y in events[i + 1:]:
        if y[0] < x[1] and x[0] < y[1] and x[0] < x[1] and y[0] < y[1]:
            pairs.append((y[0], x[2], y[2]))
for t, p, q in sorted(pairs):
    print(f"  {t:%Y-%m-%d %H:%M} {p} / {q}")
if not pairs:
    print("  none")
runs = []
for a, b, _ in sorted(e for e in events if e[0] < e[1]):
    if runs and a <= runs[-1][1]:
        runs[-1][1] = max(runs[-1][1], b)
    else:
        runs.append([a, b])


def show(m):
    return f"{m // 60}h{m % 60:02d}m"


busy = sum(int((b - a).total_seconds()) // 60 for a, b in runs)
free = max((int((c[0] - d[1]).total_seconds()) // 60 for d, c in zip(runs, runs[1:])), default=0)
print(f"busy {show(busy)}")
print(f"longest free {show(free)}")
