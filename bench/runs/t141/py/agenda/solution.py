import re
from datetime import date, datetime, timedelta

LINE = re.compile(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) (\d+) (\S+) (.*)$")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
RANGE_START = date(2024, 2, 26)
RANGE_END = date(2024, 3, 10)
BASE = datetime(2024, 1, 1)


def repeat_dates(first, kind, n):
    res = []
    if kind == "once":
        return [first]
    if kind == "daily":
        return [first + timedelta(days=k) for k in range(n)]
    if kind == "weekly":
        return [first + timedelta(days=7 * k) for k in range(n)]
    if kind == "workdays":
        cur = first
        while len(res) < n:
            if cur.weekday() < 5:
                res.append(cur)
            cur += timedelta(days=1)
        return res
    if kind == "monthly":
        res = [first]
        y, m = first.year, first.month
        while len(res) < n:
            m += 1
            if m > 12:
                m = 1
                y += 1
            try:
                res.append(date(y, m, first.day))
            except ValueError:
                pass
        return res
    raise ValueError("unknown repeat " + kind)


def main():
    occurrences = []  # (start, end, title)
    with open("events.txt", encoding="utf-8") as f:
        for raw in f:
            text = raw.strip()
            if text == "" or text.startswith("#"):
                continue
            m = LINE.match(text)
            if not m:
                continue
            day_s, time_s, mins_s, repeat, title = m.groups()
            title = title.strip()
            mins = int(mins_s)
            first = date.fromisoformat(day_s)
            if ":" in repeat:
                kind, n_s = repeat.split(":", 1)
                n = int(n_s)
            else:
                kind, n = repeat, 1
            hh, mm = map(int, time_s.split(":"))
            for d in repeat_dates(first, kind, n):
                start = datetime(d.year, d.month, d.day, hh, mm)
                occurrences.append((start, start + timedelta(minutes=mins), title))

    today = [o for o in occurrences if RANGE_START <= o[0].date() <= RANGE_END]

    out = []
    by_day = {}
    for o in today:
        by_day.setdefault(o[0].date(), []).append(o)
    for d in sorted(by_day):
        out.append(f"{d.isoformat()} {DAYS[d.weekday()]}")
        for start, end, title in sorted(by_day[d], key=lambda o: (o[0], o[2])):
            out.append(f"  {start:%H:%M}-{end:%H:%M} {title}")

    conflicts = []
    for i in range(len(today)):
        for j in range(i + 1, len(today)):
            a, b = today[i], today[j]
            if (a[1] - a[0]) < timedelta(minutes=1) or (b[1] - b[0]) < timedelta(minutes=1):
                continue
            if a[0] < b[1] and b[0] < a[1]:
                first, second = sorted([a, b], key=lambda o: (o[0], o[2]))
                later = max(a[0], b[0])
                conflicts.append((later, first[2], second[2]))
    conflicts.sort()
    out.append("conflicts:")
    if not conflicts:
        out.append("  none")
    for later, t1, t2 in conflicts:
        out.append(f"  {later.date().isoformat()} {later:%H:%M} {t1} / {t2}")

    # busy minutes: union of the minutes of the events that start in the days
    spans = []
    for start, end, _ in today:
        s = int((start - BASE).total_seconds() // 60)
        e = int((end - BASE).total_seconds() // 60)
        if e > s:
            spans.append((s, e))
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    busy = sum(e - s for s, e in merged)
    gap = 0
    for k in range(1, len(merged)):
        gap = max(gap, merged[k][0] - merged[k - 1][1])
    out.append(f"busy {busy // 60}h{busy % 60:02d}m")
    out.append(f"longest free {gap // 60}h{gap % 60:02d}m")

    print("\n".join(out))


main()
