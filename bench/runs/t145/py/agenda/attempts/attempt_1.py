from datetime import date, datetime, timedelta
import calendar

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WINDOW_START = date(2024, 2, 26)
WINDOW_END = date(2024, 3, 10)


def occurrences(first, kind, n):
    days = []
    if kind == "once":
        return [first]
    if kind == "daily" or kind == "weekly":
        step = 1 if kind == "daily" else 7
        return [first + timedelta(days=step * i) for i in range(n)]
    if kind == "workdays":
        d = first
        while len(days) < n:
            if d.weekday() < 5:
                days.append(d)
            d += timedelta(days=1)
        return days
    if kind == "monthly":
        k = 0
        while len(days) < n:
            total = first.month - 1 + k
            year = first.year + total // 12
            month = total % 12 + 1
            if first.day <= calendar.monthrange(year, month)[1]:
                days.append(date(year, month, first.day))
            k += 1
        return days
    return days


events = []  # (start datetime, minutes, title)
with open("events.txt", encoding="utf-8") as f:
    for raw in f.read().splitlines():
        line = raw.strip()
        if line == "" or line.startswith("#"):
            continue
        day_text, clock, minutes, repeat, title = line.split(None, 4)
        y, mo, dd = map(int, day_text.split("-"))
        hh, mi = map(int, clock.split(":"))
        kind, count = repeat.split(":") if ":" in repeat else (repeat, "1")
        for day in occurrences(date(y, mo, dd), kind, int(count)):
            start = datetime(day.year, day.month, day.day, hh, mi)
            events.append((start, int(minutes), title))

# Events starting in the window.
inside = [e for e in events
          if WINDOW_START <= e[0].date() <= WINDOW_END]
inside.sort(key=lambda e: (e[0], e[2]))

out = []
by_day = {}
for start, minutes, title in inside:
    by_day.setdefault(start.date(), []).append((start, minutes, title))

for day in sorted(by_day):
    out.append(f"{day.isoformat()} {DAYS[day.weekday()]}")
    for start, minutes, title in by_day[day]:
        end = start + timedelta(minutes=minutes)
        out.append(f"  {start:%H:%M}-{end:%H:%M} {title}")

pairs = []
for i in range(len(inside)):
    for j in range(i + 1, len(inside)):
        a = inside[i]
        b = inside[j]
        a_end = a[0] + timedelta(minutes=a[1])
        b_end = b[0] + timedelta(minutes=b[1])
        if a[1] < 1 or b[1] < 1:
            continue
        if b[0] < a_end and a[0] < b_end:
            # a starts first (or same start, then by title since inside is sorted)
            pairs.append((b[0], a[2], b[2], b[0]))

pairs.sort(key=lambda p: (p[0], p[1], p[2]))
out.append("conflicts:")
if not pairs:
    out.append("  none")
for when, first_title, second_title, _ in pairs:
    out.append(f"  {when:%Y-%m-%d %H:%M} {first_title} / {second_title}")

# Busy time: union of the minutes of events that start in the window.
intervals = []
for start, minutes, title in inside:
    if minutes >= 1:
        intervals.append((start, start + timedelta(minutes=minutes)))
intervals.sort()
stretches = []
for s, e in intervals:
    if stretches and s <= stretches[-1][1]:
        if e > stretches[-1][1]:
            stretches[-1][1] = e
    else:
        stretches.append([s, e])

busy = sum(int((e - s).total_seconds() // 60) for s, e in stretches)
longest_free = 0
for prev, nxt in zip(stretches, stretches[1:]):
    gap = int((nxt[0] - prev[1]).total_seconds() // 60)
    longest_free = max(longest_free, gap)

out.append(f"busy {busy // 60}h{busy % 60:02d}m")
out.append(f"longest free {longest_free // 60}h{longest_free % 60:02d}m")

print("\n".join(out))
