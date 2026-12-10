import calendar
import re
from datetime import date, datetime, timedelta

WINDOW_START = date(2024, 2, 26)
WINDOW_END = date(2024, 3, 10)
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
EVENT = re.compile(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) (\d+) (\S+) (.+)")


def occurrences(first, repeat):
    kind, _, count = repeat.partition(":")
    if kind == "once":
        return [first]
    n = int(count)
    result = []
    if kind == "daily":
        return [first + timedelta(days=i) for i in range(n)]
    if kind == "weekly":
        return [first + timedelta(days=7 * i) for i in range(n)]
    if kind == "workdays":
        cur = first
        while len(result) < n:
            if cur.weekday() < 5:
                result.append(cur)
            cur += timedelta(days=1)
        return result
    if kind == "monthly":
        year, month = first.year, first.month
        while len(result) < n:
            last_day = calendar.monthrange(year, month)[1]
            if first.day <= last_day:
                result.append(first.replace(year=year, month=month))
            month += 1
            if month > 12:
                month = 1
                year += 1
        return result
    return [first]


events = []
with open("events.txt", encoding="utf-8") as f:
    for raw in f:
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        m = EVENT.fullmatch(text)
        date_s, time_s, minutes, repeat, title = m.groups()
        first = datetime.strptime(f"{date_s} {time_s}", "%Y-%m-%d %H:%M")
        for start in occurrences(first, repeat):
            events.append((start, int(minutes), title))

in_window = [e for e in events if WINDOW_START <= e[0].date() <= WINDOW_END]
in_window.sort(key=lambda e: (e[0], e[2]))

out = []
current_day = None
for start, minutes, title in in_window:
    day = start.date()
    if day != current_day:
        current_day = day
        out.append(f"{day.isoformat()} {DAYS[day.weekday()]}")
    end = start + timedelta(minutes=minutes)
    out.append(f"  {start:%H:%M}-{end:%H:%M} {title}")

conflicts = []
for a in range(len(in_window)):
    s1, m1, t1 = in_window[a]
    for b in range(a + 1, len(in_window)):
        s2, m2, t2 = in_window[b]
        if m1 < 1 or m2 < 1:
            continue
        if s2 < s1 + timedelta(minutes=m1):
            conflicts.append((s2, t1, t2))
conflicts.sort()

out.append("conflicts:")
if conflicts:
    for s2, t1, t2 in conflicts:
        out.append(f"  {s2:%Y-%m-%d %H:%M} {t1} / {t2}")
else:
    out.append("  none")

intervals = sorted(
    (start, start + timedelta(minutes=minutes))
    for start, minutes, _ in in_window
    if minutes > 0
)
merged = []
for s, e in intervals:
    if merged and s <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], e)
    else:
        merged.append([s, e])

one_minute = timedelta(minutes=1)
busy = sum((e - s) // one_minute for s, e in merged)
gaps = [(merged[i + 1][0] - merged[i][1]) // one_minute for i in range(len(merged) - 1)]
free = max(gaps) if gaps else 0

out.append(f"busy {busy // 60}h{busy % 60:02d}m")
out.append(f"longest free {free // 60}h{free % 60:02d}m")

print("\n".join(out))
