import calendar
from datetime import date, datetime, time, timedelta

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WINDOW_START = date(2024, 2, 26)
WINDOW_END = date(2024, 3, 10)


def occurrence_dates(first, kind, count):
    if kind == "once":
        return [first]
    dates = []
    if kind == "daily":
        return [first + timedelta(days=i) for i in range(count)]
    if kind == "weekly":
        return [first + timedelta(days=7 * i) for i in range(count)]
    if kind == "workdays":
        day = first
        while len(dates) < count:
            if day.weekday() < 5:
                dates.append(day)
            day += timedelta(days=1)
        return dates
    if kind == "monthly":
        year, month = first.year, first.month
        while len(dates) < count:
            if first.day <= calendar.monthrange(year, month)[1]:
                dates.append(date(year, month, first.day))
            month += 1
            if month > 12:
                month = 1
                year += 1
        return dates
    return []


events = []  # (start, end, title)
with open("events.txt", encoding="utf-8") as f:
    for raw in f.read().splitlines():
        text = raw.strip()
        if text == "" or text.startswith("#"):
            continue
        parts = text.split(None, 4)
        first = date.fromisoformat(parts[0])
        hour, minute = (int(x) for x in parts[1].split(":"))
        minutes = int(parts[2])
        kind, _, count_text = parts[3].partition(":")
        count = int(count_text) if count_text else 1
        title = parts[4]
        for day in occurrence_dates(first, kind, count):
            if WINDOW_START <= day <= WINDOW_END:
                start = datetime.combine(day, time(hour, minute))
                events.append((start, start + timedelta(minutes=minutes), title))

events.sort(key=lambda e: (e[0], e[2]))

by_day = {}
for event in events:
    by_day.setdefault(event[0].date(), []).append(event)

for day in sorted(by_day):
    print(f"{day.isoformat()} {DAYS[day.weekday()]}")
    for start, end, title in by_day[day]:
        print(f"  {start:%H:%M}-{end:%H:%M} {title}")

print("conflicts:")
ONE_MINUTE = timedelta(minutes=1)
pairs = []
for i, first in enumerate(events):
    for second in events[i + 1:]:
        if first[1] - first[0] < ONE_MINUTE or second[1] - second[0] < ONE_MINUTE:
            continue
        if second[0] < first[1]:
            pairs.append((second[0], first[2], second[2]))
if pairs:
    for when, first_title, second_title in sorted(pairs):
        print(f"  {when:%Y-%m-%d} {when:%H:%M} {first_title} / {second_title}")
else:
    print("  none")

# busy stretches: merged minutes of all events
merged = []
for start, end, _ in sorted((e[0], e[1], e[2]) for e in events):
    if end <= start:
        continue
    if merged and start <= merged[-1][1]:
        if end > merged[-1][1]:
            merged[-1][1] = end
    else:
        merged.append([start, end])

busy = sum(int((end - start).total_seconds() // 60) for start, end in merged)
gaps = [int((merged[i + 1][0] - merged[i][1]).total_seconds() // 60) for i in range(len(merged) - 1)]
longest_free = max(gaps) if gaps else 0

print(f"busy {busy // 60}h{busy % 60:02d}m")
print(f"longest free {longest_free // 60}h{longest_free % 60:02d}m")
