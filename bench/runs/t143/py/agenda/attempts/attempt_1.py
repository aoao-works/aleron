from datetime import date, datetime, timedelta
from itertools import combinations

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
RANGE_FIRST = date(2024, 2, 26)
RANGE_LAST = date(2024, 3, 10)


def occurrences(first, repeat):
    if repeat == "once":
        return [first]
    kind, _, count = repeat.partition(":")
    n = int(count)
    days = []
    if kind == "daily":
        return [first + timedelta(days=i) for i in range(n)]
    if kind == "weekly":
        return [first + timedelta(days=7 * i) for i in range(n)]
    if kind == "workdays":
        cur = first
        while len(days) < n:
            if cur.weekday() < 5:
                days.append(cur)
            cur += timedelta(days=1)
        return days
    if kind == "monthly":
        year, month = first.year, first.month
        while len(days) < n:
            try:
                days.append(date(year, month, first.day))
            except ValueError:
                pass
            month += 1
            if month == 13:
                month = 1
                year += 1
        return days
    return [first]


events = []  # dicts with start, end, minutes, title
with open("events.txt", encoding="utf-8") as f:
    for line in f.read().splitlines():
        text = line.strip()
        if text == "" or text.startswith("#"):
            continue
        day_text, time_text, minutes_text, repeat, title = text.split(None, 4)
        first = datetime.strptime(day_text, "%Y-%m-%d").date()
        clock = datetime.strptime(time_text, "%H:%M").time()
        minutes = int(minutes_text)
        for day in occurrences(first, repeat):
            start = datetime.combine(day, clock)
            events.append({
                "start": start,
                "end": start + timedelta(minutes=minutes),
                "minutes": minutes,
                "title": title,
            })

in_range = [e for e in events if RANGE_FIRST <= e["start"].date() <= RANGE_LAST]
in_range.sort(key=lambda e: (e["start"], e["title"]))

for day_index in range((RANGE_LAST - RANGE_FIRST).days + 1):
    day = RANGE_FIRST + timedelta(days=day_index)
    todays = [e for e in in_range if e["start"].date() == day]
    if not todays:
        continue
    print(f"{day:%Y-%m-%d} {DAYS[day.weekday()]}")
    for e in todays:
        print(f"  {e['start']:%H:%M}-{e['end']:%H:%M} {e['title']}")

print("conflicts:")
conflicts = []
for a, b in combinations(in_range, 2):
    if a["minutes"] < 1 or b["minutes"] < 1:
        continue
    if b["start"] < a["end"]:
        conflicts.append((b["start"], a["title"], b["title"]))
conflicts.sort()
if not conflicts:
    print("  none")
for when, first_title, second_title in conflicts:
    print(f"  {when:%Y-%m-%d} {when:%H:%M} {first_title} / {second_title}")

# busy stretches: merged intervals of the events that start in the range
intervals = sorted((e["start"], e["end"]) for e in in_range if e["minutes"] > 0)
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


def hm(total):
    return f"{total // 60}h{total % 60:02d}m"


print(f"busy {hm(busy)}")
print(f"longest free {hm(longest_free)}")
