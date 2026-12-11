import re
from datetime import date, datetime, timedelta

LINE = re.compile(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) (\d+) (\S+) (.*)$")
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WINDOW_START = date(2024, 2, 26)
WINDOW_END = date(2024, 3, 10)


def occurrences(start, repeat):
    if repeat == "once":
        return [start]
    kind, _, count = repeat.partition(":")
    n = int(count)
    res = []
    if kind == "daily":
        for i in range(n):
            res.append(start + timedelta(days=i))
    elif kind == "weekly":
        for i in range(n):
            res.append(start + timedelta(days=7 * i))
    elif kind == "workdays":
        cur = start
        while len(res) < n:
            if cur.weekday() < 5:
                res.append(cur)
            cur += timedelta(days=1)
    elif kind == "monthly":
        y, m = start.year, start.month
        while len(res) < n:
            try:
                res.append(datetime(y, m, start.day, start.hour, start.minute))
            except ValueError:
                pass  # this month has no such day
            m += 1
            if m > 12:
                m = 1
                y += 1
    return res


def fmt_min(total):
    return "%dh%02dm" % (total // 60, total % 60)


def main():
    events = []  # dicts with start, end, minutes, title
    with open("events.txt", encoding="utf-8") as f:
        for raw in f:
            text = raw.strip()
            if text == "" or text.startswith("#"):
                continue
            m = LINE.match(text)
            day_s, time_s, minutes_s, repeat, title = m.groups()
            start = datetime.strptime(day_s + " " + time_s, "%Y-%m-%d %H:%M")
            minutes = int(minutes_s)
            for s in occurrences(start, repeat):
                events.append({
                    "start": s,
                    "end": s + timedelta(minutes=minutes),
                    "minutes": minutes,
                    "title": title,
                })

    window = [e for e in events if WINDOW_START <= e["start"].date() <= WINDOW_END]
    window.sort(key=lambda e: (e["start"], e["title"]))

    out = []
    day = WINDOW_START
    while day <= WINDOW_END:
        todays = [e for e in window if e["start"].date() == day]
        if todays:
            out.append("%s %s" % (day.isoformat(), DOW[day.weekday()]))
            for e in todays:
                out.append("  %s-%s %s" % (
                    e["start"].strftime("%H:%M"), e["end"].strftime("%H:%M"), e["title"]))
        day += timedelta(days=1)

    conflicts = []
    for i, first in enumerate(window):
        if first["minutes"] < 1:
            continue
        for second in window[i + 1:]:
            if second["start"] >= first["end"]:
                break
            if second["minutes"] < 1:
                continue
            conflicts.append((second["start"], first["title"], second["title"]))
    conflicts.sort()
    out.append("conflicts:")
    if not conflicts:
        out.append("  none")
    for start, t1, t2 in conflicts:
        out.append("  %s %s %s / %s" % (
            start.strftime("%Y-%m-%d"), start.strftime("%H:%M"), t1, t2))

    # busy time: the union of the minutes of the events that have some length
    base = datetime(2024, 1, 1)
    spans = []
    for e in window:
        if e["minutes"] < 1:
            continue
        a = int((e["start"] - base).total_seconds() // 60)
        b = int((e["end"] - base).total_seconds() // 60)
        spans.append((a, b))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    busy = sum(b - a for a, b in merged)
    longest_free = 0
    for k in range(1, len(merged)):
        gap = merged[k][0] - merged[k - 1][1]
        if gap > longest_free:
            longest_free = gap

    out.append("busy " + fmt_min(busy))
    out.append("longest free " + fmt_min(longest_free))
    print("\n".join(out))


main()
