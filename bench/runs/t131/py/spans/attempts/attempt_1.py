import re
from collections import defaultdict

TIME_RE = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])")
DAY_START = 9 * 60
DAY_END = 18 * 60


def to_minutes(text):
    if not TIME_RE.fullmatch(text):
        return None
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


def fmt(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main():
    with open("bookings.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()

    rooms = defaultdict(list)
    invalid = 0
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) != 3:
            invalid += 1
            continue
        room, start_text, end_text = parts
        start = to_minutes(start_text)
        end = to_minutes(end_text)
        if start is None or end is None or end <= start:
            invalid += 1
            continue
        rooms[room].append((start, end))

    for room in sorted(rooms):
        merged = []
        for start, end in sorted(rooms[room]):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])

        busy = sum(end - start for start, end in merged)

        best_gap = 0
        best_span = None
        previous = DAY_START
        for start, end in merged:
            if start - previous > best_gap:
                best_gap = start - previous
                best_span = (previous, start)
            previous = max(previous, end)
        if DAY_END - previous > best_gap:
            best_gap = DAY_END - previous
            best_span = (previous, DAY_END)

        spans = " ".join(f"{fmt(s)}-{fmt(e)}" for s, e in merged)
        if best_span is None:
            gap = "none"
        else:
            gap = f"{fmt(best_span[0])}-{fmt(best_span[1])}"
        print(f"{room}: {spans} busy={busy} gap={gap}")

    print(f"invalid={invalid}")


main()
