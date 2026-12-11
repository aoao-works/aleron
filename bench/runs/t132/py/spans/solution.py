import re

TIME = re.compile(r"[0-9]{2}:[0-9]{2}")


def parse_time(text):
    if TIME.fullmatch(text) is None:
        return None
    h, m = int(text[:2]), int(text[3:])
    if h > 23 or m > 59:
        return None
    return h * 60 + m


def fmt(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def main():
    with open("bookings.csv", encoding="utf-8") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    rooms = {}
    invalid = 0
    for line in lines[1:]:  # first line is the header
        parts = line.split(",")
        if len(parts) != 3:
            invalid += 1
            continue
        room, start_text, end_text = parts
        start = parse_time(start_text)
        end = parse_time(end_text)
        if start is None or end is None or end <= start:
            invalid += 1
            continue
        rooms.setdefault(room, []).append((start, end))

    day_start, day_end = 9 * 60, 18 * 60

    for room in sorted(rooms):
        merged = []
        for start, end in sorted(rooms[room]):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])

        busy = sum(e - s for s, e in merged)

        best_len = 0
        best = None
        prev = day_start
        for s, e in merged:
            gap_start = max(prev, day_start)
            gap_end = min(s, day_end)
            if gap_end - gap_start > best_len:
                best_len = gap_end - gap_start
                best = (gap_start, gap_end)
            prev = max(prev, e)
        gap_start = max(prev, day_start)
        gap_end = day_end
        if gap_end - gap_start > best_len:
            best_len = gap_end - gap_start
            best = (gap_start, gap_end)

        gap_text = "none" if best is None else f"{fmt(best[0])}-{fmt(best[1])}"
        spans_text = " ".join(f"{fmt(s)}-{fmt(e)}" for s, e in merged)
        print(f"{room}: {spans_text} busy={busy} gap={gap_text}")

    print(f"invalid={invalid}")


main()
