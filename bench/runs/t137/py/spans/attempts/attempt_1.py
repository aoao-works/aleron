import re

TIME_RE = re.compile(r"[0-9]{2}:[0-9]{2}")


def to_min(text):
    h, m = text.split(":")
    return int(h) * 60 + int(m)


def fmt(minutes):
    return "%02d:%02d" % (minutes // 60, minutes % 60)


def main():
    with open("bookings.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()

    rooms = {}
    invalid = 0
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) != 3:
            invalid += 1
            continue
        room, start, end = parts
        if not (TIME_RE.fullmatch(start) and TIME_RE.fullmatch(end)):
            invalid += 1
            continue
        s_h, s_m = int(start[:2]), int(start[3:])
        e_h, e_m = int(end[:2]), int(end[3:])
        if s_h > 23 or e_h > 23 or s_m > 59 or e_m > 59:
            invalid += 1
            continue
        s = s_h * 60 + s_m
        e = e_h * 60 + e_m
        if e <= s:
            invalid += 1
            continue
        rooms.setdefault(room, []).append((s, e))

    DAY_START = 9 * 60
    DAY_END = 18 * 60

    for room in sorted(rooms):
        spans = sorted(rooms[room])
        merged = []
        for s, e in spans:
            if merged and s <= merged[-1][1]:
                if e > merged[-1][1]:
                    merged[-1][1] = e
            else:
                merged.append([s, e])

        busy = sum(e - s for s, e in merged)

        # free gaps between 09:00 and 18:00
        gaps = []
        cursor = DAY_START
        for s, e in merged:
            if s > cursor:
                gaps.append((s - cursor, cursor, s))
            cursor = max(cursor, e)
        if DAY_END > cursor:
            gaps.append((DAY_END - cursor, cursor, DAY_END))

        if gaps:
            # longest gap; ties: earliest (max by length, then smallest start)
            length, g_start, g_end = max(gaps, key=lambda g: (g[0], -g[1]))
            gap_text = "%s-%s" % (fmt(g_start), fmt(g_end))
        else:
            gap_text = "none"

        span_text = " ".join("%s-%s" % (fmt(s), fmt(e)) for s, e in merged)
        print("%s: %s busy=%d gap=%s" % (room, span_text, busy, gap_text))

    print("invalid=%d" % invalid)


main()
