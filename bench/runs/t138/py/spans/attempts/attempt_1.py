import re

DAY_START = 9 * 60
DAY_END = 18 * 60


def parse_time(s):
    m = re.fullmatch(r"(\d{2}):(\d{2})", s)
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        return None
    return h * 60 + mi


def fmt(t):
    return f"{t // 60:02d}:{t % 60:02d}"


def main():
    with open("bookings.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()
    rooms = {}
    invalid = 0
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            invalid += 1
            continue
        room, st, en = parts
        s = parse_time(st)
        e = parse_time(en)
        if s is None or e is None or e <= s:
            invalid += 1
            continue
        rooms.setdefault(room, []).append((s, e))

    out = []
    for room in sorted(rooms):
        merged = []
        for s, e in sorted(rooms[room]):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        busy = sum(e - s for s, e in merged)
        best_len = 0
        best = None
        cursor = DAY_START
        for s, e in merged:
            if s > cursor and s - cursor > best_len:
                best_len = s - cursor
                best = (cursor, s)
            cursor = max(cursor, e)
        if DAY_END > cursor and DAY_END - cursor > best_len:
            best_len = DAY_END - cursor
            best = (cursor, DAY_END)
        spans = " ".join(f"{fmt(s)}-{fmt(e)}" for s, e in merged)
        gap = "none" if best is None else f"{fmt(best[0])}-{fmt(best[1])}"
        out.append(f"{room}: {spans} busy={busy} gap={gap}")
    out.append(f"invalid={invalid}")
    print("\n".join(out))


main()
