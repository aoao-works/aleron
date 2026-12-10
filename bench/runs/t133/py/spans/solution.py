import re
from collections import defaultdict

OPEN = 9 * 60
CLOSE = 18 * 60


def parse_time(text):
    m = re.fullmatch(r"(\d{2}):(\d{2})", text)
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        return None
    return h * 60 + mi


def hm(x):
    return f"{x // 60:02d}:{x % 60:02d}"


def main():
    rooms = defaultdict(list)
    invalid = 0
    with open("bookings.csv", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) != 3:
            invalid += 1
            continue
        room, s, e = [p.strip() for p in parts]
        a = parse_time(s)
        b = parse_time(e)
        if a is None or b is None or b <= a:
            invalid += 1
            continue
        rooms[room].append((a, b))

    out = []
    for room in sorted(rooms):
        merged = []
        for a, b in sorted(rooms[room]):
            if merged and a <= merged[-1][1]:
                if b > merged[-1][1]:
                    merged[-1][1] = b
            else:
                merged.append([a, b])
        busy = sum(b - a for a, b in merged)
        best = None
        best_len = 0
        prev = OPEN
        for a, b in merged:
            if a - prev > best_len:
                best_len = a - prev
                best = (prev, a)
            prev = max(prev, b)
        if CLOSE - prev > best_len:
            best_len = CLOSE - prev
            best = (prev, CLOSE)
        gap = f"{hm(best[0])}-{hm(best[1])}" if best else "none"
        spans = " ".join(f"{hm(a)}-{hm(b)}" for a, b in merged)
        out.append(f"{room}: {spans} busy={busy} gap={gap}")
    out.append(f"invalid={invalid}")
    print("\n".join(out))


main()
